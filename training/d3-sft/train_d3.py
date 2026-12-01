"""LoRA fine-tune of d3 as the cascade's fire-status gate, served afterwards by the unchanged d3 runtime.

The model sees at training time exactly what the server feeds it. Every step from row to answer probabilities uses
the package's own code, imported from the package directory the same way serving/d3/model.py imports it:

- prompt: d3_runtime.normalize_question, then D3.image_text (d3_format's system prompt and user text, one image
  placeholder per frame in front of the text, the package chat template with thinking off), tokenized and the images
  processed by the processor from d3_runtime.load_processor (left padding, 65,536 to 1,638,400 pixels per image) with
  the same call D3.image_logits makes;
- forward pass: D3.image_embeddings (vision tower, placeholder scatter, multimodal RoPE positions), then
  d3_runtime.PromptEncoder (full-attention layers see the whole prompt, Gated DeltaNet layers stay causal), the
  hidden state at the last prompt position, the FP32 255-way readout from readout.safetensors, codes past the
  question's option count masked, softmax at the checkpoint's temperature. This is the plain path the server takes on
  NVIDIA GPUs (the d3_fast path only runs on ROCm);
- vision patch embedding run as a matrix product (d3_runtime.linearize_patch_embed), as the server runs it.

Only LoRA adapters on the language model's linear projections train (attention q/k/v/o, Gated DeltaNet
in_proj_qkv/in_proj_z/out_proj, MLP gate/up/down); the vision tower, embeddings, norms and the readout stay frozen
(--train-readout also trains the readout). Loss: cross-entropy on the target option plus a Brier term, as in the
groundhog recipe. The held-out rows are scored before the first step and after the last one.

At the end the adapters are merged into the base weights (in FP32, rounded once to BF16) and a full package is written
in the same layout as the Hub repository: the same shard files and index with only the adapted tensors changed,
readout.safetensors, every code, tokenizer, processor and chat template file, and a new MODEL_MANIFEST.json whose
hashes match the new files, so d3_runtime's default package check passes. The package is then loaded with
d3_runtime.D3.from_pretrained and the held-out rows are replayed through it as the server receives them (data URLs,
strict image loading, the full status + fire_visible request); the job logs how far those answers are from the
in-training scores.

Usage: python train_d3.py --package D3_DIR --rows ROWS_DIR --out OUT_DIR [--lr 1e-4 --epochs 1 --accum 8 ...]
Writes OUT_DIR/final/ (the package to serve), OUT_DIR/adapter/, eval_before.json, eval_after.json, eval_served.json,
train_log.jsonl.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# The language model's linear projections; matched against full module names, so nothing under visual.* is adapted.
LORA_TARGETS = (r"language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
ACCEPT_P = 0.80          # cascade.ACCEPT_P: the gate's answer is the call at or above this top probability
ECE_BINS = 10
MANIFEST = "MODEL_MANIFEST.json"
MANIFEST_SCHEMA = "d3-package-manifest/1"  # d3_runtime.MANIFEST_SCHEMA
INDEX = "model.safetensors.index.json"
SKIP_COPY = {MANIFEST, INDEX, "readout.safetensors", ".gitattributes"}


# ---------------------------------------------------------------------------------------------
# The package's own code
# ---------------------------------------------------------------------------------------------

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runtime(package):
    """d3_runtime of the package, imported as serving/d3/model.py imports it (package directory on sys.path)."""
    package = Path(package)
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    import d3_runtime
    if _sha256(d3_runtime.__file__) != _sha256(package / "d3_runtime.py"):
        raise RuntimeError(f"d3_runtime was already imported from {d3_runtime.__file__}, which differs from "
                           f"{package / 'd3_runtime.py'}")
    return d3_runtime


class Renderer:
    """Turns a row into the inputs the d3 server gives its backbone for the row's question.

    It has the attributes D3.image_text reads (processor, prompt, codes), so the prompt is rendered by the runtime's
    own method rather than a copy of it."""

    def __init__(self, package):
        self.root = Path(package)
        self.R = R = runtime(self.root)
        self.config = json.loads((self.root / "decision_config.json").read_text())
        if self.config.get("format_version") != R.FORMAT_VERSION:
            raise ValueError("decision_config.json has a format version this runtime does not read")
        self.prompt = self.config.get("prompt", "d3")
        self.attention_mode = self.config.get("attention_mode", "causal")
        self.temperature = float(self.config.get("temperature", 1.0))
        self.readout_dtype = self.config.get("readout_dtype", "float32")
        if self.prompt not in R.PROMPTS or self.attention_mode not in R.ATTENTION_MODES:
            raise ValueError(f"unsupported prompt {self.prompt!r} or attention mode {self.attention_mode!r}")
        self.processor = R.load_processor(self.root)
        self.codes, self.token_ids = R.answer_codes(self.processor.tokenizer)
        if self.config.get("codes") != self.codes or self.config.get("token_ids") != self.token_ids:
            raise ValueError("the answer codes in decision_config.json differ from the ones this tokenizer gives")

    def question(self, row):
        return self.R.normalize_question(row["questions"][row["question_id"]])

    def images(self, row, rows_dir):
        return [self.R.load_image(str(Path(rows_dir) / m["path"])) for m in row["media"]]

    def text(self, row, n_images):
        return self.R.D3.image_text(self, row["state"], self.question(row).rendered, n_images)

    def encode(self, row, rows_dir):
        """Processor outputs for one row (batch of one), the option count, the target option index and the prompt."""
        q = self.question(row)
        images = self.images(row, rows_dir)
        text = self.R.D3.image_text(self, row["state"], q.rendered, len(images))
        if text.count(self.R.IMAGE_TOKEN) != len(images) or self.R.VIDEO_TOKEN in text:
            raise ValueError(f"{row['id']}: the state contains a literal image or video placeholder")
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")  # as D3.image_logits
        targets = [k for k, v in row["target"].items() if v == 1.0]
        if len(targets) != 1 or targets[0] not in q.keys:
            raise ValueError(f"{row['id']}: the target must be one option of the question, got {row['target']}")
        return {"inputs": dict(inputs), "count": len(q.keys), "target": q.keys.index(targets[0]), "keys": q.keys,
                "text": text}


# ---------------------------------------------------------------------------------------------
# The served forward pass with a trainable backbone
# ---------------------------------------------------------------------------------------------

class Gate:
    """The backbone, readout and forward pass of D3 (``image_logits`` on the plain path), with LoRA adapters.

    It has the attributes D3.image_embeddings reads (torch, backbone), so the vision and embedding steps are the
    runtime's own method."""

    def __init__(self, renderer, device="cuda:0"):
        import torch
        from safetensors.torch import load_file

        R = renderer.R
        if renderer.attention_mode != "noncausal_full_attention" or R.backbone_type(renderer.root) != "qwen3_5":
            raise ValueError("this recipe reproduces the noncausal Qwen3.5 path of the runtime only")
        self.torch, self.R, self.renderer = torch, R, renderer
        self.device = torch.device(device)
        self.backbone = R.backbone_class("qwen3_5").from_pretrained(
            str(renderer.root), dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": str(self.device)})
        if not R.linearize_patch_embed(self.backbone):
            raise RuntimeError("the vision patch embedding was not found")
        weight = load_file(str(renderer.root / "readout.safetensors"))["weight"]
        hidden = self.backbone.config.text_config.hidden_size
        if tuple(weight.shape) != (R.MAX_OPTIONS, hidden):
            raise ValueError(f"readout weight has shape {tuple(weight.shape)}")
        self.readout = weight.to(self.device, getattr(torch, renderer.readout_dtype))
        self.backbone.eval().requires_grad_(False)
        self.encoder = R.PromptEncoder(self.backbone.language_model)
        self.lora = {}

    # ------------------------------------------------------------------ LoRA

    def add_lora(self, r=16, alpha=32, dropout=0.0):
        """Adapters on the language model's linear projections (FP32 adapter weights; the base stays BF16)."""
        from peft import LoraConfig, inject_adapter_in_model

        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, bias="none")
        inject_adapter_in_model(config, self.backbone)
        for name, p in self.backbone.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        self.lora = {name: m for name, m in self.backbone.named_modules()
                     if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})}
        if not self.lora or any(n.startswith("visual") for n in self.lora):
            raise RuntimeError(f"LoRA target modules matched {len(self.lora)} modules, some outside the language model")
        return self.lora

    def trainable(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def delta(self, name):
        """FP32 weight update of one adapted projection: scaling * B @ A."""
        m = self.lora[name]
        a, b = m.lora_A["default"].weight.float(), m.lora_B["default"].weight.float()
        return (b @ a) * m.scaling["default"]

    # ------------------------------------------------------------------ modes

    def train_mode(self, gradient_checkpointing=True):
        lm = self.backbone.language_model
        if gradient_checkpointing:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.train()
        self.backbone.visual.eval()  # frozen and run without gradients

    def eval_mode(self):
        self.backbone.eval()

    # ------------------------------------------------------------------ forward

    def logits(self, inputs, counts):
        """Masked code logits [B, 255] in FP32, computed as D3.image_logits computes them."""
        torch, R = self.torch, self.R
        unexpected = sorted(set(inputs) - set(R.IMAGE_INPUTS))
        if unexpected:
            raise RuntimeError(f"the processor returned inputs the runtime does not read: {unexpected}")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with R.sdpa_backends(self.device):
            with torch.no_grad():  # frozen vision tower and embeddings: nothing to train before the text layers
                embeds, mrope = R.D3.image_embeddings(self, inputs)
            hidden = self.encoder(embeds, inputs["attention_mask"], mrope)[:, -1]
        if self.renderer.readout_dtype == "float32":
            logits = hidden.float() @ self.readout.T
        else:
            logits = torch.nn.functional.linear(hidden, self.readout).float()
        limit = torch.as_tensor(list(counts), device=self.device)[:, None]
        invalid = torch.arange(R.MAX_OPTIONS, device=self.device)[None] >= limit
        return logits.masked_fill(invalid, float("-inf"))

    def option_log_probs(self, encoded):
        """Log-probabilities of the row's options (1-D, option order), as the server's softmax gives them."""
        logits = self.logits(encoded["inputs"], [encoded["count"]])
        return self.torch.log_softmax(logits[0] / self.renderer.temperature, dim=-1)[: encoded["count"]]


# ---------------------------------------------------------------------------------------------
# Rows, loss and metrics
# ---------------------------------------------------------------------------------------------

def read_rows(path, limit=None):
    rows = [json.loads(line) for line in open(path)]
    return rows[:limit] if limit else rows


def loss_terms(log_probs, target, brier_weight):
    import torch
    p = log_probs.exp()
    onehot = torch.zeros_like(p)
    onehot[target] = 1.0
    ce = -log_probs[target]
    brier = ((p - onehot) ** 2).sum()
    return ce + brier_weight * brier, ce, brier


def metrics(records):
    """Accuracy, log loss, Brier, top-label ECE and confident errors over scored rows."""
    if not records:
        return {}
    n = len(records)
    out = {"rows": n,
           "accuracy": sum(r["pred"] == r["target"] for r in records) / n,
           "nll": sum(-math.log(max(r["probs"][r["target"]], 1e-12)) for r in records) / n,
           "brier": sum(sum((p - (i == r["target"])) ** 2 for i, p in enumerate(r["probs"])) for r in records) / n}
    bins = [[] for _ in range(ECE_BINS)]
    for r in records:
        top = max(r["probs"])
        bins[min(ECE_BINS - 1, int(top * ECE_BINS))].append((top, r["pred"] == r["target"]))
    out["ece"] = sum(len(b) / n * abs(sum(t for t, _ in b) / len(b) - sum(c for _, c in b) / len(b)) for b in bins if b)
    accepted = [r for r in records if max(r["probs"]) >= ACCEPT_P and r["keys"][r["pred"]] != "unclear"]
    out["accepted"] = len(accepted)
    out["confident_errors"] = sum(r["pred"] != r["target"] for r in accepted)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def grouped(records):
    groups = {"all": records}
    for r in records:
        key = f"{r.get('source', 'train')} / {r['label']} / {'thermal' if r['thermal'] else 'rgb'}"
        groups.setdefault(key, []).append(r)
    return {k: metrics(v) for k, v in groups.items()}


def record(row, encoded, probs):
    pred = max(range(len(probs)), key=probs.__getitem__)
    return {"id": row["id"], "label": row["meta"]["label"], "thermal": row["meta"]["thermal_in_state"],
            "source": row["meta"].get("source"), "keys": encoded["keys"], "target": encoded["target"],
            "pred": pred, "probs": probs}


def evaluate(gate, renderer, rows, rows_dir, name):
    torch = gate.torch
    gate.eval_mode()
    out, t0 = [], time.perf_counter()
    with torch.no_grad():
        for row in rows:
            enc = renderer.encode(row, rows_dir)
            out.append(record(row, enc, gate.option_log_probs(enc).exp().tolist()))
    result = {"name": name, "seconds": round(time.perf_counter() - t0, 1), "metrics": grouped(out), "rows": out}
    print(json.dumps({name: result["metrics"]["all"]}), flush=True)
    return result


def train(gate, renderer, rows, rows_dir, args, log_path):
    torch = gate.torch
    params = gate.trainable()
    groups = [{"params": params, "lr": args.lr}]
    if args.train_readout:
        gate.readout = gate.readout.float().requires_grad_(True)
        groups.append({"params": [gate.readout], "lr": args.readout_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)
    steps = max(1, math.ceil(len(rows) * args.epochs / args.accum))
    warm = max(1, round(args.warmup * steps))

    def schedule(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    gate.train_mode(gradient_checkpointing=not args.no_gradient_checkpointing)
    order = list(range(len(rows)))
    rng = random.Random(args.seed)
    step, seen, acc, t0 = 0, 0, {"loss": 0.0, "ce": 0.0, "brier": 0.0, "tokens": 0}, time.perf_counter()
    with open(log_path, "w") as log:
        for epoch in range(args.epochs):
            if epoch:
                rng.shuffle(order)
            for i in order:
                enc = renderer.encode(rows[i], rows_dir)
                loss, ce, brier = loss_terms(gate.option_log_probs(enc), enc["target"], args.brier)
                (loss / args.accum).backward()
                seen += 1
                acc["loss"] += loss.item()
                acc["ce"] += ce.item()
                acc["brier"] += brier.item()
                acc["tokens"] += int(enc["inputs"]["input_ids"].shape[1])
                if seen % args.accum == 0 or seen == len(rows) * args.epochs:
                    norm = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], args.clip)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    k = seen - step * args.accum  # rows in this step (the last one can be short)
                    entry = {"step": step + 1, "of": steps, "epoch": epoch, "rows_seen": seen,
                             **{key: round(v / k, 5) for key, v in acc.items() if key != "tokens"},
                             "tokens_per_row": acc["tokens"] // k, "grad_norm": round(float(norm), 4),
                             "lr": sched.get_last_lr()[0], "seconds": round(time.perf_counter() - t0, 1)}
                    if torch.cuda.is_available():
                        entry["max_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    print(json.dumps(entry), flush=True)
                    step += 1
                    acc = {"loss": 0.0, "ce": 0.0, "brier": 0.0, "tokens": 0}
    gate.eval_mode()
    if args.train_readout:
        gate.readout = gate.readout.detach()


# ---------------------------------------------------------------------------------------------
# The merged package
# ---------------------------------------------------------------------------------------------

def save_package(gate, src, dst, model_name, fine_tune, save_readout=False):
    """Write a full d3 package with the adapters merged into the base weights.

    The shard files and the index keep their names and key layout; a tensor changes only when it was adapted
    (W + scaling * B @ A in FP32, rounded once to the stored dtype). Every non-weight file is copied, and a new
    MODEL_MANIFEST.json lists the hash and size of every file, so d3_runtime's package check (verify="fast" in
    D3.from_pretrained) passes on the new package."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    index = json.loads((src / INDEX).read_text())
    weight_map = index["weight_map"]
    targets = {name + ".weight": name for name in gate.lora}
    missing = sorted(set(targets) - set(weight_map))
    if missing:
        raise RuntimeError(f"adapted weights not in the checkpoint index: {missing[:5]}")
    changed = []
    for shard in sorted(set(weight_map.values())):
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as fh:
            metadata = fh.metadata()
            for key in fh.keys():
                t = fh.get_tensor(key)
                if key in targets:
                    delta = gate.delta(targets[key]).to("cpu")
                    if delta.shape != t.shape:
                        raise RuntimeError(f"{key}: adapter shape {tuple(delta.shape)} != weight {tuple(t.shape)}")
                    t = (t.float() + delta).to(t.dtype)
                    changed.append(key)
                tensors[key] = t.contiguous()
        save_file(tensors, str(dst / shard), metadata=metadata)
        del tensors
    shutil.copy(src / INDEX, dst / INDEX)
    if save_readout:
        save_file({"weight": gate.readout.detach().float().cpu().contiguous()}, str(dst / "readout.safetensors"))
    else:
        shutil.copy(src / "readout.safetensors", dst / "readout.safetensors")
    for p in sorted(src.iterdir()):  # code, configs, tokenizer, processor, chat template, licence
        if p.is_file() and p.suffix != ".safetensors" and p.name not in SKIP_COPY:
            shutil.copy(p, dst / p.name)
    write_manifest(src, dst, model_name, dict(fine_tune, changed_tensors=len(changed),
                                                readout_trained=bool(save_readout)))
    return changed


def write_manifest(src, dst, model_name, fine_tune):
    src_manifest = json.loads((src / MANIFEST).read_text()) if (src / MANIFEST).is_file() else {}
    files = sorted(p for p in dst.rglob("*") if p.is_file() and p.name != MANIFEST)
    sha = {str(p.relative_to(dst)): _sha256(p) for p in files}
    size = {str(p.relative_to(dst)): p.stat().st_size for p in files}
    weights = sorted(k for k in sha if k.endswith(".safetensors"))
    identity = dict(src_manifest.get("identity", {}))
    identity["files_sha256"] = {k: sha[k] for k in sorted(sha) if k.endswith(".safetensors")
                                or k in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")}
    identity["model_sha256"] = hashlib.sha256("".join(f"{k}:{sha[k]}\n" for k in weights).encode()).hexdigest()
    runtime_files = {k: sha[k] for k in sha if k.endswith(".py") or k == "requirements.txt"}
    manifest = {**src_manifest,
                "schema": MANIFEST_SCHEMA,
                "model_name": model_name,
                "repo_id": None,
                "identity": identity,
                "runtime": {**src_manifest.get("runtime", {}), "files_sha256": runtime_files},
                "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files_sha256": sha,
                "files_bytes": size,
                "fine_tune": {"base_repo_id": src_manifest.get("repo_id"),
                              "base_model_sha256": src_manifest.get("identity", {}).get("model_sha256"),
                              **fine_tune}}
    (dst / MANIFEST).write_text(json.dumps(manifest, indent=1))


def save_adapter(gate, dst, config):
    from safetensors.torch import save_file
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    state = {n: p.detach().float().cpu().contiguous() for n, p in gate.backbone.named_parameters() if "lora_" in n}
    save_file(state, str(dst / "adapter.safetensors"))
    (dst / "adapter_config.json").write_text(json.dumps(config, indent=1))


# ---------------------------------------------------------------------------------------------
# Replaying held-out rows through the saved package, as the server does
# ---------------------------------------------------------------------------------------------

def served_scores(package, rows, rows_dir, device, expected=None):
    """Load the package with D3.from_pretrained (package check on) and answer each row's full request the way
    serving/d3/model.py does: images as data URLs through the strict loader, then system_one with every question."""
    R = runtime(package)
    model = R.D3.from_pretrained(str(package), device=device, verify="fast", local_files_only=True)
    out, diffs = [], []
    for row in rows:
        urls = ["data:image/jpeg;base64," + base64.b64encode((Path(rows_dir) / m["path"]).read_bytes()).decode()
                for m in row["media"]]
        answer = model.system_one(state=row["state"], questions=row["questions"],
                                  images=model.load_images(urls, strict=True))["answers"][row["question_id"]]
        keys = list(row["questions"][row["question_id"]]["criteria"])
        probs = [answer["probabilities"][k] for k in keys]
        target = keys.index(next(k for k, v in row["target"].items() if v == 1.0))
        rec = {"id": row["id"], "label": row["meta"]["label"], "thermal": row["meta"]["thermal_in_state"],
               "source": row["meta"].get("source"), "keys": keys, "target": target,
               "pred": max(range(len(probs)), key=probs.__getitem__), "probs": probs}
        out.append(rec)
        if expected and row["id"] in expected:
            diffs.append(max(abs(a - b) for a, b in zip(probs, expected[row["id"]])))
    result = {"name": "served", "metrics": grouped(out), "rows": out}
    if diffs:
        result["max_abs_diff_vs_in_training_scores"] = round(max(diffs), 5)
        result["mean_abs_diff_vs_in_training_scores"] = round(sum(diffs) / len(diffs), 5)
    print(json.dumps({"served": result["metrics"]["all"],
                      "max_abs_diff": result.get("max_abs_diff_vs_in_training_scores")}), flush=True)
    return result


# ---------------------------------------------------------------------------------------------

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--package", required=True, help="the d3 package directory (Hub snapshot of vllm-sr/d3)")
    p.add_argument("--rows", required=True, help="prepare_rows.py output: train.jsonl, test.jsonl, img/")
    p.add_argument("--out", required=True)
    p.add_argument("--model-name", default="d3-fire-gate")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=8, help="rows per optimizer step")
    p.add_argument("--warmup", type=float, default=0.1, help="share of steps with a linear warm-up")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--brier", type=float, default=1.0, help="weight of the Brier term next to the cross-entropy")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--train-readout", action="store_true")
    p.add_argument("--readout-lr", type=float, default=1e-5)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--max-train-rows", type=int, help="smoke runs only")
    p.add_argument("--max-eval-rows", type=int, help="smoke runs only")
    p.add_argument("--skip-served-check", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    import torch
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_dir = Path(args.rows)
    train_rows = read_rows(rows_dir / "train.jsonl", args.max_train_rows)
    test_rows = read_rows(rows_dir / "test.jsonl", args.max_eval_rows)
    renderer = Renderer(args.package)
    gate = Gate(renderer, args.device)
    (out / "eval_before.json").write_text(json.dumps(evaluate(gate, renderer, test_rows, rows_dir, "before"), indent=1))
    gate.add_lora(args.lora_r, args.lora_alpha, args.lora_dropout)
    n_train = sum(p.numel() for p in gate.trainable())
    print(json.dumps({"adapted_modules": len(gate.lora), "trainable_parameters": n_train,
                      "train_rows": len(train_rows), "held_out_rows": len(test_rows)}), flush=True)
    train(gate, renderer, train_rows, rows_dir, args, out / "train_log.jsonl")
    after = evaluate(gate, renderer, test_rows, rows_dir, "after")
    (out / "eval_after.json").write_text(json.dumps(after, indent=1))
    config = {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_modules": LORA_TARGETS,
              "lr": args.lr, "epochs": args.epochs, "accum": args.accum, "brier": args.brier,
              "train_readout": args.train_readout, "train_rows": len(train_rows), "seed": args.seed}
    save_adapter(gate, out / "adapter", config)
    changed = save_package(gate, renderer.root, out / "final", args.model_name, {"recipe": "training/d3-sft", **config},
                           save_readout=args.train_readout)
    print(json.dumps({"package": str(out / "final"), "changed_tensors": len(changed)}), flush=True)
    if not args.skip_served_check:
        expected = {r["id"]: r["probs"] for r in after["rows"]}
        del gate
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        served = served_scores(out / "final", test_rows, rows_dir, args.device, expected)
        (out / "eval_served.json").write_text(json.dumps(served, indent=1))


if __name__ == "__main__":
    main()
