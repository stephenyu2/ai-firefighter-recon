"""LoRA fine-tune of Qwen3.8-27B on the deeper look's per-frame flames check, merged so the unchanged vLLM setup serves it.

The deeper look asks Qwen3.8-27B one multiple-choice question per frame and reads the answer from the log-probs of the
first generated token (recon_gateway.tools.decide and score_options). This script trains exactly that step:

- prompt: each row holds the system text, the user text and the image of one request as tools.decide sends it
  (prepare_rows.py). The row is turned back into that request (OpenAI chat messages, the image as a JPEG data URL), then
  into what vLLM hands the chat template for such a request (vllm_conversation below: string content becomes one text
  part, an image_url part becomes {"type": "image"}), and rendered with the processor's own chat template with
  add_generation_prompt=True and enable_thinking=False (the gateway sets chat_template_kwargs.enable_thinking=false on
  every Qwen3.8 request). The processor then tokenizes the text and turns the decoded image into pixel values and image
  placeholder tokens;
- answer: the logits at the last prompt position (the first generated token), over the full vocabulary as served;
- loss: cross-entropy of the target letter's token ("A" yes, "B" no), averaged over the rows of a step.

Model: the class in the checkpoint's config.json "architectures" (Qwen3_5ForConditionalGeneration), BF16, SDPA
attention, gradient checkpointing. LoRA (peft) on every linear projection of the language model's decoder layers:
attention q/k/v/o (full-attention layers), in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj (Gated DeltaNet
layers), and the MLP gate/up/down. The vision tower, embeddings, norms, lm_head and the multi-token-prediction weights
stay as they are.

Settings fixed before any run (PREREGISTERED): rank 16, alpha 32, dropout 0.05, 16 rows per step, learning rate 2e-5
with 3% linear warm-up and cosine decay, one epoch, AdamW, gradient clipping at 1.0. The held-out rows are scored before
the first step and after the last, the way score_options reads a served answer (and with a two-way softmax over the A
and B logits), and the results go to OUT_DIR.

At the end the adapters are merged into the BF16 weights and a full model directory is written in the Hub layout: the
same shard files and index, only the adapted tensors changed (W + alpha / r * B @ A in FP32, rounded once to BF16),
every other tensor copied unchanged, and every non-weight file copied. vLLM loads it as it loads the original. The
merged directory is then loaded again and the held-out rows re-scored, so the job reports what the BF16 merge changed.

Usage: python train_qwen_probe.py --model QWEN_DIR --rows ROWS_DIR --out OUT_DIR
Writes OUT_DIR/final/ (the model to serve), OUT_DIR/adapter/ (PEFT format), eval_before.json, eval_after.json,
eval_merged.json, train_log.jsonl, merge.json.
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import math
import random
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Every linear projection of the language model's decoder layers; matched against full module names (re.fullmatch), so
# nothing under model.visual, lm_head or mtp is adapted.
LORA_TARGETS = (r"model\.language_model\.layers\.\d+\."
                r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
                r"|mlp\.(gate_proj|up_proj|down_proj))")
PREREGISTERED = {"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "rows_per_step": 16, "lr": 2e-5,
                 "warmup": 0.03, "epochs": 1, "clip": 1.0}
CHOICES = ["yes", "no"]     # tools.QUESTION_BANK["flames_visible"] options, letters A and B
LETTERS = {"A": "yes", "B": "no"}
TOP_LOGPROBS = 20           # tools.decide asks for top_logprobs=20
ECE_BINS = 10
INDEX = "model.safetensors.index.json"


# ---------------------------------------------------------------------------------------------
# score_options, from the gateway's own tools.py
# ---------------------------------------------------------------------------------------------

def gateway_tools():
    """recon_gateway/tools.py: the copy shipped with the job (recon_gateway_tools.py) or the repo's."""
    for path in (HERE / "recon_gateway_tools.py", HERE.parents[1] / "src/recon_gateway/tools.py"):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("recon_gateway_tools", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("recon_gateway/tools.py not found next to the script or in the repo")


# ---------------------------------------------------------------------------------------------
# From a row to the model's inputs, as vLLM renders the served request
# ---------------------------------------------------------------------------------------------

def request_messages(row, rows_dir):
    """The chat messages of the served request for this row, as tools.decide builds them."""
    b64 = base64.b64encode((Path(rows_dir) / row["image"]).read_bytes()).decode()
    user = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": row["user_text"]}]
    return ([{"role": "system", "content": row["system"]}] if row.get("system") else []) + [{"role": "user", "content": user}]


def load_data_url(url):
    """A data URL image decoded the way vLLM 0.31.0's image loader does (vllm/multimodal/media/image.py:79-101): PIL,
    EXIF orientation applied (normalize_image), converted to RGB. The served JPEGs carry no EXIF, so the transpose is a
    no-op here; it is kept so the two paths stay the same."""
    import contextlib
    from PIL import Image, ImageOps
    head, data = url.split(",", 1)
    if not head.startswith("data:image/") or not head.endswith(";base64"):
        raise ValueError(f"not a base64 image data URL: {head[:40]}")
    im = Image.open(io.BytesIO(base64.b64decode(data)))
    with contextlib.suppress(Exception):
        im = ImageOps.exif_transpose(im)
    im.load()
    return im if im.mode == "RGB" else im.convert("RGB")


def vllm_conversation(messages):
    """What vLLM 0.31.0 passes to the chat template for these messages, plus the decoded images.

    The Qwen3.8 template loops over message content inside a macro, which vLLM detects as the "openai" content format
    (vllm/renderers/hf.py: _detect_content_format). In that format a string content becomes one text part
    (vllm/entrypoints/chat_utils.py: _parse_chat_message_content), a text part stays {"type": "text", "text": ...} and
    an image_url part becomes {"type": "image"} with the image kept aside for the processor (_parse_chat_message_content_part)."""
    conversation, images = [], []
    for m in messages:
        content = m["content"]
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        out = []
        for p in parts:
            if p["type"] == "text":
                out.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image_url":
                images.append(load_data_url(p["image_url"]["url"]))
                out.append({"type": "image"})
            else:
                raise ValueError(f"content part type {p['type']!r} is not used by tools.decide")
        conversation.append({"role": m["role"], "content": out})
    return conversation, images


def single_token(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is {len(ids)} tokens; the readout needs one")
    return ids[0]


class Renderer:
    """Rows to model inputs with the checkpoint's processor and chat template."""

    def __init__(self, model_dir):
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(str(model_dir))
        self.tokenizer = self.processor.tokenizer
        self.letter_ids = {letter: single_token(self.tokenizer, letter) for letter in LETTERS}

    def text(self, conversation):
        return self.processor.apply_chat_template(conversation, add_generation_prompt=True, enable_thinking=False,
                                                  tokenize=False)

    def encode(self, row, rows_dir):
        conversation, images = vllm_conversation(request_messages(row, rows_dir))
        text = self.text(conversation)
        inputs = self.processor(text=[text], images=images, return_tensors="pt")
        if row["target"] not in self.letter_ids:
            raise ValueError(f"{row['id']}: target {row['target']!r} is not one of {list(self.letter_ids)}")
        return {"inputs": dict(inputs), "target": self.letter_ids[row["target"]], "text": text}


# ---------------------------------------------------------------------------------------------
# Model, LoRA and the first-token readout
# ---------------------------------------------------------------------------------------------

def model_class(model_dir):
    """The transformers class named in config.json "architectures" (the layout vLLM loads)."""
    import transformers
    arch = json.loads((Path(model_dir) / "config.json").read_text())["architectures"]
    if len(arch) != 1 or not hasattr(transformers, arch[0]):
        raise ValueError(f"unsupported architectures {arch}")
    return getattr(transformers, arch[0])


class Probe:
    def __init__(self, model_dir, device="cuda:0"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.model = model_class(model_dir).from_pretrained(
            str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": str(self.device)})
        self.model.eval().requires_grad_(False)
        self.lora = {}

    def add_lora(self, r, alpha, dropout):
        """Adapters on LORA_TARGETS; FP32 adapter weights, the base stays BF16."""
        from peft import LoraConfig, inject_adapter_in_model
        self.lora_config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS,
                                      bias="none")
        inject_adapter_in_model(self.lora_config, self.model)
        for name, p in self.model.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        self.lora = {name: m for name, m in self.model.named_modules()
                     if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})}
        if not self.lora or not all(n.startswith("model.language_model.layers.") for n in self.lora):
            raise RuntimeError(f"LoRA matched {len(self.lora)} modules, some outside the language model's layers")
        return self.lora

    def trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def delta(self, name):
        """FP32 weight update of one adapted projection: scaling * B @ A."""
        m = self.lora[name]
        a, b = m.lora_A["default"].weight.float(), m.lora_B["default"].weight.float()
        return (b @ a) * m.scaling["default"]

    def train_mode(self, gradient_checkpointing=True):
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        self.model.model.visual.eval()  # frozen

    def eval_mode(self):
        self.model.eval()

    def first_token_log_probs(self, encoded):
        """Log-probabilities over the whole vocabulary for the first generated token (FP32, 1-D)."""
        torch = self.torch
        inputs = {k: v.to(self.device) for k, v in encoded["inputs"].items()}
        out = self.model(**inputs, logits_to_keep=1, use_cache=False)
        return torch.log_softmax(out.logits[0, -1].float(), dim=-1)


# ---------------------------------------------------------------------------------------------
# Scoring and metrics
# ---------------------------------------------------------------------------------------------

def score_row(row, log_probs, renderer, tools):
    """The held-out row read the way the gateway reads a served answer, plus the two-way softmax over A and B."""
    torch = __import__("torch")
    top = torch.topk(log_probs, TOP_LOGPROBS)
    top_logprobs = [{"token": renderer.tokenizer.decode([int(i)]), "logprob": float(v)}
                    for v, i in zip(top.values.tolist(), top.indices.tolist())]
    served = tools.score_options(top_logprobs, CHOICES)
    a, b = float(log_probs[renderer.letter_ids["A"]]), float(log_probs[renderer.letter_ids["B"]])
    m = row["meta"]
    return {"id": row["id"], "uid": m["uid"], "source": m["source"], "plot": m["plot"], "phase": m["phase"],
            "y": m["y"], "hot_fraction": m["hot_fraction"], "small_hot": m["small_hot"],
            "p_yes": served["probabilities"]["yes"] if served["coverage"] > 0 else None,
            "answer": served["answer"], "coverage": served["coverage"],
            "log_odds_ab": a - b, "p_yes_two_way": 1 / (1 + math.exp(-(a - b))),
            "logprob_a": a, "logprob_b": b,
            "top_logprobs": [[t["token"], round(t["logprob"], 4)] for t in top_logprobs]}


def auroc(scores, ys):
    """Probability that a random fire row scores above a random no-fire row (ties count half)."""
    pos = [s for s, y in zip(scores, ys) if y == 1]
    neg = [s for s, y in zip(scores, ys) if y == 0]
    if not pos or not neg:
        return None
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mean_rank = (i + 1 + j) / 2
        rank_sum += mean_rank * sum(lab for _, lab in ranked[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def binary_metrics(p, pred, ys, score_for_auc):
    """p: probability of yes per row, or None when the reading gives none (no answer letter in the top log-probs);
    pred: 1, 0 or None (no answer). Accuracy counts a missing answer as wrong; log loss, ECE and AUROC use the rows
    that have a probability (rows_scored)."""
    n = len(ys)
    if not n:
        return {}
    fire = [i for i in range(n) if ys[i] == 1]
    none = [i for i in range(n) if ys[i] == 0]
    right = [pred[i] == ys[i] for i in range(n)]
    out = {"rows": n, "fire_rows": len(fire), "no_fire_rows": len(none),
           "accuracy": sum(right) / n,
           "recall_fire": sum(right[i] for i in fire) / len(fire) if fire else None,
           "specificity": sum(right[i] for i in none) / len(none) if none else None,
           "false_alarms": sum(pred[i] == 1 for i in none),
           "no_answer": sum(x is None for x in pred)}
    if fire and none:
        out["balanced_accuracy"] = (out["recall_fire"] + out["specificity"]) / 2
    keep = [i for i in range(n) if p[i] is not None]
    out["rows_scored"] = len(keep)
    out["auroc"] = auroc([score_for_auc[i] for i in keep], [ys[i] for i in keep])
    if keep:
        clip = {i: min(max(p[i], 1e-6), 1 - 1e-6) for i in keep}
        out["log_loss"] = -sum(math.log(clip[i] if ys[i] == 1 else 1 - clip[i]) for i in keep) / len(keep)
        bins = [[] for _ in range(ECE_BINS)]
        for i in keep:
            conf = max(p[i], 1 - p[i])
            bins[min(ECE_BINS - 1, int(conf * ECE_BINS))].append((conf, pred[i] == ys[i]))
        out["ece"] = sum(len(b) / len(keep) * abs(sum(c for c, _ in b) / len(b) - sum(k for _, k in b) / len(b))
                         for b in bins if b)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def metrics(records):
    """Served reading (score_options) and two-way softmax, overall and per group. Small fire: fire frames with
    0 < hot fraction < 0.005 (prepare_rows.SMALL_HOT)."""
    def both(rs):
        ys = [r["y"] for r in rs]
        served = binary_metrics([r["p_yes"] for r in rs],
                                [None if r["answer"] is None else int(r["answer"] == "yes") for r in rs], ys,
                                [r["p_yes"] for r in rs])
        two_way = binary_metrics([r["p_yes_two_way"] for r in rs], [int(r["p_yes_two_way"] >= 0.5) for r in rs], ys,
                                 [r["log_odds_ab"] for r in rs])
        return {"served": served, "two_way": two_way}
    groups = {"all": records,
              "small fire (0 < hot fraction < 0.5%)": [r for r in records if r["small_hot"]],
              "large fire (hot fraction >= 0.5%)": [r for r in records if r["y"] == 1 and not r["small_hot"]]}
    for r in records:
        groups.setdefault(f"{r['source']} / {r['plot']} / {r['phase']}", []).append(r)
    return {k: both(v) for k, v in groups.items() if v}


def evaluate(probe, renderer, tools, rows, rows_dir, name):
    torch = probe.torch
    probe.eval_mode()
    out, t0 = [], time.perf_counter()
    with torch.no_grad():
        for row in rows:
            out.append(score_row(row, probe.first_token_log_probs(renderer.encode(row, rows_dir)), renderer, tools))
    result = {"name": name, "seconds": round(time.perf_counter() - t0, 1), "metrics": metrics(out), "rows": out}
    print(json.dumps({name: result["metrics"]["all"]}), flush=True)
    return result


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------

def step_sizes(n_rows, rows_per_step, epochs):
    total = n_rows * epochs
    return [min(rows_per_step, total - s) for s in range(0, total, rows_per_step)]


def lr_lambda(steps, warmup):
    warm = max(1, round(warmup * steps))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
    return f, warm


def train(probe, renderer, rows, rows_dir, args, log_path):
    torch = probe.torch
    params = probe.trainable()
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sizes = step_sizes(len(rows), args.rows_per_step, args.epochs)
    f, warm = lr_lambda(len(sizes), args.warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
    probe.train_mode(gradient_checkpointing=not args.no_gradient_checkpointing)
    rng = random.Random(args.seed)
    order = [i for e in range(args.epochs) for i in (rng.sample(range(len(rows)), len(rows)) if e else range(len(rows)))]
    t0, pos = time.perf_counter(), 0
    with open(log_path, "w") as log:
        for step, k in enumerate(sizes):
            loss_sum, right = 0.0, 0
            for i in order[pos:pos + k]:
                enc = renderer.encode(rows[i], rows_dir)
                lp = probe.first_token_log_probs(enc)
                loss = -lp[enc["target"]]
                (loss / k).backward()  # the step's loss is the mean over its rows
                loss_sum += loss.item()
                other = renderer.letter_ids["B" if rows[i]["target"] == "A" else "A"]
                right += int(lp[enc["target"]] > lp[other])
            pos += k
            norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            entry = {"step": step + 1, "of": len(sizes), "rows": k, "loss": round(loss_sum / k, 5),
                     "ab_right": right, "grad_norm": round(float(norm), 4), "lr": sched.get_last_lr()[0],
                     "warmup_steps": warm, "tokens_last_row": int(enc["inputs"]["input_ids"].shape[1]),
                     "seconds": round(time.perf_counter() - t0, 1)}
            if torch.cuda.is_available():
                entry["max_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)
    probe.eval_mode()


# ---------------------------------------------------------------------------------------------
# Adapter and merged model
# ---------------------------------------------------------------------------------------------

def save_adapter(probe, dst, base_name, settings):
    """The adapters in PEFT's on-disk format (adapter_config.json, adapter_model.safetensors)."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(probe.model)
    save_file({f"base_model.model.{k}": v.detach().float().cpu().contiguous() for k, v in state.items()},
              str(dst / "adapter_model.safetensors"))
    config = probe.lora_config.to_dict()
    config.update(base_model_name_or_path=base_name, peft_type="LORA", task_type=None)
    config = {k: (sorted(v) if isinstance(v, set) else v) for k, v in config.items()}
    (dst / "adapter_config.json").write_text(json.dumps(config, indent=1, default=str))
    (dst / "training_settings.json").write_text(json.dumps(settings, indent=1))
    return len(state)


def save_merged(probe, src, dst):
    """A full model directory with the adapters merged, in the Hub layout of src.

    Same shard files and index; a tensor changes only when it was adapted (W + scaling * B @ A in FP32, rounded once to
    the stored dtype); every other tensor is written unchanged, and every non-weight file is copied."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    weight_map = json.loads((src / INDEX).read_text())["weight_map"]
    targets = {name + ".weight": name for name in probe.lora}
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
                    delta = probe.delta(targets[key]).to("cpu")
                    if delta.shape != t.shape:
                        raise RuntimeError(f"{key}: adapter shape {tuple(delta.shape)} != weight {tuple(t.shape)}")
                    t = (t.float() + delta).to(t.dtype)
                    changed.append(key)
                tensors[key] = t.contiguous()
        save_file(tensors, str(dst / shard), metadata=metadata)
        del tensors
    for p in sorted(src.iterdir()):  # index, config, generation config, tokenizer, processor, chat template, licence
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy(p, dst / p.name)
    return changed


def compare(after, merged):
    a = {r["id"]: r for r in after["rows"]}
    d_two = [abs(r["p_yes_two_way"] - a[r["id"]]["p_yes_two_way"]) for r in merged["rows"]]
    d_served = [abs(r["p_yes"] - a[r["id"]]["p_yes"]) for r in merged["rows"]
                if r["p_yes"] is not None and a[r["id"]]["p_yes"] is not None]
    flips = sum(r["answer"] != a[r["id"]]["answer"] for r in merged["rows"])
    return {"max_abs_diff_p_yes_two_way": round(max(d_two), 5), "mean_abs_diff_p_yes_two_way": round(sum(d_two) / len(d_two), 5),
            "max_abs_diff_p_yes_served": round(max(d_served), 5) if d_served else None, "answers_changed": flips}


# ---------------------------------------------------------------------------------------------

def read_rows(path, limit=None):
    rows = [json.loads(line) for line in open(path)]
    return rows[:limit] if limit else rows


def parse(argv=None):
    P = PREREGISTERED
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="Qwen/Qwen3.8-27B snapshot directory (Hub layout)")
    p.add_argument("--base-name", default="Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
    p.add_argument("--rows", required=True, help="prepare_rows.py output: train.jsonl, test.jsonl, img/")
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=P["lr"])
    p.add_argument("--epochs", type=int, default=P["epochs"])
    p.add_argument("--rows-per-step", type=int, default=P["rows_per_step"])
    p.add_argument("--warmup", type=float, default=P["warmup"], help="share of steps with a linear warm-up")
    p.add_argument("--clip", type=float, default=P["clip"])
    p.add_argument("--lora-r", type=int, default=P["lora_r"])
    p.add_argument("--lora-alpha", type=int, default=P["lora_alpha"])
    p.add_argument("--lora-dropout", type=float, default=P["lora_dropout"])
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--max-train-rows", type=int, help="smoke runs only")
    p.add_argument("--max-eval-rows", type=int, help="smoke runs only")
    p.add_argument("--skip-merged-check", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def settings_of(args):
    s = {k: getattr(args, k) for k in PREREGISTERED}
    s["preregistered"] = s == PREREGISTERED and not args.max_train_rows and not args.max_eval_rows
    return s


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
    settings = settings_of(args)
    print(json.dumps({"settings": settings, "train_rows": len(train_rows), "held_out_rows": len(test_rows)}), flush=True)
    tools = gateway_tools()
    renderer = Renderer(args.model)
    probe = Probe(args.model, args.device)
    before = evaluate(probe, renderer, tools, test_rows, rows_dir, "before")
    (out / "eval_before.json").write_text(json.dumps(before, indent=1))
    probe.add_lora(args.lora_r, args.lora_alpha, args.lora_dropout)
    print(json.dumps({"adapted_modules": len(probe.lora),
                      "trainable_parameters": sum(p.numel() for p in probe.trainable())}), flush=True)
    train(probe, renderer, train_rows, rows_dir, args, out / "train_log.jsonl")
    after = evaluate(probe, renderer, tools, test_rows, rows_dir, "after")
    after["settings"] = settings
    (out / "eval_after.json").write_text(json.dumps(after, indent=1))
    save_adapter(probe, out / "adapter", args.base_name, settings)
    changed = save_merged(probe, args.model, out / "final")
    merge = {"changed_tensors": len(changed), "adapted_modules": len(probe.lora), "base": args.base_name}
    print(json.dumps(merge), flush=True)
    if not args.skip_merged_check:
        del probe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merged_probe = Probe(out / "final", args.device)
        merged = evaluate(merged_probe, renderer, tools, test_rows, rows_dir, "merged")
        merge["merged_vs_adapted"] = compare(after, merged)
        (out / "eval_merged.json").write_text(json.dumps(merged, indent=1))
        print(json.dumps(merge["merged_vs_adapted"]), flush=True)
    (out / "merge.json").write_text(json.dumps(merge, indent=1))


if __name__ == "__main__":
    main()
