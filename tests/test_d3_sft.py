"""
CPU checks for the d3 fine-tuning recipe (training/d3-sft) that need no model weights.

1. Real rows at 1280 x 1024 (a fire window with thermal facts, the same window RGB-only, a no-fire window) go through
   the training path (train_d3.Renderer) and through the serving path as it runs today: cascade.ask builds the request
   from the frames (the HTTP call is intercepted), serving/d3/model.py receives it, and d3_runtime prepares it up to the
   point where the backbone would run. The backbone inputs must be identical: token ids, image placeholder counts,
   pixel values, image grids, and the position the readout reads.
2. A tiny randomly initialized Qwen3.5 backbone stands in for the 27B weights: the training forward pass must give the
   same probabilities as d3_runtime.D3.system_one, a LoRA step must train only adapters, and the merged package written
   by save_package must pass the runtime's package check and give the adapted model's probabilities when loaded by D3.

Both need the d3 package's non-weight files (D3_PACKAGE_DIR, default $RECON_DATA_ROOT/d3_package); the first also needs
the FLAME 3 frames and their 1280 copies under RECON_DATA_ROOT. Without them the tests skip.
"""
import base64
import importlib.util
import json
import os
import random
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))
PACKAGE = Path(os.environ.get("D3_PACKAGE_DIR", DATA / "d3_package"))
NEEDED = ("d3_runtime.py", "d3_format.py", "decision_config.json", "tokenizer.json", "tokenizer_config.json",
          "chat_template.jinja", "preprocessor_config.json", "config.json", "model.safetensors.index.json")
HAVE_PACKAGE = all((PACKAGE / n).is_file() for n in NEEDED)
HAVE_FRAMES = (DATA / "flame3_nadir_prepped/crop1280").is_dir() and (DATA / "florida_celsius").is_dir()
needs_package = pytest.mark.skipif(not HAVE_PACKAGE, reason=f"needs the d3 non-weight files in {PACKAGE}")
needs_frames = pytest.mark.skipif(not HAVE_FRAMES, reason="needs the FLAME 3 frames and 1280 copies under RECON_DATA_ROOT")

IMAGE_PAD = 248056
ASSISTANT_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def train_d3():
    return load("d3_sft_train", ROOT / "training/d3-sft/train_d3.py")


@pytest.fixture(scope="module")
def renderer():
    return train_d3().Renderer(PACKAGE)


# ---------------- serving path up to the backbone ----------------

class Captured(Exception):
    def __init__(self, inputs):
        self.inputs = inputs


def serving_runtime(R):
    """A d3_runtime.D3 with everything D3.__init__ sets except the weights. Its image_embeddings (the first step that
    needs weights) raises with the exact inputs the server would give the backbone."""
    import torch
    from transformers import AutoTokenizer

    d3 = object.__new__(R.D3)
    d3.torch, d3.root = torch, PACKAGE
    d3.config = json.loads((PACKAGE / "decision_config.json").read_text())
    d3.prompt, d3.attention_mode = d3.config["prompt"], d3.config["attention_mode"]
    d3.temperature, d3.readout_dtype = float(d3.config["temperature"]), d3.config["readout_dtype"]
    d3.max_length, d3.batch_size, d3.permutation_average, d3.model_name = None, R.DEFAULT_BATCH_SIZE, False, "d3"
    d3.tokenizer = AutoTokenizer.from_pretrained(str(PACKAGE))
    d3.tokenizer.padding_side = "left"
    d3.codes, d3.token_ids = R.answer_codes(d3.tokenizer)
    d3.pad_id = d3.tokenizer.pad_token_id
    d3.device = torch.device("cpu")
    d3.processor = R.load_processor(PACKAGE)
    d3.image_unavailable, d3.video_unavailable = None, "not used here"
    d3.fast, d3.fast_skipped = None, "not a ROCm GPU"
    d3.encoder = object()  # noncausal checkpoints take the PromptEncoder branch of image_logits

    def capture(inputs):
        raise Captured({k: v.clone() for k, v in inputs.items()})

    d3.image_embeddings = capture
    return d3


def serving_model(monkeypatch, d3):
    """serving/d3/model.py's Model with the runtime above in place of the loaded one (fastapi stubbed)."""
    fastapi = types.ModuleType("fastapi")
    responses = types.ModuleType("fastapi.responses")

    class JSONResponse:
        def __init__(self, status_code, content):
            self.status_code, self.content = status_code, content

    responses.JSONResponse = JSONResponse
    monkeypatch.setitem(sys.modules, "fastapi", fastapi)
    monkeypatch.setitem(sys.modules, "fastapi.responses", responses)
    module = load("serving_d3_model", ROOT / "serving/d3/model.py")
    m = module.Model()
    m._model, m._lock = d3, threading.Lock()
    return m


class FakeResponse:
    status_code = 200

    def json(self):
        return {"answers": {"status": {"type": "choice", "choice": "fire",
                                       "probabilities": {"fire": 1.0, "smoke_only": 0.0, "none": 0.0, "unclear": 0.0}},
                            "fire_visible": {"type": "noul", "noul": 1.0}}, "usage": {}}


def served_inputs(monkeypatch, model, seq, det):
    """cascade.ask in the full1280 view (as the gateway and gate_eval.py --res 1280 call it) with the HTTP call routed
    into the serving model."""
    from recon_gateway import cascade
    seen = {}

    def post(url, headers=None, json=None, timeout=None):
        seen["body"] = json
        out = model.predict(json)
        assert not hasattr(out, "status_code"), getattr(out, "content", out)
        raise AssertionError("the serving path ran past the backbone stub")

    def post_capturing(*a, **k):
        try:
            post(*a, **k)
        except Captured as c:
            seen["inputs"] = c.inputs
        return FakeResponse()

    monkeypatch.setenv("RECON_D3_URL", "http://d3.test")
    monkeypatch.setattr(cascade.requests, "post", post_capturing)
    cascade.ask("d3", seq, det, headers={}, view="full1280")
    return seen["body"], seen["inputs"]


# ---------------- three real rows ----------------

@pytest.fixture(scope="module")
def real_rows(tmp_path_factory):
    """A plot 1 during-burn fire window with thermal facts, the same window RGB-only, and a plot 1 pre-burn window."""
    P = load("d3_sft_prepare_rows", ROOT / "training/d3-sft/prepare_rows.py")
    G = P.install()
    out = tmp_path_factory.mktemp("rows")
    train, _, _ = G.split_frames()
    fl = train["florida plot1"]
    fire_w = next(w for w in G.windows(fl[fl.phase == "duringburn"], G.STRIDE)
                  if G.label(w) == "fire" and all(t is not None for t in w.tiff))
    none_w = next(w for w in G.windows(fl[fl.phase == "preburn"], G.STRIDE) if G.label(w) == "none")
    plain = G.draw_params(random.Random(0), 0)
    rows = [("fire_thermal", fire_w, "fire", True), ("fire_rgb", fire_w, "fire", False), ("none", none_w, "none", False)]
    built = {rid: (P.d3_row(out, rid, w, lab, th, plain), w, th) for rid, w, lab, th in rows}
    return G, out, built


@needs_package
@needs_frames
@pytest.mark.parametrize("rid", ["fire_thermal", "fire_rgb", "none"])
def test_training_and_serving_give_the_backbone_identical_inputs(rid, real_rows, renderer, monkeypatch):
    import torch
    from recon_gateway import cascade
    from recon_gateway.sequence import Frame, Sequence

    G, out, built = real_rows
    row, w, with_thermal = built[rid]
    R = renderer.R
    assert ("thermal camera covers" in row["state"]) == with_thermal
    assert row["questions"] == cascade.questions() and row["question_id"] == "status"

    # training path
    enc = renderer.encode(row, out)
    ids = enc["inputs"]["input_ids"][0]

    # serving path: the client builds the request from the 1280 frames, the server prepares it
    d3 = serving_runtime(R)
    seq = Sequence(id="S", frames=[Frame(id=f"f{i + 1:02d}", rgb_path=Path(p), hires_path=Path(p), t=float(i))
                                   for i, p in enumerate(w.rgb)])
    det = G.det_like(w, with_thermal)
    body, inputs = served_inputs(monkeypatch, serving_model(monkeypatch, d3), seq, det)

    # same request content: state text, questions, and the same decoded pixels for every frame (the client's JPEG
    # also carries the source file's comment segment, which decoders ignore)
    assert body["state"] == row["state"]
    assert body["questions"] == row["questions"]
    for m, url in zip(row["media"], body["images"]):
        sent = R.load_image(url, strict=True)
        stored = R.load_image(str(out / m["path"]))
        assert sent.size == stored.size == (m["w"], m["h"]) == (1280, 1024)
        assert np.array_equal(np.asarray(sent), np.asarray(stored))

    # the server batches the request's questions (status, fire_visible) left-padded; status is row 0
    assert list(body["questions"]) == ["status", "fire_visible"]
    mask = inputs["attention_mask"]
    served_ids = inputs["input_ids"][0][mask[0].bool()]
    assert bool(mask[0].all()), "status is the longest prompt of the request, so it is served without padding"
    assert torch.equal(served_ids, ids)
    assert torch.equal(inputs["mm_token_type_ids"][0][mask[0].bool()], enc["inputs"]["mm_token_type_ids"][0])
    n = len(row["media"])
    assert torch.equal(inputs["image_grid_thw"][:n], enc["inputs"]["image_grid_thw"])
    assert torch.equal(inputs["pixel_values"][: enc["inputs"]["pixel_values"].shape[0]], enc["inputs"]["pixel_values"])

    # 1280 x 1024 frames: 64 x 80 patches of 16 px, merged 2 x 2, so 1280 placeholder tokens per frame
    assert enc["inputs"]["image_grid_thw"].tolist() == [[1, 64, 80]] * n
    assert int((ids == IMAGE_PAD).sum()) == n * 1280
    assert R.visual_tokens(renderer.processor.image_processor, 1280, 1024) == 1280

    # prompt structure: images before the text, thinking off, readout at the last position
    text = enc["text"]
    assert text.count("<|vision_start|><|image_pad|><|vision_end|>") == n
    assert text.index("<|vision_end|>State:\n") > text.index("<|im_start|>user\n")
    assert text.endswith(ASSISTANT_TAIL)
    tail = renderer.processor.tokenizer(ASSISTANT_TAIL, add_special_tokens=False)["input_ids"]
    assert ids[-len(tail):].tolist() == tail
    assert int(served_ids[-1]) == int(ids[-1])  # the server reads hidden[:, -1] of the left-padded batch

    # answer codes: the same 255 codes and token ids on both sides; the status options are A..D in criteria order
    assert renderer.codes == d3.codes and renderer.token_ids == d3.token_ids
    assert renderer.codes[:4] == ["A", "B", "C", "D"] and renderer.token_ids[:4] == [32, 33, 34, 35]
    assert enc["keys"] == ["fire", "smoke_only", "none", "unclear"] and enc["count"] == 4
    for code, key in zip("ABCD", enc["keys"]):
        assert f"\n{code}: {key}: " in text
    assert enc["target"] == {"fire": 0, "none": 2}[row["meta"]["label"]]

    print(f"{rid}: {ids.shape[0]} tokens ({n} x 1280 image tokens), served batch width {mask.shape[1]}, "
          f"fire_visible padding {int((~mask[1].bool()).sum())}, target code {renderer.codes[enc['target']]}")


# ---------------- tiny backbone: numerics, LoRA step, merged package ----------------

def tiny_package(dst):
    """A d3 package with a 4-layer Qwen3.5 backbone (3 Gated DeltaNet + 1 full attention) and a 1-block vision tower,
    random weights in BF16, two shards, the real tokenizer, processor, chat template and runtime files."""
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    dst.mkdir(parents=True)
    cfg = json.loads((PACKAGE / "config.json").read_text())
    cfg["text_config"].update(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                              layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2,
                              num_key_value_heads=1, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
                              linear_num_key_heads=2, linear_num_value_heads=4)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [2, 1, 1]
    cfg["vision_config"].update(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)
    (dst / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    model = Qwen3_5Model(Qwen3_5Config.from_pretrained(str(dst))).to(torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2 and "embed" not in name:
                p.normal_(0, 0.15)  # larger than the default init so the answer probabilities are not all equal
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    keys = sorted(state)
    shards = {"model-00001-of-00002.safetensors": keys[: len(keys) // 2],
              "model-00002-of-00002.safetensors": keys[len(keys) // 2:]}
    weight_map = {}
    for shard, names in shards.items():
        save_file({k: state[k] for k in names}, str(dst / shard), metadata={"format": "pt"})
        weight_map.update({k: shard for k in names})
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in state.values())}, "weight_map": weight_map}))
    save_file({"weight": torch.randn(255, 64) * 0.5}, str(dst / "readout.safetensors"))
    for p in PACKAGE.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in (
                "config.json", "model.safetensors.index.json", "MODEL_MANIFEST.json"):
            (dst / p.name).write_bytes(p.read_bytes())
    return dst


def small_row(tmp):
    from recon_gateway import cascade
    rng = np.random.default_rng(0)
    media = []
    for k in range(2):
        rel = Path("img/r0") / f"{k + 1}.jpg"
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rng.random((256, 320, 3)) * 255).astype(np.uint8)).save(tmp / rel, quality=90)
        media.append({"type": "image", "path": str(rel), "h": 256, "w": 320})
    state = "2 aerial frames from one drone flight, in time order. No thermal camera data is available."
    return {"id": "r0", "state": state, "media": media, "questions": cascade.questions(), "question_id": "status",
            "target": {"fire": 1.0}, "meta": {"label": "fire", "thermal_in_state": False}}


def served_probs(R, package, row, rows_dir, verify):
    d3 = R.D3.from_pretrained(str(package), device="cpu", verify=verify, local_files_only=True)
    urls = ["data:image/jpeg;base64," + base64.b64encode((rows_dir / m["path"]).read_bytes()).decode()
            for m in row["media"]]
    answer = d3.system_one(state=row["state"], questions=row["questions"],
                           images=d3.load_images(urls, strict=True))["answers"]["status"]
    return [answer["probabilities"][k] for k in row["questions"]["status"]["criteria"]], d3


@needs_package
def test_tiny_backbone_training_path_matches_the_runtime_and_merges_into_a_servable_package(tmp_path):
    import torch
    from safetensors import safe_open

    T = train_d3()
    tiny = tiny_package(tmp_path / "tiny")
    row = small_row(tmp_path)
    renderer = T.Renderer(tiny)
    R = renderer.R
    gate = T.Gate(renderer, "cpu")

    # untouched: the training forward pass gives the server's probabilities
    enc = renderer.encode(row, tmp_path)
    with torch.no_grad():
        ours = gate.option_log_probs(enc).exp().tolist()
    served, d3 = served_probs(R, tiny, row, tmp_path, "none")
    assert d3.fast is None and d3.encoder is not None  # the plain noncausal path, as on an NVIDIA GPU
    assert max(abs(a - b) for a, b in zip(ours, served)) < 1e-4, (ours, served)
    assert max(ours) - min(ours) > 1e-3  # the check is not vacuous

    # one LoRA step: only adapters receive gradients, the vision tower and readout are untouched
    lora = gate.add_lora(r=4, alpha=8)
    assert all(n.startswith("language_model.layers.") for n in lora)
    kinds = {n.split(".")[-1] for n in lora}
    assert kinds == {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                     "gate_proj", "up_proj", "down_proj"}
    readout_before = gate.readout.clone()
    with torch.no_grad():
        for m in lora.values():
            m.lora_B["default"].weight.normal_(0, 0.01)  # peft starts B at zero; make the adapters matter
    gate.train_mode(gradient_checkpointing=True)
    layers = gate.backbone.language_model.layers
    assert all(layer.gradient_checkpointing and layer.training for layer in layers)
    assert not gate.backbone.visual.training
    loss, ce, brier = T.loss_terms(gate.option_log_probs(enc), enc["target"], 1.0)
    loss.backward()
    grads = {n: p.grad for n, p in gate.backbone.named_parameters() if p.grad is not None}
    assert grads and all("lora_" in n for n in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads.values())
    torch.optim.SGD(gate.trainable(), lr=1e-3).step()
    gate.eval_mode()
    assert torch.equal(gate.readout, readout_before)
    with torch.no_grad():
        adapted = gate.option_log_probs(enc).exp().tolist()
    assert max(abs(a - b) for a, b in zip(adapted, ours)) > 1e-3

    # merged package: same shards and keys, only adapted tensors changed, package check passes, D3 serves it
    final = tmp_path / "ft" / "final"
    changed = T.save_package(gate, tiny, final, "tiny-ft", {"recipe": "test"})
    assert sorted(changed) == sorted(n + ".weight" for n in lora)
    assert sorted(p.name for p in final.glob("*.safetensors")) == sorted(p.name for p in tiny.glob("*.safetensors"))
    for shard in tiny.glob("model-*.safetensors"):
        with safe_open(str(shard), "pt") as a, safe_open(str(final / shard.name), "pt") as b:
            assert sorted(a.keys()) == sorted(b.keys())
            for k in a.keys():
                base, saved = a.get_tensor(k), b.get_tensor(k)
                assert saved.dtype == base.dtype and saved.shape == base.shape, k
                if k in changed:  # W + scaling * B @ A in FP32, rounded once to BF16
                    with torch.no_grad():
                        want = (base.float() + gate.delta(k.removesuffix(".weight"))).to(base.dtype)
                    assert torch.equal(saved, want) and not torch.equal(saved, base), k
                else:
                    assert torch.equal(saved, base), k
    R.verify_package(final, "full")
    for name in ("d3_runtime.py", "d3_format.py", "d3_fast.py", "modeling_d3.py", "decision_config.json",
                 "tokenizer.json", "chat_template.jinja", "preprocessor_config.json", "readout.safetensors"):
        assert (final / name).read_bytes() == (tiny / name).read_bytes(), name
    merged, d3 = served_probs(R, final, row, tmp_path, "fast")
    assert d3.model_name == "tiny-ft"
    # the merged package through the training path gives what the runtime serves from it
    gate_merged = T.Gate(T.Renderer(final), "cpu")
    with torch.no_grad():
        merged_ours = gate_merged.option_log_probs(T.Renderer(final).encode(row, tmp_path)).exp().tolist()
    assert max(abs(a - b) for a, b in zip(merged_ours, merged)) < 1e-4, (merged_ours, merged)
    # merging moved the answer the way the adapters did; what is left is the BF16 rounding of W + delta, which this
    # random tiny model (weights 7x the usual scale, every weight adapted) amplifies far more than d3 would
    assert max(abs(a - b) for a, b in zip(merged, ours)) > 1e-2
    assert max(abs(a - b) for a, b in zip(merged, adapted)) < 0.25 * max(abs(a - b) for a, b in zip(adapted, ours))
    print(f"max |merged - adapted| {max(abs(a - b) for a, b in zip(merged, adapted)):.2e}; "
          f"max |adapted - untouched| {max(abs(a - b) for a, b in zip(adapted, ours)):.2e}; "
          f"max |training - served| untouched {max(abs(a - b) for a, b in zip(ours, served)):.2e}, "
          f"merged {max(abs(a - b) for a, b in zip(merged_ours, merged)):.2e}")
    print(f"untouched {np.round(ours, 4)} served {np.round(served, 4)}; adapted {np.round(adapted, 4)} "
          f"merged and served {np.round(merged, 4)}")
