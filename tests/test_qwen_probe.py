"""
CPU checks for the Qwen3.8-27B flames-probe LoRA recipe (training/qwen-probe) that need no model weights.

1. The rows carry what the deeper look sends: cascade.deep_look is run on a small window with the HTTP client stubbed,
   and its flames_visible requests must equal the rows' system text, user text and request parameters.
2. deploy/assemble.py refuses probe rows whose prompt no longer matches the deeper look.
3. With the checkpoint's non-weight files (QWEN_META_DIR, default $RECON_DATA_ROOT/qwen38_meta): three real rows
   rendered by the training path give the same token ids, image placeholders and pixel values as the request
   tools.decide builds, rendered the way vLLM 0.31.0 renders it; "A" and "B" are single tokens; the LoRA targets of
   the full-size model (built on the meta device) all exist in the Hub index; and a tiny random model of the same class
   with the real tokenizer and processor trains one LoRA step, merges, exports in the Hub layout, reloads and gives the
   adapted model's probabilities.
Without the files (or the frames under RECON_DATA_ROOT) those tests skip.
"""
import base64
import importlib.util
import io
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))
QWEN = Path(os.environ.get("QWEN_META_DIR", DATA / "qwen38_meta"))
NEEDED = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json")
HAVE_META = all((QWEN / n).is_file() for n in NEEDED)
HAVE_FRAMES = (DATA / "flame3_nadir_prepped/crop").is_dir() and (DATA / "flame3_cv").is_dir()
needs_meta = pytest.mark.skipif(not HAVE_META, reason=f"needs the Qwen3.8-27B non-weight files in {QWEN}")
needs_frames = pytest.mark.skipif(not HAVE_FRAMES, reason="needs the FLAME 3 frames under RECON_DATA_ROOT")

IMAGE_PAD = 248056
ASSISTANT_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QUESTION_TEXT = "Are flames or glowing fire visible in this aerial image?\nA. yes\nB. no\nAnswer with only the letter."


def load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def prep():
    return load("qwen_probe_prepare_rows", ROOT / "training/qwen-probe/prepare_rows.py")


def trainer():
    return load("qwen_probe_train", ROOT / "training/qwen-probe/train_qwen_probe.py")


# ---------------- 1. the rows carry what the deeper look sends ----------------

def test_deep_look_sends_the_rows_prompt(tmp_path, monkeypatch):
    from recon_gateway import agent, cascade
    from recon_gateway.prompts import WATCH_FOR
    from recon_gateway.sequence import Frame, Sequence

    P = prep()
    frames = []
    for i in range(3):
        p = tmp_path / f"f{i}.jpg"
        Image.fromarray((np.random.default_rng(i).random((512, 640, 3)) * 255).astype(np.uint8)).save(p, quality=95)
        frames.append(Frame(id=f"plot2_duringburn_{i:04d}", rgb_path=p, t=5.0 * i))
    calls = []

    class FakeEndpoints:
        h = {}

        def __init__(self, llm_model=None, run_tag=None):
            self.llm_model = llm_model

        def chat(self, messages, **kw):
            calls.append((messages, kw))
            if "tools" in kw or "response_format" in kw:
                raise RuntimeError("stop after the image probes")
            return {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "A", "logprob": 0.0}]}]}}]}

    det = {"units": {}, "frames": [], "detector_fire_frames": 0, "clip_fire_frames": 0, "thermal_frames": 0,
           "thermal_fire_frames": 0, "disagreements": []}
    monkeypatch.setattr(agent.T, "Endpoints", FakeEndpoints)
    monkeypatch.setattr(agent.T, "detect_fire", lambda ep, seq, cache: det)
    first = {"status": "fire", "status_probabilities": {"fire": 0.6}, "p_fire_visible": 0.5, "top_p": 0.6}
    out = cascade.deep_look(Sequence(id="S", frames=frames), first, "groundhog_ft_tiles")
    assert out["status"] == "indeterminate" and len(out["failed_attempts"]) == 1 + cascade.RETRIES

    flames = [(m, kw) for m, kw in calls if kw.get("max_tokens") == 1 and m[-1]["content"][1]["text"].startswith(
        "Are flames")]
    assert len(flames) == 3 * (1 + cascade.RETRIES)  # probe_all: every frame, on every attempt
    system, text, params = P.prompt()
    assert system == WATCH_FOR == P.deep_look_system()
    assert text == QUESTION_TEXT
    for (messages, kw), f in zip(flames[:3], frames):
        assert messages == P.served_request(f.rgb_b64(max_side=640))[0]
        assert messages[0] == {"role": "system", "content": system}
        assert messages[1]["content"][1] == {"type": "text", "text": text}
        assert messages[1]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64," + f.rgb_b64(max_side=640)
        assert kw == params == {"max_tokens": 1, "logprobs": True, "top_logprobs": 20}
    assert P.target_letter(1) == "A" and P.target_letter(0) == "B"


def test_training_scores_with_the_gateways_score_options():
    from recon_gateway import tools
    T = trainer()
    t = T.gateway_tools()
    assert t.__file__ == str(ROOT / "src/recon_gateway/tools.py")
    assert T.CHOICES == tools.QUESTION_BANK["flames_visible"][1]
    assert {tools.LETTERS[i]: c for i, c in enumerate(T.CHOICES)} == T.LETTERS
    sample = [{"token": "A", "logprob": math.log(0.5)}, {"token": " A", "logprob": math.log(0.1)},
              {"token": "B.", "logprob": math.log(0.3)}, {"token": "Based", "logprob": math.log(0.05)}]
    assert t.score_options(sample, T.CHOICES) == tools.score_options(sample, T.CHOICES)
    assert T.step_sizes(2024, 16, 1)[-1] == 8 and len(T.step_sizes(2024, 16, 1)) == 127
    assert T.lr_lambda(127, 0.03)[1] == 4


def test_gateway_turns_thinking_off_for_qwen_routes():
    import yaml
    cfg = yaml.safe_load((ROOT / "gateway/litellm/config.example.yaml").read_text())
    routes = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
    for name in ("qwen38-27b-bf16", "qwen38-27b-probe-lora"):
        assert routes[name]["model"] == "openai/Qwen/Qwen3.8-27B"
        assert routes[name]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_probe_deployment_is_the_bf16_deployment_with_other_weights():
    import yaml
    bf16 = yaml.safe_load((ROOT / "deploy/models/llm-qwen38-27b-bf16/config.yaml").read_text())
    probe = yaml.safe_load((ROOT / "deploy/models/llm-qwen38-27b-probe-lora/config.yaml").read_text())
    cmd0, cmd1 = bf16["docker_server"]["start_command"].split(), probe["docker_server"]["start_command"].split()
    assert cmd0[:2] == cmd1[:2] == ["vllm", "serve"] and cmd0[2] == "/models/qwen38"
    assert cmd1[2] == "/models/training_checkpoints/TRAINING_JOB_ID/rank-0/qwen-probe/final"
    assert cmd0[3:] == cmd1[3:]  # same flags, same served name Qwen/Qwen3.8-27B
    ref = probe["training_checkpoints"]["artifact_references"][0]
    assert ref["training_job_id"] == "TRAINING_JOB_ID" and ref["paths"] == ["rank-0/qwen-probe/final"]
    assert "weights" not in probe
    for key in ("base_image", "resources", "runtime", "model_metadata"):
        assert probe[key] == bf16[key], key
    assert {k: v for k, v in probe["docker_server"].items() if k != "start_command"} == \
        {k: v for k, v in bf16["docker_server"].items() if k != "start_command"}


def test_experiment_scripts_import_without_network_and_read_the_recorded_gate(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("no request on import"))
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("no request on import"))
    E = load("qwen_probe_eval", ROOT / "experiments/qwen-probe/probe_eval.py")
    D = load("qwen_deep_look_eval", ROOT / "experiments/qwen-probe/deep_look_eval.py")
    assert E.routes() == D.routes() == ["qwen38-27b-bf16", "qwen38-27b-probe-lora"]
    assert E.log_odds([["B", -0.1], ["A", -2.3], [" B", -9.0]]) == pytest.approx(-2.2)
    firsts, dets = D.first_answers(), D.measurements()
    seqs = json.loads((ROOT / "experiments/gateway-model-trials/sequences.json").read_text())
    assert {s["id"] for s in seqs} <= set(firsts) and {s["id"] for s in seqs} <= set(dets)
    f = firsts["FL-B_plot2_smallfire_thermal"]
    assert set(f) >= {"status", "status_probabilities", "top_p", "p_fire_visible"} and f["decider"] == "groundhog_ft_tiles"
    assert D.right("fire", "fire") and D.right("smoke only", "no_fire") and not D.right("indeterminate", "fire")


def test_probe_summary_and_metrics(tmp_path, monkeypatch):
    E = load("qwen_probe_eval", ROOT / "experiments/qwen-probe/probe_eval.py")
    T = trainer()
    assert T.auroc([0.9, 0.8, 0.1, 0.8], [1, 1, 0, 0]) == pytest.approx(0.875)
    m = T.binary_metrics([0.9, None, 0.2, 0.7], [1, None, 0, 1], [1, 1, 0, 0], [2.0, 0.0, -1.0, 1.0])
    assert m["accuracy"] == 0.5 and m["no_answer"] == 1 and m["false_alarms"] == 1 and m["rows_scored"] == 3
    assert m["balanced_accuracy"] == 0.5 and m["auroc"] == 1.0  # AUROC over the 3 rows with a probability
    monkeypatch.setattr(E, "RES", tmp_path)
    monkeypatch.setattr(E, "OUT", tmp_path / "probes.jsonl")
    monkeypatch.setattr(E, "SUMMARY", tmp_path / "probes_summary.json")
    rows = []
    for route, flip in (("base", False), ("lora", True)):
        for k, (y, small) in enumerate(((1, True), (1, False), (0, False))):
            yes = (y == 1) if (flip or k != 0) else False  # base misses the small fire
            top = [["A", -0.1], ["B", -2.4]] if yes else [["B", -0.1], ["A", -2.4]]
            rows.append({"route": route, "uid": f"u{k}", "ok": True, "source": "s", "plot": "p", "phase": "x", "y": y,
                         "hot_fraction": 0.001, "small_hot": small, "p_yes": 0.9 if yes else 0.1,
                         "answer": "yes" if yes else "no", "coverage": 1.0, "raw_top_logprobs": top})
    (tmp_path / "probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = E.summarize(["base", "lora"])
    assert out["routes"]["base"]["small fire"]["recall_fire"] == 0.0
    assert out["routes"]["lora"]["small fire"]["recall_fire"] == 1.0
    assert out["paired"] == {"frames": 3, "right with base only": 0, "right with lora only": 1}


# ---------------- 2. assemble refuses drifted rows ----------------

def write_rows(d, rows):
    for name in ("train", "test"):
        with open(d / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")


def test_assemble_refuses_probe_rows_that_drift(tmp_path):
    A = load("deploy_assemble", ROOT / "deploy/assemble.py")
    system, text, params = prep().prompt()
    (tmp_path / "img").mkdir()
    Image.new("RGB", (640, 512)).save(tmp_path / "img/a.jpg")
    row = {"id": "r", "question_key": "flames_visible", "system": system, "user_text": text, "params": params,
           "image": "img/a.jpg", "w": 640, "h": 512, "target": "A", "meta": {"label": "fire", "y": 1}}
    write_rows(tmp_path, [row])
    A.check_rows_match_the_gate(tmp_path, "qwen-probe")
    for change in ({"user_text": text.replace("aerial", "drone")}, {"system": None}, {"system": system + " "},
                   {"target": "B"}, {"question_key": "smoke_visible"}, {"params": {**params, "top_logprobs": 5}},
                   {"image": "img/missing.jpg"}):
        write_rows(tmp_path, [{**row, **change}])
        with pytest.raises(SystemExit):
            A.check_rows_match_the_gate(tmp_path, "qwen-probe")
    write_rows(tmp_path, [row])
    for job in ("groundhog-sft", "d3-sft"):
        with pytest.raises(SystemExit):
            A.check_rows_match_the_gate(tmp_path, job)
    assert "qwen-probe" in A.ROW_JOBS and "qwen-probe" in A.TRAINING and A.kind("qwen-probe") == "qwen-probe"


# ---------------- 3a. real rows: training render == vLLM render ----------------

def vllm_render(tokenizer, image_processor, messages, chat_template_kwargs, content_format="openai"):
    """The served request as vLLM 0.31.0 turns it into model inputs, written out from its source:
    - content format "openai" (vllm/renderers/hf.py:_detect_content_format finds the template's loop over message
      content inside its render_content macro); string content becomes one text part (chat_utils.py:2020-2021), a
      text part stays a text dict (chat_utils.py:1909-1914), an image_url part becomes {"type": "image"}
      (chat_utils.py:1987-1992). With "string" the parts are joined into one string with the image placeholder in
      front and a "\\n" separator (chat_utils.py:1568-1622), shown here only to prove the format matters;
    - the template is applied by the tokenizer, tokenized, return_dict=False (renderers/hf.py:816-830);
    - each <|image_pad|> is expanded to the image's merged patch count by the multimodal processor."""
    conversation, images = [], []
    for m in messages:
        parts = [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else m["content"]
        out, texts, n_img = [], [], 0
        for p in parts:
            if p["type"] == "text":
                out.append({"type": "text", "text": p["text"]})
                texts.append(p["text"])
            else:
                head, data = p["image_url"]["url"].split(",", 1)
                assert head == "data:image/jpeg;base64"
                im = Image.open(io.BytesIO(base64.b64decode(data)))
                assert im.getexif().get(0x0112) is None  # no orientation tag: vLLM's exif_transpose leaves it alone
                images.append(im.convert("RGB"))
                out.append({"type": "image"})
                n_img += 1
        if content_format == "string":
            body = "\n".join(texts)
            out = "\n".join(["<|vision_start|><|image_pad|><|vision_end|>"] * n_img + ([body] if body else []))
        conversation.append({"role": m["role"], "content": out})
    ids = tokenizer.apply_chat_template(conversation, tokenize=True, return_dict=False, add_generation_prompt=True,
                                        **chat_template_kwargs)
    pix = image_processor(images=images, return_tensors="pt")
    merge = image_processor.merge_size ** 2
    counts = iter(int(g.prod()) // merge for g in pix["image_grid_thw"])
    expanded = []
    for t in ids:
        expanded.extend([IMAGE_PAD] * next(counts) if t == IMAGE_PAD else [t])
    return expanded, pix, images


@pytest.fixture(scope="module")
def real_rows(tmp_path_factory):
    """A plot 1 during-burn fire frame, a plot 1 pre-burn frame (both training, copy 0) and a Sycan test-group frame."""
    P = prep()
    G = P.groundhog()
    out = tmp_path_factory.mktemp("rows")
    train_f, held_f, _ = P.labeled_frames()
    picks = {"florida_fire": next(f for f in train_f if f["plot"] == "plot1" and f["phase"] == "duringburn" and f["y"] == 1),
             "florida_preburn": next(f for f in train_f if f["plot"] == "plot1" and f["phase"] == "preburn"),
             "sycan": next(f for f in held_f if f["source"] == "sycan test groups")}
    system, text, params = P.prompt()
    plain = G.draw_params(random.Random(0), 0)
    return out, {k: (P.frame_row(out, k, f, plain, system, text, params), f) for k, f in picks.items()}


@needs_meta
@needs_frames
@pytest.mark.parametrize("rid", ["florida_fire", "florida_preburn", "sycan"])
def test_training_render_equals_the_vllm_render_of_the_served_request(rid, real_rows):
    import torch
    from recon_gateway import tools
    from recon_gateway.sequence import Frame

    P, T = prep(), trainer()
    out, built = real_rows
    row, f = built[rid]
    renderer = T.Renderer(QWEN)
    enc = renderer.encode(row, out)
    ids = enc["inputs"]["input_ids"][0]

    # the served request: tools.decide on the frame file itself, as the deeper look calls it
    rec = P._Recorder()
    tools.decide(rec, Frame(id="f01", rgb_path=Path(f["rgb"])), ["flames_visible"], system=P.deep_look_system())
    (messages, params), = rec.calls
    assert messages == T.request_messages(row, out)  # copy 0 is the served JPEG byte for byte
    url = messages[-1]["content"][0]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == (out / row["image"]).read_bytes()

    proc = renderer.processor
    served_ids, pix, images = vllm_render(proc.tokenizer, proc.image_processor, messages, {"enable_thinking": False})
    assert images[0].size == (640, 512) == (row["w"], row["h"])
    assert served_ids == ids.tolist()
    assert torch.equal(pix["image_grid_thw"], enc["inputs"]["image_grid_thw"])
    assert torch.equal(pix["pixel_values"], enc["inputs"]["pixel_values"])

    # 640 x 512: 32 x 40 patches of 16 px, merged 2 x 2, so 320 image tokens
    assert enc["inputs"]["image_grid_thw"].tolist() == [[1, 32, 40]]
    assert int((ids == IMAGE_PAD).sum()) == 320
    text = enc["text"]
    assert text.startswith("<|im_start|>system\n" + row["system"] + "<|im_end|>\n<|im_start|>user\n"
                           "<|vision_start|><|image_pad|><|vision_end|>" + QUESTION_TEXT + "<|im_end|>\n")
    assert text.endswith(ASSISTANT_TAIL) and "Reasoning effort" not in text

    # the format and the thinking flag both matter: either change gives other tokens
    assert vllm_render(proc.tokenizer, proc.image_processor, messages, {"enable_thinking": False}, "string")[0] != served_ids
    assert vllm_render(proc.tokenizer, proc.image_processor, messages, {})[0] != served_ids

    # the answer letters are single tokens; score_options also counts " A", "A." and the like
    tok = proc.tokenizer
    assert renderer.letter_ids == {"A": 32, "B": 33}
    assert [tok.decode([32]), tok.decode([33])] == ["A", "B"]
    assert tok.encode(" A", add_special_tokens=False) == [357] and tok.decode([357]).strip() == "A"
    assert enc["target"] == {1: 32, 0: 33}[f["y"]] and row["target"] == {1: "A", 0: "B"}[f["y"]]
    print(f"{rid}: {ids.shape[0]} tokens, 320 image tokens, target {row['target']} (id {enc['target']})")


# ---------------- 3b. the full-size model's LoRA targets ----------------

@needs_meta
def test_lora_targets_of_the_full_model_are_in_the_hub_index():
    import torch
    from collections import Counter
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import AutoConfig

    T = trainer()
    cls = T.model_class(QWEN)
    assert cls.__name__ == "Qwen3_5ForConditionalGeneration"
    with torch.device("meta"):
        model = cls(AutoConfig.from_pretrained(str(QWEN)))
    inject_adapter_in_model(LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=T.LORA_TARGETS), model)
    lora = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})]
    weight_map = json.loads((QWEN / "model.safetensors.index.json").read_text())["weight_map"]
    assert all(n + ".weight" in weight_map for n in lora)
    assert Counter(n.split(".")[-1] for n in lora) == {
        "q_proj": 16, "k_proj": 16, "v_proj": 16, "o_proj": 16, "in_proj_qkv": 48, "in_proj_z": 48, "in_proj_a": 48,
        "in_proj_b": 48, "out_proj": 48, "gate_proj": 64, "up_proj": 64, "down_proj": 64}
    assert sum(p.numel() for n, p in model.named_parameters() if "lora_" in n) == 116_727_808
    # every model weight has its Hub key; the Hub's only extra tensors are the multi-token-prediction head
    names = {n.replace(".base_layer", "") for n, _ in model.named_parameters() if "lora_" not in n}
    assert names <= set(weight_map)
    assert {k.split(".")[0] for k in set(weight_map) - names} == {"mtp"}


# ---------------- 3c. tiny model: LoRA step, merge, Hub layout, reload ----------------

def tiny_checkpoint(dst):
    """A Hub-layout checkpoint of the same class: 3 Gated DeltaNet layers and 1 full-attention layer, one vision block,
    random BF16 weights in two shards, a stand-in multi-token-prediction tensor, the real tokenizer, processor and
    chat template."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig

    T = trainer()
    dst.mkdir(parents=True)
    cfg = json.loads((QWEN / "config.json").read_text())
    cfg["text_config"].update(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                              layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2,
                              num_key_value_heads=1, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
                              linear_num_key_heads=2, linear_num_value_heads=4)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [2, 1, 1]
    cfg["vision_config"].update(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)
    (dst / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    model = T.model_class(dst)(AutoConfig.from_pretrained(str(dst))).to(torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2 and "embed" not in name:
                p.normal_(0, 0.15)  # larger than the default init so the answer probabilities differ
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    state["mtp.fc.weight"] = torch.randn(64, 128).to(torch.bfloat16)
    keys = sorted(state)
    shards = {"model-00001-of-00002.safetensors": keys[: len(keys) // 2],
              "model-00002-of-00002.safetensors": keys[len(keys) // 2:]}
    weight_map = {}
    for shard, names in shards.items():
        save_file({k: state[k] for k in names}, str(dst / shard), metadata={"format": "pt"})
        weight_map.update({k: shard for k in names})
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in state.values())}, "weight_map": weight_map}))
    for p in QWEN.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in ("config.json", "model.safetensors.index.json"):
            (dst / p.name).write_bytes(p.read_bytes())
    return dst


def tiny_rows(d):
    system, text, params = prep().prompt()
    rng = np.random.default_rng(0)
    rows = []
    for k, (target, y) in enumerate((("A", 1), ("B", 0))):
        rel = f"img/r{k}.jpg"
        (d / "img").mkdir(exist_ok=True)
        Image.fromarray((rng.random((512, 640, 3)) * 255).astype(np.uint8)).save(d / rel, quality=90)
        rows.append({"id": f"r{k}", "question_key": "flames_visible", "system": system, "user_text": text,
                     "params": params, "image": rel, "w": 640, "h": 512, "target": target,
                     "meta": {"uid": f"u{k}", "source": "test", "plot": "p", "phase": "x", "y": y,
                              "hot_fraction": 0.001 if y else None, "small_hot": bool(y), "label": "fire" if y else "none"}})
    return rows


@needs_meta
def test_tiny_model_lora_step_merge_and_reload(tmp_path):
    import torch
    from peft import PeftModel
    from safetensors import safe_open

    T = trainer()
    tools = T.gateway_tools()
    tiny = tiny_checkpoint(tmp_path / "tiny")
    rows = tiny_rows(tmp_path)
    renderer = T.Renderer(tiny)
    probe = T.Probe(tiny, "cpu")
    encs = [renderer.encode(r, tmp_path) for r in rows]
    with torch.no_grad():
        untouched = [probe.first_token_log_probs(e) for e in encs]
    assert int((encs[0]["inputs"]["input_ids"] == IMAGE_PAD).sum()) == 320

    lora = probe.add_lora(16, 32, 0.05)
    assert len(lora) == 4 * 3 + 3 * 5 + 1 * 4 and all(n.startswith("model.language_model.layers.") for n in lora)
    # one backward pass: only adapters get gradients; then one optimizer step through train()
    probe.train_mode()
    assert probe.model.model.language_model.gradient_checkpointing and not probe.model.model.visual.training
    probe.first_token_log_probs(encs[0])[encs[0]["target"]].neg().backward()
    grads = {n: p.grad for n, p in probe.model.named_parameters() if p.grad is not None}
    assert grads and all("lora_" in n for n in grads) and any(float(g.abs().sum()) > 0 for g in grads.values())
    probe.model.zero_grad(set_to_none=True)
    args = T.parse(["--model", str(tiny), "--rows", str(tmp_path), "--out", str(tmp_path / "out"), "--lr", "2e-2",
                    "--rows-per-step", "2"])
    T.train(probe, renderer, rows, tmp_path, args, tmp_path / "train_log.jsonl")
    log = [json.loads(line) for line in open(tmp_path / "train_log.jsonl")]
    assert len(log) == 1 and log[0]["rows"] == 2
    with torch.no_grad():
        adapted = [probe.first_token_log_probs(e) for e in encs]
    moved = max(float((a - u).abs().max()) for a, u in zip(adapted, untouched))
    assert moved > 1e-2

    # scoring as served
    rec = T.score_row(rows[0], adapted[0], renderer, tools)
    assert len(rec["top_logprobs"]) == 20 and rec["p_yes_two_way"] == pytest.approx(
        1 / (1 + math.exp(-(float(adapted[0][32]) - float(adapted[0][33])))))

    # the PEFT adapter reproduces the adapted model
    T.save_adapter(probe, tmp_path / "adapter", "tiny", T.settings_of(args))
    base = T.model_class(tiny).from_pretrained(str(tiny), dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_model = PeftModel.from_pretrained(base, str(tmp_path / "adapter")).eval()
    with torch.no_grad():
        out = peft_model(**encs[0]["inputs"], logits_to_keep=1, use_cache=False)
    assert float((torch.log_softmax(out.logits[0, -1].float(), -1) - adapted[0]).abs().max()) < 1e-4

    # merged model in the Hub layout
    final = tmp_path / "final"
    changed = T.save_merged(probe, tiny, final)
    assert sorted(changed) == sorted(n + ".weight" for n in lora)
    assert sorted(p.name for p in final.iterdir()) == sorted(p.name for p in tiny.iterdir())
    for p in tiny.iterdir():
        if p.suffix != ".safetensors":
            assert (final / p.name).read_bytes() == p.read_bytes(), p.name
    for shard in tiny.glob("*.safetensors"):
        with safe_open(str(shard), "pt") as a, safe_open(str(final / shard.name), "pt") as b:
            assert sorted(a.keys()) == sorted(b.keys()) and a.metadata() == b.metadata()
            for k in a.keys():
                w0, w1 = a.get_tensor(k), b.get_tensor(k)
                assert w1.dtype == w0.dtype and w1.shape == w0.shape, k
                if k in changed:  # W + scaling * B @ A in FP32, rounded once to BF16
                    with torch.no_grad():
                        want = (w0.float() + probe.delta(k.removesuffix(".weight"))).to(w0.dtype)
                    assert torch.equal(w1, want) and not torch.equal(w1, w0), k
                else:
                    assert torch.equal(w1, w0), k

    # reloaded like the original, it gives the adapted model's answers up to the BF16 rounding of W + delta
    merged_probe = T.Probe(final, "cpu")
    with torch.no_grad():
        merged = [merged_probe.first_token_log_probs(e) for e in encs]
    gap = max(float((m - a).abs().max()) for m, a in zip(merged, adapted))
    two_way = lambda lp: 1 / (1 + math.exp(-(float(lp[32]) - float(lp[33]))))  # noqa: E731
    gap_ab = max(abs(two_way(m) - two_way(a)) for m, a in zip(merged, adapted))
    moved_ab = max(abs(two_way(a) - two_way(u)) for a, u in zip(adapted, untouched))
    assert gap < 0.25 * moved, (gap, moved)
    assert gap_ab < 0.25 * moved_ab, (gap_ab, moved_ab)
    print(f"max |log p| change from training {moved:.3e}, merged vs adapted {gap:.3e}; "
          f"two-way p(yes) change {moved_ab:.3e}, merged vs adapted {gap_ab:.3e}")
