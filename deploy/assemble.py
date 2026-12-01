"""Builds a folder you can push to Baseten from the configs in deploy/ plus the shared code in serving/, training/ and
experiments/. Weights and frames are not in git, so they are copied in from your own paths.

Usage:
  python deploy/assemble.py NAME [--detector DIR] [--detector-giant DIR]
NAME is a folder under deploy/models (push with `truss push`) or deploy/training (push with `truss train push`).
--detector / --detector-giant are final_<variant>/ folders from training/flame3-lora/train_cv.py (adapter/, head.pt,
serving_config.json): final_dinov2b_lora_strongaug and final_dinov2g_qlora in our runs.
Frames are read from RECON_DATA_ROOT (default: the repo's data/ folder). Output: deploy/build/NAME/ (git-ignored).
"""
import argparse
import csv
import os
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
DATA = Path(os.environ.get("RECON_DATA_ROOT", ROOT / "data"))
SYCAN = DATA / "flame3_cv/FLAME 3 CV Dataset (Sycan Marsh)"

# extra files per build: (source relative to the repo, destination inside the build folder)
CODE = {
    "fire-classifier": [("serving/fire_classifier/model.py", "model/model.py")],
    "clef": [("serving/clef/model.py", "model/model.py")],
    "d3": [("serving/d3/model.py", "model/model.py")],
    "precision-probe": [("experiments/full-burn-benchmark/precision_probe.py", "model/probe.py")],
    "flame3-lora": [("training/flame3-lora/train_cv.py", "train_cv.py"), ("training/flame3-lora/run.sh", "run.sh"),
                    ("training/flame3-lora/index.csv", "index.csv"),
                    ("training/flame3-lora/prior_scores_dinov2g_qlora_purged_cv.csv", "prior_scores_dinov2g_qlora_purged_cv.csv"),
                    ("deploy/training/run_baseten.sh", "run_baseten.sh")],
    "precision": [("training/precision/precision_eval.py", "precision_eval.py"), ("training/precision/run.sh", "run.sh"),
                  ("training/flame3-lora/index.csv", "index.csv"), ("deploy/training/run_baseten.sh", "run_baseten.sh")],
    "groundhog-sft": [("training/groundhog-sft/run.sh", "run.sh"),
                      ("training/groundhog-sft/fsdp_setup_memory.patch", "fsdp_setup_memory.patch"),
                      ("deploy/training/run_baseten.sh", "run_baseten.sh")],
    "d3-sft": [("training/d3-sft/train_d3.py", "train_d3.py"), ("training/d3-sft/run.sh", "run.sh"),
               ("deploy/training/run_baseten.sh", "run_baseten.sh")],
    # the trainer reads score_options from the gateway's own tools.py
    "qwen-probe": [("training/qwen-probe/train_qwen_probe.py", "train_qwen_probe.py"),
                   ("training/qwen-probe/run.sh", "run.sh"), ("src/recon_gateway/tools.py", "recon_gateway_tools.py"),
                   ("deploy/training/run_baseten.sh", "run_baseten.sh")],
}
TRAINING = ("flame3-lora", "precision", "groundhog-sft", "d3-sft", "qwen-probe")
ROW_JOBS = ("groundhog-sft", "d3-sft", "qwen-probe")  # training jobs that upload the rows from their prepare_rows.py


class _Recorder:
    """Stands in for the LLM client: records the request tools.decide builds."""

    def __init__(self):
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        return {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "A", "logprob": 0.0}]}]}}]}


class _NoImage:
    def rgb_b64(self, max_side=None):
        return ""


def check_probe_rows_match_the_deep_look(rows_dir):
    """qwen-probe rows freeze one deeper-look request (tools.decide, flames_visible) when prepare_rows.py runs. Refuse
    rows whose system text, question text, request parameters or answer letter no longer match what the deeper look
    sends today: the observer guidance as system message (cascade.deep_look runs the agent with guidance="decide")."""
    sys.path.insert(0, str(ROOT / "src"))
    from recon_gateway import agent, tools
    from recon_gateway.prompts import WATCH_FOR
    system = WATCH_FOR if agent.guidance_flags("decide")["decide"] else None
    rec = _Recorder()
    tools.decide(rec, _NoImage(), ["flames_visible"], system=system)
    (messages, params), = rec.calls
    text = messages[-1]["content"][-1]["text"]
    _, choices = tools.QUESTION_BANK["flames_visible"]
    letter = {1: tools.LETTERS[choices.index("yes")], 0: tools.LETTERS[choices.index("no")]}
    for name in ("train.jsonl", "test.jsonl"):
        for i, line in enumerate(open(rows_dir / name)):
            r = json.loads(line)
            if r.get("question_key") != "flames_visible":
                sys.exit(f"{name} row {i}: not a qwen-probe flames_visible row; build the rows with training/qwen-probe/prepare_rows.py")
            if r.get("system") != system or r.get("user_text") != text or r.get("params") != params:
                sys.exit(f"{name} row {i}: the prompt differs from what the deeper look sends (tools.decide with the "
                         "observer guidance); rebuild the rows")
            if r.get("target") != letter.get(r.get("meta", {}).get("y")):
                sys.exit(f"{name} row {i}: target {r.get('target')!r} does not match label y={r.get('meta', {}).get('y')}")
            if not (rows_dir / r.get("image", "")).is_file():
                sys.exit(f"{name} row {i}: image {r.get('image')} is missing")


def check_rows_match_the_gate(rows_dir, job=None):
    """Rows freeze the gate's prompt when prepare_rows.py runs. Refuse to build a job from rows whose question or
    layout sentence no longer matches what recon_gateway.cascade sends today. qwen-probe rows are checked against the
    deeper look's image probe instead (check_probe_rows_match_the_deep_look)."""
    sys.path.insert(0, str(ROOT / "src"))
    if job == "qwen-probe":
        return check_probe_rows_match_the_deep_look(rows_dir)
    from recon_gateway import cascade
    qs = cascade.questions()
    for name in ("train.jsonl", "test.jsonl"):
        for i, line in enumerate(open(rows_dir / name)):
            r = json.loads(line)
            if "question_key" in r:
                sys.exit(f"{name} row {i}: a qwen-probe row; build {job} rows with training/{job}/prepare_rows.py")
            d3_row = "questions" in r and "question_id" in r
            if job == "d3-sft" and (not d3_row or "<image:" in r.get("state", "")):
                sys.exit(f"{name} row {i}: not a d3-sft row; build the rows with training/d3-sft/prepare_rows.py")
            if job == "groundhog-sft" and (d3_row or "<image:" not in r.get("state", "")):
                sys.exit(f"{name} row {i}: not a groundhog-sft row; build the rows with training/groundhog-sft/prepare_rows.py")
            q = r.get("questions", {}).get(r.get("question_id")) if "questions" in r else r.get("question")
            if (r.get("questions") or {"status": q}) != ({**qs} if "questions" in r else {"status": qs["status"]}):
                sys.exit(f"{name} row {i}: the question differs from cascade.questions(); rebuild the rows")
            view = r.get("meta", {}).get("view") or ("full1280" if "questions" in r else "full640")
            n = 8
            if cascade.layout_sentence(view, n) not in r["state"]:
                sys.exit(f"{name} row {i}: the state does not start with the {view} layout sentence; rebuild the rows")


def kind(name):
    if name in TRAINING:  # before the prefixes: "d3-sft" is a training job, not a d3 model build
        return name
    for k in ("fire-classifier", "clef", "precision-probe", "d3"):
        if name.startswith(k):
            return k
    return name if name in TRAINING else None


def sycan_frame(uid):
    lab, k = uid.split("_")
    return SYCAN / ("Fire" if lab == "Fire" else "No Fire") / "RGB/Corrected FOV" / f"{int(k):05d}.JPG"


def copy_detector(src, dst):
    src = Path(src)
    missing = [p for p in ("serving_config.json", "adapter", "head.pt") if not (src / p).exists()]
    if missing:
        sys.exit(f"{src} is missing {missing}; expected a final_<variant>/ folder from train_cv.py")
    shutil.copytree(src, dst)


def training_frames(out):
    """Flat <uid>.jpg copies of the 738 FLAME 3 CV frames, the layout run_baseten.sh points FLAME3_RGB_DIR at."""
    (out / "data/rgb").mkdir(parents=True)
    with open(ROOT / "training/flame3-lora/index.csv") as fh:
        uids = [r["uid"] for r in csv.DictReader(fh)]
    for u in uids:
        shutil.copy(sycan_frame(u), out / "data/rgb" / f"{u}.jpg")
    return len(uids)


def probe_frames(out):
    """The 64 probe frames listed in frames.txt, resized to the detector input (308 x 252)."""
    from PIL import Image
    (out / "data/frames").mkdir(parents=True)
    names = (DEPLOY / "models/precision-probe-rtx6000/frames.txt").read_text().split()
    for n in names:
        stem = n.removesuffix(".jpg")
        if stem.startswith("florida_"):
            src = DATA / "flame3_nadir_prepped/crop" / f"{stem.removeprefix('florida_')}.jpg"
        else:
            lab, k = stem.removeprefix("sycan_").split("_")
            src = sycan_frame(f"{'Fire' if lab == 'Fire' else 'NoFire'}_{k}")
        Image.open(src).convert("RGB").resize((308, 252), Image.BICUBIC).save(out / "data/frames" / n, quality=92)  # as the run used
    return len(names)


def main():
    p = argparse.ArgumentParser(description="Assemble a pushable Truss or training-job folder.")
    p.add_argument("name")
    p.add_argument("--detector", help="final_<variant>/ folder served as dinov2_lora (DINOv2-B)")
    p.add_argument("--detector-giant", help="final_<variant>/ folder served as dinov2g_qlora (DINOv2-g)")
    p.add_argument("--rows", help="output folder of training/<job>/prepare_rows.py (groundhog-sft, d3-sft and "
                                  "qwen-probe only)")
    p.add_argument("--training-job", help="training job id whose checkpoint a build serves (groundhog-ft-rtx6000, "
                                          "groundhog-ft-tiles-rtx6000, d3-ft-rtx6000, llm-qwen38-27b-probe-lora)")
    a = p.parse_args()
    k = kind(a.name)
    src = DEPLOY / ("training" if k in TRAINING else "models") / a.name
    if k in ROW_JOBS:
        if not a.rows or not (Path(a.rows) / "train.jsonl").exists():
            sys.exit("--rows is required: the folder prepare_rows.py wrote (train.jsonl, test.jsonl, img/)")
    if not src.is_dir():
        names = sorted(d.name for d in (DEPLOY / "models").iterdir() if d.is_dir()) + list(TRAINING)
        sys.exit(f"unknown build '{a.name}'; choose from {names}")
    if k in ("fire-classifier", "precision-probe") and not a.detector:
        sys.exit("--detector is required for this build")
    if (k == "precision-probe" or (k == "fire-classifier" and "nvfp4" in a.name)) and not a.detector_giant:
        sys.exit("--detector-giant is required for this build (its config or probe uses dinov2g_qlora)")
    final = DEPLOY / "build" / a.name
    out = final.with_name(f".{a.name}.partial")  # built here and moved into place only when complete
    if out.exists():
        shutil.rmtree(out)
    try:
        shutil.copytree(src, out, ignore=shutil.ignore_patterns("frames.txt"))
        for s, d in CODE.get(k, []):
            (out / d).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / s, out / d)
        notes = []
        if k in ("fire-classifier", "precision-probe"):
            copy_detector(a.detector, out / "data/detector")
            if a.detector_giant:
                copy_detector(a.detector_giant, out / "data/detector_giant")
        if k == "precision-probe":
            notes.append(f"{probe_frames(out)} probe frames")
        if k in ("flame3-lora", "precision"):
            notes.append(f"{training_frames(out)} training frames")
        cfg = out / "config.yaml"
        if cfg.exists() and "TRAINING_JOB_ID" in cfg.read_text():
            if not a.training_job:
                sys.exit("--training-job is required: this build serves a training checkpoint")
            cfg.write_text(cfg.read_text().replace("TRAINING_JOB_ID", a.training_job))
        if k in ROW_JOBS:
            check_rows_match_the_gate(Path(a.rows), k)
            shutil.copytree(a.rows, out / "rows")
            notes.append(f"{sum(1 for _ in open(out / 'rows/train.jsonl'))} training rows")
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # a failed run never leaves a half-built folder, and keeps the old build
        raise
    if final.exists():
        shutil.rmtree(final)
    out.rename(final)
    out = final
    print("built", out.relative_to(ROOT), *notes)
    if k in TRAINING:
        print(f"push: cd {out.relative_to(ROOT)} && truss train push config.py")
    else:
        print(f"push: truss push {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
