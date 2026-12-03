"""Typed decision models as the deciders for fire status, confidence and whether direction is assessable.
Evidence they read: detector and CLIP frame counts and strongest detector score, thermal hot-pixel counts and the
largest hot area, and camera motion from spread tracking. They do not see the tracker's trend or direction, the image
probes, or the LLM's answers, so their direction_assessable answer does not use the tracker's direction result.

Kai 0.6B reads the evidence as sentences. Clef (27B) and Clef-Flash (9B) read the same sentences plus the first and
last frames. All three use the SystemOne request format and are called through the gateway (RECON_KAI_URL,
RECON_CLEF_URL, RECON_CLEF_FLASH_URL). They see measurements only (detector, CLIP, thermal, spread tracking), not the
LLM's own answers, so their calls do not depend on which LLM ran the brief."""
import json
import os
import time

import requests

from .kai_decider import QUESTIONS, state_text

STATUS_TO_BRIEF = {"fire": "fire", "smoke_only": "smoke only", "none": "no fire or smoke", "unclear": "indeterminate"}
URLS = {"kai": "RECON_KAI_URL", "clef": "RECON_CLEF_URL", "clef_flash": "RECON_CLEF_FLASH_URL",
        # vLLM Semantic Router Decision 3.0; d3_rtx is a second d3 server (RTX PRO 6000) used as a cross-check;
        # d3_ft is d3 fine-tuned as the fire gate (training/d3-sft), valid only in the full1280 view it was trained in
        "d3": "RECON_D3_URL", "d3_rtx": "RECON_D3_RTX_URL", "d3_mini": "RECON_D3_MINI_URL", "d3_flash": "RECON_D3_FLASH_URL",
        "d3_ft": "RECON_D3_FT_URL"}
D3_FAMILY = {"d3", "d3_rtx", "d3_mini", "d3_flash", "d3_ft"}
SEES_IMAGES = {"kai": False, "clef": True, "clef_flash": True, **{k: True for k in D3_FAMILY}}
MODEL_NAMES = {"kai": "Decision-2.0-Kai-0.6B", "clef": "clef", "clef_flash": "clef-flash",  # Kai's server accepts only its own name
               "d3": "vllm-sr/d3", "d3_rtx": "vllm-sr/d3", "d3_mini": "vllm-sr/d3-mini", "d3_flash": "vllm-sr/d3-flash",
               "d3_ft": "vllm-sr/d3"}

# Base Labs decision models (Gemma 4 backbones, text and image input): groundhog-1 and bison-1 from a hosted System One
# API (RECON_SYSTEMONE_URL; the model names the host expects come from RECON_GROUNDHOG_MODEL and RECON_BISON_MODEL), and
# groundhog-1 on our own GPU (the Infinity server with the OneJev decision protocol), untouched or fine-tuned. All of
# them take images inside state.messages (OpenAI-style content parts), not in a separate "images" field.
SYSTEM_ONE = {"groundhog": os.environ.get("RECON_GROUNDHOG_MODEL", "groundhog-1"),
              "bison": os.environ.get("RECON_BISON_MODEL", "bison-1")}
# groundhog_ft: fine-tuned on full640 rows; groundhog_ft_tiles: fine-tuned on tiles16 rows, asked in the tiles16 view
ONEJEV = {"groundhog_self": "groundhog-1", "groundhog_ft": "groundhog-1-ft", "groundhog_ft_tiles": "groundhog-1-ft-tiles"}
URLS.update({"groundhog": "RECON_SYSTEMONE_URL", "bison": "RECON_SYSTEMONE_URL",
             "groundhog_self": "RECON_GROUNDHOG_SELF_URL", "groundhog_ft": "RECON_GROUNDHOG_FT_URL",
             "groundhog_ft_tiles": "RECON_GROUNDHOG_FT_TILES_URL"})
SEES_IMAGES.update({k: True for k in (*SYSTEM_ONE, *ONEJEV)})
MODEL_NAMES.update({**SYSTEM_ONE, **ONEJEV})


def _message(state_text, image_urls):
    content = [{"type": "text", "text": state_text}]
    content += [{"type": "image_url", "image_url": {"url": u}} for u in image_urls]
    return {"messages": [{"role": "user", "content": content}]}


def onejev_state(state_text, n_images):
    """The state exactly as the OneJev decision protocol puts it in the prompt for a request with images: the message
    list as pretty JSON (2-space indent), each image URL replaced by its <image:N> placeholder, which the server then
    swaps for the image. The fine-tuning rows use this string as their state, so a training prompt and a served prompt
    are the same text."""
    return json.dumps(_message(state_text, [f"<image:{i + 1}>" for i in range(n_images)]), indent=2)


def url(name):
    """Endpoint for a decision model, from its RECON_*_URL variable."""
    return os.environ[URLS[name]]


def request_body(name, state_text, questions, images_b64):
    """System One request for a decision model. d3-family servers take images as a list of data URLs next to a text
    state; the Base Labs models take one user message whose content is the state text followed by the images."""
    if name in SYSTEM_ONE or name in ONEJEV:
        return {"model": MODEL_NAMES[name], "state": _message(state_text, [f"data:image/jpeg;base64,{b}" for b in images_b64]),
                "questions": questions}
    body = {"model": MODEL_NAMES[name], "state": state_text, "questions": questions}
    if images_b64:
        body["images"] = [media(name, b) for b in images_b64]
    return body


def media(name, b64):
    """d3 servers take images as data URLs; Clef takes plain base64."""
    return f"data:image/jpeg;base64,{b64}" if name in D3_FAMILY else b64


def available():
    return [name for name, env in URLS.items() if os.environ.get(env)]


def decide(name, evidence, seq, headers, probes=None):
    """probes: optional fixed image-probe results (agent.PROBE_QUESTIONS on the first, middle and last frame) to verbalize
    for the decider, so it reads the same probe evidence the LLM writeup gets. Default: measurements only."""
    measured = {k: v for k, v in evidence.items() if k not in ("decisions", "probes", "planner_probes")}  # measurements only
    if probes:
        measured["decisions"] = probes  # kai_decider.state_text verbalizes question, answer and confidence per probe
    # request_body puts the images where each server reads them (groundhog and bison: inside state.messages)
    images = [f.rgb_b64(max_side=640) for f in (seq.frames[0], seq.frames[-1])] if SEES_IMAGES[name] else []
    body = request_body(name, state_text(measured), QUESTIONS, images)
    t0 = time.perf_counter()
    r = None
    for attempt in range(30):  # retry cold starts and 5xx only; a 4xx is a bad request and fails at once
        try:
            r = requests.post(os.environ[URLS[name]], headers=headers, json=body, timeout=600)
            if r.status_code not in (408, 429) and r.status_code < 500:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    if r is None or r.status_code != 200:
        raise RuntimeError(f"{name} decider failed: {None if r is None else (r.status_code, r.text[:300])}")
    a = r.json()["answers"]
    conf = a["confidence"]
    return {"decider": name, "sees_images": SEES_IMAGES[name], "status": STATUS_TO_BRIEF[a["status"]["choice"]],
            "status_probabilities": {k: round(v, 3) for k, v in a["status"]["probabilities"].items()},
            "direction_assessable_p": round(a["direction_assessable"]["noul"], 3),
            "confidence": (conf.get("legend") or {}).get(str(round(conf["score"]))) if "legend" in conf else None,
            "seconds": round(time.perf_counter() - t0, 3), "server_ms": r.json().get("timing_ms"), "state": body["state"]}
