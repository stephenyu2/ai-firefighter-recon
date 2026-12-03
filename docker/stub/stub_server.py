"""CI-only mock upstream: one CPU process that answers every model server's API the way the real server does, with
deterministic canned answers, so the gateway, the recon CLI and the burn monitor can be tested end to end without a
GPU or any weights. It is never part of the real stack (compose profile "ci" only).

Endpoints, each with the request and response shapes of the server it stands in for:
  POST /predict              fire classifier (serving/fire_classifier) when the body has "frames";
                             d3 (serving/d3, through serving/http_server.py) when it has "questions"
  POST /v1/systemone         groundhog-1 on Infinity with the OneJev decision protocol
  GET  /v1/models            vLLM model list
  POST /v1/chat/completions  vLLM chat completions for Qwen3.8-27B: plain replies, answer-letter log-probs, tool calls
                             and JSON-schema output
  GET  /health               liveness, as the classifier, d3 and Infinity servers answer it
  GET  /stub/calls           how many requests of each kind the stub has answered (for the smoke tests)

What the canned answers depend on (and nothing else, so reruns give identical output):
- Classifier: the thermal tool is the real arithmetic (pixels at or above mask_threshold_c in the Celsius TIFF, same
  fields and rounding as serving/fire_classifier/model.py). The detector and CLIP scores are canned: high on a frame
  with hot pixels, low otherwise.
- Decision models (d3 and groundhog): the state text says how many frames the thermal camera saw at or above 80 C
  (recon_gateway.cascade.thermal_facts and kai_decider.state_text write it). Hot frames: "fire" at 0.94, which the
  cascade rule accepts. No hot frames: "none" at 0.92. No thermal data: "unclear", which sends the window to the
  deeper look, so a run exercises the Qwen path too.
- Qwen: an answer-letter question gets most of its probability on "A"; a request with tools calls the first tool
  (arguments built from its JSON schema) until a tool result is in the conversation, then calls "finish" when that
  tool exists; a JSON-schema request gets an object built from the schema (first enum value, short fixed strings).

Requests are checked the way the real servers check them where the client could get it wrong: vLLM's served model
name, at most 20 top log-probs and 6 images per prompt (the flags in scripts/runbook/40_serve.sh), d3's accepted
fields and image list (at most 16 PNG, JPEG or WebP data URLs), Infinity's served model names and images inside the
messages. A bad request gets the status code the real server returns (400, 404 or 422).

Usage: python docker/stub/stub_server.py [--host 127.0.0.1] [--port 9000]
Settings (environment): STUB_SERVED_MODEL (default Qwen/Qwen3.8-27B), STUB_SYSTEMONE_MODELS (comma list, default
groundhog-1,groundhog-1-ft-tiles). Needs fastapi and uvicorn only."""
import argparse
import array
import base64
import binascii
import json
import math
import os
import re
import struct
import sys
import threading
from collections import Counter

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SERVED_MODEL = os.environ.get("STUB_SERVED_MODEL", "Qwen/Qwen3.8-27B")
SYSTEMONE_MODELS = [m.strip() for m in os.environ.get("STUB_SYSTEMONE_MODELS", "groundhog-1,groundhog-1-ft-tiles").split(",")
                    if m.strip()]
MAX_LOGPROBS = 20        # vLLM --max-logprobs 20
MAX_IMAGES_CHAT = 6      # vLLM --limit-mm-per-prompt '{"image": 6}'
MAX_IMAGES_D3 = 16       # serving/d3/model.py D3_MAX_IMAGES default
D3_FIELDS = {"state", "questions", "images", "model"}
CREATED = 1_700_000_000  # fixed, so responses are byte-identical across runs

app = FastAPI(title="recon stub upstream")
CALLS = Counter()
_lock = threading.Lock()


def count(kind):
    with _lock:
        CALLS[kind] += 1


def error(status, message, kind="BadRequestError"):
    """vLLM and FastAPI error bodies: vLLM uses {"error": {...}}, the FastAPI servers use {"detail": ...}."""
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": status}})


def detail(status, message):
    return JSONResponse(status_code=status, content={"detail": message})


async def body_of(request):
    try:
        body = await request.json()
    except (ValueError, UnicodeDecodeError):
        return None
    return body if isinstance(body, dict) else None


# ---------------- images and thermal TIFFs ----------------

def image_bytes(s):
    """Decodes a base64 image or data URL and returns its bytes when it is a PNG, JPEG or WebP, else None."""
    if not isinstance(s, str):
        return None
    if s.startswith("data:"):
        head, _, s = s.partition(",")
        if not re.fullmatch(r"data:image/(png|jpeg|jpg|webp);base64", head):
            return None
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        return None
    if raw.startswith(b"\xff\xd8\xff") or raw.startswith(b"\x89PNG\r\n\x1a\n") or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"):
        return raw
    return None


def read_tiff(raw):
    """Celsius values of an uncompressed, single-channel, 32- or 64-bit float TIFF (what tifffile.imwrite writes for a
    float32 array and what the classifier expects). Returns (height, width, values) or raises ValueError."""
    if raw[:2] == b"II":
        e = "<"
    elif raw[:2] == b"MM":
        e = ">"
    else:
        raise ValueError("not a TIFF")
    if struct.unpack(e + "H", raw[2:4])[0] != 42:
        raise ValueError("BigTIFF and other variants are not supported")
    ifd = struct.unpack(e + "I", raw[4:8])[0]
    n = struct.unpack(e + "H", raw[ifd:ifd + 2])[0]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 6: 1, 7: 1, 8: 2, 9: 4, 11: 4, 12: 8, 16: 8}
    fmt = {1: "B", 3: "H", 4: "I", 16: "Q"}
    tags = {}
    for i in range(n):
        tag, typ, cnt, off = struct.unpack(e + "HHI4s", raw[ifd + 2 + 12 * i: ifd + 14 + 12 * i])
        if typ not in fmt:
            continue
        size = sizes[typ] * cnt
        data = off if size <= 4 else raw[struct.unpack(e + "I", off)[0]:][:size]
        tags[tag] = list(struct.unpack(e + fmt[typ] * cnt, data[:size]))
    w, h = tags[256][0], tags[257][0]
    bits = tags.get(258, [1])[0]
    if tags.get(259, [1])[0] != 1:
        raise ValueError("compressed TIFFs are not supported")
    if tags.get(277, [1])[0] != 1 or tags.get(339, [1])[0] != 3 or bits not in (32, 64) or 273 not in tags:
        raise ValueError("expected one channel of 32- or 64-bit floats in strips")
    data = b"".join(raw[o:o + c] for o, c in zip(tags[273], tags[279]))
    vals = array.array("f" if bits == 32 else "d")
    vals.frombytes(data[:w * h * vals.itemsize])
    if (e == "<") != (sys.byteorder == "little"):
        vals.byteswap()
    if len(vals) != w * h:
        raise ValueError("TIFF data is shorter than its size")
    return h, w, vals


def thermal(tiff_b64, thr_c=80.0):
    """The classifier's thermal tool (serving/fire_classifier/model.py Model.thermal), in plain Python."""
    h, w, t = read_tiff(base64.b64decode(tiff_b64))
    finite = sorted(v for v in t if not math.isnan(v))
    k = (len(finite) - 1) * 0.99
    lo, hi = math.floor(k), math.ceil(k)
    p99 = finite[lo] + (finite[hi] - finite[lo]) * (k - lo)
    hot = [i for i, v in enumerate(t) if v >= thr_c]
    out = dict(max_c=round(finite[-1], 1), p99_c=round(p99, 1), hot_fraction=round(len(hot) / (h * w), 5),
               hot_pixels=len(hot), mask_threshold_c=thr_c, fire_present=bool(hot), centroid_xy=None, bbox_xyxy=None,
               touches_edge=False)
    if hot:
        ys, xs = [i // w for i in hot], [i % w for i in hot]
        out["centroid_xy"] = [round(sum(xs) / len(xs) / w, 4), round(sum(ys) / len(ys) / h, 4)]
        out["bbox_xyxy"] = [round(min(xs) / w, 4), round(min(ys) / h, 4), round(max(xs) / w, 4), round(max(ys) / h, 4)]
        b = max(2, int(0.02 * min(h, w)))
        out["touches_edge"] = any(y < b or y >= h - b or x < b or x >= w - b for x, y in zip(xs, ys))
    return out


# ---------------- fire classifier ----------------

def classify(body):
    frames = body.get("frames")
    if not isinstance(frames, list) or not all(isinstance(f, dict) for f in frames):
        return detail(422, "frames must be a list of objects with rgb_b64 (and optional tiff_b64)")
    want = set(body.get("models", ["dinov2_lora", "clip"]))
    thr_c = float(body.get("mask_threshold_c", 80))
    out = []
    for i, f in enumerate(frames):
        if image_bytes(f.get("rgb_b64")) is None:
            return detail(422, f"frame {i}: rgb_b64 is not a base64 PNG, JPEG or WebP")
        th = None
        if f.get("tiff_b64"):
            try:
                th = thermal(f["tiff_b64"], thr_c)
            except (ValueError, KeyError, struct.error, binascii.Error) as e:
                return detail(422, f"frame {i}: tiff_b64: {e}")
        hot = bool(th and th["fire_present"])
        r = {"id": f.get("id", str(i))}
        if "dinov2_lora" in want:
            p = 0.91 if hot else 0.07
            r["dinov2_lora"] = dict(p_fire=p, fire_default=p >= 0.5, fire_recall_tuned=p >= 0.3)
        if "clip" in want:
            p = 0.83 if hot else 0.12
            r["clip"] = dict(p_fire=p, fire_default=p >= 0.5)
        r["thermal"] = th
        out.append(r)
    return {"frames": out, "model_info": {"detector": "stub (canned scores)", "trained_on": None,
                                          "thresholds": {"default": 0.5, "operating": 0.3}, "detectors": ["dinov2_lora"],
                                          "device": "cpu", "second_opinion": "stub (canned scores)", "elapsed_s": 0.0,
                                          "timing": {}, "batch_size": len(frames), "variants": {}}}


# ---------------- System One decision models ----------------

STATUS = {"fire": {"fire": 0.94, "smoke_only": 0.03, "none": 0.01, "unclear": 0.02},
          "none": {"fire": 0.02, "smoke_only": 0.04, "none": 0.92, "unclear": 0.02},
          "unclear": {"fire": 0.3, "smoke_only": 0.2, "none": 0.1, "unclear": 0.4}}
NEXT_ACTION = {"fire": "track_spread", "none": "continue", "unclear": "look_closer"}
P_VISIBLE = {"fire": 0.95, "none": 0.04, "unclear": 0.35}


def state_text(state):
    """The text of a System One state: d3 and Kai take a string, the OneJev servers a message list."""
    if isinstance(state, str):
        return state
    parts = []
    for m in (state or {}).get("messages") or []:
        c = m.get("content")
        parts += [c] if isinstance(c, str) else [p.get("text", "") for p in c or [] if isinstance(p, dict)]
    return " ".join(parts)


def situation(text):
    """fire, none or unclear, from the thermal sentence the recon code writes into the state."""
    m = (re.search(r"; (\d+) of them show pixels at or above 80 C", text)
         or re.search(r"hot spots above 80 C in (\d+) of \d+ frames", text))
    if m:
        return "fire" if int(m.group(1)) > 0 else "none"
    return "unclear"


def criteria_names(q):
    c = q.get("criteria") or {}
    return list(c) if isinstance(c, dict) else [str(x) for x in c]


def answer(key, q, sit):
    """One answer in the System One format: choice -> choice and probabilities; noul -> the yes probability;
    score -> expected index, per-index probabilities and the legend."""
    t = q.get("type")
    if t == "choice":
        names = criteria_names(q)
        if key == "status" and set(STATUS[sit]) == set(names):
            probs = dict(STATUS[sit])
        else:
            pick = NEXT_ACTION[sit] if NEXT_ACTION[sit] in names else names[0]
            rest = (1 - 0.7) / max(1, len(names) - 1)
            probs = {n: round(0.7 if n == pick else rest, 4) for n in names} if len(names) > 1 else {pick: 1.0}
        choice = max(names, key=lambda n: (probs[n], -names.index(n)))
        return {"type": "choice", "choice": choice, "probabilities": probs, "confidence": probs[choice]}
    if t == "noul":
        p = P_VISIBLE[sit] if key != "direction_assessable" else 0.2
        return {"type": "noul", "noul": p, "confidence": round(abs(2 * p - 1), 4)}
    if t == "score":
        names = criteria_names(q)
        top = len(names) - 1 if sit != "unclear" else len(names) // 2
        probs = {str(i): round(0.9 if i == top else 0.1 / max(1, len(names) - 1), 4) for i in range(len(names))}
        return {"type": "score", "score": round(sum(i * p for i, p in enumerate(probs.values())), 4), "probabilities": probs,
                "confidence": 0.8, "legend": {str(i): n for i, n in enumerate(names)}}
    raise ValueError(f"question {key!r}: unknown type {t!r}")


def system_one(model, state, questions, n_images):
    text = state_text(state)
    sit = situation(text)
    answers = {k: answer(k, q, sit) for k, q in questions.items()}
    return {"model": model, "answers": answers, "usage": {"input_tokens": len(text) // 4 + 256 * n_images}}


def check_questions(questions):
    if not isinstance(questions, dict) or not questions:
        return "questions must be a non-empty object"
    for k, q in questions.items():
        if not isinstance(q, dict) or q.get("type") not in ("choice", "noul", "score"):
            return f"question {k!r} needs a type of choice, noul or score"
        if q["type"] in ("choice", "score") and not criteria_names(q):
            return f"question {k!r} needs criteria"
    return None


def d3_predict(body):
    """serving/d3/model.py: state, questions and images (data URLs) only."""
    extra = set(body) - D3_FIELDS
    if extra:
        return detail(422, f"unsupported fields {sorted(extra)}; this deployment takes state, questions and images")
    bad = check_questions(body.get("questions"))
    if bad:
        return detail(422, bad)
    images = body.get("images") or []
    if not isinstance(images, list) or len(images) > MAX_IMAGES_D3 or not all(isinstance(s, str) for s in images):
        return detail(422, f"images must be a list of at most {MAX_IMAGES_D3} base64 strings")
    if any(image_bytes(s if s.startswith("data:") else f"data:image/jpeg;base64,{s}") is None for s in images):
        return detail(422, "an image is not a PNG, JPEG or WebP data URL")
    out = system_one(body.get("model") or "vllm-sr/d3", body.get("state"), body["questions"], len(images))
    out["timing_ms"] = 1.0
    return out


@app.post("/predict")
async def predict(request: Request):
    body = await body_of(request)
    if body is None:
        return detail(422, "the body must be a JSON object")
    if "frames" in body:
        count("classifier")
        return classify(body)
    count("d3")
    return d3_predict(body)


@app.post("/v1/systemone")
async def systemone(request: Request):
    """Infinity with --decision-protocol onejev: the state is a message list whose user content carries the images."""
    count("systemone")
    body = await body_of(request)
    if body is None:
        return error(400, "the body must be a JSON object")
    if body.get("model") not in SYSTEMONE_MODELS:
        return error(404, f"model {body.get('model')!r} is not served here; served: {SYSTEMONE_MODELS}", "NotFoundError")
    if "images" in body:
        return error(422, "images go inside state.messages as image_url content parts", "UnprocessableEntity")
    state = body.get("state")
    msgs = state.get("messages") if isinstance(state, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return error(422, "state must be an object with a non-empty messages list", "UnprocessableEntity")
    urls = [p["image_url"]["url"] for m in msgs for p in (m.get("content") if isinstance(m.get("content"), list) else [])
            if isinstance(p, dict) and p.get("type") == "image_url"]
    if any(image_bytes(u) is None for u in urls):
        return error(422, "an image_url is not a PNG, JPEG or WebP data URL", "UnprocessableEntity")
    bad = check_questions(body.get("questions"))
    if bad:
        return error(422, bad, "UnprocessableEntity")
    return system_one(body["model"], state, body["questions"], len(urls))


# ---------------- vLLM (OpenAI-compatible) ----------------

@app.get("/v1/models")
async def models():
    count("models")
    return {"object": "list", "data": [{"id": SERVED_MODEL, "object": "model", "created": CREATED, "owned_by": "vllm",
                                        "root": SERVED_MODEL, "parent": None, "max_model_len": 32768}]}


def fill(schema, path="", defs=None):
    """A JSON value that satisfies a JSON schema of the kind the recon code sends (objects, arrays, enums, strings,
    numbers, booleans): first enum value, every property, minItems (at least one) array items, short fixed strings."""
    defs = defs if defs is not None else schema.get("$defs") or schema.get("definitions") or {}
    if "$ref" in schema:
        return fill(defs[schema["$ref"].rsplit("/", 1)[-1]], path, defs)
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    if "anyOf" in schema or "oneOf" in schema:
        return fill((schema.get("anyOf") or schema.get("oneOf"))[0], path, defs)
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "null")
    if t == "object":
        return {k: fill(v, f"{path}.{k}" if path else k, defs) for k, v in (schema.get("properties") or {}).items()}
    if t == "array":
        n = max(1, schema.get("minItems", 1))
        return [fill(schema.get("items") or {"type": "string"}, f"{path}[]", defs) for _ in range(n)]
    if t == "integer":
        return int(schema.get("minimum", 0))
    if t == "number":
        return float(schema.get("minimum", 0))
    if t == "boolean":
        return False
    if t == "null":
        return None
    return f"Stub text for {path or 'value'}."


def letter_logprobs(question, n):
    """Top log-probs for an answer-letter question: most probability on A, the rest on B, a little on non-letters."""
    p_a = 0.85 if "flames" in question.lower() else 0.7 if "smoke" in question.lower() else 0.6
    tokens = ["A", "B", "C", "D", "E", "F", "G", " A", " B", "A.", "B.", "The", "\n", " ", "Answer", "**", "I", "It",
              "Yes", "No"][:max(1, n)]
    probs = [p_a, 0.9 * (1 - p_a)] + [0.1 * (1 - p_a) / 18] * 18
    return [{"token": t, "logprob": math.log(p), "bytes": list(t.encode())} for t, p in zip(tokens, probs)]


def last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
    return ""


def tool_call(body, messages):
    tools = [t["function"] for t in body["tools"] if isinstance(t, dict) and t.get("type") == "function"]
    names = [t["name"] for t in tools]
    saw_result = any(m.get("role") == "tool" for m in messages)
    if "finish" in names and (saw_result or len(names) == 1):
        fn = next(t for t in tools if t["name"] == "finish")
    else:
        fn = next((t for t in tools if t["name"] != "finish"), tools[0])
    args = fill(fn.get("parameters") or {"type": "object", "properties": {}})
    n_assistant = sum(1 for m in messages if m.get("role") == "assistant")
    return {"id": f"chatcmpl-tool-stub{n_assistant:04d}", "type": "function",
            "function": {"name": fn["name"], "arguments": json.dumps(args)}}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await body_of(request)
    if body is None:
        return error(400, "the body must be a JSON object")
    if body.get("model") != SERVED_MODEL:
        return error(404, f"The model `{body.get('model')}` does not exist.", "NotFoundError")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return error(400, "messages must be a non-empty list")
    if body.get("stream"):
        return error(400, "the stub does not stream")
    n_images = sum(1 for m in messages if isinstance(m.get("content"), list)
                   for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url")
    if n_images > MAX_IMAGES_CHAT:
        return error(400, f"At most {MAX_IMAGES_CHAT} image(s) may be provided in one prompt.")
    top_n = body.get("top_logprobs")
    if top_n is not None and (not isinstance(top_n, int) or top_n > MAX_LOGPROBS or top_n < 0):
        return error(400, f"top_logprobs must be an integer from 0 to {MAX_LOGPROBS}")
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 32768
    fmt = body.get("response_format") or {}
    message = {"role": "assistant", "content": None, "tool_calls": [], "reasoning_content": None}
    logprobs = None
    if body.get("tools") and body.get("tool_choice") != "none":
        count("chat_tools")
        message["tool_calls"] = [tool_call(body, messages)]
        text, finish = json.dumps(message["tool_calls"][0]["function"]), "tool_calls"
    elif fmt.get("type") == "json_schema":
        count("chat_json")
        text = json.dumps(fill((fmt.get("json_schema") or {}).get("schema") or {"type": "object"}))
        message["content"], finish = text, "stop"
    elif fmt.get("type") == "json_object":
        count("chat_json")
        text, finish = "{}", "stop"
        message["content"] = text
    elif body.get("logprobs"):
        count("chat_logprobs")
        top = letter_logprobs(last_user_text(messages), top_n or 1)
        text = top[0]["token"]
        message["content"], finish = text, "stop"
        logprobs = {"content": [{"token": text, "logprob": top[0]["logprob"], "bytes": top[0]["bytes"],
                                 "top_logprobs": top[:top_n or 0]}]}
    else:
        count("chat_plain")
        text, finish = "ready", "stop"
        message["content"] = text
    completion = max(1, len(text) // 4)
    if completion >= max_tokens:
        finish = "length" if finish == "stop" else finish
        completion = max_tokens
    prompt = len(json.dumps(messages)) // 4
    return {"id": f"chatcmpl-stub{len(messages):04d}", "object": "chat.completion", "created": CREATED,
            "model": SERVED_MODEL,
            "choices": [{"index": 0, "message": message, "logprobs": logprobs, "finish_reason": finish,
                         "stop_reason": None}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}}


# ---------------- health and bookkeeping ----------------

@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/stub/calls")
async def calls():
    with _lock:
        return dict(CALLS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CI-only mock upstream for the recon stack (no GPU, no weights).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    a = p.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
