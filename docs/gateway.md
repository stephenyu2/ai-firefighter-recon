# How the recon gateway builds a brief

The recon gateway (`src/recon_gateway/`) turns a short, time-ordered sequence of drone frames into a structured
reconnaissance brief. The gateway makes every measurement itself, so the evidence never depends on what a model chose
to do. The vision LLM does three jobs: it picks a few extra frames to check, answers yes/no image questions, and
writes the brief. A policy step then checks the writeup against the measurements.

```mermaid
flowchart LR
    F[Frames<br/>RGB + optional Celsius TIFF] --> A[Alias ids<br/>S, f01..f08]
    A --> D[detect_fire<br/>detector, CLIP, thermal<br/>every frame]
    A --> T[track_spread<br/>hot-area trend, direction,<br/>camera motion]
    A --> P[Fixed image probes<br/>first, middle, last frame]
    D & T & P --> PL[Planner LLM<br/>up to 3 more probes, then finish]
    PL --> W[Writeup LLM<br/>strict JSON schema]
    W --> PO[Policy checks]
    D & T & P --> PO
    PO --> B[brief.md + brief.json]
    D & T --> DM[Optional decision models<br/>Kai, Clef, Clef-Flash]
    DM --> B
```

## Steps

1. **Alias ids.** Frames are sorted by capture time and renamed `f01`, `f02`, and so on; the sequence becomes `S`.
   Dataset ids such as `plot1_preburn_0040` or `Fire_121` would tell a model the answer.
2. **`detect_fire`** runs on every frame through the fire classifier:
   - the fine-tuned DINOv2 + LoRA fire probability, thresholded at the lower of 0.5 and the recall-tuned threshold from
     training;
   - a CLIP zero-shot second opinion;
   - when a Celsius TIFF exists, the thermal tools: hottest pixel, share and count of pixels at or above 80 C, hot-area
     center and box, and whether the hot area touches the frame edge.
3. **`track_spread`.** The trend comes from the change in hot area between the first and last third of the thermal
   frames. Direction comes from how far the hot-area center moves after camera motion is removed (phase correlation).
   If the camera moved more than 8% of the frame, or the motion estimate is weak, both are marked unsupported.
4. **Fixed image probes.** On the first, middle and last frame, the LLM answers "Is smoke visible?" and "Are flames
   or glowing fire visible?".
   - Each question has lettered options, and the answer comes from the probability of each letter in the first
     generated token, not from free text.
   - A token counts only if it is the letter itself, ignoring spaces and a trailing `.`, `)` or `:` (so a bare space or
     "Answer" never counts). When less than half the probability falls on the letters, the answer is marked unreliable.
5. **Planner (agent mode).** The LLM sees the measurements and may call `decide` on up to 3 more frames, then
   `finish`.
   - Tool choice is forced, frame ids are an enum of the real ids, and arguments are validated.
   - A bad call gets an error message back instead of a silent fallback.
   - `--mode pipeline` skips the planner for fixed, comparable runs.
6. **Writeup.** The LLM gets the evidence and the first and last frames, and returns JSON that must match
   `brief.BRIEF_SCHEMA` (strict: every field required, no extra fields). It may not quote hot-area numbers; the gateway
   adds the measured value.
7. **Policy checks** (`brief.enforce_policy`):
   - **Fire status.** The measurement rule (`brief.evidence_status`) decides from thermal when thermal exists, else
     from the detector. Without thermal, and with the detector flagging fewer than half the frames, a "yes" to flames
     (probability at least 0.8) on at least 2 of the 3 fixed probe frames raises "fire" at low confidence.
   - **When the rule overrides.** The rule overrides the writeup only on strong measurements: thermal data, or the
     detector flagging at least half the frames. On weak RGB-only evidence it is recorded as a limitation instead.
   - **Confidence.** When the writeup and the rule agree, the writeup's confidence is capped at the rule's.
   - **Unsupported claims.** A direction or trend that tracking does not support becomes "indeterminate". Acres, GPS,
     speeds and crew instructions in the summary and inferences are replaced with "[out of scope]". Overall confidence
     drops from high to medium when fire status or direction is indeterminate (unless there is no fire or smoke).
8. **Decision models (optional, `--deciders kai,clef,clef_flash`; also `d3`, `d3_mini`, `d3_flash`).** Each one answers
   the same fire-status question from the measurements written as sentences. Clef, Clef-Flash and the d3 models also see
   the first and last frames. Their calls are reported next to the brief and never change it.

Every LLM call uses temperature 0 and a fixed seed. The observer guidance (`prompts.WATCH_FOR`, `--guidance`) is
optional and can be turned on separately for the planner, the image probes and the writeup.

## Decision-model cascade (optional)

`recon_gateway.cascade` puts a decision model in front of the LLM. d3 reads all 8 frames, the observer guidance and
the thermal facts only (the RGB detector's counts are left out, because they pulled d3 toward "no fire"). If its top
status probability is at least 0.80 and the answer is not "unclear", that is the call. Otherwise `agent.run` does a
deeper pass with `probe_all=True` (guided image checks on every frame) and d3's probabilities passed in as
`extra_evidence`; failed passes are retried up to 2 times. Results: `experiments/decision-cascade/`.

## Burn monitor (live, one window at a time)

`recon_gateway.monitor` runs the cascade over a whole burn as 8-frame windows arrive, and adds three things on top of
it: a spread direction whenever fire is detected, alerts, and an end-of-burn report.

```mermaid
flowchart TD
    W[New 8-frame window] --> M[detect_fire<br/>thermal facts]
    M --> G[Decision model, one request<br/>fire status + next_action]
    G --> R{Top status probability >= 0.80,<br/>not unclear, and no<br/>thermal conflict?}
    R -- yes --> C[Decision model's call]
    R -- no --> DL[Deeper look<br/>Qwen3.8-27B decide/finish]
    G -. next_action = look_closer .-> DL
    DL --> C
    C --> F{Fire detected?}
    F -- yes --> D[Direction step<br/>burn tracker over the last 10 min]
    F -- no --> A{next_action asks for<br/>track_spread or alert?}
    A -- yes --> D
    A -- no --> AL
    D --> AL[Alert rules<br/>first fire of a flight, model's alert, cooldown]
    AL --> U[Status update to the console<br/>call, tools run, thermal, direction]
    U --> I{No new frames<br/>for 2 min, or stream ends?}
    I -- yes --> REP[End-of-burn report]
```

1. **Fire call.** As in the cascade: the decision model's answer stands at 0.80 or above, unless it is "unclear" or it
   contradicts the thermal camera (pixels at or above 80 C, but a call other than fire); otherwise the deeper look
   decides. In the same request the model also answers `next_action` (continue, look_closer, track_spread or alert);
   it can ask for a deeper look on a call the rule accepted, but a second look can never remove an accepted fire.
   The window is shown to the decision model in one of three views (`cascade.VIEWS`): the 8 frames at 640 x 512, at
   1280 x 1024, or `tiles16` (frames 1, 3, 5 and 7, each as four 1280 x 1024 tiles cut from a 2560 x 2048 copy).
   The classifier, the thermal facts and the deeper look always use the 640 frames.
2. **Fire detected, then direction.** Every window whose final call is fire runs the burn tracker
   (`burn_tracker.BurnTracker`). It compares 8 frames spread over the last 10 minutes of the flight (at least 5), removes
   camera motion, and reports the direction the hot area moved in frame terms ("toward top of frame"), or why it
   cannot tell. It is arithmetic on the thermal frames, with no model call. Windows that are not fire run it only when
   the model asks (for example on smoke).
3. **Alerts.** The first fire window of a flight always alerts, and the rule keeps trying on the next fire windows
   until that alert is delivered; the model can alert too; a repeat within 5 minutes is held back unless the status
   got worse.
   A step that fails after the decision model has answered (the deeper look, the tracker, an alert) is recorded on
   that window's update; the call already made stands and the burn carries on.
4. **End of burn.** When no frames arrive for 2 minutes, or the stream ends, `burn_report` writes the report: facts
   from code (times observed, fire windows, alerts, last direction), a narrative from the LLM under a strict schema,
   and policy checks that remove start or end times, speeds, areas and compass directions the data cannot support.

## Output

- `brief.md`: the brief as a table plus observations, inferences and limitations.
- `brief.json` holds:
  - the final brief and the raw writeup before the policy step;
  - the policy corrections;
  - all evidence, including raw top log-probs for every probe;
  - the planner's turns (finish reason, tool calls, token use);
  - a timed step trace and any decision-model calls.

The brief is decision support only. A person makes every call.
