# AI Firefighter: Wildfire Reconnaissance System

Mission software that turns a UAV's wildfire feed into a lightweight, structured reconnaissance brief for a CAL FIRE air attack supervisor. Instead of raw video, the system reports fire and smoke presence and extent, a relative description of how the fire is spreading and trending, and a confidence flag.

CIS 5980 AI Capstone (Fall 2026) - AI Engineering track

Demo video (burn monitor walkthrough): https://youtu.be/BBmZIieDCbM

## Problem

During an active wildfire, an air attack supervisor reconstructs the fire's state from choppy radio traffic and raw drone video, a slow and error-prone process. Deployed wildfire AI today focuses on early detection ("is there a fire?") from fixed cameras and satellites. Little that is publicly deployed converts a drone's live aerial feed into the structured situational picture a supervisor needs once a fire is already located and crews are responding. That gap is what this project targets.

## What it does

- **Input:** UAV video and optional thermal imagery, processed frame-by-frame as if it were a live feed.
- **Output:** a structured reconnaissance brief containing
  - fire and smoke presence and extent (from a fine-tuned detector)
  - relative spread direction and trend (from a deterministic thermal mask-tracker, written up in the brief)
  - a confidence flag

The system is decision-support, not autonomous dispatch: a human stays in the loop for any action taken on the brief.

## Approach

- **Detection:** fine-tune DINOv2-B with LoRA for fire/smoke on RGB frames, with CLIP as a zero-shot second opinion and calibrated thermal imagery when available.
- **Spread direction and trend:** track changes in the thermal hot area size and its center across frames, correcting for camera motion. When the evidence is insufficient, report "indeterminate".
- Frame handling uses OpenCV. A vision LLM (Qwen) checks selected frames and writes the brief; policy checks remove unsupported claims.

## Data

- **Training and initial evaluation:** FLAME 3 CV subset from the Sycan Marsh prescribed burn in Oregon (738 RGB/thermal frame sets).
- **Independent-burn evaluation:** FLAME 3 NADIR imagery from the Hanna Hammock prescribed burn in Florida (1,353 frames). This burn was not used to train the detector.
- **Future generalization:** Boreal Forest Fire dataset (UAV imagery from independent controlled burns), planned to test performance across other terrain and camera conditions.
- No training set is hand-labeled by the team. These are public research images of vegetation fires with no personal data.

FLAME 3 requires citation per its dataset terms (see Acknowledgements). The Boreal Forest Fire dataset is open access.

## Evaluation

- **Detection:** recall (primary, given the cost of a missed fire), plus precision and F1 on held-out splits.
- **Spread direction/trend:** assess whether thermal-derived, frame-relative direction and trend are supported by the imagery.
- **Product goal:** the brief should be readable and actionable in well under the time it takes to review the raw clip.

## Recon gateway

The pipeline that produces the brief lives in `src/recon_gateway/`. For a sequence of frames, the gateway:

1. runs the fine-tuned fire detector, a CLIP second opinion and the thermal tools on every frame;
2. tracks the hot area for trend and direction;
3. has a vision LLM check a few frames and write the brief as schema-checked JSON;
4. checks the brief against the measurements, so unsupported claims become "indeterminate".

In the gateway trials, model calls went through one LiteLLM proxy.. How it works: [`docs/gateway.md`](docs/gateway.md).
Example output: [`examples/briefs/`](examples/briefs/).

Results so far:

| Experiment | Question | Report |
|---|---|---|
| [`experiments/flame3-baselines`](experiments/flame3-baselines/) | Which detector and protocol for fire/no-fire on FLAME 3 | `report/flame3_results.html` |
| [`experiments/full-burn-benchmark`](experiments/full-burn-benchmark/) | How fast and how accurate is the detector over a whole burn, on which GPU and precision, and on a site it never saw | `report/full_burn_report.html` |
| [`experiments/gateway-model-trials`](experiments/gateway-model-trials/) | Which LLM build should run the gateway, should a decision model make the fire call, and does an observer guidance prompt help | `report/gateway_model_trials.html` |
| [`experiments/decision-cascade`](experiments/decision-cascade/) | Can the d3 decision models read the images and make the fire call, and does a cascade (d3 first, Qwen3.8 on low confidence) hold up over a whole burn | `report/decision_cascade_trials.html` |
| [`experiments/burn-monitor`](experiments/burn-monitor/) | Can the cascade run live over a whole burn (fire call, spread direction, alerts, end-of-burn report), which image view helps, and can a fine-tuned groundhog-1 replace d3 as the gate | `README.md` |

A one-page overview of the project's stages, with an architecture diagram and what each stage bought:
[`docs/project-stages.pdf`](docs/project-stages.pdf).

Main findings:

- **Thermal:** in the gateway trials, every Qwen3.8 build got fire status right on all 24 briefs with thermal data. Thermal measurements also support frame-relative spread tracking when camera motion is reliable.
- **Small RGB-only fires** remain the main failure. Sharper images or tiled views help the decision models see them, but FL-H and FL-I are still missed by the final monitor workflow. Qwen's deeper look at smaller frames does not recover them.
- **Speed:** detector GPU time is small relative to image upload time. In the burn-monitor trials, escalation to the deeper Qwen pass adds substantial time; the fine-tuned groundhog workflow took 32 minutes for the recorded Florida burn.
- **Decision cascade:** the earlier d3-to-Qwen cascade got 17 of 20 test sequences right. At higher image resolution, untouched d3 improved to 18 of 20 and got 118 of 123 labeled burn windows right as a gate alone.
- **Burn monitor:** the default gate is untouched d3 shown full 1280 x 1024 frames: 18 of 20 test sequences
  and 118 of 123 burn windows on the gate alone, up from 15 of 20 at 640 x 512. The image view did most of the work:
  the gate models squeeze every image into a fixed token budget, so small fires only show up when the gate gets
  sharper frames (d3) or each quarter frame as its own image (groundhog-1 and bison). As an experiment we also
  fine-tuned groundhog-1 (4B active parameters, one GPU) on our windows; it matched d3 at 1280 on held-out data and
  called every labeled burn window right (123 of 123) in the full workflow. Those fine-tuned weights are not released;
  the runbook retrains them on your own GPUs. Details and limits:
  [`experiments/burn-monitor/README.md`](experiments/burn-monitor/README.md),
  [`training/groundhog-sft/README.md`](training/groundhog-sft/README.md), [`serving/README.md`](serving/README.md).

## Repository structure

```
.
├── .github/workflows/ci.yml   # continuous integration (pytest)
├── src/recon_gateway/         # gateway, burn monitor, brief schema, policy checks, CLI
├── gateway/                   # LiteLLM proxy config, request logging, route checks
├── serving/                   # model servers (classifier, decision models) and vLLM settings
├── deploy/                    # hosted deployment and training-job configs
├── docker/                    # container images for the app, models, gateway, and console
├── compose.yaml               # local container stack
├── models/fire-detector/      # committed detector adapter, head, and serving config
├── training/                  # detector and decision-model fine-tuning, precision study
├── experiments/               # baselines, full-burn tests, gateway trials, burn monitor
├── examples/briefs/           # sample gateway-generated briefs
├── examples/burn-windows/     # frames and thermal overlays from both burns
├── docs/                      # gateway, container, and reproduction runbooks
├── webapp/                    # replay console demo
├── scripts/runbook/           # numbered setup, training, serving, and evaluation scripts
├── tests/                     # offline gateway and monitor tests
├── requirements.txt
├── README.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
└── LICENSE
```

## Quick start

```bash
git clone https://github.com/stephenyu2/ai-firefighter-recon
cd ai-firefighter-recon
```

### See the replay console (no GPU)

The front-end demo replays saved pipeline output, so it needs no servers, model
weights, or GPU. From the repo root:

```bash
python3 -m http.server --directory webapp 8000
# then open http://localhost:8000/monitor.html
```

The burn monitor replays the recorded Florida burn one flight at a time. For each
8-frame window it shows the inputs, the decision model's call and next action, the
0.80 confidence gate, and the final call. When the gate is not confident (or the
thermal camera contradicts a no-fire call) the window escalates to the Qwen deeper
look, which re-checks the frames and writes the brief; at the end of a flight the
end-of-burn report fills in. Switch the decision model between groundhog-1
fine-tuned and bison at the top. The narration is in [`webapp/demo_script.md`](webapp/demo_script.md).

The earlier per-sequence console, including the FL-H small-fire miss, is at
[`webapp/index.html`](webapp/index.html).

### Reproduce the results on your own GPUs

[`docs/runbook.md`](docs/runbook.md) rebuilds everything from public data and public base models on one multi-GPU node
from any provider (8 x H100 80 GB or 4 x B200): data preparation, training the fire detector and the groundhog-1
gate, serving every model behind the gateway, the evaluation, and publishing your weights to Hugging Face. The
numbered scripts are in [`scripts/runbook/`](scripts/runbook/).

### Run the stack in containers (one GPU)

Each component (fire classifier, decision-model gate, Qwen3.8-27B, LiteLLM gateway, recon app, replay console) runs
in its own container from [`compose.yaml`](compose.yaml), with weights mounted at run time. On one 96 GB GPU:

```bash
bash scripts/docker/1_get_weights.sh   # public weights
bash scripts/docker/2_up.sh            # build and start
bash scripts/docker/3_check.sh         # end-to-end smoke tests
```

`MODE=ci` runs the same stack with a CPU stub in place of the models, which is what CI does. Details, memory notes and
options are in [`docs/containers.md`](docs/containers.md).

### Generate a brief with running model servers

The rest of this section needs the model servers. To run the Python side:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Use Python 3.11 (what CI runs). The tests run offline. To make a brief you need:

- a fire classifier server and a vision LLM (see [`serving/`](serving/));
- the LiteLLM gateway in front of them (see [`gateway/`](gateway/)). The command below assumes it; the gateway also turns
  off Qwen3.8 thinking text on every request.

```bash
export RECON_CLASSIFIER_URL=http://127.0.0.1:4000/recon/classifier
export RECON_LLM_URL=http://127.0.0.1:4000/v1
export RECON_GATEWAY_KEY=your-gateway-key
PYTHONPATH=src python -m recon_gateway --frames path/to/rgb --tiffs path/to/tiffs --model qwen38-27b-fp8 --out brief
```

This writes `brief.md` and `brief.json`. To skip the gateway, `unset RECON_GATEWAY_KEY` (it takes precedence), point the URLs at
the servers, set `RECON_API_KEY` if they need one, and pass the served model name (`--model Qwen/Qwen3.8-27B`); thinking then stays at the server's default. Datasets go under `data/` (git-ignored) or wherever `RECON_DATA_ROOT`
points.

## Team and roles

| Member | Area |
| --- | --- |
| Caroline O'Sullivan | Data (dataset acquisition, preprocessing, splits); Documentation / repository |
| Spencer Theissen-Vang | Modeling (backbone selection and comparison, fine-tuning, recall-tuned thresholding) |
| Stephen Yu | Spread / direction mask-tracking baseline; replay console and burn monitor front end |
| Joe Lucas | Evaluation (metrics, test set, trend scoring); Application (assembling the brief; demo) |

## License

Released under the MIT License. See [LICENSE](LICENSE). Dataset licenses are separate and governed by their respective providers.

## Acknowledgements

FLAME 3 dataset: Hopkins, B., O'Neill, L., Marinaccio, M., Rowell, E., Parsons, R., Flanary, S., Nazim, I., Seielstad, C., Afghah, F. (2024). *FLAME 3 Dataset: Unleashing the Power of Radiometric Thermal UAV Imagery for Wildfire Management.* arXiv:2412.02831.
