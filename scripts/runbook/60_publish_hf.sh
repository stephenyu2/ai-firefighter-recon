#!/bin/bash
# Step 6 (optional): upload the weights you trained to Hugging Face as PRIVATE model repos.
#   HF_NAMESPACE=<your user or org> (required), HF_TOKEN=<write token> in the environment (required, never printed).
#   Set the write token only for this script, in a subshell, without it landing in your shell history:
#     (read -rs HF_TOKEN && export HF_TOKEN && HF_NAMESPACE=your-hf-user bash scripts/runbook/60_publish_hf.sh)
#   Steps 1 to 5 pass HF_TOKEN into containers that run third-party setup code, so give them a read token or none.
# Uploads:
#   $HF_NAMESPACE/flame3-dinov2b-lora-fire       detector final_dinov2b_lora_strongaug (adapter/, head.pt, serving_config.json)
#   $HF_NAMESPACE/flame3-dinov2g-qlora-fire      detector final_dinov2g_qlora, if trained
#   $HF_NAMESPACE/groundhog-1-fire-gate-tiles16  groundhog fine-tune final/, with groundhog-1's LICENSE and NOTICE files
#   $HF_NAMESPACE/qwen3.8-27b-flames-probe       merged probe model (55.6 GB), only with PUBLISH_QWEN_PROBE=1
# Repo names can be changed with HF_REPO_DETECTOR, HF_REPO_DETECTOR_GIANT, HF_REPO_GROUNDHOG, HF_REPO_PROBE.
# hf upload creates a missing repo as private and skips files already uploaded, so this can be run again.
# Nothing becomes public here: read groundhog-1's licence terms before you change any repo's visibility.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
HF=$VENV/bin/hf
[ -x "$HF" ] || die "no hf CLI in $VENV; run 00_setup.sh first"
[ -n "${HF_NAMESPACE:-}" ] || die "set HF_NAMESPACE to your Hugging Face user or organization"
[ -n "${HF_TOKEN:-}" ] || die "set HF_TOKEN (a write token) for this script only; see the comment at the top"
"$HF" auth whoami >/dev/null 2>&1 || die "the HF_TOKEN in the environment was not accepted"

card() {  # card FOLDER TITLE BASE_MODEL BODY: writes README.md into FOLDER unless one is there
  [ -f "$1/README.md" ] && return
  cat >"$1/README.md" <<EOF
---
base_model: $3
tags: [wildfire, flame3]
---
# $2

$4

Trained with the AI Firefighter recon repo (branch feature/burn-monitor), following docs/runbook.md.
Training data: FLAME 3 (Hopkins et al. 2024, arXiv:2412.02831, DOI 10.21227/w0mz-aq48); cite it when you use these weights.
Research use only; not for operational fire decisions.
EOF
}

upload() {  # upload REPO FOLDER
  log "uploading $2 to $1 (private)"
  "$HF" upload "$1" "$2" . --repo-type model --private
}

# groundhog-1's licence and notice files go with the derived weights. Resolve them before any upload, so a stop here
# leaves nothing half published.
GH=$CKPT/groundhog/groundhog-fire-gate/final
if [ -d "$GH" ] && ! ls "$GH"/LICENSE* "$GH"/NOTICE* >/dev/null 2>&1; then
  lic=$WORK/groundhog-1-license
  for pat in "LICENSE*" "NOTICE*"; do
    "$HF" download "$GROUNDHOG_REPO" --revision "$GROUNDHOG_REV" --include "$pat" --local-dir "$lic" --quiet >/dev/null
  done
  if ls "$lic"/LICENSE* >/dev/null 2>&1; then
    cp "$lic"/LICENSE* "$GH"/; cp "$lic"/NOTICE* "$GH"/ 2>/dev/null || true
  elif [ "${GROUNDHOG_TERMS_READ:-0}" != 1 ]; then
    die "found no LICENSE file in $GROUNDHOG_REPO (nothing was uploaded). Read its model card for the licence terms; if
       they allow sharing derived weights, run again with GROUNDHOG_TERMS_READ=1 and add the terms to the model card yourself"
  fi
fi

D=$CKPT/detector/dinov2b_lora_strongaug/final_dinov2b_lora_strongaug
if [ -f "$D/head.pt" ]; then
  card "$D" "DINOv2-B LoRA fire detector (FLAME 3)" facebook/dinov2-base \
    "LoRA adapter (adapter/), linear head (head.pt, a torch state_dict) and serving_config.json for serving/fire_classifier in the repo."
  upload "${HF_REPO_DETECTOR:-$HF_NAMESPACE/flame3-dinov2b-lora-fire}" "$D"
else
  log "no detector checkpoint at $D, skipping"
fi
DG=$CKPT/detector/dinov2g_qlora/final_dinov2g_qlora
if [ -f "$DG/head.pt" ]; then
  card "$DG" "DINOv2-g QLoRA fire detector (FLAME 3)" facebook/dinov2-giant \
    "QLoRA adapter, linear head and serving_config.json; served as detector_giant/ by serving/fire_classifier."
  upload "${HF_REPO_DETECTOR_GIANT:-$HF_NAMESPACE/flame3-dinov2g-qlora-fire}" "$DG"
fi

if [ -d "$GH" ]; then
  card "$GH" "groundhog-1 fine-tuned as a wildfire fire-status gate (tiles16 view)" "$GROUNDHOG_REPO" \
    "Full fine-tune of $GROUNDHOG_REPO (revision $GROUNDHOG_REV) on FLAME 3 windows in the tiles16 view, served with serving/groundhog/serve.sh. This is a derivative of groundhog-1: its LICENSE and NOTICE files are included and its terms apply."
  upload "${HF_REPO_GROUNDHOG:-$HF_NAMESPACE/groundhog-1-fire-gate-tiles16}" "$GH"
else
  log "no groundhog fine-tune at $GH, skipping"
fi

QP=$CKPT/qwen-probe/qwen-probe/final
if [ "${PUBLISH_QWEN_PROBE:-0}" = 1 ]; then
  [ -f "$QP/config.json" ] || die "no merged probe model at $QP"
  upload "${HF_REPO_PROBE:-$HF_NAMESPACE/qwen3.8-27b-flames-probe}" "$QP"   # the trainer already copied Qwen's licence and README
fi
log "done. Each upload printed its commit URL; pin that revision when you serve the weights."
