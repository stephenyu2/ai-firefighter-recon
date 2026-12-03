#!/bin/bash
# Step 1: download FLAME 3 on this machine and build every folder the training and evaluation read, under
# RECON_DATA_ROOT. CPU only. About 42 GB to download; under 5 minutes of preparation on 8 or more cores.
#   1. download the two Kaggle mirrors (Sycan Marsh CV subset, Hanna Hammock NADIR subset)
#   2. unzip (the NADIR zip only in part: the folders the code reads)
#   3. experiments/full-burn-benchmark/prep_florida.py      -> flame3_nadir_prepped/{crop,full,index.csv}
#   4. Celsius TIFF cache (fullburn_cascade.celsius)        -> florida_celsius/
#   5. experiments/gateway-model-trials/make_sequences.py   -> recon_sequences/
#   6. experiments/burn-monitor/prep_hires.py --width 2560 --all-sycan -> flame3_nadir_prepped/crop2560, flame3_cv_2560
#   7. count check, then the offline tests
# KEEP_ZIPS=1 keeps the zips (about 42 GB). PREP_1280=1 also writes the 1280 x 1024 copies (d3 comparisons only).
# Resumable: every step checks its outputs first and runs again when one of them is incomplete. FORCE=1 redoes the
# preparation steps; FORCE_STEPS="prep-hires-2560" (marker names, see $STATE) redoes only the steps it names. The
# downloads and unzips are redone only when FORCE_STEPS names unzip-cv or unzip-nadir, never by FORCE=1 alone.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
need curl; need unzip
PY=$VENV/bin/python
[ -x "$PY" ] || die "no client venv at $VENV; run 00_setup.sh first"
D=$RECON_DATA_ROOT
cd "$D"

fetch() {  # fetch SLUG ZIP: anonymous Kaggle download, or the kaggle CLI when KAGGLE_USERNAME/KAGGLE_KEY are set
  local slug=$1 zip=$2
  [ -f "$zip" ] && return
  log "downloading $slug"
  if curl -L --fail --retry 5 --retry-delay 10 -o "$zip.part" "$KAGGLE_URL/$slug"; then
    mv "$zip.part" "$zip"
  elif [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
    rm -f "$zip.part"
    "$VENV/bin/pip" install -q kaggle
    "$VENV/bin/kaggle" datasets download -d "$slug" -p "$D"
    mv "$D/${slug#*/}.zip" "$zip"
  else
    rm -f "$zip.part"
    die "download of $slug failed. Set KAGGLE_USERNAME and KAGGLE_KEY (a Kaggle API token) and run again,
       or fetch FLAME 3 from IEEE DataPort (DOI 10.21227/w0mz-aq48) by hand."
  fi
}

# ---- 1 and 2: download and unzip (the two downloads run side by side) ----
# FORCE=1 does not apply here: the zips are deleted after unzipping, so it would download 42 GB again
unzipped() { [ -f "$STATE/$1.done" ] && [[ " ${FORCE_STEPS:-} " != *" $1 "* ]]; }
pids=()
unzipped unzip-cv || { fetch "$KAGGLE_CV" flame3_cv.zip & pids+=($!); }
unzipped unzip-nadir || { fetch "$KAGGLE_NADIR" flame3_nadir.zip & pids+=($!); }
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || die "a download failed; see the messages above"; done
if ! unzipped unzip-cv; then
  log "unzipping the Sycan Marsh CV subset"
  unzip -q -o flame3_cv.zip -d flame3_cv
  n=$(count flame3_cv); [ "$n" -eq 2952 ] || die "flame3_cv has $n files, expected 2952"
  mark unzip-cv; [ "${KEEP_ZIPS:-0}" = 1 ] || rm -f flame3_cv.zip
fi
if ! unzipped unzip-nadir; then
  log "unzipping the Hanna Hammock NADIR subset (RGB JPGs and raw thermal TIFFs only)"
  unzip -q -o flame3_nadir.zip '*/raw_rgb_jpg/*' '*/raw_thermal_tiff/*' '*/raw_jpg_rgb/*' '*README*' -d flame3_nadir
  n=$(count "flame3_nadir/Hanna Hammock"); [ "$n" -ge 2172 ] || die "flame3_nadir has $n files, expected 2172"
  mark unzip-nadir; [ "${KEEP_ZIPS:-0}" = 1 ] || rm -f flame3_nadir.zip
fi

cd "$REPO"
# ---- 3: Florida crops, full frames and index ----
if ! marked prep-florida || [ "$(count "$D/flame3_nadir_prepped/crop" '*.jpg')" -ne 1353 ] \
   || [ "$(count "$D/flame3_nadir_prepped/full" '*.jpg')" -ne 1353 ]; then
  log "prep_florida.py"
  "$PY" experiments/full-burn-benchmark/prep_florida.py
  mark prep-florida
fi

# ---- 4: Celsius TIFF cache (the burn set and the groundhog rows read it; nothing else creates the folder) ----
if [ "$(count "$D/florida_celsius" '*.tiff')" -ne 816 ]; then
  log "Celsius TIFF cache"
  "$PY" - <<'EOF'
import sys
sys.path.insert(0, "experiments/decision-cascade")
import fullburn_cascade as fb
fb.CELSIUS.mkdir(parents=True, exist_ok=True)
n = sum(fb.celsius(r) is not None for *_, w in fb.windows() for r in w.itertuples())
print(n, "Celsius TIFFs in", fb.CELSIUS)
EOF
fi

# ---- 5: the 16 Florida test sequences (the 4 Sycan ones read flame3_cv directly) ----
log "make_sequences.py"
"$PY" experiments/gateway-model-trials/make_sequences.py
if command -v git >/dev/null && ! git -C "$REPO" diff --quiet -- experiments/gateway-model-trials/sequences.json 2>/dev/null; then
  log "WARNING: make_sequences.py changed the committed sequences.json; check git diff before trusting the test set"
fi

# ---- 6: 2560 x 2048 copies for the tiles16 view (Florida, all 738 Sycan frames) ----
if ! marked prep-hires-2560 || [ "$(count "$D/flame3_nadir_prepped/crop2560" '*.jpg')" -ne 1353 ] \
   || [ "$(count "$D/flame3_cv_2560/Fire" '*.jpg')" -ne 587 ] || [ "$(count "$D/flame3_cv_2560/No Fire" '*.jpg')" -ne 116 ]; then
  log "prep_hires.py --width 2560 --all-sycan (35 Sycan fire frames are skipped by design)"
  "$PY" experiments/burn-monitor/prep_hires.py --width 2560 --all-sycan
  mark prep-hires-2560
fi
if [ "${PREP_1280:-0}" = 1 ] && ! marked prep-hires-1280; then
  log "prep_hires.py (1280 x 1024 copies, for the d3 comparisons)"
  "$PY" experiments/burn-monitor/prep_hires.py
  mark prep-hires-1280
fi

# ---- 7: check the counts ----
bad=0
check() {  # check LABEL ACTUAL EXPECTED
  if [ "$2" -eq "$3" ]; then printf '  ok   %-44s %s\n' "$1" "$2"; else printf '  FAIL %-44s %s (expected %s)\n' "$1" "$2" "$3"; bad=1; fi
}
log "data check"
check "flame3_cv files" "$(count "$D/flame3_cv")" 2952
check "flame3_nadir_prepped/crop" "$(count "$D/flame3_nadir_prepped/crop" '*.jpg')" 1353
check "flame3_nadir_prepped/full" "$(count "$D/flame3_nadir_prepped/full" '*.jpg')" 1353
check "flame3_nadir_prepped/crop2560" "$(count "$D/flame3_nadir_prepped/crop2560" '*.jpg')" 1353
check "florida_celsius" "$(count "$D/florida_celsius" '*.tiff')" 816
check "recon_sequences rgb frames (16 x 8)" "$(find "$D/recon_sequences" -path '*/rgb/*.jpg' 2>/dev/null | wc -l | tr -d ' ')" 128
check "recon_sequences tiff frames (4 x 8)" "$(find "$D/recon_sequences" -path '*/tiff/*.tiff' 2>/dev/null | wc -l | tr -d ' ')" 32
check "flame3_cv_2560/Fire" "$(count "$D/flame3_cv_2560/Fire" '*.jpg')" 587
check "flame3_cv_2560/No Fire" "$(count "$D/flame3_cv_2560/No Fire" '*.jpg')" 116
[ "$bad" = 0 ] || die "data check failed; rerun this script (it resumes) or see docs/runbook.md, step 1"
du -sh "$D"/* 2>/dev/null || true

log "offline tests"
"$PY" -m pytest -q tests
log "data done"
