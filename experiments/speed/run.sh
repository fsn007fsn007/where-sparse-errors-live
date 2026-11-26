#!/usr/bin/env bash
# Speed (Qwen3.8-27B, 524K tokens, one H200-class GPU): whole-request time attribution (prefill, decode per
# token, pinned versus dense step), and the PointPref prefill ablation. One prompt per process.
#
# Environment variables:
#   HF_TOKEN             read from the environment only, used only to download the model
#   WORK                 output directory (default: work/speed); also exported as PINPOINT_ROOT
#   ITEMS_A0             items file (jsonl, one prompt per line with task, doc_id, prompt, reference_items; the
#                        format written by the gen_items scripts). Default: the 65-prompt file of
#                        experiments/quality_estimate if it exists under work/quality
#   CASES                semicolon list of "task|doc" cases, default:
#                        "long_listmvn48_524288|7000;long_listmv48_524288|7100;long_listmv48_524288|7101"
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   LEAN_CAP             dense cache capacity in tokens (default here: 526336)
#   ENGINE_YARN_LEN      YaRN target length (default here: 524288)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   SMOKE                1 for a wiring test on a truncated prompt (chunk 4096); skips the summary
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/speed}"
ITEMS_A0="${ITEMS_A0:-work/quality/lq/work/items/items_lq.jsonl}"
CASES="${CASES:-long_listmvn48_524288|7000;long_listmv48_524288|7100;long_listmv48_524288|7101}"
[ -f "$ITEMS_A0" ] || { echo "set ITEMS_A0 to an items file (see the header of this script)" >&2; exit 2; }
mkdir -p "$WORK/engine"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export ENGINE_LEAN=1
export ENGINE_YARN_LEN="${ENGINE_YARN_LEN:-524288}"
export ENGINE_PREFILL_CHUNK="${ENGINE_PREFILL_CHUNK:-32768}"
export LEAN_CAP="${LEAN_CAP:-526336}"
export PINPOINT_LCAP="${PINPOINT_LCAP:-18432}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SMOKE_FLAG=""
if [ "${SMOKE:-0}" = 1 ]; then SMOKE_FLAG="--smoke"; export ENGINE_PREFILL_CHUNK=4096; fi

# Step 0: pinned model snapshot (downloaded on first use).
python -c 'from pinpoint.decode import checkpoint; print(checkpoint.resolve_model_dir())'

# Step 1: prompts are the items file above (built by the gen_items scripts).

# Step 2: per case, one process each.
IFS=';' read -r -a CASE_ARR <<< "$CASES"
for C in "${CASE_ARR[@]}"; do
  [ -z "$C" ] && continue
  SAFE="$(printf '%s' "$C" | tr '|' '_')"
  # Whole request: exact prefill + dense FA3 versus PointPref v3 prefill + PinDec; prefill, decode and request times.
  python -m pinpoint.runners.whole_request_run --items-a0 "$ITEMS_A0" --case "$C" \
    --out "$WORK/engine/whole_request_run/out/$SAFE" --max-new 512 $SMOKE_FLAG
  # PointPref prefill ablation: single-piece switches (norm, resadd, silu, gnorm, glue, layout, cache) and the full build.
  python -m pinpoint.runners.prefill_v3_run --items-a0 "$ITEMS_A0" --case "$C" \
    --out "$WORK/engine/prefill_v3_run/out/$SAFE" --max-new 512 $SMOKE_FLAG
done

# Step 3: summary table. The case list is the constant CASES at the top of summarize_whole_request.py;
# set it to your cases (task_doc with the bar replaced by an underscore) before running.
if [ "${SMOKE:-0}" != 1 ]; then
  python experiments/speed/summarize_whole_request.py
fi
