#!/usr/bin/env bash
# Layer-matched test (Qwen3.8-27B, 524K tokens with YaRN, 32 prompts): restore recurrent state of
# thirds of the Gated DeltaNet layers versus the attention cache; factorial cells and transplants.
#
# Environment variables (all optional):
#   HF_TOKEN             read from the environment only, used only to download the model and the source text
#   WORK                 output directory (default: work/layer_matched; shared with experiments/context_extension)
#   SRC_JSONL            local copy of the source text file used to build prompts (default: downloaded)
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   LEAN_CAP             dense cache capacity in tokens (default here: 526336)
#   ENGINE_YARN_LEN      YaRN target length (here: 524288)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   OVERLAP_REF, LQ_MANIFEST, P3_MANIFEST, R2_MANIFEST, R1_ITEMS, CONTROL_MANIFEST, EXTRA_MANIFESTS
#                        manifests of earlier prompt sets for the zero-overlap check; empty stand-ins if unset
#   SKIP                 comma list of stage names to skip (resumable stages are listed in the runner)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/layer_matched}"
ITEMS="$WORK/items"
OUT="$WORK/host1/out"
mkdir -p "$ITEMS" "$OUT/e1"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export ENGINE_LEAN=1
export ENGINE_YARN_LEN=524288
export ENGINE_PREFILL_CHUNK="${ENGINE_PREFILL_CHUNK:-32768}"
export LEAN_CAP="${LEAN_CAP:-526336}"
export PINPOINT_LCAP="${PINPOINT_LCAP:-18432}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Step 0: pinned model snapshot, source text, overlap-check inputs.
MODEL_DIR="$(python -c 'from pinpoint.decode import checkpoint; print(checkpoint.resolve_model_dir())')"
if [ -z "${SRC_JSONL:-}" ]; then
  SRC_JSONL="$(python -c 'from huggingface_hub import hf_hub_download as d; from pinpoint.tasks import case_plan as C; print(d(C.INFBENCH_REPO, C.INFBENCH_FILE, repo_type="dataset"))')"
fi
standin() { [ -f "$1" ] || printf '%s\n' "$2" > "$1"; }
OVERLAP_REF="${OVERLAP_REF:-$ITEMS/overlap_ref.json}";            standin "$OVERLAP_REF" '{}'
LQ_MANIFEST="${LQ_MANIFEST:-$ITEMS/empty_lq.json}";               standin "$LQ_MANIFEST" '{"cases": []}'
P3_MANIFEST="${P3_MANIFEST:-$ITEMS/empty_p3.json}";               standin "$P3_MANIFEST" '{"cases": []}'
R2_MANIFEST="${R2_MANIFEST:-$ITEMS/empty_r2.json}";               standin "$R2_MANIFEST" '{"cases": []}'
CONTROL_MANIFEST="${CONTROL_MANIFEST:-$ITEMS/empty_control.json}"; standin "$CONTROL_MANIFEST" '{"cases": []}'
R1_ITEMS="${R1_ITEMS:-$ITEMS/empty_r1.jsonl}";                    [ -f "$R1_ITEMS" ] || : > "$R1_ITEMS"

# Step 1: build the 32 prompts (set e1: docs 14001..14032, odd = multi-value list, even = distractor variant).
if [ ! -f "$ITEMS/e1_items.jsonl" ]; then
  python experiments/layer_matched_27b/gen_items.py --set e1 --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" --out "$ITEMS" \
    --overlap-ref "$OVERLAP_REF" --lq-manifest "$LQ_MANIFEST" --p3-manifest "$P3_MANIFEST" --r2-manifest "$R2_MANIFEST" \
    --extra-manifests "${EXTRA_MANIFESTS:-}" --r1-items "$R1_ITEMS" --control-manifest "$CONTROL_MANIFEST"
fi

# Step 2: dense trajectory, first-divergence site, pre-fixed sites (F1, F16, F64), factorial cells, transplants,
# 16-layer subsets and the window pass (profile e1). Stages are resumable.
python -m pinpoint.runners.layer_matched_run --items "$ITEMS/e1_items.jsonl" --out "$OUT/e1" --max-new 512 \
  --profile e1 ${SKIP:+--skip "$SKIP"}

# Step 3: tables (layer_matched_tables.md and summarize.json are written into $WORK).
python experiments/layer_matched_27b/summarize.py --root "$WORK"
