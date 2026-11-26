#!/usr/bin/env bash
# Selection rules at equal keys read (Qwen3.8-27B, 524K tokens, 8 prompts):
# PinPoint selection with and without correction, Quest-style page selection, random blocks,
# each followed by state-swap trials at the first divergences.
#
# Environment variables (all optional):
#   HF_TOKEN             read from the environment only, used only to download the model and the source text
#   WORK                 output directory (default: work/set_a; same as experiments/accumulation, stages are shared)
#   SRC_JSONL            local copy of the source text file used to build prompts (default: downloaded)
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   LEAN_CAP             dense cache capacity in tokens (default here: 526336)
#   ENGINE_YARN_LEN      YaRN target length (default here: 524288)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   OVERLAP_REF, LQ_MANIFEST, P3_MANIFEST, R2_MANIFEST, R1_ITEMS, CONTROL_MANIFEST
#                        manifests of earlier prompt sets for the zero-overlap check; empty stand-ins if unset
#   METHODS              comma list (default: PINPOINT,PINPOINT_NOCORR,QUEST,RANDOM)
#   SKIP                 comma list of stages to skip (default: the accumulation-curve stages)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/set_a}"
OUT="$WORK/large_model/host1/out"
ITEMS="$WORK/items"
mkdir -p "$ITEMS" "$OUT"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export ENGINE_LEAN=1
export ENGINE_YARN_LEN="${ENGINE_YARN_LEN:-524288}"
export ENGINE_PREFILL_CHUNK="${ENGINE_PREFILL_CHUNK:-32768}"
export LEAN_CAP="${LEAN_CAP:-526336}"
export PINPOINT_LCAP="${PINPOINT_LCAP:-18432}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Step 0: pinned model snapshot and source text.
MODEL_DIR="$(python -c 'from pinpoint.decode import checkpoint; print(checkpoint.resolve_model_dir())')"
if [ -z "${SRC_JSONL:-}" ]; then
  SRC_JSONL="$(python -c 'from huggingface_hub import hf_hub_download as d; from pinpoint.tasks import case_plan as C; print(d(C.INFBENCH_REPO, C.INFBENCH_FILE, repo_type="dataset"))')"
fi
standin() { [ -f "$1" ] || printf '%s\n' "$2" > "$1"; }
OVERLAP_REF="${OVERLAP_REF:-$ITEMS/overlap_ref.json}";        standin "$OVERLAP_REF" '{}'
LQ_MANIFEST="${LQ_MANIFEST:-$ITEMS/empty_lq.json}";           standin "$LQ_MANIFEST" '{"cases": []}'
P3_MANIFEST="${P3_MANIFEST:-$ITEMS/empty_p3.json}";           standin "$P3_MANIFEST" '{"cases": []}'
R2_MANIFEST="${R2_MANIFEST:-$ITEMS/empty_r2.json}";           standin "$R2_MANIFEST" '{"cases": []}'
CONTROL_MANIFEST="${CONTROL_MANIFEST:-$ITEMS/empty_control.json}"; standin "$CONTROL_MANIFEST" '{"cases": []}'
R1_ITEMS="${R1_ITEMS:-$ITEMS/empty_r1.jsonl}";                [ -f "$R1_ITEMS" ] || : > "$R1_ITEMS"

# Step 1: build the 8 prompts (set curves).
if [ ! -f "$ITEMS/curves_items.jsonl" ]; then
  python experiments/accumulation/gen_items.py --set curves --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" --out "$ITEMS" \
    --overlap-ref "$OVERLAP_REF" --lq-manifest "$LQ_MANIFEST" --p3-manifest "$P3_MANIFEST" \
    --r2-manifest "$R2_MANIFEST" --r1-items "$R1_ITEMS" --control-manifest "$CONTROL_MANIFEST"
fi

# Step 2: free runs, forced passes and state-swap trials for the four methods
# (the accumulation-curve stages are skipped here and belong to experiments/accumulation).
python -m pinpoint.runners.accumulation_run --items "$ITEMS/curves_items.jsonl" --out "$OUT" --max-new 512 \
  --methods "${METHODS:-PINPOINT,PINPOINT_NOCORR,QUEST,RANDOM}" \
  --skip "${SKIP:-acc_none,acc_k0,acc_k1,acc_k16,acc_k64}"

# Step 3: tables (swap_tables.md and summarize.json are written into $WORK/large_model).
python experiments/accumulation/summarize.py --root "$WORK/large_model"
