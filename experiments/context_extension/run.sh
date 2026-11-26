#!/usr/bin/env bash
# Context extension (Qwen3.8-27B, 16 paired prompts): 262K tokens without YaRN (C1), 262K with YaRN (C2),
# 524K with YaRN (C3). C3 is the layer-matched run of the same 16 prompts (experiments/layer_matched_27b).
#
# Environment variables (all optional):
#   HF_TOKEN             read from the environment only, used only to download the model and the source text
#   WORK                 output directory (default: work/layer_matched; shared with experiments/layer_matched_27b)
#   SRC_JSONL            local copy of the source text file used to build prompts (default: downloaded)
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   LEAN_CAP             dense cache capacity in tokens (default here: 526336)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   ENGINE_YARN_LEN      set by this script per condition: 262144 (C1) or 524288 (C2, C3)
#   OVERLAP_REF, LQ_MANIFEST, P3_MANIFEST, R2_MANIFEST, R1_ITEMS, CONTROL_MANIFEST, EXTRA_MANIFESTS
#                        manifests of earlier prompt sets for the zero-overlap check; empty stand-ins if unset
#   RUN_C3               1 to also run C3 here (the first 16 prompts of the 524K set, profile e1); default 0
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/layer_matched}"
ITEMS="$WORK/items"
OUT="$WORK/host1/out"
mkdir -p "$ITEMS" "$OUT/e3y" "$OUT/e3n"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export ENGINE_LEAN=1
export ENGINE_PREFILL_CHUNK="${ENGINE_PREFILL_CHUNK:-32768}"
export LEAN_CAP="${LEAN_CAP:-526336}"
export PINPOINT_LCAP="${PINPOINT_LCAP:-18432}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Step 0: pinned model snapshot, source text, overlap-check inputs.
export ENGINE_YARN_LEN=524288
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

gen() {  # gen <set>
  python experiments/layer_matched_27b/gen_items.py --set "$1" --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" --out "$ITEMS" \
    --overlap-ref "$OVERLAP_REF" --lq-manifest "$LQ_MANIFEST" --p3-manifest "$P3_MANIFEST" --r2-manifest "$R2_MANIFEST" \
    --extra-manifests "${EXTRA_MANIFESTS:-}" --r1-items "$R1_ITEMS" --control-manifest "$CONTROL_MANIFEST"
}

# Step 1: build the 16 prompts at 262,144 tokens (set e3: the first 16 prompts of the 524K set with fewer filler paragraphs).
[ -f "$ITEMS/e3_items.jsonl" ] || gen e3

# Step 2: C1 (262K, the checkpoint's own rotation, no YaRN) and C2 (262K, YaRN as at 524K); profile e3.
ENGINE_YARN_LEN=262144 python -m pinpoint.runners.layer_matched_run --items "$ITEMS/e3_items.jsonl" --out "$OUT/e3n" --max-new 512 --profile e3
ENGINE_YARN_LEN=524288 python -m pinpoint.runners.layer_matched_run --items "$ITEMS/e3_items.jsonl" --out "$OUT/e3y" --max-new 512 --profile e3

# Optional: C3 (524K, YaRN) for the same 16 prompts, run with the layer-matched code and arms (profile e1).
if [ "${RUN_C3:-0}" = 1 ]; then
  [ -f "$ITEMS/e1_items.jsonl" ] || gen e1
  mkdir -p "$OUT/e1"
  KEYS="$(python -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
print(",".join("%s|%d" % (r["task"], int(r["doc_id"]) - 200000) for r in rows))' "$ITEMS/e3_items.jsonl")"
  ENGINE_YARN_LEN=524288 python -m pinpoint.runners.layer_matched_run --items "$ITEMS/e1_items.jsonl" --out "$OUT/e1" --max-new 512 --profile e1 --only "$KEYS"
fi

# Step 3: tables (layer_matched_tables.md and summarize.json are written into $WORK; the C3 column needs the e1 run).
python experiments/layer_matched_27b/summarize.py --root "$WORK"
