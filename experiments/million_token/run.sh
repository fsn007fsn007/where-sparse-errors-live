#!/usr/bin/env bash
# One-million-token test (Qwen3.8-27B, 12 prompts at 1,048,576 tokens): whole-request time and item F1 of
# dense decoding after exact prefill versus the full PinPoint system (PointPref + PinKV + PinDec, corrected).
# One process per prompt and arm (a single process cannot hold two 1M-token prefills).
#
# Environment variables (all optional unless stated):
#   HF_TOKEN             read from the environment only, used only to download the model and the source text
#   WORK                 output directory (default: work/million_token)
#   SRC_JSONL            local copy of the source text file used to build the long-list prompts (default: downloaded)
#   RULER_REPO           required for the retrieval prompts: a checkout of the RULER benchmark repository
#                        (provides scripts/data/synthetic/niah.py and scripts/synthetic.yaml); python needs
#                        its requirements (for example yaml, nltk, wonderwords, tenacity)
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   ENGINE_YARN_LEN      YaRN target length (here: 1048576)
#   LEAN_CAP             dense cache capacity in tokens (here: 1050624)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   RULER_SRC            source tree (containing lsa/evaluation/accuracy/grading, the RULER answer scorer) used to
#                        score retrieval answers (only needed to score the retrieval items)
#   P1_ITEMS, P1_REFS    optional: items file and reference JSON for the forced-path margin diagnostics
#                        (trajectory_margin_run); skipped if unset
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/million_token}"
ITEMS="$WORK/items"
OUT="$WORK/million_token/G1/out/G1"
mkdir -p "$ITEMS" "$OUT/F"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export ENGINE_LEAN=1
export ENGINE_YARN_LEN=1048576
export ENGINE_PREFILL_CHUNK="${ENGINE_PREFILL_CHUNK:-32768}"
export LEAN_CAP=1050624
export PINPOINT_LCAP="${PINPOINT_LCAP:-18432}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Step 0: pinned model snapshot and source text.
MODEL_DIR="$(python -c 'from pinpoint.decode import checkpoint; print(checkpoint.resolve_model_dir())')"
if [ -z "${SRC_JSONL:-}" ]; then
  SRC_JSONL="$(python -c 'from huggingface_hub import hf_hub_download as d; from pinpoint.tasks import case_plan as C; print(d(C.INFBENCH_REPO, C.INFBENCH_FILE, repo_type="dataset"))')"
fi
[ -f "$ITEMS/overlap_ref.json" ] || printf '%s\n' '{}' > "$ITEMS/overlap_ref.json"
[ -f "$ITEMS/empty_m1.json" ] || printf '%s\n' '{"cases": []}' > "$ITEMS/empty_m1.json"

# Step 1: build the 12 prompts: 6 long-list prompts (docs 3000..3005) and 6 retrieval prompts (docs 3100..3105).
if [ ! -f "$ITEMS/items_long_1m.jsonl" ]; then
  python experiments/million_token/gen_items_long.py --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" --out "$ITEMS" \
    --overlap-ref "$ITEMS/overlap_ref.json" --m1-manifest "$ITEMS/empty_m1.json"
fi
if [ ! -f "$ITEMS/items_ruler_1m.jsonl" ]; then
  : "${RULER_REPO:?set RULER_REPO to a checkout of the RULER benchmark repository}"
  python experiments/million_token/ruler_samples.py --ruler-dir "$RULER_REPO" --tokenizer "$MODEL_DIR" --length 1048576 \
    --seed 20261130 --samples 2 --save-dir "$ITEMS/ruler_out" --tasks niah_single_1,niah_multikey_1,niah_multivalue
  python experiments/million_token/gen_items_ruler.py --ruler-out "$ITEMS/ruler_out" --tokenizer "$MODEL_DIR" --out "$ITEMS" \
    --overlap-ref "$ITEMS/overlap_ref.json" --long-manifest "$ITEMS/manifest_long_1m.json"
fi
cat "$ITEMS/items_long_1m.jsonl" "$ITEMS/items_ruler_1m.jsonl" > "$ITEMS/items_1m.jsonl"

# Step 2: one process per prompt and arm. Arms: exact (exact prefill + dense FA3), ppd (PointPref prefill + dense FA3),
# full system (PointPref + PinKV + PinDec + corrected, Triton refresh); the ppd arm is run for the long-list prompts only.
python - "$ITEMS/items_1m.jsonl" > "$ITEMS/cases.txt" <<'EOF'
import json, sys
for line in open(sys.argv[1], encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        print("%s|%d|%s" % (r["task"], int(r["doc_id"]), "long" if r["task"].startswith("long_") else "short"))
EOF
while IFS='|' read -r task doc kind; do
  [ -z "$task" ] && continue
  python -m pinpoint.runners.long_answers_1m_run --kind exact --case "$task|$doc" --items "$ITEMS/items_1m.jsonl" --out "$OUT" --group G1 --max-new 1024
  if [ "$kind" = long ]; then
    python -m pinpoint.runners.long_answers_1m_run --kind ppd --case "$task|$doc" --items "$ITEMS/items_1m.jsonl" --out "$OUT" --group G1 --max-new 1024
  fi
  python -m pinpoint.runners.million_token_run --items "$ITEMS/items_1m.jsonl" --case "$task|$doc" --out "$OUT/F" --group F --max-new 1024
done < "$ITEMS/cases.txt"

# Optional: forced-path margins at the first Triton versus eager divergence (524K prompts, so a shorter context).
if [ -n "${P1_ITEMS:-}" ] && [ -n "${P1_REFS:-}" ]; then
  for mode in triton eager; do
    ENGINE_YARN_LEN=524288 LEAN_CAP=526336 python -m pinpoint.runners.trajectory_margin_run --mode "$mode" \
      --items "$P1_ITEMS" --refs "$P1_REFS" --out "$WORK/million_token/G1/out/P1" --max-new 512
  done
fi

# Step 3: per-prompt table, paired differences with prompt-level bootstrap CI (MILLION_TOKEN_SUMMARY.md and
# final_1m_numbers.json are written into $WORK/million_token; reads PINPOINT_ROOT).
python experiments/million_token/summarize.py
