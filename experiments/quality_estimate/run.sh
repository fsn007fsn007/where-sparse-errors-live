#!/usr/bin/env bash
# Quality estimate (Qwen3.8-27B, 524K tokens): paired item F1 of dense FA3 decoding after exact prefill,
# PinPoint without correction, and PinPoint with correction (eager and Triton refresh), plus the
# prefill exactness audit and timing. Optionally the 32 new frozen cases (set B).
#
# Environment variables (all optional):
#   HF_TOKEN             read from the environment only, used only to download the model and the source text
#   WORK                 output directory (default: work/quality); also exported as PINPOINT_ROOT,
#                        which the summarizers use to find the run directories
#   SRC_JSONL            local copy of the source text file used to build prompts (default: downloaded)
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   LEAN_CAP             dense cache capacity in tokens (default here: 526336)
#   ENGINE_YARN_LEN      YaRN target length (default here: 524288)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   OVERLAP_REF          reference list of earlier prompts for the zero-overlap check (empty stand-in if unset)
#   GROUP_LIST           groups to run (default: "G1 G2 G3 G4"; the prompts are dealt into four groups)
#   EAGER_ARMS           arms of the eager corrected run (default: Corr)
#   RUN_SET_B            1 to also build and run the 32-prompt set B (default: 0)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/quality}"
ITEMS="$WORK/lq/work/items"
GROUP_LIST="${GROUP_LIST:-G1 G2 G3 G4}"
mkdir -p "$ITEMS" "$WORK/paper"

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
OVERLAP_REF="${OVERLAP_REF:-$ITEMS/overlap_ref.json}"
[ -f "$OVERLAP_REF" ] || printf '%s\n' '{}' > "$OVERLAP_REF"

# Step 1: build the 65 prompts (33 distractor variants + 32 multi-value lists), dealt into four groups, and verify.
if [ ! -f "$ITEMS/manifest_lq.json" ]; then
  python experiments/quality_estimate/gen_items.py --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" --out "$ITEMS" --overlap-ref "$OVERLAP_REF"
fi
for g in $GROUP_LIST; do
  python experiments/quality_estimate/verify_items.py --items "$ITEMS/items_lq_$g.jsonl" --manifest "$ITEMS/manifest_lq.json" \
    --groups "$ITEMS/LQ_GROUPS.json" --group "$g" --tokenizer "$MODEL_DIR" --max-new 512
done

# Step 2a: dense FA3 after exact prefill, and PinPoint without correction after PointPref prefill.
for g in $GROUP_LIST; do
  python -m pinpoint.runners.exact_vs_pointpref_run --group "$g" --groups-json "$ITEMS/LQ_GROUPS.json" \
    --items "$ITEMS/items_lq_$g.jsonl" --out "$WORK/lq/$g/out/$g" --max-new 512
done

# Step 2b: reference token lists (dense and uncorrected) taken from the recorded rows.
python - "$WORK" "$ITEMS" <<'EOF'
import glob, json, os, sys
work, items = sys.argv[1], sys.argv[2]
cases = [c for v in json.load(open(os.path.join(items, "LQ_GROUPS.json"), encoding="utf-8"))["groups"].values() for c in v]
rec = {}
for f in sorted(glob.glob(os.path.join(work, "lq", "G*", "out", "G*", "xvp_rows_G*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        side = {"dense_FA3": "A", "pindec_big96_R16": "B"}.get(r.get("arm"))
        if side is None or "error" in r or r.get("token_ids") is None:
            continue
        rec.setdefault(r["case_id"], {})[side] = dict(token_ids=[int(x) for x in r["token_ids"]], item_f1=r.get("item_f1"),
                                                      ntok=r.get("ntok"), prefill_kind=r.get("prefill_kind"), source=os.path.basename(f))
missing = [c for c in cases if c not in rec or len(rec[c]) < 2]
if missing:
    sys.exit(f"reference incomplete for {len(missing)} case(s): {missing}")
json.dump({c: rec[c] for c in cases}, open(os.path.join(items, "ref_tokens_lq.json"), "w", encoding="utf-8"))
print("reference cases:", len(cases))
EOF

# Step 2c: PinPoint with correction, eager refresh (reference implementation).
for g in $GROUP_LIST; do
  python -m pinpoint.runners.corrected_eager_run --arms "${EAGER_ARMS:-Corr}" --group "$g" --groups-json "$ITEMS/LQ_GROUPS.json" \
    --items "$ITEMS/items_lq_$g.jsonl" --out "$WORK/dcorr/$g/out/$g" --ref "$ITEMS/ref_tokens_lq.json" \
    --model-config "$MODEL_DIR/config.json" --max-new 512
done

# Step 2d: recorded eager-corrected token lists (used by the Triton run as a consistency check).
python - "$WORK" "$ITEMS" <<'EOF'
import glob, json, os, sys
work, items = sys.argv[1], sys.argv[2]
rec = {}
for f in sorted(glob.glob(os.path.join(work, "dcorr", "G*", "out", "G*", "corr_rows_G*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("cell") == "pointpref+Corr" and "error" not in r and r.get("token_ids") is not None:
                rec[r["case_id"]] = [int(x) for x in r["token_ids"]]
json.dump(rec, open(os.path.join(items, "rec_corr_tokens.json"), "w"))
print("recorded corrected cases:", len(rec))
EOF

# Step 2e: PinPoint with correction, Triton refresh kernel (the shipped system).
for g in $GROUP_LIST; do
  python -m pinpoint.runners.corrected_triton_run --group "$g" --groups-json "$ITEMS/LQ_GROUPS.json" \
    --items "$ITEMS/items_lq_$g.jsonl" --out "$WORK/protect/$g/out/$g" --ref "$ITEMS/ref_tokens_lq.json" \
    --rec-corr "$ITEMS/rec_corr_tokens.json" --model-config "$MODEL_DIR/config.json" --max-new 512
done

# Step 2f (optional): the 32 new frozen cases (set B): dense free run and corrected-system free run only.
if [ "${RUN_SET_B:-0}" = 1 ]; then
  B_ITEMS="$WORK/items_b"; B_OUT="$WORK/large_model/host1/out"
  mkdir -p "$B_ITEMS" "$B_OUT"
  empty() { [ -f "$1" ] || printf '%s\n' "$2" > "$1"; }
  empty "$B_ITEMS/empty_p3.json" '{"cases": []}'; empty "$B_ITEMS/empty_r2.json" '{"cases": []}'
  empty "$B_ITEMS/empty_control.json" '{"cases": []}'; [ -f "$B_ITEMS/empty_r1.jsonl" ] || : > "$B_ITEMS/empty_r1.jsonl"
  if [ ! -f "$B_ITEMS/estimate_items.jsonl" ]; then
    python experiments/accumulation/gen_items.py --set estimate --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" --out "$B_ITEMS" \
      --overlap-ref "$OVERLAP_REF" --lq-manifest "$ITEMS/manifest_lq.json" --p3-manifest "$B_ITEMS/empty_p3.json" \
      --r2-manifest "$B_ITEMS/empty_r2.json" --r1-items "$B_ITEMS/empty_r1.jsonl" --control-manifest "$B_ITEMS/empty_control.json"
  fi
  python -m pinpoint.runners.state_swap_run --items "$B_ITEMS/estimate_items.jsonl" --out "$B_OUT" --max-new 512 \
    --skip swap,c1_none,c1_k0,c1_k1,c1_k4,c1_k16,c1_k64,contS0,contB,contR1,contR2,c4a,c4b
  python experiments/accumulation/summarize.py --root "$WORK/large_model"
fi

# Step 3: tables ($WORK/paper: quality_524k_paired.csv, p0_quality_summary.json, timing_524k.csv,
# p0_timing_summary.json, prefill_115.csv, p0_pointpref_audit_summary.json).
python experiments/quality_estimate/summarize_quality.py
python experiments/quality_estimate/summarize_timing.py
python experiments/quality_estimate/audit_prefill_exactness.py

# Optional: recount of first-divergence token roles; needs a per-step flip log from a separate diagnosis run.
if [ -f "$WORK/flip/G1/out/D/flip_steps_D.jsonl" ]; then
  python experiments/quality_estimate/recount_flips.py
fi
