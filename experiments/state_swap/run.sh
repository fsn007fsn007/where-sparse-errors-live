#!/usr/bin/env bash
# State swap (Qwen3.8-27B, 524K tokens): restore recurrent state, generated K/V cache, or the current
# attention step from the dense run at divergent steps, and measure how much of the error is removed.
#
# Parts (select with PARTS, default "corrected8 corrected4 replication"):
#   corrected8    corrected system, 8 prompts, swap plus controls (state_swap_run)
#   corrected4    corrected system, 4 prompts, swap plus one-shot recurrent-state repair (state_swap_corrected_run)
#   replication   8-prompt replication: checkpoints from dense / uncorrected free runs, layer-subset arms
#   rounding      optional dense-versus-dense numerical-noise control (state_swap_rounding_run)
#
# Environment variables (all optional):
#   HF_TOKEN             read from the environment only, used only to download the model and the source text
#   WORK                 output directory (default: work/state_swap)
#   SRC_JSONL            local copy of the source text file used to build prompts (default: downloaded)
#   PINPOINT_MODEL_DIR   where the pinned model snapshot is stored (default: work/models/qwen38_27b_<revision>)
#   PINPOINT_LCAP        packed-buffer capacity in rows, must be >= 18432 (default here: 18432)
#   LEAN_CAP             dense cache capacity in tokens (default here: 526336)
#   ENGINE_YARN_LEN      YaRN target length (default here: 524288)
#   ENGINE_PREFILL_CHUNK prefill chunk size in tokens (default here: 32768)
#   OVERLAP_REF, LQ_MANIFEST, P3_MANIFEST, R2_MANIFEST, R1_ITEMS
#                        manifests of earlier prompt sets for the zero-overlap check; empty stand-ins if unset
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/state_swap}"
ITEMS="$WORK/items"
PARTS="${PARTS:-corrected8 corrected4 replication}"
mkdir -p "$ITEMS"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export ENGINE_LEAN=1
export ENGINE_YARN_LEN="${ENGINE_YARN_LEN:-524288}"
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
OVERLAP_REF="${OVERLAP_REF:-$ITEMS/overlap_ref.json}";  standin "$OVERLAP_REF" '{}'
LQ_MANIFEST="${LQ_MANIFEST:-$ITEMS/empty_lq.json}";     standin "$LQ_MANIFEST" '{"cases": []}'
P3_MANIFEST="${P3_MANIFEST:-$ITEMS/empty_p3.json}";     standin "$P3_MANIFEST" '{"cases": []}'
R2_MANIFEST="${R2_MANIFEST:-$ITEMS/empty_r2.json}";     standin "$R2_MANIFEST" '{"cases": []}'
R1_ITEMS="${R1_ITEMS:-$ITEMS/empty_r1.jsonl}";          [ -f "$R1_ITEMS" ] || : > "$R1_ITEMS"

has_part() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }

# ---------------------------------------------------------------- corrected system, 8 prompts
if has_part corrected8 || has_part rounding; then
  # Step 1: 8 prompts in four groups of two (P1..P4).
  [ -f "$ITEMS/control_items.jsonl" ] || python experiments/state_swap/gen_items.py --src "$SRC_JSONL" --tokenizer "$MODEL_DIR" \
    --out "$ITEMS" --overlap-ref "$OVERLAP_REF" --lq-manifest "$LQ_MANIFEST" --p3-manifest "$P3_MANIFEST" \
    --r2-manifest "$R2_MANIFEST" --r1-items "$R1_ITEMS"
fi
if has_part corrected8; then
  # Step 2: free runs, swap trials, persistence passes, dense-versus-dense control; each group in its own run directory.
  for i in 1 2 3 4; do
    python -m pinpoint.runners.state_swap_run --items "$ITEMS/control_items_P$i.jsonl" --out "$WORK/control/host$i/out" --max-new 512
  done
  # Step 3: tables.
  python experiments/state_swap/summarize.py --root "$WORK/control" --md-out "$WORK/control/tables.md" --json-out "$WORK/control/summary.json"
fi
if has_part rounding; then
  for i in 1 2 3 4; do
    python -m pinpoint.runners.state_swap_rounding_run --items "$ITEMS/control_items_P$i.jsonl" --out "$WORK/control_rounding/host$i/out" --max-new 512
  done
fi

# ---------------------------------------------------------------- corrected system, 4 prompts, one-shot repair
if has_part corrected4; then
  [ -f "$ITEMS/swaptrial_items.jsonl" ] || python experiments/state_swap/gen_items_corrected_prompts.py --src "$SRC_JSONL" \
    --tokenizer "$MODEL_DIR" --out "$ITEMS" --overlap-ref "$OVERLAP_REF" --lq-manifest "$LQ_MANIFEST" --p3-manifest "$P3_MANIFEST"
  python -m pinpoint.runners.state_swap_corrected_run --items "$ITEMS/swaptrial_items.jsonl" --out "$WORK/corrected4" \
    --max-new 512 --arms A,B,C,D,SELF
  python experiments/state_swap/summarize_corrected_prompts.py --out-dir "$WORK/corrected4" --json-out "$WORK/corrected4/summary.json"
fi

# ---------------------------------------------------------------- 8-prompt replication (uncorrected system)
if has_part replication; then
  R="$WORK/replication"; mkdir -p "$R/items"
  [ -f "$ITEMS/items_p3causal.jsonl" ] || python experiments/state_swap/gen_items_replication.py --src "$SRC_JSONL" \
    --tokenizer "$MODEL_DIR" --out "$ITEMS" --overlap-ref "$OVERLAP_REF" --lq-manifest "$LQ_MANIFEST"
  python experiments/state_swap/prepare_replication.py split --items "$ITEMS/items_p3causal.jsonl" \
    --groups-out "$R/P3_GROUPS.json" --out-dir "$R/items"
  for g in G1 G2; do
    O="$R/$g/out/$g"; mkdir -p "$O"
    # Dense FA3 free run and uncorrected PinDec free run.
    python -m pinpoint.runners.exact_vs_pointpref_run --group "$g" --groups-json "$R/P3_GROUPS.json" \
      --items "$R/items/items_p3_$g.jsonl" --out "$O/xvp" --max-new 512
    # Reference token lists, first-divergence checkpoints (first divergence and +16) for divergent prompts.
    python experiments/state_swap/prepare_replication.py refs --rows "$O/xvp/xvp_rows_$g.jsonl" --out "$O/ref_$g.json"
    python experiments/state_swap/prepare_replication.py ckpt --ref "$O/ref_$g.json" --group "$g" \
      --flips-out "$O/flips_$g.json" --swap-groups-out "$O/swap_$g.json" --summary-out "$O/ckpt_$g.json"
    # Layer-subset arms: dense first four / last four full-attention layers on top of the uncorrected system.
    for arm in P2:e5_first4 P1:e5_last4; do
      python -m pinpoint.runners.replication_layer_run --arm "${arm%%:*}" --group "$g" --groups-json "$R/P3_GROUPS.json" \
        --items "$R/items/items_p3_$g.jsonl" --ref "$O/ref_$g.json" --out "$O/${arm##*:}" \
        --model-config "$MODEL_DIR/config.json" --max-new 512
    done
  done
  # Tables; swap-trial rows are read from $O/swap/swap_trials_<group>.jsonl when present.
  python experiments/state_swap/summarize_replication.py --roots "$R/G1" "$R/G2" --json-out "$R/summary.json"
fi
