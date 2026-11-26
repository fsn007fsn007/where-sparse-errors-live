#!/usr/bin/env bash
# Small models (one RTX 4090 class GPU, bf16): Qwen3.5-0.8B-Base (Gated DeltaNet hybrid),
# Nemotron-H-4B-Base-8K (Mamba-2 hybrid) and Qwen3-0.6B-Base (Transformer), 4K and 16K tokens.
# Window experiment, factorial memory swaps, linearised state-error analysis, state-aware selection check.
#
# Python environment: torch, numpy, huggingface_hub, transformers==5.24.1.
#
# Environment variables (all optional):
#   HF_TOKEN             read from the environment only, used only to download model weights and the source text
#   WORK                 output directory (default: work/small_models)
#   SRC_JSONL            local copy of the source text file used to build prompts (default: downloaded)
#   MODELS               parts to run, subset of "hybrid_vs_transformer small_models selection_check"
#                        (default: "hybrid_vs_transformer small_models")
#   RUN_PROBE            1 to run the Mamba kernel probe before the Nemotron run (default: 0; needs the
#                        optional Mamba kernels installed; the fallback implementation is used otherwise)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

WORK="${WORK:-work/small_models}"
ITEMS="$WORK/items"
MODELS="${MODELS:-hybrid_vs_transformer small_models}"
mkdir -p "$ITEMS" "$WORK/models"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PINPOINT_CODE_DIR_LOCAL="$REPO" PINPOINT_ROOT="$WORK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_TELEMETRY=1
has_part() { case " $MODELS " in *" $1 "*) return 0 ;; esac; return 1; }

# Step 0: source text and model weights (public repositories; HF_TOKEN is read by huggingface_hub if set).
if [ -z "${SRC_JSONL:-}" ]; then
  SRC_JSONL="$(python -c 'from huggingface_hub import hf_hub_download as d; from pinpoint.tasks import case_plan as C; print(d(C.INFBENCH_REPO, C.INFBENCH_FILE, repo_type="dataset"))')"
fi
fetch() {  # fetch <repo> <dir>
  [ -f "$2/config.json" ] || python -c 'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"])' "$1" "$2"
}
HYB="$WORK/models/qwen35_08b"; TRF="$WORK/models/qwen3_06b"; NEMO="$WORK/models/nemotron_h_4b"
fetch Qwen/Qwen3.5-0.8B-Base "$HYB"; fetch Qwen/Qwen3-0.6B-Base "$TRF"

# Step 1: build prompts (16 per model and length; hybrid and Transformer at 4K and 16K, Nemotron at 4K).
[ -f "$ITEMS/hybtrf_items_hybrid_4096.jsonl" ] || python experiments/small_models/gen_items_hybrid_vs_transformer.py --src "$SRC_JSONL" --out "$ITEMS"
if has_part small_models; then
  fetch nvidia/Nemotron-H-4B-Base-8K "$NEMO"
  [ -f "$ITEMS/swap_items_nemo_4096.jsonl" ] || python experiments/small_models/gen_items.py --src "$SRC_JSONL" --out "$ITEMS"
fi

# Step 2a: hybrid versus Transformer: sparse window perturbation, factorial swaps, 4K and 16K.
if has_part hybrid_vs_transformer; then
  for kind in hybrid trf; do
    MD="$HYB"; [ "$kind" = trf ] && MD="$TRF"
    python -m pinpoint.runners.hybrid_vs_transformer_run --kind "$kind" --model-dir "$MD" \
      --items "$ITEMS/hybtrf_items_${kind}_4096.jsonl" "$ITEMS/hybtrf_items_${kind}_16384.jsonl" --out "$WORK/hvt/$kind/out"
  done
fi

# Step 2b: Qwen3.5-0.8B and Nemotron-H-4B: window, factorial swaps, size-matched groups, state-error snapshots.
if has_part small_models; then
  if [ "${RUN_PROBE:-0}" = 1 ]; then
    python experiments/small_models/kernel_probe.py --model-dir "$NEMO" --tag fallback --out "$WORK/probe"
    python experiments/small_models/kernel_probe.py --model-dir "$NEMO" --tag kernels --out "$WORK/probe"
    python experiments/small_models/kernel_probe_compare.py "$WORK/probe"
  fi
  python -m pinpoint.runners.small_models_run --kind hybrid --model-dir "$HYB" --items "$ITEMS/hybtrf_items_hybrid_4096.jsonl" --out "$WORK/small/hybrid"
  python -m pinpoint.runners.small_models_run --kind nemo --model-dir "$NEMO" --items "$ITEMS/swap_items_nemo_4096.jsonl" --out "$WORK/small/nemo"
fi

# Step 2c: state-aware selection check (desk gate 3; 3 prompts, decode step 32).
if has_part selection_check; then
  python experiments/small_models/state_aware_selection_check.py --model-dir "$HYB" --items "$ITEMS/hybtrf_items_hybrid_4096.jsonl" --n 3 --out "$WORK/selection_check.json"
fi

# Step 3: tables and verdicts.
if has_part hybrid_vs_transformer; then
  python experiments/small_models/analyze_hybrid_vs_transformer.py --host "hybrid=$WORK/hvt/hybrid" --host "trf=$WORK/hvt/trf" \
    --out "$WORK/hvt/readouts.json" --md "$WORK/hvt/tables.md"
fi
if has_part small_models; then
  python experiments/small_models/analyze.py --hybrid "$WORK/small/hybrid" --nemo "$WORK/small/nemo" --out "$WORK/small/analysis"
fi
