# State swap: where does the error live?

**What is measured.** At steps where the sparse system's top-1 differs from the dense token (first divergence and later sites), memory is restored from the dense run, one step is decoded with the system's own step kind, and the change is undone (the replay must be bit-identical). Arms: A (generated K/V rows of the 16 full-attention layers), B (recurrent and conv state of the 48 Gated DeltaNet layers), C (A and B), D (dense attention on the same state), SELF (must change nothing), R0 (dense itself; must restore), S0 (no swap). Metric: `KL(p_dense || p_arm)` and share removed `1 - KL_arm / KL_S0`; rows with `KL_S0 < 0.01` nats are flagged. Feeds the state-swap tables for the uncorrected system (3-prompt study and 8-prompt replication) and for the corrected system.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts (YaRN, runtime rope setting).

**Parts and prompt sets** (built by the `gen_items*.py` scripts, fixed seeds, case-seed domain tags stored hex-encoded so rebuilt sets are identical; each generator checks zero overlap with earlier sets, manifests optional):
- `corrected8`: 8 prompts (`gen_items.py`, four groups of two), corrected system: swap at flip steps 16/48/96/160/240 and the first divergence, random-direction controls, persistence passes (`c1_*`, k in {1, 4, 16, 64}), continuations, dense-versus-dense noise control. Runner `state_swap_run`; summary `summarize.py`. Protocol: `docs/protocols/state_swap_corrected_system.md`.
- `corrected4`: 4 prompts (`gen_items_corrected_prompts.py`), swap at the first divergence plus answer-level continuations, including the one-shot repair that replaces the recurrent state of all 48 layers by the dense state once and then decodes freely (`contB`). Runner `state_swap_corrected_run`; summary `summarize_corrected_prompts.py`. Protocol: `docs/protocols/state_swap_four_prompts.md`.
- `replication`: 8 prompts (`gen_items_replication.py`, groups G1 and G2), uncorrected system: `prepare_replication.py split | refs | ckpt` builds reference tokens and checkpoints from `exact_vs_pointpref_run`; layer-subset arms (dense first four / last four attention layers) with `replication_layer_run`; summary `summarize_replication.py`.
- `rounding` (optional): dense-versus-dense numerical-noise control, `state_swap_rounding_run`.

**Steps.** 1 build prompts, 2 run, 3 summarize: `bash experiments/state_swap/run.sh` (`PARTS="corrected8 corrected4 replication rounding"` selects parts; `WORK` sets the output directory, default `work/state_swap`). Example for step 2 of `corrected4`: `python -m pinpoint.runners.state_swap_corrected_run --items <items>/swaptrial_items.jsonl --out <out> --max-new 512 --arms A,B,C,D,SELF`.

**Outputs.** `control/host<N>/out/control_*.jsonl`, `corrected4/swaptrial_*.jsonl`, `replication/G<i>/out/G<i>/{ref,flips,ckpt}_*.json` and `e5_*/lsub_rows_*.jsonl`; tables as markdown and JSON next to them.

**Decision rule.** Descriptive: per-prompt values with medians or ranges (prompt-level bootstrap CI only for the 8-prompt replication; none at n = 4). Controls reported as measured: R0 restores, SELF equals S0, replay bit-identical, the S0 continuation equals the free run token for token.

**Caveats.**
- Small n (4 or 8 prompts), one model, long-list tasks only; per-prompt F1 is noisy.
- In every corrected-system arm the system keeps its own correction state; an arm swaps only memory.
- The summarizer for the replication reads swap-trial rows (`out/<G>/swap/swap_trials_<G>.jsonl`) for the uncorrected arms; this directory is not written by `run.sh`.
