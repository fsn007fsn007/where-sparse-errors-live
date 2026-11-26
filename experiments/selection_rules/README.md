# Selection rules at equal keys read

**What is measured.** Whether different block-selection rules share the same error structure. Four methods on the same PointPref prefill, the same 12 dense warm-up steps, the same 4 sink keys and exact tail, at about 12,288 selected keys per query head and layer: PinPoint selection with correction (the corrected system), PinPoint selection without correction, Quest-style per-query page selection (pages of 16 keys, top 768 pages, no correction), and 96 random blocks of 128 keys (no correction). Per prompt and method: free greedy run (item F1, first divergence from the dense tokens, per-step decode time), a forced pass on the dense tokens, and state-swap trials at the first three flips. Swap arms: A (dense generated K/V), B (dense recurrent and conv state), C (A and B), D (dense attention on the same state), SELF (must change nothing), R0 (must restore), S0 (no swap). Feeds the selection-rule table.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts (YaRN, runtime rope setting).

**Prompt set.** The same 8 prompts as `experiments/accumulation` (docs 12001..12008, built by `experiments/accumulation/gen_items.py --set curves`; seeds fixed in the script; case-seed domain tags are stored hex-encoded, so a rebuilt set is identical).

**Steps** (all in `run.sh`):
1. Build prompts: `python experiments/accumulation/gen_items.py --set curves ...` (arguments as in `experiments/accumulation/README.md`).
2. Run: `python -m pinpoint.runners.accumulation_run --items <items>/curves_items.jsonl --out <out> --max-new 512 --methods PINPOINT,PINPOINT_NOCORR,QUEST,RANDOM --skip acc_none,acc_k0,acc_k1,acc_k16,acc_k64`
3. Summarize: `python experiments/accumulation/summarize.py --root <work>/large_model`

`bash experiments/selection_rules/run.sh`; `WORK` sets the output directory (default `work/set_a`, shared with the accumulation curves so finished stages are reused).

**Outputs.** In `<work>/large_model/host1/out`: `swap_rows.jsonl` (free-run and S0 rows per method), `swap_trials.jsonl` (one row per site and arm), `swap_steps.jsonl`, `swap_ms.jsonl` (per-step decode times), `swap_check.jsonl`, `stages/`. Tables: `swap_tables.md`, `summarize.json`.

**Decision rule.** Descriptive: per-method medians and ranges of the share removed (`1 - KL_arm / KL_S0`; rows with `KL_S0 < 0.01` nats flagged), restored top-1 counts, F1 differences (direction only). Reading rule: recurrent-state dominance for a method means the B share is clearly above the A share and C is close to B at the first-divergence rows; if the Quest-style or random arms do not show it, the claim narrows to the methods where it holds. See `docs/protocols/accumulation_and_selection_rules.md` (Part 1).

**Caveats.**
- 8 prompts, one model, long-list tasks only.
- The Quest-style arm is a graph-safe re-implementation (packed buffer rebuilt every step, all 16 attention layers sparse, no native Quest kernels); its timings are descriptive.
- Quest-style and random arms have no correction, while the PinPoint arm has one; the arm without correction isolates this.

**Per-head selection and group overlap (appendix scripts).** `block_statistics.py` turns a saved decode-trace cache dump of one full-attention layer into block statistics, `pinkv_specificity.py` compares per-query-head block selection with shared per-KV-group selection at matched bytes, and `gqa_overlap.py` measures the overlap of the per-head block sets inside a KV group. They read dumps under `$PINPOINT_ROOT` (`saved/`, `block_statistics/`, `cache_dump/layer<L>.pt`); the dumps come from a 524K-token run and are not included.
