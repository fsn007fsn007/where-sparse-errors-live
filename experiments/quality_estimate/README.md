# Quality estimate (long-answer item F1, 524K tokens)

**What is measured.** Paired item F1 on list-retrieval prompts at about 524K tokens for four arms: dense FA3 decoding after exact prefill; PinPoint without the correction for omitted keys (PointPref prefill, PinDec, refresh every 16 steps); PinPoint with correction, eager reference implementation; PinPoint with correction, Triton refresh kernel (the shipped system). Also: a prefill exactness audit (PointPref versus exact prefill: final logits and first token) and whole-request timing per arm. Feeds the paired-quality table, the timing table and the prefill-exactness statement. The 32 new frozen cases (set B, docs 13001..13032) are an additional estimate with only the dense and corrected free runs.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts (YaRN, runtime rope setting).

**Prompt sets.** 65 prompts built by `gen_items.py` (33 distractor variants from doc 7000, 32 multi-value lists from doc 7100), dealt into four groups G1..G4; the summarizer analyses the 64 cases that have rows for all four arms. Set B: 32 prompts from `experiments/accumulation/gen_items.py --set estimate`. Seeds are derived from a fixed root seed, task and document id; the case-seed domain tags are stored hex-encoded, so rebuilt sets are identical. Prompt text and token counts are verified against the manifest with the model tokenizer before any run.

**Steps** (all in `run.sh`; `WORK` sets the output directory, default `work/quality`):
1. Build and verify: `python experiments/quality_estimate/gen_items.py --src <source text> --tokenizer <model dir> --out <items> --overlap-ref <list>`, then `verify_items.py --items items_lq_<G>.jsonl --manifest manifest_lq.json --groups LQ_GROUPS.json --group <G> --tokenizer <model dir>` per group.
2. Run per group: `python -m pinpoint.runners.exact_vs_pointpref_run` (dense and uncorrected), then reference token lists from its rows, `corrected_eager_run` (arm `Corr`), `corrected_triton_run` (arms `CorrTriton` and a layer-protection arm `S2`). Optional set B: `python -m pinpoint.runners.state_swap_run --items estimate_items.jsonl --skip <all swap stages>` (run with `RUN_SET_B=1`).
3. Summarize: `summarize_quality.py`, `summarize_timing.py`, `audit_prefill_exactness.py` (all read `PINPOINT_ROOT`, which `run.sh` sets to `WORK`).

**Outputs.** Per group `xvp_rows_<G>.jsonl`, `xvp_identity_<G>.jsonl`, `corr_rows_<G>.jsonl`, `protect_rows_<G>.jsonl` under `lq/`, `dcorr/`, `protect/`; summaries in `<work>/paper/` (`quality_524k_paired.csv`, `p0_quality_summary.json`, `timing_524k.csv`, `p0_timing_summary.json`, `prefill_115.csv`, `p0_pointpref_audit_summary.json`).

**Decision rule (pre-registered).** Only statistic: `d_i = F1_PinPoint,i - F1_dense,i`, its mean with a paired percentile bootstrap 95% CI (10,000 resamples of the cases) and sign counts; the summarizer also compares the CI lower bound with a margin of -0.03 and reports the observed difference whether or not it is met. For set B no noninferiority claim is made; it is an estimate, not a test. See `docs/protocols/accumulation_and_selection_rules.md` (Part 4).

**Caveats.**
- `summarize_quality.py` asserts exactly 64 analysed cases; a prompt without rows for every arm is listed, not replaced.
- `recount_flips.py` needs a per-step flip log from a separate diagnosis run and is skipped by `run.sh` when that log is absent; `audit_prefill_exactness.py` also reads optional earlier identity records if present.
- One model, one task family; item F1 is noisy, so F1 differences are direction only.
