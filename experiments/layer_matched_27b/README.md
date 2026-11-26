# Layer-matched test (recurrent state versus attention cache)

**What is measured.** Whether the recurrent state carries more of the sparse-induced error than the attention cache, per layer. After a window of 64 sparse (corrected-system) steps, forced on the dense tokens, memory is restored from the dense run and one step is decoded: all 48 recurrent layers (R), all generated K/V of the 16 attention layers (K), dense attention for the step (A), the factorial cells (baseline, R, K, A, RK, RA, KA, RKA), transplants of sparse memory into dense memory, three contiguous groups of 16 recurrent layers, and 10 random subsets of 16. Sites: the first divergence (FD) and three pre-fixed sites 1, 16 and 64 steps after the window (answer indices 128, 143, 191). Metrics: relative L2 of the final hidden state and KL to the dense trajectory. Feeds the layer-matched tables (shares, factorial effects, transplants) and the window-pass table.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts with YaRN (runtime rope setting).

**Prompt set.** 32 prompts at 524,288 tokens (set e1): docs 14001..14032, odd = multi-value list (48 values), even = distractor variant, built by `gen_items.py --set e1`. Seeds are derived deterministically from the experiment label, task and document id; case-seed domain tags are stored hex-encoded, so a rebuilt set is identical. Zero overlap with earlier sets is checked at generation (manifests of earlier sets are optional inputs; empty stand-ins weaken only that check).

**Steps** (all in `run.sh`; `WORK` sets the output directory, default `work/layer_matched`):
1. Build prompts: `python experiments/layer_matched_27b/gen_items.py --set e1 --src <source text> --tokenizer <model dir> --out <items> --overlap-ref ... --lq-manifest ... --p3-manifest ... --r2-manifest ... --r1-items ... --control-manifest ...`
2. Run: `python -m pinpoint.runners.layer_matched_run --items <items>/e1_items.jsonl --out <work>/host1/out/e1 --max-new 512 --profile e1` (environment: `ENGINE_YARN_LEN=524288`, `LEAN_CAP=526336`, `PINPOINT_LCAP=18432`).
3. Summarize: `python experiments/layer_matched_27b/summarize.py --root <work>`.

**Outputs.** In `<work>/host1/out/e1`: `swap_trials.jsonl` (one row per site and arm), `swap_acc.jsonl` (window pass), `swap_x.jsonl`, `swap_rows.jsonl`, `swap_check.jsonl`, `stages/`. Summaries: `<work>/layer_matched_tables.md`, `<work>/summarize.json`.

**Decision rule (pre-registered).** Primary contrast at site 143: per prompt `share_arm = 1 - L2_arm / L2_baseline`; Delta = mean over the three contiguous groups of (share_group - share_K); valid prompts have baseline L2 of at least 0.01. Median Delta with a prompt-level bootstrap 95% CI (10,000 resamples). SUPPORTED if the CI lies above 0, NOT SUPPORTED if below 0, MIXED otherwise, INCONCLUSIVE with fewer than 8 valid prompts. See `docs/protocols/layer_matched_and_context_extension_27b.md`.

**Caveats.**
- 32 prompts, one model, long-list tasks only; single-step arm measures (128-step quantities come from the window pass).
- The dense reference is dense FA3 on the PointPref prefill, not exact-prefill dense decoding.
- Sites 143 and 191 are refresh steps of the natural schedule, so attention repair is informative only at 128 and at the first divergence.
