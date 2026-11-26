# Context extension (YaRN and context length)

**What is measured.** Whether the error left by a window of sparse steps depends on the runtime context extension (YaRN) and on the length. Three conditions on the same 16 prompts: C1 = 262K tokens with the checkpoint's own rotation (no YaRN); C2 = 262K tokens with YaRN at the factor used for 524K; C3 = 524K tokens with YaRN. Each run: refresh at answer index 63, 64 pinned (corrected-system) steps, dense afterwards, forced on the dense tokens; relative L2 of the final hidden state and KL to the dense trajectory at every step; plus the first-divergence site with the memory-restore cells R, K, A (and RK, RA, KA, RKA). Primary outcome per prompt: relative L2 16 steps after the window (answer index 143). Feeds the context-extension table (medians and paired differences).

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more).

**Prompt set.** 16 paired prompts built by `experiments/layer_matched_27b/gen_items.py --set e3` at 262,144 tokens: the first 16 prompts of the 524K set (docs 14001..14016) rebuilt shorter with the same seed, needles, question and haystack order, only fewer filler paragraphs. The seed domain tag is stored hex-encoded, so a rebuilt set is identical. C3 uses the 524K prompts (`--set e1`) of the layer-matched experiment.

**Steps** (all in `run.sh`; `WORK` sets the output directory, default `work/layer_matched`, shared with the layer-matched experiment):
1. Build prompts: `python experiments/layer_matched_27b/gen_items.py --set e3 --src ... --tokenizer ... --out <items> --overlap-ref ... --lq-manifest ... --p3-manifest ... --r2-manifest ... --r1-items ... --control-manifest ...`
2. Run: `ENGINE_YARN_LEN=262144 python -m pinpoint.runners.layer_matched_run --items <items>/e3_items.jsonl --out <work>/host1/out/e3n --profile e3` (C1); the same with `ENGINE_YARN_LEN=524288` and `--out .../e3y` (C2); C3 with `--profile e1` on the 524K prompts, either from `experiments/layer_matched_27b/run.sh` or with `RUN_C3=1`.
3. Summarize: `python experiments/layer_matched_27b/summarize.py --root <work>` (writes `layer_matched_tables.md` and `summarize.json`).

**Outputs.** `<work>/host1/out/{e3n,e3y,e1}/swap_acc.jsonl` (window pass), `swap_trials.jsonl`, `swap_rows.jsonl`, `swap_check.jsonl`.

**Decision rule (pre-registered).** Paired differences per prompt with prompt-level bootstrap 95% CIs (10,000 resamples): YaRN effect = C2 - C1, length effect = C3 - C2. The YaRN effect is LARGE if the CI of the mean difference excludes 0 and `|mean diff| >= 0.5 x mean(C1)`, SMALL otherwise; the same rule is applied to the length effect. Descriptive only. See `docs/protocols/layer_matched_and_context_extension_27b.md`.

**Caveats.**
- 16 prompts, one model, one task family; no interim look and no sample-size rule.
- The same fixed number of selected blocks is used at both lengths, so a larger fraction of keys is read at 262K than at 524K.
- 524K and 262K-with-YaRN are runtime settings of the rotary embedding (the checkpoint configuration has no scaling), not native lengths.
- The dense reference is dense FA3 on the PointPref prefill.
