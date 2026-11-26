# One-million-token test

**What is measured.** Whole-request time (prefill + decode) and item F1 of the full PinPoint system (PointPref prefill, PinKV selection, PinDec decode with the correction, Triton refresh) against dense FA3 decoding after exact prefill, on 12 prompts at 1,048,576 tokens (YaRN, runtime rope setting), answers up to 1,024 tokens. A third arm, PointPref prefill with dense decoding, isolates the prefill shortcut on the long-list prompts. Optional diagnostics: forced-path margins at the first Triton-versus-eager divergence on 524K prompts (`trajectory_margin_run`, `trajectory_dual_run`). Feeds the one-million-token table (per-prompt times and F1, paired differences).

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU. One prefill at this length takes most of the device memory, so every prompt and arm runs in its own process (the dense cache holds 1,050,624 tokens).

**Prompt set.** 12 prompts: 6 long-list prompts (docs 3000..3002 distractor variants, 3003..3005 multi-value lists; `gen_items_long.py`) and 6 retrieval prompts from the RULER needle-in-a-haystack generator (single-key, multi-key, multi-value; docs 3100..3105; `ruler_samples.py` with seed 20261130, then `gen_items_ruler.py`, which pads each prompt with filler words so the length has a fixed residue modulo 512). The seed domain tags are stored hex-encoded, so rebuilt prompts are identical given the same source text and RULER checkout.

**Steps** (all in `run.sh`; `WORK` sets the output directory, default `work/million_token`):
1. Build prompts: `python experiments/million_token/gen_items_long.py --src <source text> --tokenizer <model dir> --out <items> --overlap-ref ... --m1-manifest ...`; `python experiments/million_token/ruler_samples.py --ruler-dir <RULER checkout> --tokenizer <model dir> --length 1048576 --seed 20261130 --samples 2 --save-dir <dir> --tasks niah_single_1,niah_multikey_1,niah_multivalue`; `python experiments/million_token/gen_items_ruler.py --ruler-out <dir> --tokenizer <model dir> --out <items> --overlap-ref ... --long-manifest <items>/manifest_long_1m.json`.
2. Run, per prompt: `python -m pinpoint.runners.long_answers_1m_run --kind exact|ppd --case "<task>|<doc>" --items <items> --out <out> --group G1 --max-new 1024`, and `python -m pinpoint.runners.million_token_run --items <items> --case "<task>|<doc>" --out <out>/F --group F --max-new 1024`, with `ENGINE_YARN_LEN=1048576` and `LEAN_CAP=1050624`.
3. Summarize: `python experiments/million_token/summarize.py` (reads `PINPOINT_ROOT/million_token`).

**Outputs.** `million_token/G1/out/G1/m1_rows_G1.jsonl` (dense and prefill-only arms), `million_token/G1/out/G1/F/rows_F.jsonl` (full system), `done/` markers; `MILLION_TOKEN_SUMMARY.md` and `final_1m_numbers.json` in `million_token/`.

**Decision rule.** Descriptive only at n = 12: paired whole-request ratio and seconds, F1 difference with a prompt-level bootstrap 95% CI (10,000 resamples); no equivalence or noninferiority claim.

**Caveats.**
- 12 prompts, one model; the full system is compared with dense decoding after exact prefill.
- 1M-token context is a runtime rotary setting, not a native length.
- The long-list prompts reuse the 524K task definitions with a longer haystack; retrieval prompts have short answers, so F1 differences there are mostly zero.
- The prefill-only arm is defined by the runner (`ppd`); the uncorrected decoder is not run at this length.
