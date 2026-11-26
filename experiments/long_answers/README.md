# Long forced answers (1K / 2K / 4K tokens)

**What is measured.** Whole-request time of the corrected system against dense decoding when the answer is long. Two arms on the same PointPref prefill and the same forced tokens: dense FA3 decoding, and the corrected system with the exact-tail region widened to 6,000 rows (packed width 18,292 keys, inside the 18,432-key capacity; the tail grows by one key per step and is attended exactly, nothing else changes). Forced tokens are the tokenised reference list text repeated cyclically (EOS never forced), 4,112 tokens. Per step: CUDA-event time and step kind (pinned or refresh). Reported at K = 1024, 2048, 4096: cumulative decode time of both arms and whole-request time (prefill + warm-up + switch and buffer build + decode), and the K at which the corrected system becomes faster or slower than dense. Feeds the long-answer timing table.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts (YaRN, runtime rope setting).

**Prompt set.** 2 prompts from the 8-prompt set of `experiments/accumulation` (docs 12001, multi-value list, and 12005, distractor variant), built by `experiments/accumulation/gen_items.py --set curves` with seeds fixed in the script. Case-seed domain tags are stored hex-encoded, so a rebuilt prompt set is identical.

**Steps** (all in `run.sh`):
1. Build prompts: `python experiments/accumulation/gen_items.py --set curves ...` (arguments as in `experiments/accumulation/README.md`).
2. Run: `python -m pinpoint.runners.long_answers_run --items <items>/curves_items.jsonl --out <out> --nsteps 4096 --max-new 512 --only "long_listmv48_524288|12001,long_listmvn48_524288|12005"` with `LEAN_CAP=532480` (room for the long answer).
3. Summarize: `python experiments/accumulation/summarize.py --root <work>/large_model`

`bash experiments/long_answers/run.sh`; `WORK` sets the output directory (default `work/set_a`).

**Outputs.** In `<work>/large_model/host2/out`: `longans_rows.jsonl` (per-case rows with per-step times and kinds), `stages/*__longans.json` (done markers). The summarizer adds the long-answer section to `swap_tables.md` and `summarize.json` in `<work>/large_model`.

**Decision rule.** Descriptive, 2 prompts: the interpolated K where the corrected-system request crosses the dense request, compared with the crossover predicted before the run (near 4.3K tokens). Graph capture time is reported separately (once per process). See `docs/protocols/accumulation_and_selection_rules.md` (Part 3).

**Caveats.**
- The forced text is repeated reference text, so this measures time, not answer quality.
- 2 prompts, one model; the widened tail is a measurement setting, not the default system.
