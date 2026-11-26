# Speed: whole-request time attribution

**What is measured.** Where the time of a 524K-token request goes for PinPoint versus dense decoding. Per prompt, in one process: exact prefill with dense FA3 decoding, and PointPref v3 prefill with PinDec (`pindec_big96_R16`, refresh every 16 steps, uncorrected). Reported per arm: prefill time, steady decode time per token (CUDA events, pinned steps versus the dense step) and "charged-once" time per token (graph capture, buffer build and switch spread over the answer), whole-request time, answer F1 and token counts, plus identity checks of the prefill (final logits and first token). A separate run ablates the PointPref prefill: each piece (`norm`, `resadd`, `silu`, `gnorm`, `glue`, `layout`, `cache`) alone and all together. Feeds the attribution table (prefill, decode per token, whole request) and the whole-request speed table.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts (YaRN, runtime rope setting). One prompt per process.

**Prompt set.** Any 524K list-retrieval prompts in the items format produced by the gen_items scripts; the default in `run.sh` is three prompts of the set built by `experiments/quality_estimate/gen_items.py` (seeds fixed in the script, seed domain tag stored hex-encoded, so rebuilt prompts are identical). Pass your own with `ITEMS_A0` and `CASES`.

**Steps** (all in `run.sh`; `WORK` sets the output directory, default `work/speed`):
1. Build prompts: see `experiments/quality_estimate/README.md` (or any items file in the same format).
2. Run, per case: `python -m pinpoint.runners.whole_request_run --items-a0 <items> --case "<task>|<doc>" --out <work>/engine/whole_request_run/out/<task>_<doc> --max-new 512` and `python -m pinpoint.runners.prefill_v3_run --items-a0 <items> --case "<task>|<doc>" --out <work>/engine/prefill_v3_run/out/<task>_<doc> --max-new 512` (add `--smoke` and `ENGINE_PREFILL_CHUNK=4096` for a wiring test on a truncated prompt).
3. Summarize: `python experiments/speed/summarize_whole_request.py` (reads `PINPOINT_ROOT/engine`; the list `CASES` at the top of the script names the prompts, edit it to your cases). `profile_prefill.py` is a helper module that attaches CUDA-event timers per layer and chunk to a loaded engine (used for layer-level prefill attribution), not a command-line tool.

**Outputs.** `wholereq_rows.jsonl` (prefill rows and per-arm rows), `answers/`, `wholereq_memory.jsonl` per case; `prefill_v2_rows.jsonl` for the ablation; `engine/whole_request_run/wholereq_summary.json` and a printed markdown table from the summarizer.

**Decision rule.** Descriptive, no verdict: speedups are ratios of means over the listed prompts (prefill, steady decode, charged decode, whole request) with per-prompt ratios shown; arms are compared on the same prompts.

**Caveats.**
- Few prompts (3 by default); timings depend on the GPU, driver and clock state, so compare only arms run in the same session.
- Time to first token equals the prefill time; the first prefill of a process can be slower (compilation and allocator warm-up) and is reported as recorded.
- Answer lengths differ between arms in natural decoding; the charged-once column spreads one-time work over the answer actually produced.
