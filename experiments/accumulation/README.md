# Accumulation curves

**What is measured.** How the error of the final hidden state grows and decays when a window of `k` sparse (corrected-system) decode steps is followed by dense steps, forced on the dense tokens. Per step: relative L2 of the final hidden state (`||h_arm - h_dense|| / ||h_dense||`, taken after the final RMSNorm) and `KL(p_dense || p_arm)`. Conditions: a refresh at step 31, then `k` in {1, 16, 64} pinned steps, plus two controls: `none` (no sparse step, must equal dense bit for bit) and `k0` (refresh only, the numerical floor). Feeds the accumulation curve figure and the table of L2 and KL at +1, +16, +64 and +128 dense steps after the window.

**Hardware.** Qwen3.8-27B in bf16 on one H200-class GPU (80 GB or more); 524,288-token prompts (YaRN, runtime rope setting).

**Prompt set.** 8 prompts at 524,288 tokens: 4 multi-value list tasks (docs 12001..12004) and 4 distractor variants (docs 12005..12008), built by `gen_items.py --set curves`. Seeds are derived deterministically from the experiment label, task and document id. The case-seed domain tags are stored hex-encoded in the scripts, so a rebuilt prompt set is identical. The generator checks zero overlap with earlier prompt sets; the manifests of those sets are optional inputs (empty stand-ins are created if you have none, which only weakens the overlap check, not the prompts).

**Steps** (all in `run.sh`):
1. Build prompts: `python experiments/accumulation/gen_items.py --set curves --src <source text> --tokenizer <model dir> --out <items dir> --overlap-ref ... --lq-manifest ... --p3-manifest ... --r2-manifest ... --r1-items ... --control-manifest ...`
2. Run: `python -m pinpoint.runners.accumulation_run --items <items>/curves_items.jsonl --out <out> --max-new 512 --methods PINPOINT --skip sw_PINPOINT`
3. Summarize: `python experiments/accumulation/summarize.py --root <work>/large_model`

Run `bash experiments/accumulation/run.sh` from anywhere; `WORK` sets the output directory (default `work/set_a`).

**Outputs.** In `<work>/large_model/host1/out`: `swap_acc.jsonl` (per-step KL and L2 rows for every pass), `swap_rows.jsonl`, `swap_check.jsonl` (control checks), `stages/` (resumable per-stage markers), `tokens/`. The summarizer writes `swap_tables.md` and `summarize.json` into `<work>/large_model`.

**Decision rule.** Descriptive only: medians over prompts per `k` at the four delays and the full series. Controls: `none` must be bit-identical to dense in log-probabilities and in the final hidden state; `k0` is the floor against which curves are read. See `docs/protocols/accumulation_and_selection_rules.md` (Part 2).

**Caveats.**
- 8 prompts, one model, one task family; no significance claims.
- The same runner also produces the selection-rule stages (`experiments/selection_rules`); both share this output directory and skip finished stages.
- Needs the pinned model snapshot (downloaded with `HF_TOKEN` if not present) and about 530K tokens of dense cache capacity (`LEAN_CAP`).
