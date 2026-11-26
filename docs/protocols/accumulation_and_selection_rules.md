# Accumulation, selection rules, long answers and quality estimate (Qwen3.8-27B, 524K)

Pre-registered: protocol, contrasts and verdict rules were written before the run, and the prompt sets were generated after the protocol was fixed. All four parts below use the same frozen system and the same model.

## Model and system under test

- Model: Qwen3.8-27B (64 layers: 16 full attention, 48 Gated DeltaNet; 24 query heads, 4 KV heads, head dim 256), long context 524,288 tokens with YaRN, bf16, one H200, CUDA graphs, FlashAttention-3 (FA3) for dense attention.
- PinPoint (the system): PointPref exact prefill shortcut; 12 dense warm-up decode steps; PinKV selection of 96 blocks of 128 keys per query head, pinned from the query ring, plus 4 sink keys and an exact tail; PinDec packed sparse decode with a dense refresh every 16 steps. Between refreshes the output is corrected: `o = S + lambda (1 - alpha)(u - S)` with lambda = 0.5, where `S` is the sparse output and `(alpha, u)` come from the last refresh; refresh steps output exact attention. This is "the corrected system".
- Dense reference: FA3 dense decoding. T is the dense FA3 free greedy run (max 512 new tokens) on the exact prefill. R is dense FA3 forced on T from the PointPref prefill.
- Item F1 is computed against the reference list of each prompt. KL is `KL(p_dense || p_arm)` on the full next-token distribution (fp32 log-softmax of the logits).

## Prompt sets

All sets are new and drawn from the same 103-book paragraph pool as earlier experiments. The seed of each prompt is derived deterministically from the experiment label, the task and the document id. Overlap with every earlier prompt set is checked at generation by exact prompt text and by task/document key; zero overlap is required. Prompt text and token counts are re-verified with the model tokenizer before any model run.

| Set | Size | Tasks and documents | Used for |
|---|---|---|---|
| Set A | 8 prompts | long-list tasks at 524,288 tokens: multi-value list (48 values) docs 12001..12004; multi-value list with distractor variant (48 values) docs 12005..12008 | selection rules, accumulation |
| Set A (subset) | 2 prompts | docs 12001 and 12005 | long answers |
| Set B | 32 prompts | docs 13001..13032 (odd: multi-value list, even: distractor variant) | quality estimate |

## Part 1: do the selection rules share the same error structure?

Four selection methods on the same PointPref prefill, the same 12 dense warm-up steps, the same 4 sinks and exact tail. Keys read per query head and layer = 4 sinks + tail + 12,288 selected keys; the keys-read count is logged per method.

| Arm | What it does |
|---|---|
| PinPoint selection | The corrected system above. |
| PinPoint selection without correction | Same selection and schedule, plain sparse output. Separates selection from correction. |
| Quest-style per-query page selection | Pages of 16 keys; per KV group min and max key bounds of the prompt keys below the tail; page score = sum over d of max(q_d min_d, q_d max_d) for the current query of each query head; top 768 pages (12,288 keys) per query head, re-selected at every decode step inside the CUDA graph; sinks and exact tail added; no correction. All 16 full-attention layers are sparse (the original Quest keeps the first two layers dense; not done here). |
| Random blocks | 96 random blocks of 128 keys per query head, drawn at the first sparse step and every 16 steps by a deterministic pseudo-random function of (head, block, cache length) inside the graph; sinks and tail added; no correction. |

Per prompt and method:

1. Free greedy run: item F1, number of tokens, first divergence f1 from T, per-step decode time by CUDA events, whole decode time.
2. Forced pass on T: flips are steps where the method's top-1 differs from T.
3. At the first three flips (the first is f1 when the free run diverges first there), a state-swap trial. Arms: A (generated K/V of the full-attention layers set to dense), B (dense GDN recurrent and conv state), C (A and B), D (dense attention on the same state), SELF (own K/V written back; must change nothing), R0 (dense logits; must restore), S0 (no swap). One step with the method's own step kind and graph, KL to R, then undo; a replay must be bit-identical. Share removed = `1 - KL_arm / KL_S0`; rows with `KL_S0 < 0.01` nats are flagged as no divergence. For the Quest-style arm (pack rebuilt every step) only the dense K/V is swapped, as for a refresh step.

A dense FA3 free run on the same prefill with per-step events gives the dense time per token. Reporting is descriptive: per-method medians and ranges of the share, restored top-1 counts, F1 differences (direction only).

Reading rule: GDN-state dominance for a method means the B share is clearly above the A share and C is close to B at the first-divergence rows. If the Quest-style or random arms do not show it, the claim narrows to the methods where it holds.

Speed note: the per-token times of the Quest-style and random arms come from graph-safe implementations in this code base (pack rebuild every step for the Quest-style arm), not from native Quest kernels; they are descriptive.

## Part 2: accumulation curves with a relative L2 measure

Set A, forced on T. Conditions: a refresh at step 31, then k pinned steps 32..31+k with dense steps otherwise, for k in {1, 16, 64}; natural refreshes inside the window are logged. Controls: "none" (no sparse step; must equal dense bit for bit in log-probabilities and in the final hidden state) and "k0" (refresh at step 31 only; the numerical floor).

At every step from 31 to the window end plus 160 steps (or the end of T): KL(dense || arm) and the relative L2 of the final hidden state, `||h_arm - h_dense|| / ||h_dense||`, with h the input of the output projection (after the final RMSNorm, fp32 copy taken by a copy-only wrapper that leaves every value unchanged). Reported per k at +1, +16, +64 and +128 steps after the window and as full series; medians over prompts; descriptive.

## Part 3: long answers (2 prompts, forced 1K / 2K / 4K tokens)

Prompts: docs 12001 and 12005 (PointPref prefill, 12 warm-up steps). Forced tokens: the tokenised reference list text repeated cyclically (EOS never forced), 4,112 tokens. Two arms on the same prefill and tokens: dense FA3 decoding and the corrected system with the exact-tail region widened to 6,000 rows (pack width 18,292 keys, within the 18,432-key pack capacity; the tail grows by one key per step and is attended exactly, nothing else changes). Per step: CUDA-event time and step kind (pinned or refresh).

Reported at K = 1024, 2048, 4096: cumulative decode time of both arms and whole-request time = PointPref prefill time + warm-up + (corrected system: switch and pack build) + cumulative decode time; per-step medians per window; the K at which the corrected-system request becomes faster or slower than the dense request (interpolated), compared with the predicted crossover near 4.3K tokens. Graph capture time is reported separately (once per process). Descriptive, 2 prompts. Because the forced text is repeated reference text, this measures cost, not answer quality.

## Part 4: quality estimate (32 prompts, all settings frozen)

Settings: exactly the frozen system, lambda = 0.5, no tuning on any of these cases. Per case two runs: the dense FA3 free run on the exact prefill, and the corrected-system free run on the PointPref prefill, each scored by item F1. Cases are run in a predeclared order so that an early stop would leave a prefix independent of any outcome.

Only reported statistic: `d_i = F1_PinPoint,i - F1_dense,i`, the mean of d with a 95% paired percentile bootstrap CI (10,000 resamples of the cases, numpy seed 20261126), plus sign counts, the SD and the F1 level of both arms. No noninferiority claim is made or tested; noninferiority is untested (about 220 cases would be needed). If fewer than 32 cases finish, the finished n is reported and the CI is for that n; unfinished cases are listed as not run. A failing case is listed with its root cause and is not replaced.

## Reporting rules

Four-state verdicts only (SUPPORTED / NOT SUPPORTED / INCONCLUSIVE / NOT TESTED) with the evidence next to them; no kill gates; every failure reported with its measured root cause; any later change of a code file is listed as a deviation.

## Declared limitations

8 prompts (2 for long answers), one model, long-list tasks only. Quest-style selection is a graph-safe re-implementation (no native Quest kernels, no dense first two layers). The Quest-style and random arms have no correction while the PinPoint arm has one (the arm without correction isolates this). Long answers use forced repeated reference text. The quality estimate is an estimate, not a test.
