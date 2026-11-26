# Layer-matched test and context extension (YaRN) on Qwen3.8-27B

Pre-registered: protocol, contrasts and verdict rules were written before any run. The prompt count is fixed in advance: no interim look and no sample-size rule.

## Model and system under test

- Model: Qwen3.8-27B (64 layers: 16 full attention, 48 Gated DeltaNet; 24 query heads, 4 KV heads, head dim 256), bf16, one H200, CUDA graphs, FlashAttention-3 (FA3) for dense attention.
- PinPoint: PointPref prefill; 12 dense warm-up steps; PinKV top-96 blocks of 128 keys per query head, 4 sink keys, exact tail; PinDec packed sparse decode with refresh every 16 steps; correction with lambda = 0.5 between refreshes and exact output at refresh steps ("the corrected system").
- RoPE: YaRN factor 40 for 524K tokens and for the "262K YaRN" condition (same factor as 524K); the checkpoint's own rotation (no YaRN) for the "262K no-YaRN" condition. The sparse key budget is the same fixed number of blocks at both lengths, so a larger fraction of keys is read at 262K than at 524K (limitation).
- KL = `KL(p_dense || p_arm)` on the full next-token distribution (fp32 log-softmax). Relative L2 = `||h_arm - h_dense|| / ||h_dense||`, with h the input of the output projection (after the final RMSNorm), read by a copy-only tap that leaves values unchanged.

## Dense reference (deviation from the accumulation experiment)

T is the dense FA3 free greedy decode (max 512 new tokens) on the same PointPref prefill that the sparse system uses; no separate dense run on the exact prefill is made. Every divergence measure is defined between the sparse trajectory and the dense trajectory R on that same prefill (R = dense FA3 forced on T). What is lost is the item-F1 of dense decoding on the exact prefill; dense F1 reported here is for dense decoding on the PointPref prefill (descriptive). Earlier forced runs showed dense-on-PointPref equal to FA3-on-exact in all forced steps, so the loss is expected to be small; it is stated as a limitation.

## Prompts

Long-list tasks (multi-value list with 48 values, and its distractor variant), from the same 103-book paragraph pool as earlier experiments; seeds derived deterministically from the experiment label, task and base document id. Overlap with all earlier sets is checked at generation (exact prompt text and task/document key) and zero overlap is required; prompt text and token counts are re-verified with the model tokenizer before any model run.

| Set | Size | Construction |
|---|---|---|
| E1 | 32 new prompts at 524,288 tokens | docs 14001..14032 (odd: multi-value list, even: distractor variant). All 32 enter the analysis; a failing prompt is listed with its root cause and not replaced. |
| E3 | 16 paired prompts at 262,144 tokens | The first 16 E1 prompts (docs 14001..14016) rebuilt shorter: same seed, needles, question and haystack order, only fewer filler paragraphs. |

E3 conditions: C1 = 262K no-YaRN, C2 = 262K YaRN, C3 = 524K YaRN. C3 is the E1 run of the same 16 prompts (same code and arms).

## Trajectories and arms

- **R (dense trajectory)**: dense FA3 forced on T from the PointPref prefill; log-probabilities and final hidden state at every step; recurrent and conv state and logits at every site; generated K/V rows of the 16 full-attention layers.
- **First-divergence (FD) site**: the first answer index f1 at which the free corrected-system run differs from T; the trial runs on the forced pass, which equals the free run up to f1. Requires 14 <= f1 <= len(T) - 1, otherwise "no first divergence" (listed).
- **Pre-fixed sites (E1 only)**: forced trajectory = dense for answer indices < 63, refresh at 63, then the natural schedule (pinned steps, refresh every 16 steps counted from 63). The sparse window is indices 64..127 (64 steps). Sites are indices 128 (+1), 143 (+16) and 191 (+64) after the window end (127), called F1, F16, F64. Step kind at a site follows the natural schedule (128 is expected to be a pinned step, 143 and 191 refresh steps); the kind is logged per row and the attention factor is informative only at pinned steps. A prompt with an answer shorter than a site has no row for it (listed).
- **Window pass (E1 and E3)**: refresh at 63, 64 pinned steps (64..127), dense afterwards, forced on T; KL, relative L2 and flips against R at every step up to 160 steps after the window (or the end of T).

Arms at a site (restore, ONE step, read logits and hidden state, undo). Arms without attention repair use the system's own step kind at the site; arms with it use the dense FA3 step.

| Arm family | Definition |
|---|---|
| Factorial R / K / A | R = recurrent and conv state of all 48 linear layers restored from the dense run; K = generated K/V rows of all 16 full-attention layers restored (and the pack copies of those keys at pinned steps); A = dense attention step. Cells: baseline (nothing restored), R, K, A, RK, RA, KA, RKA. RKA must equal dense logits bit for bit. |
| Transplants | Dense memory with the sparse recurrent state written back (dense step), and dense memory with the sparse generated K/V written back (dense step). Physically these are the cells KA and RA; the code checks bit equality with them. |
| 16-layer subsets | Three contiguous groups of 16 linear layers (layers 1-16, 17-32, 33-48 of the sorted 48) and 10 random subsets of 16 (each the 16 layers ranking lowest under a deterministic seeded ordering, seeds 1..10); recurrent and conv state restored, KV left sparse, the system's own step. The comparator is the K cell (all 16 full-attention layers' cache restored). |
| Controls | Dense logits (not run), baseline, SELF (own K/V written back; bit equal to baseline), replay (restore plus the plain step again; bit-identical, counted per site). |

Recorded per row: arm, site, index, step kind, KL to R, relative L2, top-1, flip (top-1 != T), baseline KL and L2, equality flags, pack row-map check count.

E3 profile: the seven cells and SELF at the FD site only (no pre-fixed sites, transplants or subsets), plus the window pass.

## Primary contrast (confirmatory; E1, FD not used)

At site F16 (index 143), measure relative L2. Per prompt: `share_arm = 1 - l2_arm / l2_S0`, where S0 is the unrepaired baseline. **Delta = mean over the three contiguous 16-layer groups of (share_group - share_K)**. A prompt is **valid** iff the site exists and `l2_S0 >= 0.01` (about the L2 noise floor of an earlier run, 0.017 at +128 steps); invalid prompts are excluded and listed.

Reported: median Delta with a prompt-level bootstrap 95% CI (10,000 resamples of the valid prompts, numpy seed 20261127, percentile interval of the resampled medians), the paired effect size mean(Delta) / SD(Delta), and n valid.

**Verdict, fixed in advance**: SUPPORTED (state stronger per layer) if the CI lies above 0; NOT SUPPORTED (cache at least as strong) if the CI lies below 0; MIXED otherwise; INCONCLUSIVE if fewer than 8 valid prompts; NOT TESTED if none. Each prompt contributes once; steps are never treated as independent.

## Secondary results (descriptive, same bootstrap; no verdicts except where stated)

- The same contrast at F1, F64 and FD (in L2) and at all four sites in KL (valid iff baseline KL >= 0.01 nats).
- Random subsets: Delta_rand = mean over the 10 subsets of (share - share_K) per prompt, and per-subset medians.
- Factorial: per prompt `y_cell = value_cell / value_S0` (L2 and KL; valid as above); the 2^3 contrasts (main effects of R, K, A, the three two-way and the three-way interactions, standard +-1 coding, mean over the 8 cells), median and bootstrap CI over prompts, at each site; repair shares of the single arms.
- Transplants: `tr_R = l2(TR_R)/l2(S0)`, `tr_K = l2(TR_K)/l2(S0)` (and KL) per site; the share of prompts with tr_R > tr_K.
- First divergence versus pre-fixed: per prompt Delta_FD - Delta_F16 (and the individual shares) with CI. **Pre-registered reading**: "the localization holds only at failure points" if the CI of the paired median difference excludes 0 AND its absolute value is >= 0.20; otherwise the shares are reported as similar.
- Window pass: median L2 and KL at +1, +16, +64, +128 after the window (rel = index - 127), and flips in rel 1..128.
- Checks (counted; any failure listed with its root cause): SELF == baseline bit-identical; RKA == dense bit-identical; transplant == cell bit-identical; replay failures == 0; dense own top-1 equals T at all forced steps; pack row-map check == 0; FD confirmed (baseline top-1 != T at f1).

## E3 (16 prompts, paired by prompt)

Per prompt and condition: dense and sparse item F1 (descriptive), first divergence f1 of the free run, window-pass series (KL, L2, flips), FD-site cells R, K, A (plus RK, RA, KA, RKA) shares.

**Primary E3 outcome per prompt**: relative L2 at rel = +16 after the window in the window pass (index 143, the same quantity as the E1 primary site). Secondary: mean KL over window steps 64..127, mean L2 over the window, flips in rel 1..128, L2 at +128, FD shares of R, K, A.

Contrasts (paired differences, prompt-level bootstrap 95% CI of the mean and the median, 10,000 resamples, seed 20261127):

- **YaRN x sparsity** = C2 - C1 (same length, with versus without YaRN).
- **Length** = C3 - C2 (same RoPE, 524K versus 262K).

**Pre-registered reading**: the YaRN effect is LARGE if the CI of the mean difference of the primary outcome excludes 0 and `|mean diff| >= 0.5 x mean(C1)`; SMALL otherwise (a CI containing 0, or a smaller effect). The same rule applies to the length effect. Descriptive only: n = 16, one task family.

## Declared limitations

32 prompts (16 for E3), one model, long-list tasks only; single-step arm measures (no 128-step forward continuation of every arm; the 128-step quantities come from the window pass); dense reference on the PointPref prefill; sites 143 and 191 are refresh steps of the natural schedule, so attention repair is informative at 128 and at FD only; the same key budget at 262K and 524K; per-layer comparisons depend on the 48 versus 16 layer structure of this model; no noninferiority claim, no SnapKV or SparQ comparison, no 8K-token answers.
