# State swap and controls on the corrected system (Qwen3.8-27B, 524K)

Pre-registered: protocol, arms and reporting rules were written before the run. Four controls for the state-persistence claim, on 8 new prompts.

## System under test

- Model: Qwen3.8-27B (64 layers: 16 full attention, 48 Gated DeltaNet; 24 query heads, 4 KV heads, head dim 256), 524K tokens with YaRN, bf16, one H200, CUDA graphs, FlashAttention-3 (FA3) for dense attention.
- PinPoint (frozen): PointPref prefill; 12 dense warm-up steps; PinKV top-96 blocks of 128 keys per query head, 4 sinks, exact tail; PinDec with refresh every 16 steps; correction `o = S + 0.5 (1 - alpha)(u - S)` between refreshes with exact output at refresh steps; `(alpha, u, Zu)` computed by a Triton refresh kernel. This is "the corrected system".
- KL = `KL(p_dense || p_arm)` on the full next-token distribution (fp32 log-softmax of the final logits); share removed = `1 - KL_arm / KL_S0`. Dense reference R = dense FA3 forced on the dense tokens T from the PointPref prefill, where T = the FA3 free run on the exact prefill; R reproducing T is checked per step.

## Prompts

8 new prompts at about 524K tokens: four multi-value list tasks (48 values) and four distractor-variant tasks, 430 reference tokens each. Seeds are derived deterministically from the experiment label, task and document id, from the same shuffled 103-book paragraph pool as earlier experiments (prompts differ by seed and haystack offset, not by book). Overlap with all earlier prompt sets (65 + 8 + 4 + 4 prompts) is checked at generation by exact prompt text and task/document key; zero overlap is required. Prompt text and token counts are re-verified with the model tokenizer before any model run.

## Procedure per prompt

Stages are resumable; a failing stage is logged, retried once, then skipped.

0. **Reference and corrected free run**: exact prefill, dense FA3 free run (greedy, max 512 new tokens) = T, scored by item F1. The corrected system's free run on the PointPref prefill gives f1 = first index where T and the corrected run differ (no first-divergence swap if none, if f1 <= 12, or if f1 >= len(T)).
1. **Dense forced pass R** (kept in memory): dense FA3 forced on T from the PointPref prefill; log-probabilities of every step, GDN state and raw logits at the flip steps, generated K/V rows.
2. **C3, swap stage**: forced on T, at flip steps {16, 48, 96, 160, 240} (those inside the answer) plus f1 when valid. Arms: S0 (no swap), A (generated K/V rows), B (dense GDN recurrent and conv state), C (A and B), D (dense attention on the same state), SELF (own K/V written back; must change nothing), R0 (dense itself; must restore), plus the C2 arms Random1 and Random2. Each trial applies the arm, runs ONE step with the system's own step kind and graph, logs logits, undoes, and the replay must be bit-identical. Rows with `KL_S0 < 0.01` nats are flagged "no divergence" (the share is unstable there).
3. **C2, first divergence f1**: arms B, Random1, Random2 in the swap stage (next-token KL share and top-1). Random = sparse GDN state (recurrent and conv separately, all 48 linear layers) plus a Gaussian random direction (seeded generator, seeds 1 and 2) scaled per layer and per tensor to the norm of (dense - sparse). Continuations: the corrected system is forced on T before f1; at f1 one of: no change, dense GDN state, random direction seed 1, random direction seed 2; then free greedy decode to EOS or 512 tokens; item F1. The no-change continuation must equal the corrected free run token for token.
4. **C1, single or limited perturbation (persist versus accumulate)**: forced on T from the PointPref prefill; dense FA3 (a dense step that also updates the query ring, so the step-31 selection sees the ring a natural run would have) at every step except: a refresh at step 31 (needed to build the pack and alpha/u; a refresh outputs exact attention, so it is not a perturbation of the output) and a window of k pinned (corrected) steps 32..31+k, k in {1, 4, 16, 64}. Natural refreshes every 16 steps counted from step 31 fall at window step 16 (last step of k = 16) and at 16, 32, 48, 64 (k = 64) and are logged as natural refreshes; their output is exact, so the k = 16 window ends with an exact step. After the window, dense again. KL to the pure dense forced run R at every step from 31 to last + 128 (last = 31 + k). Controls: (i) pass "none" (schedule with no sparse step) must equal the dense run bit for bit in log-probabilities at every step; (ii) pass "k0" (only the refresh at step 31) is the numerical-difference floor of the exact pass versus FA3.
5. **C4, dense versus dense**: dense FA3 decode on the PointPref prefill with each full-attention layer's output multiplied by `(1 + 1e-5 N(0, 1))` elementwise (fp32 multiply, cast back to the output dtype, which is logged), noise refilled before every step from one seeded generator (seed 20261125) outside the graph. (a) Free greedy run to EOS or 512 tokens versus the unperturbed dense free run on the same prefill: first differing index and item F1 of both. (b) Forced on T: KL to the unperturbed dense pass at every step, with a control (scale 0, first 48 steps) that must be bit-identical.

## Reporting rules

Descriptive only: per-prompt values and medians or ranges; 8 prompts, no significance claims. C1 per k as KL at +1, +16, +64, +128 steps after the window (+d = last perturbing step + d) and the full series; C2 share and F1 for B versus the random directions; C3 share by step; C4 flip rate (free run) and KL floor. Every control check and every failure is listed with its root cause. Item F1 is noisy; F1 differences are direction only.

## Declared limitations

- 8 prompts, one model, long-list tasks only; one noise seed for C4 and two for the random-direction arm.
- C1 uses forced decoding on the dense tokens, so the KL series measures state divergence under identical inputs, not answer quality.
- The exact-pass output at the refresh step 31 differs from FA3 at the numerical level (the k0 control); the k = 1 pass contains that floor plus one pinned step.
- If the dense output dtype is bf16, the 1e-5 relative perturbation changes the output only where it crosses a representable-value boundary of the dtype; this effect is part of the measured control (dtype logged).
