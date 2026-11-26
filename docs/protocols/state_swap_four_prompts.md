# State swap on the corrected system, four prompts, with answer-level effect

Pre-registered: protocol, arms and controls were written before the run.

## Question

An earlier causal study (8 prompts) used the uncorrected sparse decoder because its swap harness had no correction arm. Does the same state-swap result hold on the corrected system (PointPref prefill, PinDec with top-96 blocks of 128 keys per query head, 4 sinks, exact tail, refresh every 16 steps, complement correction computed by a Triton refresh kernel), and does repairing the GDN state also repair the final answer?

## System under test ("corrected system")

Qwen3.8-27B (64 layers: 16 full attention, 48 Gated DeltaNet; 24 query heads, 4 KV heads, head dim 256), 524K tokens with YaRN, bf16, one H200, CUDA graphs, FA3 for dense attention. PointPref prefill; 12 dense warm-up steps; PinKV top-96 blocks of 128 keys, 4 sinks, tail; refresh every 16 steps on all 16 full-attention layers. Correction between refreshes: `o = S + 0.5 (1 - alpha)(u - S)`; refresh steps use the exact output; `(alpha, u, Zu)` are recomputed at every refresh.

## Prompts

4 new prompts at about 524K tokens: two multi-value list (48 values) and two distractor-variant, 430 reference tokens each. Seeds derive deterministically from the experiment label, task and document id; same shuffled 103-book paragraph pool as earlier experiments (prompts differ by seed and haystack offset, not by book). Zero overlap with the 65 earlier long-list prompts, the 8 earlier causal-study prompts and a reference overlap list is checked at generation by exact prompt text and task/document key. Prompt text and token counts are re-verified with the model tokenizer before any model run.

## Procedure per prompt (one process, one model load, resumable stages)

1. **Reference**: exact prefill, dense FA3 free run, greedy, max 512 new tokens (answer A, token list T), scored by item F1.
2. **Corrected free run**: PointPref prefill, corrected PinDec free run, greedy, max 512 new tokens (answer B). **f1 = first index where A and B differ.** Because the prefix is identical before f1, B[f1] is the corrected system's top-1 on the teacher-forced FA3 path. A prompt with no difference, with f1 <= 12 (inside the dense warm-up), or with f1 >= len(A) gets no swap and is reported as such (it stays in the accounting).
3. **Swap** at the single checkpoint f1 (an earlier second checkpoint at f1 + 16 was saturated and uninformative and is not run). One PointPref prefill is shared by all passes.
   - Pass R: dense FA3 forced on T from the PointPref prefill (its own top-1 must reproduce T). Saves at step f1 the GDN recurrent and conv state (48 linear layers) before the step, the logits at f1, and the generated K/V rows of the 16 full-attention layers.
   - Pass S0: corrected system forced on T, no trials (logits at f1 kept).
   - Pass SW: the same stream with trials at f1. Each trial applies the arm, runs ONE step with the system's own step kind (pinned or refresh) and graph, logs the logits, undoes and restores the saved state; the plain step is run again after the trials and must be bit-identical.
   - Arms: **S0** (no swap); **A** (dense generated-token K/V rows in the dense cache and in the pack copies the decoder reads, all 16 layers; at a refresh step the pack is rebuilt, so only the dense cache is changed); **B** (dense GDN recurrent and conv state, all 48 layers); **C** (A and B); **D** (dense FA3 attention on the same sparse state); **SELF** (own K/V rows written back; must equal S0 bit for bit); **R0** (R itself; must restore).
   - Metrics per arm: top-1 token; restored = (top-1 equals the FA3 token T[f1]); `KL(dense || arm) = sum_v p_R(v) (log p_R(v) - log p_arm(v))` over the full vocabulary (fp32 log-softmax of the final logits; R = pass-R logits at f1); **frac_removed = 1 - KL_arm / KL_S0**; also rank and log-probability of the target token, margin, top-1 probability.
4. **Answer-level continuations**: from the same PointPref prefill, the corrected system is teacher-forced on T for answer indices < f1 (identical to S0 and the free run). At step f1, the S0 continuation applies no change; the B continuation replaces the GDN recurrent and conv state of all 48 layers by the dense state BEFORE the step. From step f1 on, the system's own greedy token is fed back (free decode, normal schedule, refresh every 16 steps) until EOS or 512 tokens. Item F1 is scored against the reference items. The S0 continuation must reproduce the corrected free run token for token (control).

Reported answer-level F1 per prompt: FA3 free run, corrected free run, S0 continuation, B continuation (and whether B restored the token at f1, and the first divergence from FA3 after the swap).

## Correction-state handling

The corrected system carries `(alpha, u, Zu)` per full-attention layer, written by every refresh step and read by every pinned step. **In every arm the system keeps its own alpha, u, Zu; an arm swaps only memory** (generated-token K/V rows including pack copies, and GDN state). Reasons: the dense stream has no sparse selection, hence no alpha or u to swap in, and the question is what the memory state does to the corrected output. At a refresh step the exact pass recomputes alpha and u from whatever K/V the arm holds. Because a refresh overwrites these three tensors, the state saver used for the undo also saves and restores them; otherwise the replay check at refresh-kind checkpoints would be corrupted (CPU-tested). In the continuation arms nothing is undone: after the swap the stream continues with its own alpha and u, and the first refresh after f1 recomputes them from the cache.

## Controls and pass criteria (reported as measured, nothing tuned)

- R0 restores the FA3 token; SELF equals S0 (top-1, KL, bit-identical logits); replay is bit-identical at the checkpoint; S0 logits in pass SW are identical to pass S0; the continuation of pass SW equals pass S0.
- The first S0 flip in the forced pass equals f1; pass R reproduces T at every step; the S0 continuation tokens equal the corrected free run; its forced phase agrees with T before f1.
- A layer-0 Triton hook check against the eager exact pass on the real cache is logged for every pass.

## Statistics

4 prompts: per-prompt values and their mean are reported; no confidence interval is claimed (n too small); restored counts are k/n. Comparison with the uncorrected 8-prompt study is descriptive and cross-checks direction and ordering of A, B, C, D, not significance.

## Declared limitations

One checkpoint per prompt (first divergence), 4 prompts, one model, long-list tasks only. The dense reference R is PointPref prefill plus dense FA3 decode (as in the earlier study), while the FA3 free run uses the exact prefill; R's top-1 reproducing T is checked. FA3 and the corrected system are compared on item F1 of free runs, which is noisy on 4 prompts.
