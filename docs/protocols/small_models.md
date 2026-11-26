# Small models: hybrid and Mamba-type replication, window experiment, linearised state error

Pre-registered: protocol, contrasts and verdict rules were written before any run. Statistics are descriptive (medians over prompts, counts of prompts per sign); no significance claims. 16 prompts per model, 4,096 tokens each, one RTX 4090 per run.

## Models

| | Qwen3.5-0.8B-Base (hybrid, GDN) | Nemotron-H-4B-Base-8K (hybrid, Mamba-2) | Qwen3-0.6B-Base (Transformer) |
|---|---|---|---|
| Layout | 24 layers = 18 Gated DeltaNet + 6 full attention (indices 3, 7, 11, 15, 19, 23) | 52 blocks = 24 Mamba-2, 24 MLP, 4 full attention (block indices 7, 18, 29, 40) | 28 full-attention layers |
| Attention | 8 heads, 2 KV heads, head dim 256 | 32 heads, 8 KV heads, head dim 128, no positional embedding in attention | 16 heads, 8 KV heads, head dim 128 |
| Recurrent state | per head [dk 128, dv 128], update `S' = exp(g)(I - beta k k^T) S + beta k v^T`, readout `S^T q` | 112 heads x head dim 64, state 128, 8 groups, conv kernel 4, fp32 state | none |
| Native context | 262,144 | 8,192 (tested at 4,096) | 32,768 |

The Transformer is not re-run here: its results from the hybrid-versus-Transformer experiment (same 4K window, same metrics) are reused as the reference in the cross-architecture table. For the Mamba-type model, a short-text sanity check of the language-model loss is made at start and the run aborts if it exceeds 6 nats. Fast Mamba kernels are enabled only if a probe shows decode at least 1.4x faster, row-invariant (max abs diff 0.0) and within relative L2 0.05 of the reference-op fallback; otherwise the fallback is used for all items.

## Prompts

Hybrid: 16 prompts at 4,096 tokens, 8 multi-value list (48 values) and 8 distractor-variant, as in the hybrid-versus-Transformer experiment. Mamba-type: same task and document seeds and the same generator, haystack cut to the model's tokenizer budget (4,096 tokens including the suffix "\n\nAnswer:"), plain text, one BOS token prepended.

## Run structure (per prompt)

Prefill once; clean greedy decode of 544 answer tokens (EOS banned); all arms teacher-force the clean tokens as rows of one batch (row 0 = clean). Injection step INJ = 32.

**Base perturbation = sparse window**: top-k block attention in all full-attention layers at steps 32..47 (k = 16, window end 47). Blocks of 128 keys; per query head the block score is the maximum exact q.k; keep 2 top blocks, the sink block and the last 128 keys (about 12% of keys at 4K); uncorrected. **Noise-floor row**: bf16 stochastic quantisation at relative scale 1e-5 on every full-attention output from step 32 (the chaos floor).

Metrics per step: `e = ||h - h_clean|| / ||h_clean||` of the final post-norm hidden state, `KL(clean || arm)`, top-1 flip. Two chunks per prompt (rows of a chunk share one forward): `main` and `fd`.

### Chunk main (rows)

Clean; control (must be bit-identical to clean); floor; window arms with k = 1, 16, 64; and, for each delay d in {1, 16, 64} (swap executed before step 48+d, built from the k = 16 trajectory and bit-identical to it before the swap), ten rows:

- **Repair-direction cells** (restore clean memory from row 0 into the perturbed run): RC_d (recurrent state restored, KV perturbed), KC_d (KV restored, recurrent state perturbed), D (both restored; positive control, must be exactly 0 afterwards), Random (both restored, then a random change of every recurrent and conv state tensor with the norm of the error just removed).
- **Sparse continuation cells**: SP_s (nothing restored), RC_s, KC_s, CC_s (both restored), each followed by M = 16 further sparse steps in all full-attention layers.
- **Transplant-direction rows** (a clean-tracking row receives perturbed memory from the k = 16 row at the swap): TR_Ronly (recurrent and conv state of all recurrent layers), TR_Konly (KV entries at positions >= P+32 of all full-attention layers).

R = recurrent state including conv state; K = KV entries written since the injection (positions >= P+32); A = attention used in the steps after the swap. The 2x2 memory factorial (R, K in {clean, perturbed}) is covered in both directions. Physically distinct constructions of the same cell must give the same state: tested bit for bit on CPU with tiny configurations and checked on every prompt (max |e_TR - e_cell| over the horizon reported).

### Chunk fd (rows)

First divergence: the row FD_SP_d is sparse (all full-attention layers) from step 32 until step t_f, where its top-1 first differs from the clean top-1 (t_f in [32, 479], so that 64 post-swap steps exist); the swap is executed before step t_f+1 from the memory at the end of step t_f. Rows: FD_SP_d, FD_RC_d, FD_KC_d, FD_SP_s, FD_RC_s, FD_KC_s, FD_CC_s, FD_D, FD_Rand, plus FD_TR_Ronly and FD_TR_Konly (clean-tracking rows that receive the memory of FD_SP_d at t_f). Prompts without divergence in [32, 479] are reported as such and excluded from FD statistics.

### Size-matched control (Qwen3.5 and Mamba-type)

Restore the recurrent state (state plus conv state) of a group of recurrent layers whose size equals the number of full-attention layers (Qwen3.5: 6 of 18 GDN layers; Mamba-type: 4 of 24 Mamba layers), KV left perturbed, dense afterwards. Groups: contiguous blocks of that size covering all recurrent layers (Qwen3.5: c0, c1, c2; Mamba-type: c0..c5) plus 3 random subsets (seed 1234; r0, r1, r2). Rows G16_* (delay 16, k = 16 trajectory) and FDG_* (first divergence). Comparator: KC_d / FD_KC_d (KV of all attention layers restored).

## Linearised state-error measurements (rows k = 16, clean, floor of chunk main)

Snapshots after step 47 + d, d in {0, 1, 16, 64}, per recurrent layer and per head:

- measured state error `dS = S_P - S_clean` (Frobenius norm);
- homogeneous prediction D: starts at dS(0) and is propagated by J_t with the clean row's step quantities (GDN: `J = exp(g)(I - beta k k^T)` with l2-normalised k; Mamba-2: `J = exp(dt A)` scalar per head); exact because the one-step update is affine in the state (unit-tested);
- residual `||dS - D||` (the part driven by new input errors from other layers and the KV), `||S_clean||`, the floor-row state difference `||S_floor - S_clean||` (state noise floor);
- cumulative log-decay of the clean gates (spectrum of J over the window);
- readout alignment `||dS^T q|| / (||dS|| ||q||)` (Mamba-2: `||dS C|| / (||dS|| ||C||)`) for the real error and for a random error with the same per-head norm; stable rank and top-4 energy fraction (SVD); predicted, real and random immediate output perturbation.

Conv-state errors are part of the recurrent swaps but not of these state metrics.

## Primary quantities and verdict rules (16 prompts per model)

Horizon W = steps [ss, ss+64) after a swap executed before step ss. `Y_x` = mean over W of `e_x(t)`; `Phi` = mean over W of the floor row. A prompt is VALID for a scenario if `Y_SP >= 2 Phi` (error above the chaos floor; FD also needs a divergence). Shares per valid prompt: `rep_R = (Y_SP - Y_RC)/Y_SP`, `rep_K = (Y_SP - Y_KC)/Y_SP` (repair); `tr_R = Y_TR_Ronly/Y_SP`, `tr_K = Y_TR_Konly/Y_SP` (transplant). Also reported: the full 2^3 contrasts (main effects of R, K, A; two- and three-way interactions) on Y for the cells at d = 16 and FD, the same on mean KL, and the additivity gap `(Y_SP - Y_RC - Y_KC)/Y_SP`.

**H4 (recurrent state carries more of the sparse-induced error than the KV, in both directions)**, per model and scenario (F1, F16, F64 = delays 1, 16, 64; FD):
- UNDETERMINED if fewer than 8 valid prompts.
- SUPPORTED if median(rep_R - rep_K) >= 0.10 and median(tr_R - tr_K) >= 0.10, and in each direction at least 75% of valid prompts have R > K.
- NOT SUPPORTED if both medians <= -0.10 with the same prompt rule reversed.
- MIXED otherwise (including directions that disagree).

**H4-size (count-matched)**: median over groups and prompts of `rep_Rg = 1 - Y_G/Y_SP` versus `rep_K`. SUPPORTED if >= rep_K + 0.05 for both the contiguous groups and the random groups; NOT SUPPORTED if both <= rep_K - 0.05; MIXED otherwise; UNDETERMINED if fewer than 8 valid prompts. Scenarios F16 and FD.

**Window experiment** (same read-outs as the hybrid-versus-Transformer experiment; Transformer and Qwen3.5 values from there). After-window verdict per k:
- UNDETERMINED if median e(end of window) < 2 x floor;
- AMPLIFIES if median (max over the next 64 steps / e(end)) >= 1.5;
- DAMPS if median e(end+64)/e(end) <= 0.5;
- otherwise HOLDS.

Pattern replication claim "error grows during the window, decays after, recurrent state holds more of it": SUPPORTED if peak amplification during the window >= 1.5 at k = 16 and 64, the k = 16 after-window verdict is DAMPS, and H4 (F16) is SUPPORTED; NOT SUPPORTED if H4 (F16) is NOT SUPPORTED; MIXED otherwise; UNDETERMINED if k = 16 e(end) < 2 x floor.

**H7a (linearised prediction of the residual state error)**: at d = 16 and 64, per prompt: energy ratio `rho_E = sum ||D||^2 / sum ||dS||^2` over cells (layer x head) and the log-log Pearson correlation of `||D||` versus `||dS||` over cells with `||dS|| > 2 x` the floor-row difference. SUPPORTED if at both d the median rho_E is in [0.5, 2] and the median correlation >= 0.8; NOT SUPPORTED if the median rho_E is outside [0.25, 4] at both d; MIXED otherwise; UNDETERMINED if `sum ||dS||^2` at d is < 4 x the sum of squared floor-row state differences in more than half of the prompts. Also reported: driven fraction `sum ||dS - D||^2 / sum ||dS||^2`.

**H7b (error persists in slow directions)**: a head is slow if the clean-gate retention over 64 steps `exp(cum_logg(64)) >= 0.1`. SUPPORTED if (i) at least 80% of the measured state-error energy at d = 64 sits in slow heads and (ii) the measured-over-predicted residual energy fraction (energy at d = 64 over energy at d = 0, against `sum retention^2 x energy_h(0) / total`) is in [0.5, 2]; NOT SUPPORTED if neither; MIXED if one; UNDETERMINED as H7a.

**H7c (random norm-matched changes load more on high-sensitivity directions)**: SUPPORTED if the median over layers of (alignment real / alignment random) at d = 0 is <= 0.5 and the measured first-step ratio `e_Random(ss) / e_TR_Ronly(ss)` at d = 1 is >= 2; NOT SUPPORTED if the alignment ratio >= 0.9 and the measured ratio <= 1.5; MIXED otherwise; UNDETERMINED if `e_TR_Ronly(ss) < 2 x floor` in more than half of the prompts.

All verdicts are descriptive (16 prompts, one task family, one injection point, one sparse rule).

## State-aware selection pilot (conditional)

A pilot runs only if all three desk gates pass (see `state_aware_selection_check.md`): Qwen3.5-0.8B at 4K, k = 16 and 64 windows, 16 prompts, equal keys per layer; read-outs: e at the end of the window and e 64 steps later, versus attention-mass selection at equal keys. SUPPORTED if the median e(end) and the median post-window area are both <= 0.8 x mass selection for k = 16 and 64; NOT SUPPORTED if both >= 1.0 x; MIXED otherwise.
