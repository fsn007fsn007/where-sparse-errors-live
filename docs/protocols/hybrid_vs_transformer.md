# Hybrid versus Transformer: perturbation propagation and memory swaps

Pre-registered: protocol, contrasts and read-outs were written before any run. Two perturbation types, one hybrid and one pure Transformer of matched size, one RTX 4090 per model.

## Models (from configuration files)

| | Hybrid Qwen3.5-0.8B-Base | Transformer Qwen3-0.6B-Base |
|---|---|---|
| Layers | 24 = 18 linear attention (Gated DeltaNet) + 6 full attention | 28 full attention |
| Full-attention layer indices | 3, 7, 11, 15, 19, 23 (every 4th) | 0..27 |
| Heads / KV heads / head dim | 8 / 2 / 256 (output gate, fractional rotary 0.25) | 16 / 8 / 128 |
| Gated DeltaNet | 16 key heads, 16 value heads, k/v head dim 128, conv kernel 4, fp32 recurrent state | none |
| Hidden size | 1024 | 1024 |
| Native context | 262,144 | 32,768 |
| dtype | bf16 | bf16 |

Matched depth: the full-attention layer nearest to 25 / 50 / 75% of depth (target index = fraction x number of layers, ties to the lower index): hybrid layers 7, 11, 19 (targets 6, 12, 18); Transformer layers 7, 14, 21. Library: transformers 5.24.1 with the global SDPA function wrapped to inject perturbations.

## Design

- **Prompts**: 16 per model per context length (4,096 and 16,384 tokens including the suffix), 8 multi-value list (48 values) and 8 distractor-variant. Same task and document seeds and same haystack start for both models; the haystack is cut to each model's tokenizer. Plain-text prompt plus "\n\nAnswer:" (base models, no chat wrapper).
- **Clean run**: greedy, EOS ids banned, 544 answer tokens a_0..a_543; the natural stop step (first step where the unbanned argmax is an EOS id) is recorded per prompt. All arms teacher-force these tokens. Perturbation window: steps 32..543 (512 tokens after the injection at answer token 32).
- **Rows**: all arms are rows of one batch (clean = row 0); a swap is a row copy from row 0. Rows are chunked when the KV cache does not fit (Transformer at 16K); every chunk contains clean and control.
- **Perturbation P1 (noise)**: Gaussian noise added to the output of one full-attention layer (module output after the output projection) at step 32; direction fixed per (prompt, layer); norm = relative scale x the layer-output norm of that row; relative scale 1e-2 and 1e-1; three depths. Realised relative L2 on the bf16 output is logged.
- **Perturbation P2 (sparse window)**: at steps 32..32+k-1 (k = 1, 16, 64), attention of all full-attention layers is replaced by top-k block attention for the single query token: blocks of 128 keys; per query head the block score is the maximum exact q.k in the block; keep `n = max(2, nearest integer to 0.0234375 x blocks)` blocks plus the sink block (first 128 keys) plus the last 128 keys; exact softmax over kept keys; uncorrected (4K: 2 top blocks; 16K: 3 top blocks).
- **Noise floor**: output x (1 + 1e-5 N(0,1)) realised on the bf16 grid by stochastic quantisation, on every full-attention layer output at every step >= 32.
- **Control**: no perturbation, must be bit-identical (e = 0); every arm must have e = 0 before step 32.

## Swaps

Applied to the hybrid after P1 (layer at 50% depth, relative scale 1e-1) and P2 with k = 16, at delays d = 1, 16, 64 after the perturbation end (t_end = 32 for P1, 47 for P2 with k = 16). The swap is executed after step t_end + d completes, before step t_end + d + 1.

| Swap | Restores from the clean row |
|---|---|
| B | GDN recurrent and conv states of all GDN layers |
| C | KV entries at positions >= P + 32 in all full-attention layers |
| D | both (positive control: error must be exactly 0 afterwards) |
| Random | D followed by a random change of every GDN recurrent and conv state with the same norm as the error just removed (matched-norm random direction on an otherwise clean memory) |

Transformer: swap C only (positive control: e must be exactly 0 after the swap). Hybrid swap D is the second positive control.

## Metrics and read-outs

Per step: `e = ||h - h_clean|| / ||h_clean||` of the final post-norm hidden state; `KL(clean || arm)` of the next-token distribution; top-1 flip.

- Peak amplification = max over t of e(t)/e(0).
- Half-life = first t after the peak with e <= peak/2 (censored at 512; t counted from the injection).
- AUC = sum of e(t) over 512 steps minus the floor arm's AUC.
- Recovery = first t with e <= 2 x mean(e_floor) for 32 consecutive steps (censored at 512).
- Swap share = 1 - AUC_arm / AUC_A over the post-swap window (floor-subtracted); KL share at the first post-swap step = 1 - KL_arm / KL_A, where A is the unswapped arm.

## Verdict rule (descriptive, per arm family, medians over prompts; no significance claims)

- UNDETERMINED if median peak < 2 x floor.
- AMPLIFIES if median peak amplification >= 1.5.
- DAMPS if median half-life < 512 and tail/peak < 0.5.
- Otherwise HOLDS.

"GDN-specific versus any memory" is read from the hybrid B / C / D / Random shares, the Transformer C control, and the cross-model comparison.
