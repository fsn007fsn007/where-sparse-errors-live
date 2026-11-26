# State swap on the corrected system (4 prompts, 524K context)

## First divergence and answer-level F1 (item F1 against the 48 reference items)

| doc | f1 | step kind at f1 | FA3 free F1 (ntok) | corrected PinDec F1 (ntok) | S0-continued F1 | B-continued F1 (ntok) | B top-1 at f1 restored | B-cont first diverges from FA3 at |
|---|---|---|---|---|---|---|---|---|
| 8901 (mv48) | 28 | pin | 0.843 (315) | 0.685 (225) | 0.685 | 0.737 (252) | yes | 55 |
| 9001 (mv48) | 64 | pin | 0.897 (351) | 0.843 (315) | 0.843 | 0.909 (360) | yes | 73 |
| 9101 (mvn48) | 100 | pin | 0.909 (460) | 0.945 (493) | 0.945 | 0.957 (512, hit the 512-token limit, no EOS) | no | 100 |
| 9201 (mvn48) | 157 | refresh | 0.909 (461) | 0.737 (329) | 0.737 | 0.884 (439) | no | 157 |
| mean | | | 0.890 | 0.803 | 0.803 | 0.872 | 2/4 | |

## Swap at the first divergence: restored top-1 (Y/n) and fraction of KL removed vs S0 (in brackets); KL(R||S0) in nats

| doc | f1 | KL(R||S0) | A: ref K/V | B: ref GDN state | C: A+B | D: dense attn, same state | S0 | SELF | R0 |
|---|---|---|---|---|---|---|---|---|---|
| 8901 | 28 | 2.188 | n (0.19) | Y (0.98) | Y (0.99) | n (0.64) | n (0.00) | n (0.00) | Y (1.00) |
| 9001 | 64 | 0.952 | n (0.21) | Y (0.93) | Y (0.97) | n (0.22) | n (0.00) | n (0.00) | Y (1.00) |
| 9101 | 100 | 0.383 | n (0.56) | n (0.92) | Y (1.00) | n (0.08) | n (0.00) | n (0.00) | Y (1.00) |
| 9201 | 157 | 0.916 | n (0.36) | n (0.90) | Y (1.00) | n (0.00) | n (0.00) | n (0.00) | Y (1.00) |
| restored | | | 0/4 | 2/4 | 4/4 | 0/4 | 0/4 | 0/4 | 4/4 |
| mean frac_removed | | | 0.33 | 0.93 | 0.99 | 0.23 | 0 | 0 | 1 |

## Controls

| control | result |
|---|---|
| R0 restores | 4/4 |
| SELF equals S0 (top-1, KL, logits bit-identical) | 4/4 |
| replay_identical at the checkpoint (undo complete) | 4/4, n_replay_bad 0 |
| S0 logits inside pass SW identical to the pure S0 pass | 4/4 |
| SW continuation equals S0 pass | 4/4 |
| dense pass R reproduces the FA3 token | 314/314, 350/350, 459/459, 460/460 steps |
| first forced S0 flip equals f1 | 4/4 |
| S0-continued tokens equal the corrected free run | 4/4 |
| forced phase of both continuations agrees with the FA3 tokens before f1 | 4/4 |

## Comparison with the uncorrected 8-prompt study

| | uncorrected PinDec, 8 prompts, first divergence | corrected PinDec (Triton kernel), 4 prompts, first divergence |
|---|---|---|
| A: ref K/V | restored 1/8, KL removed 0.27 | restored 0/4, 0.33 |
| B: ref GDN state | restored 6/8, 0.91 | restored 2/4, 0.93 |
| C: A+B | restored 8/8, 0.97 | restored 4/4, 0.99 |
| D: dense attention on same state | restored 1/8, 0.01 | restored 0/4, 0.23 |
| SELF = S0, R0 restores | yes, 8/8 | yes, 4/4 |
| first divergence index | 21 to 189 (median about 63) | 28, 64, 100, 157 |
| free-run item F1, FA3 vs PinDec | 0.829 vs 0.814 (8 prompts) | 0.890 vs 0.803 (4 prompts) |

B-continued minus S0-continued item F1 per prompt: +0.052, +0.066, +0.012, +0.147 (mean +0.069). FA3 minus corrected: +0.158, +0.053, -0.036, +0.172 (mean +0.087).

Target log-probability at f1: S0 -2.71, -2.97, -1.62, -2.35; B -0.18, -1.13, -1.06, -0.84; C -0.12, -0.64, -0.95, -0.43. Target rank under B: 1, 1, 2, 2; under C: 1, 1, 1, 1.
