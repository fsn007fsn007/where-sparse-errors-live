# State swap replication on the uncorrected system (8 prompts, 524K context)

## Summary by arm (first divergence)

| arm | top-1 restored (prompts) | KL removed vs S0 (mean, 95% CI) |
|---|---|---|
| A: reference generated-token KV | 1/8 (0.12) | 0.27 (0.03 to 0.49) |
| B: reference GDN recurrent+conv state | 6/8 (0.75) | 0.91 (0.80 to 0.97) |
| C: A and B | 8/8 (1.00) | 0.97 (0.96 to 0.99) |
| D: dense attention on the same sparse state | 1/8 (0.12) | 0.01 (-0.24 to 0.25) |
| S0: uncorrected PinDec, no swap | 0/8 | 0 |
| SELF: same-source swap | 0/8, identical to S0 | 0 |
| R0: reference | 8/8 | 1 |

## Per prompt (first divergence f1; restored = top-1 equals the FA3 token; fraction of KL removed in brackets)

| case | f1 | A | B | C | D |
|---|---|---|---|---|---|
| 8101 | 37 | n (0.14) | Y (0.97) | Y (0.95) | n (0.14) |
| 8201 | 46 | n (0.01) | Y (0.97) | Y (1.00) | n (-0.57) |
| 8401 | 100 | n (0.51) | n (0.95) | Y (1.00) | n (-0.03) |
| 8501 | 189 | n (-0.34) | Y (0.96) | Y (0.98) | Y (0.31) |
| 8301 | 91 | Y (0.78) | n (0.53) | Y (0.94) | n (0.13) |
| 8701 (predeclared control) | 28 | n (0.49) | Y (0.97) | Y (0.99) | n (0.51) |
| 8601 | 79 | n (0.10) | Y (1.00) | Y (1.00) | n (0.15) |
| 8801 (predeclared control) | 21 | n (0.44) | Y (0.94) | Y (0.94) | n (-0.56) |

## Depth experiment, free-run item F1

| case | FA3 | uncorrected PinDec | dense first 4 | dense last 4 |
|---|---|---|---|---|
| 8101 | 0.857 | 0.800 | 0.769 | 0.829 |
| 8201 | 0.753 | 0.769 | 0.857 | 0.843 |
| 8301 | 0.769 | 0.769 | 0.737 | 0.703 |
| 8701 (predeclared control) | 0.753 | 0.667 | 0.909 | 0.871 |
| 8401 | 0.843 | 0.871 | 0.957 | 0.933 |
| 8501 | 0.857 | 0.829 | 0.884 | 0.800 |
| 8601 | 0.945 | 0.884 | 0.815 | 0.921 |
| 8801 (predeclared control) | 0.857 | 0.921 | 0.909 | 0.829 |
| mean | 0.829 | 0.814 | 0.855 | 0.841 |

Aggregate recovery over 7 prompts (the per-prompt gap is small): first 4 dense layers -0.77 (CI -2.81 to 1.08); last 4 dense layers -0.44 (CI -2.19 to 1.07).
