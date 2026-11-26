# Context extension: 262K without YaRN, 262K with YaRN, 524K with YaRN

Sixteen prompts are paired across the three conditions; the 524K condition has 32 prompts in the window pass (see layer_matched_27b).

## Contrasts, paired by prompt (16 prompts)

| outcome | contrast | n pairs | mean diff [CI] | median diff [CI] | mean of baseline | reading |
|---|---|---|---|---|---|---|
| l2_p16 | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | +0.093 [+0.059, +0.131] (n=16) | +0.076 [+0.046, +0.104] (n=16) | 0.114 | LARGE |
| l2_p16 | length effect (524K YaRN minus 262K YaRN) | 16 | -0.029 [-0.062, +0.005] (n=16) | -0.022 [-0.069, +0.009] (n=16) | 0.206 | small / not distinguishable |
| kl_win | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | +0.008 [+0.003, +0.014] (n=16) | +0.007 [-0.000, +0.013] (n=16) | 0.008 | LARGE |
| kl_win | length effect (524K YaRN minus 262K YaRN) | 16 | +0.002 [-0.005, +0.011] (n=16) | -0.000 [-0.007, +0.007] (n=16) | 0.016 | small / not distinguishable |
| l2_win | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | +0.044 [+0.025, +0.065] (n=16) | +0.042 [+0.024, +0.054] (n=16) | 0.205 | small / not distinguishable |
| l2_win | length effect (524K YaRN minus 262K YaRN) | 16 | +0.011 [-0.012, +0.034] (n=16) | +0.021 [-0.036, +0.046] (n=16) | 0.249 | small / not distinguishable |
| flips | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | +0.625 [-0.188, +1.438] (n=16) | +0.500 [+0.000, +2.000] (n=16) | 1.312 | small / not distinguishable |
| flips | length effect (524K YaRN minus 262K YaRN) | 16 | +1.375 [+0.250, +2.500] (n=16) | +1.500 [+0.000, +3.000] (n=16) | 1.938 | LARGE |
| l2_p128 | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | +0.018 [+0.002, +0.032] (n=16) | +0.021 [+0.005, +0.037] (n=16) | 0.041 | small / not distinguishable |
| l2_p128 | length effect (524K YaRN minus 262K YaRN) | 16 | +0.008 [-0.008, +0.024] (n=16) | +0.002 [-0.015, +0.030] (n=16) | 0.059 | small / not distinguishable |
| fd_R | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | -0.063 [-0.181, +0.061] (n=16) | -0.043 [-0.203, +0.060] (n=16) | 0.416 | small / not distinguishable |
| fd_R | length effect (524K YaRN minus 262K YaRN) | 16 | -0.007 [-0.104, +0.090] (n=16) | -0.017 [-0.130, +0.126] (n=16) | 0.353 | small / not distinguishable |
| fd_K | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | +0.089 [+0.007, +0.166] (n=16) | +0.090 [+0.003, +0.214] (n=16) | 0.108 | LARGE |
| fd_K | length effect (524K YaRN minus 262K YaRN) | 16 | -0.068 [-0.162, +0.023] (n=16) | -0.019 [-0.170, +0.040] (n=16) | 0.198 | small / not distinguishable |
| fd_A | YaRN effect (262K YaRN minus 262K no YaRN) | 16 | -0.085 [-0.207, +0.058] (n=16) | -0.100 [-0.171, -0.002] (n=16) | 0.147 | small / not distinguishable |
| fd_A | length effect (524K YaRN minus 262K YaRN) | 16 | +0.049 [-0.061, +0.138] (n=16) | +0.064 [+0.015, +0.121] (n=16) | 0.062 | small / not distinguishable |

Per-condition medians (C1 / C2 / C3 on the 16 prompts):

| outcome | 262K no YaRN | 262K YaRN | 524K YaRN |
|---|---|---|---|
| l2_p16 | +0.107 [+0.080, +0.135] (n=16) | +0.185 [+0.158, +0.263] (n=16) | +0.169 [+0.143, +0.206] (n=16) |
| kl_win | +0.006 [+0.004, +0.011] (n=16) | +0.016 [+0.006, +0.025] (n=16) | +0.014 [+0.010, +0.022] (n=16) |
| l2_win | +0.193 [+0.166, +0.247] (n=16) | +0.253 [+0.193, +0.306] (n=16) | +0.249 [+0.228, +0.289] (n=16) |
| flips | +1.000 [+1.000, +2.000] (n=16) | +1.500 [+1.000, +2.000] (n=16) | +3.000 [+2.000, +4.000] (n=16) |
| fd_R | +0.402 [+0.325, +0.491] (n=16) | +0.337 [+0.243, +0.456] (n=16) | +0.381 [+0.240, +0.471] (n=16) |
| fd_K | +0.074 [+0.038, +0.172] (n=16) | +0.218 [+0.148, +0.260] (n=16) | +0.158 [+0.081, +0.212] (n=16) |
| fd_A | +0.106 [+0.036, +0.180] (n=16) | +0.015 [+0.006, +0.051] (n=16) | +0.077 [+0.040, +0.134] (n=16) |

F1 and first divergence (descriptive), median over prompts:

| condition | n | dense F1 | sparse F1 | sparse-dense | median f1 (first divergence) | prompts without divergence |
|---|---|---|---|---|---|---|
| 524K YaRN | 16 | 0.8835699797160244 | 0.8638655462184874 | -0.019704433497536922 | 76.0 | 0 |
| 262K YaRN | 16 | 0.8837209302325582 | 0.8638655462184874 | -0.01985538401407072 | 94.5 | 0 |
| 262K no YaRN | 16 | 0.8771545827633379 | 0.9025346224196499 | 0.02538003965631197 | 88.5 | 0 |

