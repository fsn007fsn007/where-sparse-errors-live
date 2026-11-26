# One-million-token and 524K whole-request comparison (dense FA3 vs corrected PinDec)

Descriptive only (n = 12 prompts at 1M): paired differences, prompt-level bootstrap 95% CI, no equivalence claim. Columns: dense = dense FA3 with exact prefill; corrected = PointPref + PinDec with the Triton correction; uncorrected = PointPref + PinDec without correction.

## Per-prompt table (1M)

| case_id | task | dense whole (s) | corrected whole (s) | corrected/dense | corrected minus dense (s) | dense F1 | corrected F1 | F1 diff | dense tok | corrected tok | corrected EOS | uncorrected whole (s) | uncorrected F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long_listmv48_1048576 #3003 | long_listmv48_1048576 | 494.4 | 393.7 | 0.796 | -100.7 | 0.800 | 0.897 | +0.097 | 288 | 351 | True | 399.9 | 0.785 |
| long_listmv48_1048576 #3004 | long_listmv48_1048576 | 437.1 | 388.5 | 0.889 | -48.6 | 0.685 | 0.753 | +0.068 | 225 | 261 | True | 386.8 | 0.667 |
| long_listmv48_1048576 #3005 | long_listmv48_1048576 | 434.9 | 389.3 | 0.895 | -45.6 | 0.921 | 0.523 | -0.398 | 369 | 288 | True | 386.9 | 0.667 |
| long_listmvn48_1048576 #3000 | long_listmvn48_1048576 | 491.3 | 387.9 | 0.790 | -103.4 | 0.857 | 0.843 | -0.014 | 416 | 405 | True | 397.5 | 0.933 |
| long_listmvn48_1048576 #3001 | long_listmvn48_1048576 | 492.6 | 386.6 | 0.785 | -106.0 | 0.800 | 0.629 | -0.171 | 438 | 308 | True | 400.1 | 0.909 |
| long_listmvn48_1048576 #3002 | long_listmvn48_1048576 | 495.2 | 391.4 | 0.790 | -103.8 | 0.815 | 0.815 | +0.000 | 384 | 384 | True | 401.2 | 0.857 |
| ruler_niah_multikey_1_1048576 #3102 | ruler_niah_multikey_1_1048576 | 431.5 | 384.0 | 0.890 | -47.5 | 1.000 | 1.000 | +0.000 | 20 | 20 | True |  |  |
| ruler_niah_multikey_1_1048576 #3103 | ruler_niah_multikey_1_1048576 | 424.8 | 384.2 | 0.904 | -40.6 | 1.000 | 1.000 | +0.000 | 21 | 21 | True |  |  |
| ruler_niah_multivalue_1048576 #3104 | ruler_niah_multivalue_1048576 | 427.7 | 380.4 | 0.890 | -47.3 | 1.000 | 1.000 | +0.000 | 72 | 72 | True |  |  |
| ruler_niah_multivalue_1048576 #3105 | ruler_niah_multivalue_1048576 | 420.3 | 380.3 | 0.905 | -40.1 | 1.000 | 1.000 | +0.000 | 72 | 72 | True |  |  |
| ruler_niah_single_1_1048576 #3100 | ruler_niah_single_1_1048576 | 423.1 | 376.1 | 0.889 | -46.9 | 1.000 | 1.000 | +0.000 | 24 | 24 | True |  |  |
| ruler_niah_single_1_1048576 #3101 | ruler_niah_single_1_1048576 | 415.5 | 376.2 | 0.905 | -39.3 | 1.000 | 1.000 | +0.000 | 25 | 25 | True |  |  |

n = 12 prompts. Mean F1 difference (corrected minus dense) -0.0349, prompt-level bootstrap 95% CI [-0.1127, +0.0218]. Mean corrected/dense whole-request ratio 0.861, CI [0.832, 0.888].
Descriptive only: no noninferiority or equivalence claim at n = 12.

## Forced-path margins at the first Triton versus eager divergence (524K)

| case | d | mode | top-1 | top-2 | logit1 | logit2 | margin | argmax = own token | prefix mismatches | last refresh max abs diff (alpha, Zu, u) |
|---|---|---|---|---|---|---|---|---|---|---|
| 524K case 7102 | 46 | triton | 19 | 16 | 23.375 | 23.125 | 0.2500 | True | 0 | 3.129243850708008e-07 / 5.7220458984375e-06 / 8.344650268554688e-07 |
| 524K case 7111 | 46 | triton | 24 | 22 | 22.875 | 22.625 | 0.2500 | True | 0 | 8.940696716308594e-08 / 5.7220458984375e-06 / 5.960464477539062e-07 |
| 524K case 7117 | 37 | triton | 24 | 21 | 27.375 | 27.125 | 0.2500 | True | 0 | 1.1920928955078125e-07 / 5.7220458984375e-06 / 1.7434358596801758e-06 |
| 524K case 7102 | 46 | eager | 19 | 16 | 23.250 | 23.250 | 0.0000 | True | 0 | 3.129243850708008e-07 / 5.7220458984375e-06 / 8.344650268554688e-07 |
| 524K case 7111 | 46 | eager | 21 | 22 | 24.625 | 21.750 | 2.8750 | True | 0 | 8.940696716308594e-08 / 5.7220458984375e-06 / 5.960464477539062e-07 |
| 524K case 7117 | 37 | eager | 24 | 21 | 27.375 | 27.375 | 0.0000 | True | 0 | 1.1920928955078125e-07 / 5.7220458984375e-06 / 1.7434358596801758e-06 |

Forced prefix check: 0 prefix argmax mismatches in all six runs; every argmax equals the mode's own token. Triton margins are 0.25 logit at all three cases (logits are on a 0.125 grid). Eager margins are 0.00 at cases 7102 and 7117 (exact ties) and 2.875 at case 7111.

## fp64 slice reference versus the Triton kernel (524K case 7121, real cache, refreshes)

- layer-0 eager vs kernel (max abs differences): {'alpha': 6.332993507385254e-08, 'Zu': 5.7220458984375e-06, 'u': 7.523997282987693e-07, 'o': 1.8953496692120098e-06, 'n_keys': 524298, 'first_selected_position': 523264}
- {'alpha': 7.440272740966147e-08, 'Zu': 5.621871316918714e-06, 'u_rel': 7.304143537255727e-07, 'n_keys': 524298, 'first_selected_position': 523264, 'nsel': 96}

## 524K whole-request timing (dense and corrected PinDec, max_new 512)

| case_id | dense whole (s) | corrected whole (s) | corrected/dense | dense prefill | corrected prefill | dense ms/tok | corrected ms/tok | dense F1 | corrected F1 | dense tok | corrected tok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_listmv48_524288 #7121 | 142.8 | 129.9 | 0.910 | 133.4 | 119.4 | 29.0 | 25.9 | 0.833 | 0.946 | 324 | 405 |
| long_listmvn48_524288 #7002 | 155.5 | 130.9 | 0.842 | 141.6 | 119.3 | 29.0 | 25.9 | 0.933 | 0.897 | 483 | 450 |
| long_listmvn48_524288 #7031 | corrected only | | | | | | | | | | | |
| ruler_niah_multivalue_524288 #0 | 143.0 | 121.5 | 0.850 | 140.9 | 119.3 | 29.0 | 30.4 | 1.000 | 1.000 | 73 | 73 |
| ruler_niah_single_3_524288 #0 | 141.6 | 120.5 | 0.851 | 140.3 | 119.2 | 29.0 | 29.0 | 1.000 | 1.000 | 46 | 46 |
