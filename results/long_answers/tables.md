# Long forced answers (1K / 2K / 4K tokens) at 524K context

## Long forced answers: dense versus PinPoint decoding

### long_listmv48_524288|12001 (n0 523918, prefill 187.2 s, tail at the end 4763 rows)
| K | dense decode s | PinPoint decode s | dense request s | PinPoint request s | request ratio PinPoint / dense | per-step median ms dense / PinPoint (window ending at K) |
|---|---|---|---|---|---|---|
| 1024 | 29.63 | 26.17 | 217.13 | 214.15 | 0.9863 | 28.9 / 23.0 |
| 2048 | 59.28 | 51.08 | 246.78 | 239.06 | 0.9687 | 29.0 / 21.6 |
| 4096 | 118.62 | 100.83 | 306.12 | 288.81 | 0.9434 | 29.0 / 21.7 |

PinPoint request minus dense request: 0.47 s at K=1, -17.31 s at K=4096; sign changes of the difference at K = [135]. Fixed latency: PinPoint selection 431 ms + PinKV build 47 ms. Repeat dense first 1024 steps total 28.16 s vs 29.63 s. Refresh steps median 62.8 ms, pin steps 21.7 ms.

### long_listmvn48_524288|12005 (n0 523548, prefill 121.3 s, tail at the end 4905 rows)
| K | dense decode s | PinPoint decode s | dense request s | PinPoint request s | request ratio PinPoint / dense | per-step median ms dense / PinPoint (window ending at K) |
|---|---|---|---|---|---|---|
| 1024 | 29.61 | 26.20 | 151.25 | 147.93 | 0.9781 | 28.9 / 23.0 |
| 2048 | 58.46 | 52.53 | 180.10 | 174.27 | 0.9676 | 27.6 / 23.1 |
| 4096 | 114.87 | 105.48 | 236.51 | 227.21 | 0.9607 | 27.5 / 23.2 |

PinPoint request minus dense request: 0.09 s at K=1, -9.29 s at K=4096; sign changes of the difference at K = [15, 16, 22]. Fixed latency: PinPoint selection 67 ms + PinKV build 48 ms. Repeat dense first 1024 steps total 29.61 s vs 29.61 s. Refresh steps median 64.8 ms, pin steps 23.2 ms.


