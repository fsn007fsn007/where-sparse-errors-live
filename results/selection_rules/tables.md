# Four selection rules and state-swap arms

## Selection methods, 8 prompts

### Free runs (item F1; first divergence from the FA3 tokens; median decode ms per token over the sparse steps of each prompt; keys read per q head)

| method | F1 mean | F1 minus FA3 (mean, up/down/equal) | F1 minus dense-on-PointPref (mean) | first divergence f1 median [range] (None = none) | ms/token median of prompt medians [range] | ms/token mean (incl. refresh) | selected keys read min..max |
|---|---|---|---|---|---|---|---|
| PinPoint selection | 0.790 | -0.042 (3/5/0) | -0.042 | 74 [28, 156] (n=8); none: 0 | 23.0 [21.5, 23.0] (n=8) | 25.2 | 12284..12288 |
| PinPoint selection without correction | 0.808 | -0.024 (3/5/0) | -0.024 | 74 [28, 156] (n=8); none: 0 | 22.8 [21.3, 22.9] (n=8) | 23.9 | 12284..12288 |
| Quest-style | 0.644 | -0.187 (0/8/0) | -0.187 | 74 [19, 156] (n=8); none: 0 | 50.5 [50.4, 50.6] (n=8) | 50.5 | 12284..12288 |
| Random blocks | 0.023 | -0.808 (0/8/0) | -0.808 | 18 [14, 26] (n=8); none: 0 | 22.8 [21.4, 22.9] (n=8) | 23.0 | 12288..12288 |

Dense FA3 on the PointPref prefill: ms/token median of prompt medians 27.5 [27.5, 28.9] (n=8); F1 mean 0.832; FA3 (exact prefill) F1 mean 0.832. Speed note: Quest-style and Random blocks use this repository's graph-safe implementations (descriptive).

### Swap trials at the swap sites (share removed = 1 - KL_arm / KL_S0; sites with KL_S0 < 0.01 nats are excluded from the shares and counted as no_divergence)

| method | sites | arm | share median [min, max] at DIVERGENT sites | top-1 restored (divergent sites) | share median at FIRST divergence (idx = f1) | n first-div |
|---|---|---|---|---|---|---|
| PinPoint selection | 24 (2 no_div) | R0 | 1.000 [1.000, 1.000] (n=22) | 21/22 | 1.000 | 8 |
| PinPoint selection | 24 (2 no_div) | A | 0.400 [-0.649, 0.933] (n=22) | 2/22 | 0.467 | 8 |
| PinPoint selection | 24 (2 no_div) | B | 0.870 [0.452, 0.995] (n=22) | 14/22 | 0.789 | 8 |
| PinPoint selection | 24 (2 no_div) | C | 0.994 [0.099, 1.000] (n=22) | 20/22 | 0.995 | 8 |
| PinPoint selection | 24 (2 no_div) | D | 0.007 [-0.339, 0.503] (n=22) | 1/22 | -0.014 | 8 |
| PinPoint selection | 24 (2 no_div) | SELF | 0.000 [0.000, 0.000] (n=22) | 0/22 | 0.000 | 8 |
| PinPoint selection without correction | 24 (1 no_div) | R0 | 1.000 [1.000, 1.000] (n=23) | 23/23 | 1.000 | 8 |
| PinPoint selection without correction | 24 (1 no_div) | A | 0.486 [-0.181, 0.892] (n=23) | 6/23 | 0.428 | 8 |
| PinPoint selection without correction | 24 (1 no_div) | B | 0.864 [-0.168, 0.995] (n=23) | 18/23 | 0.907 | 8 |
| PinPoint selection without correction | 24 (1 no_div) | C | 0.989 [0.814, 1.000] (n=23) | 22/23 | 0.994 | 8 |
| PinPoint selection without correction | 24 (1 no_div) | D | -0.084 [-0.468, 0.600] (n=23) | 1/23 | -0.093 | 8 |
| PinPoint selection without correction | 24 (1 no_div) | SELF | 0.000 [0.000, 0.000] (n=23) | 0/23 | 0.000 | 8 |
| Quest-style | 24 (0 no_div) | R0 | 1.000 [1.000, 1.000] (n=24) | 23/24 | 1.000 | 8 |
| Quest-style | 24 (0 no_div) | A | 0.497 [0.122, 0.965] (n=24) | 10/24 | 0.379 | 8 |
| Quest-style | 24 (0 no_div) | B | 0.841 [-0.150, 1.000] (n=24) | 15/24 | 0.908 | 8 |
| Quest-style | 24 (0 no_div) | C | 0.993 [0.611, 1.000] (n=24) | 21/24 | 0.996 | 8 |
| Quest-style | 24 (0 no_div) | D | 0.105 [-0.935, 0.929] (n=24) | 3/24 | 0.020 | 8 |
| Quest-style | 24 (0 no_div) | SELF | 0.000 [0.000, 0.000] (n=24) | 0/24 | 0.000 | 8 |
| Random blocks | 24 (1 no_div) | R0 | 1.000 [1.000, 1.000] (n=23) | 23/23 | 1.000 | 7 |
| Random blocks | 24 (1 no_div) | A | 0.219 [-0.228, 0.531] (n=23) | 3/23 | 0.136 | 7 |
| Random blocks | 24 (1 no_div) | B | 0.978 [-0.054, 1.000] (n=23) | 18/23 | 0.978 | 7 |
| Random blocks | 24 (1 no_div) | C | 0.993 [-0.410, 1.000] (n=23) | 19/23 | 0.985 | 7 |
| Random blocks | 24 (1 no_div) | D | 0.986 [-1.962, 1.000] (n=23) | 22/23 | 0.998 | 7 |
| Random blocks | 24 (1 no_div) | SELF | 0.000 [0.000, 0.000] (n=23) | 0/23 | 0.000 | 7 |

### Verdict per method (rule in the script header)

- PinPoint selection: **SUPPORTED** (divergent sites 22; median shares R0 1.000, A 0.400, B 0.870, C 0.994, D 0.007, SELF 0.000)
- PinPoint selection without correction: **SUPPORTED** (divergent sites 23; median shares R0 1.000, A 0.486, B 0.864, C 0.989, D -0.084, SELF 0.000)
- Quest-style: **INCONCLUSIVE** (divergent sites 24; median shares R0 1.000, A 0.497, B 0.841, C 0.993, D 0.105, SELF 0.000)
- Random blocks: **SUPPORTED** (divergent sites 23; median shares R0 1.000, A 0.219, B 0.978, C 0.993, D 0.986, SELF 0.000)

### Controls

- PinPoint selection: R0 restores 23/24; SELF same_as_S0 24/24; replay_bad 0; S0 logits identical to the pure S0 pass 24/24; continuation equals S0 pass 8/8
- PinPoint selection without correction: R0 restores 24/24; SELF same_as_S0 24/24; replay_bad 0; S0 logits identical to the pure S0 pass 24/24; continuation equals S0 pass 8/8
- Quest-style: R0 restores 23/24; SELF same_as_S0 24/24; replay_bad 0; S0 logits identical to the pure S0 pass 24/24; continuation equals S0 pass 8/8
- Random blocks: R0 restores 23/24; SELF same_as_S0 24/24; replay_bad 0; S0 logits identical to the pure S0 pass 24/24; continuation equals S0 pass 8/8
- pass R reproduces the FA3 tokens: 8/8 prompts (steps agree: 233/233, 305/305, 251/251, 413/413, 471/471, 427/427, 391/391, 394/394)
- first forced S0 flip equals the free-run f1: PinPoint selection 7/8, PinPoint selection without correction 7/8, Quest-style 8/8, Random blocks 8/8

