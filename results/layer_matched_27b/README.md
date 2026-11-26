# layer_matched_27b

Measures: Layer-matched test on the 27B hybrid model at 524K: restoring recurrent layers versus the 16 full-attention layers, the 2^3 factorial (R, K, A), transplants, first divergence versus pre-fixed sites, and the window pass. R = recurrent and conv state, K = generated K/V rows of the full-attention layers, A = dense attention step.

Files:
- tables.md - shares, subsets, factorial effects, transplants, window pass, validity checks
- summary.json - aggregate numbers with prompt-level bootstrap CIs

The tables are regenerated from the per-prompt records by `experiments/layer_matched_27b/summarize.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
