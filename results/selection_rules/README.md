# selection_rules

Measures: Four selection rules (PinPoint selection, PinPoint selection without correction, Quest-style, random blocks) at equal keys read per query head: free-run F1, speed, and state-swap trials at the swap sites. Swap arms: A = dense K/V of the full-attention layers, B = dense recurrent and conv state, C = A and B, D = dense attention on the same state, SELF = own K/V written back, R0 = dense logits.

Files:
- tables.md - free runs, swap-trial shares, per-method verdicts, controls

The tables are regenerated from the per-prompt records by `experiments/accumulation/summarize.py (the aggregate JSON is in results/accumulation/summary.json)`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
