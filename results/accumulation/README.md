# accumulation

Measures: Accumulation of error after a window of pinned (sparse) steps: KL and relative L2 of the final hidden state, forced on the dense tokens, with a no-sparse-step control.

Files:
- tables.md - curves at +1, +16, +64, +128 steps after windows of k = 0, 1, 16, 64 pinned steps
- summary.json - aggregate numbers behind this table, plus the selection-rule, long-answer and estimation-set aggregates

The tables are regenerated from the per-prompt records by `experiments/accumulation/summarize.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
