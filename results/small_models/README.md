# small_models

Measures: Small hybrid and Mamba-type models at 4K, and hybrid versus transformer at 4K and 16K: amplification, damping and persistence of an injected error, recurrent state versus KV, size-matched controls, linearised state error, and the state-aware selection check.

Files:
- tables.md, readouts.json - small models
- hybrid_vs_transformer_tables.md, hybrid_vs_transformer_readouts.json - hybrid versus transformer
- state_aware_selection_check.json - per-cell overlap and bound values of the state-aware rule versus mass selection

The tables are regenerated from the per-prompt records by `experiments/small_models/analyze.py, analyze_hybrid_vs_transformer.py and state_aware_selection_check.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
