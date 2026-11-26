# state_swap

Measures: State-swap experiments on 524K prompts: corrected system (8 prompts), corrected system (4 further prompts), and replication on the uncorrected system (8 prompts). Arms A, B, C, D, SELF, R0 as in results/selection_rules.

Files:
- corrected_system_tables.md, corrected_system_summary.json
- four_prompts_tables.md, four_prompts_summary.json
- replication_tables.md, replication_summary.json

The tables are regenerated from the per-prompt records by `experiments/state_swap/summarize.py, summarize_corrected_prompts.py and summarize_replication.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
