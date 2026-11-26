# million_token

Measures: Whole-request comparison of dense FA3 and corrected PinDec on 12 prompts at 1M tokens, margins at the first Triton versus eager divergence, an fp64 slice reference, and 524K timing.

Files:
- tables.md - per-prompt table and checks
- final_1m_numbers.json - per-prompt numbers and bootstrap CIs

The tables are regenerated from the per-prompt records by `experiments/million_token/summarize.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
