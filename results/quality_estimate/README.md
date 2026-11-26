# quality_estimate

Measures: Item F1 on a frozen 32-case estimation set and on the 64-case comparison (dense FA3, uncorrected and corrected PinDec), timing at 524K, the prefill exactness audit and flip-token roles.

Files:
- frozen_32_cases.md - the 32-case estimation set
- quality_summary.json, quality_524k_paired.csv - paired item F1 per case and arm, contrasts with bootstrap CIs
- timing_summary.json, timing_524k.csv - prefill, decode and whole-request time; prefill_exactness_audit_summary.json, flip_token_roles_summary.json - audit counts

The tables are regenerated from the per-prompt records by `experiments/quality_estimate/summarize_quality.py, summarize_timing.py, audit_prefill_exactness.py and recount_flips.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
