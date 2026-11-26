# long_answers

Measures: Long forced answers of 1K, 2K and 4K tokens at 524K context: decode and whole-request time, dense FA3 versus PinPoint decoding.

Files:
- tables.md - per-prompt decode and request times, per-step medians, fixed latencies

The tables are regenerated from the per-prompt records by `experiments/accumulation/summarize.py`; the files here are the aggregated outputs only (no generated text, no per-step arrays).
