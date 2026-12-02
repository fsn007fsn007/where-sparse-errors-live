# where-sparse-errors-live

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24761837.svg)](https://doi.org/10.5281/zenodo.24761837)

Code for the paper **"Where Sparse Attention Errors Live: Causal Localization of Error Accumulation in Hybrid Language Models"**.

The paper asks where the error of sparse-attention decoding is stored in a hybrid language model (Gated DeltaNet layers plus a few full-attention layers). It decodes with a sparse attention system, restores one memory part at a time from the dense run (recurrent state, generated key-value cache, current attention step) and measures how much of the divergence each restoration removes. This repository contains

* the sparse-attention system used as the instrument, **PinPoint**, made of **PointPref** (exact prefill shortcut), **PinKV** (question-pinned per-query-head block selection and packing) and **PinDec** (decoding on the packed buffer with a periodic refresh and an exact correction for the omitted keys);
* the experiment runners, prompt-set generators and summary scripts for every experiment in the paper;
* aggregated result tables, protocols and CPU tests.

No model weights, raw prompts or per-case generations are included. Prompt sets are rebuilt from the generators and their fixed seeds.

## Hardware and software

| Experiment family | Hardware |
|---|---|
| Qwen3.8-27B experiments (524K and 1M tokens, bf16) | one NVIDIA H200 (141 GB) |
| Small models (Qwen3.5-0.8B-Base, Qwen3-0.6B-Base, Nemotron-H-4B-Base-8K, 4K and 16K tokens) | one NVIDIA RTX 4090 (24 GB) |

The 27B runs keep a dense bf16 cache for about 530K tokens plus the model, so they need a GPU with at least 130 GB free memory; 1M-token runs use a compact dense-only cache and the same GPU. The CPU tests need no GPU.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the versions used for the runs (torch 2.8.0 with CUDA 12.8, Triton 3.4.0, a pinned `transformers` commit, flash-linear-attention 0.4.1, FlashInfer 0.7.3). FlashAttention-3 has to be installed separately for your CUDA / torch combination (a prebuilt wheel or a source build); it is imported as `flash_attn_interface`. `causal-conv1d` is optional.

Models are downloaded from the Hugging Face Hub. If a download needs authentication, export the standard variable before running:

```bash
export HF_TOKEN=...      # read from the environment only; nothing in this repository stores or prints it
```

Useful environment variables (each `experiments/<name>/run.sh` documents the ones it uses):

| Variable | Meaning |
|---|---|
| `PINPOINT_MODEL_DIR` | local directory of the pinned 27B snapshot (default: a folder under `work/models`) |
| `PINPOINT_LCAP` | capacity (rows) of the packed buffer, at least 18432 for 96 blocks per head |
| `LEAN_CAP` | dense cache capacity in tokens |
| `ENGINE_YARN_LEN`, `ENGINE_PREFILL_CHUNK` | YaRN target length and prefill chunk size |
| `PINPOINT_ROOT` | root folder used by the summary scripts to find the run outputs |
| `RULER_SRC` | source tree used to score RULER retrieval answers: a folder that contains `lsa/evaluation/accuracy/grading/` (the RULER answer scorer); only needed when retrieval items are scored |

## Repository layout

```
pinpoint/            library
  prefill/           PointPref (v1, v2, final) and its Triton kernels
  selection/         reference block selectors (PinKV, Quest-style, token level), packed-layout checks
  correction/        exact correction for omitted keys: Triton refresh kernel and decode loops
  decode/            PinKV / PinDec arms, fast refresh path, CUDA-graph arms, harness, sample size
  loops/             swap, accumulation and layer-matched decode loops
  tasks/             prompt generators (list retrieval, RULER) and scoring
  runners/           GPU runners: python -m pinpoint.runners.<name>
  engine/            base inference engine for Qwen3.8-27B: model loading and YaRN/RoPE configuration, chunked exact prefill, dense bf16 cache, static-buffer CUDA-graph decode, packed-buffer step, block-mass selection kernel
experiments/<name>/  per-experiment README, run.sh, prompt generators and summary scripts
docs/protocols/      scientific protocols of each experiment
results/<name>/      aggregated tables and JSON summaries
tests/               CPU tests
```

Note on `pinpoint/engine`: the experiments run on top of a small inference engine (single-pass or chunked exact prefill, one dense bf16 key-value cache per full-attention layer, CUDA-graph decode with a packed per-query-head buffer for PinKV / PinDec, YaRN configuration). It contains only the code paths that the experiment runners execute; decode steps are installed by the arm modules in `pinpoint/decode`, `pinpoint/loops` and `pinpoint/correction`, and a decode mode that no installed step handles raises a `ValueError`.

Note on speed measurements: the release omits an unused per-prefill table build present in the measured runs; timing may differ slightly. No experiment arm (dense, PointPref, PinKV / PinDec, Quest-style, random, no-correction, state swaps) reads the result of that build, so generated tokens and the quality and divergence metrics do not depend on it.

## Rebuilding the prompt sets

Prompts are synthetic multi-value list-retrieval tasks (needles inserted into a book-length haystack with a list of items to retrieve, 524,288 tokens; 1,048,576 for the million-token set) and RULER needle tasks. `experiments/<name>/gen_items.py` builds the set of an experiment from a source text and the model tokenizer; every case has a fixed document id and a seed derived from a hash of (domain tag, root seed, task, document id). The domain tags are stored hex-encoded in the scripts so that rebuilt sets are identical to the ones used in the paper. The generators check, where earlier manifests are supplied, that no prompt overlaps with another set. Each `run.sh` runs the generator as step 1. RULER samples are generated with the upstream RULER repository at a pinned commit (`experiments/million_token/ruler_samples.py`).

## Running an experiment and regenerating its tables

Every experiment folder contains a `README.md` and a `run.sh` with three steps: (1) build prompts, (2) run on the GPU, (3) summarize into Markdown and JSON tables.

```bash
bash experiments/layer_matched_27b/run.sh      # example
```

Runs are resumable per stage and per case. Summaries read the run outputs under `$PINPOINT_ROOT` and write tables next to them; `results/<name>/` holds the tables produced for the paper.

## Mapping: paper table or figure to script

| Paper content | Script (regenerates the table) | Results |
|---|---|---|
| Error accumulation after a window of sparse steps (relative L2 table and curve figure, KL table, 27B at 524K) | `experiments/accumulation/summarize.py`, `experiments/figures/make_fig_accumulation.py` | `results/accumulation/` |
| Four selection rules at equal keys read (state-swap shares per rule) | `experiments/accumulation/summarize.py` (selection-rule stages) | `results/selection_rules/` |
| State restoration: recurrent state, key-value cache, current attention (uncorrected, replication and corrected system, specificity, one-shot repair) | `experiments/state_swap/summarize*.py` | `results/state_swap/` |
| Layer-matched test, factorial, transplants, pre-fixed versus first-divergence sites, window pass (27B) | `experiments/layer_matched_27b/summarize.py` | `results/layer_matched_27b/` |
| Context extension (262K without YaRN, 262K with YaRN, 524K with YaRN) | `experiments/layer_matched_27b/summarize.py` (conditions via `experiments/context_extension/`) | `results/context_extension/` |
| Small models: window curves, hybrid versus Transformer, factorial swap, size-matched control, linearised analysis | `experiments/small_models/analyze*.py`, `experiments/figures/make_figs.py` | `results/small_models/` |
| State-aware block selection check (negative result) | `experiments/small_models/state_aware_selection_check.py` | `results/small_models/` |
| Long answers (1K, 2K, 4K tokens) | `experiments/long_answers/`, `experiments/accumulation/summarize.py` | `results/long_answers/` |
| Quality: 64 paired cases, 32 new frozen cases, prefill exactness, flips | `experiments/quality_estimate/summarize_*.py`, `audit_prefill_exactness.py`, `recount_flips.py` | `results/quality_estimate/` |
| Speed: whole-request time, attribution, 1M tokens | `experiments/quality_estimate/summarize_timing.py`, `experiments/speed/`, `experiments/million_token/summarize.py` | `results/quality_estimate/`, `results/million_token/` |
| Numerical noise and reproducibility (kernel versus eager divergences) | `experiments/million_token/` (trajectory runs), `experiments/quality_estimate/recount_flips.py` | `results/million_token/` |

Protocols (hypotheses, arms, measures, decision rules fixed before running) are in `docs/protocols/`.

## Tests

CPU tests (no GPU needed) live in `tests/`:

```bash
PYTHONPATH=. python tests/test_refresh_arms.py
TRITON_INTERPRET=1 PYTHONPATH=. python tests/test_correction_refresh_interpret.py   # Triton kernel on CPU
```

Two test files (`test_small_models.py`, `test_hybrid_vs_transformer.py`) import `transformers` and need a `transformers` / `huggingface_hub` pair that is compatible with each other.

## Citation

```bibtex
@misc{alasmari2026wheresparseerrors,
  title  = {Where Sparse Attention Errors Live: Causal Localization of Error Accumulation in Hybrid Language Models},
  author = {Alasmari, Fahad},
  year   = {2026},
  note   = {Preprint; arXiv identifier to be added}
}
```

## License

Apache-2.0, see `LICENSE`.

## Citation

Paper (Zenodo preprint): https://doi.org/10.5281/zenodo.24761837

```bibtex
@misc{alasmari2026wheresparse,
  title  = {Where Sparse Attention Errors Live: Causal Localization of Error Accumulation in Hybrid Language Models},
  author = {Alasmari, Fahad},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.24761837},
  url    = {https://doi.org/10.5281/zenodo.24761837}
}
```
