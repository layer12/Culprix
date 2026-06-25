# Culprix
Automatically finds the step that caused a multi-agent LLM failure — not just where it surfaced.

## The Problem
When a system of multiple AI agents produces a wrong answer, the error rarely starts where it shows up. An agent early in the pipeline introduces bad data or a wrong assumption; every agent after it inherits that mistake and builds on it confidently. Existing tools show you a timeline of what happened. They don't tell you what caused what.

Culprix is a causal attribution engine: given a multi-agent conversation trace, it points to the upstream step responsible for the failure.

## Benchmark Results

Evaluated on the [Who&When benchmark](https://huggingface.co/datasets/Kevin355/Who_and_When) (Zhang et al., ICML 2025 Spotlight) — 179 of 184 labeled multi-agent failure traces (5 skipped: 1 API refusal, 4 unparseable judge responses).

| Method | Step Accuracy | Agent Accuracy |
|---|---|---|
| Random baseline | 9.6% | 9.6% |
| Paper's naive ceiling (All-at-Once) | ~14.2% | ~53.5% |
| **Culprix v0 (naive judge)** | **37.4%** | **39.7%** |

Step accuracy is the north-star metric: did the engine name the exact step that introduced the failure? Culprix v0 uses a single unengineered LLM judge call per trace. Phase 2 will add structured trace formatting, oracle/backtracking, and causal-reversibility checks.

## Status
Phase 1 complete — naive baseline measured and documented. Moving to Phase 2 (smarter attribution engine).

## Benchmark Data
Zhang et al., "Which Agent Causes Task Failures and When?" ICML 2025 (Spotlight). arXiv:2505.00212  
Dataset: [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) on HuggingFace.

The dataset is not included in this repo. It is downloaded at runtime via the HuggingFace `datasets` library. Check with the authors before any redistribution or commercial use.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
python explore.py
```

## Reproducing the Baseline
```bash
python run_batch.py --n 184
```

Results are cached to `results_cache.json` after each API call — interrupted runs resume automatically. Summary is written to `latest_summary.json`; the full per-trace breakdown for the complete 184-trace run is saved to `results_naive_allatonce.json`.
