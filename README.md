# Culprix

Automatically finds the step that *caused* a multi-agent LLM failure — not just where it surfaced.

## The Problem

When a system of multiple AI agents produces a wrong answer, the error rarely starts where it shows up. An agent early in the pipeline introduces bad data or a wrong assumption; every agent after it inherits that mistake and builds on it confidently. Existing tools show you a timeline of what happened. They don't tell you what caused what.

Culprix is a causal attribution engine: given a multi-agent conversation trace, it points to the upstream step responsible for the failure.

## Status

v0 — building and validating the baseline attribution engine against the Who\&When benchmark.

## Benchmark Data

This project evaluates against the **Who\&When** dataset:

> Zhang et al., "Which Agent Causes Task Failures and When?" ICML 2025 (Spotlight). arXiv:2505.00212
> Dataset: [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) on HuggingFace.

The dataset is not included in this repo. It is downloaded at runtime via the HuggingFace `datasets` library. Check with the authors before any redistribution or commercial use.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
python explore.py
```
