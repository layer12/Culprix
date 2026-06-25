"""
run_batch.py

Runs the naive judge over a batch of traces, caching every raw response
to disk so you never accidentally re-pay for the same API call twice.

Usage:
    python run_batch.py --n 10          # sanity check on first 10 traces
    python run_batch.py --n 184         # full run, once you trust it

Cache file: results_cache.json
    Keyed by trace index. If a trace is already in the cache, this script
    skips calling the API for it again and reuses the cached prediction.
    Delete the cache file (or a specific key) if you change the judge
    prompt and want fresh predictions.
"""

import argparse
import json
import os

import pandas as pd
from huggingface_hub import hf_hub_download

from judge import judge_all_at_once
from scorer import score_batch, print_summary

CACHE_PATH = "results_cache.json"


def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def save_full_results(summary, n):
    if n >= 180:
        path = "results_naive_allatonce.json"
    else:
        path = "debug_results.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Full results written to {path}")


def load_traces(n):
    """
    Load the first n traces from the Who&When parquet files, downloading
    via hf_hub_download (same pattern as test_judge.py) so this works
    regardless of machine or local cache location.
    """
    algo_path = hf_hub_download(
        repo_id="Kevin355/Who_and_When",
        filename="Algorithm-Generated.parquet",
        repo_type="dataset",
    )
    hand_path = hf_hub_download(
        repo_id="Kevin355/Who_and_When",
        filename="Hand-Crafted.parquet",
        repo_type="dataset",
    )
    algo_df = pd.read_parquet(algo_path)
    hand_df = pd.read_parquet(hand_path)
    combined = pd.concat([algo_df, hand_df], ignore_index=True)
    records = combined.head(n).to_dict("records")
    for r in records:
        if not isinstance(r["history"], list):
            r["history"] = list(r["history"])
    return records


def run_batch(n):
    cache = load_cache()
    traces = load_traces(n)

    results = []
    n_skipped = 0

    for i, trace in enumerate(traces):
        key = str(i)

        if key in cache:
            predicted_step = cache[key]["predicted_step"]
        else:
            try:
                predicted_step = judge_all_at_once(trace)
                cache[key] = {
                    "predicted_step": predicted_step,
                    "mistake_step": trace["mistake_step"],
                    "mistake_agent": trace["mistake_agent"],
                }
                save_cache(cache)  # save after every call, not just at the end
            except Exception as e:
                print(f"Trace {i} failed: {e}")
                n_skipped += 1
                continue

        results.append({"trace": trace, "predicted_step": predicted_step})

    if n_skipped:
        print(f"\n{n_skipped} trace(s) failed and were skipped (not scored).")

    summary = score_batch(results)
    print_summary(summary)

    with open("latest_summary.json", "w") as f:
        json.dump(
            {k: v for k, v in summary.items() if k != "per_trace"},
            f,
            indent=2,
        )

    save_full_results(summary, n)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="Number of traces to run")
    args = parser.parse_args()

    run_batch(args.n)
