"""
scorer.py

Scores judge predictions against the Who&When ground-truth labels.

Three metrics:
- step_accuracy: did the predicted step number exactly match mistake_step?
- agent_accuracy: did the agent who produced the predicted step match mistake_agent?
- random_baseline: the average of 1/N (N = number of steps in that trace),
  i.e. what you'd score by guessing uniformly at random on each trace.

Design choice: random_baseline is computed per-trace and averaged, NOT a
flat constant, because traces have different lengths (different N).
A trace with 5 steps has a 20% random shot; a trace with 30 steps has ~3%.
Averaging the per-trace random odds gives an honest baseline for your
specific batch, not a number borrowed from the paper's batch.
"""


def score_one(trace, predicted_step):
    """
    Score a single trace's prediction.

    trace: a row from the Who&When dataframe (has 'history', 'mistake_step',
           'mistake_agent')
    predicted_step: int or None (None if the judge call failed/unparseable)
    """
    history = trace["history"]
    n_steps = len(history)
    mistake_step = int(trace["mistake_step"])
    mistake_agent = trace["mistake_agent"]

    step_correct = (predicted_step is not None) and (predicted_step == mistake_step)

    # Map the predicted step number back to which agent produced it,
    # so we can score agent-level accuracy even when step-level is wrong.
    predicted_agent = None
    if predicted_step is not None and 0 <= predicted_step < n_steps:
        predicted_agent = history[predicted_step].get("name")

    agent_correct = (predicted_agent is not None) and (predicted_agent == mistake_agent)

    random_baseline = 1 / n_steps if n_steps > 0 else 0

    return {
        "step_correct": step_correct,
        "agent_correct": agent_correct,
        "random_baseline": random_baseline,
        "predicted_step": predicted_step,
        "mistake_step": mistake_step,
        "predicted_agent": predicted_agent,
        "mistake_agent": mistake_agent,
    }


def score_batch(results):
    """
    results: list of dicts, each shaped like
        {"trace": trace_dict, "predicted_step": int_or_None}
    """
    per_trace = []
    for r in results:
        scored = score_one(r["trace"], r["predicted_step"])
        per_trace.append(scored)

    n = len(per_trace)
    if n == 0:
        return {"error": "no results to score"}

    step_accuracy = sum(t["step_correct"] for t in per_trace) / n
    agent_accuracy = sum(t["agent_correct"] for t in per_trace) / n
    random_baseline = sum(t["random_baseline"] for t in per_trace) / n

    return {
        "n_traces": n,
        "step_accuracy": round(step_accuracy, 4),
        "agent_accuracy": round(agent_accuracy, 4),
        "random_baseline": round(random_baseline, 4),
        "per_trace": per_trace,
    }


def print_summary(summary):
    """Pretty-print a score_batch summary to the terminal."""
    if "error" in summary:
        print(f"\n=== Error: {summary['error']} ===")
        return
    print(f"\n=== Results (n={summary['n_traces']}) ===")
    print(f"Step accuracy:      {summary['step_accuracy']:.1%}")
    print(f"Agent accuracy:     {summary['agent_accuracy']:.1%}")
    print(f"Random baseline:    {summary['random_baseline']:.1%}")
    print(f"(Paper's published ceiling for naive methods: ~14.2% step / ~53.5% agent)\n")


if __name__ == "__main__":
    fake_trace = {
        "history": [
            {"role": "Planner", "content": "..."},
            {"role": "Researcher", "content": "..."},
            {"role": "Verifier", "content": "..."},
        ],
        "mistake_step": "1",
        "mistake_agent": "Researcher",
    }
    fake_results = [
        {"trace": fake_trace, "predicted_step": 1},
        {"trace": fake_trace, "predicted_step": 2},
    ]
    summary = score_batch(fake_results)
    print_summary(summary)
