import os
import re

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()


def judge_all_at_once(trace):
    question = trace["question"]
    history = trace["history"]
    ground_truth = trace["ground_truth"]

    steps = "\n".join(
        f"Step {i}: [{step['role']}]: {step['content']}"
        for i, step in enumerate(history)
    )

    prompt = (
        f"Question: {question}\n\n"
        f"The correct answer to this question is: {ground_truth}\n\n"
        f"{steps}\n\n"
        "Given this conversation, which step number first introduced the error "
        "that caused the wrong final answer? Respond with ONLY the step number, nothing else."
    )

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=64,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )

    if not response.content:
        raise ValueError(f"Empty response content (stop_reason={response.stop_reason!r})")

    text = response.content[0].text.strip()
    match = re.search(r"\d+", text)
    if not match:
        raise ValueError(f"Could not parse step number from response: {text!r}")

    return int(match.group())