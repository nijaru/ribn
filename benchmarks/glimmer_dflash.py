"""Measure same-GGUF llama.cpp draft acceptance; never emit response text."""

import argparse
import json
import time
from contextlib import closing
from http.client import HTTPConnection

from glimmer_serving import TASK

TASKS = {
    "count": TASK,
    "code": "Implement a Rust iterator that traverses a binary tree in preorder without recursion. Provide code and a short explanation.",
    "chat": "I have a balcony, a few pots, and an hour each week. How could I grow herbs for cooking? Give a concrete plan.",
    "retrieve": "Read these records. "
    + " ".join(f"Invoice {j} totals {j * 37 + 19} dollars." for j in range(56))
    + " List all invoice numbers above 1200 dollars with their corresponding totals, in descending order.",
}


def measure(port, task, proposals):
    payload = json.dumps(
        {
            "model": "glimmer",
            "messages": [{"role": "user", "content": TASKS[task]}],
            "temperature": 0,
            "max_tokens": 129,
            "cache_prompt": False,
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "current_date": "2026-12-26",
            },
        }
    )
    with closing(HTTPConnection("127.0.0.1", port, timeout=45)) as conn:
        start = time.perf_counter()
        conn.request(
            "POST",
            "/v1/chat/completions",
            payload,
            {"Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            result = json.loads(response.read())
            elapsed = (time.perf_counter() - start) * 1000
    t = result["timings"]
    usage = result["usage"]
    (choice,) = result["choices"]
    if (
        t["cache_n"] != 0
        or t["prompt_n"] != usage["prompt_tokens"]
        or t["predicted_n"] != 129
        or usage["completion_tokens"] != 129
        or choice["finish_reason"] != "length"
    ):
        raise ValueError("unexpected reuse, prompt length or termination")
    drafted = t.get("draft_n", 0)
    accepted = t.get("draft_n_accepted", 0)
    if bool(drafted) != bool(proposals) or not 0 <= accepted <= min(drafted, 128):
        raise ValueError("unexpected speculative mode or acceptance counts")
    return {
        "task": task,
        "prompt": t["prompt_n"],
        "proposals": proposals,
        "drafted": drafted,
        "accepted": accepted,
        "predicted_ms": t["predicted_ms"],
        "ms": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--proposals",
        type=int,
        choices=range(16),
        required=True,
        help="Server's configured maximum (0 for no draft); not sent to the server.",
    )
    args = parser.parse_args()
    measure(args.port, "count", args.proposals)
    for task in TASKS:
        print(json.dumps(measure(args.port, task, args.proposals)), flush=True)


if __name__ == "__main__":
    main()
