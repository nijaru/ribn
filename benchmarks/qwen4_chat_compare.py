"""Matched Qwen4 chat streams. Run once per fresh, isolated server."""

import argparse
import json
from time import monotonic

from qwen4_chat import chat
from qwen4_endpoint import natural_cases


def cases():
    yield "count", "Count from 1 to 100, separated by commas. Output only the numbers."
    for case in natural_cases():
        yield (
            case["name"],
            case["text"] + "\n\nGive only the missing word, without punctuation.",
        )


# The one-token controls measure first text, not complete answers.
EXPECTED = {
    "count": (42, 64, ", ".join(map(str, range(1, 19))) + ", 1"),
    "equipment": (92, 1, "Green"),
    "workshop": (141, 1, "g"),
    "delivery": (225, 1, "Friday"),
}


def audit(row):
    prompt, completion, text = EXPECTED[row["name"]]
    usage = row["usage"]
    assert (
        usage["prompt_tokens"],
        usage["completion_tokens"],
        usage["total_tokens"],
    ) == (prompt, completion, prompt + completion), usage
    assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0, usage
    assert usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0) == 0, (
        usage
    )
    assert row["finish"] == "length" and "".join(row["pieces"]) == text, row
    # SSE events may coalesce tokens. Anchor the first event to one known token.
    assert row["pieces"][0] == ("1" if completion > 1 else text), row
    assert 0 < row["ttft_ms"] < row["elapsed_ms"], row
    if completion > 1:
        return 1000 * (completion - 1) / (row["elapsed_ms"] - row["ttft_ms"])
    return None


def stream_chat(name, prompt, port, limit, *, on_first=None):
    pieces, arrivals = [], []
    usage = finish = None
    start = monotonic()
    with chat(
        port=port,
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="off",
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            now = monotonic()
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                delta = choice["delta"]
                assert not delta.get("reasoning_content")
                if delta.get("content"):
                    arrivals.append((now - start) * 1000)
                    pieces.append(delta["content"])
                    if len(pieces) == 1 and on_first is not None:
                        on_first()
                finish = choice.get("finish_reason") or finish
        else:
            raise AssertionError("stream ended without [DONE]")
    end = monotonic()
    assert arrivals and usage and finish, (arrivals, usage, finish)
    return {
        "name": name,
        "pieces": pieces,
        "usage": usage,
        "finish": finish,
        "ttft_ms": arrivals[0],
        "arrivals_ms": arrivals,
        "elapsed_ms": (end - start) * 1000,
    }


def trial(name, prompt, port):
    row = stream_chat(name, prompt, port, EXPECTED[name][1])
    row["decode_tps"] = audit(row)
    return row


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enforce the comparison checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    for round_index in range(6):
        for name, prompt in cases():
            print(
                json.dumps({"round": round_index, **trial(name, prompt, args.port)}),
                flush=True,
            )
