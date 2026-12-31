"""Serial and overlapping single-turn chat. Run once per fresh isolated server."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from threading import Event
from time import monotonic

from qwen4_chat_compare import cases, stream_chat


def source(revision, target, changed=False, *, edit_at=76, size=96):
    # Only the revision, query suffix or one dictionary entry changes.
    lines = [f"# Revision {revision}", "REGIONS = {"]
    for i in range(size):
        value = ("North", "South", "East", "West")[i % 4]
        if changed and i == edit_at:
            value = "South"
        lines.append(f'    "worker_{i:02}": "{value}",')
    return "\n".join(lines) + (
        f'\n}}\nWhat is REGIONS["worker_{target:02}"]? Reply with the value only, '
        "without quotes or punctuation."
    )


def measure(name, prompt, port, limit, origin, on_first=None):
    sent = monotonic()
    row = stream_chat(name, prompt, port, limit, on_first=on_first)
    row["sent_ms"] = (sent - origin) * 1000
    audit(row)
    return row


def audit(row):
    name = row["name"]
    usage = row["usage"]
    if name in ("generate", "active"):
        prompt, limit = 42, 256
        expected = ", ".join(map(str, range(1, 67))) + ", 6"
    else:
        prompt, limit = 1115, 1
        expected = {
            "fresh": "East",
            "repeat": "East",
            "suffix": "North",
            "edit": "South",
            "peer": "East",
        }[name]
    assert "".join(row["pieces"]) == expected, row
    assert usage["prompt_tokens"] == prompt
    assert usage["completion_tokens"] == limit and row["finish"] == "length", row
    assert usage["total_tokens"] == usage["prompt_tokens"] + limit
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    assert cached is None or 0 <= cached <= usage["prompt_tokens"]
    row["cached_tokens"] = cached
    row["max_text_gap_ms"] = max(
        (b - a for a, b in pairwise(row["arrivals_ms"])), default=0
    )
    if limit > 1:
        assert row["pieces"][0] == "1"
        row["decode_tps"] = (limit - 1) * 1000 / (row["elapsed_ms"] - row["ttft_ms"])


def workload(port, revision):
    origin = monotonic()
    count = next(cases())[1]
    yield measure("generate", count, port, 256, origin)
    for name, target, changed in [
        ("fresh", 74, False),
        ("repeat", 74, False),
        ("suffix", 76, False),
        ("edit", 76, True),
    ]:
        yield measure(name, source(revision, target, changed), port, 1, origin)

    yield from overlap(port, source(revision + 100, 74), origin)


def overlap(port, prompt, origin):
    # Release the lookup only once visible generation has begun.
    count = next(cases())[1]
    first = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(measure, "active", count, port, 256, origin, first.set)
        if not first.wait(10):
            future.result()
            raise TimeoutError("no first text within 10 seconds")
        lookup = measure("peer", prompt, port, 1, origin)
        active = future.result()
    offset = lookup["sent_ms"] - active["sent_ms"]
    assert active["ttft_ms"] <= offset < active["arrivals_ms"][-1]
    yield active
    yield lookup


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enforce workload checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    for i in range(4):
        for result in workload(args.port, 200 + i):
            print(json.dumps({"round": i, **result}), flush=True)
