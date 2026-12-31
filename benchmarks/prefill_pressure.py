"""Compare step budgets with an uncached incumbent and a short arriving peer."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

from engine_pressure import LONG, PROMPT, events, metrics, stream

TOKENS = 12
ROLES = ("incumbent", "peer")


def consume(response, start, tokens=TOKENS):
    visible = []
    text = []
    terminal = None
    rid = None
    for event in events(response):
        choice = event["choices"][0]
        if rid is None:
            rid = event["id"]
        if terminal or rid != event["id"]:
            raise ValueError(event)
        if choice["text"]:
            visible.append(time.perf_counter_ns())
            text.append(choice["text"])
        if choice["finish_reason"] is not None:
            terminal = event
    if (
        len(visible) < 2
        or not terminal
        or terminal["usage"]["completion_tokens"] != tokens
    ):
        raise ValueError((text, terminal))
    return {
        "id": int(rid.removeprefix("cmpl-")),
        "first_ms": (visible[0] - start) / 1e6,
        "gap_ms": max(b - a for a, b in pairwise(visible)) / 1e6,
        "done_ms": (time.perf_counter_ns() - start) / 1e6,
        "output": [
            "".join(text),
            terminal["choices"][0]["finish_reason"],
            terminal["usage"],
        ],
    }


def peer(port):
    time.sleep(0.001)
    start = time.perf_counter_ns()
    with stream(port, PROMPT, TOKENS) as response:
        return consume(response, start)


def length_offset(i):
    return (i + 3 * (i // 10)) % 10


def prompts(boundary):
    if not boundary:
        return [(digit, digit + (LONG * 5)[1:]) for digit in "0123456789"]
    # Distinct two-digit prefixes avoid cache hits. Rotate lengths across blocks.
    return [
        (f"{i:02}", f"{i:02}" + "0" * length_offset(i) + (LONG * 5)[8:])
        for i in range(40)
    ]


def capture(port, boundary):
    before = metrics(port)
    if (
        before["requests_total"]
        or before["admission_in_use"]
        or before["admission_limit"] != 2
    ):
        raise ValueError("requires a fresh two-permit server")
    with ThreadPoolExecutor(max_workers=1) as worker:
        for digit, prompt in prompts(boundary):
            start = time.perf_counter_ns()
            with stream(port, prompt, TOKENS) as response:
                other = worker.submit(peer, port)
                incumbent = consume(response, start)
                short = other.result(timeout=15)
            elapsed = (time.perf_counter_ns() - start) / 1e9
            state = metrics(port)
            if (
                state["admission_in_use"]
                or state["completed_total"] != 2 * (int(digit) + 1)
                or state["requests_total"] != state["completed_total"]
            ):
                raise ValueError(state)
            yield {
                "digit": digit,
                "incumbent": incumbent,
                "peer": short,
                "tokens_s": 2 * TOKENS / elapsed,
            }


def arrival(incumbent, peer_entries, calls, indices):
    first = incumbent[0]
    short = peer_entries[0]
    start = indices[first["step"]]
    end = indices[short["step"]]
    if start >= end:
        raise ValueError("peer did not follow incumbent")
    # From initial runner entry up to (but excluding) the peer's first call.
    span = sum(c["runner_us"] for c in calls[start:end]) + sum(
        c["gap_us"] for c in calls[start + 1 : end + 1]
    )
    wait = short["age_us"] - short["prepare_us"]
    offset = span - wait
    if not 0 < offset < first["runner_us"]:
        raise ValueError(("peer missed initial prefill", offset, first, short))
    emitted = next(e for e in peer_entries if e["emit"])
    return {
        "wait_ms": wait / 1000,
        "peer_to_emit_ms": (emitted["age_us"] + emitted["runner_us"] - short["age_us"])
        / 1000,
        "chunks": 1 + sum(not e["emit"] for e in incumbent),
        "peer_chunks": 1 + sum(not e["emit"] for e in peer_entries),
    }


def verify_boundary(row, incumbent, indices):
    lengths = tuple(row[role]["output"][2]["prompt_tokens"] for role in ROLES)
    if lengths != (185 + length_offset(int(row["digit"])), 6):
        raise ValueError(("unexpected Gemma prompt lengths", lengths))
    start = indices[incumbent[0]["step"]]
    for offset, entry in enumerate(incumbent):
        if indices[entry["step"]] != start + offset or not entry["rows"]:
            raise ValueError("incumbent skipped a call")


def audit(rows, trace, width, boundary=False):
    if (
        trace["truncated"]
        or trace["calls_truncated"]
        or [r["digit"] for r in rows] != [digit for digit, _ in prompts(boundary)]
    ):
        raise ValueError("incomplete capture")
    calls = trace["calls"]
    indices = {c["step"]: i for i, c in enumerate(calls)}
    if len(indices) != len(calls) or any(not 0 < c["rows"] <= width for c in calls):
        raise ValueError("step budget exceeded")
    by_id = {}
    for e in trace["entries"]:
        by_id.setdefault(e["request"], []).append(e)
    ids = [r[role]["id"] for r in rows for role in ROLES]
    if len(set(ids)) != len(ids) or set(ids) != by_id.keys():
        raise ValueError("trace requests differ")
    for row in rows:
        for role in ROLES:
            entries = by_id[row[role]["id"]]
            usage = row[role]["output"][2]
            # The last sampled token is never fed back to the runner.
            if (
                entries[0]["position_offset"]
                or sum(e["emit"] for e in entries) != TOKENS
                or usage["completion_tokens"] != TOKENS
                or sum(e["rows"] for e in entries)
                != usage["prompt_tokens"] + TOKENS - 1
            ):
                raise ValueError("cached or incomplete request")
        if boundary:
            verify_boundary(row, by_id[row["incumbent"]["id"]], indices)
        row.update(
            arrival(
                by_id[row["incumbent"]["id"]], by_id[row["peer"]["id"]], calls, indices
            )
        )
    return rows


def compare(rows, reference):
    if [r["digit"] for r in rows] != [r["digit"] for r in reference]:
        raise ValueError("unmatched prompt schedule")
    differences = [
        (r["digit"], role)
        for r, ref in zip(rows, reference, strict=True)
        for role in ROLES
        if r[role]["output"] != ref[role]["output"]
    ]
    if differences:
        raise ValueError(("output mismatch", differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--trace", type=Path)
    parser.add_argument(
        "--width", type=int, help="combined step budget for trace audit"
    )
    parser.add_argument(
        "--reference", type=Path, help="audited JSON array for the stock budget"
    )
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="rotate 40 distinct Gemma prompts around the two-stream fit boundary",
    )
    args = parser.parse_args()
    if args.reference and not args.trace:
        parser.error("--reference requires --trace")
    if args.trace:
        if not args.width or args.width < 1:
            parser.error("--trace requires a positive --width")
        rows = [json.loads(line) for line in args.results.read_text().splitlines()]
        audit(rows, json.loads(args.trace.read_text()), args.width, args.boundary)
        if args.reference:
            compare(rows, json.loads(args.reference.read_text()))
        print(json.dumps(rows))
    else:
        with args.results.open("x") as out:
            for row in capture(args.port, args.boundary):
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
