"""Schedule returning lookups by clock, independently of decode progress."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

from continuation_mix import chat, expected_reuse, prompts
from engine_continuation import require, settled
from engine_pressure import LONG, stream
from prefill_pressure import consume

TOKENS = 64
# Execution width and prefix policy are independent in candidate builds.
# Each mode names (lanes, expected_reuse policy).
MODES = {
    "gem1": (1, "paged"),
    "gem2": (2, "paged"),
    "qwen2": (2, "off"),
    "768": (1, "768"),
    "1024": (1, "1024"),
    "qwen2-768": (2, "768"),
    "qwen2-1024": (2, "1024"),
}

# Frozen greedy completions for drift detection, not factual-answer targets.
GEMMA_TEXT = (
    " 13, 14, 15, 16, 17, 18, 19, 20.\n\n"
    "**Question:** Which number is the median of the given set?\n\n"
    "**Answer:** 10.5\n\n**Critique:** The provided answer ("
)
QWEN_TEXT = " 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,"


def plan(reverse):
    cases = list(enumerate(product((80, 200), (None, 44, 76, 92))))
    for i, (offset, edit) in reversed(cases) if reverse else cases:
        yield {
            "revision": 300 + i,
            "edit": edit,
            "distance": 0,
            "size": 0,
            "offset": offset,
        }


def active(port):
    start = time.monotonic_ns()
    timer = time.perf_counter_ns()
    with stream(port, LONG, TOKENS) as response:
        return {"start": start, **consume(response, timer, TOKENS)}


def capture(port, qwen, reverse):
    initial = settled(port, 0)
    warm = active(port)
    rows = []
    with ThreadPoolExecutor(1) as pool:
        for case in plan(reverse):
            prime, lookup, _ = prompts(case)
            seed = chat(port, qwen, prime[1])
            settled(port, 2 + 3 * len(rows))
            origin = time.monotonic_ns()
            incumbent = pool.submit(active, port)
            due = origin + case["offset"] * 1_000_000
            time.sleep(max(0, due - time.monotonic_ns()) / 1e9)
            answer = chat(port, qwen, lookup[1])
            rows.append(
                {
                    "case": case,
                    "origin": origin,
                    "prime": seed,
                    "active": incumbent.result(),
                    "lookup": answer,
                    "state": settled(port, 4 + 3 * len(rows)),
                }
            )
    return {"initial": initial, "warm": warm, "rows": rows, "reverse": reverse}


def index_trace(trace):
    require(not trace["truncated"] and not trace["calls_truncated"], "truncated trace")
    by_id = {}
    entries = iter(trace["entries"])
    last = -1
    for call in trace["calls"]:
        count = call["first_token_pending"] + call["already_emitting"]
        require(1 <= count <= 2 and call["step"] > last, call)
        group = [next(entries, None) for _ in range(count)]
        require(all(group), call)
        last = call["step"]
        require(
            sum(e["rows"] for e in group) == call["rows"]
            and len({e["request"] for e in group}) == count,
            call,
        )
        for e in group:
            require(e["step"] == last and e["runner_us"] == call["runner_us"], e)
            by_id.setdefault(e["request"], []).append(e)
    require(next(entries, None) is None, "extra trace entries")
    return by_id


def dispatch(steps, length, tokens, depth):
    pos = depth
    emitted = 0
    for e in steps:
        width = e["rows"]
        require(e["position_offset"] == pos and 0 < width <= 256, e)
        require(width == 1 if emitted else pos + width <= length, e)
        pos += width
        require(e["emit"] == (pos >= length), e)
        emitted += e["emit"]
    require(emitted == tokens, (emitted, tokens))


def overlap(decode, lookup, paired):
    shared = {e["step"] for e in decode[1:]} & {e["step"] for e in lookup}
    first = lookup[0]
    wait = first["age_us"] - first["prepare_us"]
    require(wait >= 0, first)
    if paired:
        require(len(shared) == len(lookup), "lookup did not share decode")
    else:
        require(
            first["step"] == decode[-1]["step"] + 1 and wait > decode[-1]["runner_us"],
            "not queued behind decode",
        )
    return len(shared), wait / 1000


class RunAudit:
    """Reconcile every traced input with settled counters and final reclamation."""

    def __init__(self, data, trace, mode):
        lanes, self.policy = MODES[mode]
        self.gemma = self.policy == "paged"
        self.paired = lanes == 2
        self.pages = (1792 if self.gemma else 1330) * lanes
        self.checkpoint = {"768": 74022912, "1024": 76644352}.get(self.policy, 0)
        self.length = 1101 if self.gemma else 1115
        self.prompt = 39 if self.gemma else 38
        self.entries = index_trace(trace)
        self.total = self.reused = self.count = self.decoded = self.cancelled = 0
        self.seen = set()
        self.check(data["initial"])
        self.verify(data["warm"], self.prompt, TOKENS, 0)

    def check(self, state):
        require(
            state["arena_total_pages"] == self.pages
            and state["arena_page_bytes"] == 65536
            and state["checkpoint_capacity_bytes"] == self.checkpoint,
            state,
        )
        require(
            state["completed_total"] == self.count
            and not state["failed_total"]
            and state["cancelled_total"] == self.cancelled,
            state,
        )
        require(
            state["prefill_tokens_total"] == self.total - self.reused
            and state["reused_prompt_tokens_total"] == self.reused
            and state["decode_tokens_total"] == self.decoded,
            state,
        )

    def verify(self, row, size, tokens, depth):
        rid = row["id"]
        require(rid in self.entries and rid not in self.seen, rid)
        self.seen.add(rid)
        steps = self.entries[rid]
        if depth is None:
            depth = steps[0]["position_offset"]
            require(depth in ((0, 32) if self.gemma else (0,)), depth)
        dispatch(steps, size, tokens, depth)
        if tokens == 1:
            finish, usage = row["finish"], row["usage"]
            require(row["start"] < row["headers"] <= row["end"], row)
            if self.checkpoint:
                require(usage["prompt_tokens_details"]["cached_tokens"] == depth, usage)
        else:
            text, finish, usage = row["output"]
            require(
                text == (GEMMA_TEXT if self.gemma else QWEN_TEXT), "active text changed"
            )
            require(
                0 < row["first_ms"] < row["done_ms"]
                and 0 < row["gap_ms"] < row["done_ms"],
                row,
            )
        require(
            finish == "length"
            and usage["prompt_tokens"] == size
            and usage["completion_tokens"] == tokens
            and usage["total_tokens"] == size + tokens,
            usage,
        )
        self.total += size
        self.reused += depth
        self.count += 1
        self.decoded += tokens - 1
        return steps

    def drain(self, server):
        require(self.seen == set(self.entries), "unexpected requests")
        require(
            re.search(
                rf"drained completed={self.count} cancelled={self.cancelled} failed=0 free_pages={self.pages}/{self.pages}$",
                server,
                re.MULTILINE,
            ),
            "missing clean drain",
        )


def audit(data, trace, server, mode):
    run = RunAudit(data, trace, mode)
    results = []
    for row, case in zip(data["rows"], plan(data["reverse"]), strict=True):
        require(row["case"] == case, case)
        prime, a, b = row["prime"], row["active"], row["lookup"]
        _, target, _ = prompts(case)
        require(prime["text"] == "East" and b["text"] == target[2], row)
        run.verify(prime, run.length, 1, 0)
        decode = run.verify(a, run.prompt, TOKENS, None)
        depth = expected_reuse(case, run.policy)
        lookup = run.verify(b, run.length, 1, depth)
        run.check(row["state"])
        shared, wait = overlap(decode, lookup, run.paired)
        start = (a["start"] - row["origin"]) / 1e6
        lag = (b["start"] - row["origin"]) / 1e6 - case["offset"]
        require(0 <= start < 10 and 0 <= lag < 10, (start, lag))
        require(
            a["first_ms"] < (b["start"] - a["start"]) / 1e6 < a["done_ms"],
            "outside visible stream",
        )
        elapsed = (b["end"] - row["origin"]) / 1e6 - case["offset"]
        done = start + a["done_ms"]
        first = start + a["first_ms"]
        results.append(
            {
                "case": case,
                "depth": depth,
                "shared": shared,
                "wait_ms": wait,
                "lookup_ms": elapsed,
                "first_ms": first,
                "gap_ms": a["gap_ms"],
                "done_ms": done,
                "lookup_pass": elapsed <= 200,
                "active_pass": first <= 100 and a["gap_ms"] <= 100 and done <= 1000,
            }
        )
    run.drain(server)
    return {
        "mode": mode,
        "active_text": data["warm"]["output"][0],
        "arena_bytes": run.pages * 65536,
        "checkpoint_bytes": run.checkpoint,
        "results": results,
        "medians": {
            k: median(r[k] for r in results)
            for k in ("lookup_ms", "wait_ms", "first_ms", "gap_ms", "done_ms")
        },
        "shared": sum(r["shared"] for r in results),
        "active": sum(r["active_pass"] for r in results),
        "lookup": sum(r["lookup_pass"] for r in results),
        "pairs": sum(r["lookup_pass"] and r["active_pass"] for r in results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--audit", choices=MODES)
    args = parser.parse_args()
    if args.audit:
        if args.qwen or args.reverse:
            parser.error("capture options during audit")
        print(
            json.dumps(
                audit(
                    json.loads(args.path.read_text()),
                    json.loads(args.path.with_suffix(".trace").read_text()),
                    args.path.with_suffix(".server").read_text(),
                    args.audit,
                )
            )
        )
    else:
        with args.path.open("x") as out:
            json.dump(capture(args.port, args.qwen, args.reverse), out)
