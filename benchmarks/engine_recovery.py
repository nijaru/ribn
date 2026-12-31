"""Open-loop overload and recovery on a dedicated two-lane CUDA server."""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from math import ceil
from pathlib import Path
from threading import Event

from endpoint_arrivals import replay, verify
from endpoint_config import require
from endpoint_overload import capture, classify
from engine_pressure import LONG, PROBES, PROMPT, metrics, request

PHASES = [
    ("warm", 1, 5),
    ("base", 5, 5),
    ("load", 8, 40),
    ("transition", 1, 5),
    ("recovery", 5, 5),
]
PHASE_INDEX = {name: i for i, (name, _, _) in enumerate(PHASES)}
CLIENTS = 16
PAYLOAD = {
    "model": "pressure",
    "prompt": PROMPT,
    "temperature": 0,
    "max_tokens": 12,
    "stream": True,
    "stream_options": {"include_usage": True},
}
DEADLINES_MS = {8: 300, 16: 450}


def schedule(swap=False, jitter_seed=None):
    rng = random.Random(jitter_seed) if jitter_seed is not None else None
    offsets = {}
    start = 0
    for name, seconds, rate in PHASES:
        for i in range(seconds * rate):
            index = i
            offset = start + i * 1000 // rate
            if name == "load":
                if swap:
                    index = i ^ 1
                if rng is not None:
                    offset += int(rng.random() * (1000 // rate))
            offsets[f"{name}:{index}"] = offset
        start += seconds * 1000
    return offsets


def payload(key, mixed):
    if not mixed:
        return PAYLOAD
    phase, index = key.split(":")
    i = int(index)
    # Balanced four-offer blocks, alternating order to vary arrival phase.
    if i % 8 in (1, 2, 4, 7):
        prefix = f"{PHASE_INDEX[phase]}{i:03}"
        return {**PAYLOAD, "prompt": prefix + (LONG * 3)[4:], "max_tokens": 16}
    return {**PAYLOAD, "max_tokens": 8}


def probe(port, stop):
    samples = []
    while not stop.is_set():
        for path in PROBES:
            start = time.perf_counter_ns()
            with request(port, path) as response:
                response.read()
            samples.append([path, start, time.perf_counter_ns()])
        stop.wait(0.2)
    return samples


def run(port, permits, mixed, offsets):
    state = metrics(port)
    require(
        state["admission_limit"] == permits
        and not state["requests_total"]
        and not state["admission_in_use"],
        "requires fresh server with requested permit count",
    )
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        probes = pool.submit(probe, port, stop)
        try:
            ledger = replay(
                offsets, CLIENTS, lambda key: capture(port, key, payload(key, mixed))
            )
        finally:
            stop.set()
    return {"ledger": ledger, "probes": probes.result(), "metrics": metrics(port)}


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def check_probes(samples, origin):
    end = origin + sum(seconds for _, seconds, _ in PHASES) * 10**9
    for path in PROBES:
        stamps = [a for p, a, _ in samples if p == path and origin <= a <= end]
        require(
            all(0 <= b - a <= 500_000_000 for a, b in pairwise([origin, *stamps, end])),
            "probe coverage gap",
        )
    require(all(0 <= b - a <= 250_000_000 for _, a, b in samples), "slow probe")
    return max(b - a for _, a, b in samples) / 1e6


def summarize_phases(rows, timing, rejected, offsets, mixed=False):
    # Latency belongs to the scheduled cohort; count throughput at [DONE],
    # including spillover from the preceding cohort.
    receipts = [
        (
            offsets[r["id"]] * 1_000_000 + r["done_receipt_ns"],
            payload(r["id"], mixed)["max_tokens"],
        )
        for r in rows
        if r["outcome"] == "complete"
    ]
    phases = {}
    timing_fields = (
        ("prepare_ms", "wait_ms", "runner_ms", "outside_ms") if timing else ()
    )
    start = 0
    for name, seconds, _ in PHASES:
        end = start + seconds * 10**9
        offers = [r for r in rows if r["id"].startswith(name + ":")]
        done = [r for r in offers if r["outcome"] == "complete"]
        require(
            done
            and len(done) + sum(r["id"] in rejected for r in offers) == len(offers),
            f"{name}: client refused or failed",
        )
        phases[name] = {
            "complete": len(done),
            "rejected": len(offers) - len(done),
            "tokens_s": sum(n for t, n in receipts if start <= t < end) / seconds,
            "first_ms": p95([r["first_content_ns"] / 1e6 for r in done]),
            "done_ms": p95([r["done_receipt_ns"] / 1e6 for r in done]),
            **{k: p95([timing[r["id"]][k] for r in done]) for k in timing_fields},
        }
        start = end
    return phases


def on_time(row, tokens):
    return (
        row["outcome"] == "complete"
        and row["first_content_ns"] <= 150_000_000
        and row["done_receipt_ns"] <= DEADLINES_MS[tokens] * 1_000_000
    )


def class_summary(group):
    # Consecutive offers within this class, irrespective of the other class.
    longest = current = 0
    for done, _ in group:
        current = 0 if done else current + 1
        longest = max(longest, current)
    return {
        "offered": len(group),
        "complete": sum(done for done, _ in group),
        "on_time": sum(ok for _, ok in group),
        "max_consecutive_rejections": longest,
    }


def score_mixed(rows, offsets):
    load = {n: [] for n in DEADLINES_MS}
    post = []
    for row in rows:
        key = row["id"]
        tokens = payload(key, True)["max_tokens"]
        passed = on_time(row, tokens)
        if key.startswith("load:"):
            load[tokens].append((row["outcome"] == "complete", passed))
        if key.startswith(("transition:", "recovery:")):
            post.append((offsets[key], passed))
    # First scheduled offer after the last post-load rejection or deadline miss.
    last = max((i for i, (_, ok) in enumerate(post) if not ok), default=-1)
    classes = {n: class_summary(group) for n, group in load.items()}
    return {
        "worst_class_share": min(c["on_time"] / c["offered"] for c in classes.values()),
        "on_time_hz": sum(c["on_time"] for c in classes.values())
        / PHASES[PHASE_INDEX["load"]][1],
        "stable_ms": post[last + 1][0] - post[0][0] if last + 1 < len(post) else None,
        "classes": classes,
    }


def check_entry_histograms(metrics, entries):
    """Compare the final live scrape with one sample per first trace entry."""
    first = [steps[0] for steps in entries.values()]
    expected = {
        "preparation_seconds": [e["prepare_us"] for e in first],
        "first_runner_wait_seconds": [e["age_us"] - e["prepare_us"] for e in first],
    }
    bounds = None
    for name, values in expected.items():
        prefix = name + '_bucket{le="'
        buckets = {
            key.removeprefix(prefix).removesuffix('"}'): count
            for key, count in metrics.items()
            if key.startswith(prefix)
        }
        require(
            metrics[name + "_count"] == buckets.pop("+Inf") == len(values),
            "entry count differs",
        )
        require(round(metrics[name + "_sum"] * 1e6) == sum(values), "entry sum differs")
        require(
            buckets and (bounds is None or buckets.keys() == bounds),
            "entry bounds differ",
        )
        bounds = buckets.keys()
        for bound, count in buckets.items():
            limit = round(float(bound) * 1e6)
            require(
                count == sum(v <= limit for v in values),
                f"{name} bucket {bound} differs",
            )


def audit(data, trace, offsets, permits=4, mixed=False):
    ledger = data["ledger"]
    require(
        ledger["max_inflight"] == CLIENTS and ledger["max_queued"] == 0,
        "wrong client bounds",
    )
    entries = {}
    if trace is not None:
        require(
            not trace["truncated"] and not trace["calls_truncated"], "truncated trace"
        )
        for e in trace["entries"]:
            entries.setdefault(e["request"], []).append(e)
    seen = set()
    timing = {}
    gaps = []
    rejected = {}
    signatures = set()

    def parse(raw):
        expected = payload(raw["id"], mixed)
        require(raw["payload"] == expected, "unexpected request")
        cap = expected["max_tokens"]
        policy = {
            "model": {"id": expected["model"]},
            "workload": {"output_tokens_mean": cap},
        }
        reply = classify(raw, policy, {})
        if reply["outcome"] == "rejected":
            require(
                "request slots exhausted" in reply["error"]["message"],
                "unexpected rejection",
            )
            rejected[raw["id"]] = reply["headers_ns"] / 1e6
            return None
        require(reply["outcome"] == "complete", str(reply))
        require(
            reply["signature"]["usage"]["completion_tokens"] == cap, "short generation"
        )
        signatures.add(reply["signature"]["text"])
        first = json.loads(raw["responses"][0]["packets"][0]["value"])
        require(first["choices"][0]["text"], "first token not visible")
        rid = int(first["id"].removeprefix("cmpl-"))
        require(rid not in seen, "duplicate request")
        seen.add(rid)
        gaps.extend(reply["inter_content_ns"])
        if trace is None:
            return reply["clock_ns"]
        require(rid in entries, "unmatched request")
        steps = entries[rid]
        require(len(steps) == cap and all(e["emit"] for e in steps), "incomplete steps")
        if mixed:
            require(not steps[0]["position_offset"], "unexpected prefix hit")
        e = steps[0]
        wait = e["age_us"] - e["prepare_us"]
        outside = (
            reply["clock_ns"]["first_content"] / 1000 - e["age_us"] - e["runner_us"]
        )
        require(min(wait, outside) >= 0, "invalid trace clocks")
        timing[raw["id"]] = {
            "prepare_ms": e["prepare_us"] / 1000,
            "wait_ms": wait / 1000,
            "runner_ms": e["runner_us"] / 1000,
            "outside_ms": outside / 1000,
        }
        return reply["clock_ns"]

    report = verify(
        ledger, offsets, parse, {"first_content": 1000, "last_content": 2000}
    )
    if trace is not None:
        require(seen == entries.keys(), "incomplete trace coverage")
    if any(
        k.startswith(("preparation_seconds_", "first_runner_wait_seconds_"))
        for k in data["metrics"]
    ):
        for name in ("preparation_seconds", "first_runner_wait_seconds"):
            require(
                data["metrics"][name + "_count"] == len(seen), "entry count differs"
            )
        if trace is not None:
            check_entry_histograms(data["metrics"], entries)
    require(
        all(
            row["within_limits"]
            for row in report["rows"]
            if row["outcome"] == "complete"
        ),
        "stream deadline missed",
    )
    check_saturation(rejected, offsets)
    expected = {
        "requests_total": len(seen),
        "completed_total": len(seen),
        "failed_total": 0,
        "cancelled_total": 0,
        "admission_limit": permits,
        "admission_in_use": 0,
        "admission_slots_exhausted_total": len(rejected),
        "admission_queue_full_total": 0,
        "admission_unavailable_total": 0,
    }
    require(
        all(data["metrics"][k] == v for k, v in expected.items()),
        "unreconciled metrics",
    )
    summary = {
        "permits": permits,
        "probe_max_ms": check_probes(data["probes"], ledger["origin_ns"]),
        "distinct_outputs": len(signatures),
        "peak_clients": report["peak_inflight"],
    }
    summary.update(summarize_phases(report["rows"], timing, rejected, offsets, mixed))
    if mixed:
        summary.update(score_mixed(report["rows"], offsets))
    summary["dispatch_max_ms"] = max(r["dispatch_lag_ns"] for r in report["rows"]) / 1e6
    summary["gap_max_ms"] = max(gaps) / 1e6
    summary["reject_max_ms"] = max(rejected.values(), default=0)
    check_recovery(summary, mixed)
    return summary


def check_saturation(rejected, offsets):
    by_second = {}
    for key, offset in offsets.items():
        if key.startswith("load:"):
            by_second.setdefault(offset // 1000, set()).add(key in rejected)
    require(
        all(outcomes == {True, False} for outcomes in by_second.values()),
        "overload not sustained",
    )


def check_recovery(summary, mixed=False):
    require(
        summary["dispatch_max_ms"] <= 25
        and summary["gap_max_ms"] <= 250
        and summary["reject_max_ms"] <= 250,
        "slow dispatch, content or rejection",
    )
    for name in ("warm", "base", "recovery"):
        require(not summary[name]["rejected"], "loss outside overload")
    if mixed:
        # One long stream can straddle either window boundary. Compare the
        # scheduled cohorts, not receipt-window token counts, for this gate.
        require(
            summary["stable_ms"] is not None and summary["stable_ms"] <= 1000,
            "late mixed recovery",
        )
    else:
        require(
            summary["recovery"]["tokens_s"] >= summary["base"]["tokens_s"] == 60,
            "completion rate did not recover",
        )
    for field in ("first_ms", "done_ms"):
        require(
            summary["recovery"][field] <= 1.2 * summary["base"][field] + 2,
            "latency did not recover",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--port", type=int, default=18080)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", type=Path)
    mode.add_argument(
        "--client-only",
        action="store_true",
        help="audit recorded client clocks and counters without a runner trace",
    )
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--permits", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument(
        "--swap", action="store_true", help="exchange adjacent overload offers"
    )
    parser.add_argument(
        "--jitter-seed",
        type=int,
        help="jitter overload offers within their 25 ms slots",
    )
    args = parser.parse_args()
    if not args.mixed and (args.swap or args.jitter_seed is not None):
        parser.error("arrival variants require --mixed")
    offsets = schedule(args.swap, args.jitter_seed)
    if args.trace or args.client_only:
        print(
            json.dumps(
                audit(
                    json.loads(args.results.read_text()),
                    json.loads(args.trace.read_text()) if args.trace else None,
                    offsets,
                    args.permits,
                    args.mixed,
                )
            )
        )
    else:
        with args.results.open("x") as output:
            json.dump(run(args.port, args.permits, args.mixed, offsets), output)


if __name__ == "__main__":
    main()
