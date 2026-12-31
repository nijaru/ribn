"""Open-loop overload and recovery on a dedicated two-lane CUDA server."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from math import ceil
from pathlib import Path
from threading import Event

from endpoint_arrivals import replay, verify
from endpoint_config import require
from endpoint_overload import capture, classify
from engine_pressure import PROBES, PROMPT, metrics, request

PHASES = [
    ("warm", 1, 5),
    ("base", 5, 5),
    ("load", 8, 40),
    ("transition", 1, 5),
    ("recovery", 5, 5),
]
CLIENTS = 16
PAYLOAD = {
    "model": "pressure",
    "prompt": PROMPT,
    "temperature": 0,
    "max_tokens": 12,
    "stream": True,
    "stream_options": {"include_usage": True},
}
POLICY = {"model": {"id": "pressure"}, "workload": {"output_tokens_mean": 12}}


def schedule():
    offsets = {}
    start = 0
    for name, seconds, rate in PHASES:
        for i in range(seconds * rate):
            offsets[f"{name}:{i}"] = start + i * 1000 // rate
        start += seconds * 1000
    return offsets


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


def run(port):
    state = metrics(port)
    require(
        state["admission_limit"] == 4
        and not state["requests_total"]
        and not state["admission_in_use"],
        "requires fresh four-permit server",
    )
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        probes = pool.submit(probe, port, stop)
        try:
            ledger = replay(
                schedule(), CLIENTS, lambda key: capture(port, key, PAYLOAD)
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


def summarize_phases(rows, timing, rejected):
    offsets = schedule()
    # Latency belongs to the scheduled cohort; count throughput at [DONE],
    # including spillover from the preceding cohort.
    receipts = [
        offsets[r["id"]] * 1_000_000 + r["done_receipt_ns"]
        for r in rows
        if r["outcome"] == "complete"
    ]
    phases = {}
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
            "tokens_s": 12 * sum(start <= t < end for t in receipts) / seconds,
            "first_ms": p95([r["first_content_ns"] / 1e6 for r in done]),
            "done_ms": p95([r["done_receipt_ns"] / 1e6 for r in done]),
            **{
                k: p95([timing[r["id"]][k] for r in done])
                for k in ("prepare_ms", "wait_ms", "runner_ms", "outside_ms")
            },
        }
        start = end
    return phases


def audit(data, trace):
    ledger = data["ledger"]
    require(
        ledger["max_inflight"] == CLIENTS and ledger["max_queued"] == 0,
        "wrong client bounds",
    )
    require(not trace["truncated"] and not trace["calls_truncated"], "truncated trace")
    entries = {}
    for e in trace["entries"]:
        entries.setdefault(e["request"], []).append(e)
    seen = set()
    timing = {}
    rejected = {}
    signatures = set()

    def parse(raw):
        require(raw["payload"] == PAYLOAD, "unexpected request")
        reply = classify(raw, POLICY, {})
        if reply["outcome"] == "rejected":
            require(
                "request slots exhausted" in reply["error"]["message"],
                "unexpected rejection",
            )
            rejected[raw["id"]] = reply["headers_ns"] / 1e6
            return None
        require(reply["outcome"] == "complete", str(reply))
        require(
            reply["signature"]["usage"]["completion_tokens"] == 12, "short generation"
        )
        signatures.add(reply["signature"]["text"])
        first = json.loads(raw["responses"][0]["packets"][0]["value"])
        require(first["choices"][0]["text"], "first token not visible")
        rid = int(first["id"].removeprefix("cmpl-"))
        require(rid not in seen and rid in entries, "duplicate or unmatched request")
        seen.add(rid)
        steps = entries[rid]
        require(len(steps) == 12 and all(e["emit"] for e in steps), "incomplete steps")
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
            "gap_ms": max(reply["inter_content_ns"]) / 1e6,
        }
        return reply["clock_ns"]

    report = verify(
        ledger, schedule(), parse, {"first_content": 1000, "last_content": 2000}
    )
    require(seen == entries.keys(), "incomplete trace coverage")
    require(
        all(
            row["within_limits"]
            for row in report["rows"]
            if row["outcome"] == "complete"
        ),
        "stream deadline missed",
    )
    check_saturation(rejected)
    expected = {
        "requests_total": len(seen),
        "completed_total": len(seen),
        "failed_total": 0,
        "cancelled_total": 0,
        "admission_limit": 4,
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
        "probe_max_ms": check_probes(data["probes"], ledger["origin_ns"]),
        "distinct_outputs": len(signatures),
        "peak_clients": report["peak_inflight"],
    }
    summary.update(summarize_phases(report["rows"], timing, rejected))
    summary["dispatch_max_ms"] = max(r["dispatch_lag_ns"] for r in report["rows"]) / 1e6
    summary["gap_max_ms"] = max(t["gap_ms"] for t in timing.values())
    summary["reject_max_ms"] = max(rejected.values(), default=0)
    check_recovery(summary)
    return summary


def check_saturation(rejected):
    by_second = {}
    for key, offset in schedule().items():
        if key.startswith("load:"):
            by_second.setdefault(offset // 1000, set()).add(key in rejected)
    require(
        all(outcomes == {True, False} for outcomes in by_second.values()),
        "overload not sustained",
    )


def check_recovery(summary):
    require(
        summary["dispatch_max_ms"] <= 25
        and summary["gap_max_ms"] <= 250
        and summary["reject_max_ms"] <= 250,
        "slow dispatch, content or rejection",
    )
    for name in ("warm", "base", "recovery"):
        require(not summary[name]["rejected"], "loss outside overload")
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
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace:
        print(
            json.dumps(
                audit(
                    json.loads(args.results.read_text()),
                    json.loads(args.trace.read_text()),
                )
            )
        )
    else:
        with args.results.open("x") as output:
            json.dump(run(args.port), output)


if __name__ == "__main__":
    main()
