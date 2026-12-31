"""Loopback two-permit streaming pressure gate for a dedicated step-trace server."""

import argparse
import json
import time
from http.client import HTTPConnection
from itertools import pairwise
from pathlib import Path

PROMPT = "The capital of France is"
LONG = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,"
PROBES = ("/healthz", "/readyz", "/metrics")


def request(port, path, body=None, status=200):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
        response = conn.getresponse()
        if response.status != status:
            with response:
                raise ValueError((path, response.status, response.read(512)))
        return response
    finally:
        # The response keeps its file descriptor until closed; no keep-alive.
        conn.close()


def metrics(port):
    with request(port, "/metrics") as response:
        return {
            key.removeprefix("ribn_"): float(value)
            for line in response.read().decode().splitlines()
            if line.startswith("ribn_")
            for key, value in [line.split()]
        }


def stream(port, prompt, limit, status=200):
    return request(
        port,
        "/v1/completions",
        {
            "model": "pressure",
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": limit,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        status,
    )


def events(response):
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        if "error" in event:
            raise ValueError(event)
        yield event
    raise ValueError("SSE closed without [DONE]")


def visible_id(response):
    for event in events(response):
        if event["choices"][0]["text"]:
            return int(event["id"].removeprefix("cmpl-"))
    raise ValueError("no visible content")


def complete(port, pressure=False):
    start = time.perf_counter_ns()
    visible = []
    terminal = None
    first_id = None
    probes = {}
    with stream(port, PROMPT, 12) as response:
        for event in events(response):
            if terminal is not None:
                raise ValueError("event after terminal")
            choice = event["choices"][0]
            if first_id is None:
                if not choice["text"]:
                    raise ValueError("first sampled token was not visible")
                first_id = event["id"]
            if event["id"] != first_id:
                raise ValueError("completion ID changed within stream")
            if choice["text"]:
                visible.append(time.perf_counter_ns())
                if pressure and len(visible) == 1:
                    for path in PROBES:
                        before = time.perf_counter_ns()
                        with request(port, path) as probe:
                            probe.read()
                        probes[path] = (time.perf_counter_ns() - before) / 1e6
                    with stream(port, PROMPT, 1, 503) as rejected:
                        if "request slots exhausted" not in rejected.read().decode():
                            raise ValueError("unexpected overload response")
            if choice["finish_reason"] is not None:
                terminal = event
    if len(visible) < 2 or not terminal or terminal["usage"]["completion_tokens"] != 12:
        raise ValueError((len(visible), terminal))
    return {
        "id": int(terminal["id"].removeprefix("cmpl-")),
        "first_ms": (visible[0] - start) / 1e6,
        "max_gap_ms": max(b - a for a, b in pairwise(visible)) / 1e6,
        "probes_ms": probes,
    }


def cycle(port, trigger="content", delay_ms=0, prompt=LONG):
    before = metrics(port)
    if before["admission_limit"] != 2 or before["admission_in_use"]:
        raise ValueError("requires an idle --max-requests 2 server")
    solo = complete(port)
    with stream(port, prompt, 256) as paused:
        if trigger != "headers":
            slow = visible_id(paused)
        if delay_ms:
            time.sleep(delay_ms / 1000)
        peer = complete(port, pressure=True)
        if trigger == "headers":
            slow = visible_id(paused)
        if metrics(port)["admission_in_use"] != 1:
            raise ValueError("paused stream did not remain active alone")
    disconnected = time.perf_counter_ns()
    while metrics(port)["admission_in_use"]:
        if time.perf_counter_ns() - disconnected > 2_000_000_000:
            raise TimeoutError("disconnect did not release admission")
        time.sleep(0.002)
    recovered = (time.perf_counter_ns() - disconnected) / 1e6
    retry = complete(port)
    after = metrics(port)
    expected = {
        "requests_total": 4,
        "completed_total": 3,
        "cancelled_total": 1,
        "failed_total": 0,
        "admission_slots_exhausted_total": 1,
        "admission_queue_full_total": 0,
        "admission_unavailable_total": 0,
    }
    actual = {key: after[key] - before[key] for key in expected}
    if actual != expected or after["admission_in_use"]:
        raise ValueError(actual)
    return {
        "trigger": trigger,
        "delay_ms": delay_ms,
        "solo": solo,
        "paused": slow,
        "peer": peer,
        "release_ms": recovered,
        "retry": retry,
    }


def arrival(first, previous, call):
    """Locate preparation end relative to the preceding synchronous call."""
    wait = first["age_us"] - first["prepare_us"]
    gap = call["gap_us"]
    remaining = wait - gap
    if remaining <= 0 or remaining >= previous["runner_us"]:
        raise ValueError(
            ("preparation did not finish inside preceding call", wait, gap, previous)
        )
    return {
        "phase": "prefill" if previous["first_token_pending"] else "decode",
        "remaining_us": remaining,
        "gap_us": gap,
        "fraction_elapsed": 1 - remaining / previous["runner_us"],
    }


def audit(rows, trace):
    if trace["truncated"] or trace["calls_truncated"] or not rows:
        raise ValueError("missing cycles or incomplete trace")
    calls = trace.get("calls", [])
    indices = {c["step"]: i for i, c in enumerate(calls)}
    by_request = {}
    for entry in trace["entries"]:
        by_request.setdefault(entry["request"], []).append(entry)
    ids = [
        rid
        for row in rows
        for rid in (
            row["solo"]["id"],
            row["paused"],
            row["peer"]["id"],
            row["retry"]["id"],
        )
    ]
    if len(ids) != len(set(ids)) or set(ids) != by_request.keys():
        raise ValueError("trace and client requests differ")
    for row in rows:
        paused = {e["step"] for e in by_request[row["paused"]]}
        peer = row["peer"]
        shared = sum(e["step"] in paused for e in by_request[peer["id"]])
        if (
            shared != 12
            or set(peer["probes_ms"]) != set(PROBES)
            or max(peer["probes_ms"].values()) > 250
            or row["release_ms"] > 2000
        ):
            raise ValueError((shared, row))
        row["shared_calls"] = shared
        for role in ("solo", "peer", "retry"):
            client = row[role]
            entries = by_request[client["id"]]
            first = entries[0]
            if (
                len(entries) != 12
                or not all(e["emit"] for e in entries)
                or first["age_us"] < first["prepare_us"]
                or client["first_ms"] * 1000 < first["age_us"] + first["runner_us"]
                or client["first_ms"] > 1000
                or client["max_gap_ms"] > 250
            ):
                raise ValueError((role, client, first))
            client["prepare_us"] = first["prepare_us"]
            client["wait_us"] = first["age_us"] - first["prepare_us"]
            client["runner_us"] = first["runner_us"]
            client["outside_us"] = (
                client["first_ms"] * 1000 - first["age_us"] - first["runner_us"]
            )
        if row.get("sweep"):
            if row.get("distinct") and by_request[row["paused"]][0]["position_offset"]:
                raise ValueError("unexpected reused prefix")
            entries = by_request[peer["id"]]
            i = indices[entries[0]["step"]]
            if (
                not i
                or calls[i - 1]["step"] not in paused
                or calls[i - 1]["emitting_rows"] != 1
                or calls[i - 1]["first_token_pending"]
                + calls[i - 1]["already_emitting"]
                != 1
            ):
                raise ValueError("missing preceding single-stream call")
            row["arrival"] = arrival(entries[0], calls[i - 1], calls[i])
            expected = "prefill" if row["trigger"] == "headers" else "decode"
            if row["arrival"]["phase"] != expected:
                raise ValueError(("missed target phase", row))
            decode = calls[i + 1 : i + 12]
            if [c["step"] for c in decode] != [e["step"] for e in entries[1:]] or any(
                c["already_emitting"] != 2 or c["emitting_rows"] != 2 for c in decode
            ):
                raise ValueError("missing paired decode window")
            row["paired_tokens_s"] = 22e6 / sum(
                c["gap_us"] + c["runner_us"] for c in decode
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--trace", type=Path, help="audit after successful server drain"
    )
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument(
        "--sweep-ms",
        type=float,
        help="rotate headers+1 ms, first content, and first content plus this delay",
    )
    parser.add_argument(
        "--distinct",
        action="store_true",
        help="vary the first digit of the long prompt to prevent prefix hits",
    )
    args = parser.parse_args()
    if args.distinct and (args.cycles > 10 or args.sweep_ms is None):
        parser.error("--distinct requires a sweep with at most ten cycles")
    if args.sweep_ms is not None and (not 0 < args.sweep_ms < 100 or args.cycles % 3):
        parser.error(
            "sweep requires a delay in (0,100) ms and complete three-cycle blocks"
        )
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    cases = [("content", 0)]
    if args.sweep_ms is not None:
        cases = [("headers", 1), ("content", 0), ("delayed", args.sweep_ms)]
    if args.trace:
        rows = [json.loads(line) for line in args.results.read_text().splitlines()]
        for i, row in enumerate(rows):
            if bool(row.get("distinct")) != args.distinct:
                raise ValueError("capture does not match requested prefix control")
            if (
                bool(row.get("sweep")) != (args.sweep_ms is not None)
                or (row.get("trigger", "content"), row.get("delay_ms", 0))
                != cases[i % len(cases)]
            ):
                raise ValueError("capture does not match requested arrival schedule")
        if len(rows) != args.cycles:
            raise ValueError("incomplete capture")
        print(json.dumps(audit(rows, json.loads(args.trace.read_text()))))
    else:
        with args.results.open("x") as output:
            for i in range(args.cycles):
                prompt = str(i) + LONG[1:] if args.distinct else LONG
                row = cycle(args.port, *cases[i % len(cases)], prompt=prompt)
                row["distinct"] = args.distinct
                row["sweep"] = args.sweep_ms is not None
                print(json.dumps(row), file=output, flush=True)


if __name__ == "__main__":
    main()
