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


def cycle(port):
    before = metrics(port)
    if before["admission_limit"] != 2 or before["admission_in_use"]:
        raise ValueError("requires an idle --max-requests 2 server")
    solo = complete(port)
    with stream(port, LONG, 256) as paused:
        slow = visible_id(paused)
        peer = complete(port, pressure=True)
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
        "solo": solo,
        "paused": slow,
        "peer": peer,
        "release_ms": recovered,
        "retry": retry,
    }


def audit(rows, trace):
    if trace["truncated"] or trace["calls_truncated"] or not rows:
        raise ValueError("missing cycles or incomplete trace")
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
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--trace", type=Path, help="audit after successful server drain"
    )
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--cycles", type=int, default=10)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    if args.trace:
        rows = [json.loads(line) for line in args.results.read_text().splitlines()]
        if len(rows) != args.cycles:
            raise ValueError("incomplete capture")
        print(json.dumps(audit(rows, json.loads(args.trace.read_text()))))
    else:
        with args.results.open("x") as output:
            for _ in range(args.cycles):
                print(json.dumps(cycle(args.port)), file=output, flush=True)


if __name__ == "__main__":
    main()
