"""Fixed-offset Glimmer chat arrivals on an isolated step-trace build."""

import argparse
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from itertools import pairwise
from tempfile import TemporaryFile
from threading import Event
from time import monotonic, sleep

from glimmer_endpoint import serve
from glimmer_serving import CHECK

COUNT_TASK = "Write every integer from 1 through 20 in order, separated by commas."
# Fixed-date greedy usage includes hidden tokens and changes with padding.
COUNT_USAGE = {168: 369, 552: 294, 1064: 278}


def receive(response, sent, visible=None):
    # Ribn emits one data line per SSE event. Never serialize response text.
    request = finish = usage = None
    arrivals, pieces = [], []
    done = False
    for line in response:
        if not line.strip() or line.startswith(b":"):
            continue
        now = (monotonic() - sent) * 1000
        assert not done and line.startswith(b"data:")
        data = line[5:].strip()
        if data == b"[DONE]":
            assert usage is not None
            done = True
            continue
        event = json.loads(data)
        assert "error" not in event and usage is None
        assert ("usage" in event) == (finish is not None)
        if request is None:
            assert event["id"].startswith("chatcmpl-")
            request = int(event["id"].removeprefix("chatcmpl-"))
            (role,) = event["choices"]
            assert (
                role["delta"] == {"role": "assistant"} and role["finish_reason"] is None
            )
        else:
            assert event["id"] == f"chatcmpl-{request}"
            if finish is not None:
                assert event["choices"] == []
                usage = event["usage"]
                continue
            (choice,) = event["choices"]
            finish = choice["finish_reason"]
            delta = choice["delta"]
            if finish is not None:
                assert delta == {}
            else:
                assert set(delta) == {"content"}
                if delta["content"]:
                    if not arrivals and visible is not None:
                        visible.set()
                    arrivals.append(now)
                    pieces.append(delta["content"])
    assert done and arrivals and finish and usage
    return request, usage, finish, arrivals, "".join(pieces)


def case(count, prompt=1064):
    return {
        "messages": [
            ("system", "Current date: 2026-12-26."),
            ("user", "context " * (prompt - 168) + COUNT_TASK if count else CHECK),
        ],
        "max_tokens": 384 if count else 128,
        "expected": ", ".join(map(str, range(1, 21))) if count else "7",
    }


def payload(spec):
    return json.dumps(
        {
            "model": "glimmer",
            "temperature": 0,
            "reasoning_effort": "low",
            "messages": [
                {"role": role, "content": text} for role, text in spec["messages"]
            ],
            "max_tokens": spec["max_tokens"],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )


def measure(port, origin, offset, name, prompt=1064, visible=None):
    spec = case(name == "count", prompt)
    body = payload(spec)
    with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
        if visible is not None and name == "late":
            if not visible.wait(timeout=60):
                raise TimeoutError("no visible count frame")
        else:
            sleep(max(0, origin + offset / 1000 - monotonic()))
        sent = monotonic()
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            assert response.status == 200, response.status
            assert response.headers.get_content_type() == "text/event-stream"
            request, usage, finish, arrivals, text = receive(
                response, sent, visible if name == "count" else None
            )
        elapsed = (monotonic() - sent) * 1000
    prompt = usage["prompt_tokens"]
    generated = usage["completion_tokens"]
    assert usage["total_tokens"] == prompt + generated
    assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0
    assert text == spec["expected"]
    return {
        "request": request,
        "sent_ms": (sent - origin) * 1000,
        "prompt": prompt,
        "generated": generated,
        "finish": finish,
        "arrivals": arrivals,
        "elapsed_ms": elapsed,
    }


def schedule(overlap=False, pair_prompt=None):
    if pair_prompt is not None:
        yield ("warm", 0, [(0, "count")])
        for repeat, offset in enumerate((100, 3000), 1):
            yield ("pair", repeat, [(0, "count"), (offset, "digit")])
        return
    for name in ("count", "digit"):
        yield ("warm", 0, [(0, name)])
    for repeat in range(1, 4):
        if not overlap:
            for name in ("count", "digit"):
                yield ("serial", repeat, [(0, name)])
        yield (
            "burst" if overlap else "mixed",
            repeat,
            [(0, "count"), (500, "early"), (6300, "late")],
        )
        if overlap:
            # An early peer may push all visible text past the late arrival.
            # Remove it to isolate a prefill that interrupts visible output.
            yield ("visible", repeat, [(0, "count"), (6300, "late")])


def audit(rows, overlap=False, pair_prompt=None, *, on_visible=False):
    it = iter(rows)
    prompt = pair_prompt or 1064
    for phase, repeat, group in schedule(overlap, pair_prompt):
        burst = []
        for offset, name in group:
            row = next(it)
            assert (row["prompt"], row["generated"]) == (
                (prompt, COUNT_USAGE[prompt]) if name == "count" else (160, 53)
            )
            assert row["finish"] == "stop"
            if on_visible and phase == "mixed" and name == "late":
                offset = burst[0]["sent_ms"] + burst[0]["visible_ttft_ms"]
            assert 0 <= row["sent_ms"] - offset < 10, "late dispatch"
            arrivals = row.pop("arrivals")
            assert 0 < arrivals[0] <= arrivals[-1] <= row["elapsed_ms"]
            row.update(
                phase=phase,
                repeat=repeat,
                name=name,
                scheduled_ms=offset,
                visible_frames=len(arrivals),
                visible_ttft_ms=arrivals[0],
                last_visible_ms=arrivals[-1],
                max_gap_ms=max((b - a for a, b in pairwise(arrivals)), default=None),
            )
            burst.append(row)
        if len(burst) > 1:
            active, late = burst[0], burst[-1]
            offset = late["sent_ms"] - active["sent_ms"]
            late["during_visible"] = (
                active["visible_ttft_ms"] < offset < active["last_visible_ms"]
            )
            if phase in ("mixed", "visible"):
                assert late["during_visible"], "peer missed visible stream"
    assert next(it, None) is None


def bursts(port, overlap=False, pair_prompt=None, *, on_visible=False):
    with ThreadPoolExecutor(max_workers=3) as pool:
        for phase, repeat, group in schedule(overlap, pair_prompt):
            visible = Event() if on_visible and phase == "mixed" else None
            origin = monotonic() + 0.05
            jobs = [
                pool.submit(
                    measure, port, origin, offset, name, pair_prompt or 1064, visible
                )
                for offset, name in group
            ]
            yield phase, repeat, [job.result() for job in jobs]


def server(output):
    return serve(
        "target/release/ribn",
        os.environ["RIBN_GLIMMER_GGUF"],
        "--max-requests",
        "3",
        stdout=output,
    )


def http(overlap=False, pair_prompt=None):
    with TemporaryFile() as output:
        with server(output) as (port, _):
            rows = [
                row
                for _, _, group in bursts(port, overlap, pair_prompt)
                for row in group
            ]
        output.seek(0)
        return rows, json.load(output)


def rust():
    spec = {
        "count": case(True),
        "digit": case(False),
        "groups": [
            [(ms, name == "count") for ms, name in group] for _, _, group in schedule()
        ],
    }
    result = json.loads(
        subprocess.check_output(
            ["target/release/examples/glimmer_replay"],
            input=json.dumps(spec),
            text=True,
            timeout=150,
        )
    )
    return check_recovery(result)


def check_recovery(result):
    rows, trace = result.pop("rows"), result.pop("trace")
    assert (
        result["completed"] == len(rows) + 3
        and result["cancelled"] == 2
        and result["pages"] > 0
    )
    cancel = result["cancellation"]
    calls = trace["entries"]
    assert not any(c["request"] == cancel["queued"] for c in calls)
    active = [c for c in calls if c["request"] == cancel["active"]]
    assert 0 < len(active) < 278 and active[0]["rows"] == 1064
    cancel["active_steps"] = len(active)
    assert 0 <= len(active) - cancel["sampled_before_drop"] <= 1
    assert len(cancel["peers"]) == 3
    for peer in cancel["peers"]:
        assert (peer["prompt"], peer["generated"], peer["finish"]) == (160, 53, "stop")
        assert peer.pop("arrivals")
        peer["phase"] = "recovery"
    trace["entries"] = [c for c in calls if c["request"] != cancel["active"]]
    return rows, trace, result


def join_trace(rows, trace):
    assert not trace["truncated"]
    early = {r["repeat"]: r["sent_ms"] for r in rows if r.get("name") == "early"}
    steps = defaultdict(list)
    for entry in trace["entries"]:
        steps[entry["request"]].append(entry)
    count_steps = {
        (r["phase"], r["repeat"]): {c["step"] for c in steps[r["request"]]}
        for r in rows
        if r["phase"] in ("burst", "visible", "pair") and r["name"] == "count"
    }
    for row in rows:
        calls = steps.pop(row["request"])
        assert sum(call["emit"] for call in calls) == row["generated"]
        step = calls[0]
        if row["phase"] in ("burst", "visible", "pair"):
            first = next(i for i, c in enumerate(calls) if c["emit"])
            assert sum(c["rows"] for c in calls[: first + 1]) == row["prompt"]
            assert all(c["rows"] == 1 and c["emit"] for c in calls[first + 1 :])
            row["prefill_calls"] = first + 1
            if row["name"] != "count":
                active = count_steps[row["phase"], row["repeat"]]
                # The final chunk can grow when the count finishes. Count
                # actual shared prompt rows, not calls times the configured cap.
                shared = [c for c in calls[: first + 1] if c["step"] in active]
                row["calls_with_count"] = sum(c["step"] in active for c in calls)
                row["prefill_calls_with_count"] = len(shared)
                row["prefill_rows_with_count"] = sum(c["rows"] for c in shared)
                # Duration belongs to the entire step, not the peer alone.
                row["max_shared_prefill_ms"] = max(
                    (c["runner_us"] / 1000 for c in shared), default=None
                )
        else:
            assert step["rows"] == row["prompt"] and step["emit"]
        row["submit_to_first_runner_ms"] = step["age_us"] / 1000
        row["first_runner_ms"] = step["runner_us"] / 1000
        if row["phase"] in ("mixed", "burst") and row["name"] == "count":
            # Bound runner entry from above by charging all non-runner time
            # to startup. No synchronization of client/server clocks needed.
            slack = row["elapsed_ms"] - sum(c["runner_us"] for c in calls) / 1000
            offset = early[row["repeat"]] - row["sent_ms"]
            assert 0 <= slack < offset < row["first_runner_ms"]
    assert not steps


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enforce workload checks")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--overlap",
        action="store_true",
        help="Pair each HTTP burst with a late-only stream interruption control",
    )
    mode.add_argument(
        "--pair-prompt",
        type=int,
        choices=COUNT_USAGE,
        help="Run separate count/digit pairs with the digit at 100 and 3000 ms",
    )
    mode.add_argument(
        "--rust",
        action="store_true",
        help="Replay directly through submit_chat and check cancellation",
    )
    args = parser.parse_args()
    if args.rust:
        rows, trace, report = rust()
        recovery = report["cancellation"]["peers"]
    else:
        rows, trace = http(args.overlap, args.pair_prompt)
        recovery = []
    audit(rows, args.overlap, args.pair_prompt)
    join_trace(rows + recovery, trace)
    for row in rows:
        print(json.dumps({"client": "rust" if args.rust else "http", **row}))
    if args.rust:
        print(json.dumps({"client": "rust", "phase": "contention", **report}))
