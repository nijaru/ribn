"""Glimmer HTTP/1 disconnect and sampled VRAM checks; not a latency run."""

import argparse
import json
import socket
import subprocess
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime
from http.client import HTTPConnection
from itertools import pairwise
from tempfile import TemporaryFile
from time import monotonic, sleep, time

from glimmer_serving import TASK, request
from glimmer_workload import audit, bursts, case, join_trace, payload, receive, server


def wait_for(port, running, queued, cancelled):
    deadline = monotonic() + 2
    while True:
        with closing(HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
            conn.request("GET", "/metrics")
            with conn.getresponse() as response:
                assert response.status == 200
                values = {
                    key: float(value)
                    for line in response.read().decode().splitlines()
                    if line.startswith("ribn_")
                    for key, value in [line.split()]
                }
        if (
            values["ribn_active_requests"],
            values["ribn_waiting_requests"],
            values["ribn_cancelled_total"],
        ) == (running, queued, cancelled) and (
            running
            or (
                values["ribn_arena_free_pages"] == values["ribn_arena_total_pages"] > 0
                and values["ribn_arena_pending_free_pages"] == 0
            )
        ):
            return values
        assert monotonic() < deadline, values
        sleep(0.005)


def prefix(response, active):
    data = (json.loads(line[5:]) for line in response if line.startswith(b"data:"))
    role = next(data)
    role_at = monotonic()
    (choice,) = role["choices"]
    assert choice["delta"] == {"role": "assistant"} and role["id"].startswith(
        "chatcmpl-"
    )
    if active:
        for event in data:
            assert event["id"] == role["id"]
            (choice,) = event["choices"]
            assert set(choice["delta"]) == {"content"}
            if choice["delta"]["content"]:
                assert choice["delta"]["content"] == "1"
                break
        else:
            raise AssertionError("missing first answer")
    return int(role["id"].removeprefix("chatcmpl-")), role_at


def disconnects(port, cancelled):
    before = wait_for(port, 0, 0, cancelled)
    with ExitStack() as stack:

        def open_chat(active=False, status=200):
            conn = stack.enter_context(
                closing(HTTPConnection("127.0.0.1", port, timeout=20))
            )
            conn.request(
                "POST",
                "/v1/chat/completions",
                payload(case(active)),
                {"Content-Type": "application/json"},
            )
            # The response can retain the descriptor after Connection: close.
            transport = conn.sock
            response = stack.enter_context(conn.getresponse())
            assert response.status == status, response.status
            if status == 200:
                assert response.headers.get_content_type() == "text/event-stream"
            return transport, response

        active, stream = open_chat(True)
        running_id, role_at = prefix(stream, True)
        queued, abandoned = open_chat()
        queued_id, _ = prefix(abandoned, False)
        peers = [open_chat()[1]]
        wait_for(port, 1, 2, cancelled)
        _, overflow = open_chat(status=503)
        error = json.load(overflow)["error"]
        assert (
            error["type"] == "server_error"
            and "request slots exhausted" in error["message"]
        )
        queued.shutdown(socket.SHUT_RDWR)
        abandoned.close()
        wait_for(port, 1, 1, cancelled + 1)
        peers.append(open_chat()[1])
        wait_for(port, 1, 2, cancelled + 1)
        role_to_close_ms = (monotonic() - role_at) * 1000
        active.shutdown(socket.SHUT_RDWR)
        stream.close()
        wait_for(port, 1, 1, cancelled + 2)
        peers.append(open_chat()[1])
        wait_for(port, 1, 2, cancelled + 2)
        rows = []
        for response in peers:
            request, usage, finish, _, text = receive(response, monotonic())
            assert finish == "stop" and text == "7"
            assert (
                usage["prompt_tokens"] == 160
                and usage["completion_tokens"] == 53
                and usage["total_tokens"] == 213
            )
            rows.append(
                {
                    "request": request,
                    "phase": "recovery",
                    "prompt": 160,
                    "generated": 53,
                }
            )
    end = wait_for(port, 0, 0, cancelled + 2)
    assert end["ribn_requests_total"] - before["ribn_requests_total"] == 5
    return {
        "active": running_id,
        "role_to_close_ms": role_to_close_ms,
        "queued": queued_id,
        "peers": rows,
        "pages": int(end["ribn_arena_free_pages"]),
    }


def check_disconnects(result, trace):
    calls = trace["entries"]
    assert not any(c["request"] == result["queued"] for c in calls)
    active = [c for c in calls if c["request"] == result["active"]]
    assert 0 < len(active) < 278 and active[0]["rows"] == 1064
    # The role arrives after engine submission. Subtracting role-to-close
    # therefore overestimates how long runner work continued after close.
    last = active[-1]
    end_ms = (last["age_us"] + last["runner_us"] + 2) / 1000
    upper = max(0, end_ms - result["role_to_close_ms"])
    assert upper <= 100, "late active cancellation"
    result["runner_tail_upper_ms"] = upper
    result["active_steps"] = len(active)
    trace["entries"] = [c for c in calls if c["request"] != result["active"]]


def summarize(lines, pid, phases):
    samples = []
    devices = set()
    for line in lines:
        stamp, gpu, owner, memory = line.strip().split(", ")
        if int(owner) == pid:
            devices.add(gpu)
            samples.append(
                (
                    datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp(),
                    int(memory),
                )
            )
    assert len(devices) == 1 and len(samples) >= 2, "missing or multi-device process"
    gaps = [b[0] - a[0] for a, b in pairwise(samples)]
    assert 0 < min(gaps) and max(gaps) <= 0.05, "sampling discontinuity"
    assert samples[0][0] <= phases[0][1] and samples[-1][0] >= phases[-1][2]
    stats = []
    for name, start, end in phases:
        values = [memory for stamp, memory in samples if start <= stamp < end]
        assert values and min(values) > 0
        stats.append(
            {
                "phase": name,
                "duration_ms": round((end - start) * 1000, 2),
                "samples": len(values),
                "peak_mib": max(values),
                "last_mib": values[-1],
            }
        )
    return {
        "gpu": devices.pop(),
        "max_gap_ms": round(max(gaps) * 1000, 2),
        "phases": stats,
    }


@contextmanager
def sampler(output):
    # Boundaries use the same host wall clock as nvidia-smi's sample timestamps,
    # not subprocess pipe delivery time. Keep this off the latency path.
    with subprocess.Popen(
        [
            "stdbuf",
            "-oL",
            "nvidia-smi",
            "--query-compute-apps=timestamp,gpu_uuid,pid,used_memory",
            "--loop-ms=10",
            "--format=csv,noheader,nounits",
        ],
        stdout=output,
    ) as process:
        try:
            sleep(0.5)
            yield
            sleep(0.1)
            assert process.poll() is None
        finally:
            process.terminate()


def pressure(port, on_visible=False):
    phases, rows, checks = [], [], []
    start = time()

    def mark(name):
        nonlocal start
        end = time()
        phases.append((name, start, end))
        start = end

    sleep(0.2)
    mark("ready")
    for phase, repeat, group in bursts(port, on_visible=on_visible):
        rows.extend(group)
        label = (
            phase
            if phase == "mixed"
            else f"{phase}-{'count' if group[0]['prompt'] == 1064 else 'digit'}"
        )
        mark(f"{label}-{repeat}")
    audit(rows, on_visible=on_visible)
    for repeat in range(3):
        checks.append(disconnects(port, 2 * repeat))
        mark(f"disconnect-{repeat + 1}")
    # The existing serial client checks length finish, one generated token and no reuse.
    full = request(port, "ribn", "context " * 1879 + TASK, 1)
    assert full["prompt"] == 2047
    mark("2047+1")
    sleep(0.25)
    mark("idle")
    return phases, rows, checks


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enforce checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--on-visible",
        action="store_true",
        help="Send the late mixed peer on the first count answer frame instead of at 6300 ms.",
    )
    args = parser.parse_args()
    with TemporaryFile() as output, TemporaryFile(mode="w+t") as samples:
        with server(output) as (port, pid), sampler(samples):
            phases, rows, checks = pressure(port, args.on_visible)
        samples.seek(0)
        memory = summarize(samples, pid, phases)
        output.seek(0)
        trace = json.load(output)
    for result in checks:
        check_disconnects(result, trace)
        rows.extend(result["peers"])
    last = trace["entries"].pop()
    assert last["rows"] == 2047 and last["emit"]
    join_trace(rows, trace)
    late = [row["sent_ms"] for row in rows if row.get("name") == "late"]
    print(
        json.dumps(
            {
                "memory": memory,
                "disconnects": checks,
                "on_visible": args.on_visible,
                "late_ms": late,
            }
        )
    )
