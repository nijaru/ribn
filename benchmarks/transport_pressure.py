"""Linux loopback transport checks for a dedicated pressure server."""

import argparse
import json
import re
import socket
import subprocess
import time

from engine_pressure import LONG, PROBES, complete, metrics, request


def probes(port):
    times = {}
    for path in PROBES:
        start = time.monotonic()
        with request(port, path) as response:
            response.read()
        times[path] = (time.monotonic() - start) * 1000
    if max(times.values()) > 250:
        raise TimeoutError(times)
    return times


def listener(port):
    start = time.monotonic()
    with (
        socket.create_connection(("127.0.0.1", port), 4) as a,
        socket.create_connection(("127.0.0.1", port), 4) as b,
    ):
        for client in (a, b):
            client.sendall(b"GET /healthz HTTP/1.1\r\n")
        with request(port, "/readyz") as response:
            response.read()
        elapsed = time.monotonic() - start
        if not 1.8 <= elapsed <= 2.5 or a.recv(1) or b.recv(1):
            raise ValueError(elapsed)
    return {"ready_ms": elapsed * 1000, "recovered_ms": probes(port)}


def unsent(port, client):
    info = subprocess.check_output(
        ["ss", "-Htinm", f"sport = :{port} and dport = :{client.getsockname()[1]}"],
        text=True,
    )
    match = re.search(r"\bnotsent:(\d+)", info)
    if not match or not int(match[1]):
        raise ValueError(info)
    return int(match[1])


def stall_write(port, client):
    body = json.dumps(
        {
            "model": "pressure",
            "prompt": LONG,
            "max_tokens": 512,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
    client.settimeout(8)
    start = time.monotonic()
    client.connect(("127.0.0.1", port))
    client.sendall(
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )
    while True:
        state = metrics(port)
        if state["cancelled_total"] == 1:
            break
        if (
            time.monotonic() - start > 5
            or state["completed_total"]
            or state["failed_total"]
        ):
            raise ValueError((state, unsent(port, client)))
        time.sleep(0.02)
    return time.monotonic() - start, unsent(port, client)


def blocked(port):
    with socket.socket() as client:
        start = time.monotonic()
        cancelled, pending = stall_write(port, client)
        peer = complete(port, pressure=True)
        if (
            peer["first_ms"] > 1000
            or peer["max_gap_ms"] > 250
            or max(peer["probes_ms"].values()) > 250
        ):
            raise ValueError(peer)
        if metrics(port)["admission_in_use"] != 1 or unsent(port, client) != pending:
            raise ValueError("blocked stream not retained throughout peer")
        while metrics(port)["admission_in_use"]:
            if time.monotonic() - start > 6.5:
                raise TimeoutError("permit not released")
            time.sleep(0.02)
        released = time.monotonic() - start
        if not 5.8 <= released <= 6.5:
            raise ValueError(released)
        retry = complete(port)
    return {
        "cancel_ms": cancelled * 1000,
        "notsent": pending,
        "peer": peer,
        "release_ms": released * 1000,
        "retry": retry,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["listener", "blocked"])
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    before = metrics(args.port)
    if (
        before["requests_total"]
        or before["admission_in_use"]
        or before["admission_limit"] != 2
    ):
        raise ValueError("requires fresh two-permit server")
    live = args.mode == "blocked"
    result = blocked(args.port) if live else listener(args.port)
    state = metrics(args.port)
    expected = {
        "requests_total": 3 * live,
        "completed_total": 2 * live,
        "cancelled_total": int(live),
        "failed_total": 0,
        "admission_in_use": 0,
        "admission_slots_exhausted_total": int(live),
    }
    if any(state[key] != value for key, value in expected.items()):
        raise ValueError(state)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
