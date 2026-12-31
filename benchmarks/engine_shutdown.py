"""Signal a dedicated loopback server with active, queued and incomplete requests."""

import argparse
import json
import re
import socket
import subprocess
import time
from contextlib import ExitStack
from http.client import HTTPResponse
from pathlib import Path

from engine_pressure import LONG, metrics, stream
from transport_pressure import stall_write, unsent


def exercise(server, port, blocked):
    addr = ("127.0.0.1", port)
    with ExitStack() as stack:
        # A 100 response proves the connection was accepted before shutdown.
        def pending():
            client = stack.enter_context(socket.create_connection(addr, 4))
            client.sendall(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\nExpect: 100-continue\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
            )
            response = b""
            while not response.endswith(b"\r\n\r\n"):
                chunk = client.recv(1024)
                if not chunk or len(response) > 4096:
                    raise ValueError(response)
                response += chunk
            if not response.startswith(b"HTTP/1.1 100 "):
                raise ValueError(response)
            return client

        body = json.dumps(
            {"model": "pressure", "prompt": LONG, "max_tokens": 1}
        ).encode()
        pending_bytes = 0
        if blocked:
            slow = stack.enter_context(socket.socket())
            _, pending_bytes = stall_write(port, slow)
        late, stalled = pending(), pending()
        for _ in range(4):
            stack.enter_context(stream(port, LONG, 512))
        deadline = time.monotonic() + 3
        while True:
            state = metrics(port)
            if state["active_requests"] == state["waiting_requests"] == 2:
                break
            if time.monotonic() > deadline:
                raise ValueError(state)
            time.sleep(0.005)
        published = 5 if blocked else 4
        if (
            state["requests_total"] != published
            or state["admission_limit"] <= published
            or state["admission_in_use"] != published
            or (blocked and unsent(port, slow) != pending_bytes)
        ):
            raise ValueError(state)
        start = time.monotonic()
        server.terminate()
        while True:
            try:
                with socket.create_connection(addr, 0.25):
                    pass
            except ConnectionRefusedError:
                break
            if time.monotonic() - start > 0.25:
                raise TimeoutError("listener still accepting")
            time.sleep(0.002)
        closed = time.monotonic() - start
        late.sendall(body)
        with HTTPResponse(late) as response:
            response.begin()
            error = response.read()
            if response.status != 503 or b"execution owner unavailable" not in error:
                raise ValueError((response.status, error))
        if stalled.recv(1):
            raise ValueError("incomplete request received a response")
        grace = time.monotonic() - start
        if not 0.8 <= grace <= 1.5:
            raise TimeoutError(grace)
        if server.wait(timeout=30):
            raise RuntimeError("server failed")
        return {
            "notsent": pending_bytes,
            "listener_ms": closed * 1000,
            "abandon_ms": grace * 1000,
            "exit_ms": (time.monotonic() - start) * 1000,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocked", action="store_true")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("capture", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    port = args.port
    log = args.capture.with_suffix(".server")
    trace = args.capture.with_suffix(".trace")
    command = [
        *args.command,
        "--bind",
        f"127.0.0.1:{port}",
        "--model-name",
        "pressure",
        "--max-concurrency",
        "2",
        "--max-requests",
        "6" if args.blocked else "5",
    ]
    with (
        log.open("x") as err,
        trace.open("x") as out,
        subprocess.Popen(command, stderr=err, stdout=out) as server,
    ):
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError(log.read_text())
                if f"serving on 127.0.0.1:{port}" in log.read_text():
                    break
                time.sleep(0.2)
            else:
                raise TimeoutError("startup")
            result = exercise(server, port, args.blocked)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    raise
    receipt = re.search(
        r"drained completed=(\d+) cancelled=(\d+) failed=(\d+) free_pages=(\d+)/(\d+)",
        log.read_text(),
    )
    if not receipt:
        raise ValueError(log.read_text())
    completed, cancelled, failed, free, total = map(int, receipt.groups())
    expected = 5 if args.blocked else 4
    if (
        completed + cancelled != expected
        or cancelled <= int(args.blocked)
        or failed
        or free != total
    ):
        raise ValueError(receipt.group())
    data = json.loads(trace.read_text())
    if data["truncated"] or data["calls_truncated"] or not data["entries"]:
        raise ValueError("missing or truncated execution evidence")
    print(json.dumps({**result, "receipt": receipt.group()}))


if __name__ == "__main__":
    main()
