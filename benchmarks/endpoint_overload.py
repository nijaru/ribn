"""Bounded raw HTTP outcomes for the endpoint_arrivals loopback runner."""

import http.client
import json
import socket
import time
from itertools import pairwise

from aiperf_stream import completion_stream, validate_clocks, validate_payload
from endpoint_config import TIMING_HEADER, TIMING_HEADER_VALUE, require

MAX_REPLY_BYTES = 1 << 20


def capture(port, key, payload, *, disconnect=False, capture_timing=False, timeout=20):
    """Issue once on a fresh socket; optionally disconnect on first content."""
    body = json.dumps(payload, ensure_ascii=False).encode()
    raw = {
        "id": key,
        "payload": payload,
        "responses": [],
        "start_perf_ns": time.perf_counter_ns(),
    }
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if capture_timing:
        headers[TIMING_HEADER] = TIMING_HEADER_VALUE
    raw["request_headers"] = headers
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(
            "POST",
            "/v1/completions",
            body=body,
            headers=headers,
        )
        raw["sent_perf_ns"] = time.perf_counter_ns()
        transport = connection.sock
        with connection.getresponse() as response:
            raw.update(
                status=response.status,
                content_type=response.headers.get("Content-Type", ""),
                headers_perf_ns=time.perf_counter_ns(),
            )
            if response.status != 200:
                body = response.read(8193)
                require(len(body) <= 8192, "oversize error body")
                raw["body"] = body.decode()
            elif not raw["content_type"].startswith("text/event-stream"):
                raise ValueError("HTTP 200 without an SSE response")
            else:
                _read_stream(response, transport, raw, disconnect)
    except (OSError, http.client.HTTPException, ValueError) as error:
        raw["error"] = f"{type(error).__name__}: {error}"
    finally:
        connection.close()
        raw["retired_perf_ns"] = time.perf_counter_ns()
    return raw


def _read_stream(response, transport, raw, disconnect):
    packets = []
    size = 0
    for _ in range(1024):
        line = response.readline(65537)
        if not line:
            require(not packets, "truncated SSE frame")
            raw["eof"] = True
            return
        size += len(line)
        require(
            len(line) <= 65536 and line.endswith(b"\n") and size <= MAX_REPLY_BYTES,
            "oversize or truncated SSE reply",
        )
        line = line.decode().rstrip("\r\n")
        if line and not line.startswith(":"):
            name, _, value = line.partition(":")
            packets.append({"name": name, "value": value.removeprefix(" ")})
        elif not line and packets:
            raw["responses"].append(
                {"perf_ns": time.perf_counter_ns(), "packets": packets}
            )
            if disconnect and any(
                choice.get("text")
                for event in _events(packets)
                for choice in event.get("choices", [])
            ):
                # HTTPConnection gives up its socket reference on Connection: close;
                # the response still owns the file descriptor until it is closed.
                transport.shutdown(socket.SHUT_RDWR)
                raw["disconnect_perf_ns"] = time.perf_counter_ns()
                return
            packets = []
    raise ValueError("stream exceeded bounded line count")


def _events(packets):
    for packet in packets:
        if packet["name"] == "data" and packet["value"] != "[DONE]":
            yield json.loads(packet["value"])


def classify(raw, manifest, expected, *, disconnect=False):
    """Return complete/rejected/abandoned/failed; never infer rejection from EOF.

    For completed streams retain the actual signature and report reference
    equality separately from wire success. A planned disconnect must be
    observed after a prefix of reference content
    but before reading any terminal marker. This is client evidence, not a
    claim that the model owner retired the request; audit server counters too.
    """
    validate_payload(raw, manifest)
    start = validate_clocks(raw)
    if "error" in raw:
        return {"outcome": "failed", "error": raw["error"]}
    sent, headers, end = (
        raw[k] for k in ("sent_perf_ns", "headers_perf_ns", "retired_perf_ns")
    )
    frames = raw["responses"]
    require(start <= sent <= headers <= end, "invalid HTTP clocks")
    require(
        not frames or headers <= frames[0]["perf_ns"] <= frames[-1]["perf_ns"] <= end,
        "SSE receipt outside HTTP lifetime",
    )
    if raw["status"] == 503 and not frames:
        require(
            raw["content_type"].startswith("application/json"), "non-JSON HTTP refusal"
        )
        error = json.loads(raw["body"])["error"]
        require(
            isinstance(error["message"], str) and error["message"],
            "invalid HTTP refusal",
        )
        return {"outcome": "rejected", "headers_ns": headers - start, "error": error}
    if raw["status"] != 200:
        return {"outcome": "failed", "status": raw["status"], "body": raw.get("body")}
    require(raw["content_type"].startswith("text/event-stream"), "HTTP 200 without SSE")
    if disconnect:
        require(not raw.get("eof") and frames, "missing planned disconnect")
        choices = []
        visible = []
        for frame in frames:
            for packet in frame["packets"]:
                require(
                    packet
                    not in (
                        {"name": "data", "value": "[DONE]"},
                        {"name": "event", "value": "error"},
                    ),
                    "terminal marker before disconnect",
                )
            for event in _events(frame["packets"]):
                require(
                    "error" not in event and event.get("usage") is None,
                    "error or usage before disconnect",
                )
                require(
                    len(event["choices"]) <= 1, "multiple choices before disconnect"
                )
                for choice in event["choices"]:
                    require(
                        choice["index"] == 0 and choice.get("finish_reason") is None,
                        "terminal or wrong choice before disconnect",
                    )
                    choices.append(choice["text"])
                    if choice["text"]:
                        visible.append(frame["perf_ns"])
        text = "".join(choices)
        require(
            bool(text) and expected["text"].startswith(text),
            "disconnect content differs from reference",
        )
        stamp = raw["disconnect_perf_ns"]
        require(
            visible == [frames[-1]["perf_ns"]] and visible[0] <= stamp <= end,
            "disconnect did not follow first content",
        )
        return {
            "outcome": "abandoned",
            "first_content_ns": visible[0] - start,
            "disconnect_ns": stamp - start,
        }
    require(
        raw.get("eof") is True and "disconnect_perf_ns" not in raw,
        "completion missing EOF or unexpectedly disconnected",
    )
    usage, clocks = completion_stream(raw, manifest)
    choices = []
    visible = []
    for frame in frames:
        for event in _events(frame["packets"]):
            for choice in event["choices"]:
                choices.append(choice)
                if choice["text"]:
                    visible.append(frame["perf_ns"])
    (finish,) = [c["finish_reason"] for c in choices if c["finish_reason"] is not None]
    actual = {
        "text": "".join(c["text"] for c in choices),
        "finish": finish,
        "usage": {
            key: usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
    }
    return {
        "outcome": "complete",
        "matches_reference": actual == expected,
        "signature": actual,
        "clock_ns": clocks,
        "inter_content_ns": [b - a for a, b in pairwise(visible)],
    }
