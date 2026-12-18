"""Qwen4 endpoint controls for matched greedy completions and first tokens."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from itertools import pairwise
from pathlib import Path
from time import monotonic, sleep

from qwen4_http import IDS, PIECES, post


def natural_cases():
    return json.loads(Path(__file__).with_name("qwen4_natural.json").read_text())


def trial(ids=IDS, expected=PIECES):
    started = monotonic()
    times = []
    pieces = []
    usage = finish = None
    done = False
    with post(
        ids,
        max_tokens=len(expected),
        stream=True,
        stream_options={"include_usage": True},
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            assert "error" not in event, event
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                if choice["text"]:
                    times.append(monotonic())
                    pieces.append(choice["text"])
                finish = choice.get("finish_reason") or finish
    elapsed = monotonic() - started
    assert done and finish == "length", (done, finish)
    assert usage and (usage["prompt_tokens"], usage["completion_tokens"]) == (
        len(ids),
        len(expected),
    ), usage
    assert pieces == expected, (expected, pieces)
    return {
        "ttft_ms": 1000 * (times[0] - started),
        "decode_tps": (len(times) - 1) / (times[-1] - times[0])
        if len(times) > 1
        else None,
        "decode_ms": [1000 * (b - a) for a, b in pairwise(times)],
        "elapsed_ms": 1000 * elapsed,
        "pieces": pieces,
    }


def metrics():
    with closing(HTTPConnection("127.0.0.1", 18080, timeout=5)) as conn:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            assert response.status == 200
            return {
                name: float(value)
                for line in response.read().decode().splitlines()
                if line.startswith("ribn_")
                for name, value in [line.split()]
            }


def wait_for(predicate):
    deadline = monotonic() + 3
    while not predicate(snapshot := metrics()):
        assert monotonic() < deadline, snapshot
        sleep(0.005)
    return snapshot


def paired():
    with ThreadPoolExecutor(max_workers=2) as executor:
        started = monotonic()
        peers = [executor.submit(trial) for _ in range(2)]
        wait_for(lambda m: m["ribn_active_requests"] == 2)
        rows = [peer.result(timeout=5.0) for peer in peers]
        elapsed = monotonic() - started
    return {"pair_ms": 1000 * elapsed, "rows": rows}


def recovery(two_lanes=False):
    before = metrics()
    with ThreadPoolExecutor(max_workers=1) as executor:
        with post(IDS, stream=True, max_tokens=128) as stream:
            first = next(line for line in stream if line.startswith(b"data:"))
            assert json.loads(first[5:])["choices"][0]["text"] == " Paris"
            peer = executor.submit(trial)
            if two_lanes:
                wait_for(lambda m: m["ribn_active_requests"] == 2)
            else:
                wait_for(
                    lambda m: (
                        m["ribn_waiting_requests"] == m["ribn_active_requests"] == 1
                    )
                )
            closed = monotonic()
        wait_for(
            lambda m: m["ribn_cancelled_total"] == before["ribn_cancelled_total"] + 1
        )
        observed = monotonic()
        peer.result(timeout=5.0)
        finished = monotonic()
        wait_for(
            lambda m: (
                m["ribn_active_requests"] == m["ribn_waiting_requests"] == 0
                and m["ribn_arena_free_pages"] == m["ribn_arena_total_pages"] > 0
                and m["ribn_arena_pending_free_pages"] == 0
            )
        )
    return {
        "cancel_observed_ms": 1000 * (observed - closed),
        "peer_done_ms": 1000 * (finished - closed),
    }


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise SystemExit("Run without -O: this probe requires validation assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recovery", action="store_true", help="also test Ribn cancellation metrics"
    )
    parser.add_argument(
        "--paired", action="store_true", help="require a two-lane Ribn server"
    )
    parser.add_argument(
        "--natural",
        action="store_true",
        help="also time one-token reading comprehension",
    )
    args = parser.parse_args()
    for i in range(11):
        print(json.dumps({"trial": i, **trial()}), flush=True)
    if args.natural:
        cases = natural_cases()
        for i in range(6):
            for case in cases:
                row = {
                    "case": case["name"],
                    "trial": i,
                    "prompt_tokens": len(case["ids"]),
                }
                result = trial(case["ids"], [case["answer"]])
                print(json.dumps({**row, **result}), flush=True)
    if args.paired:
        for i in range(4):
            print(json.dumps({"paired": i, **paired()}), flush=True)
    if args.recovery:
        for i in range(3):
            print(json.dumps({"recovery": i, **recovery(args.paired)}), flush=True)
