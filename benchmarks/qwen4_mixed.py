"""Fixed-arrival packed Qwen4 probe. Run against an isolated --max-requests 3 server."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from time import monotonic, sleep

from qwen4_endpoint import wait_for
from qwen4_http import IDS, PIECES, post

LONG = [100 + (i * 197 + i // 19) % 30000 for i in range(64)]
# Keep the two transitions separate from the pressure train. No arrival
# depends on a previous request finishing, including the replacement.
TRANSITIONS = [
    (0, "peer"),
    (50, "long"),
    (600, "cancel"),
    (630, "survivor"),
    (685, "replacement"),
]


def replay_schedule(interval_ms=300):
    """Change only the train spacing, never the transition probes or mix."""
    return TRANSITIONS + [
        (3200 + interval_ms * i, "long" if i % 5 == 2 else "short") for i in range(24)
    ]


def request_spec(at, kind):
    return {
        "planned_ms": at,
        "kind": kind,
        "prompt": LONG if kind == "long" else IDS,
        "max_tokens": {"long": 1, "cancel": 128}.get(kind, 10),
        "disconnect_after": 5 if kind == "cancel" else None,
    }


def consume(response, origin, kind):
    if response.status == 503:
        error = json.load(response)["error"]
        assert (
            error["type"] == "server_error"
            and "request slots exhausted" in error["message"]
        ), error
        return {"outcome": "rejected", "error": error["message"]}
    disconnect_after = request_spec(0, kind)["disconnect_after"]
    pieces, arrivals = [], []
    finish = usage = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            if choice["text"]:
                arrivals.append((monotonic() - origin) * 1000)
                pieces.append(choice["text"])
                if len(pieces) == disconnect_after:
                    assert pieces == PIECES[:disconnect_after]
                    return {
                        "outcome": "disconnect",
                        "arrivals_ms": arrivals,
                        "pieces": pieces,
                    }
            finish = choice.get("finish_reason") or finish
    else:
        raise AssertionError("missing [DONE]")
    assert kind != "cancel" and finish == "length", (kind, finish)
    prompt, count = (64, 1) if kind == "long" else (5, 10)
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (prompt, count), (
        usage
    )
    # The native 64-row reference emits token 220 (space). Identical
    # but wrong mixed outputs must not pass by agreeing with each other.
    assert pieces == ([" "] if kind == "long" else PIECES), pieces
    gap = max((b - a for a, b in pairwise(arrivals)), default=0)
    return {
        "outcome": "completed",
        "pieces": pieces,
        "arrivals_ms": arrivals,
        "max_gap_ms": gap,
    }


def offer(origin, at, kind):
    spec = request_spec(at, kind)
    sleep(max(0, origin + at / 1000 - monotonic()))
    sent = (monotonic() - origin) * 1000
    with post(
        spec["prompt"],
        status=(200, 503),
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=spec["max_tokens"],
    ) as response:
        row = consume(response, origin, kind)
    return {
        "kind": kind,
        "planned_ms": at,
        "sent_ms": sent,
        "end_ms": (monotonic() - origin) * 1000,
        **row,
    }


def summarize(rows):
    complete = [r for r in rows if r["outcome"] == "completed"]
    assert len(complete) + sum(r["outcome"] == "rejected" for r in rows) == len(rows)
    useful = [
        r
        for r in complete
        if r["end_ms"] - r["planned_ms"] <= 1000 and r["max_gap_ms"] <= 250
    ]
    seconds = (max(r["end_ms"] for r in rows) - rows[0]["planned_ms"]) / 1000
    return {
        "offered": len(rows),
        "completed": len(complete),
        "rejected": len(rows) - len(complete),
        "useful": len(useful),
        "seconds": seconds,
        "useful_rps": len(useful) / seconds,
        "output_tps": sum(len(r["pieces"]) for r in complete) / seconds,
    }


def idle(m):
    return (
        m["ribn_active_requests"]
        == m["ribn_waiting_requests"]
        == m["ribn_arena_pending_free_pages"]
        == 0
        and m["ribn_arena_free_pages"] == m["ribn_arena_total_pages"] > 0
    )


def wave():
    # Keep cold initialization out of the fixed overlap window.
    for kind in ("peer", "long"):
        warmup = offer(monotonic(), 0, kind)
        assert warmup["outcome"] == "completed", warmup
    before = wait_for(idle)
    schedule = replay_schedule()
    with ThreadPoolExecutor(max_workers=len(schedule)) as pool:
        origin = monotonic() + 0.1
        tasks = [pool.submit(offer, origin, at, kind) for at, kind in schedule]
        rows = [t.result() for t in tasks]
    print(json.dumps({"rows": rows}), flush=True)
    assert max(r["sent_ms"] - r["planned_ms"] for r in rows) < 25, "dispatch lag"
    assert [r["outcome"] for r in rows[:5]] == [
        "completed",
        "completed",
        "disconnect",
        "completed",
        "completed",
    ]
    assert rows[0]["arrivals_ms"][0] < rows[1]["sent_ms"] < rows[0]["arrivals_ms"][-1]
    assert (
        rows[3]["sent_ms"] < rows[2]["end_ms"] < rows[4]["sent_ms"] < rows[3]["end_ms"]
    )
    after = wait_for(
        lambda m: (
            idle(m) and m["ribn_cancelled_total"] == before["ribn_cancelled_total"] + 1
        )
    )
    assert after["ribn_requests_total"] - before["ribn_requests_total"] == sum(
        r["outcome"] != "rejected" for r in rows
    )
    print(
        json.dumps(
            {
                "train": summarize(rows[len(TRANSITIONS) :]),
                "peer_gap_ms": rows[0]["max_gap_ms"],
                "survivor_ms": rows[3]["end_ms"] - rows[3]["planned_ms"],
                "long": rows[1]["pieces"],
                "idle": after,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: this probe requires validation assertions")
    wave()
