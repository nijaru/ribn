"""Compare direct and loopback token-ID replay without assuming completion order."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from math import isfinite
from time import monotonic

from qwen4_endpoint import wait_for
from qwen4_http import PIECES
from qwen4_mixed import TRAIN, TRANSITIONS, idle, offer, request_spec, summarize


def http(schedule):
    before = wait_for(idle)
    with ThreadPoolExecutor(max_workers=len(schedule)) as pool:
        origin = monotonic() + 0.1
        tasks = [pool.submit(offer, origin, at, kind) for at, kind in schedule]
        rows = [task.result() for task in tasks]
    after = wait_for(idle)
    accepted = after["ribn_requests_total"] - before["ribn_requests_total"]
    cancelled = after["ribn_cancelled_total"] - before["ribn_cancelled_total"]
    return {
        "rows": rows,
        "completed": accepted - cancelled,
        "cancelled": cancelled,
        "pages": after["ribn_arena_total_pages"],
    }


def audit(result, schedule):
    rows = result["rows"]
    assert result["pages"] > 0
    for row, (at, kind) in zip(rows, schedule, strict=True):
        assert (row["planned_ms"], row["kind"]) == (at, kind)
        arrivals = row.get("arrivals_ms", [])
        times = [at, row["sent_ms"], *arrivals, row["end_ms"]]
        assert all(map(isfinite, times)) and times == sorted(times), row
        assert row["sent_ms"] - at < 25, ("dispatch lag", row)
        if row["outcome"] == "rejected":
            assert not arrivals and not row.get("pieces")
            continue
        cut = request_spec(at, kind)["disconnect_after"]
        assert row["outcome"] == ("disconnect" if cut else "completed"), row
        expected = ["'"] if kind == "long" else PIECES[:cut]
        assert row["pieces"] == expected and len(arrivals) == len(expected), row
        row["max_gap_ms"] = max((b - a for a, b in pairwise(arrivals)), default=0)
    for key, outcome in [("completed", "completed"), ("cancelled", "disconnect")]:
        assert result[key] == sum(r["outcome"] == outcome for r in rows), key


def report(result):
    # The pinned dense plan exposes its lane count through the arena capacity.
    assert result["pages"] == 1330 * result["lanes"], (
        "wrong lane count or history layout"
    )
    assert result["offers"] == [request_spec(*item) for item in TRANSITIONS + TRAIN]
    audit(result, TRANSITIONS + TRAIN)
    rows = result["rows"]
    peer = rows[0].get("arrivals_ms", [])
    train = rows[len(TRANSITIONS) :]
    return {
        "train": summarize(train),
        "completed_long": sum(
            r["kind"] == "long" and r["outcome"] == "completed" for r in train
        ),
        "rejected_indices": [
            i for i, r in enumerate(train) if r["outcome"] == "rejected"
        ],
        "transitions": [r["outcome"] for r in rows[: len(TRANSITIONS)]],
        "peer_gap_ms": rows[0].get("max_gap_ms"),
        "long_offered_during_peer": bool(
            peer and peer[0] < rows[1]["sent_ms"] < peer[-1]
        ),
        "max_dispatch_lag_ms": max(r["sent_ms"] - r["planned_ms"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direct", help="path to the Rust replay executable, otherwise use HTTP"
    )
    parser.add_argument("--lanes", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    schedule = TRANSITIONS + TRAIN
    specs = [request_spec(*item) for item in schedule]
    if args.direct:
        result = json.loads(
            subprocess.check_output(
                [args.direct, str(args.lanes)],
                input=json.dumps(specs),
                text=True,
                timeout=180,
            )
        )
    else:
        result = http(schedule)
    result.update(
        path="direct" if args.direct else "http", lanes=args.lanes, offers=specs
    )
    print(json.dumps(result), flush=True)
    print(json.dumps(report(result)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: replay requires validation assertions")
    main()
