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
from qwen4_mixed import (
    TRANSITIONS,
    idle,
    offer,
    replay_schedule,
    request_spec,
    summarize,
)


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


def step_breakdown(trace, peer, long):
    """Join by request and step, never by nearest wall-clock timestamp."""
    assert not trace["truncated"], "incomplete worker trace"
    entries = trace["entries"]
    by_step = {}
    for entry in entries:
        group = by_step.setdefault(entry["step"], {})
        assert entry["request"] not in group
        assert all(other["runner_us"] == entry["runner_us"] for other in group.values())
        group[entry["request"]] = entry

    def steps(row):
        if row["outcome"] == "rejected":
            return []
        selected = [e for e in entries if e["request"] == row["request"]]
        assert selected and all(a["step"] < b["step"] for a, b in pairwise(selected))
        assert sum(e["emit"] for e in selected) == len(row["arrivals_ms"])
        return selected

    prefill = steps(long)
    decode = steps(peer)
    gaps = []
    if decode:
        # This control emits one piece on every step, including its short prompt.
        assert all(e["emit"] for e in decode)
        for entry, (start, end) in zip(
            decode[1:], pairwise(peer["arrivals_ms"]), strict=True
        ):
            group = by_step[entry["step"]]
            gaps.append(
                {
                    "batch_rows": sorted(e["rows"] for e in group.values()),
                    "client_gap_ms": end - start,
                    "before_runner_ms": entry["since_token_us"] / 1000,
                    "runner_ms": entry["runner_us"] / 1000,
                }
            )
    return {
        "peer_gaps": gaps,
        "long_first_runner_ms_from_submit": prefill[0]["age_us"] / 1000
        if prefill
        else None,
        "long_runner_ms": [e["runner_us"] / 1000 for e in prefill],
    }


def report(result, interval_ms=300):
    # The pinned dense plan exposes its lane count through the arena capacity.
    assert result["pages"] == 1330 * result["lanes"], (
        "wrong lane count or history layout"
    )
    schedule = replay_schedule(interval_ms)
    assert result["offers"] == [request_spec(*item) for item in schedule]
    audit(result, schedule)
    rows = result["rows"]
    peer = rows[0].get("arrivals_ms", [])
    train = rows[len(TRANSITIONS) :]
    timing = {}
    if "trace" in result:
        timing = step_breakdown(result["trace"], rows[0], rows[1])
    return {
        **timing,
        "interval_ms": interval_ms,
        "train": summarize(train),
        "completed_long": sum(
            r["kind"] == "long" and r["outcome"] == "completed" for r in train
        ),
        "rejected_indices": [
            i for i, r in enumerate(train) if r["outcome"] == "rejected"
        ],
        "transitions": [r["outcome"] for r in rows[: len(TRANSITIONS)]],
        "peer_gap_ms": rows[0].get("max_gap_ms"),
        # A final piece may already be in flight when the long offer is sent.
        "peer_pieces_after_long_offer": sum(t > rows[1]["sent_ms"] for t in peer),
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
    parser.add_argument(
        "--interval-ms",
        type=int,
        choices=(200, 250, 275, 300),
        default=300,
        help="spacing of the 24 train offers; transitions stay fixed",
    )
    args = parser.parse_args()
    schedule = replay_schedule(args.interval_ms)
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
    print(json.dumps(report(result, args.interval_ms)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: replay requires validation assertions")
    main()
