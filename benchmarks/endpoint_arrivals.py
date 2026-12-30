"""Single-clock, bounded open-loop replay for an independent HTTP client.

The offer clock never waits for request completion. Every declared arrival is
recorded, including those refused by the client concurrency cap. Worker
returns must use the same process's perf_counter_ns clock.
"""

import concurrent.futures
import time

from endpoint_config import count, require

NS_PER_MS = 1_000_000
MAX_INFLIGHT = 128


def _check_schedule(offsets_ms, allow_initial_delay):
    require(
        1 <= len(offsets_ms) <= 4096
        and all(isinstance(key, str) and key for key in offsets_ms)
        and all(count(offset) for offset in offsets_ms.values())
        and list(offsets_ms.values()) == sorted(offsets_ms.values())
        and (allow_initial_delay or next(iter(offsets_ms.values())) == 0),
        "expected 1..4096 sorted millisecond offsets (initial delay requires opt-in)",
    )


def replay(offsets_ms, max_inflight, send, *, max_queued=0, allow_initial_delay=False):
    """Run send(id) once per accepted offer; return rows in declared order.

    Filtered schedules may explicitly retain an initial gap. It counts
    toward the window, and the audit still checks every absolute offset.
    """
    require(
        type(max_inflight) is int and 1 <= max_inflight <= MAX_INFLIGHT,
        f"client inflight limit must be in 1..{MAX_INFLIGHT}",
    )
    require(
        type(max_queued) is int and 0 <= max_queued <= 4096,
        "invalid client queue limit",
    )
    _check_schedule(offsets_ms, allow_initial_delay)

    def dispatch(key):
        result = send(key)
        require(
            isinstance(result, dict), "client attempt must return an attempt record"
        )
        return result

    ledger = {}
    pending = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_inflight) as pool:
        origin = time.perf_counter_ns()
        for key, offset in offsets_ms.items():
            due = origin + offset * NS_PER_MS
            while (delay := due - time.perf_counter_ns()) > 0:
                time.sleep(delay / 1e9)
            # Retire completed requests without waiting for an unfinished one.
            for ready in [future for future in pending if future.done()]:
                ledger[pending.pop(ready)]["request"] = ready.result()
            offered = time.perf_counter_ns()
            row = {"planned_ns": due, "offered_ns": offered, "request": None}
            ledger[key] = row
            if len(pending) < max_inflight + max_queued:
                pending[pool.submit(dispatch, key)] = key
        for ready in concurrent.futures.as_completed(pending):
            ledger[pending[ready]]["request"] = ready.result()
    return {
        "origin_ns": origin,
        "max_inflight": max_inflight,
        "max_queued": max_queued,
        "arrivals": ledger,
    }


def peak_overlap(events):
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    return peak


def verify(ledger, offsets_ms, parse, limits_ms):
    """Audit coverage and clocks; include refusals and failures in goodput.

    parse(request) returns audited elapsed first/last content and [DONE] in
    nanoseconds. An expected transport/protocol failure returns None. The
    clock covers the entire declared schedule and successful drain; for failed
    attempts the request's actual retirement time also extends the window.
    """
    _check_limits(limits_ms)
    return _verify(ledger, offsets_ms, parse, dict.fromkeys(offsets_ms, limits_ms))


def _check_limits(limits_ms):
    require(
        isinstance(limits_ms, dict)
        and limits_ms.keys() == {"first_content", "last_content"}
        and all(type(v) is int and v > 0 for v in limits_ms.values()),
        "invalid diagnostic limits",
    )


def _verify(ledger, offsets_ms, parse, limits_by_id, *, allow_initial_delay=False):
    _check_schedule(offsets_ms, allow_initial_delay)
    origin = ledger["origin_ns"]
    arrives = ledger["arrivals"]
    worker_limit, queue_limit = ledger["max_inflight"], ledger["max_queued"]
    require(
        type(worker_limit) is int
        and 1 <= worker_limit <= MAX_INFLIGHT
        and type(queue_limit) is int
        and 0 <= queue_limit <= 4096,
        "invalid client capacity in ledger",
    )
    require(
        count(origin) and list(arrives) == list(offsets_ms), "wrong arrival coverage"
    )
    rows = []
    retirement = origin
    previous_offer = origin
    active_events = []
    reserved_events = []
    for key, offset in offsets_ms.items():
        entry = arrives[key]
        planned = entry["planned_ns"]
        offer = entry["offered_ns"]
        require(
            count(planned)
            and planned == origin + offset * NS_PER_MS
            and count(offer)
            and offer >= max(planned, previous_offer),
            "offer clock differs from schedule",
        )
        previous_offer = offer
        row = {"id": key, "offer_lag_ns": offer - planned, "outcome": "client_refused"}
        rows.append(row)
        request = entry["request"]
        retirement = max(retirement, offer)
        if request is None:
            continue
        start = request["start_perf_ns"]
        end = request["retired_perf_ns"]
        require(
            request["id"] == key
            and count(start)
            and count(end)
            and offer <= start <= end,
            "request clock or identity differs from offer",
        )
        retirement = max(retirement, end)
        if offer < end:
            reserved_events.extend(((offer, 1), (end, -1)))
        if start < end:
            active_events.extend(((start, 1), (end, -1)))
        row.update(outcome="failed", dispatch_lag_ns=start - planned)
        clock = parse(request)
        if clock is None:
            continue
        first, last, done = (
            clock[key] for key in ("first_content", "last_content", "done_receipt")
        )
        require(
            all(count(value) for value in (first, last, done))
            and first <= last <= done <= end - start,
            "invalid terminal clock",
        )
        row.update(
            outcome="complete",
            first_content_ns=start - planned + first,
            last_content_ns=start - planned + last,
            done_receipt_ns=start - planned + done,
        )
        limits_ms = limits_by_id[key]
        row["within_limits"] = all(
            row[f"{name}_ns"] <= limit * NS_PER_MS for name, limit in limits_ms.items()
        )
    peak = peak_overlap(active_events)
    require(peak <= worker_limit, "client concurrency limit exceeded")
    require(
        peak_overlap(reserved_events) <= worker_limit + queue_limit,
        "client reservation limit exceeded",
    )
    window = retirement - origin
    totals = _counts(rows)
    return {
        "window_ns": window,
        "peak_inflight": peak,
        **totals,
        "goodput_hz": totals["passes"] * 1e9 / window if window else 0.0,
        "rows": rows,
    }


def _counts(rows):
    return {
        "offered": len(rows),
        "completed": sum(row["outcome"] == "complete" for row in rows),
        "failed": sum(row["outcome"] == "failed" for row in rows),
        "client_refused": sum(row["outcome"] == "client_refused" for row in rows),
        "passes": sum(row.get("within_limits", False) for row in rows),
    }


def verify_by_class(
    ledger,
    offsets_ms,
    parse,
    class_by_id,
    limits_by_class,
    *,
    allow_initial_delay=False,
):
    """Verify one mixed schedule with explicit ID -> class -> limits_ms coverage.

    Deadlines run from planned arrival. Only completed requests can miss them.
    Class contributions use the entire run window, not isolated class rates.
    """
    require(
        isinstance(class_by_id, dict)
        and class_by_id.keys() == offsets_ms.keys()
        and all(isinstance(c, str) and c.strip() for c in class_by_id.values())
        and isinstance(limits_by_class, dict)
        and set(class_by_id.values()) == limits_by_class.keys(),
        "wrong workload class coverage",
    )
    for limits in limits_by_class.values():
        _check_limits(limits)
    limits_by_id = {key: limits_by_class[c] for key, c in class_by_id.items()}
    report = _verify(
        ledger, offsets_ms, parse, limits_by_id, allow_initial_delay=allow_initial_delay
    )
    groups = {c: [] for c in limits_by_class}
    for row in report["rows"]:
        row["workload_class"] = class_by_id[row["id"]]
        groups[row["workload_class"]].append(row)

    window = report["window_ns"]
    report["by_class"] = {}
    for name, rows in groups.items():
        counts = _counts(rows)
        counts["goodput_contribution_hz"] = (
            counts["passes"] * 1e9 / window if window else 0.0
        )
        report["by_class"][name] = counts
    for counts in [report, *report["by_class"].values()]:
        counts["deadline_misses"] = counts["completed"] - counts["passes"]
        counts["pass_fraction"] = counts["passes"] / counts["offered"]
    return report
