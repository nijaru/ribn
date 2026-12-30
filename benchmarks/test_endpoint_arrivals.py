import threading
import time
import unittest

from endpoint_arrivals import NS_PER_MS, replay, verify, verify_by_class

LIMITS = {"first_content": 500, "last_content": 2000}


def clock(request):
    return request.get("clock")


class Arrivals(unittest.TestCase):
    def test_due_offers_do_not_wait_for_a_running_request(self):
        offered_all = threading.Event()
        calls = []

        class Trace(dict):
            def items(self):
                yield from super().items()
                offered_all.set()

        def send(key):
            calls.append(key)
            start = time.perf_counter_ns()
            self.assertTrue(
                offered_all.wait(5), "arrival loop blocked on an active request"
            )
            return {
                "id": key,
                "start_perf_ns": start,
                "retired_perf_ns": time.perf_counter_ns(),
            }

        trace = Trace(a=0, b=0, c=0)
        ledger = replay(trace, 1, send, max_queued=1)
        self.assertEqual(calls, ["a", "b"])
        result = verify(ledger, trace, clock, LIMITS)
        self.assertEqual(
            (result["offered"], result["failed"], result["client_refused"]), (3, 2, 1)
        )
        self.assertIsNone(ledger["arrivals"]["c"]["request"])
        a, b, c = ledger["arrivals"].values()
        self.assertLess(c["offered_ns"], a["request"]["retired_perf_ns"])
        self.assertGreaterEqual(
            b["request"]["start_perf_ns"], a["request"]["retired_perf_ns"]
        )
        self.assertEqual(result["peak_inflight"], 1)

    def test_first_content_gate_uses_planned_not_dispatch_clock(self):
        trace = {"early": 0, "late": 5}
        ledger = {"origin_ns": 100, "max_inflight": 1, "max_queued": 1, "arrivals": {}}
        for key, offset in trace.items():
            due = 100 + offset * 1_000_000
            start = due + (900_000_000 if key == "late" else 0)
            ledger["arrivals"][key] = {
                "planned_ns": due,
                "offered_ns": due,
                "request": {
                    "id": key,
                    "start_perf_ns": start,
                    "retired_perf_ns": start + 100_000_000,
                    "clock": {
                        "first_content": 20_000_000,
                        "last_content": 60_000_000,
                        "done_receipt": 70_000_000,
                    },
                },
            }
        result = verify(ledger, trace, clock, LIMITS)
        self.assertEqual((result["passes"], result["completed"]), (1, 2))
        self.assertEqual(result["rows"][1]["first_content_ns"], 920_000_000)
        self.assertEqual(result["window_ns"], 1_005_000_000)
        ledger["arrivals"]["late"]["planned_ns"] += 1
        with self.assertRaisesRegex(ValueError, "offer clock"):
            verify(ledger, trace, clock, LIMITS)

    def test_mixed_deadlines_and_all_offers_share_one_drain_window(self):
        trace = {"a": 0, "b": 10, "c": 20, "d": 30, "e": 40}
        classes = {
            "e": "blocked",
            "d": "blocked",
            "c": "short",
            "b": "long",
            "a": "short",
        }
        limits = {
            "short": {"first_content": 10, "last_content": 15},
            "long": {"first_content": 20, "last_content": 30},
            "blocked": LIMITS,
        }
        entries = {}
        ledger = {
            "origin_ns": 0,
            "max_inflight": 3,
            "max_queued": 0,
            "arrivals": entries,
        }
        for key, offset in trace.items():
            due = offset * NS_PER_MS
            offer = due + (5 * NS_PER_MS if key in "bc" else 0)
            entries[key] = {"planned_ns": due, "offered_ns": offer, "request": None}
            if key == "e":
                continue
            start = offer + (5 * NS_PER_MS if key in "bc" else 0)
            request = {
                "id": key,
                "start_perf_ns": start,
                "retired_perf_ns": 1_000_000_000,
            }
            entries[key]["request"] = request
            if key != "d":
                request.update(
                    retired_perf_ns=start + 25 * NS_PER_MS,
                    clock={
                        "first_content": 5 * NS_PER_MS,
                        "last_content": 15 * NS_PER_MS,
                        "done_receipt": 20 * NS_PER_MS,
                    },
                )
        result = verify_by_class(ledger, trace, clock, classes, limits)
        self.assertEqual(result["window_ns"], 1_000_000_000)
        self.assertEqual(result["goodput_hz"], 2)
        self.assertEqual(result["pass_fraction"], 2 / 5)
        self.assertEqual(result["deadline_misses"], 1)  # c misses both, counted once
        self.assertEqual(result["rows"][2]["last_content_ns"], 25 * NS_PER_MS)
        self.assertEqual(result["rows"][4]["workload_class"], "blocked")
        groups = result["by_class"]
        self.assertEqual(groups["short"]["pass_fraction"], 0.5)
        self.assertEqual(groups["long"]["goodput_contribution_hz"], 1)
        self.assertNotIn("goodput_hz", groups["long"])
        self.assertEqual(groups["blocked"]["failed"], 1)
        self.assertEqual(groups["blocked"]["client_refused"], 1)
        self.assertEqual(groups["blocked"]["deadline_misses"], 0)
        for field in (
            "offered",
            "passes",
            "completed",
            "deadline_misses",
            "failed",
            "client_refused",
        ):
            self.assertEqual(result[field], sum(g[field] for g in groups.values()))
        # b delivers first content on time but finishes 1 ms past its new limit.
        limits["long"]["last_content"] = 24
        late = verify_by_class(ledger, trace, clock, classes, limits)
        self.assertEqual(late["by_class"]["long"]["deadline_misses"], 1)
        self.assertEqual(late["goodput_hz"], 1)

        entries["d"]["request"]["id"] = "a"
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_by_class(ledger, trace, clock, classes, limits)

    def test_class_coverage_includes_refusals_and_unused_limits_are_rejected(self):
        ledger = {
            "origin_ns": 0,
            "max_inflight": 1,
            "max_queued": 0,
            "arrivals": {"a": {"planned_ns": 0, "offered_ns": 1, "request": None}},
        }
        for classes, limits in (
            ({}, {}),
            ({"a": "x", "extra": "x"}, {"x": LIMITS}),
            ({"a": " "}, {" ": LIMITS}),
            ({"a": "x"}, {}),
            ({"a": "x"}, {"x": LIMITS, "unused": LIMITS}),
            ({"a": "x"}, {"x": dict(LIMITS, last_content=True)}),
        ):
            with (
                self.subTest(classes=classes, limits=limits),
                self.assertRaises(ValueError),
            ):
                verify_by_class(ledger, {"a": 0}, clock, classes, limits)

    def test_delayed_first_offer_and_larger_cap_are_audited(self):
        def send(key):
            now = time.perf_counter_ns()
            return {"id": key, "start_perf_ns": now, "retired_perf_ns": now}

        offsets = {"long": 1}
        data = replay(offsets, 128, send, allow_initial_delay=True)
        self.assertEqual(
            data["arrivals"]["long"]["planned_ns"], data["origin_ns"] + NS_PER_MS
        )
        args = (data, offsets, clock, {"long": "x"}, {"x": LIMITS})
        with self.assertRaises(ValueError):
            verify_by_class(*args)
        self.assertGreaterEqual(
            verify_by_class(*args, allow_initial_delay=True)["window_ns"], NS_PER_MS
        )
        data["max_inflight"] = 129
        with self.assertRaisesRegex(ValueError, "capacity"):
            verify_by_class(*args, allow_initial_delay=True)
        with self.assertRaisesRegex(ValueError, "inflight"):
            replay({"a": 0}, 129, self.fail)

    def test_wrong_capacity_and_missing_attempt_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "attempt record"):
            replay({"a": 0}, 1, lambda _: None)
        trace = {"a": 0, "b": 0}
        entries = {
            key: {
                "planned_ns": 10,
                "offered_ns": 10,
                "request": {
                    "id": key,
                    "start_perf_ns": start,
                    "retired_perf_ns": start + 20,
                },
            }
            for key, start in (("a", 15), ("b", 35))
        }
        ledger = {
            "origin_ns": 10,
            "max_inflight": 1,
            "max_queued": 1,
            "arrivals": entries,
        }
        self.assertEqual(verify(ledger, trace, clock, LIMITS)["peak_inflight"], 1)
        ledger["max_queued"] = 0
        with self.assertRaisesRegex(ValueError, "reservation limit exceeded"):
            verify(ledger, trace, clock, LIMITS)

    def test_empty_unsorted_and_invalid_limits_are_rejected(self):
        for trace in ({}, {"a": 1}, {"a": 0, "b": 2, "c": 1}, {"a": False}):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                replay(trace, 1, self.fail)
        with self.assertRaises(ValueError):
            replay({"a": 0}, 0, self.fail)
