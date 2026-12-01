import threading
import time
import unittest

from endpoint_arrivals import replay, verify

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
            self.assertTrue(offered_all.wait(5), "arrival loop blocked on an active request")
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
