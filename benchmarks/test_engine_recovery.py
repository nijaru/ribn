import unittest

from engine_recovery import (
    PROBES,
    check_probes,
    check_recovery,
    check_saturation,
    schedule,
    summarize_phases,
)


def fixture():
    rows = []
    timing = {}
    for key in schedule():
        rows.append(
            {
                "id": key,
                "outcome": "complete",
                "first_content_ns": 12_000_000,
                "done_receipt_ns": 20_000_000,
            }
        )
        timing[key] = dict.fromkeys(
            ("prepare_ms", "wait_ms", "runner_ms", "outside_ms"), 1
        )
    return rows, timing


class EngineRecovery(unittest.TestCase):
    def test_scheduled_latency_and_receipt_throughput_use_different_windows(self):
        rows, timing = fixture()
        self.assertEqual(len(rows), 380)
        self.assertEqual(schedule()["load:319"], 13975)
        self.assertEqual(schedule()["recovery:0"], 15000)
        last = next(r for r in rows if r["id"] == "load:319")
        last["done_receipt_ns"] = 25_000_000
        phases = summarize_phases(rows, timing, {})
        self.assertEqual(phases["load"]["complete"], 320)
        self.assertEqual(phases["load"]["tokens_s"], 319 * 12 / 8)
        self.assertEqual(phases["transition"]["tokens_s"], 72)
        self.assertEqual(phases["recovery"]["tokens_s"], 60)

    def test_client_refusal_is_not_admission_rejection(self):
        rows, timing = fixture()
        rows[30]["outcome"] = "client_refused"
        with self.assertRaisesRegex(ValueError, "client refused"):
            summarize_phases(rows, timing, {})

    def test_latency_or_rate_regression_fails_even_without_rejections(self):
        rows, timing = fixture()
        report = summarize_phases(rows, timing, {})
        report.update(dispatch_max_ms=1, gap_max_ms=10, reject_max_ms=1)
        check_recovery(report)
        for key, value in [
            ("first_ms", 20),
            ("done_ms", 30),
            ("tokens_s", 57.6),
            ("rejected", 1),
        ]:
            bad = {**report, "recovery": {**report["recovery"], key: value}}
            with self.assertRaises(ValueError):
                check_recovery(bad)

    def test_sustained_load_requires_both_outcomes_each_second(self):
        rejected = {f"load:{i}" for i in range(0, 320, 2)}
        check_saturation(rejected)
        for partial in (set(), {"load:0"}, set(schedule())):
            with self.assertRaisesRegex(ValueError, "not sustained"):
                check_saturation(partial)

    def test_probe_coverage_per_route(self):
        samples = [
            (p, t, t + 1_000_000)
            for t in range(0, 20_000_000_000, 500_000_000)
            for p in PROBES
        ]
        self.assertEqual(check_probes(samples, 0), 1)
        del samples[8]
        with self.assertRaisesRegex(ValueError, "coverage"):
            check_probes(samples, 0)
