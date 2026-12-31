import unittest

from engine_recovery import (
    PROBES,
    check_entry_histograms,
    check_probes,
    check_recovery,
    check_saturation,
    class_summary,
    payload,
    schedule,
    score_mixed,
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
    def test_entry_histograms_use_only_first_call_and_subtract_preparation(self):
        entries = {
            1: [{"age_us": 250, "prepare_us": 50}, {"age_us": 300, "prepare_us": 50}]
        }
        metrics = {}
        for name, total, below in [
            ("preparation_seconds", 50, 1),
            ("first_runner_wait_seconds", 200, 0),
        ]:
            metrics.update(
                {
                    name + "_count": 1,
                    name + "_sum": total / 1e6,
                    name + '_bucket{le="0.00005"}': below,
                    name + '_bucket{le="+Inf"}': 1,
                }
            )
        check_entry_histograms(metrics, entries)
        for key, value in metrics.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_entry_histograms({**metrics, key: value + 1}, entries)

    def test_permutations_preserve_population_and_slot_clocks(self):
        base = schedule()
        for seed in (None, 0, 471):
            normal = schedule(jitter_seed=seed)
            swapped = schedule(swap=True, jitter_seed=seed)
            self.assertEqual(normal, schedule(jitter_seed=seed))
            self.assertEqual(normal.keys(), base.keys())
            self.assertEqual(list(normal.values()), list(swapped.values()))
            for key, due in base.items():
                if key.startswith("load:"):
                    peer = f"load:{int(key.split(':')[1]) ^ 1}"
                    self.assertEqual(swapped[peer], normal[key])
                    self.assertNotEqual(
                        payload(peer, True)["max_tokens"],
                        payload(key, True)["max_tokens"],
                    )
                    self.assertTrue(due <= normal[key] < due + 25)
                else:
                    self.assertEqual(swapped[key], due)
            if seed is not None:
                self.assertNotEqual(normal, base)

    def test_swapped_receipts_follow_slot_not_request_index(self):
        rows, timing = fixture()
        # Offer 318 is the final (short) request after swapping, so a
        # 25 ms completion belongs to transition, not load.
        row = next(r for r in rows if r["id"] == "load:318")
        row["done_receipt_ns"] = 25_000_000
        phases = summarize_phases(rows, timing, {}, schedule(swap=True), mixed=True)
        self.assertEqual(phases["load"]["tokens_s"], (160 * 24 - 8) / 8)

    def test_scheduled_latency_and_receipt_throughput_use_different_windows(self):
        rows, timing = fixture()
        self.assertEqual(len(rows), 380)
        self.assertEqual(schedule()["load:319"], 13975)
        self.assertEqual(schedule()["recovery:0"], 15000)
        last = next(r for r in rows if r["id"] == "load:319")
        last["done_receipt_ns"] = 25_000_000
        phases = summarize_phases(rows, timing, {}, schedule())
        self.assertEqual(phases["load"]["complete"], 320)
        self.assertEqual(phases["load"]["tokens_s"], 319 * 12 / 8)
        self.assertEqual(phases["transition"]["tokens_s"], 72)
        self.assertEqual(phases["recovery"]["tokens_s"], 60)

    def test_mixed_deadlines_count_rejections_and_late_completions(self):
        rows, timing = fixture()
        by_key = {row["id"]: row for row in rows}
        by_key["load:0"]["outcome"] = "failed"
        by_key["load:1"]["done_receipt_ns"] = 450_000_001
        by_key["load:2"]["done_receipt_ns"] = 450_000_000
        by_key["load:3"]["first_content_ns"] = 150_000_001
        by_key["load:3"]["done_receipt_ns"] = 200_000_000
        by_key["transition:1"]["outcome"] = "failed"
        result = score_mixed(rows, schedule())
        self.assertEqual(
            result["classes"][8],
            {
                "offered": 160,
                "complete": 159,
                "on_time": 158,
                "max_consecutive_rejections": 1,
            },
        )
        self.assertEqual(result["classes"][16]["on_time"], 159)
        self.assertEqual(result["on_time_hz"], 317 / 8)
        self.assertEqual(result["worst_class_share"], 158 / 160)
        self.assertEqual(result["stable_ms"], 400)
        phases = summarize_phases(
            rows, timing, {"load:0", "transition:1"}, schedule(), mixed=True
        )
        self.assertEqual(phases["base"]["tokens_s"], 59.2)
        by_key["recovery:24"]["done_receipt_ns"] = 300_000_001
        self.assertIsNone(score_mixed(rows, schedule())["stable_ms"])

    def test_late_completion_breaks_rejection_streak(self):
        refused = (False, False)
        late = (True, False)
        group = [refused, refused, late, refused, refused, refused]
        self.assertEqual(class_summary(group)["max_consecutive_rejections"], 3)

    def test_mixed_long_prefixes_are_distinct_across_phases(self):
        requests = [payload(key, True) for key in schedule()]
        long = [r["prompt"][:4] for r in requests if r["max_tokens"] == 16]
        self.assertEqual(len(long), len(set(long)))
        for i in range(30, 350, 4):
            self.assertEqual(
                sorted(r["max_tokens"] for r in requests[i : i + 4]), [8, 8, 16, 16]
            )

    def test_client_refusal_is_not_admission_rejection(self):
        rows, timing = fixture()
        rows[30]["outcome"] = "client_refused"
        with self.assertRaisesRegex(ValueError, "client refused"):
            summarize_phases(rows, timing, {}, schedule())

    def test_latency_or_rate_regression_fails_even_without_rejections(self):
        rows, timing = fixture()
        report = summarize_phases(rows, timing, {}, schedule())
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
        check_saturation(rejected, schedule())
        for partial in (set(), {"load:0"}, set(schedule())):
            with self.assertRaisesRegex(ValueError, "not sustained"):
                check_saturation(partial, schedule())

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
