import unittest
from datetime import datetime

from glimmer_pressure import check_disconnects, summarize


class GlimmerPressure(unittest.TestCase):
    def test_process_samples_bracket_phases(self):
        base = datetime(2026, 12, 26, 12).timestamp()
        phases = [
            ("ready", base + 0.005, base + 0.015),
            ("mixed", base + 0.015, base + 0.035),
        ]
        lines = [
            f"2026/12/26 12:00:00.0{i}0, GPU-a, 42, {value}"
            for i, value in enumerate([100, 100, 140, 110, 100])
        ]
        result = summarize(
            [*lines, lines[-1].replace("42, 100", "43, 900")], 42, phases
        )
        self.assertEqual(result["max_gap_ms"], 10)
        ready, mixed = result["phases"]
        self.assertEqual(ready["peak_mib"], 100)
        self.assertEqual((mixed["peak_mib"], mixed["last_mib"]), (140, 110))
        for invalid in [
            lines[1:],
            lines[:-1],
            [*lines, lines[-1]],
            [*lines, lines[-1].replace(".040", ".150")],
            [lines[0].replace("GPU-a", "GPU-b"), *lines[1:]],
        ]:
            with self.assertRaises(AssertionError):
                summarize(invalid, 42, phases)

    def test_abandonment_requires_partial_and_unstarted_requests(self):
        result = {"active": 1, "queued": 2, "role_to_close_ms": 1400}
        first = {"request": 1, "rows": 1064, "age_us": 500, "runner_us": 1400000}
        survivor = {"request": 3, "rows": 160}
        trace = {"entries": [first, survivor]}
        check_disconnects(result, trace)
        self.assertEqual(trace["entries"], [survivor])
        late = {**first, "rows": 1, "age_us": 1510000, "runner_us": 20000}
        for entries in [[], [first, {"request": 2}], [first] * 278, [first, late]]:
            with self.assertRaises(AssertionError):
                check_disconnects(result, {"entries": entries})
