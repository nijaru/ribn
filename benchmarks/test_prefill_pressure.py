import unittest

from prefill_pressure import arrival, compare, prompts, verify_boundary


class PrefillPressure(unittest.TestCase):
    def test_boundary_lengths_and_continuous_incumbent_progress(self):
        schedule = prompts(True)
        self.assertEqual(len({text[:2] for _, text in schedule}), 40)
        for i in range(0, 40, 10):
            self.assertEqual(
                sorted(len(text) for _, text in schedule[i : i + 10]),
                list(range(184, 194)),
            )
        row = {
            "digit": "00",
            "incumbent": {"output": ["", "", {"prompt_tokens": 185}]},
            "peer": {"output": ["", "", {"prompt_tokens": 6}]},
        }
        steps = [{"step": 3, "rows": 96}, {"step": 4, "rows": 89}]
        verify_boundary(row, steps, {3: 2, 4: 3})
        with self.assertRaisesRegex(ValueError, "skipped"):
            verify_boundary(row, steps, {3: 2, 4: 4})
        row["digit"] = "01"
        with self.assertRaisesRegex(ValueError, "lengths"):
            verify_boundary(row, steps, {3: 2, 4: 3})

    def test_split_peer_does_not_emit_on_first_scheduled_row(self):
        calls = [
            {"runner_us": 10000, "gap_us": None},
            {"runner_us": 8000, "gap_us": 5},
            {"runner_us": 11000, "gap_us": 8},
            {"runner_us": 12000, "gap_us": 3},
        ]
        incumbent = [
            {"step": 4, "runner_us": 10000, "emit": False},
            {"step": 5, "emit": False},
            {"step": 6, "emit": True},
        ]
        peer = [
            {"step": 6, "age_us": 16213, "prepare_us": 200, "emit": False},
            {"step": 7, "age_us": 27216, "runner_us": 12000, "emit": True},
        ]
        indices = {4: 0, 5: 1, 6: 2, 7: 3}
        phase = arrival(incumbent, peer, calls, indices)
        self.assertEqual(phase["chunks"], 3)
        self.assertEqual(phase["peer_chunks"], 2)
        self.assertEqual(phase["wait_ms"], 16.013)
        self.assertEqual(phase["peer_to_emit_ms"], 23.003)
        peer[0]["age_us"] = 6000
        with self.assertRaisesRegex(ValueError, "missed initial prefill"):
            arrival(incumbent, peer, calls, indices)

    def test_compare_matches_both_streams_by_prompt_not_latency(self):
        def pair(digit, done, text):
            return {
                "digit": digit,
                "incumbent": {"output": [text, "length", {}], "done_ms": done},
                "peer": {"output": ["Paris", "length", {}]},
            }

        reference = [pair("0", 150, "1, 2")]
        compare([pair("0", 100, "1, 2")], reference)
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            compare([pair("0", 100, "2, 3")], reference)
        with self.assertRaisesRegex(ValueError, "unmatched prompt"):
            compare([pair("1", 100, "1, 2")], reference)
