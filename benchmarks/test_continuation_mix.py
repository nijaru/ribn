import unittest

from continuation_mix import cells, check_request, expected_reuse, prompts, summarize


class MixedHistories(unittest.TestCase):
    def test_reverse_keeps_prompt_and_gap_identity(self):
        forward = list(cells(False))
        self.assertEqual(forward, list(reversed(list(cells(True)))))
        self.assertEqual(len({case["revision"] for case in forward}), 28)
        self.assertEqual(sum(len(list(prompts(c))) for c in forward), 132)
        for case in forward:
            prime, *gap, lookup, peer = prompts(case)
            self.assertEqual(len(gap), case["distance"])
            self.assertEqual(lookup[2], "South" if case["edit"] == 76 else "North")
            self.assertEqual((prime[2], peer[2]), ("East", "East"))
            for _, body, _ in gap:
                self.assertEqual(body.count('    "worker_'), case["size"])

    def test_shorter_checkpoint_survives_edit_but_not_medium_gap(self):
        case = {"distance": 0, "size": 0, "edit": 76}
        self.assertEqual(expected_reuse(case, "768"), 768)
        self.assertEqual(expected_reuse(case, "1024"), 0)
        case.update(distance=1, size=80, edit=None)
        self.assertEqual(expected_reuse(case, "768"), 0)
        self.assertEqual(expected_reuse(case, "1024"), 1024)
        self.assertEqual(expected_reuse(case, "paged"), 1072)
        case.update(size=96)
        self.assertEqual(expected_reuse(case, "paged"), 944)
        case.update(distance=3)
        self.assertEqual(expected_reuse(case, "paged"), 0)

    def test_trace_depth_is_independent_of_usage(self):
        row = {
            "role": "lookup",
            "start": 1,
            "headers": 2,
            "end": 3,
            "finish": "length",
            "text": "North",
            "usage": {
                "prompt_tokens": 769,
                "completion_tokens": 1,
                "total_tokens": 770,
                "prompt_tokens_details": {"cached_tokens": 768},
            },
        }
        step = {
            "position_offset": 768,
            "rows": 1,
            "emit": True,
            "age_us": 51,
            "prepare_us": 1,
            "runner_us": 7000,
        }
        args = ("lookup", "North", 769, 768, "768")
        score = check_request(row, [step], *args)
        self.assertEqual((score["runner_ms"], score["wait_ms"]), (7, 0.05))
        with self.assertRaises(ValueError):
            check_request(row, [{**step, "position_offset": 0}], *args)
        row["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        with self.assertRaises(ValueError):
            check_request(row, [step], *args)

    def test_pair_requires_both_correct_by_separate_deadlines(self):
        cell = {
            "lookup": {"correct": True, "ms": 200, "runner_ms": 4},
            "peer": {"correct": True, "ms": 150, "wait_ms": 3},
            "runner_ms": 5,
            "retained_bytes": 1,
            "setup_correct": 1,
            "reuse": 0,
        }
        result = summarize(
            [
                cell,
                {**cell, "peer": {"correct": True, "ms": 150.001, "wait_ms": 3}},
                {**cell, "lookup": {"correct": False, "ms": 1, "runner_ms": 0.5}},
            ]
        )
        self.assertEqual(result["passes"], {"lookup": 2, "peer": 2})
        self.assertEqual(result["pair_pass"], 1)
        self.assertIsNone(result["hit_median_ms"])
