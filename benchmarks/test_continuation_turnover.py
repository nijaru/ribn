"""Keep queued cancellation separate from partially settled input."""

import unittest
from unittest.mock import patch

from continuation_turnover import TurnoverAudit


class TurnoverTests(unittest.TestCase):
    def setUp(self):
        self.decode = [{"step": i} for i in range(4)]
        self.row = {
            "active": {"id": 4},
            "replacement": {"id": 6},
            "before": {"decode_tokens_total": 0, "completed_total": 3},
            "live": {
                "admission_in_use": 1,
                "decode_tokens_total": 4,
                "prefill_tokens_total": 10,
            },
            "trigger": {
                "admission_in_use": 2,
                "cancelled_total": 0,
                "prefill_tokens_total": 265,
            },
            "released": {
                "admission_in_use": 1,
                "completed_total": 3,
                "prefill_tokens_total": 520,
            },
        }
        self.steps = [
            {
                "step": i + 1,
                "position_offset": 496 + i * 255,
                "rows": 255,
                "emit": False,
                "age_us": 10,
                "prepare_us": 1,
            }
            for i in range(2)
        ]

    def run_audit(self, mode="gem2"):
        trace = {
            "entries": [],
            "calls": [],
            "truncated": False,
            "calls_truncated": False,
        }
        with (
            patch.object(TurnoverAudit, "verify"),
            patch.object(TurnoverAudit, "check"),
        ):
            run = TurnoverAudit({"warm": {}, "initial": {}}, trace, mode)
        if self.steps:
            run.entries[5] = self.steps
        end = run.interrupted(self.row, self.decode)
        self.assertEqual(run.cancelled, 1)
        return end, run.total - run.reused, run.reused

    def test_post_disconnect_progress_counts_only_evaluated_rows(self):
        self.assertEqual(self.run_audit(), (1006, 510, 496))
        self.row["released"]["prefill_tokens_total"] = 265
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_restore_credit_is_separate_from_evaluated_chunks(self):
        for width in (768, 1024):
            mode = f"qwen2-{width}"
            self.row["live"]["reused_prompt_tokens_total"] = 100
            self.row["trigger"]["prefill_tokens_total"] = 266
            self.row["released"].update(
                prefill_tokens_total=522, reused_prompt_tokens_total=100 + width
            )
            for i, step in enumerate(self.steps):
                step.update(position_offset=width + 256 * i, rows=256)
            with self.subTest(mode=mode):
                self.assertEqual(self.run_audit(mode), (width + 512, 512, width))
                self.row["released"]["reused_prompt_tokens_total"] -= 1
                with self.assertRaises(ValueError):
                    self.run_audit(mode)

    def test_reject_emission_or_noncontiguous_input(self):
        for key, value in [("emit", True), ("position_offset", 752), ("step", 5)]:
            with (
                self.subTest(key=key),
                patch.dict(self.steps[1], {key: value}),
                self.assertRaises(ValueError),
            ):
                self.run_audit()

    def test_queued_has_no_runner_entry_or_prefix_credit(self):
        self.row["trigger"].update(waiting_requests=1, prefill_tokens_total=10)
        self.row["released"]["prefill_tokens_total"] = 10
        with self.assertRaises(ValueError):
            self.run_audit("gem1")
        self.steps = []
        self.assertEqual(self.run_audit("gem1"), (0, 0, 0))
        self.row["replacement"]["id"] = 7
        with self.assertRaises(ValueError):
            self.run_audit("gem1")
