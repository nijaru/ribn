"""Keep queued cancellation separate from partially settled input."""

import unittest
from unittest.mock import patch

from continuation_turnover import TurnoverAudit, audit_snapshot


class TurnoverTests(unittest.TestCase):
    def test_physical_slot_is_not_the_plan_row(self):
        data = {
            "warm": {"id": 1},
            "cold": [{"id": 2}],
            "rows": [
                {"prime": {"id": 3}, "active": {"id": 4}, "replacement": {"id": 5}}
            ],
        }
        entries = [
            {"step": n, "request": rid, "position_offset": pos, "rows": 1, "emit": emit}
            for n, rid, pos, emit in [
                (1, 1, 0, True),
                (2, 2, 767, False),
                (3, 2, 768, True),
                (4, 3, 767, False),
                (5, 4, 0, True),
                (5, 5, 768, True),
            ]
        ]
        h = "a" * 64
        log = f"""ROW 1 1 1 {h}
SAVE 2 0 1 2 123
ROW 2 3 2 {h}
SAVE 4 0 1 3 123
RESTORE 5 1 0 5 123
ROW 4 5 1 {h}
ROW 5 5 2 {h}"""
        self.assertEqual(audit_snapshot(data, entries, log, 768, 0)["restores"], 1)
        for bad in (
            log.replace("RESTORE 5 1 0", "RESTORE 5 1 1"),
            log.replace("RESTORE 5 1 0", "RESTORE 5 0 0"),
            log.replace("SAVE 4", "SAVE 5"),
            log.replace("ROW 4 5 1", "ROW 4 5 2"),
            log[:-1] + "b",
            log + f"\nROW 5 5 2 {h}",
        ):
            with self.assertRaises(ValueError):
                audit_snapshot(data, entries, bad, 768, 0)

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
