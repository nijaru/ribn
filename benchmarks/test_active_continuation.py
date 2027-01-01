"""Reject false overlap, incorrect prefix accounting and incomplete retirement."""

import unittest
from unittest.mock import patch

from active_continuation import (
    QWEN_TEXT,
    TOKENS,
    RunAudit,
    audit,
    dispatch,
    overlap,
    plan,
)


class ActiveContinuationTests(unittest.TestCase):
    def test_reversal_preserves_work_and_arrival_offsets(self):
        cases = list(plan(False))
        self.assertEqual(list(plan(True)), cases[::-1])
        self.assertEqual(len({(c["edit"], c["offset"]) for c in cases}), 8)

    def test_overlap_needs_decode_not_just_a_shared_prefill(self):
        decode = [{"step": 3}, {"step": 4, "runner_us": 5000}]
        lookup = [{"step": 4, "age_us": 5500, "prepare_us": 700}]
        self.assertEqual(overlap(decode, lookup, True), (1, 4.8))
        lookup[0]["step"] = 3
        with self.assertRaises(ValueError):
            overlap(decode, lookup, True)
        lookup[0]["step"] = 5
        with self.assertRaises(ValueError):
            overlap(decode, lookup, False)
        lookup[0]["age_us"] += 1000
        self.assertEqual(overlap(decode, lookup, False), (0, 5.8))

    def test_shared_prefill_can_have_a_shorter_chunk(self):
        steps = [
            {"position_offset": 496, "rows": 255, "emit": False},
            {"position_offset": 751, "rows": 5, "emit": True},
        ]
        dispatch(steps, 756, 1, 496)
        with self.assertRaises(ValueError):
            dispatch(steps, 756, 1, 512)
        steps[0]["emit"] = True
        with self.assertRaises(ValueError):
            dispatch(steps, 756, 1, 496)

    def test_paired_restore_charges_one_snapshot_and_two_grants(self):
        trace = {
            "entries": [],
            "calls": [],
            "truncated": False,
            "calls_truncated": False,
        }
        state = {
            "arena_total_pages": 2660,
            "arena_page_bytes": 65536,
            "checkpoint_capacity_bytes": 74022912,
            "completed_total": 0,
            "failed_total": 0,
            "cancelled_total": 0,
            "prefill_tokens_total": 0,
            "decode_tokens_total": 0,
            "reused_prompt_tokens_total": 0,
        }
        data = {"initial": state, "warm": {}}
        with patch.object(RunAudit, "verify"):
            run = RunAudit(data, trace, "qwen2-768")
            self.assertTrue(run.paired)
            self.assertEqual(run.policy, "768")
            for mode in ("768", "qwen2", "qwen2-1024"):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    RunAudit(data, trace, mode)
            state["checkpoint_capacity_bytes"] *= 2
            with self.assertRaises(ValueError):
                RunAudit(data, trace, "qwen2-768")

    def test_serial_checkpoint_scores_scheduled_time_and_requires_drain(self):
        entries, calls = [], []

        def add(rid, widths, pos=0):
            for i, width in enumerate(widths):
                step = len(entries) + 1
                decode = width == 1
                calls.append(
                    {
                        "step": step,
                        "runner_us": 5000,
                        "rows": width,
                        "already_emitting": int(decode),
                        "first_token_pending": int(not decode),
                    }
                )
                entries.append(
                    {
                        "step": step,
                        "request": rid,
                        "rows": width,
                        "runner_us": 5000,
                        "age_us": 150000,
                        "prepare_us": 1000,
                        "position_offset": pos,
                        "emit": rid != 2 or i == 4,
                    }
                )
                pos += width

        add(1, [38] + [1] * (TOKENS - 1))
        add(2, [256] * 4 + [91])
        add(3, [38] + [1] * (TOKENS - 1))
        add(4, [91], 1024)
        trace = {
            "entries": entries,
            "calls": calls,
            "truncated": False,
            "calls_truncated": False,
        }
        state = {
            "arena_total_pages": 1330,
            "arena_page_bytes": 65536,
            "checkpoint_capacity_bytes": 76644352,
            "completed_total": 0,
            "failed_total": 0,
            "cancelled_total": 0,
            "prefill_tokens_total": 0,
            "decode_tokens_total": 0,
            "reused_prompt_tokens_total": 0,
        }
        active = {
            "id": 1,
            "start": 0,
            "first_ms": 30,
            "gap_ms": 5,
            "done_ms": 345,
            "output": [
                QWEN_TEXT,
                "length",
                {"prompt_tokens": 38, "completion_tokens": 64, "total_tokens": 102},
            ],
        }

        def answer(rid, text, cached):
            return {
                "id": rid,
                "start": 205_000_000,
                "headers": 206_000_000,
                "end": 401_000_000,
                "text": text,
                "finish": "length",
                "usage": {
                    "prompt_tokens": 1115,
                    "completion_tokens": 1,
                    "total_tokens": 1116,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }

        case = next(c for c in plan(False) if c["offset"] == 200)
        row = {
            "origin": 0,
            "case": case,
            "prime": answer(2, "East", 0),
            "active": {**active, "id": 3},
            "lookup": answer(4, "North", 1024),
            "state": {
                **state,
                "completed_total": 4,
                "prefill_tokens_total": 1282,
                "decode_tokens_total": 126,
                "reused_prompt_tokens_total": 1024,
            },
        }
        data = {"initial": state, "warm": active, "rows": [row], "reverse": False}
        receipt = "drained completed=4 cancelled=0 failed=0 free_pages=1330/1330"
        with patch("active_continuation.plan", return_value=[case]):
            self.assertEqual(audit(data, trace, receipt, "1024")["pairs"], 0)
            row["lookup"]["end"] -= 1_000_000
            self.assertEqual(audit(data, trace, receipt, "1024")["pairs"], 1)
            with self.assertRaises(ValueError):
                audit(data, trace, "", "1024")
            row["lookup"]["text"] = "South"
            with self.assertRaises(ValueError):
                audit(data, trace, receipt, "1024")
