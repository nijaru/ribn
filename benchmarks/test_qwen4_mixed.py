"""Guard fixed-arrival accounting and the shape-sensitive 64-token result."""

import io
import json
import unittest

from matched_replay import audit, step_breakdown
from qwen4_mixed import TRANSITIONS, consume, replay_schedule, summarize


class MixedControl(unittest.TestCase):
    def test_pressure_only_changes_train_spacing(self):
        self.assertEqual(replay_schedule(), replay_schedule(300))
        for spacing in (200, 250, 275, 300):
            schedule = replay_schedule(spacing)
            self.assertEqual(schedule[:5], TRANSITIONS)
            times, kinds = zip(*schedule[5:], strict=True)
            self.assertEqual(times, tuple(range(3200, 3200 + 24 * spacing, spacing)))
            self.assertEqual(
                kinds,
                ("short", "short", "long", "short", "short") * 4
                + ("short", "short", "long", "short"),
            )

    def test_matching_requires_complete_ordered_offers_not_completion_order(self):
        schedule = [(0, "long"), (100, "short")]
        first = {
            "kind": "long",
            "planned_ms": 0,
            "sent_ms": 1,
            "end_ms": 600,
            "outcome": "completed",
            "pieces": [" "],
            "arrivals_ms": [590],
        }
        second = {
            "kind": "short",
            "planned_ms": 100,
            "sent_ms": 101,
            "end_ms": 103,
            "outcome": "rejected",
        }
        result = {
            "rows": [first, second],
            "pages": 1330,
            "completed": 1,
            "cancelled": 0,
        }
        audit(result, schedule)
        for change in [
            {"rows": [first]},
            {"rows": [second, first]},
            {"completed": 2},
            {"pages": 0},
        ]:
            with self.assertRaises((AssertionError, ValueError)):
                audit(result | change, schedule)
        for change in [{"pieces": ["'"]}, {"arrivals_ms": [601]}, {"sent_ms": 30}]:
            with self.assertRaises(AssertionError):
                audit(result | {"rows": [first | change, second]}, schedule)

    def test_shared_runner_interval_is_counted_once_and_joined_by_id(self):
        peer = {"outcome": "completed", "request": 8, "arrivals_ms": [1, 444]}
        long = {"outcome": "completed", "request": 3, "arrivals_ms": [445]}
        first = {"request": 8, "emit": True, "step": 1, "rows": 5, "runner_us": 800}
        decode = first | {
            "step": 2,
            "rows": 1,
            "runner_us": 440000,
            "since_token_us": 2000,
        }
        prefill = decode | {"request": 3, "rows": 32, "age_us": 5000}
        trace = {"truncated": False, "entries": [first, prefill, decode]}
        result = step_breakdown(trace, peer, long)
        self.assertEqual(result["long_first_runner_ms_from_submit"], 5)
        self.assertEqual(
            result["peer_gaps"],
            [
                {
                    "batch_rows": [1, 32],
                    "client_gap_ms": 443,
                    "before_runner_ms": 2,
                    "runner_ms": 440,
                }
            ],
        )
        for invalid in [
            trace | {"truncated": True},
            trace | {"entries": [first, decode]},
        ]:
            with self.assertRaises(AssertionError):
                step_breakdown(invalid, peer, long)

    def test_long_requires_isolated_output(self):
        for piece in ("'", " "):
            event = {
                "choices": [{"text": piece, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 64, "completion_tokens": 1},
            }
            response = io.BytesIO(
                f"data: {json.dumps(event)}\n\ndata: [DONE]\n".encode()
            )
            response.status = 200
            if piece == "'":
                with self.assertRaises(AssertionError):
                    consume(response, 0, "long")
            else:
                self.assertEqual(consume(response, 0, "long")["pieces"], [piece])

    def test_train_includes_rejections_dispatch_lag_and_drain(self):
        def row(at, end, gap):
            return {
                "planned_ms": at,
                "sent_ms": at + 10,
                "end_ms": end,
                "outcome": "completed",
                "max_gap_ms": gap,
                "pieces": ["a", "b"],
            }

        result = summarize(
            [
                {"planned_ms": 100, "end_ms": 101, "outcome": "rejected"},
                row(400, 1400, 250),
                row(700, 1701, 200),
                row(1000, 1600, 251),
            ]
        )
        self.assertEqual(result["offered"], 4)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(result["completed"], 3)
        self.assertEqual(result["useful"], 1)
        self.assertAlmostEqual(result["useful_rps"], 1 / 1.601)
        self.assertAlmostEqual(result["output_tps"], 6 / 1.601)
