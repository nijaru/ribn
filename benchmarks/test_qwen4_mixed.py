"""Guard fixed-arrival accounting and the shape-sensitive 64-token result."""

import io
import json
import unittest

from qwen4_mixed import consume, summarize


class MixedControl(unittest.TestCase):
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
            if piece == " ":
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
