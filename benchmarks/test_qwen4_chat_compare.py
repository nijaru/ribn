import io
import json
import unittest
from unittest.mock import patch

import qwen4_chat_compare as compare


class ChatCompare(unittest.TestCase):
    def setUp(self):
        self.row = {
            "name": "count",
            "pieces": ["1", compare.EXPECTED["count"][2][1:]],
            "usage": {
                "prompt_tokens": 42,
                "completion_tokens": 64,
                "total_tokens": 106,
            },
            "finish": "length",
            "ttft_ms": 20,
            "elapsed_ms": 270,
        }

    def test_coalesced_events_use_generated_tokens(self):
        events = [{"choices": [{"delta": {"content": p}}]} for p in self.row["pieces"]]
        events += [
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            {"choices": [], "usage": self.row["usage"]},
        ]
        stream = (
            "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        )
        with (
            patch.object(compare, "chat", return_value=io.BytesIO(stream.encode())),
            patch.object(
                compare,
                "monotonic",
                side_effect=[0, 0.02, 0.24, 0.25, 0.26, 0.265, 0.27],
            ),
        ):
            result = compare.trial("count", "count", 18080)
        self.assertAlmostEqual(result["decode_tps"], 252)

    def test_rejects_unmatched_work(self):
        text = "".join(self.row["pieces"])
        for update in [
            {"pieces": [text]},
            {"pieces": ["1", "different"]},
            {"finish": "stop"},
            {
                "usage": {
                    **self.row["usage"],
                    "prompt_tokens_details": {"cached_tokens": 1},
                }
            },
            {"usage": {**self.row["usage"], "completion_tokens": 63}},
        ]:
            with self.subTest(update=update), self.assertRaises(AssertionError):
                compare.audit({**self.row, **update})
