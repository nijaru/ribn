"""Check that incomparable streams cannot yield a decode rate."""

import io
import json
import unittest
from unittest.mock import patch

import qwen4_endpoint as probe


def stream(
    pieces=probe.PIECES, *, separate=False, prompt_tokens=5, completion_tokens=10
):
    frames = [{"choices": [{"text": piece}]} for piece in pieces]
    frames.append({"choices": [{"text": "", "finish_reason": "length"}]})
    if separate:
        frames.append({"choices": []})
    frames[-1]["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    return b"".join(
        b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames
    )


class EndpointControl(unittest.TestCase):
    def test_timing_excludes_terminal_frames_from_decode(self):
        for separate in (True, False):
            response = io.BytesIO(stream(separate=separate) + b"data: [DONE]\n")
            with (
                patch.object(probe, "post", return_value=response),
                patch.object(probe, "monotonic", side_effect=range(12)),
            ):
                result = probe.trial()
            self.assertEqual(result["ttft_ms"], 1000)
            self.assertEqual(result["decode_tps"], 1)
            self.assertEqual(result["decode_ms"], [1000] * 9)
            self.assertEqual(result["elapsed_ms"], 11000)

    def test_natural_first_token_requires_the_answer_and_has_no_decode_rate(self):
        cases = probe.natural_cases()
        self.assertEqual([len(c["ids"]) for c in cases], [59, 108, 192])

        def response(case, piece):
            data = stream([piece], prompt_tokens=len(case["ids"]), completion_tokens=1)
            return io.BytesIO(data + b"data: [DONE]\n")

        for case in cases:
            expected = [case["answer"]]
            with patch.object(
                probe, "post", return_value=response(case, case["answer"])
            ):
                result = probe.trial(case["ids"], expected)
            self.assertIsNone(result["decode_tps"])
            self.assertEqual(result["decode_ms"], [])
            with (
                patch.object(probe, "post", return_value=response(case, " wrong")),
                self.assertRaises(AssertionError),
            ):
                probe.trial(case["ids"], expected)

    def test_reject_incomplete_or_unequal_work(self):
        merged = [" Paris.", *probe.PIECES[2:]]
        for data in (
            stream(),
            stream(merged) + b"data: [DONE]\n",
            stream(prompt_tokens=6) + b"data: [DONE]\n",
        ):
            with (
                patch.object(probe, "post", return_value=io.BytesIO(data)),
                self.assertRaises(AssertionError),
            ):
                probe.trial()
