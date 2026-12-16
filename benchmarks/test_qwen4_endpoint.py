"""Check that incomparable streams cannot yield a decode rate."""

import io
import json
import unittest
from unittest.mock import patch

import qwen4_endpoint as probe


def stream(pieces=probe.PIECES, *, separate=False, prompt_tokens=5):
    frames = [{"choices": [{"text": piece}]} for piece in pieces]
    frames.append({"choices": [{"text": "", "finish_reason": "length"}]})
    if separate:
        frames.append({"choices": []})
    frames[-1]["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": 10}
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
