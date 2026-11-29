import json
import unittest

from local_cli_smoke import MODEL, TOKEN_CAP, chat_text


def chunk(choices, **rest):
    return {
        "object": "chat.completion.chunk",
        "model": MODEL,
        "choices": choices,
        **rest,
    }


def delta(finish=None, **delta):
    return chunk([{"index": 0, "finish_reason": finish, "delta": delta}])


def wire(events, terminal=True):
    prefix = b"".join(
        b"data: " + json.dumps(event).encode() + b"\n\n" for event in events
    )
    return prefix + (b"data: [DONE]\n\n" if terminal else b"")


class LocalCliSmokeTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            delta(role="assistant"),
            delta(content=" Paß"),
            delta(content="\nheiß. "),
            delta("length"),
            chunk(
                [],
                usage={
                    "prompt_tokens": 8,
                    "completion_tokens": TOKEN_CAP,
                    "total_tokens": 12,
                },
            ),
        ]

    def test_keeps_exact_utf8_whitespace_and_frame_order(self):
        self.assertEqual(chat_text(wire(self.events)), " Paß\nheiß. ".encode())

    def test_requires_terminal_frames(self):
        for payload in (
            wire(self.events, terminal=False),
            wire(self.events) + b"data: [DONE]\n\n",
            wire(self.events[:-1]),
            wire([*self.events[:2], *self.events[3:], self.events[2]]),
        ):
            with (
                self.subTest(payload=payload),
                self.assertRaises((KeyError, ValueError)),
            ):
                chat_text(payload)

    def test_rejects_incomplete_generation_and_wrong_usage(self):
        for finish, completion, total in (
            ("stop", TOKEN_CAP, 12),
            ("length", TOKEN_CAP - 1, 11),
            ("length", TOKEN_CAP, 13),
        ):
            with self.subTest(finish=finish, completion=completion, total=total):
                events = [
                    *self.events[:3],
                    delta(finish),
                    chunk(
                        [],
                        usage={
                            "prompt_tokens": 8,
                            "completion_tokens": completion,
                            "total_tokens": total,
                        },
                    ),
                ]
                with self.assertRaises(ValueError):
                    chat_text(wire(events))

    def test_no_assistant_payload_is_not_a_pass(self):
        for events in (self.events[1:], [self.events[0], *self.events[-2:]]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                chat_text(wire(events))


if __name__ == "__main__":
    unittest.main()
