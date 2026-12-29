import json
import unittest
from threading import Event
from time import monotonic

from glimmer_workload import audit, check_recovery, join_trace, receive, schedule


def choice(delta, reason=None):
    return {"choices": [{"delta": delta, "finish_reason": reason}]}


def stream(*events):
    for event in events:
        data = (
            json.dumps({"id": "chatcmpl-8", **event}) if event is not None else "[DONE]"
        )
        yield f"data: {data}\n".encode()


class GlimmerWorkload(unittest.TestCase):
    def test_visible_only(self):
        role = choice({"role": "assistant"})
        answer = choice({"content": "7"})
        finish = choice({}, "stop")
        usage = {"choices": [], "usage": {"completion_tokens": 53}}
        events = [role, choice({"content": ""}), answer, finish, usage, None]
        request, _, _, times, text = receive(stream(*events), monotonic())
        self.assertEqual((request, len(times), text), (8, 1, "7"))
        for bad in [
            events[:-1],
            events + [None],
            [role, answer, finish, None],
            [role, finish, usage, None],
            [role, {"error": {}}, *events[2:]],
            [role, choice({"reasoning_content": "x"}), *events[2:]],
            [role, {**answer, "id": "chatcmpl-9"}, finish, usage, None],
        ]:
            with self.assertRaises(AssertionError):
                receive(stream(*bad), monotonic())

    def test_visible_control_cannot_be_hidden_by_early_peer(self):
        def replay(miss):
            rows = []
            for phase, _, group in schedule(overlap=True):
                for offset, name in group:
                    count = name == "count"
                    first = 8500 if phase == "burst" or miss else 5800
                    rows.append(
                        {
                            "sent_ms": offset,
                            "finish": "stop",
                            "prompt": 1064 if count else 160,
                            "generated": 278 if count else 53,
                            "arrivals": [first, first + 1100] if count else [1400],
                            "elapsed_ms": 10000,
                        }
                    )
            audit(rows, overlap=True)
            return [r["during_visible"] for r in rows if r["name"] == "late"]

        self.assertEqual(replay(False), [False, True] * 3)
        with self.assertRaisesRegex(AssertionError, "missed visible stream"):
            replay(True)

    def test_trigger_only_on_first_nonempty_content(self):
        visible = Event()
        events = stream(
            choice({"role": "assistant"}),
            choice({"content": ""}),
            choice({"content": "7"}),
            choice({}, "stop"),
            {"choices": [], "usage": {"completion_tokens": 1}},
            None,
        )

        def checked():
            for i, event in enumerate(events):
                self.assertEqual(visible.is_set(), i > 2)
                yield event

        receive(checked(), monotonic(), visible)

    def test_pressure_trigger_window(self):
        def replay(delay, on_visible=True):
            rows = []
            for _, _, group in schedule():
                for offset, name in group:
                    count = name == "count"
                    rows.append(
                        {
                            "sent_ms": 5002 + delay if name == "late" else offset + 2,
                            "finish": "stop",
                            "prompt": 1064 if count else 160,
                            "generated": 278 if count else 53,
                            "arrivals": [5000, 6100] if count else [1400],
                            "elapsed_ms": 7000,
                        }
                    )
            audit(rows, on_visible=on_visible)

        replay(1)
        for delay in (-1, 10):
            with self.assertRaisesRegex(AssertionError, "late dispatch"):
                replay(delay)
        with self.assertRaisesRegex(AssertionError, "late dispatch"):
            replay(1, on_visible=False)
        with self.assertRaisesRegex(AssertionError, "missed visible stream"):
            replay(1300, on_visible=False)

    def test_pair_offsets_and_shape_specific_usage(self):
        for prompt, generated in [(168, 369), (552, 294), (1064, 278)]:
            rows = [
                {
                    "sent_ms": offset,
                    "prompt": prompt if name == "count" else 160,
                    "generated": generated if name == "count" else 53,
                    "finish": "stop",
                    "arrivals": [5500, 6600] if name == "count" else [1400],
                    "elapsed_ms": 7000,
                }
                for _, _, group in schedule(pair_prompt=prompt)
                for offset, name in group
            ]
            audit(rows, pair_prompt=prompt)
            peers = [row for row in rows if row["name"] == "digit"]
            self.assertEqual([r["scheduled_ms"] for r in peers], [100, 3000])
            self.assertFalse(any(r["during_visible"] for r in peers))

    def test_shared_prefill_calls_are_not_arrival_overlap(self):
        def row(request, name):
            return {
                "phase": "visible",
                "repeat": 1,
                "request": request,
                "name": name,
                "prompt": 2,
                "generated": 1,
            }

        def call(request, step, width, emit):
            return {
                "request": request,
                "step": step,
                "rows": width,
                "emit": emit,
                "age_us": 100,
                "runner_us": 1000,
            }

        for offset, expected in [(0, 1), (1, 0)]:
            peer = row(2, "late")
            peer["prompt"] = 9
            trace = {
                "truncated": False,
                "entries": [
                    call(1, 1, 2, True),
                    call(2, 1 + offset, 3, False),
                    call(2, 2 + offset, 6, True),
                ],
            }
            join_trace([row(1, "count"), peer], trace)
            self.assertEqual(peer["prefill_calls"], 2)
            self.assertEqual(peer["calls_with_count"], expected)
            self.assertEqual(peer["prefill_calls_with_count"], expected)
            self.assertEqual(peer["prefill_rows_with_count"], 3 * expected)
            self.assertEqual(peer["max_shared_prefill_ms"], 1.0 if expected else None)

    def test_cancelled_runner_work(self):
        def receipt(extra):
            return {
                "rows": [],
                "completed": 3,
                "cancelled": 2,
                "pages": 1,
                "trace": {"entries": [{"request": 1, "rows": 1064}, *extra]},
                "cancellation": {
                    "active": 1,
                    "queued": 2,
                    "sampled_before_drop": 1,
                    "peers": [
                        {
                            "request": i,
                            "prompt": 160,
                            "generated": 53,
                            "finish": "stop",
                            "arrivals": [1450],
                        }
                        for i in range(3, 6)
                    ],
                },
            }

        step = {"request": 1, "rows": 1}
        _, trace, result = check_recovery(receipt([step]))
        self.assertEqual(trace["entries"], [])
        self.assertEqual(result["cancellation"]["active_steps"], 2)
        for extra in [[step, step], [{"request": 2, "rows": 160}]]:
            with self.assertRaises(AssertionError):
                check_recovery(receipt(extra))

    def test_first_runner_not_last(self):
        row = {
            "phase": "serial",
            "request": 8,
            "name": "digit",
            "prompt": 160,
            "generated": 2,
        }
        step = {
            "request": 8,
            "rows": 160,
            "emit": True,
            "age_us": 3500,
            "runner_us": 400000,
        }
        trace = {
            "truncated": False,
            "entries": [step, {**step, "age_us": 405000, "rows": 1}],
        }
        join_trace([row], trace)
        self.assertEqual(row["submit_to_first_runner_ms"], 3.5)
        self.assertEqual(row["first_runner_ms"], 400)
        with self.assertRaises(AssertionError):
            join_trace([row], {**trace, "truncated": True})
        with self.assertRaises(AssertionError):
            join_trace([row], {**trace, "entries": [step]})
