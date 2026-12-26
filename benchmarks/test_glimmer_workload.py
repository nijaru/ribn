import json
import unittest
from time import monotonic

from glimmer_workload import check_recovery, join_trace, receive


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
