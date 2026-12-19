import json
import unittest

from gemma4_arrivals import audit, compare, payload


def ledger(tokens=3, gap_ns=100_000_000, dispatch_ns=0):
    def frame(at, value):
        return {
            "perf_ns": dispatch_ns + at,
            "packets": [{"name": "data", "value": value}],
        }

    def content(at, text, finish=None):
        event = {
            "object": "text_completion",
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
        }
        if finish:
            event["usage"] = {
                "prompt_tokens": 4,
                "completion_tokens": tokens,
                "total_tokens": 4 + tokens,
            }
        return frame(at, json.dumps(event))

    first = 400_000_000
    last = first + gap_ns
    raw = {
        "id": "q",
        "payload": payload("prompt"),
        "start_perf_ns": dispatch_ns,
        "sent_perf_ns": dispatch_ns,
        "headers_perf_ns": dispatch_ns,
        "retired_perf_ns": 1_100_000_000,
        "status": 200,
        "content_type": "text/event-stream",
        "responses": [content(first, "yes" if tokens == 1 else "y")],
        "eof": True,
    }
    if tokens > 1:
        raw["responses"].append(content(last, "es"))
    raw["responses"].extend([content(last, "", "stop"), frame(last, "[DONE]")])
    return {
        "origin_ns": 0,
        "max_inflight": 32,
        "max_queued": 0,
        "arrivals": {
            "q": {"planned_ns": 0, "offered_ns": 0, "request": raw},
            "r": {"planned_ns": 0, "offered_ns": 0, "request": None},
        },
    }


class GemmaArrivals(unittest.TestCase):
    def score(self, data):
        return audit(data, {"q": 0, "r": 0}, {"q": ("prompt", 4, [{"text": "yes"}])})

    def test_partial_pair_is_not_quality_acceptance(self):
        result, answers = self.score(ledger())
        self.assertEqual(answers["q"], (True, 1, 3))
        self.assertEqual(result["client_refused"], 1)
        self.assertEqual(result["passes"], 1)
        self.assertAlmostEqual(result["goodput_hz"], 1 / 1.1)
        self.assertFalse(compare(answers, answers, 2)["quality_sample_pass"])
        self.assertTrue(compare(answers, answers, 1)["quality_sample_pass"])
        self.assertEqual(compare(answers, {"q": (True, 0, 3)}, 1)["losses"], ["q"])

    def test_missing_scores_bound_the_offered_cohort(self):
        yes, partial = (True, 1, 3), (False, 0.5, 2)
        result = compare({"a": yes, "b": partial}, {"a": partial, "c": yes}, 4)
        self.assertEqual(result["baseline_only"], ["b"])
        self.assertEqual(result["candidate_only"], ["c"])
        self.assertEqual(result["neither"], 1)
        self.assertEqual(result["em_delta"]["paired_mean"], -1)
        self.assertEqual(result["f1_delta"]["paired_mean"], -0.5)
        self.assertEqual(result["f1_delta"]["offered_bounds"], [-0.5, 0.5])
        empty = compare({}, {"c": yes}, 1)
        self.assertIsNone(empty["em_delta"]["paired_mean"])
        self.assertEqual(empty["em_delta"]["offered_bounds"], [0, 1])
        with self.assertRaisesRegex(ValueError, "offer count"):
            compare({"a": yes}, {"b": yes}, 1)

    def test_joint_limits_include_dispatch_and_require_defined_itl(self):
        for data in (
            ledger(dispatch_ns=100_000_001),
            ledger(gap_ns=100_000_001),
            ledger(tokens=1),
        ):
            self.assertEqual(self.score(data)[0]["passes"], 0)

    def test_reaudit_binds_prompt_and_capacity(self):
        data = ledger()
        data["arrivals"]["q"]["request"]["payload"]["prompt"] = "another question"
        with self.assertRaisesRegex(ValueError, "wrong request"):
            self.score(data)
        with self.assertRaisesRegex(ValueError, "wrong client cap"):
            self.score(ledger() | {"max_queued": 1})
