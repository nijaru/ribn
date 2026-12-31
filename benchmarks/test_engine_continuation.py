import unittest
from copy import deepcopy

from engine_continuation import check_steps, compare_control


def chunk(offset, width=256, emit=False):
    return {"position_offset": offset, "rows": width, "emit": emit, "runner_us": 7}


class ContinuationTests(unittest.TestCase):
    def test_resume_charges_first_emission_but_not_decode(self):
        steps = [chunk(512), chunk(768, 1, True), chunk(769, 1, True)]
        self.assertEqual(check_steps("prior", 769, 512, steps), (770, 14))
        for bad in (chunk(256), chunk(512, 128), chunk(512, emit=True)):
            with self.assertRaises(ValueError):
                check_steps("prior", 769, 512, [bad, *steps[1:]])

    def test_cancellation_must_land_on_the_claimed_boundary(self):
        steps = [chunk(0), chunk(256), chunk(512)]
        self.assertEqual(check_steps("abort_early", 769, 0, steps[:2]), (512, 14))
        self.assertEqual(check_steps("abort_late", 769, 0, steps), (768, 21))
        with self.assertRaises(ValueError):
            check_steps("abort_early", 769, 0, steps)
        with self.assertRaises(ValueError):
            check_steps("resume", 769, 0, steps)

    def test_equal_text_does_not_excuse_score_drift_or_a_warm_control(self):
        control = {
            "initial": {
                "arena_page_bytes": 65536,
                "arena_total_pages": 1330,
                "checkpoint_capacity_bytes": 0,
            },
            "rows": [
                {
                    "name": "branch",
                    "state": {"reused_prompt_tokens_total": 0},
                    "result": {"choices": [{"text": "X", "logprobs": [-1.0]}]},
                }
            ],
        }
        candidate = deepcopy(control)
        compare_control(candidate, control)
        candidate["rows"][0]["result"]["choices"][0]["logprobs"] = [-1.1]
        with self.assertRaises(ValueError):
            compare_control(candidate, control)
        control["rows"][0]["state"]["reused_prompt_tokens_total"] = 768
        with self.assertRaises(ValueError):
            compare_control(control, control)
