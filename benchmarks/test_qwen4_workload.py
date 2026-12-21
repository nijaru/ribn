import unittest

from qwen4_workload import audit


class Workload(unittest.TestCase):
    def lookup(self, **usage):
        return {
            "name": "edit",
            "finish": "length",
            "usage": {
                "prompt_tokens": 1115,
                "completion_tokens": 1,
                "total_tokens": 1116,
                **usage,
            },
            "pieces": ["South"],
            "arrivals_ms": [250],
        }

    def test_missing_cache_usage_is_not_a_miss(self):
        for cached in (None, 0, 800):
            row = self.lookup()
            if cached is not None:
                row["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
            audit(row)
            self.assertEqual(row["cached_tokens"], cached)

    def test_reject_stale_answer_and_impossible_coverage(self):
        with self.assertRaises(AssertionError):
            audit({**self.lookup(), "pieces": ["North"]})
        with self.assertRaises(AssertionError):
            audit(self.lookup(prompt_tokens_details={"cached_tokens": 1116}))
