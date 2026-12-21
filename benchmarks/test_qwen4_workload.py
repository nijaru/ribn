import unittest

from qwen4_locality import checked, cycle
from qwen4_workload import audit, source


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

    def test_checkpoint_coverage_requires_telemetry_when_enabled(self):
        for width, hit, cached in [(768, True, 0), (768, False, None), (0, False, 0)]:
            with self.assertRaises(AssertionError):
                checked({"cached_tokens": cached}, "same", width, hit)

    def test_revisits_and_edits(self):
        for size in (1, 2, 4):
            rows = list(cycle(size))
            self.assertEqual([file for file, _, _ in rows], list(range(size)) * 2)
            self.assertEqual(
                [hit for _, _, hit in rows], [False] * (2 * size - 1) + [size == 1]
            )
        for worker in (32, 76, 92):
            before = source(200, worker)
            after = source(200, worker, True, edit_at=worker)
            key = f'"worker_{worker:02}": '
            self.assertIn(key + '"North"', before)
            self.assertEqual(after, before.replace(key + '"North"', key + '"South"'))

    def test_reject_stale_answer_and_impossible_coverage(self):
        with self.assertRaises(AssertionError):
            audit({**self.lookup(), "pieces": ["North"]})
        with self.assertRaises(AssertionError):
            audit(self.lookup(prompt_tokens_details={"cached_tokens": 1116}))
