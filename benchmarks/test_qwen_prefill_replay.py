import unittest

from qwen_prefill_replay import parse_rows, replay_plan

MARK = "qwen_prefill_range_v1"


def row(seq, start, count, full, tail, final):
    return f"{MARK}\t{seq}\t{start}\t{count}\t{full}\t{tail}\t{final}\n"


def receipt(rows, tokens, calls, chunk_tokens, mmq=455):
    return (
        f"w64_qualification mmq_calls={mmq} DispatchSnapshot {{ attempts: 4, "
        "enqueued_submissions: 4, enqueue_failures: 0, "
        f"work: DispatchWork {{ prefill_rows: {rows}, prefill_tokens: {tokens}, "
        f"prefill_chunk_calls: {calls}, prefill_chunk_tokens: {chunk_tokens}, }} }}\n"
    )


class PrefillReplayTest(unittest.TestCase):
    def test_preserves_unaligned_w64_position_and_final_scalar(self):
        log = (
            row(10, 0, 9, 0, 1, 0)
            + row(11, 0, 16, 0, 2, 0)  # cancelled, not a completed prompt
            + row(10, 9, 64, 1, 0, 0)
            + row(10, 73, 9, 0, 1, 1)
            + receipt(4, 98, 5, 96)
        )
        seq, plan = replay_plan(log, [123] * 82)
        self.assertEqual(seq, 10)
        self.assertEqual(
            plan.splitlines()[1:],
            [
                "span\t0\t8\t0",
                "span\t8\t1\t0",
                "span\t9\t64\t0",
                "span\t73\t8\t0",
                "span\t81\t1\t1",
            ],
        )

    def test_incomplete_and_ambiguous_are_not_replay_plans(self):
        a = row(1, 0, 9, 0, 1, 1)
        b = row(2, 0, 9, 0, 1, 1)
        partial = row(2, 0, 9, 0, 1, 0) + receipt(1, 9, 1, 8, 0)
        for log in [partial, a + b + receipt(2, 18, 2, 16, 0)]:
            with self.assertRaisesRegex(ValueError, "exactly one"):
                replay_plan(log, [0] * 9)
        self.assertEqual(
            replay_plan(a + b + receipt(2, 18, 2, 16, 0), [0] * 9, 2)[0], 2
        )

    def test_truncated_malformed_or_discontinuous_trace_rejected(self):
        for bad in [
            f"{MARK}_truncated\n",
            row(3, 1, 64, 1, 0, 0),
            row(3, 0, 64, 1, 0, 1),
            row(3, 0, 65, 1, 0, 0),
            row(3, 0, 1, 0, 0, 1) + row(3, 1, 1, 0, 0, 0),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_rows(bad)

    def test_dispatch_audit_refuses_uncounted_or_missing_work(self):
        a = row(1, 0, 9, 0, 1, 1)
        for log in [
            a,
            a + receipt(1, 9, 1, 8),
            a + receipt(2, 9, 1, 8, 0),
            a
            + receipt(1, 9, 1, 8, 0).replace(
                "enqueue_failures: 0", "enqueue_failures: 1"
            ),
        ]:
            with self.assertRaisesRegex(ValueError, "dispatch receipt"):
                replay_plan(log, [0] * 9)
