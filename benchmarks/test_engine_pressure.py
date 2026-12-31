import unittest

from engine_pressure import PROBES, audit, events


def fixture():
    def client(i):
        return {
            "id": i,
            "first_ms": 12,
            "max_gap_ms": 8,
            "probes_ms": dict.fromkeys(PROBES, 1),
        }

    entries = [
        {
            "request": rid,
            "step": start + i,
            "emit": True,
            "prepare_us": 100,
            "age_us": 1500,
            "runner_us": 10000,
        }
        for rid, start in [(1, 1), (2, 13), (3, 13), (4, 25)]
        for i in range(12)
    ]
    row = {
        "solo": client(1),
        "paused": 2,
        "peer": client(3),
        "retry": client(4),
        "release_ms": 10,
    }
    return [row], {"truncated": False, "calls_truncated": False, "entries": entries}


class EnginePressure(unittest.TestCase):
    def test_first_content_phases_do_not_double_count_preparation(self):
        (row,) = audit(*fixture())
        self.assertEqual(row["shared_calls"], 12)
        self.assertEqual(row["peer"]["wait_us"], 1400)
        self.assertEqual(row["peer"]["outside_us"], 500)

    def test_reject_partial_overlap_and_unmatched_requests(self):
        for field, value in [("step", 0), ("request", 8), ("emit", False)]:
            rows, trace = fixture()
            trace["entries"][24][field] = value
            with self.assertRaises(ValueError):
                audit(rows, trace)

    def test_reject_missing_probe_or_incomplete_capture(self):
        rows, trace = fixture()
        trace["truncated"] = True
        with self.assertRaises(ValueError):
            audit(rows, trace)
        trace["truncated"] = False
        del rows[0]["peer"]["probes_ms"]["/readyz"]
        with self.assertRaises(ValueError):
            audit(rows, trace)

    def test_sweep_locates_preparation_and_counts_both_decode_rows(self):
        rows, trace = fixture()
        rows[0].update(sweep=True, trigger="headers")
        trace["entries"].insert(12, {"request": 2, "step": 0})
        trace["calls"] = [
            {
                "step": 0,
                "first_token_pending": 1,
                "already_emitting": 0,
                "runner_us": 2600,
                "emitting_rows": 1,
            },
            *[
                {
                    "step": step,
                    "already_emitting": 2,
                    "runner_us": 9900,
                    "emitting_rows": 2,
                    "gap_us": 100,
                }
                for step in range(13, 25)
            ],
        ]
        (row,) = audit(rows, trace)
        self.assertEqual(row["arrival"]["fraction_elapsed"], 0.5)
        self.assertEqual(row["arrival"]["remaining_us"], 1300)
        self.assertEqual(row["paired_tokens_s"], 200)
        rows[0]["trigger"] = "content"
        with self.assertRaisesRegex(ValueError, "missed target"):
            audit(rows, trace)
        trace["calls"][1]["gap_us"] = 1500
        with self.assertRaisesRegex(ValueError, "inside preceding call"):
            audit(rows, trace)

    def test_eof_and_error_are_not_success(self):
        for response in [[b'data: {"error":"failed"}'], [b"data: {}"]]:
            with self.assertRaises(ValueError):
                list(events(response))
