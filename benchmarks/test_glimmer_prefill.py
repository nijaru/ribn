import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import glimmer_corrections as corrections
import glimmer_prefill as replay
import numpy as np


class PrefillReplay(unittest.TestCase):
    def test_packed_histories_match_separate_causal_attention(self):
        # Different lengths, repeated tokens, shared suffix after a fork,
        # distinct roots and a duplicate history.
        prompts = [
            [1, 2, 2, 2, 3, 4],
            [1, 2, 2, 5, 3, 4],
            [1, 2, 2, 2, 3],
            [6, 2, 2, 2, 3, 4],
            [1, 2, 2, 2, 3, 4],
        ]
        tokens, positions, distance, outputs = replay.pack(prompts)
        expected_prefixes = {
            tuple(seq[:n]) for seq in prompts for n in range(1, len(seq) + 1)
        }
        self.assertEqual(len(tokens), len(expected_prefixes))
        self.assertEqual(len(outputs), len(prompts) * replay.STEPS)
        for case, seq in enumerate(prompts):
            for step in range(replay.STEPS):
                row = outputs[case * replay.STEPS + step]
                length = len(seq) - replay.STEPS + step + 1
                visible = np.flatnonzero(distance[row] >= 0)
                self.assertEqual([tokens[i] for i in visible], seq[:length])
                np.testing.assert_array_equal(positions[visible], np.arange(length))
                np.testing.assert_array_equal(
                    distance[row, visible], np.arange(length)[::-1]
                )
                self.assertEqual(row, visible[-1])

    def test_teacher_supplies_only_previous_winners(self):
        data = json.dumps([[1, 2], [1, 3]]).encode()
        scores = np.zeros((2, replay.STEPS, 3))
        scores[:, :, 2] = 1
        fixture = replay.Fixture((2, 2), hashlib.sha256(data).hexdigest())
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            directory = Path(tmp)
            path = directory / "prefill-prompts.json"
            path.write_bytes(data)
            tokens, _, _, outputs = replay.inputs(directory, scores, fixture)
            self.assertEqual([tokens[i] for i in outputs], [2] * 5 + [3] + [2] * 4)
            # The last winner is checked by compare, never fed to the model.
            scores[:, -1, 0] = 2
            changed, _, _, _ = replay.inputs(directory, scores, fixture)
            self.assertEqual(tokens, changed)
            path.write_bytes(b"[]")
            with self.assertRaises(ValueError):
                replay.inputs(directory, scores, fixture)

    @patch.object(replay, "VOCAB", 3)
    def test_all_rows_checked_before_rounding(self):
        scores = np.zeros(replay.PADDED.shape, dtype="<f4")
        scores[:, :, 0] = 1
        oracle = scores.astype("<f8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(replay.compare(oracle, scores))
            oracle[-1, -1, 1] = 1 + 1e-9  # Would round to a tie in F32.
            scores[-1, -1, 1] = 1
            self.assertFalse(replay.compare(oracle, scores))
            oracle[-1, -1, 1] = 1
            oracle[-1, -1, 2] = 1e-3  # Exact threshold, nonwinner.
            self.assertFalse(replay.compare(oracle, scores))
            oracle[-1, -1, 2] = np.nan
            with self.assertRaises(ValueError):
                replay.compare(oracle, scores)

    @patch.object(replay, "VOCAB", 3)
    def test_improvement_still_fails_replay(self):
        fixture = replay.OBSERVATIONS
        candidate = np.zeros(fixture.shape, dtype="<f4")
        candidate[:, :, 0] = 1
        oracle = candidate.astype("<f8")
        teacher = candidate.copy()
        teacher[-1, -1, 1] = 0.002
        with contextlib.redirect_stdout(io.StringIO()) as report:
            self.assertTrue(replay.compare(oracle, candidate, fixture))
            self.assertFalse(replay.compare(oracle, candidate, fixture, replay=teacher))
            # A second miss moves away from F64 but stays inside its bound.
            teacher[-1, -1, 2] = -0.0004
            candidate[-1, -1, 2] = 0.0007
            self.assertFalse(replay.compare(oracle, candidate, fixture, replay=teacher))
            self.assertIn(
                "misses=2 closer to F64=1 already outside F64 bound=1",
                report.getvalue(),
            )
            self.assertIn("disjoint bounds=1", report.getvalue())
            teacher[-1, -1, 2] = candidate[-1, -1, 2] = 0
            teacher[-1, -1, 1] = 1.0001  # Small delta but different greedy choice.
            candidate[-1, -1, 1] = oracle[-1, -1, 1] = 1.0
            self.assertFalse(replay.compare(oracle, candidate, fixture, replay=teacher))
            self.assertTrue(
                replay.compare(oracle, candidate, fixture, replay=candidate)
            )
            teacher[-1, -1, 1] = np.nan
            with self.assertRaises(ValueError):
                replay.compare(oracle, candidate, fixture, replay=teacher)
            with self.assertRaises(ValueError):
                replay.compare(oracle, candidate)

    @patch.object(replay, "VOCAB", 3)
    def test_adjudicate_each_historical_miss(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            fixture = replay.PADDED
            candidate = np.zeros(fixture.shape, dtype="<f4")
            candidate[:, :, 0] = 1
            oracle = candidate.astype("<f8")
            teacher = candidate.copy()
            teacher[0, 0, 1] = 0.002
            teacher[-1, -1, 2] = -0.0006
            paths = [Path(tmp) / name for name in ("oracle", "teacher")]
            oracle.tofile(paths[0])
            teacher.tofile(paths[1])
            pins = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]

            def check():
                return corrections.check_batch(fixture, candidate, paths, *pins)

            self.assertTrue(check())
            self.assertFalse(replay.compare(oracle, candidate, replay=teacher))
            candidate[-1, -1, 2] = 0.0006  # Equal distance, not a correction.
            self.assertFalse(check())
            candidate[-1, -1, 2] = 0.0007  # One improved miss cannot offset this.
            self.assertFalse(check())
            candidate[-1, -1, 2] = 0
            candidate[0, 0, 1] = 0.001  # Closer, still fails F64.
            self.assertFalse(check())
            candidate[0, 0, 1] = 0
            paths[1].write_bytes(candidate.tobytes())
            with self.assertRaisesRegex(ValueError, "unexpected reference"):
                check()

    @patch.object(replay, "VOCAB", 3)
    def test_correction_requires_both_complete_batches(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(tmp) / "candidate"
            padded = np.zeros(replay.PADDED.shape, dtype="<f4")
            observations = np.zeros(replay.OBSERVATIONS.shape, dtype="<f4")
            padded.tofile(path)
            with self.assertRaises(ValueError):
                corrections.adjudicate(path, (), ())
            teacher = observations.copy()
            teacher[-1, -1, 2] = 0.0001  # Fifth winner differs from candidate and F64.
            np.concatenate((padded, observations)).tofile(path)
            with patch.object(
                corrections,
                "pinned",
                side_effect=[
                    padded.astype("<f8"),
                    padded,
                    observations.astype("<f8"),
                    teacher,
                ],
            ):
                self.assertFalse(
                    corrections.adjudicate(path, (None, None), (None, None))
                )

    @patch.object(replay, "VOCAB", 3)
    def test_reject_bad_teacher_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher.f32"
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                replay.load_capture(path)
            scores = np.zeros(replay.PADDED.shape, dtype="<f4")
            scores[0, 0, 2] = -np.inf
            scores.tofile(path)
            with self.assertRaises(ValueError):
                replay.load_capture(path)
