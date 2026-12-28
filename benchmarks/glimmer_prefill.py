"""Shared-prefix batches for Glimmer long-chat numerical checks."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STEPS = 5
VOCAB = 202048
LIMIT = 1e-3


@dataclass(frozen=True)
class Fixture:
    lengths: tuple[int, ...]
    digest: str

    @property
    def shape(self):
        return len(self.lengths), STEPS, VOCAB


PADDED = Fixture(
    (552, 1064, 1800, 1056, 643, 1557),
    "5e36441266201ff8600b36bd1854e89a9b0d948b4e2ecdf4cdb3f0adc42d994d",
)
OBSERVATIONS = Fixture(
    (1010, 1494, 1662),
    "d2a100cf700cae3f41c8804981ae2292780f66b7ecd06dd2760a20a97d1c25fc",
)


def pack(sequences):
    """One row per distinct prefix. Only ancestors and self are visible."""
    edges = {}
    tokens, positions, parents, outputs = [], [], [], []
    for sequence in sequences:
        path = []
        parent = -1
        for position, token in enumerate(sequence):
            key = (parent, token)
            if key not in edges:
                edges[key] = len(tokens)
                tokens.append(token)
                positions.append(position)
                parents.append(parent)
            parent = edges[key]
            path.append(parent)
        outputs.extend(path[-STEPS:])

    # Cache relative distances, not physical row offsets. Siblings may have
    # the same rotary position but must not see one another's keys.
    distance = np.full((len(tokens), len(tokens)), -1, dtype=np.int32)
    for row, parent in enumerate(parents):
        if parent >= 0:
            previous = distance[parent]
            distance[row] = np.where(previous >= 0, previous + 1, -1)
        distance[row, row] = 0
    return tokens, np.array(positions), distance, outputs


def load_capture(path, fixture=PADDED):
    data = path.read_bytes()
    logits = np.frombuffer(data, dtype="<f4").reshape(fixture.shape)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite captured logits")
    print(f"capture sha256: {hashlib.sha256(data).hexdigest()}", flush=True)
    return logits


def inputs(directory, baseline, fixture=PADDED):
    data = (directory / "prefill-prompts.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != fixture.digest:
        raise ValueError("unexpected Glimmer prefill prompts")
    prompts = json.loads(data)
    # Never use the captured scores as expected outputs. The last winner
    # is not an input, and all five winners must be checked independently.
    continuations = baseline[:, :-1].argmax(axis=-1).tolist()
    batch = pack([p + c for p, c in zip(prompts, continuations, strict=True)])
    print(f"{len(batch[0])} distinct prefixes", flush=True)
    return batch


def compare(oracle, actual, fixture=PADDED, *, replay=None):
    """Check all histories. Improvements never excuse a replay failure."""
    expected = np.asarray(oracle).reshape(fixture.shape)
    if actual.shape != expected.shape:
        raise ValueError("wrong Glimmer capture shape")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("nonfinite Glimmer logits")
    passed = True
    for length, a, b in zip(fixture.lengths, actual, expected, strict=True):
        errors = np.abs(a - b).max(axis=1)
        greedy = np.array_equal(a.argmax(axis=1), b.argmax(axis=1))
        print(
            f"{length}: max abs {errors.max():.8e} step {errors.argmax()} greedy={greedy}"
        )
        passed &= greedy and float(errors.max()) < LIMIT
    if replay is not None:
        result = check_replay(expected, actual, replay)
        passed &= result.strict
    return passed


@dataclass(frozen=True)
class Replay:
    greedy: bool
    misses: int
    closer: int

    @property
    def strict(self):
        return self.greedy and self.misses == 0


def check_replay(expected, actual, replay):
    """Report differences separately from the independent F64 verdict."""
    if replay.shape != actual.shape or not np.isfinite(replay).all():
        raise ValueError("invalid Glimmer replay")
    delta = np.abs(actual - replay)
    misses = delta >= LIMIT
    prior = np.abs(replay - expected)
    closer = np.abs(actual[misses] - expected[misses]) < prior[misses]
    greedy = np.array_equal(actual.argmax(axis=-1), replay.argmax(axis=-1))
    print(
        f"vs replay: max abs {delta.max():.8e} greedy={greedy} "
        f"misses={misses.sum()} closer to F64={closer.sum()} "
        f"already outside F64 bound={(prior[misses] >= LIMIT).sum()}"
    )
    # Strict bounds cannot intersect when their centers are 2 * LIMIT apart.
    print(
        f"replay vs F64: max abs {prior.max():.8e} "
        f"disjoint bounds={(prior >= 2 * LIMIT).sum()}"
    )
    return Replay(greedy, int(misses.sum()), int(closer.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check a Glimmer replay against F64")
    parser.add_argument("oracle", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--observations",
        action="store_true",
        help="use the three observation logs instead of the six padded chats",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="also require agreement with a trusted F32 capture on the same histories",
    )
    args = parser.parse_args()
    batch = OBSERVATIONS if args.observations else PADDED
    reference = np.frombuffer(args.oracle.read_bytes(), dtype="<f8")
    candidate = load_capture(args.capture, batch)
    teacher = load_capture(args.replay, batch) if args.replay else None
    if not compare(reference, candidate, batch, replay=teacher):
        raise SystemExit("prefill comparison failed")
