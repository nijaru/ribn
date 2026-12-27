"""Shared-prefix batch for the six fixed Glimmer prefill replays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PROMPTS_SHA256 = "5e36441266201ff8600b36bd1854e89a9b0d948b4e2ecdf4cdb3f0adc42d994d"
LENGTHS = (552, 1064, 1800, 1056, 643, 1557)
STEPS = 5
VOCAB = 202048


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


def load_capture(path):
    data = path.read_bytes()
    logits = np.frombuffer(data, dtype="<f4").reshape(len(LENGTHS), STEPS, VOCAB)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite captured logits")
    print(f"capture sha256: {hashlib.sha256(data).hexdigest()}", flush=True)
    return logits


def inputs(directory, baseline):
    data = (directory / "prefill-prompts.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != PROMPTS_SHA256:
        raise ValueError("unexpected Glimmer prefill prompts")
    prompts = json.loads(data)
    # Never use the captured scores as expected outputs. The last winner
    # is not an input, and all five winners must be checked independently.
    continuations = baseline[:, :-1].argmax(axis=-1).tolist()
    batch = pack([p + c for p, c in zip(prompts, continuations, strict=True)])
    print(f"{len(batch[0])} distinct prefixes", flush=True)
    return batch


def compare(oracle, actual):
    """Check all histories even when an earlier one misses the error gate."""
    expected = np.asarray(oracle).reshape(len(LENGTHS), STEPS, VOCAB)
    if actual.shape != expected.shape:
        raise ValueError("wrong Glimmer capture shape")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("nonfinite Glimmer logits")
    passed = True
    for length, a, b in zip(LENGTHS, actual, expected, strict=True):
        errors = np.abs(a - b).max(axis=1)
        greedy = np.array_equal(a.argmax(axis=1), b.argmax(axis=1))
        print(
            f"{length}: max abs {errors.max():.8e} step {errors.argmax()} greedy={greedy}"
        )
        passed &= greedy and float(errors.max()) < 1e-3
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check a Glimmer replay against F64")
    parser.add_argument("oracle", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    reference = np.frombuffer(args.oracle.read_bytes(), dtype="<f8")
    if not compare(reference, load_capture(args.capture)):
        raise SystemExit("replay failed the independent prefill gate")
