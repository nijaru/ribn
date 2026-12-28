"""Adjudicate long-prefill corrections without changing strict replay."""

import argparse
import hashlib
from pathlib import Path

import glimmer_prefill as prefill
import numpy as np


def pinned(path, digest, dtype, fixture):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected reference: {path}")
    return np.frombuffer(data, dtype=dtype).reshape(fixture.shape)


def check_batch(fixture, candidate, paths, oracle_digest, teacher_digest):
    oracle_path, teacher_path = paths
    oracle = pinned(oracle_path, oracle_digest, "<f8", fixture)
    teacher = pinned(teacher_path, teacher_digest, "<f4", fixture)
    accurate = prefill.compare(oracle, candidate, fixture)
    result = prefill.check_replay(oracle, candidate, teacher)
    if fixture == prefill.PADDED:
        # A tie or a single regression at a replay miss disqualifies the change.
        print(f"strict historical replay: {result.strict}")
        return accurate and result.greedy and result.misses == result.closer
    # Observation scores are not a regression target, only a source of history.
    return accurate and result.greedy


def adjudicate(candidate_path, padded, observations):
    data = candidate_path.read_bytes()
    print(f"candidate sha256: {hashlib.sha256(data).hexdigest()}")
    count = len(prefill.PADDED.lengths)
    total = count + len(prefill.OBSERVATIONS.lengths)
    candidate = np.frombuffer(data, dtype="<f4").reshape(
        total, prefill.STEPS, prefill.VOCAB
    )
    print("Padded chats")
    corrected = check_batch(
        prefill.PADDED,
        candidate[:count],
        padded,
        "48f89ca573d49e4b0104fd26a52fa4407a9d9c5c3bd19e3c7616c5ec531b4d6b",
        "b6c778bf8fab20a891e6c9ef727fff8c75aece4ccfef9e67e5bd1b741f9fba28",
    )
    print("Observation logs")
    confirmed = check_batch(
        prefill.OBSERVATIONS,
        candidate[count:],
        observations,
        "cdeef44ba4a53ea0607e2f9d0c6555a8be8922563ffdf148ce32429be5719d21",
        "f0c4bac37b00ca7027067ad332ff1dc259e1c0fc8e418c6875263505ade42029",
    )
    return corrected and confirmed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "candidate", type=Path, help="single capture_prefill_candidate output"
    )
    for flag in ("--padded", "--observations"):
        parser.add_argument(
            flag,
            nargs=2,
            required=True,
            type=Path,
            metavar=("ORACLE_F64", "TEACHER_F32"),
        )
    args = parser.parse_args()
    if not adjudicate(args.candidate, args.padded, args.observations):
        raise SystemExit("long-prefill correction check failed")
    print("long-prefill correction check passed")
