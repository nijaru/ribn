"""Extract one complete W64 prompt plan from a detached serving diagnostic log.

The plan keeps physical chunk placement, not just its aggregate count. It is
for isolated numerical replay, not a scheduler or batch-interleaving replay.
"""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

MARKER = "qwen_prefill_range_v1"
MAX_RECORDS = 16_384
MAX_REACH = 4096
REPLAY_OUTPUT_CAP = 8


@dataclass(frozen=True)
class Row:
    start: int
    count: int
    full: int
    tail: int
    final: bool

    def spans(self):
        pos = self.start
        for width in [64] * self.full + [8] * self.tail:
            yield pos, width, False
            pos += width
        end = self.start + self.count
        while pos < end:
            yield pos, 1, self.final and pos + 1 == end
            pos += 1


def parse_rows(log):
    sequences = {}
    total = 0
    for line in log.splitlines():
        if not line.startswith(MARKER):
            continue
        tagged = line.split("\t")
        if len(tagged) != 7 or tagged[0] != MARKER:
            raise ValueError("malformed or truncated physical range trace")
        if any(
            not field.isascii() or not field.isdecimal() or len(field) > 20
            for field in tagged[1:]
        ):
            raise ValueError("invalid physical range field")
        seq, start, count, full, tail, final = map(int, tagged[1:])
        total += 1
        if not (
            0 < seq < 2**64
            and total <= MAX_RECORDS
            and 0 <= start < MAX_REACH
            and 0 < count <= 64
            and start + count <= MAX_REACH
            and final in (0, 1)
        ):
            raise ValueError("physical range exceeds the diagnostic envelope")
        # The W64 arm reserves the final token for the serial sampling step.
        # Neither an alleged full chunk nor a tail may consume it.
        if full != (count - final) // 64 or tail != (count - final - full * 64) // 8:
            raise ValueError("physical chunks disagree with offered row geometry")
        rows = sequences.setdefault(seq, [])
        if start != (rows[-1].start + rows[-1].count if rows else 0) or (
            rows and rows[-1].final
        ):
            raise ValueError("non-contiguous or repeated sequence ranges")
        rows.append(Row(start, count, full, tail, bool(final)))
    if not sequences:
        raise ValueError("no physical range records")
    return sequences


def reconcile(log, sequences):
    # Range tracing occurs before the caller enqueues any scalar remainder or
    # records the completion event. Require the final full-enqueue receipt.
    receipts = [
        line for line in log.splitlines() if line.startswith("w64_qualification ")
    ]
    if len(receipts) != 1:
        raise ValueError("expected one final dispatch receipt")
    receipt = {
        key: int(value)
        for key, value in re.findall(r"\b([a-z_]+)(?:: |=)([0-9]+)\b", receipts[0])
    }
    rows = [row for sequence in sequences.values() for row in sequence]
    expected = {
        "enqueue_failures": 0,
        "prefill_rows": len(rows),
        "prefill_tokens": sum(row.count for row in rows),
        "prefill_chunk_calls": sum(row.full + row.tail for row in rows),
        "prefill_chunk_tokens": sum(64 * row.full + 8 * row.tail for row in rows),
    }
    expected_mmq = 455 * sum(row.full for row in rows)
    if (
        any(receipt.get(key) != value for key, value in expected.items())
        or receipt.get("mmq_calls") not in (0, expected_mmq)
        or not receipt.get("attempts")
        or receipt.get("attempts") != receipt.get("enqueued_submissions")
    ):
        raise ValueError("trace does not match the final dispatch receipt")


def replay_plan(log, tokens, sequence=None):
    if (
        not isinstance(tokens, list)
        or not 1 <= len(tokens) <= MAX_REACH - REPLAY_OUTPUT_CAP
        or any(type(token) is not int or not 0 <= token < 2**32 for token in tokens)
    ):
        raise ValueError("invalid pinned prompt token IDs")
    sequences = parse_rows(log)
    reconcile(log, sequences)
    candidates = [
        (seq, rows)
        for seq, rows in sequences.items()
        if (sequence is None or sequence == seq)
        and rows[-1].final
        and rows[-1].start + rows[-1].count == len(tokens)
    ]
    if len(candidates) != 1:
        raise ValueError(
            "expected exactly one complete sequence of the pinned prompt length"
        )
    seq, rows = candidates[0]
    plan = ["tokens\t" + ",".join(map(str, tokens))]
    for row in rows:
        for pos, width, final in row.spans():
            plan.append(f"span\t{pos}\t{width}\t{int(final)}")
    return seq, "\n".join(plan) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="cleanly retired detached server log")
    parser.add_argument(
        "tokens", type=Path, help="independently pinned prompt JSON array"
    )
    parser.add_argument("output", type=Path, help="new replay plan TSV")
    parser.add_argument("--sequence", type=int, help="explicit backend sequence ID")
    args = parser.parse_args()
    log = args.log.read_text()
    sequence, plan = replay_plan(
        log, json.loads(args.tokens.read_text()), args.sequence
    )
    with args.output.open("x") as output:
        output.write(plan)
    print(f"sequence={sequence}")


if __name__ == "__main__":
    main()
