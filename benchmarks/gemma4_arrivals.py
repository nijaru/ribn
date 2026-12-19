"""Matched finite Gemma QA offers; audit raw streams independently of collection."""

import argparse
import gzip
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path

from endpoint_arrivals import NS_PER_MS, replay, verify
from endpoint_config import require
from endpoint_overload import capture, classify
from gemma4_decode_quality import DATASET_SHA256, answer_score

# Disjoint paragraphs, including warmup. No selection on answer or engine output.
PHASES = [("warm", 48, 128)] + [(str(hz), hz, 480) for hz in (16, 32, 48, 64)]
LIMITS_MS = {"first_content": 500, "last_content": 1000}
ITL_NS = 50 * NS_PER_MS
POLICY = {"model": {"id": "gemma"}, "workload": {"output_tokens_mean": 64}}


@dataclass(frozen=True)
class Answer:
    em: bool
    f1: Fraction
    tokens: int
    text: str


def corpus(dataset, tokenizer):
    from tokenizers import Tokenizer

    data = dataset.read_bytes()
    require(hashlib.sha256(data).hexdigest() == DATASET_SHA256, "wrong SQuAD v1.1 dev")
    require(
        hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        == "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
        "wrong Gemma E4B tokenizer",
    )
    encoder = Tokenizer.from_file(str(tokenizer))
    pairs = [
        (p["qas"][0], p["context"])
        for article in json.loads(data)["data"]
        for p in article["paragraphs"]
    ]
    pairs.sort(key=lambda pair: hashlib.sha256(pair[0]["id"].encode()).digest())
    result = {}
    for q, context in pairs:
        prompt = (
            "<bos><|turn>user\nAnswer the question using only the exact answer span "
            f"from the context. Do not explain.\n\nContext:\n{context}\n\nQuestion: "
            f"{q['question']}<turn|>\n<|turn>model\n"
        )
        n = len(encoder.encode(prompt, add_special_tokens=False).ids)
        if n <= 960:
            result[q["id"]] = (prompt, n, q["answers"])
    require(
        len(result) >= sum(p[2] for p in PHASES), "insufficient eligible paragraphs"
    )
    return result


def payload(prompt):
    return {
        "model": POLICY["model"]["id"],
        "prompt": prompt,
        "stream": True,
        "temperature": 0,
        "max_tokens": POLICY["workload"]["output_tokens_mean"],
        "stream_options": {"include_usage": True},
    }


def p95_ms(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1] / 1e6 if ordered else None


def audit(ledger, offsets, cases):
    require(
        ledger["max_inflight"] == 32 and ledger["max_queued"] == 0, "wrong client cap"
    )
    answers = {}

    def parse(raw):
        key = raw["id"]
        prompt, n, aliases = cases[key]
        require(raw["payload"] == payload(prompt), "wrong request")
        reply = classify(raw, POLICY, {})
        if reply["outcome"] != "complete":
            return None
        signature = reply["signature"]
        usage = signature["usage"]
        require(usage["prompt_tokens"] == n, f"prompt count mismatch: {key}")
        em, f1 = answer_score(signature["text"], aliases)
        answers[key] = Answer(em, f1, usage["completion_tokens"], signature["text"])
        return reply["clock_ns"]

    report = verify(ledger, offsets, parse, LIMITS_MS)
    good = 0
    itls = []
    rows = report.pop("rows")
    completed = [row for row in rows if row["outcome"] == "complete"]
    for row in completed:
        tokens = answers[row["id"]].tokens
        span = row["last_content_ns"] - row["first_content_ns"]
        if tokens > 1:
            itls.append(span / (tokens - 1))
            good += row["within_limits"] and span <= ITL_NS * (tokens - 1)
    # Replace the two-clock counters, not the full offer-to-retirement window.
    report.update(
        passes=good,
        goodput_hz=good * 1e9 / report["window_ns"] if good else 0.0,
        p95_offer_lag_ms=p95_ms(r["offer_lag_ns"] for r in rows),
        p95_ttft_ms=p95_ms(r["first_content_ns"] for r in completed),
        ttft_misses=sum(
            r["first_content_ns"] > LIMITS_MS["first_content"] * NS_PER_MS
            for r in completed
        ),
        last_content_misses=sum(
            r["last_content_ns"] > LIMITS_MS["last_content"] * NS_PER_MS
            for r in completed
        ),
        itl_misses=sum(itl > ITL_NS for itl in itls),
        completion_tokens=sum(answer.tokens for answer in answers.values()),
        p95_itl_ms=p95_ms(itls),
        undefined_itl=len(answers) - len(itls),
    )
    return report, answers


def compare(baseline, candidate, offered):
    common = baseline.keys() & candidate.keys()
    seen = len(baseline.keys() | candidate.keys())
    require(0 < offered and seen <= offered, "inconsistent offer count")

    def delta(metric):
        # Bound the finite cohort without assuming missing answers are random.
        observed = sum(getattr(row, metric) for row in candidate.values()) - sum(
            getattr(row, metric) for row in baseline.values()
        )
        return {
            "paired_mean": float(
                sum(
                    getattr(candidate[k], metric) - getattr(baseline[k], metric)
                    for k in common
                )
                / len(common)
            )
            if common
            else None,
            "offered_bounds": [
                float((observed - (offered - len(baseline))) / offered),
                float((observed + (offered - len(candidate))) / offered),
            ],
        }

    def worse(a, b):
        return a.em < b.em or a.f1 < b.f1

    losses = sorted(k for k in common if worse(candidate[k], baseline[k]))
    gains = sorted(k for k in common if worse(baseline[k], candidate[k]))
    return {
        "paired": len(common),
        "baseline_only": sorted(baseline.keys() - common),
        "candidate_only": sorted(candidate.keys() - common),
        "neither": offered - seen,
        "em_delta": delta("em"),
        "f1_delta": delta("f1"),
        "text_changes": sorted(
            k for k in common if baseline[k].text != candidate[k].text
        ),
        "complete": len(common) == offered,
        "losses": losses,
        "gains": gains,
        "quality_sample_pass": len(common) == offered and not losses,
    }


def compare_repeats(pairs, offsets):
    """Compare scheduled runs without treating repeated questions as new samples."""
    require(len(pairs) >= 2, "need at least two control/candidate pairs")
    require(
        all(run.keys() <= offsets.keys() for pair in pairs for run in pair),
        "unexpected question in repeat",
    )
    comparisons = [compare(a, b, len(offsets)) for a, b in pairs]
    missing = []
    differences = {}
    text_differences = {}
    for key in offsets:
        if any(key not in run for pair in pairs for run in pair):
            missing.append(key)
            continue
        controls = {a[key].text for a, _ in pairs}
        candidates = {b[key].text for _, b in pairs}
        if len(controls | candidates) > 1:
            text_differences[key] = {
                "control_varies": len(controls) > 1,
                "candidate_varies": len(candidates) > 1,
                "disjoint": controls.isdisjoint(candidates),
            }
        for metric in ("em", "f1"):
            control = [getattr(a[key], metric) for a, _ in pairs]
            candidate = [getattr(b[key], metric) for _, b in pairs]
            if len(set(control + candidate)) == 1:
                continue
            differences.setdefault(key, {})[metric] = {
                "control": list(map(float, control)),
                "candidate": list(map(float, candidate)),
                "control_varies": min(control) != max(control),
                "candidate_varies": min(candidate) != max(candidate),
                "below_all_controls": max(candidate) < min(control),
                "above_all_controls": min(candidate) > max(control),
            }
    return {
        "pairs": comparisons,
        "complete_across_runs": len(offsets) - len(missing),
        "missing_in_any_run": missing,
        "score_differences": differences,
        "text_differences": text_differences,
        "quality_sample_pass": all(c["quality_sample_pass"] for c in comparisons),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture-port", type=int)
    mode.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--repeat",
        type=Path,
        nargs=2,
        action="append",
        metavar=("CONTROL", "CANDIDATE"),
        help="additional scheduled pair of full sweeps, in comparison order",
    )
    args = parser.parse_args()
    if args.repeat:
        if not args.baseline:
            parser.error("--repeat requires --baseline")
        paths = [args.baseline, args.directory] + [
            p for pair in args.repeat for p in pair
        ]
        if len({p.resolve() for p in paths}) != len(paths):
            parser.error("each repeat needs distinct run directories")
    cases = corpus(args.dataset, args.tokenizer)
    keys = iter(cases)
    if args.capture_port is not None:
        require(1 <= args.capture_port <= 65535, "invalid port")
        args.directory.mkdir()
    for name, rate, size in PHASES:
        offsets = {next(keys): round(i * 1000 / rate) for i in range(size)}
        path = args.directory / f"{name}.json.gz"
        if args.capture_port:
            ledger = replay(
                offsets,
                32,
                lambda k: capture(args.capture_port, k, payload(cases[k][0])),
            )
            with gzip.open(path, "xt", compresslevel=1) as out:
                json.dump(ledger, out)
        with gzip.open(path) as source:
            report, answers = audit(json.load(source), offsets, cases)
        if args.baseline:
            with gzip.open(args.baseline / path.name) as source:
                baseline_report, baseline = audit(json.load(source), offsets, cases)
            report["baseline"] = baseline_report
            if args.repeat:
                pairs = [(baseline, answers)]
                for control, candidate in args.repeat:
                    with gzip.open(control / path.name) as source:
                        _, a = audit(json.load(source), offsets, cases)
                    with gzip.open(candidate / path.name) as source:
                        _, b = audit(json.load(source), offsets, cases)
                    pairs.append((a, b))
                report.update(compare_repeats(pairs, offsets))
            else:
                report.update(compare(baseline, answers, size))
        print(json.dumps({"phase": name, **report}), flush=True)


if __name__ == "__main__":
    main()
