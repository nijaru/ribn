# /// script
# requires-python = ">=3.12"
# dependencies = ["tokenizers==0.23.3"]
# ///
"""Matched finite Gemma QA offers; audit raw streams independently of collection."""

import argparse
import gzip
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path
from statistics import median

from endpoint_arrivals import NS_PER_MS, replay, verify, verify_by_class
from endpoint_config import require
from endpoint_overload import capture, classify
from gemma4_decode_quality import DATASET_SHA256, answer_score

# Disjoint questions, including warmup. No selection on answer or engine output.
DEFAULT_MAX_INFLIGHT = 32
PHASES = [("warm", 48, 128)] + [(str(hz), hz, 480) for hz in (16, 32, 48, 64)]
LIMITS_MS = {"first_content": 500, "last_content": 1000}
ITL_NS = 50 * NS_PER_MS
MAX_GAP_NS = 100 * NS_PER_MS
OUTPUT_CAP = {"standard": 64, "short": 16, "long": 64}
DEADLINES = {
    "standard": LIMITS_MS,
    "short": {"first_content": 250, "last_content": 750},
    "long": LIMITS_MS,
}


def schedules(cases, workload, sustained_rate=None):
    require(
        (workload == "sustained") == (sustained_rate is not None),
        "sustained workload and rate must be specified together",
    )
    if workload == "standard":
        require(
            len(cases) >= sum(p[2] for p in PHASES), "insufficient eligible paragraphs"
        )
        keys = iter(cases)
        for name, rate, size in PHASES:
            offsets = {next(keys): round(i * 1000 / rate) for i in range(size)}
            yield name, offsets, dict.fromkeys(offsets, "standard")
        return

    # Keep hash order within each stratum; select before filtering for isolation.
    short = [k for k, (_, n, _) in cases.items() if n <= 192]
    long = [k for k, (_, n, _) in cases.items() if 256 < n <= 960]
    # Fresh server per sustained rate, with identical warmup and measured IDs.
    if workload == "sustained":
        require(1 <= sustained_rate <= 1000, "invalid sustained rate")
        phases = [("warm", 48, 64), (str(sustained_rate), sustained_rate, 1536)]
    else:
        phases = [("warm", 48, 16)] + [(str(hz), hz, 64) for hz in (16, 32, 48, 64)]
    require(
        min(len(short), len(long)) >= sum(size for _, _, size in phases),
        "insufficient mixed prompt strata",
    )
    offers = (
        offer for a, b in zip(short, long) for offer in ((a, "short"), (b, "long"))
    )
    for name, rate, size in phases:
        offsets, classes = {}, {}
        for i in range(2 * size):
            key, label = next(offers)
            if workload not in ("mixed", "sustained", label):
                continue
            due = round(i * 1000 / rate)
            if not offsets:
                origin = due
            offsets[key] = due - origin
            classes[key] = label
        yield f"{workload}-{name}", offsets, classes


@dataclass(frozen=True)
class Answer:
    em: bool
    f1: Fraction
    tokens: int
    text: str
    first_ns: int
    last_ns: int
    missed_last: bool


def corpus(dataset, tokenizer, *, all_questions=False):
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
        (question, p["context"])
        for article in json.loads(data)["data"]
        for p in article["paragraphs"]
        for question in (p["qas"] if all_questions else p["qas"][:1])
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
    return result


def payload(prompt, label="standard", *, prefill_only=False):
    return {
        "model": "gemma",
        "prompt": prompt,
        "stream": True,
        "temperature": 0,
        "max_tokens": 1 if prefill_only else OUTPUT_CAP[label],
        "stream_options": {"include_usage": True},
    }


def p95_ms(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1] / 1e6 if ordered else None


def audit(
    ledger,
    offsets,
    cases,
    classes=None,
    *,
    max_inflight=DEFAULT_MAX_INFLIGHT,
    allow_initial_delay=False,
    prefill_class=None,
):
    require(
        ledger["max_inflight"] == max_inflight and ledger["max_queued"] == 0,
        "wrong client cap",
    )
    scores = {}
    visible_gaps = {}
    rejected = set()

    def parse(raw):
        key = raw["id"]
        prompt, n, aliases = cases[key]
        label = classes[key] if classes is not None else "standard"
        expected = payload(prompt, label, prefill_only=label == prefill_class)
        require(raw["payload"] == expected, "wrong request")
        policy = {
            "model": {"id": expected["model"]},
            "workload": {"output_tokens_mean": expected["max_tokens"]},
        }
        reply = classify(raw, policy, {})
        if reply["outcome"] == "rejected":
            rejected.add(key)
        if reply["outcome"] != "complete":
            return None
        signature = reply["signature"]
        usage = signature["usage"]
        require(usage["prompt_tokens"] == n, f"prompt count mismatch: {key}")
        em, f1 = answer_score(signature["text"], aliases)
        scores[key] = (em, f1, usage["completion_tokens"], signature["text"])
        visible_gaps[key] = max(reply["inter_content_ns"], default=0)
        return reply["clock_ns"]

    if classes is None:
        report = verify(ledger, offsets, parse, LIMITS_MS)
    else:
        limits = {label: DEADLINES[label] for label in dict.fromkeys(classes.values())}
        report = verify_by_class(
            ledger,
            offsets,
            parse,
            classes,
            limits,
            allow_initial_delay=allow_initial_delay,
        )
    report["max_inflight"] = max_inflight
    rows = report.pop("rows")
    answers = {
        row["id"]: Answer(
            *scores[row["id"]],
            row["first_content_ns"],
            row["last_content_ns"],
            missed(row, "last_content"),
        )
        for row in rows
        if row["outcome"] == "complete"
    }
    window = report["window_ns"]
    # Measure the tail after the final planned arrival, including scheduling
    # lag, not just time from the final dispatch to the end of that request.
    report["drain_ms"] = (window - max(offsets.values()) * NS_PER_MS) / NS_PER_MS
    report["http_rejected"] = len(rejected)
    summarize(report, rows, answers, visible_gaps, window, "goodput_hz")
    for label, counts in report.get("by_class", {}).items():
        group = [r for r in rows if r["workload_class"] == label]
        summarize(
            counts, group, answers, visible_gaps, window, "goodput_contribution_hz"
        )
        counts.update(
            max_tokens=1 if label == prefill_class else OUTPUT_CAP[label],
            limits_ms=DEADLINES[label],
            http_rejected=sum(r["id"] in rejected for r in group),
        )
    return report, answers


def missed(row, clock):
    limits = DEADLINES[row.get("workload_class", "standard")]
    return row[f"{clock}_ns"] > limits[clock] * NS_PER_MS


def summarize(report, rows, answers, visible_gaps, window, rate_key):
    mixed_policy = "deadline_misses" in report
    good = 0
    itls = []
    completed = [row for row in rows if row["outcome"] == "complete"]
    for row in completed:
        tokens = answers[row["id"]].tokens
        span = row["last_content_ns"] - row["first_content_ns"]
        if tokens > 1:
            itls.append(span / (tokens - 1))
            good += (
                row["within_limits"]
                and span <= ITL_NS * (tokens - 1)
                and (not mixed_policy or visible_gaps[row["id"]] <= MAX_GAP_NS)
            )
    # Replace the two-clock counters, not the full offer-to-retirement window.
    if mixed_policy:
        gaps = [visible_gaps[r["id"]] for r in completed]
        report["visible_gap_misses"] = sum(g > MAX_GAP_NS for g in gaps)
        report["p95_max_visible_gap_ms"] = p95_ms(gaps)
        report["deadline_passes"] = report["passes"]
        report["pass_fraction"] = good / report["offered"]
    report[rate_key] = good * 1e9 / window if window else 0.0
    report.update(
        passes=good,
        p95_offer_lag_ms=p95_ms(r["offer_lag_ns"] for r in rows),
        p95_dispatch_lag_ms=p95_ms(
            r["dispatch_lag_ns"] for r in rows if "dispatch_lag_ns" in r
        ),
        p95_ttft_ms=p95_ms(r["first_content_ns"] for r in completed),
        p95_last_content_ms=p95_ms(r["last_content_ns"] for r in completed),
        p95_stream_ms=p95_ms(
            r["last_content_ns"] - r["first_content_ns"] for r in completed
        ),
        ttft_misses=sum(missed(r, "first_content") for r in completed),
        last_content_misses=sum(missed(r, "last_content") for r in completed),
        itl_misses=sum(itl > ITL_NS for itl in itls),
        completion_tokens=sum(answers[r["id"]].tokens for r in completed),
        p95_itl_ms=p95_ms(itls),
        undefined_itl=len(completed) - len(itls),
    )


def matched_latency(pairs):
    """Candidate minus control on equal text and token count, not token identity."""
    matched = [(a, b) for a, b in pairs if a.tokens == b.tokens and a.text == b.text]
    bands = {}
    for low, high in ((1, 8), (9, 16), (17, 32), (33, 64)):
        group = [(a, b) for a, b in matched if low <= a.tokens <= high]
        if group:
            bands[f"{low}-{high}"] = {
                "pairs": len(group),
                "median_first_delta_ms": median(
                    b.first_ns - a.first_ns for a, b in group
                )
                / NS_PER_MS,
                "median_stream_delta_ms": median(
                    (b.last_ns - b.first_ns) - (a.last_ns - a.first_ns)
                    for a, b in group
                )
                / NS_PER_MS,
            }
    return {
        "pairs": len(matched),
        "both_missed_last": sum(a.missed_last and b.missed_last for a, b in matched),
        "baseline_only_missed_last": sum(
            a.missed_last and not b.missed_last for a, b in matched
        ),
        "candidate_only_missed_last": sum(
            b.missed_last and not a.missed_last for a, b in matched
        ),
        "by_completion_tokens": bands,
    }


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
        "matched_latency": matched_latency((baseline[k], candidate[k]) for k in common),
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


def quality(pairs, offsets):
    def subset(run):
        return {k: run[k] for k in offsets if k in run}

    selected = [(subset(a), subset(b)) for a, b in pairs]
    if len(selected) == 1:
        return compare(*selected[0], len(offsets))
    return compare_repeats(selected, offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--workload",
        choices=("standard", "mixed", "short", "long", "sustained"),
        default="standard",
        help="original sweep, interleaved QA, one isolated half, or fixed-cohort load",
    )
    parser.add_argument(
        "--rate",
        type=int,
        help="offers/s for one sustained run on a fresh server",
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        choices=(32, 64, 128),
        default=DEFAULT_MAX_INFLIGHT,
        help="client request cap for capture and audit (default: %(default)s), independent of server concurrency",
    )
    parser.add_argument(
        "--isolate",
        choices=("short", "long"),
        help="keep mixed sustained warmup, then offer only this class at its original offsets",
    )
    parser.add_argument(
        "--keep-peer-prefill",
        action="store_true",
        help="with --isolate, keep the other class as one-token background traffic",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--mixed-reference",
        type=Path,
        help="audit an isolated sustained run against the same class in this full mixed run",
    )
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
    if args.repeat and not args.baseline:
        parser.error("--repeat requires --baseline")
    if args.baseline:
        paths = [args.baseline, args.directory] + [
            p for pair in args.repeat or [] for p in pair
        ]
        if len({p.resolve() for p in paths}) != len(paths):
            parser.error("comparisons need distinct run directories")
    sustained = args.workload == "sustained"
    if sustained != (args.rate is not None) or (
        sustained and not 1 <= args.rate <= 1000
    ):
        parser.error("--rate 1..1000 is required only for --workload sustained")
    if args.isolate and not sustained:
        parser.error("--isolate requires --workload sustained")
    if args.keep_peer_prefill and (not args.isolate or args.baseline):
        parser.error(
            "--keep-peer-prefill requires --isolate and capture or --mixed-reference"
        )
    if args.mixed_reference and (
        not args.isolate or args.mixed_reference.resolve() == args.directory.resolve()
    ):
        parser.error("--mixed-reference requires --isolate and a distinct mixed run")
    cases = corpus(args.dataset, args.tokenizer, all_questions=sustained)
    plan = list(schedules(cases, args.workload, args.rate))
    if args.capture_port is not None:
        require(1 <= args.capture_port <= 65535, "invalid port")
        args.directory.mkdir()
    for name, offsets, classes in plan:
        report = run_phase(args, cases, name, offsets, classes)
        print(json.dumps({"phase": name, **report}), flush=True)


def run_phase(args, cases, name, offsets, classes):
    isolated = args.isolate is not None and name != "sustained-warm"

    peer = None
    if isolated and args.keep_peer_prefill:
        peer = "short" if args.isolate == "long" else "long"

    def load(directory, offsets, classes, *, filtered=False, prefill_class=None):
        with gzip.open(directory / f"{name}.json.gz") as source:
            return audit(
                json.load(source),
                offsets,
                cases,
                None if args.workload == "standard" else classes,
                max_inflight=args.max_inflight,
                allow_initial_delay=filtered,
                prefill_class=prefill_class,
            )

    # Audit the entire mixed ledger before restricting the paired answers.
    if args.mixed_reference:
        mixed, reference = load(args.mixed_reference, offsets, classes)
        require(
            mixed["completed"] == len(offsets),
            "incomplete mixed reference" if isolated else "incomplete mixed warmup",
        )
    target = offsets
    if isolated:
        target = {k: t for k, t in offsets.items() if classes[k] == args.isolate}
        if not peer:
            offsets = target
            classes = dict.fromkeys(offsets, args.isolate)
    if args.capture_port:
        ledger = replay(
            offsets,
            args.max_inflight,
            lambda k: capture(
                args.capture_port,
                k,
                payload(cases[k][0], classes[k], prefill_only=classes[k] == peer),
            ),
            allow_initial_delay=isolated and not peer,
        )
        with gzip.open(
            args.directory / f"{name}.json.gz", "xt", compresslevel=1
        ) as out:
            json.dump(ledger, out)

    def arm(directory):
        result, answers = load(
            directory,
            offsets,
            classes,
            filtered=isolated and not peer,
            prefill_class=peer,
        )
        if args.isolate and not isolated:
            require(result["completed"] == len(offsets), "incomplete mixed warmup")
        return result, answers

    report, answers = arm(args.directory)
    if peer:
        # One-token peers have no ITL and aren't QA attempts. Never report
        # their scores or a combined goodput as if this were the mixed arm.
        background = report["by_class"][peer]
        require(
            background["offered"]
            == background["completed"]
            == background["completion_tokens"],
            "incomplete one-token background",
        )
        report = {
            "target": report["by_class"][args.isolate],
            "prefill_class": peer,
            "prefill_requests": background["completed"],
            "prefill_p95_offer_lag_ms": background["p95_offer_lag_ms"],
            "prefill_p95_dispatch_lag_ms": background["p95_dispatch_lag_ms"],
            **{
                key: report[key]
                for key in ("max_inflight", "peak_inflight", "window_ns", "drain_ms")
            },
        }
    if args.isolate:
        report["isolated_class"] = args.isolate if isolated else None
    if args.mixed_reference:
        report["mixed_reference"] = mixed
        report.update(quality([(reference, answers)], target))
    if args.baseline:
        report["baseline"], baseline = arm(args.baseline)
        pairs = [(baseline, answers)]
        for control, candidate in args.repeat or []:
            pairs.append((arm(control)[1], arm(candidate)[1]))
        report.update(quality(pairs, offsets))
        for label, counts in report.get("by_class", {}).items():
            group = {k: t for k, t in offsets.items() if classes[k] == label}
            counts.update(quality(pairs, group))
    return report


if __name__ == "__main__":
    main()
