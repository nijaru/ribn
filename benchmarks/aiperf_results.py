"""Offline protocol, usage, prompt-cohort and selected clock/rate audit of AIPerf v0.13."""

import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import pairwise
from statistics import median
from urllib.parse import urlsplit

from aiperf_clock import TIMESTAMP_UNCERTAINTY_NS, exported_epoch_ns
from aiperf_stream import (
    completion_stream,
    timestamp,
    validate_clocks,
    validate_payload,
)
from endpoint_config import (
    AIPERF_VERSION,
    SLOS,
    captures_server_timing,
    check_config,
    number,
    parse_manifest,
    require,
)
from endpoint_trace import audit_trace, trace_snapshot

EXPORT_SCHEMA = "1.4"


def read_json(path):
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"expected a JSON object in {path.name}")
    return value


def records(path):
    result = {}
    with path.open() as source:
        for line in source:
            record = json.loads(line)
            metadata = record["metadata"]
            key = metadata["x_request_id"]
            require(
                isinstance(key, str) and key and key not in result,
                f"missing/duplicate request ID in {path.name}",
            )
            require(
                metadata["benchmark_phase"] in ("warmup", "profiling"),
                "unexpected benchmark phase",
            )
            result[key] = record
    return result


def metric(record, key, field="value", unit="tokens"):
    require(isinstance(record, dict), "invalid metrics object")
    value = record.get(key, {})
    require(
        isinstance(value, dict)
        and value.get("unit") == unit
        and number(value.get(field)),
        f"missing/invalid metric {key}",
    )
    return value[field]


def audit_timing_metrics(metrics, timing, completion_tokens):
    # Match v0.13's internal ns arithmetic, then its display-unit conversion.
    expected = {
        "time_to_first_token": timing["first_content"],
        "request_latency": timing["last_content"],
    }
    if completion_tokens >= 2:
        # Exact effective endpoint settings disable per-chunk usage. AIPerf
        # assumes one token in the first content chunk; these are not token taps.
        expected["inter_token_latency"] = (
            timing["last_content"] - timing["first_content"]
        ) / (completion_tokens - 1)
    else:
        require(
            "inter_token_latency" not in metrics,
            "inter_token_latency must be absent below two output tokens",
        )
    for name, value in expected.items():
        require(
            metric(metrics, name, unit="ms") == value * 1e-6,
            f"raw clock/metric mismatch: {name}",
        )
    return expected


def audit_slo_request(metrics, latencies_ns, slos):
    # Native required-metric checks omit the counter when ITL is undefined.
    if any(SLOS[name] not in latencies_ns for name in slos):
        require(
            "good_request_count" not in metrics,
            "good_request_count must be absent for undefined SLO metrics",
        )
        return None
    # Compare internal ns, not rounded exported ms. Match the pinned ms->ns factor.
    good = int(
        all(latencies_ns[SLOS[name]] <= limit * 1e6 for name, limit in slos.items())
    )
    require(
        metric(metrics, "good_request_count", unit="requests") == good,
        "per-request SLO classification mismatch",
    )
    return "met" if good else "violated"


def audit_slo_summary(summary, outcomes, failures, attempted):
    counts = Counter(outcomes.values())
    good = counts["met"]
    if counts["met"] + counts["violated"]:
        require(
            metric(summary, "good_request_count", "avg", "requests") == good,
            "aggregate SLO count mismatch",
        )
    else:
        require(
            "good_request_count" not in summary,
            "aggregate SLO count must be absent without defined request SLO metrics",
        )
    fraction = good / attempted
    require(
        metric(summary, "good_request_fraction", "avg", "ratio") == fraction,
        "aggregate attempted SLO fraction mismatch",
    )
    return {
        "request_outcomes": outcomes,
        "good_requests": good,
        "violated_requests": counts["violated"],
        "undefined_requests": counts["undefined"],
        "failed_requests": len(failures),
        "attempted_fraction": fraction,
    }


def audit_aggregate_rates(summary, successful, completion_tokens, attainment, timezone):
    """Reconcile rates after the caller validates single-phase config and all counts."""
    require(timezone in (None, "UTC"), "unsupported recorded client timezone")
    if timezone is None:
        return None
    start = exported_epoch_ns(summary.get("start_time"), "start_time")
    end = exported_epoch_ns(summary.get("end_time"), "end_time")
    low = end - start - 2 * TIMESTAMP_UNCERTAINTY_NS
    high = end - start + 2 * TIMESTAMP_UNCERTAINTY_NS
    require(low > 0, "phase duration too short/reversed for serialization-bound rate audit")
    require(
        metric(summary, "total_osl", "avg") == completion_tokens,
        "aggregate OSL/usage mismatch",
    )
    numerators = {
        "request_throughput": (successful, "requests/sec"),
        "output_token_throughput": (completion_tokens, "tokens/sec"),
        "goodput": (None, "requests/sec"),
    }
    if attainment and attainment["good_requests"] + attainment["violated_requests"]:
        numerators["goodput"] = (attainment["good_requests"], "requests/sec")

    # Native N / (D * (1 / 1e9)) has two possible numerator roundings (N's
    # binary64 conversion and final division), three denominator roundings
    # (D's conversion, the seconds factor and multiplication). Compare exact
    # rational envelopes, not rounded bounds or an empirical tolerance.
    u = Fraction(1, 1 << 53)
    round_low = (1 - u) ** 2 / (1 + u) ** 3
    round_high = (1 + u) ** 2 / (1 - u) ** 3
    rates = {}
    for name, (numerator, unit) in numerators.items():
        if numerator is None:
            require(name not in summary, f"{name} must be absent without defined SLOs")
            rates[name] = None
            continue
        value = metric(summary, name, "avg", unit)
        if numerator == 0:
            require(value == 0, f"aggregate rate mismatch: {name}")
        else:
            lower = Fraction(numerator * 1_000_000_000, high) * round_low
            upper = Fraction(numerator * 1_000_000_000, low) * round_high
            require(lower <= Fraction(value) <= upper, f"aggregate rate mismatch: {name}")
        rates[name] = value
    return {
        "duration_ns_bounds": [low, high],
        "timestamp_serialization_uncertainty_ns": TIMESTAMP_UNCERTAINTY_NS,
        "rates_per_second": rates,
        "source": "client/profile_export_aiperf.json:start_time,end_time",
    }


def issued_load(raw, profiling, workload):
    """Actual single-host starts, never the rate limiter's unrecorded arrival plan."""
    starts = sorted(timestamp(raw[key].get("start_perf_ns")) for key in profiling)
    gaps = [right - left for left, right in pairwise(starts)]
    return {
        "configured_request_rate": workload.get("request_rate"),
        "max_concurrency": workload["max_concurrency"],
        "issued_requests": len(starts),
        "start_span_ns": starts[-1] - starts[0],
        "start_interval_ns": {
            "min": min(gaps) if gaps else None,
            "median": median(gaps) if gaps else None,
            "max": max(gaps) if gaps else None,
        },
    }


def prompt_cohort(raw, profiling):
    """Identify the decoded UTF-8 prompt multiset, not an arrival schedule."""
    counts = Counter()
    unavailable = []
    for key in profiling:
        payload = raw[key].get("payload")
        prompt = payload.get("prompt") if isinstance(payload, dict) else None
        if not isinstance(prompt, str):
            unavailable.append(key)
            continue
        try:
            counts[hashlib.sha256(prompt.encode("utf-8")).hexdigest()] += 1
        except UnicodeEncodeError:
            unavailable.append(key)
    encoded = json.dumps(sorted(counts.items()), separators=(",", ":")).encode("ascii")
    return {
        "algorithm": "sha256-utf8-prompt-multiset-v1",
        # Never present a partial digest as the identity of all attempted work.
        "sha256": None
        if unavailable
        else hashlib.sha256(
            b"ribn:profiling-prompt-multiset:v1\0" + encoded
        ).hexdigest(),
        "requests": len(profiling),
        "unavailable_request_ids": sorted(unavailable),
    }


def client_empty_stop_usage(record, raw, manifest):
    """Recover terminal usage only for the pinned client's no-content error."""
    error = record["error"]
    if not (
        raw.get("status") == 200
        and raw["metadata"].get("was_cancelled") is False
        and isinstance(error, dict)
        and error == raw.get("error")
        and error.get("type") == "InvalidInferenceResultError"
        and isinstance(error.get("message"), str)
        and "No responses with actual content" in error["message"]
    ):
        return None
    try:
        usage, _ = completion_stream(raw, manifest, empty_stop=True)
    except (ValueError, KeyError, TypeError):
        # The client error alone does not establish a valid terminal response.
        return None
    return usage


def validate(directory):
    _, _, report = _audit(directory)
    return report


def _audit(directory):
    snapshot = (directory / "manifest.toml").read_bytes()
    manifest = parse_manifest(snapshot)
    require(
        (directory / "client-exit-code").read_text().strip() == "0",
        "AIPerf process did not succeed",
    )
    provenance = read_json(directory / "invocation.json")
    digest = hashlib.sha256(snapshot).hexdigest()
    require(
        provenance.get("manifest_sha256") == digest, "manifest changed after invocation"
    )
    trace = trace_snapshot(directory, manifest, provenance)
    client = directory / "client"
    summary = read_json(client / "profile_export_aiperf.json")
    require(
        summary.get("aiperf_version") == AIPERF_VERSION
        and summary.get("schema_version") == EXPORT_SCHEMA,
        "unsupported AIPerf version/export schema",
    )
    require(
        summary.get("is_complete") is True and summary.get("was_cancelled") is False,
        "AIPerf run was incomplete/cancelled",
    )
    check_config(
        summary.get("input_config"),
        manifest,
        (directory / manifest["workload"]["trace_file"]).resolve()
        if trace is not None
        else None,
    )
    ordinary = records(client / "profile_export.jsonl")
    raw = records(client / "profile_export_raw.jsonl")
    require(ordinary.keys() == raw.keys(), "ordinary/raw request IDs differ")
    expected = manifest["workload"]["request_count"]
    profiling = [
        key
        for key, record in ordinary.items()
        if record["metadata"]["benchmark_phase"] == "profiling"
    ]
    require(
        len(profiling) == expected,
        f"expected {expected} profiling records, got {len(profiling)}",
    )
    require(
        len(ordinary) - len(profiling) == manifest["workload"]["warmup_requests"],
        "warmup count differs",
    )
    trace_cohort = (
        audit_trace(
            raw,
            trace,
            manifest,
            start_time=summary.get("start_time"),
            client_timezone=provenance.get("client_timezone"),
        )
        if trace is not None
        else None
    )
    load = issued_load(raw, profiling, manifest["workload"])
    timings = {}
    slos = manifest.get("slo", {})
    slo_outcomes = {}
    failures = []
    invalid = []
    warmup_errors = []
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    empty_stop_usage = {}
    server_timing = {}
    seen_response_ids = set()
    successful = 0
    for key, record in ordinary.items():
        request = raw[key]
        require(record["metadata"] == request["metadata"], f"metadata mismatch: {key}")
        phase = record["metadata"]["benchmark_phase"]
        if record.get("error") is not None:
            failure = {"request_id": key, "error": record["error"]}
            if phase == "profiling":
                failures.append(failure)
            else:
                warmup_errors.append(failure)
            try:
                validate_clocks(request)
                # An absent payload leaves the prompt cohort unattested. When
                # recorded, its policy must match even if the attempt failed.
                payload = request.get("payload")
                if payload is not None and payload != {}:
                    validate_payload(request, manifest)
                if slos:
                    require(
                        "good_request_count" not in record.get("metrics", {}),
                        "failed request must not have a good_request_count",
                    )
                if phase == "profiling":
                    usage = client_empty_stop_usage(record, request, manifest)
                    if usage is not None:
                        empty_stop_usage[key] = {
                            field: usage[field] for field in totals
                        }
            except (ValueError, KeyError, TypeError) as error:
                if phase == "profiling":
                    invalid.append({"request_id": key, "error": str(error)})
                else:
                    failure["validation_error"] = str(error)
            continue
        try:
            require(
                not record["metadata"].get("was_cancelled")
                and not request.get("error"),
                "request was cancelled/failed",
            )
            require(request.get("status") == 200, "request did not return HTTP 200")
            usage, timing = completion_stream(request, manifest)
            latencies_ns = audit_timing_metrics(
                record["metrics"], timing, usage["completion_tokens"]
            )
            outcome = (
                audit_slo_request(record["metrics"], latencies_ns, slos)
                if slos
                else None
            )
            for field, value in usage.items():
                if field in totals:
                    require(
                        metric(record["metrics"], f"usage_{field}") == value,
                        f"usage metric mismatch: {field}",
                    )
            require(
                metric(record["metrics"], "output_sequence_length")
                == usage["completion_tokens"],
                "OSL/usage mismatch",
            )
            receipt = timing.pop("server_timing", None)
            if receipt is not None:
                response_id = receipt["response_id"]
                require(
                    response_id not in seen_response_ids,
                    "duplicate server timing response id",
                )
                seen_response_ids.add(response_id)
                if phase == "profiling":
                    server_timing[key] = receipt
            if phase == "profiling":
                timings[key] = timing
                if slos:
                    slo_outcomes[key] = outcome or "undefined"
                successful += 1
                for field in totals:
                    totals[field] += usage[field]
        except (ValueError, KeyError, TypeError) as error:
            target = invalid if phase == "profiling" else warmup_errors
            target.append({"request_id": key, "error": str(error)})
    native_success = metric(summary, "request_count", "avg", "requests")
    native_errors = (
        metric(summary, "error_request_count", "avg", "requests")
        if "error_request_count" in summary
        else 0
    )
    require(
        native_success + native_errors == expected and native_errors == len(failures),
        "aggregate request counts differ",
    )
    slo_attainment = None
    aggregate_rate_audit = None
    if not invalid:
        require(native_success == successful, "aggregate success count differs")
        for field, value in totals.items():
            if successful:
                require(
                    metric(summary, f"total_usage_{field}", "avg") == value,
                    f"aggregate usage mismatch: {field}",
                )
        if slos and not warmup_errors and successful:
            slo_attainment = audit_slo_summary(
                summary, slo_outcomes, failures, expected
            )
        if not warmup_errors and successful:
            aggregate_rate_audit = audit_aggregate_rates(
                summary,
                successful,
                totals["completion_tokens"],
                slo_attainment,
                provenance.get("client_timezone"),
            )
    verified_terminals = successful + len(empty_stop_usage)
    report = {
        "protocol_valid": not invalid and not warmup_errors and successful > 0,
        "quality_scope": manifest["run"]["quality_scope"],
        "attempted_requests": expected,
        "planned_arrivals_audited": False,
        "issued_load": load,
        "prompt_cohort": prompt_cohort(raw, profiling),
        "trace_cohort": trace_cohort,
        "audited_request_timing_metrics": [
            "time_to_first_token",
            "request_latency",
            "inter_token_latency",
        ],
        "request_timing_ns": timings,
        "timing_source": "client/profile_export_raw.jsonl",
        "successful_requests": successful,
        "failed_requests": len(failures),
        "invalid_requests": invalid,
        "warmup_errors": warmup_errors,
        "failures": failures,
        **totals,
        "terminal_usage": {
            "verified_requests": verified_terminals,
            "unverified_requests": expected - verified_terminals,
            **{
                field: total + sum(usage[field] for usage in empty_stop_usage.values())
                for field, total in totals.items()
            },
            "empty_stop_usage_by_request": empty_stop_usage,
        },
        "slo": slos,
        "slo_attainment": slo_attainment,
        "aggregate_rate_audit": aggregate_rate_audit,
        "metrics_source": "client/profile_export_aiperf.json",
        "performance_metrics_audited": False,
        "readiness": "Automatic probes disabled; endpoint must already be ready. Zero warmup does not prove cold state.",
        "limitations": "Protocol/usage, prompt multiset, specified raw-clock/usage-ratio, UTC single-phase aggregate request/output-token/goodput rates and configured joint SLO count/fraction audit only; not observed token intervals, aggregate percentiles, planned arrivals, HTTP EOF, numerical, GPU or physical-memory qualification.",
    }
    if captures_server_timing(manifest):
        report["server_timing"] = {
            "clock": "server monotonic, relative to HTTP slot grant",
            "source": report["timing_source"],
            "verified_requests": len(server_timing),
            "unverified_requests": expected - len(server_timing),
            "by_request": server_timing,
        }
    return manifest, provenance, report


def _fixed_offer(directory, side):
    try:
        manifest, invocation, report = _audit(directory)
        # For a fixed schedule, _audit binds every profiling attempt (including
        # failures) to one trace row and verifies the hash of that same snapshot.
        require(report["trace_cohort"] is not None, "requires fixed_schedule")
        if not report["protocol_valid"]:
            invalid = report["invalid_requests"]
            detail = (
                f"request {invalid[0]['request_id']}: {invalid[0]['error']}"
                if invalid
                else "no audited successful requests"
            )
            raise ValueError(f"native exports did not pass validation: {detail}")
        for field in ("python", "platform", "client_timezone"):
            value = invocation.get(field)
            require(isinstance(value, str) and value.strip(), f"missing client {field}")
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{side} run {directory}: {error}") from error
    return manifest, invocation, report


def compare(left, right):
    """Check declared fixed-schedule offers; keep the observed outcomes separate."""
    left_manifest, left_invocation, left_report = _fixed_offer(left, "left")
    right_manifest, right_invocation, right_report = _fixed_offer(right, "right")
    for section, ignored in {
        "run": {"name", "engine", "engine_version", "engine_commit"},
        "model": {"id"},
        "hardware": set(),
        "server": {"base_url", "command"},
        "workload": {"trace_file"},
        "sampling": set(),
        "slo": set(),
    }.items():
        a = left_manifest.get(section, {})
        b = right_manifest.get(section, {})
        for field in sorted((a.keys() | b.keys()) - ignored):
            require(
                field in a and field in b and a[field] == b[field],
                f"{section}.{field} differs",
            )
    require(
        urlsplit(left_manifest["server"]["base_url"]).scheme
        == urlsplit(right_manifest["server"]["base_url"]).scheme,
        "server URL scheme differs",
    )
    for field in ("python", "platform", "client_timezone"):
        require(
            left_invocation[field] == right_invocation[field], f"client {field} differs"
        )
    trace_sha256 = left_invocation["trace_sha256"]
    require(trace_sha256 == right_invocation["trace_sha256"], "trace bytes differ")

    def outcomes(directory, report):
        return {
            "directory": str(directory),
            **{
                key: report[key]
                for key in (
                    "attempted_requests",
                    "successful_requests",
                    "failed_requests",
                    "issued_load",
                    "terminal_usage",
                    "slo_attainment",
                    "aggregate_rate_audit",
                )
            },
        }

    return {
        "matched_offered_workload": True,
        "trace_sha256": trace_sha256,
        "matched_attempts_per_run": left_report["trace_cohort"]["matched_attempts"],
        "slo": left_report["slo"],
        "left": outcomes(left, left_report),
        "right": outcomes(right, right_report),
        "limitations": (
            "Matched declared inputs and client settings, not equal dispatch timing, "
            "server admission, model quality, hardware attestation or a performance ranking."
        ),
    }
