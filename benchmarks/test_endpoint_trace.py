"""Trace snapshots must identify all attempted work, not just surviving requests."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from aiperf_results import validate
from endpoint import run
from endpoint_config import parse_manifest
from endpoint_trace import parse_trace
from test_endpoint import MANIFEST, export, fixture

TRACE_MANIFEST = MANIFEST.replace(
    'kind = "synthetic"', 'kind = "fixed_schedule"\ntrace_file = "schedule.jsonl"'
)
for line in (
    "input_tokens_mean = 16\n",
    "input_tokens_stddev = 0\n",
    "request_rate = 0.0\n",
    'arrival_pattern = "poisson"\n',
):
    TRACE_MANIFEST = TRACE_MANIFEST.replace(line, "")


def rows(count=2):
    return [
        {
            "session_id": f"req-{i}",
            "timestamp": i * 50,
            "text_input": f"fixture prompt {i}",
            "output_length": 8,
        }
        for i in range(count)
    ]


def trace_fixture(directory, *, recorded_client=False):
    ordinary, raw, summary = fixture(directory)
    invocation = (
        {"client_timezone": "UTC", "python": "3.13", "platform": "fixture"}
        if recorded_client
        else {}
    )
    contents = "".join(json.dumps(row) + "\n" for row in rows()).encode()
    (directory / "schedule.jsonl").write_bytes(contents)
    (directory / "manifest.toml").write_text(TRACE_MANIFEST)
    (directory / "invocation.json").write_text(
        json.dumps(
            {
                "manifest_sha256": hashlib.sha256(TRACE_MANIFEST.encode()).hexdigest(),
                "trace_sha256": hashlib.sha256(contents).hexdigest(),
                **invocation,
            }
        )
    )
    for i, (o, r) in enumerate(zip(ordinary, raw, strict=True)):
        o["metadata"].update(conversation_id=f"req-{i}", turn_index=0)
        r["metadata"].update(conversation_id=f"req-{i}", turn_index=0)
        if recorded_client:
            start = 1_767_225_601_000_000_000 + i * 2_000_000_000
            o["metadata"]["request_start_ns"] = r["metadata"]["request_start_ns"] = (
                start
            )
    cfg = summary["input_config"]
    cfg["datasets"] = [
        {
            "name": "main",
            "type": "file",
            "path": str((directory / "schedule.jsonl").resolve()),
            "format": "mooncake_trace",
            "sampling": "sequential",
            "random_seed": 42,
        }
    ]
    cfg["phases"][0]["type"] = "fixed_schedule"
    export(directory, ordinary, raw, summary)
    return ordinary, raw, summary


class TraceTests(unittest.TestCase):
    def test_runner_pins_child_timezone_without_changing_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            manifest = d / "manifest.toml"
            manifest.write_text(TRACE_MANIFEST)
            (d / "schedule.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows())
            )
            with (
                patch.dict(os.environ, {"TZ": "Etc/GMT+9"}),
                patch("endpoint.shutil.which", return_value="/fixture/aiperf"),
                patch("endpoint.platform.platform", return_value="fixture"),
                patch(
                    "endpoint.subprocess.run",
                    return_value=Mock(stdout="0.13.0", returncode=0),
                ) as client,
                patch("endpoint.validate", return_value={"protocol_valid": True}),
            ):
                run(manifest, d / "out", "aiperf")
                self.assertEqual(os.environ["TZ"], "Etc/GMT+9")
                self.assertEqual(len(client.call_args_list), 2)
                for call in client.call_args_list:
                    self.assertEqual(call.kwargs["env"]["TZ"], "UTC")
            provenance = json.loads((d / "out" / "invocation.json").read_text())
            self.assertEqual(provenance["client_timezone"], "UTC")

    def test_uniform_delay_changes_epoch_diagnostic_not_monotonic_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ordinary, raw, summary = trace_fixture(d)
            summary["start_time"] = "2026-01-01T00:00:00.000001"
            export(d, ordinary, raw, summary)
            self.assertIsNone(validate(d)["trace_cohort"]["reported_phase_clock"])
            provenance = json.loads((d / "invocation.json").read_text())
            provenance["client_timezone"] = "UTC"
            (d / "invocation.json").write_text(json.dumps(provenance))
            epoch = 1_767_225_600_000_001_000
            for shift in (0, 1 << 30, -2_000_000_000):
                for i, (o, r) in enumerate(zip(ordinary, raw, strict=True)):
                    r["metadata"]["request_start_ns"] = (
                        epoch + i * 50_000_000 + 1_000_000_000 + shift
                    )
                    o["metadata"] = copy.deepcopy(r["metadata"])
                export(d, ordinary, raw, summary)
                report = validate(d)
                self.assertTrue(report["protocol_valid"])
                self.assertFalse(report["planned_arrivals_audited"])
                clock = report["trace_cohort"]["reported_phase_clock"]
                self.assertFalse(clock["monotonic_alignment_audited"])
                self.assertEqual(
                    clock["origin_ns_bounds"], [epoch - 2000, epoch + 2000]
                )
                self.assertEqual(
                    clock["dispatch_offset_ns_bounds"],
                    {
                        r["session_id"]: [
                            1_000_000_000 + shift - 2000,
                            1_000_000_000 + shift + 2000,
                        ]
                        for r in rows()
                    },
                )

    def test_epoch_diagnostic_rejects_ambiguous_or_invalid_recorded_clocks(self):
        for start, zone, wall in (
            (None, "UTC", 1),
            ("2026-01-01", "UTC", 1),
            ("2026-01-01T00:00:00Z", "UTC", 1),
            ("1969-12-31T23:59:59", "UTC", 1),
            ("2106-02-07T06:28:16", "UTC", 1),
            ("2026-01-01T00:00:00", "local", 1),
            ("2026-01-01T00:00:00", "UTC", True),
            ("2026-01-01T00:00:00", "UTC", -1),
        ):
            with (
                self.subTest(start=start, zone=zone, wall=wall),
                tempfile.TemporaryDirectory() as tmp,
            ):
                d = Path(tmp)
                o, r, s = trace_fixture(d)
                provenance = json.loads((d / "invocation.json").read_text())
                provenance["client_timezone"] = zone
                (d / "invocation.json").write_text(json.dumps(provenance))
                s["start_time"] = start
                for ordinary, raw in zip(o, r, strict=True):
                    raw["metadata"]["request_start_ns"] = 1_767_225_601_000_000_000
                    ordinary["metadata"] = copy.deepcopy(raw["metadata"])
                r[0]["metadata"]["request_start_ns"] = wall
                o[0]["metadata"] = copy.deepcopy(r[0]["metadata"])
                export(d, o, r, s)
                with self.assertRaises(ValueError):
                    validate(d)

    def test_unicode_prompt_separators_are_not_jsonl_boundaries(self):
        data = rows()
        data[0]["text_input"] = "hello\u0085world\u2028again\u2029end"
        contents = "\n".join(
            json.dumps(row, ensure_ascii=False) for row in data
        ).encode("utf-8")
        parsed = parse_trace(
            contents, parse_manifest(TRACE_MANIFEST.encode())["workload"]
        )
        self.assertEqual(parsed["req-0"]["text_input"], data[0]["text_input"])

    def test_rejects_invalid_whole_trace_before_any_client_or_output(self):
        for change in (
            lambda r: r[0].update(timestamp=1),
            lambda r: r[1].update(timestamp=True),
            lambda r: r[1].update(timestamp=-1),
            lambda r: r[1].update(session_id=r[0]["session_id"]),
            lambda r: r[1].update(session_id="bad\nheader"),
            lambda r: r[1].update(output_length=9),
            lambda r: r[1].update(text_input=""),
            lambda r: r[1].update(payload={}),
            lambda r: r.pop(),
        ):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                r = rows()
                change(r)
                (d / "manifest.toml").write_text(TRACE_MANIFEST)
                (d / "schedule.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in r)
                )
                with patch("endpoint.subprocess.run") as client:
                    with self.assertRaises(ValueError):
                        run(d / "manifest.toml", d / "out", "aiperf")
                    client.assert_not_called()
                self.assertFalse((d / "out").exists())

    def test_manifest_rejects_ambiguous_controls_and_sidecar_paths(self):
        for old, new in [
            ("warmup_requests = 0", "warmup_requests = 1"),
            ("schedule.jsonl", "../schedule.jsonl"),
            ("schedule.jsonl", "/schedule.jsonl"),
            ("max_concurrency = 1", "max_concurrency = 1\nrequest_rate = 0.0"),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                parse_manifest(TRACE_MANIFEST.replace(old, new).encode())
        self.assertEqual(
            list(
                parse_trace(
                    "".join(json.dumps(r) + "\n" for r in rows()).encode(),
                    parse_manifest(TRACE_MANIFEST.encode())["workload"],
                )
            ),
            ["req-0", "req-1"],
        )

    def test_all_attempts_include_failed_trace_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            o, r, s = trace_fixture(d)
            o[1]["error"] = {"message": "overload"}
            o[1]["metrics"] = {}
            r[1]["status"] = 429
            r[1]["responses"] = []
            s["request_count"]["avg"] = 1
            s["error_request_count"] = {"unit": "requests", "avg": 1}
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                s[f"total_usage_{k}"]["avg"] /= 2
            export(d, o, r, s)
            report = validate(d)
            self.assertTrue(report["protocol_valid"])
            self.assertEqual(report["trace_cohort"]["matched_attempts"], 2)
            self.assertEqual(report["failed_requests"], 1)
            self.assertIsNone(report["issued_load"]["configured_request_rate"])
            r[1]["payload"]["prompt"] = "substituted"
            export(d, o, r, s)
            with self.assertRaisesRegex(ValueError, "trace request prompt"):
                validate(d)

    def test_rejects_changed_snapshot_or_any_conversation_mismatch(self):
        for change in ("bytes", "id", "duplicate", "turn", "prompt", "cap", "config"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                o, r, s = trace_fixture(d)
                if change == "bytes":
                    (d / "schedule.jsonl").write_bytes(
                        (d / "schedule.jsonl").read_bytes() + b"\n"
                    )
                elif change == "config":
                    s["input_config"]["datasets"][0]["path"] = "elsewhere.jsonl"
                elif change in ("id", "duplicate", "turn"):
                    r[1]["metadata"].update(
                        {
                            "id": {"conversation_id": "unknown"},
                            "duplicate": {"conversation_id": "req-0"},
                            "turn": {"turn_index": 1},
                        }[change]
                    )
                    o[1]["metadata"] = copy.deepcopy(r[1]["metadata"])
                elif change == "prompt":
                    r[0]["payload"]["prompt"] = "wrong"
                else:
                    r[0]["payload"]["max_tokens"] = 9
                export(d, o, r, s)
                with self.assertRaises(ValueError):
                    validate(d)


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left, self.right = (Path(tmp.name) / name for name in ("left", "right"))
        trace_fixture(self.left, recorded_client=True)
        self.ordinary, self.raw, self.summary = trace_fixture(
            self.right, recorded_client=True
        )
        self.manifest = TRACE_MANIFEST

    def save_right(self, **invocation_changes):
        manifest = self.manifest.encode()
        (self.right / "manifest.toml").write_bytes(manifest)
        path = self.right / "invocation.json"
        invocation = json.loads(path.read_text())
        invocation.update(invocation_changes)
        invocation["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        invocation["trace_sha256"] = hashlib.sha256(
            (self.right / "schedule.jsonl").read_bytes()
        ).hexdigest()
        path.write_text(json.dumps(invocation))
        export(self.right, self.ordinary, self.raw, self.summary)

    def compare_cli(self):
        return subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("endpoint.py")),
                "compare",
                self.left,
                self.right,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_matches_offer_but_preserves_distinct_outcomes_and_ignores_cached_reports(
        self,
    ):
        self.manifest = (
            self.manifest.replace('engine = "fixture"', 'engine = "other"')
            .replace('engine_version = "1"', 'engine_version = "2"')
            .replace('engine_commit = "fixture"', 'engine_commit = "other"')
            .replace('command = "fixture"', 'command = "other --args"')
            .replace('id = "fixture"', 'id = "alias"')
            .replace(":18000", ":19000")
        )
        cfg = self.summary["input_config"]
        cfg["models"]["items"][0]["name"] = "alias"
        cfg["endpoint"]["urls"] = ["http://127.0.0.1:19000"]
        for request in self.raw:
            request["payload"]["model"] = "alias"
        self.ordinary[1].update(error={"message": "overload"}, metrics={})
        self.raw[1].update(status=429, responses=[])
        s = self.summary
        s["request_count"]["avg"] = 1
        s["error_request_count"] = {"unit": "requests", "avg": 1}
        for field in (
            "total_usage_prompt_tokens",
            "total_usage_completion_tokens",
            "total_usage_total_tokens",
            "total_osl",
            "request_throughput",
            "output_token_throughput",
        ):
            s[field]["avg"] /= 2
        self.save_right()
        cached = self.right / "validation.json"
        cached.write_text('{"protocol_valid": false}')
        result = self.compare_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["matched_offered_workload"])
        self.assertEqual(report["left"]["attempted_requests"], 2)
        self.assertEqual(report["right"]["attempted_requests"], 2)
        self.assertEqual(report["left"]["failed_requests"], 0)
        self.assertEqual(report["right"]["failed_requests"], 1)
        self.assertEqual(report["left"]["terminal_usage"]["verified_requests"], 2)
        self.assertEqual(report["right"]["terminal_usage"]["unverified_requests"], 1)
        self.assertEqual(cached.read_text(), '{"protocol_valid": false}')
        self.assertFalse((self.left / "validation.json").exists())

    def test_rejects_incomplete_native_evidence_despite_cached_valid_report(self):
        (self.right / "validation.json").write_text('{"protocol_valid": true}')
        self.raw.pop()
        self.ordinary.pop()
        self.save_right()
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("right", result.stderr)
        self.assertIn("expected 2 profiling records, got 1", result.stderr)

    def test_rejects_invalid_terminal_with_complete_trace_coverage(self):
        self.raw[1]["responses"].pop()
        self.save_right()
        report = validate(self.right)
        self.assertEqual(report["trace_cohort"]["matched_attempts"], 2)
        self.assertFalse(report["protocol_valid"])
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(
            "native exports did not pass validation: request 1", result.stderr
        )

    def test_rejects_synthetic_even_if_protocol_valid(self):
        synthetic = self.left.parent / "synthetic"
        export(synthetic, *fixture(synthetic))
        self.left = synthetic
        self.assertTrue(validate(synthetic)["protocol_valid"])
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("requires fixed_schedule", result.stderr)

    def test_rejects_different_recorded_client(self):
        self.save_right(platform="different client host")
        self.assertTrue(validate(self.right)["protocol_valid"])
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("client platform differs", result.stderr)

    def test_rejects_separately_valid_different_offers(self):
        original = copy.deepcopy(self.summary)
        for old, new, key, change in (
            (
                'artifact_sha256 = "' + "0" * 64,
                'artifact_sha256 = "' + "1" * 64,
                "model.artifact_sha256",
                lambda _: None,
            ),
            (
                'tokenizer_revision = "fixture"',
                'tokenizer_revision = "other"',
                "model.tokenizer_revision",
                lambda c: c["tokenizer"].update(revision="other"),
            ),
            ('dtype = "none"', 'dtype = "bf16"', "model.dtype", lambda _: None),
            ('driver = "none"', 'driver = "other"', "hardware.driver", lambda _: None),
            (
                'quality_scope = "host protocol only"',
                'quality_scope = "other"',
                "run.quality_scope",
                lambda _: None,
            ),
            (
                "gpu_telemetry = false",
                "gpu_telemetry = true",
                "run.gpu_telemetry",
                lambda c: c["gpu_telemetry"].update(enabled=True),
            ),
            (
                "max_concurrency = 1",
                "max_concurrency = 2",
                "workload.max_concurrency",
                lambda c: c["phases"][0].update(concurrency=2),
            ),
            (
                "request_timeout_seconds = 10",
                "request_timeout_seconds = 12",
                "workload.request_timeout_seconds",
                lambda c: c["endpoint"].update(timeout=12),
            ),
        ):
            with self.subTest(field=key):
                self.manifest = TRACE_MANIFEST.replace(old, new)
                self.summary = copy.deepcopy(original)
                change(self.summary["input_config"])
                self.save_right()
                self.assertTrue(validate(self.right)["protocol_valid"])
                result = self.compare_cli()
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(key, result.stderr)

    def test_rejects_different_cap(self):
        self.manifest = self.manifest.replace(
            "output_tokens_mean = 8", "output_tokens_mean = 9"
        )
        trace = self.right / "schedule.jsonl"
        trace.write_bytes(
            trace.read_bytes().replace(b'"output_length": 8', b'"output_length": 9')
        )
        for request in self.raw:
            request["payload"]["max_tokens"] = 9
        self.save_right()
        self.assertTrue(validate(self.right)["protocol_valid"])
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("workload.output_tokens_mean differs", result.stderr)

    def test_rejects_different_slo(self):
        self.manifest += "\n[slo]\nttft_ms = 100\n"
        self.summary["input_config"]["slos"] = {"time_to_first_token": 100}
        self.summary.update(
            good_request_count={"avg": 2, "unit": "requests"},
            good_request_fraction={"avg": 1.0, "unit": "ratio"},
            goodput={"avg": 0.5, "unit": "requests/sec"},
        )
        for request in self.ordinary:
            request["metrics"]["good_request_count"] = {"value": 1, "unit": "requests"}
        self.save_right()
        self.assertTrue(validate(self.right)["protocol_valid"])
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("slo.ttft_ms differs", result.stderr)

    def test_rejects_different_trace_snapshot_even_with_identical_parsed_rows(self):
        trace = self.right / "schedule.jsonl"
        trace.write_bytes(trace.read_bytes().replace(b'": ', b'":'))
        self.save_right()
        self.assertTrue(validate(self.right)["protocol_valid"])
        result = self.compare_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("trace bytes differ", result.stderr)


if __name__ == "__main__":
    unittest.main()
