"""An opted-in timing capture must come from the first visible raw SSE frame."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from aiperf_results import validate
from endpoint_config import parse_manifest
from test_endpoint import MANIFEST, export, fixture

HEADER = "X-Ribn-Timing"
MARKS = {
    "body_ready_ns": 100,
    "enqueued_ns": 200,
    "admitted_ns": 300,
    "first_prefill_submit_ns": 350,
    "first_token_ns": 400,
    "first_sse_ns": 500,
}


class ServerTimingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.ordinary, self.raw, self.summary = fixture(self.directory)
        manifest = MANIFEST.replace("[model]", "capture_server_timing = true\n[model]")
        (self.directory / "manifest.toml").write_text(manifest)
        (self.directory / "invocation.json").write_text(
            json.dumps(
                {"manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest()}
            )
        )
        self.summary["input_config"]["endpoint"]["headers"] = {HEADER: "capture"}
        for i, row in enumerate(self.raw, 1):
            row["request_headers"] = {HEADER.lower(): "capture"}
            for idx in (0, 1):
                packet = row["responses"][idx]["packets"][0]
                event = json.loads(packet["value"])
                event["id"] = f"ribn-{i}"
                if idx == 0:
                    event["ribn_timing"] = MARKS
                packet["value"] = json.dumps(event)

    def validate(self):
        export(self.directory, self.ordinary, self.raw, self.summary)
        return validate(self.directory)

    def mutate(self, request, response, change):
        packet = self.raw[request]["responses"][response]["packets"][0]
        event = json.loads(packet["value"])
        change(event)
        packet["value"] = json.dumps(event)

    def test_verified_timelines_are_separate_from_client_clocks(self):
        report = self.validate()
        self.assertTrue(report["protocol_valid"])
        self.assertEqual(report["server_timing"]["verified_requests"], 2)
        self.assertEqual(report["server_timing"]["unverified_requests"], 0)
        self.assertEqual(
            report["server_timing"]["by_request"],
            {str(i): {"response_id": f"ribn-{i + 1}", **MARKS} for i in range(2)},
        )
        self.assertNotIn("server_timing", report["request_timing_ns"]["0"])
        self.assertEqual(report["request_timing_ns"]["0"]["first_content"], 100_000_000)

    def test_missing_malformed_misplaced_or_unbound_receipts_do_not_pass(self):
        original = deepcopy(self.raw)
        for label, change in (
            ("missing", lambda: self.mutate(0, 0, lambda e: e.pop("ribn_timing"))),
            (
                "missing submit mark",
                lambda: self.mutate(
                    0, 0, lambda e: e["ribn_timing"].pop("first_prefill_submit_ns")
                ),
            ),
            (
                "bad field",
                lambda: self.mutate(0, 0, lambda e: e["ribn_timing"].update(extra=0)),
            ),
            (
                "bool",
                lambda: self.mutate(
                    0, 0, lambda e: e["ribn_timing"].update(body_ready_ns=True)
                ),
            ),
            (
                "regression",
                lambda: self.mutate(
                    0, 0, lambda e: e["ribn_timing"].update(first_prefill_submit_ns=401)
                ),
            ),
            (
                "out of range",
                lambda: self.mutate(
                    0, 0, lambda e: e["ribn_timing"].update(first_sse_ns=1 << 64)
                ),
            ),
            (
                "on usage",
                lambda: self.mutate(0, 1, lambda e: e.update(ribn_timing=MARKS)),
            ),
            ("wrong id", lambda: self.mutate(0, 1, lambda e: e.update(id="ribn-22"))),
            (
                "duplicate id",
                lambda: [
                    self.mutate(1, i, lambda e: e.update(id="ribn-1")) for i in (0, 1)
                ],
            ),
            ("unrecorded request header", lambda: self.raw[0].pop("request_headers")),
        ):
            with self.subTest(label=label):
                self.raw = deepcopy(original)
                change()
                report = self.validate()
                self.assertFalse(report["protocol_valid"])
                self.assertEqual(len(report["invalid_requests"]), 1)
                self.assertEqual(report["server_timing"]["verified_requests"], 1)

    def test_failed_attempt_is_not_timing_evidence(self):
        self.ordinary[1].update(error={"message": "overload"}, metrics={})
        self.raw[1].update(status=429, responses=[])
        self.summary["request_count"]["avg"] = 1
        self.summary["error_request_count"] = {"unit": "requests", "avg": 1}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.summary[f"total_usage_{k}"]["avg"] //= 2
        report = self.validate()
        self.assertTrue(report["protocol_valid"])
        self.assertEqual(report["server_timing"]["verified_requests"], 1)
        self.assertEqual(report["server_timing"]["unverified_requests"], 1)

    def test_effective_header_must_match_manifest(self):
        self.summary["input_config"]["endpoint"].pop("headers")
        with self.assertRaisesRegex(ValueError, "effective endpoint differs"):
            self.validate()
        invalid = MANIFEST.replace("[model]", 'capture_server_timing = "yes"\n[model]')
        with self.assertRaisesRegex(
            ValueError, "capture_server_timing must be boolean"
        ):
            parse_manifest(invalid.encode())
