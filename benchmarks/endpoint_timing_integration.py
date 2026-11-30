"""Run from the ignored Rust HTTP test against its CPU-only Ribn server."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from aiperf_results import records
from endpoint_integration import AIPERF, ROOT, fixture_tokenizer
from test_endpoint_trace import TRACE_MANIFEST


def fixed_schedule(base_url, directory, schedule, concurrency):
    directory.mkdir(parents=True)
    tokenizer, _ = fixture_tokenizer(directory)
    manifest = directory / "manifest.toml"
    manifest.write_text(
        TRACE_MANIFEST.replace("[model]", "capture_server_timing = true\n[model]")
        .replace('id = "fixture"', 'id = "ribn"')
        .replace('tokenizer = "fixture"', f"tokenizer = {json.dumps(str(tokenizer))}")
        .replace('"http://127.0.0.1:18000"', json.dumps(base_url))
        .replace("output_tokens_mean = 8", "output_tokens_mean = 3")
        .replace("request_count = 2", f"request_count = {len(schedule)}")
        .replace("max_concurrency = 1", f"max_concurrency = {concurrency}")
    )
    rows = [
        {
            "session_id": key,
            "timestamp": timestamp,
            "text_input": prompt,
            "output_length": 3,
        }
        for key, timestamp, prompt in schedule
    ]
    (directory / "schedule.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    command = [sys.executable, str(ROOT / "endpoint.py")]
    run = directory / "run"
    with (
        tempfile.TemporaryDirectory(prefix="ribn-at.", dir="/tmp") as ipc,
        (directory / "run.log").open("w") as log,
    ):
        subprocess.run(
            [
                *command,
                "run",
                manifest,
                "--output",
                run,
                "--aiperf",
                AIPERF,
                "--aiperf-ipc-path",
                ipc,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=100,
            check=True,
        )
    original = json.loads((run / "validation.json").read_text())
    with (directory / "revalidated.json").open("w") as log:
        subprocess.run([*command, "validate", run], stdout=log, timeout=15, check=True)
    audited = json.loads((directory / "revalidated.json").read_text())
    assert audited == original and audited["protocol_valid"]
    assert audited["trace_cohort"]["matched_attempts"] == len(schedule)
    return audited, records(run / audited["server_timing"]["source"])


def capture(base_url, directory):
    audited, raw = fixed_schedule(
        base_url, directory, (("a", 0, "a"), ("aa", 0, "aa"), ("eos", 20, "e")), 2
    )
    assert (
        audited["attempted_requests"]
        == audited["terminal_usage"]["verified_requests"]
        == 3
    )
    assert (
        audited["failed_requests"] == 1
    )  # Pinned AIPerf classifies hidden EOS as no content.
    receipt = audited["server_timing"]
    assert receipt["verified_requests"] == 2 and receipt["unverified_requests"] == 1
    assert {
        raw[key]["metadata"]["conversation_id"] for key in receipt["by_request"]
    } == {"a", "aa"}
    for key, marks in receipt["by_request"].items():
        first_content = next(
            event
            for response in raw[key]["responses"]
            for packet in response["packets"]
            if packet.get("name") == "data" and packet["value"] != "[DONE]"
            for event in [json.loads(packet["value"])]
            if event.get("choices") and event["choices"][0].get("text")
        )
        assert marks == {
            "response_id": first_content["id"],
            **first_content["ribn_timing"],
        }
    print(f"Verified Ribn timing receipts for the two visible streams: {directory}")


def overload(base_url, directory):
    schedule = [(f"burst-{i}", 0, "a" * (i + 1)) for i in range(4)]
    audited, raw = fixed_schedule(base_url, directory, schedule, 4)
    assert audited["attempted_requests"] == 4
    assert audited["successful_requests"] == 1 and audited["failed_requests"] == 3
    terminal, timing = audited["terminal_usage"], audited["server_timing"]
    assert terminal["verified_requests"] == timing["verified_requests"] == 1
    assert terminal["unverified_requests"] == timing["unverified_requests"] == 3
    (accepted,) = timing["by_request"]
    denied = {r["request_id"]: r["error"] for r in audited["failures"]}
    assert raw.keys() == {accepted} | denied.keys() and accepted not in denied
    assert raw[accepted]["status"] == 200
    for key, error in denied.items():
        request = raw[key]
        assert request["status"] == error["code"] == 503
        assert request["error"] == error and not request["responses"]
        assert request["metadata"]["was_cancelled"] is False
        assert json.loads(error["message"])["error"]["code"] == "unavailable"
    assert terminal["prompt_tokens"] == len(raw[accepted]["payload"]["prompt"])
    assert terminal["completion_tokens"] == 3
    print(f"Verified one completed stream and three HTTP 503 attempts: {directory}")


if __name__ == "__main__":
    {"timing": capture, "overload": overload}[sys.argv[1]](
        sys.argv[2], Path(sys.argv[3])
    )
