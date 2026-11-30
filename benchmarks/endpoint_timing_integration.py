"""Run from the ignored Rust HTTP test against its CPU-only Ribn server."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from aiperf_results import records
from endpoint_integration import AIPERF, ROOT, fixture_tokenizer
from test_endpoint_trace import TRACE_MANIFEST


def capture(base_url, directory):
    directory.mkdir(parents=True)
    tokenizer, _ = fixture_tokenizer(directory)
    manifest = directory / "manifest.toml"
    manifest.write_text(
        TRACE_MANIFEST.replace("[model]", "capture_server_timing = true\n[model]")
        .replace('id = "fixture"', 'id = "ribn"')
        .replace('tokenizer = "fixture"', f"tokenizer = {json.dumps(str(tokenizer))}")
        .replace('"http://127.0.0.1:18000"', json.dumps(base_url))
        .replace("output_tokens_mean = 8", "output_tokens_mean = 3")
        .replace("request_count = 2", "request_count = 3")
        .replace("max_concurrency = 1", "max_concurrency = 2")
    )
    rows = [
        {
            "session_id": key,
            "timestamp": timestamp,
            "text_input": prompt,
            "output_length": 3,
        }
        for key, timestamp, prompt in (("a", 0, "a"), ("aa", 0, "aa"), ("eos", 20, "e"))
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
    raw = records(run / receipt["source"])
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


if __name__ == "__main__":
    capture(sys.argv[1], Path(sys.argv[2]))
