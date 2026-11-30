"""Check run/serve parity and clean shutdown with a real local model (Linux/macOS)."""

import argparse
import http.client
import json
import re
import subprocess
import time
from pathlib import Path

PROMPT = "Explain why a mutex protects shared mutable state."
MODEL = "ribn-smoke"
TOKEN_CAP = 4
WIRE_LIMIT = 1 << 20
LISTENING = re.compile(rb"^listening on http://127\.0\.0\.1:(\d+);", re.MULTILINE)


def chat_text(wire):
    """Audit Ribn's one-choice chat SSE framing, finish, and usage."""
    frames = wire.split(b"\n\n")
    if frames[-2:] != [b"data: [DONE]", b""] or len(frames) < 5:
        raise ValueError("SSE did not end with finish, usage and [DONE]")

    def chunk(frame):
        if not frame.startswith(b"data: "):
            raise ValueError("expected one SSE data frame")
        event = json.loads(frame[6:].decode("utf-8"))
        if event["object"] != "chat.completion.chunk" or event["model"] != MODEL:
            raise ValueError("unexpected chat chunk object or model")
        return event

    *choices, counts = [chunk(frame) for frame in frames[:-2]]
    usage = counts["usage"]
    if (
        counts["choices"] != []
        or not isinstance(usage, dict)
        or any(type(count) is not int for count in usage.values())
        or usage["prompt_tokens"] <= 0
        or usage["completion_tokens"] != TOKEN_CAP
        or usage["total_tokens"] != usage["prompt_tokens"] + TOKEN_CAP
    ):
        raise ValueError("incorrect usage for the fixed-length smoke")
    if choices[0]["choices"][0]["delta"].get("role") != "assistant":
        raise ValueError("chat stream did not start with the assistant role")
    content = []
    for index, event in enumerate(choices):
        (choice,) = event["choices"]
        expected_finish = "length" if index == len(choices) - 1 else None
        if choice["index"] != 0 or choice["finish_reason"] != expected_finish:
            raise ValueError("unexpected choice or finish reason")
        content.append(choice["delta"].get("content", ""))
    text = "".join(content).encode("utf-8")
    if not text.strip():
        raise ValueError("the chat stream produced no visible text")
    return text


def waiting_port(server, log, timeout):
    deadline = time.monotonic() + timeout
    port = None
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"ribn serve exited before ready ({server.returncode})")
        if port is None and (match := LISTENING.search(log.read_bytes())):
            port = int(match[1])
        if port is not None:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            try:
                connection.request("GET", "/ready")
                if connection.getresponse().status == 200:
                    return port
            except (OSError, http.client.HTTPException):
                pass
            finally:
                connection.close()
        time.sleep(0.1)
    raise TimeoutError("ribn serve did not become ready")


def check_model_discovery(port, timeout, evidence):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        body = response.read(WIRE_LIMIT + 1)
        evidence.write_bytes(body)
        if response.status != 200 or len(body) > WIRE_LIMIT:
            raise ValueError(
                f"expected a bounded HTTP 200 model list, got HTTP {response.status}"
            )
        result = json.loads(body)
        if result["object"] != "list" or [
            (entry["id"], entry["object"]) for entry in result["data"]
        ] != [(MODEL, "model")]:
            raise ValueError(
                "model discovery did not return the configured API model ID"
            )
    finally:
        connection.close()


def read_chat(port, prompt, timeout, evidence):
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": TOKEN_CAP,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        wire = response.read(WIRE_LIMIT + 1)
        evidence.write_bytes(wire)
        if (
            response.status != 200
            or response.headers.get_content_type() != "text/event-stream"
        ):
            raise ValueError(f"expected HTTP 200 SSE, got HTTP {response.status}")
        if len(wire) > WIRE_LIMIT:
            raise ValueError("chat response exceeded the smoke's byte limit")
        return chat_text(wire)
    finally:
        connection.close()


def smoke(
    binary,
    artifact,
    output,
    prompt,
    timeout,
    *,
    max_resident_bytes=None,
    kv_blocks=None,
):
    load_flags = []
    for flag, value in [
        ("--max-resident-bytes", max_resident_bytes),
        ("--kv-blocks", kv_blocks),
    ]:
        if value is not None:
            load_flags.extend([flag, str(value)])
    output.mkdir(parents=True, exist_ok=False)
    text_path = output / "run.stdout"
    with text_path.open("wb") as stdout, (output / "run.stderr").open("wb") as stderr:
        subprocess.run(
            [
                binary,
                "run",
                artifact,
                "--prompt",
                prompt,
                "--max-tokens",
                str(TOKEN_CAP),
                *load_flags,
            ],
            stdout=stdout,
            stderr=stderr,
            timeout=timeout,
            check=True,
        )
    log = output / "serve.stderr"
    with log.open("wb") as stderr:
        server = subprocess.Popen(
            [
                binary,
                "serve",
                artifact,
                "--bind",
                "127.0.0.1:0",
                "--model-name",
                MODEL,
                "--connection-deadline-secs",
                str(timeout),
                *load_flags,
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
        try:
            port = waiting_port(server, log, timeout)
            check_model_discovery(port, timeout, output / "models.json")
            streamed = read_chat(port, prompt, timeout, output / "serve.sse")
            if streamed != text_path.read_bytes():
                raise ValueError("ribn run stdout differs from the HTTP chat stream")
            if server.poll() is not None:
                raise RuntimeError("ribn serve exited before SIGTERM")
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                status = server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                raise
        if status != 0:
            raise RuntimeError(f"ribn serve exited with status {status} after SIGTERM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="release ribn executable")
    parser.add_argument(
        "artifact", type=Path, help="Qwen GGUF or Gemma package directory"
    )
    parser.add_argument(
        "output", type=Path, help="new directory for stdout, stderr and SSE"
    )
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument(
        "--kv-blocks", type=int, help="16-token pages on native Gemma Metal"
    )
    parser.add_argument(
        "--max-resident-bytes",
        type=int,
        help="requested-byte cap for native Gemma Metal",
    )
    parser.add_argument(
        "--timeout", type=int, default=180, help="seconds per load/request"
    )
    args = parser.parse_args()
    if args.timeout < 1 or not args.prompt.strip():
        parser.error("expected a positive timeout and nonempty prompt")
    try:
        smoke(
            args.binary.resolve(strict=True),
            args.artifact.resolve(strict=True),
            args.output,
            args.prompt,
            args.timeout,
            max_resident_bytes=args.max_resident_bytes,
            kv_blocks=args.kv_blocks,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        http.client.HTTPException,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, f"local CLI smoke failed: {error} (evidence: {args.output})\n")
    print(f"run and HTTP SSE matched ({TOKEN_CAP} tokens); SIGTERM exited zero")


if __name__ == "__main__":
    main()
