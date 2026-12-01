import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from endpoint_overload import capture, classify

MODEL = "fixture"
MANIFEST = {"model": {"id": MODEL}, "workload": {"output_tokens_mean": 8}}
PAYLOAD = {
    "model": MODEL,
    "prompt": "fixture",
    "temperature": 0,
    "max_tokens": 8,
    "stream": True,
    "stream_options": {"include_usage": True},
}
EXPECTED = {
    "text": "yes",
    "finish": "stop",
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}


def event(text, finish=None, usage=None):
    value = {
        "object": "text_completion",
        "choices": [{"index": 0, "text": text, "finish_reason": finish}],
        "usage": usage,
    }
    return f"data: {json.dumps(value)}\n\n".encode()


def terminal():
    return event("", "stop", EXPECTED["usage"]) + b"data: [DONE]\n\n"


class Overload(unittest.TestCase):
    def run_wire(self, status, body, *, cancel=False, content_type="text/event-stream"):
        observed = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                if cancel:
                    self.connection.settimeout(3)
                    try:
                        observed.append(self.rfile.read(1))
                    except TimeoutError:
                        observed.append(None)

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            server.timeout = 3
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            try:
                raw = capture(
                    server.server_port, "case", PAYLOAD, disconnect=cancel, timeout=3
                )
            finally:
                thread.join(6)
        if cancel:
            self.assertEqual(observed, [b""], raw)
        return raw

    def test_verified_completion_and_content_gap(self):
        raw = self.run_wire(200, event("y") + event("es") + terminal())
        result = classify(raw, MANIFEST, EXPECTED)
        self.assertEqual(result["outcome"], "complete")
        self.assertEqual(len(result["inter_content_ns"]), 1)
        self.assertTrue(result["matches_reference"])
        self.assertEqual(result["signature"], EXPECTED)
        different = classify(raw, MANIFEST, EXPECTED | {"text": "no"})
        self.assertEqual(different["outcome"], "complete")
        self.assertFalse(different["matches_reference"])

    def test_structured_503_is_not_a_transport_failure(self):
        raw = self.run_wire(
            503, b'{"error":{"message":"at capacity"}}', content_type="application/json"
        )
        self.assertEqual(classify(raw, MANIFEST, EXPECTED)["outcome"], "rejected")
        broken = {**raw, "error": "RemoteDisconnected"}
        self.assertEqual(classify(broken, MANIFEST, EXPECTED)["outcome"], "failed")

    def test_planned_cancellation_closes_socket_after_first_content(self):
        raw = self.run_wire(200, event("") + event("y"), cancel=True)
        result = classify(raw, MANIFEST, EXPECTED, disconnect=True)
        self.assertEqual(result["outcome"], "abandoned")
        self.assertGreaterEqual(result["disconnect_ns"], result["first_content_ns"])
        with self.assertRaisesRegex(ValueError, "missing EOF"):
            classify(raw, MANIFEST, EXPECTED)
        with self.assertRaisesRegex(ValueError, "differs from reference"):
            classify(raw, MANIFEST, EXPECTED | {"text": "no"}, disconnect=True)

    def test_unexpected_eof_is_not_a_cancellation_or_completion(self):
        raw = self.run_wire(200, event("y"))
        with self.assertRaisesRegex(ValueError, "missing planned disconnect"):
            classify(raw, MANIFEST, EXPECTED, disconnect=True)
        with self.assertRaisesRegex(ValueError, "missing \\[DONE\\]"):
            classify(raw, MANIFEST, EXPECTED)

    def test_content_after_terminal_cannot_count_as_a_success(self):
        raw = self.run_wire(200, event("yes") + terminal() + event("more"))
        with self.assertRaisesRegex(ValueError, "data after"):
            classify(raw, MANIFEST, EXPECTED)
