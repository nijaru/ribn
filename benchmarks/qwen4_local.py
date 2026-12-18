"""Run serial local Qwen4 completion and interruption checks on an idle CUDA GPU."""

import json
import os
import select
import signal
import subprocess
import sys

from qwen4_http import EXPECTED, PROMPT


def main(binary):
    command = [
        binary,
        "generate",
        os.environ["RIBN_QWEN4_SHARD"],
        "--ple-shard",
        os.environ["RIBN_PLE_SHARD"],
        "--prompt",
        PROMPT,
        "--max-tokens",
    ]
    record = json.loads(
        subprocess.check_output([*command, "10", "--json"], timeout=120)
    )
    assert record == {
        "text": EXPECTED,
        "token_ids": [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561],
        "finish_reason": "Length",
        "prompt_tokens": 5,
        "completion_tokens": 10,
    }, record
    print("PASS: greedy text, IDs, length and usage")
    with subprocess.Popen(
        [*command, "128"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as child:
        try:
            if not select.select([child.stdout], [], [], 120)[0]:
                raise TimeoutError("no first token from local generation")
            assert child.stdout.read(6) == b" Paris"
            child.send_signal(signal.SIGINT)
            _, stderr = child.communicate(timeout=30)
            assert child.returncode == 1 and b"interrupted" in stderr, stderr
        finally:
            if child.poll() is None:
                child.kill()
    print("PASS: interrupt after first streamed token")


if __name__ == "__main__":
    main(sys.argv[1])
