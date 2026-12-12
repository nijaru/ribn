# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf==0.19.0"]
# ///
"""Inventory the pinned Qwen4 UD-IQ4_XS pair without loading weights into a runner."""

import argparse
import hashlib
import json
import math
import re
import tempfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader
from qwen4_state import state_profile

REVISION = "400b9113d44de8dfb8541a690aebbeaf8f597d3b"
BASE = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REVISION}/UD-IQ4_XS"
# File bytes and LFS SHA-256, followed by aligned directory length and its SHA-256.
SHARDS = (
    (
        20516282464,
        "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
        11006560,
        "bf29c0ed4c61b48f292a4892e6a788cdc146279f247cbddab51aadf2714910eb",
    ),
    (
        11520258240,
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        192,
        "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad",
    ),
)


class Directory(GGUFReader):
    # gguf 0.19.0 normally maps payloads here. Use only the parsed tensor
    # directory and GGML block sizes, including for local verification.
    def _build_tensors(self, start_offs, fields):
        self.entries = []
        for field in fields:
            _, name, _, dims, dtype, offset = field.parts
            if bytes(name) == b"output.weight":
                self.output_rows = int(dims[1])
            kind = GGMLQuantizationType(int(dtype[0]))
            block, size = GGML_QUANT_SIZES[kind]
            if int(dims[0]) % block:
                raise ValueError(f"incomplete {kind.name} row")
            length = math.prod(dims.tolist()) // block * size
            self.entries.append(
                (start_offs + int(offset[0]), bytes(name).decode(), kind.name, length)
            )


def directory_bytes(index, local):
    size, digest, limit, header_hash = SHARDS[index]
    name = f"Qwen4-35B-A3B-UD-IQ4_XS-{index + 1:05}-of-00002.gguf"
    if local is None:
        request = urllib.request.Request(
            f"{BASE}/{name}", headers={"Range": f"bytes=0-{limit - 1}"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range")
                != f"bytes 0-{limit - 1}/{size}"
            ):
                raise ValueError(
                    f"{name}: expected a bounded range from the pinned file"
                )
            header = response.read(limit + 1)
    else:
        with (local / name).open("rb") as source:
            if source.seek(0, 2) != size:
                raise ValueError(f"{name}: unexpected file size")
            source.seek(0)
            header = source.read(limit)
            source.seek(0)
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"{name}: full SHA-256 mismatch")
    if hashlib.sha256(header).hexdigest() != header_hash:
        raise ValueError(f"{name}: directory SHA-256 mismatch")
    return header


def inventory(local, context):
    names = set()
    components = defaultdict(Counter)
    counts = Counter()
    shards = []
    with tempfile.TemporaryDirectory() as work:
        for index, (size, digest, limit, header_hash) in enumerate(SHARDS):
            path = Path(work) / str(index)
            path.write_bytes(directory_bytes(index, local))
            reader = Directory(path)
            fields = reader.fields
            if (
                reader.data_offset != limit
                or fields["split.no"].contents() != index
                or fields["split.count"].contents() != len(SHARDS)
            ):
                raise ValueError("unexpected GGUF split or directory length")
            if index == 0:
                metadata = {
                    k: v.contents()
                    for k, v in fields.items()
                    if k.startswith("qwen4exp.")
                    or k
                    in (
                        "general.architecture",
                        "tokenizer.ggml.pre",
                        "tokenizer.ggml.eos_token_id",
                        "tokenizer.ggml.add_bos_token",
                    )
                }
                profile = state_profile(metadata, reader.output_rows, context)
                expected = fields["split.tensors.count"].contents()
                main_layers = (
                    metadata["qwen4exp.block_count"]
                    - metadata["qwen4exp.nextn_predict_layers"]
                )
            if fields["split.tensors.count"].contents() != expected:
                raise ValueError("shards disagree on tensor count")
            end = limit
            for offset, name, kind, length in sorted(reader.entries):
                if name in names or offset != end or not length:
                    raise ValueError(
                        f"duplicate, empty or non-contiguous tensor: {name}"
                    )
                names.add(name)
                end += length
                counts[kind] += 1
                component = name
                if layer := re.fullmatch(r"blk\.(\d+)\.(.+)", name):
                    component = layer[2]
                    if int(layer[1]) >= main_layers:
                        component = "draft_block." + component
                components[component][kind] += length
            if end != size:
                raise ValueError(
                    "packed tensor bytes do not reconcile with pinned file size"
                )
            shards.append(
                {
                    "file_bytes": size,
                    "expected_sha256": digest,
                    "directory_sha256": header_hash,
                    "tensor_count": len(reader.entries),
                    "packed_bytes": end - limit,
                }
            )
            del reader, fields
    if len(names) != expected:
        raise ValueError("incomplete tensor set")
    return {
        "revision": REVISION,
        "full_hashes_verified": local is not None,
        "shards": shards,
        "metadata": metadata,
        "seppia_fp8_state_model": profile,
        "tensor_counts": counts,
        "packed_bytes_by_component": components,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--public-headers",
        action="store_true",
        help="fetch only pinned GGUF directories",
    )
    source.add_argument(
        "--local",
        type=Path,
        help="directory containing both shards; verify full SHA-256 offline",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=262144,
        help="context ceiling for the FP8 reference state model (default: 262144)",
    )
    args = parser.parse_args()
    try:
        result = inventory(args.local, args.context)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
