"""Exercise the standalone component screen without CUDA or model downloads."""

import csv
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(executable, *args, message=None):
    call = subprocess.run(
        [executable, *map(str, args)], capture_output=True, text=True, check=False
    )
    if message is not None:
        assert call.returncode == 1 and message in call.stderr, call
        return None
    assert call.returncode == 0, call
    return {
        row['path']: row
        for row in csv.DictReader(
            line for line in call.stdout.splitlines() if not line.startswith('#')
        )
    }


def synthetic(executable):
    for layout in ('q4_K', 'q5_K', 'q8_0', 'iq4_xs'):
        result = run(executable, 'CPU', 24, 4, '--synthetic', layout, 256, 41)
        assert set(result) == {'compact-tiled8', 'compact-wide', 'dense-f16-wide'}
        for path, entry in result.items():
            timings = [float(entry[key]) for key in ('min_us', 'median_us', 'p95_us')]
            assert 0 < timings[0] <= timings[1] <= timings[2] < math.inf, entry
            # Smoke bounds for the generated well-conditioned fixture only. Real
            # Qwen shape and full-model numerical gates are independent.
            worst = float(entry['worst_row_sampled_relative_l2'])
            assert 0 <= worst < (0.002 if path == 'dense-f16-wide' else 0.03), entry
    run(executable, 'CPU', 256, 2, '--synthetic', 'q8_0', 32, 11)
    run(executable, 'CPU', 31, 2, '--synthetic', 'q8_0', 32, 11, message='multiple of eight')


def file_fixture(executable, path):
    model = path / 'fixture.gguf'
    activation = path / 'input.f32'
    control = path / 'control.f32'
    name = b'blk.0.ffn_down.weight'
    k, n, m = 32, 3, 16
    codes = [[(i * (col + 1) + 3 * col) % 19 - 9 for i in range(k)] for col in range(n)]
    # One Q8_0 block per output column. A nonzero tensor offset exercises the
    # file-backed loader independently of the encoder used in synthetic mode.
    data = b''.join(struct.pack('<e32b', 0.5, *row) for row in codes)
    def tensor(label, columns, offset):
        return struct.pack('<Q', len(label)) + label + struct.pack('<IQQIQ', 2, k, columns, 8, offset)

    header = (
        struct.pack('<4sIQQ', b'GGUF', 3, 2, 0)
        + tensor(b'padding.weight', 1, 0)
        + tensor(name, n, 64)
    )
    model.write_bytes(header + b'\x00' * (-len(header) % 32) + data[:34].ljust(64, b'\0') + data)
    source = [[(i * (r + 1) + 5 * r) % 29 - 14 for i in range(k)] for r in range(m)]
    x = b''.join(struct.pack('<32f', *row) for row in source)
    y = b''.join(
        struct.pack('<f', sum(w * a for w, a in zip(col, row, strict=True)) * 0.5)
        for row in source
        for col in codes
    )
    activation.write_bytes(x)
    control.write_bytes(y)
    args = ('CPU', m, 3, model, name.decode(), activation, control)
    result = run(executable, *args)
    assert float(result['ribn-warp-tiled8']['sampled_relative_l2']) == 0.0, result
    assert float(result['dense-f16-wide']['sampled_relative_l2']) == 0.0, result
    control.write_bytes(y[:-4])
    run(executable, *args, message='Ribn control output byte count mismatch')
    control.write_bytes(y[:-4] + struct.pack('<f', math.nan))
    run(executable, *args, message='invalid projection output')
    activation.write_bytes(x + b'\0')
    run(executable, *args, message='activation file needs complete')
    activation.write_bytes(x[:-4 * k])
    run(executable, *args, message='activation file needs complete')


if __name__ == '__main__':
    synthetic(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix='ribn-projection-') as tmp:
        file_fixture(sys.argv[1], Path(tmp))
    print('prefill matmul CPU smoke passed')
