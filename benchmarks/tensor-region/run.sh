#!/usr/bin/env bash
# Optional host experiment. No LLVM dependency in Cargo or the resulting binary.
set -euo pipefail
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
mlir-opt --version
rustc -Vv
# Expose the activation as a second result without changing either expression.
python3 - "$d/retain.mlir" <<'PY'
from pathlib import Path
import sys
source = Path('swiglu.mlir').read_text()
Path(sys.argv[1]).write_text(source.replace('@swiglu(', '@retain(%saved: memref<?xf32>, ').replace(
    '  return', '  bufferization.materialize_in_destination %a in restrict writable %saved : (tensor<?xf32>, memref<?xf32>) -> ()\n  return'))
PY
cp swiglu.mlir "$d/swiglu.mlir"
for name in swiglu retain; do
  for mode in direct fused; do
    flags=(--canonicalize)
    if [[ $mode == fused ]]; then flags+=(--linalg-fuse-elementwise-ops --canonicalize); fi
    mlir-opt "$d/$name.mlir" "${flags[@]}" --eliminate-empty-tensors \
      --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' \
      --canonicalize --convert-linalg-to-loops -o "$d/$name.loops"
    echo "$name $mode"
    grep -E 'scf.for|math.exp|memref.(alloc|copy|store)' "$d/$name.loops"
  done
  # Never time a plan with implicit allocations or copies.
  if grep -Eq 'memref\.(alloc|copy)' "$d/$name.loops"; then exit 1; fi
  mlir-opt "$d/$name.loops" --convert-scf-to-cf --convert-math-to-llvm \
    --finalize-memref-to-llvm --convert-to-llvm --reconcile-unrealized-casts |
    mlir-translate --mlir-to-llvmir > "$d/$name.ll"
  clang -O3 -mcpu=native -S "$d/$name.ll" -o "$d/$name.s"
  clang -c "$d/$name.s" -o "$d/$name.o"
done
rustc --edition=2024 -C opt-level=3 -C target-cpu=native --emit=asm,link \
  -C link-arg="$d/swiglu.o" -C link-arg="$d/retain.o" --out-dir "$d" compare.rs
if [[ ${SHOW_ASM:-0} == 1 ]]; then grep -E 'expf|^_*(fused|split|swiglu|retain):' "$d"/*.s; fi
"$d/compare"
