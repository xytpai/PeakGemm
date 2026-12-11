#!/usr/bin/env bash
# Compare the current interleave kernel with an immutable prior PR version.
# No source file in the worktree is modified. Requires the base commit locally.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${1:?usage: bash scripts/bench_interleave_revision.sh OUTPUT_DIR [BASE_COMMIT]}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$ROOT"
BASE=${2:-6358fd69a3f34356bd6b3d977e01115a3efd4816}
git show "$BASE:include/peak_gemm/kernel/hgemm_interleave_gfx950.hpp" > "$OUT/old.hpp"
git show "$BASE:include/peak_gemm/kernel/detail/hgemm_interleave_gfx950.inc" > "$OUT/old.inc"
python3 - "$ROOT" "$OUT" <<'PYCODE'
from pathlib import Path
import sys
root, out = map(Path, sys.argv[1:])
p = out / "old.hpp"
s = p.read_text().replace("namespace peak_gemm::kernel {", "namespace peak_gemm::kernel::previous_interleave {")
s = s.replace('"peak_gemm/kernel/detail/hgemm_interleave_gfx950.inc"', '"old.inc"')
p.write_text(s)
s = (root / "benchmarks/hgemm_interleave_gfx950.cpp").read_text()
s = s.replace('#include "peak_gemm/kernel/hgemm_interleave_gfx950.hpp"', '#include "peak_gemm/kernel/hgemm_interleave_gfx950.hpp"\n#include "old.hpp"')
s = s.replace('        H(hipGetLastError());', '        if (mode == 2) peak_gemm::kernel::previous_interleave::hgemm_interleave_gpu<T>(da, db, dc, N, N, K, stream);\n        H(hipGetLastError());', 1)
s = s.replace('{"hti", "interleave"}', '{"hti", "current_interleave", "previous_interleave"}')
for a, b in [("mode < 2", "mode < 3"), ("m < 2", "m < 3"), ("j < 2", "j < 3"), ("graphs[2]", "graphs[3]"), ("execs[2]", "execs[3]"), ("ts[2]", "ts[3]")]:
    s = s.replace(a, b)
s = s.replace("int m = (r & 1) ? 1 - j : j;", "int m = (r / 2 + ((r & 1) ? 2 - j : j)) % 3;")
(out / "bench.cpp").write_text(s)
PYCODE
HIPCC=${HIPCC:-hipcc}
FLAGS=(--offload-arch=gfx950 -DROCM_TARGET=950 -O3 -std=c++20 -I "$ROOT/include")
"$HIPCC" "${FLAGS[@]}" "$OUT/bench.cpp" -lrocblas -o "$OUT/events"
"$HIPCC" "${FLAGS[@]}" -DGRAPH_MODE "$OUT/bench.cpp" -lrocblas -o "$OUT/graph"
for r in 1 2; do
 "$OUT/events" 8192 -1 30 100 8192 | tee "$OUT/events_$r.csv"
 "$OUT/graph" 8192 -1 30 100 8192 | tee "$OUT/graph_$r.csv"
done
