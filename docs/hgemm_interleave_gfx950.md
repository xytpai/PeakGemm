# Phase-free, three-way interleaved HGEMM on gfx950 (opt-in)

`hgemm_interleave_gpu` is a fixed full-tile NT FP16/BF16 path. This revision
replaces the earlier 4x2-wave experiment with a **2x2 Wave64** schedule that
interleaves MFMA, LDS reads and asynchronous buffer-to-LDS loads. It remains
**phase-free**: all waves follow the same `00 -> 01 -> 10 -> 11` traversal
and ordinary barrier generations. Existing HTI/default dispatch are unchanged.

```cpp
#include "peak_gemm/kernel/hgemm_interleave_gfx950.hpp"
// A contiguous [M,K], B contiguous [N,K], C contiguous [M,N].
peak_gemm::kernel::hgemm_interleave_gpu(a, b, c, M, N, K, stream);
```

## Contract

- gfx950; FP16 or BF16 input/output; FP32 accumulation; `C=A*B^T`.
- Fixed block256x256x64, two LDS slots,2x2 waves /256 threads.
- Positive M,N divisible by256; K>=128 and divisible by128.
- Device pointers on the selected device,16-byte aligned and sufficiently
  allocated. Output must not overlap either input; read-only A/B may alias.
- Host checks: shape, null/alignment, flattened uint32 byte range, pointer-range
  overflow and output/input overlap. Allocation sizes/architecture are caller
  preconditions, not queried on every invocation.
- No bias, alpha/beta, split-K, tails, arbitrary strides or external preshuffle.
- Stream-aware, Graph-capturable; no external workspace/semaphore/host allocation.
- Explicitly opt-in. Benchmark/test entry points reject or skip non-gfx950.

## Wave-local geometry

Each wave owns a contiguous128x128 output rectangle, split into four adjacent
64x64 quadrants. With `wm=wave/2`, `wn=wave%2`, `hm,hn in{0,1}`:

```text
quadrant_origin_m = wm*128 + hm*64
quadrant_origin_n = wn*128 + hn*64

All waves: C00 -> C01 -> C10 -> C11
```

A quadrant executes32 MFMA16x16x32 instructions for BK64. Each half-operand
takes8 ds_read_b128 instructions/wave. Each cooperative global-to-LDS half-tile
takes4 buffer_load_dwordx4 ... lds instructions/wave. FP32 accumulators stay
in256 AGPR per lane across the full K loop.

No parity selector or alternate-direction schedule is present. There is no
conditional initial/terminal barrier, cohort counter, wave-group phase offset,
or different barrier generation for different waves. This does **not** mean
barrier-free: cooperative LDS production/consumption still needs ordinary sync.

## Schedule and data lifetime ledger

Notation Axy/Bxy: x is the physical K slot (0 or1), y is the operand half.
Each loop processes two BK64 tiles. Next means the same slot's next reuse
(two logical K tiles later), not an extra computed tile or a third LDS slot.

Prologue issues slot0 B0/A0/B1/A1, then slot1 B0/A0/B1:28 VMEM instructions/wave.
`vmcnt(4)+barrier` also completes slot1 B0/A0. Slot1 A1 is deliberately issued
as **This A11** immediately before the first C00 computation.

Within each quadrant, independent LDS reads are paired one-by-one with the
first MFMA instructions; remaining MFMA continue without further LDS reads.
Global-to-LDS instructions are also inserted into the compute window. The table
uses1-based MFMA positions; all waves reach the same barriers.

| Compute / first tile | LDS prefetch | Async global-to-LDS |
| --- | --- | --- |
| Before C00 | Seed B00/A00 fragments | This A11 |
| C00 | B01 after MFMA1..8 | After MFMA16: `vmcnt(8) lgkmcnt(0)` + reader barrier; Next B00 after MFMA17/19/21/23 |
| C01 | A01 after MFMA1..8 | Next A00 after MFMA9/11/13/15 |
| C10 | A10 after MFMA1..8 | Next B01 after MFMA9/11/13/15; after MFMA32: `vmcnt(12) lgkmcnt(0)` + barrier |
| C11 | B10 after MFMA1..8 | Next A01 after MFMA1/3/5/7 |

| Compute / second tile | LDS prefetch | Async global-to-LDS |
| --- | --- | --- |
| C00 | B11 after MFMA1..8 | After MFMA16: `lgkmcnt(0)` + reader barrier; Next B10 after MFMA17/19/21/23 |
| C01 | A11 after MFMA1..8 | Next A10 after MFMA9/11/13/15 |
| C10 | None | Next B11 after MFMA9/11/13/15; after MFMA32: `vmcnt(12) lgkmcnt(0)` + barrier |
| C11 | Next pair B00/A00 after MFMA1..16 | None |

Registers for A00 are dead after C01, so A10 may reuse them during C10.
B00 is dead after C10, so B10 may reuse those registers during C11.
Prefetching across the pair boundary is software pipelining, not unrolling more
than two tiles. The final pair has an explicit drain with no unused j+2 refills;
it still issues the valid deferred This A11. Its C10 waits use vmcnt(0).

### Important wait-retiming invariant

The earlier2x2 version waited for next-pair A10 too early, at the second C10's
`vmcnt(4)`. This revision changes only that threshold to **vmcnt(12)** and adds
**vmcnt(8)** to the following pair's first C00 **existing** reader barrier:

1. At the end of a pair, vmcnt(12) completes the next pair's slot0, allowing the
   newer slot1 B0/A0/B1 requests to remain in flight.
2. That pair's C11 can safely prefetch the next slot0 B00/A00.
3. The next pair issues This A11 (4 requests). Its C00 barrier first waits
   vmcnt(8), completing slot1 B0/A0 while the newer B1/A1 can remain in flight.
4. The subsequent C10 may safely prefetch A10. All producer waves have joined
   the same ordinary barrier; this is not a wave-group phase arrangement.

The barrier count/placement and all MFMA/LDS/DMA instructions are unchanged by
this retiming. Do not relax one threshold without the other completion check.
Source-level single-variable evidence is in `triple_2x2/retime-audit.json`.
Final wave-local waits retire outstanding operations, then C is converted and
stored directly to global memory. There is no C-LDS epilogue shuffle.

## Source / generator

- `include/peak_gemm/kernel/hgemm_interleave_gfx950.hpp`: fixed geometry,
  addresses, prologue, direct stores, checked stream-aware launcher.
- `detail/hgemm_interleave_gfx950.inc`: generated single asm region with explicit
  accumulator/fragment constraints; shared FP16/BF16 opcode selection.
- `scripts/generate_hgemm_interleave_gfx950.py`: fixed readable schedule,
  steady/drain instruction assertions. No phase or tuning switch.

```bash
python scripts/generate_hgemm_interleave_gfx950.py
python scripts/generate_hgemm_interleave_gfx950.py --check
```

The integrated generator was checked against all760 symbolic instructions and
all158 operand constraints of the independently validated tuned candidate.
Per wave/K128:256 MFMA,64 LDS reads,32 DMA instructions,4 ordinary barriers.
The number of scalar branches is limited to loop/drain control, never wave grouping.

The local quadrant method is informed by
[AITER's MI455/gfx1250 interleave](https://github.com/ROCm/aiter/blob/e279372e3fbc85aec5c56224e53faf5168d0bb5e/aiter/ops/flydsl/kernels/gemm_a16w16_tdm_gfx1250.py).
This is an architecture-specific Wave64 MFMA/buffer-to-LDS adaptation, not TDM
execution on gfx950 and not a claim that MI455 default tiles are globally optimal.

## Reproduce tests and benchmarks

```bash
BACKEND=rocm bash build_single.sh tests/gemm/test_hgemm_interleave_gfx950.cpp
HIP_VISIBLE_DEVICES=0 ./a.out

BACKEND=rocm bash build_single.sh benchmarks/hgemm_interleave_gfx950.cpp -lrocblas
HIP_VISIBLE_DEVICES=0 ./a.out 8192 -1 30 100 8192

BACKEND=rocm bash build_single.sh benchmarks/hgemm_interleave_gfx950.cpp -lrocblas -DGRAPH_MODE
HIP_VISIBLE_DEVICES=0 ./a.out 8192 -1 30 100 8192
```

Benchmark arguments: K, dtype(-1 both,0 FP16,1 BF16), rounds,
iterations/sample, square output dimension N(M=N). Full rocBLAS correctness
runs before timing; every sample and summary is printed.

The ordinary test does not link rocBLAS: independent naive FP32 GPU reference,
CPU double-dot samples, exact binary-scale and dense-random probes,
invalid-argument checks, offset pointers, input preservation/output guards,
non-default stream and repeated Graph execution. Added K640/768/1152 cases
exercise further pair/drain transitions. A non-HIP host build cleanly skips.

Integrated-API extended validation: **108 eager +108 Graph checks passed**,
including full8192 cubed, long K16384, rectangles and exact/random inputs.
The preceding frozen experiment additionally ran a smaller overlapping matrix,
for360 checks total. Accuracy thresholds were not loosened; exact probes require
equality. Full8192 cubed benchmark outputs are equal to rocBLAS for tested inputs.
Sentinel checks are not a memory-sanitizer proof.

## Resources and performance

ROCm7.2.4 / HIP7.2 / AMD clang22; `-O3 --offload-arch=gfx950 -std=c++20`.
Tested device gfx950:sramecc+:xnack-,256CU,160KiB LDS/CU. Driver product name
`AMD Radeon Graphics`; retail SKU not independently confirmed.
HIP logical0 PCI0000:75:00.0 maps to rocm-smi card3.

| Path | VGPR | AGPR | Combined allocation | LDS | Scratch / spills |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged HTI |128|128|256|128KiB|0 /0|
| Tuned interleave |151|256|408|128KiB|0 /0|

Both are limited to one workgroup/CU by LDS. HTI uses8 waves/WG, candidate4;
occupancy annotations are2 and1 respectively. Do not compare aggregate
wave-cycle PMC counts between them as wall-clock ratios.

### Integrated PR implementation:8192 cubed

600 warmups/path,30 rounds x100 calls, AB/BA alternation, same inputs/output
addresses, dense random seed2231, hot reused buffers, FP32 accumulation,
no bias/split-K. Graph captures100 calls with8 additional warmup replays.
No profiler, clock lock or power-limit change. All samples retained.
Allocation, compilation, reference and initialization excluded.
These are device timings, not cold-cache or host end-to-end measurements.

| Mode/run | dtype | HTI ms | Interleave ms | Interleave TFLOPS | Throughput gain |
| --- | --- | ---: | ---: | ---: | ---: |
| events_1 | FP16 | 0.744921 | 0.722860 | 1521.1 | +3.05% |
| events_1 | BF16 | 0.699439 | 0.680392 | 1616.0 | +2.80% |
| events_2 | FP16 | 0.750612 | 0.729590 | 1507.0 | +2.88% |
| events_2 | BF16 | 0.709092 | 0.695291 | 1581.4 | +1.98% |
| graph_1 | FP16 | 0.748872 | 0.729967 | 1506.2 | +2.59% |
| graph_1 | BF16 | 0.709492 | 0.694707 | 1582.7 | +2.13% |
| graph_2 | FP16 | 0.751247 | 0.729813 | 1506.6 | +2.94% |
| graph_2 | BF16 | 0.709341 | 0.695729 | 1580.4 | +1.96% |

Raw results and environment: [triple_2x2 data](data/hgemm_interleave_gfx950/triple_2x2).
The preceding frozen candidate also beat HTI in three independent Events and three
Graph runs: FP16 throughput +2.45–2.84%, BF16 +1.82–3.06%. This validates the
target workload on this device, **not all shapes, devices or numerical inputs**.
Absolute times vary with the unlocked frequency/power state; use within-run ratios.

A wait-only causal ablation (same geometry, address/compute/DMA/barrier stream):
FP16 before-retime0.758263ms ->0.727795ms; BF16 0.710749ms ->0.681958ms,
about4% latency reduction. See retained raw data and wait-only diff.
No instruction-level ATT stall attribution is claimed.

### Other K values and limitations

The frozen candidate's same-M=N=8192 regression,14 rounds x80 calls:

| K | FP16 latency change vs HTI | BF16 latency change vs HTI |
| --- | ---: | ---: |
|128|-11.06%|-10.96%|
|1024|-7.06%|-5.99%|
|4096|-3.93%|-3.55%|
|16384|-2.35%|+0.10%|

K16384 BF16 is approximately tied, not a win. Current path remains opt-in.
No special-value/denormal sweep, tail/stride support or sanitizer proof is claimed.
Historical initial-parity and4x2-uniform performance/limitations remain in the
data directories and Git history; do not label those as measurements of this revision.

For an optional current-vs-prior-revision comparison:

```bash
HIP_VISIBLE_DEVICES=0 bash scripts/bench_interleave_revision.sh /tmp/interleave-ab
# Optional second argument: a prior commit (default6358fd6).
```

The script snapshots old source into its output directory; it does not modify
the worktree. The standard benchmark above is the simpler current/HTI A/B.
