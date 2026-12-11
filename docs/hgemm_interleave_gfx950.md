# Phase-free interleaved HGEMM on gfx950 (opt-in)

`hgemm_interleave_gpu` is an alternative **full-tile NT** FP16/BF16 path.
It does **not** replace the existing HTI or change any dispatch. The purpose
is a wave-local interleave without HTI's cross-wave phase staggering, not a
claim of a universal or consistently faster GEMM.

```cpp
#include "peak_gemm/kernel/hgemm_interleave_gfx950.hpp"

// A contiguous [M,K], B contiguous [N,K], C contiguous [M,N].
peak_gemm::kernel::hgemm_interleave_gpu(a, b, c, M, N, K, stream);
```

## Contract

- gfx950, Wave64; FP16 or BF16 input/output; FP32 accumulation; `C=A*B^T`.
- Fixed block `256x256x64`, two LDS slots, `4x2` waves / 512 threads.
- Positive `M,N` divisible by 256; `K>=128` divisible by 128.
- Device pointers on the selected device, 16-byte aligned, sufficient allocation.
  Output may not overlap either input; read-only A and B may alias.
- Flattened A/B/C byte offsets must fit uint32. The launcher checks shapes,
  null/alignment, index/address overflow and output/input overlap **before launch**.
  It does not query allocation sizes or the device on every call.
- No bias, alpha/beta, split-K, tails, arbitrary strides or external preshuffle.
- Stream-aware and Graph-capturable; no workspace/semaphore/host allocation.
- Explicitly opt-in. The architecture must match the compiled gfx950 code.

## Geometry and schedule

Each wave owns a contiguous **64x128** logical output rectangle, divided into
four adjacent 32x64 quadrants. For `wm=wave/2`, `wn=wave%2`, `hm,hn in {0,1}`:

```text
quadrant_origin_m = wm*64  + hm*32
quadrant_origin_n = wn*128 + hn*64
```

**All waves traverse `00 -> 01 -> 11 -> 10`.** There is one steady-state
instruction path and one drain, with no even/odd selector or alternate traversal.
There is no conditional initial/terminal barrier, cohort counter or phase offset.

An ablation of the preceding PR version (`8b5b114`) did not establish a material
benefit from opposite traversal directions on adjacent waves. The simpler uniform
direction therefore replaces the duplicated parity paths. This removes direction
selection and code duplication, **not the interleaving within each wave**.

A single inline-asm region keeps FP32 accumulators in AGPR and explicitly
interleaves MFMA with 128-bit LDS reads. The operands retained through the last
quadrant rotate into physical registers released by the preceding quadrant,
allowing next-slot prefetch without another full set of fragment registers.
K128 is statically unrolled; the last two BK64 tiles have a separate drain.

### Data lifetime / synchronization ledger

The prologue uses the existing `raw_buffer_load_lds` primitive to cooperatively
populate two packed slots, issuing 16 VMEM instructions per wave. `vmcnt(8)`
followed by a uniform barrier makes slot0 ready while slot1 is in flight.
Logical wave-local rows are permuted into half-slots in LDS; caller inputs
remain in ordinary row-major NT layout.

For each steady-state BK64 tile `j` (Q0..Q3 denote traversal positions):

| Point | Operation / required invariant |
| --- | --- |
| Q0 entry | `lgkmcnt(0)` retires the current first-half A/B reads. |
| After Q0's 12th MFMA | Uniform barrier releases those old half-slot readers. |
| Before Q1 | Refill B0(j+2), two direct global-to-LDS instructions per wave. |
| After Q1's 9th MFMA | Refill A0(j+2), two instructions. First-half readers were released at the Q0 barrier. |
| Q2 entry | `lgkmcnt(0)` retires all current second-half A/B reads. |
| After Q2's 8th MFMA | `vmcnt(4)` retires older next-slot requests while allowing current B0/A0 refills to remain outstanding; a uniform barrier completes producer/consumer and second-half-reader handoff. |
| Q2/Q3 | Load next-slot first-half fragments into released physical registers while calculating independent outputs. |
| Start of Q3 / before its 3rd MFMA | Refill A1(j+2), then B1(j+2), after second-half readers have exited. |
| Drain | No j+2 refills; waits use `vmcnt(0)`. Final wave-local waits retire remaining operations before direct C stores. |

All waves execute **the same two ordinary barrier generations per BK64**.
Phase-free does not mean barrier-free. Do not delete these waits/barriers or move
a refill across its reader-release boundary.

After accumulation, each wave converts and stores its own C elements directly
to global memory. There is no output LDS shuffle or corresponding final
workgroup barrier.

### Source organization

- `include/peak_gemm/kernel/hgemm_interleave_gfx950.hpp`: fixed geometry, address
  setup, cooperative prologue, direct stores and checked launcher.
- `detail/hgemm_interleave_gfx950.inc`: generated symbolic instruction schedule
  and register constraints, shared between FP16/BF16 opcode selection.
- `scripts/generate_hgemm_interleave_gfx950.py`: readable schedule and
  synchronization assertions. No experimental phase/tuning switches.

```bash
python scripts/generate_hgemm_interleave_gfx950.py
python scripts/generate_hgemm_interleave_gfx950.py --check
```

The steady/drain tiles were checked instruction-for-instruction against the
previous even-wave path. The generated sequence is now 430 symbolic instructions
(previously 849 across the two parity paths); the parity argument, scalar branch
and alternate path are deleted. The accumulator/fragment constraints are unchanged
apart from removing the unused parity input. Geometry is deliberately not a public template parameter: changing
only C++ tile constants would invalidate the generated addresses and waits.

The algorithm was informed by the wave-local quadrant interleave in
[AITER's gfx1250 TDM implementation](https://github.com/ROCm/aiter/blob/e279372e3fbc85aec5c56224e53faf5168d0bb5e/aiter/ops/flydsl/kernels/gemm_a16w16_tdm_gfx1250.py).
This gfx950 implementation uses HTI-style buffer-to-LDS issuance, **not TDM**,
Wave64 MFMA rather than Wave32 WMMA, and a target-specific synchronization ledger.
MI455 default/consumer tiles are not claimed to be optimal for gfx950.

## Validation / reproduction

Ordinary repository test; no rocBLAS link dependency:

```bash
BACKEND=rocm bash build_single.sh tests/gemm/test_hgemm_interleave_gfx950.cpp
HIP_VISIBLE_DEVICES=0 ./a.out
```

Covers FP16/BF16, invalid arguments (including huge products), minimum K,
pipeline transitions, rectangular outputs, long K, binary-scale exact probes,
dense random data, a naive FP32 reference and independent CPU double-dot samples,
offset pointers, input preservation, output sentinels, a non-default stream
and repeated Graph execution.

Full-output rocBLAS correctness and no-profiler A/B benchmark:

```bash
BACKEND=rocm bash build_single.sh benchmarks/hgemm_interleave_gfx950.cpp -lrocblas
HIP_VISIBLE_DEVICES=0 ./a.out 8192 -1 25 100 8192

BACKEND=rocm bash build_single.sh benchmarks/hgemm_interleave_gfx950.cpp -lrocblas -DGRAPH_MODE
HIP_VISIBLE_DEVICES=0 ./a.out 8192 -1 25 100 8192
```

Arguments: `K`, dtype (`-1` both, `0` FP16, `1` BF16), rounds, iterations/sample,
square output dimension `N` (M=N). The benchmark validates against rocBLAS before
timing and emits **all samples**, median and p10/p90.

```bash
hipcc --offload-arch=gfx950 -DROCM_TARGET=950 -O3 -std=c++20 -Iinclude \
  --cuda-device-only -S benchmarks/hgemm_interleave_gfx950.cpp -o interleave.s
```

Measured resources with ROCm7.2.4 / clang22:

| Implementation | Architectural VGPR | AGPR | Scratch / spills | LDS |
| --- | ---: | ---: | ---: | ---: |
| Original HTI |128|128|0 / 0|128KiB|
| Interleave |112|128|0 / 0|128KiB|

Both have the same residency regime (1WG/CU on the tested 160KiB-LDS/CU device).
Fewer VGPRs do not imply higher occupancy here.

## Performance and limitations

**No claim of consistent speedup.** The following table records the initial
parity-based implementation at `8b5b114` (retained as historical evidence), not
the uniform-direction revision. These are the initial implementation's
independent 8192 cubed runs on gfx950, 256CU, ROCm7.2.4. Driver product name is
`AMD Radeon Graphics`; a retail SKU was not independently confirmed.
600 warmups per implementation, 25 rounds x 100 launches, alternating AB/BA,
preallocated/reused hot buffers, same inputs/outputs, FP32 accumulation,
no bias or split-K. Clocks/power limit untouched and unlocked; no profiler.
Graph mode captures 100 calls and adds 8 warmup replays.

| Mode/run | dtype | HTI median ms | Interleave median ms | Latency delta |
| --- | --- | ---: | ---: | ---: |
| Events1 | FP16 |0.744327|0.744557|+0.03%|
| Events2 | FP16 |0.748847|0.754895|+0.81%|
| Events1 | BF16 |0.697909|0.699756|+0.26%|
| Events2 | BF16 |0.708058|0.713121|+0.71%|
| Graph1 | FP16 |0.748352|0.751799|+0.46%|
| Graph2 | FP16 |0.749948|0.757841|+1.05%|
| Graph1 | BF16 |0.708131|0.713389|+0.74%|
| Graph2 | BF16 |0.708839|0.712878|+0.57%|

Raw records: [data/hgemm_interleave_gfx950](data/hgemm_interleave_gfx950).
These are device event/Graph timings, not cold/rotary-cache or application
end-to-end latency. Positive delta means slower; differences around 1% should
not be advertised as a universal win on an unlocked-clock device.

The preceding, instruction-equivalent experimental version was also tested at
M=N=8192 with K=128/1024/4096/16384. Short K improved; **BF16 K=16384 regressed
about 4.4%** against HTI. The opt-in path therefore does not replace HTI.
Do not generalize the 8192 cubed near-parity result to every shape.

No special-value/denormal semantics sweep, arbitrary-stride/tail support or
memory-sanitizer proof is included. Sentinel checks are only write-boundary
checks. Exact probes require equality; random tolerances were not loosened to
accept an incorrect fast kernel. Inputs with NaN/Inf or extreme overflow are
outside the tested numerical set.

## Uniform-direction simplification

The API, block/wave geometry, DMA issue positions, synchronization ledger,
precision and direct-store epilogue are unchanged. Only the redundant odd-wave
path and direction selection are removed. Resources remain **112 VGPR + 128 AGPR,
128 KiB LDS, zero scratch/spill**.

A three-way A/B/C compares the immutable previous PR version (`8b5b114`, isolated
namespace and its own generated include), the new compiled single-path kernel,
and unchanged HTI. Unlike the preliminary runtime-selector ablation, this measures
the actual branch/code removal. Same inputs/addresses, 600 warmups per path,
30 rounds x100 calls, rotating/mirrored order; separate Events and Graph tests,
two independent processes per mode. Second runs reverse dtype order. Clocks
remain unlocked. All complete outputs match rocBLAS in these tests.

| Mode/run | dtype | Previous parity ms | Uniform ms | Change vs previous |
| --- | --- | ---: | ---: | ---: |
| events_1 | FP16 | 0.747337 | 0.745765 | -0.21% |
| events_1 | BF16 | 0.713794 | 0.711747 | -0.29% |
| events_2 | FP16 | 0.766122 | 0.762257 | -0.50% |
| events_2 | BF16 | 0.715312 | 0.712448 | -0.40% |
| graph_1 | FP16 | 0.764141 | 0.760861 | -0.43% |
| graph_1 | BF16 | 0.715590 | 0.712668 | -0.41% |
| graph_2 | FP16 | 0.765176 | 0.764784 | -0.05% |
| graph_2 | BF16 | 0.716344 | 0.713181 | -0.44% |

Raw records and resource counts: [data/hgemm_interleave_gfx950/uniform](data/hgemm_interleave_gfx950/uniform).
This is a simplification with no observed material regression, not a claim that
opposite traversal is always useless for every shape or architecture. The small
speed differences should not be overinterpreted.

Validation reran the committed argument/reference/CPU/guard/Graph test and the
extended full-output rocBLAS suite: **72 eager +72 Graph checks passed**, including
8192 cubed. Every steady/drain BK64 tile retains the previous even path's exact
instructions. Additional K=128/1024/16384 performance probes compare both revisions;
the long-K limitation versus HTI remains. In the additional K=16384 run,
uniform was +0.29% (FP16) / +0.53% (BF16) slower than the previous parity version.
Both were substantially slower than HTI in this run: uniform +7.16% / +13.21%,
previous parity +6.85% / +12.61%. These absolute gaps are larger than the earlier
experimental snapshot; retain both records rather than treating one number as
universal. There is no all-shapes speedup claim.

Reproduce the current kernel/HTI results with the benchmark commands above.
The prior implementation is available at `8b5b114`; the uniform comparison snapshots
that exact header and generated include without changing default dispatch.

For the three-way comparison, with the prior commit present in local Git history:

```bash
HIP_VISIBLE_DEVICES=0 bash scripts/bench_interleave_uniform.sh /tmp/interleave-uniform-ab
```
The script snapshots the old header/include into its output directory and does
not alter the worktree. The checked-in benchmark remains the simpler two-way
current-interleave/HTI comparison.
