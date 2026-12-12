#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "peak_gemm/backend/runtime.hpp"
#include "peak_gemm/backend/arch_gfx950.hpp"
#include "peak_gemm/kernel/hgemm_gfx950.hpp"

namespace peak_gemm::kernel {
namespace interleave_gfx950_detail {

// C[M,N] = A[M,K] * B[N,K]^T, FP16/BF16, FP32 AGPR accumulation.
// Contiguous NT, no bias/split-K/tails; see checked host API below.
// Compile-time CTA tile and Wave64 grid; defaults: 256x256x64, 2x2 waves.
// Two LDS slots. Each wave owns four adjacent quadrants, visited
// C00 -> C01 -> C10 -> C11; quadrant size is BM/(2*WM) x BN/(2*WN).
// No wave phases, recursive instruction scheduler or sched-group hints.
// The compiler can interleave independent loads/MFMA between sync boundaries.
// LDS per operand: [2 slots][2 halves][BM/2 or BN/2 rows][BK elements].
// A half collects one quadrant-row region from each wave-row/column.
using Fragment = backend::fp16x8_t;
using Accumulator = backend::floatx4_t;
using LDS = Accumulator __attribute__((address_space(3)));

template <class T, int BM, int BN, int BK, int WM, int WN>
struct Tile {
    static_assert(BM > 0 && BN > 0 && BK >= 32 && (BK & (BK - 1)) == 0,
                  "Positive M/N tiles and power-of-two BK >= 32 required");
    static_assert(WM > 0 && WN > 0 && WM * WN <= 16, "Wave grid requires 1..16 waves");
    static_assert(BM % (32 * WM) == 0 && BN % (32 * WN) == 0,
                  "Each wave quadrant must be a multiple of 16x16");
    static constexpr int BlockM = BM, BlockN = BN, BlockK = BK, Threads = WM * WN * 64;
    static constexpr int MAtoms = BM / (32 * WM), NAtoms = BN / (32 * WN), KAtoms = BK / 32;
    static constexpr int ABytes = BM * BK, BBytes = BN * BK; // One half, in bytes.
    static constexpr int LdsBytes = 4 * (ABytes + BBytes), DmaStride = Threads * 16;
    static constexpr int ACopies = ABytes / DmaStride, BCopies = BBytes / DmaStride;
    static constexpr int AReads = MAtoms * KAtoms, BReads = NAtoms * KAtoms;
    static constexpr int Mmas = MAtoms * NAtoms * KAtoms;
    static_assert(MAtoms >= 2 && NAtoms >= 2, "Wave quadrants must be at least 32x32");
    static_assert(16 * MAtoms * NAtoms <= 256, "Wave accumulators exceed 256 AGPRs");
    static_assert(LdsBytes <= 128 * 1024, "Two-slot tile exceeds gfx950's 128 KiB LDS");
    static_assert(ABytes % DmaStride == 0 && BBytes % DmaStride == 0,
                  "Each half must contain whole cooperative DMA rounds");
    static_assert(ACopies > 0 && BCopies > 0 && 3 * ACopies + 4 * BCopies <= 63,
                  "Seven seeded halves must fit the 6-bit VM counter");
    static_assert(BReads <= Mmas / 2 && AReads + BReads <= Mmas && BCopies <= Mmas / 2 && ACopies <= Mmas - Mmas / 4,
                  "Fragment prefetch and DMA must fit their compute windows");
    // Keep the measured default instruction form; compiler-visible MFMA is
    // needed for safe dependency handling with other register/fragment layouts.
    static constexpr bool DefaultTile = BM == 256 && BN == 256 && BK == 64 && WM == 2 && WN == 2;
    // Fragments: [half][K atom][M/N atom]; C: [quadrant M][quadrant N][M atom][N atom].
    Fragment a[2][KAtoms][MAtoms], b[2][KAtoms][NAtoms];
    Accumulator c[2][2][MAtoms][NAtoms]{};
    uint32_t global[2][2][ACopies > BCopies ? ACopies : BCopies], dst[2], src[2][KAtoms];

    PEAKGEMM_DEVICE_INLINE Tile(T *shared, uint32_t ab, uint32_t bb, uint32_t K) {
        const uint32_t tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
        const core::XorSwizzle<3, 3, 3> sw;
#pragma unroll
        for (int op = 0; op < 2; ++op) {
            const uint32_t base = uint32_t(uintptr_t(shared)) + op * 4 * ABytes;
            dst[op] = __builtin_amdgcn_readfirstlane(base + wave * 1024);
#pragma unroll
            for (int k = 0; k < KAtoms; ++k)
                src[op][k] = base + 2 * sw(((op ? wave % WN * NAtoms : wave / WN * MAtoms) * 16 + lane % 16) * BK + k * 32 + lane / 16 * 8);
#pragma unroll
            for (int i = 0; i < (op ? BCopies : ACopies); ++i) {
                const uint32_t x = sw((tid + i * Threads) * 8), r = x / BK;
                const uint32_t rows = (op ? NAtoms : MAtoms) * 16;
                const uint32_t row = r / rows * (2 * rows) + r % rows;
                global[op][0][i] = ((op ? bb : ab) + row * K + x % BK) * 2;
                global[op][1][i] = global[op][0][i] + K * rows * 2;
            }
        }
    }

    // lgkmcnt(0), expcnt=max; VM=63 leaves DMA outstanding.
    // sched_barrier is only a compiler fence; waitcnt/barrier synchronize GPU work.
    template <int VM = 63, bool Barrier = false>
    PEAKGEMM_DEVICE_INLINE static void wait() {
        schedule_barrier();
        __builtin_amdgcn_s_waitcnt((VM & 15) | 0x70 | ((VM & 48) << 10));
        if constexpr (Barrier) __builtin_amdgcn_s_barrier();
        schedule_barrier();
    }

    // Op: 0=A, 1=B; ACopies/BCopies cooperative 16-byte-per-lane instructions / half.
    template <int Op, int Half, int Slot>
    PEAKGEMM_DEVICE_INLINE void copy(BufferResource &resource, uint32_t kbytes, int word) {
        raw_buffer_load_lds(resource, (SharedPointer)uintptr_t(dst[Op] + (Slot * 2 + Half) * (Op ? BBytes : ABytes) + word * DmaStride),
                            16, global[Op][Half][word], __builtin_amdgcn_readfirstlane(kbytes), 0, 0);
    }

    template <int Op, int Half, int Slot>
    PEAKGEMM_DEVICE_INLINE void copy(BufferResource &resource, uint32_t kbytes) {
#pragma unroll
        for (int i = 0; i < (Op ? BCopies : ACopies); ++i) copy<Op, Half, Slot>(resource, kbytes, i);
    }

    template <int Op, int Half, int Slot>
    PEAKGEMM_DEVICE_INLINE void read(int i) {
        constexpr int atoms = Op ? NAtoms : MAtoms;
        const int k = i / atoms, atom = i % atoms;
        const Accumulator v = *reinterpret_cast<LDS *>(uintptr_t(
            src[Op][k] + (Slot * 2 + Half) * (Op ? BBytes : ABytes) + atom * 16 * BK * 2));
        if constexpr (Op == 0)
            a[Half][k][atom] = __builtin_bit_cast(Fragment, v);
        else
            b[Half][k][atom] = __builtin_bit_cast(Fragment, v);
    }

    // Q=0/1/2/3 selects C00/C01/C10/C11; Tail suppresses next-pair DMA.
    template <int Q, int Slot, bool Tail>
    PEAKGEMM_DEVICE_INLINE void compute(BufferResource &ar, BufferResource &br, uint32_t off) {
#pragma unroll
        for (int i = 0; i < Mmas; ++i) {
            const int step = i / KAtoms, k = i % KAtoms;
            const int m = Q < 2 ? step % MAtoms : step / NAtoms;
            const int n = Q < 2 ? step / MAtoms : step % NAtoms;
            auto av = a[Q / 2][k][m], bv = b[Q % 2][k][n];
            auto acc = c[Q / 2][Q % 2][m][n];
            if constexpr (std::is_same_v<T, __half>) {
                if constexpr (DefaultTile)
                    acc = backend::mfma_f32_16x16x32_f16_agpr(av, bv, acc);
                else
                    acc = __builtin_amdgcn_mfma_f32_16x16x32_f16(av, bv, acc, 0, 0, 0);
            } else {
                auto ab = __builtin_bit_cast(backend::bf16x8_t, av), bb = __builtin_bit_cast(backend::bf16x8_t, bv);
                if constexpr (DefaultTile)
                    acc = backend::mfma_f32_16x16x32_bf16_agpr(ab, bb, acc);
                else
                    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(ab, bb, acc, 0, 0, 0);
            }
            // Empty constraint emits no instruction; keep builtin results in AGPRs.
            if constexpr (!DefaultTile) asm volatile("" ::"a"(acc));
            c[Q / 2][Q % 2][m][n] = acc;

            // Prefetch independent fragments, after their old values' last use.
            if constexpr (Q < 2) {
                if (i < (Q == 0 ? BReads : AReads)) read<1 - Q, 1, Slot>(i);
            }
            if constexpr (Q >= 2 && Slot == 0) {
                if (i < (Q == 2 ? AReads : BReads)) read<Q - 2, 0, 1>(i);
            }
            if (Q == 3 && Slot == 1 && !Tail && i < AReads + BReads) {
                if (i < BReads)
                    read<1, 0, 0>(i);
                else
                    read<0, 0, 0>(i - BReads);
            }
            if (Q == 0 && i == Mmas / 2 - 1) wait<Slot == 0 ? ACopies + BCopies : 63, true>();
            constexpr int first = Q == 0 ? Mmas / 2 : (Q == 3 ? 0 : Mmas / 4);
            constexpr int copies = Q % 2 ? ACopies : BCopies;
            constexpr int spacing = Mmas - first >= 2 * copies ? 2 : 1;
            // Suggest early DMA without constraining per-instruction issue order.
            if (!Tail && !(Q == 3 && Slot == 1) && i >= first && i < first + spacing * copies && (i - first) % spacing == 0)
                copy<1 - Q % 2, Q / 2, Slot>(Q % 2 ? ar : br, off + (Slot + 2) * BK * 2, (i - first) / spacing);
            if (Q == 2 && i == Mmas - 1) wait<Tail ? 0 : ACopies + 2 * BCopies, true>();
        }
    }

    template <int Slot, bool Tail>
    PEAKGEMM_DEVICE_INLINE void step(BufferResource &ar, BufferResource &br, uint32_t off) {
        compute<0, Slot, Tail>(ar, br, off);
        wait<>();
        compute<1, Slot, Tail>(ar, br, off);
        wait<>();
        compute<2, Slot, Tail>(ar, br, off);
        compute<3, Slot, Tail>(ar, br, off);
    }

    template <bool Tail>
    PEAKGEMM_DEVICE_INLINE void pair(BufferResource &ar, BufferResource &br, uint32_t off) {
        wait<>();
        copy<0, 1, 1>(ar, off + BK * 2);
        schedule_barrier();
        step<0, Tail>(ar, br, off);
        wait<>();
        step<1, Tail>(ar, br, off);
    }

    PEAKGEMM_DEVICE_INLINE void store(T *out, uint32_t bm, uint32_t bn, uint32_t N) {
        const uint32_t wave = threadIdx.x / 64, lane = threadIdx.x % 64;
#pragma unroll
        for (int hm = 0; hm < 2; ++hm)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int m = 0; m < MAtoms; ++m)
#pragma unroll
                    for (int n = 0; n < NAtoms; ++n)
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint32_t row = bm * BM + (wave / WN * 2 + hm) * MAtoms * 16 + m * 16 + lane / 16 * 4 + r;
                            const uint32_t col = bn * BN + (wave % WN * 2 + hn) * NAtoms * 16 + n * 16 + lane % 16;
                            out[row * N + col] = static_cast<T>(c[hm][hn][m][n][r]);
                        }
    }
};

template <class T, class BT>
__attribute__((amdgpu_waves_per_eu(1, 1), amdgpu_flat_work_group_size(BT::Threads, BT::Threads)))
__global__ void
gemm(T *c, const T *a, const T *b, uint32_t N, uint32_t K) {
    constexpr int BK = BT::BlockK;
    __shared__ __align__(16) T lds[BT::LdsBytes / sizeof(T)];
    const uint32_t bm = blockIdx.x / (N / BT::BlockN), bn = blockIdx.x % (N / BT::BlockN);
    BT t(lds, bm * BT::BlockM * K, bn * BT::BlockN * K, K);
    auto ar = make_buffer_resource(a), br = make_buffer_resource(b);
    // Seed seven halves, deferring This A11 to pair(). Wait past the last B1.
    // C10 leaves next B0/A0/B1 (ACopies+2*BCopies) in flight; next C00's
    // wait(ACopies+BCopies) completes B0/A0 after This A11 has been issued.
    t.template copy<1, 0, 0>(br, 0);
    t.template copy<0, 0, 0>(ar, 0);
    t.template copy<1, 1, 0>(br, 0);
    t.template copy<0, 1, 0>(ar, 0);
    schedule_barrier();
    t.template copy<1, 0, 1>(br, BK * 2);
    t.template copy<0, 0, 1>(ar, BK * 2);
    t.template copy<1, 1, 1>(br, BK * 2);
    t.template wait<BT::BCopies, true>();
#pragma unroll
    for (int i = 0; i < (BT::AReads > BT::BReads ? BT::AReads : BT::BReads); ++i) {
        if (i < BT::BReads) t.template read<1, 0, 0>(i);
        if (i < BT::AReads) t.template read<0, 0, 0>(i);
    }
    schedule_barrier();
    for (uint32_t off = 0; off < (K - 2 * BK) * 2; off += 4 * BK) t.template pair<false>(ar, br, off);
    t.template pair<true>(ar, br, (K - 2 * BK) * 2);
    t.template wait<0>();
    // Retire the default inline MFMA before AGPR -> VGPR conversion.
    // Builtin variants let the compiler insert the required hazard waits.
    if constexpr (BT::DefaultTile) asm volatile("s_nop 15\n\ts_nop 15");
    schedule_barrier();
    t.store(c, bm, bn, N);
}
} // namespace interleave_gfx950_detail

// Requires gfx950 and full tiles. Tile geometry is compile-time; dimensions
// and pointer ranges are checked before launch. The pipeline has two LDS slots.
// Example: hgemm_interleave_gpu<T, 128, 256, 64, 2, 2>(a, b, c, m, n, k);
// M/N must be multiples of BM/BN; K must be a positive multiple of 2*BK.
template <typename scalar_t, int BM = 256, int BN = 256, int BK = 64, int WM = 2, int WN = 2>
void hgemm_interleave_gpu(const scalar_t *a, const scalar_t *b, scalar_t *c,
                          uint32_t m, uint32_t n, uint32_t k,
                          gpuStream_t stream = nullptr) {
    using BT = interleave_gfx950_detail::Tile<scalar_t, BM, BN, BK, WM, WN>;
    static_assert(std::is_same_v<scalar_t, __half> || std::is_same_v<scalar_t, __bfloat16>,
                  "Interleave supports only FP16/BF16");
    if (m == 0 || n == 0 || k == 0) {
        throw std::invalid_argument("Interleave dimensions must be positive");
    }
    if (m % BM != 0 || n % BN != 0 || k < 2 * BK || k % (2 * BK) != 0) {
        throw std::invalid_argument("Interleave requires M/N multiples of BM/BN and "
                                    "K a positive multiple of 2*BK");
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument("Interleave tensor pointers must not be null");
    }
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    const uintptr_t pc = reinterpret_cast<uintptr_t>(c);
    if (pa % 16 != 0 || pb % 16 != 0 || pc % 16 != 0) {
        throw std::invalid_argument("Interleave tensors must be 16-byte aligned");
    }
    const uint64_t a_elements = uint64_t(m) * k;
    const uint64_t b_elements = uint64_t(n) * k;
    const uint64_t c_elements = uint64_t(m) * n;
    constexpr uint64_t max_elements =
        std::numeric_limits<uint32_t>::max() / sizeof(scalar_t);
    if (a_elements > max_elements || b_elements > max_elements || c_elements > max_elements) {
        throw std::invalid_argument(
            "Interleave flattened byte offsets exceed uint32");
    }
    const uint64_t a_bytes = a_elements * sizeof(scalar_t);
    const uint64_t b_bytes = b_elements * sizeof(scalar_t);
    const uint64_t c_bytes = c_elements * sizeof(scalar_t);
    constexpr uintptr_t max_pointer = std::numeric_limits<uintptr_t>::max();
    if (pa > max_pointer - a_bytes || pb > max_pointer - b_bytes || pc > max_pointer - c_bytes) {
        throw std::invalid_argument("Interleave pointer range overflow");
    }
    if ((pc < pa + a_bytes && pa < pc + c_bytes) || (pc < pb + b_bytes && pb < pc + c_bytes)) {
        throw std::invalid_argument(
            "Interleave output must not overlap either input");
    }
    const uint64_t blocks = uint64_t(m / BM) * (n / BN);
    if (blocks > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("Interleave grid exceeds uint32");
    }
    interleave_gfx950_detail::gemm<scalar_t, BT>
        <<<dim3(static_cast<uint32_t>(blocks)), BT::Threads, 0, stream>>>(c, a, b, n, k);
}

} // namespace peak_gemm::kernel
