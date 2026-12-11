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
// Fixed 256x256x64 tile, two LDS slots, 2x2 Wave64. Every wave owns
// four adjacent 64x64 quadrants, visited C00 -> C01 -> C10 -> C11.
// No wave phases, recursive instruction scheduler or sched-group hints.
// The compiler can interleave independent loads/MFMA between sync boundaries.
// LDS byte layout per operand: [slot:32768][half:16384][128 rows x 64].
// A half is two 64-row wave regions, not a contiguous half of the CTA tile.
using Fragment = backend::fp16x8_t;
using Accumulator = backend::floatx4_t;
using LDS = Accumulator __attribute__((address_space(3)));

template <class T>
struct Tile {
    // Fragments: [half][K atom][M/N atom]; C: [quadrant M][quadrant N][M atom][N atom].
    Fragment a[2][2][4], b[2][2][4];
    Accumulator c[2][2][4][4]{};
    uint32_t global[2][2][4], dst[2], src[2][2];

    PEAKGEMM_DEVICE_INLINE Tile(T *shared, uint32_t ab, uint32_t bb, uint32_t K) {
        const uint32_t tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
        const core::XorSwizzle<3, 3, 3> sw;
#pragma unroll
        for (int op = 0; op < 2; ++op) {
            const uint32_t base = uint32_t(uintptr_t(shared)) + op * 65536;
            dst[op] = __builtin_amdgcn_readfirstlane(base + wave * 1024);
#pragma unroll
            for (int k = 0; k < 2; ++k)
                src[op][k] = base + 2 * sw(((op ? wave % 2 : wave / 2) * 64 + lane % 16) * 64 + k * 32 + lane / 16 * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t x = sw((tid + i * 256) * 8), r = x / 64;
                const uint32_t row = r / 64 * 128 + r % 64;
                global[op][0][i] = ((op ? bb : ab) + row * K + x % 64) * 2;
                global[op][1][i] = global[op][0][i] + K * 128;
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

    // Op: 0=A, 1=B. Four cooperative 16-byte-per-lane DMA instructions / half.
    template <int Op, int Half, int Slot>
    PEAKGEMM_DEVICE_INLINE void copy(BufferResource &resource, uint32_t kbytes, int word) {
        raw_buffer_load_lds(resource, (SharedPointer)uintptr_t(dst[Op] + Slot * 32768 + Half * 16384 + word * 4096),
                            16, global[Op][Half][word], __builtin_amdgcn_readfirstlane(kbytes), 0, 0);
    }

    template <int Op, int Half, int Slot>
    PEAKGEMM_DEVICE_INLINE void copy(BufferResource &resource, uint32_t kbytes) {
#pragma unroll
        for (int i = 0; i < 4; ++i) copy<Op, Half, Slot>(resource, kbytes, i);
    }

    template <int Op, int Half, int Slot>
    PEAKGEMM_DEVICE_INLINE void read(int i) {
        const Accumulator v = *reinterpret_cast<LDS *>(uintptr_t(src[Op][i / 4] + Slot * 32768 + Half * 16384 + (i % 4) * 2048));
        if constexpr (Op == 0)
            a[Half][i / 4][i % 4] = __builtin_bit_cast(Fragment, v);
        else
            b[Half][i / 4][i % 4] = __builtin_bit_cast(Fragment, v);
    }

    // Q=0/1/2/3 selects C00/C01/C10/C11; Tail suppresses next-pair DMA.
    template <int Q, int Slot, bool Tail>
    PEAKGEMM_DEVICE_INLINE void compute(BufferResource &ar, BufferResource &br, uint32_t off) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int step = i / 2, k = i % 2;
            const int m = Q < 2 ? step % 4 : step / 4;
            const int n = Q < 2 ? step / 4 : step % 4;
            auto av = a[Q / 2][k][m], bv = b[Q % 2][k][n];
            auto acc = c[Q / 2][Q % 2][m][n];
            if constexpr (std::is_same_v<T, __half>)
                acc = backend::mfma_f32_16x16x32_f16_agpr(av, bv, acc);
            else {
                auto ab = __builtin_bit_cast(backend::bf16x8_t, av), bb = __builtin_bit_cast(backend::bf16x8_t, bv);
                acc = backend::mfma_f32_16x16x32_bf16_agpr(ab, bb, acc);
            }
            c[Q / 2][Q % 2][m][n] = acc;

            // Prefetch independent fragments, after their old values' last use.
            if constexpr (Q < 2) {
                if (i < 8) read<1 - Q, 1, Slot>(i);
            }
            if constexpr (Q >= 2 && Slot == 0) {
                if (i < 8) read<Q - 2, 0, 1>(i);
            }
            if (Q == 3 && Slot == 1 && !Tail && i < 16) {
                if (i < 8)
                    read<1, 0, 0>(i);
                else
                    read<0, 0, 0>(i - 8);
            }
            if (Q == 0 && i == 15) wait<Slot == 0 ? 8 : 63, true>();
            constexpr int first = Q == 0 ? 16 : (Q == 3 ? 0 : 8);
            // Suggest early DMA without constraining per-instruction issue order.
            if (!Tail && !(Q == 3 && Slot == 1) && i >= first && i < first + 8 && (i - first) % 2 == 0)
                copy<1 - Q % 2, Q / 2, Slot>(Q % 2 ? ar : br, off + (Slot + 2) * 128, (i - first) / 2);
            if (Q == 2 && i == 31) wait<Tail ? 0 : 12, true>();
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
        copy<0, 1, 1>(ar, off + 128);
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
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int n = 0; n < 4; ++n)
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint32_t row = bm * 256 + wave / 2 * 128 + hm * 64 + m * 16 + lane / 16 * 4 + r;
                            const uint32_t col = bn * 256 + wave % 2 * 128 + hn * 64 + n * 16 + lane % 16;
                            out[row * N + col] = static_cast<T>(c[hm][hn][m][n][r]);
                        }
    }
};

template <class T>
__attribute__((amdgpu_waves_per_eu(1, 1), amdgpu_flat_work_group_size(256, 256)))
__global__ void
gemm(T *c, const T *a, const T *b, uint32_t N, uint32_t K) {
    __shared__ __align__(16) T lds[65536];
    const uint32_t bm = blockIdx.x / (N / 256), bn = blockIdx.x % (N / 256);
    // 128 KiB: two operands x two slots x two halves.
    Tile<T> t(lds, bm * 256 * K, bn * 256 * K, K);
    auto ar = make_buffer_resource(a), br = make_buffer_resource(b);
    // Seed seven halves; This A11 is issued in pair(). vmcnt(4) makes
    // slot0 and slot1 A0/B0 ready. At C10, vmcnt(12) leaves three next
    // slot1 halves in flight; next C00's vmcnt(8) completes its A0/B0.
    t.template copy<1, 0, 0>(br, 0);
    t.template copy<0, 0, 0>(ar, 0);
    t.template copy<1, 1, 0>(br, 0);
    t.template copy<0, 1, 0>(ar, 0);
    schedule_barrier();
    t.template copy<1, 0, 1>(br, 128);
    t.template copy<0, 0, 1>(ar, 128);
    t.template copy<1, 1, 1>(br, 128);
    t.template wait<4, true>();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        t.template read<1, 0, 0>(i);
        t.template read<0, 0, 0>(i);
    }
    schedule_barrier();
    for (uint32_t off = 0; off < (K - 128) * 2; off += 256) t.template pair<false>(ar, br, off);
    t.template pair<true>(ar, br, (K - 128) * 2);
    t.template wait<0>();
    // Existing backend helpers pin accumulators to AGPRs. Retire the final
    // MFMA before AGPR -> VGPR conversion in the epilogue.
    asm volatile("s_nop 15\n\ts_nop 15");
    schedule_barrier();
    t.store(c, bm, bn, N);
}
} // namespace interleave_gfx950_detail

// Requires gfx950. Shapes/strides are deliberately not generalized in this
// opt-in path; unsupported contracts fail before launching any GPU work.
template <typename scalar_t>
void hgemm_interleave_gpu(const scalar_t *a, const scalar_t *b, scalar_t *c,
                          uint32_t m, uint32_t n, uint32_t k,
                          gpuStream_t stream = nullptr) {
    static_assert(std::is_same_v<scalar_t, __half> || std::is_same_v<scalar_t, __bfloat16>,
                  "Interleave supports only FP16/BF16");
    if (m == 0 || n == 0 || k == 0) {
        throw std::invalid_argument("Interleave dimensions must be positive");
    }
    if (m % 256 != 0 || n % 256 != 0 || k < 128 || k % 128 != 0) {
        throw std::invalid_argument("Interleave requires M/N multiples of 256 and "
                                    "K a positive multiple of 128");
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
    const uint64_t blocks = uint64_t(m / 256) * (n / 256);
    if (blocks > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("Interleave grid exceeds uint32");
    }
    interleave_gfx950_detail::gemm<scalar_t>
        <<<dim3(static_cast<uint32_t>(blocks)), 256, 0, stream>>>(c, a, b, n, k);
}

} // namespace peak_gemm::kernel
