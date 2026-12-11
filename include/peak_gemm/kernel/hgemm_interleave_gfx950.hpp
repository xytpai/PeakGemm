#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "peak_gemm/backend/runtime.hpp"
#include "peak_gemm/backend/arch_gfx950.hpp"
#include "peak_gemm/kernel/hgemm_gfx950.hpp"

namespace peak_gemm::kernel {

// Fixed full-tile NT kernel, opt-in: no wave-group phase staggering.
// C[M,N] = A[M,K] * B[N,K]^T, FP32 accumulation, no bias/split-K.
// See docs/hgemm_interleave_gfx950.md for the schedule and validation limits.
namespace interleave_gfx950_detail {

template <typename T>
struct alignas(16) SharedStorage {
    T a[2][2][128][64];
    T b[2][2][128][64];
};
static_assert(sizeof(SharedStorage<__half>) == 128 * 1024);
static_assert(sizeof(SharedStorage<__bfloat16>) == 128 * 1024);

template <typename scalar_t>
class BlockTile {
public:
    using wmma_t = backend::WmmaDefault<scalar_t, float, true>;
    using swizzle_t = core::XorSwizzle<3, 3, 3>;
    using FragmentCT = typename wmma_t::FragmentCT;

    enum : uint32_t {
        BLOCK_M = 256,
        BLOCK_N = 256,
        BLOCK_K = 64,
        BLOCK_M_WARPS = 2,
        BLOCK_N_WARPS = 2,
        WARP_MASK = WARP_SIZE - 1,
        WARP_SHIFT = core::Log2<WARP_SIZE>::value,
        HALF_BLOCK_M = BLOCK_M / 2,
        HALF_BLOCK_N = BLOCK_N / 2,
        WARP_ATOM_M = wmma_t::M,
        WARP_ATOM_N = wmma_t::N,
        WARP_ATOM_K = wmma_t::K,
        WARP_M_STEPS = HALF_BLOCK_M / BLOCK_M_WARPS / WARP_ATOM_M,
        WARP_N_STEPS = HALF_BLOCK_N / BLOCK_N_WARPS / WARP_ATOM_N,
        WARP_K_STEPS = BLOCK_K / WARP_ATOM_K,
        WARP_M = WARP_M_STEPS * WARP_ATOM_M,
        WARP_N = WARP_N_STEPS * WARP_ATOM_N,
        VEC_SIZE = 16 / sizeof(scalar_t),
        LDG_X_THREADS = BLOCK_K / VEC_SIZE,
        BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE,
        NUM_A_LOADS = HALF_BLOCK_M * BLOCK_K / BLOCK_THREADS / VEC_SIZE,
        NUM_B_LOADS = HALF_BLOCK_N * BLOCK_K / BLOCK_THREADS / VEC_SIZE,
        DMA_BYTES = 16,
        BLOCK_DMA_STRIDE = BLOCK_THREADS * DMA_BYTES,

    };

    static_assert(std::is_same_v<scalar_t, __half> || std::is_same_v<scalar_t, __bfloat16>, "Interleave supports fp16 and bf16 inputs");
    static_assert(BLOCK_M % 2 == 0 && BLOCK_N % 2 == 0);
    static_assert(WARP_M_STEPS >= 1 && HALF_BLOCK_M % (BLOCK_M_WARPS * WARP_ATOM_M) == 0);
    static_assert(WARP_N_STEPS >= 1 && HALF_BLOCK_N % (BLOCK_N_WARPS * WARP_ATOM_N) == 0);
    static_assert(VEC_SIZE * BLOCK_THREADS * NUM_A_LOADS == HALF_BLOCK_M * BLOCK_K);
    static_assert(VEC_SIZE * BLOCK_THREADS * NUM_B_LOADS == HALF_BLOCK_N * BLOCK_K);
    static_assert(LDG_X_THREADS >= 1 && BLOCK_K % VEC_SIZE == 0);
    static_assert(BLOCK_THREADS % LDG_X_THREADS == 0);

    PEAKGEMM_DEVICE_INLINE BlockTile(
        uint32_t thread, scalar_t *shared_a, scalar_t *shared_b) :
        thread_(thread), warp_(thread >> WARP_SHIFT) {
        const wmma_t wmma;
#pragma unroll
        for (uint32_t m = 0; m < WARP_M_STEPS; ++m) {
#pragma unroll
            for (uint32_t n = 0; n < WARP_N_STEPS; ++n) {
                wmma.reset_fragment_c(output_[0][0][m][n]);
                wmma.reset_fragment_c(output_[0][1][m][n]);
                wmma.reset_fragment_c(output_[1][0][m][n]);
                wmma.reset_fragment_c(output_[1][1][m][n]);
            }
        }

        const uint32_t shared_a_address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared_a));
        const uint32_t shared_b_address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared_b));
        shared_a_address_ = __builtin_amdgcn_readfirstlane(shared_a_address + warp_ * WARP_SIZE * DMA_BYTES);
        shared_b_address_ = __builtin_amdgcn_readfirstlane(shared_b_address + warp_ * WARP_SIZE * DMA_BYTES);
    }

    PEAKGEMM_DEVICE_INLINE void copy_async_a(
        uint32_t half_m, uint32_t k_buffer, BufferResource &resource, uint32_t source_begin, uint32_t k_size, const swizzle_t &swizzle) {
        const uint32_t shared_offset = (k_buffer * 2 + half_m) * HALF_BLOCK_M * BLOCK_K;
        const uint32_t shared_wave = shared_a_address_ + shared_offset * sizeof(scalar_t);
#pragma unroll
        for (uint32_t i = 0; i < NUM_A_LOADS; ++i) {
            const uint32_t global_thread = BLOCK_THREADS * i + thread_;
            const uint32_t swizzled_offset = swizzle(global_thread * VEC_SIZE);
            const uint32_t physical_row = swizzled_offset / BLOCK_K;
            const uint32_t logical_row = (physical_row / WARP_M) * (2 * WARP_M) + physical_row % WARP_M;
            const uint32_t source_offset = logical_row * k_size + swizzled_offset % BLOCK_K;
            raw_buffer_load_lds(resource, (SharedPointer) static_cast<uintptr_t>(shared_wave + i * BLOCK_DMA_STRIDE), DMA_BYTES,
                                (source_begin + source_offset) * sizeof(scalar_t), 0, 0, 0);
        }
    }

    PEAKGEMM_DEVICE_INLINE void copy_async_b(
        uint32_t half_n, uint32_t k_buffer, BufferResource &resource, uint32_t source_begin, uint32_t k_size, const swizzle_t &swizzle) {
        const uint32_t shared_offset = (k_buffer * 2 + half_n) * HALF_BLOCK_N * BLOCK_K;
        const uint32_t shared_wave = shared_b_address_ + shared_offset * sizeof(scalar_t);
#pragma unroll
        for (uint32_t i = 0; i < NUM_B_LOADS; ++i) {
            const uint32_t global_thread = BLOCK_THREADS * i + thread_;
            const uint32_t swizzled_offset = swizzle(global_thread * VEC_SIZE);
            const uint32_t physical_row = swizzled_offset / BLOCK_K;
            const uint32_t logical_row = (physical_row / WARP_N) * (2 * WARP_N) + physical_row % WARP_N;
            const uint32_t source_offset = logical_row * k_size + swizzled_offset % BLOCK_K;
            raw_buffer_load_lds(resource, (SharedPointer) static_cast<uintptr_t>(shared_wave + i * BLOCK_DMA_STRIDE), DMA_BYTES,
                                (source_begin + source_offset) * sizeof(scalar_t), 0, 0, 0);
        }
    }

    PEAKGEMM_DEVICE_INLINE void run(BufferResource ar, BufferResource br, uint32_t ab, uint32_t bb,
                                    uint32_t K, scalar_t *sa, scalar_t *sb) {
        const swizzle_t sw;
        uint32_t lane = thread_ & 63;
        // LDS is packed as [stage][logical-half][wave-row][K].
        // DMA row permutation makes each wave's four logical quadrants adjacent.

        uint32_t ap[2], bp[2], ga[2][4], gb[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            ap[k] = uint32_t(uintptr_t(sa)) + 2 * sw((warp_ / 2 * 64 + lane % 16) * 64 + k * 32 + lane / 16 * 8);
            bp[k] = uint32_t(uintptr_t(sb)) + 2 * sw((warp_ % 2 * 64 + lane % 16) * 64 + k * 32 + lane / 16 * 8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t x = sw((thread_ + i * 256) * 8), r = x / 64;
            uint32_t ra = r / 64 * 128 + r % 64;
            uint32_t rb = r / 64 * 128 + r % 64;
            ga[0][i] = (ab + ra * K + x % 64) * 2 + 256;
            ga[1][i] = (ab + ra * K + x % 64) * 2 + K * 128 + 128;
            gb[0][i] = (bb + rb * K + x % 64) * 2 + 256;
            gb[1][i] = gb[0][i] + K * 128;
        }
        uint32_t lds = __builtin_amdgcn_readfirstlane(uint32_t(uintptr_t(sa)) + warp_ * 1024);
        uint32_t tiles = __builtin_amdgcn_readfirstlane(K / 64), last = tiles - 1;
        uint32_t iter, off0, off1, saved_m0, limit;
        uint32_t lda[2][2][4], ldb[2][2][4];
#pragma unroll
        for (int half = 0; half < 2; ++half)
            for (int st = 0; st < 2; ++st) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lda[half][st][i] = lds + st * 32768 + half * 16384 + i * 4096;
                    ldb[half][st][i] = lds + 65536 + st * 32768 + half * 16384 + i * 4096;
                }
            }
        backend::floatx4_t af[2][2][4], bf[2][2][4];
        // One asm region keeps all 256 FP32 accumulator registers in AGPR.
        // Every wave uses 00 -> 01 -> 10 -> 11, with matching barrier generations.
        // There is no traversal selector or wave-group phase offset.
        // vmcnt(12) at pair end allows the next A0 to remain in flight;
        // vmcnt(8) at the following pair's existing C00 reader barrier
        // completes it before the C10 A0 prefetch. Never relax one alone.
        if constexpr (std::is_same_v<scalar_t, __half>) {
#define PEAKGEMM_INTERLEAVE_MFMA "v_mfma_f32_16x16x32_f16"
#include "peak_gemm/kernel/detail/hgemm_interleave_gfx950.inc"
#undef PEAKGEMM_INTERLEAVE_MFMA
        } else {
#define PEAKGEMM_INTERLEAVE_MFMA "v_mfma_f32_16x16x32_bf16"
#include "peak_gemm/kernel/detail/hgemm_interleave_gfx950.inc"
#undef PEAKGEMM_INTERLEAVE_MFMA
        }
    }

    PEAKGEMM_DEVICE_INLINE void store_direct(scalar_t *c, uint32_t bm, uint32_t bn, uint32_t N) {
        const uint32_t lane = thread_ & 63;
        const uint32_t wr = warp_ / BLOCK_N_WARPS * 2 * WARP_M;
        const uint32_t wc = warp_ % BLOCK_N_WARPS * 2 * WARP_N;
#pragma unroll
        for (int hm = 0; hm < 2; ++hm)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int m = 0; m < WARP_M_STEPS; ++m)
#pragma unroll
                    for (int n = 0; n < WARP_N_STEPS; ++n) {
                        scalar_t v[4];
#pragma unroll
                        for (int r = 0; r < 4; ++r) v[r] = static_cast<scalar_t>(output_[hm][hn][m][n][r]);
                        const uint32_t row = bm * BLOCK_M + wr + hm * WARP_M + m * 16 + lane / 16 * 4;
                        const uint32_t col = bn * BLOCK_N + wc + hn * WARP_N + n * 16 + lane % 16;

#pragma unroll
                        for (int r = 0; r < 4; ++r) c[(row + r) * N + col] = v[r];
                    }
    }

private:
    uint32_t thread_;
    uint32_t warp_;
    uint32_t shared_a_address_;
    uint32_t shared_b_address_;

    FragmentCT output_[2][2][WARP_M_STEPS][WARP_N_STEPS];
};

template <class T>
__attribute__((amdgpu_waves_per_eu(1, 1), amdgpu_flat_work_group_size(256, 256)))
__global__ void
interleave_kernel(T *c, const T *a, const T *b, uint32_t M, uint32_t N, uint32_t K) {
    using SW = core::XorSwizzle<3, 3, 3>;
    using BT = BlockTile<T>;
    __shared__ SharedStorage<T> sm;
    SW sw;
    auto bi = core::block_swizzle<0>(blockIdx.x, M / 256, N / 256);
    uint32_t ab = bi.m * 256 * K, bb = bi.n * 256 * K;
    auto *sa = &sm.a[0][0][0][0];
    auto *sb = &sm.b[0][0][0][0];
    BT tile(threadIdx.x, sa, sb);
    auto ar = make_buffer_resource(a), br = make_buffer_resource(b);
    // Seven half-tiles x four buffer instructions: slot0 A0/A1/B0/B1,
    // then slot1 B0/A0/B1. vmcnt(4) also completes slot1 A0/B0.
    // The eighth half (slot1 A1) is deliberately issued inside run().
    // See the two-pair producer/reader ledger in docs/hgemm_interleave_gfx950.md.
    tile.copy_async_b(0, 0, br, bb, K, sw);
    tile.copy_async_a(0, 0, ar, ab, K, sw);
    tile.copy_async_b(1, 0, br, bb + 64 * K, K, sw);
    tile.copy_async_a(1, 0, ar, ab + 64 * K, K, sw);
    schedule_barrier();
    tile.copy_async_b(0, 1, br, bb + 64, K, sw);
    tile.copy_async_a(0, 1, ar, ab + 64, K, sw);
    tile.copy_async_b(1, 1, br, bb + 64 * K + 64, K, sw);
    asm volatile("s_waitcnt vmcnt(4) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    schedule_barrier();
    tile.run(ar, br, ab, bb, K, sa, sb);
    // run() already retired this wave's DMA/LDS reads. No shared output stage remains.
    tile.store_direct(c, bi.m, bi.n, N);
}

} // namespace interleave_gfx950_detail

// Requires gfx950. Shapes/strides are deliberately not generalized in this
// opt-in path; unsupported contracts fail before launching any GPU work.
template <typename scalar_t>
void hgemm_interleave_gpu(
    const scalar_t *a, const scalar_t *b, scalar_t *c,
    uint32_t m, uint32_t n, uint32_t k, gpuStream_t stream = nullptr) {
    static_assert(std::is_same_v<scalar_t, __half> || std::is_same_v<scalar_t, __bfloat16>,
                  "Interleave supports only FP16/BF16");
    if (m == 0 || n == 0 || k == 0) {
        throw std::invalid_argument("Interleave dimensions must be positive");
    }
    if (m % 256 != 0 || n % 256 != 0 || k < 128 || k % 128 != 0) {
        throw std::invalid_argument("Interleave requires M/N multiples of 256 and K a positive multiple of 128");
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
    constexpr uint64_t max_elements = std::numeric_limits<uint32_t>::max() / sizeof(scalar_t);
    if (a_elements > max_elements || b_elements > max_elements || c_elements > max_elements) {
        throw std::invalid_argument("Interleave flattened byte offsets exceed uint32");
    }
    const uint64_t a_bytes = a_elements * sizeof(scalar_t);
    const uint64_t b_bytes = b_elements * sizeof(scalar_t);
    const uint64_t c_bytes = c_elements * sizeof(scalar_t);
    constexpr uintptr_t max_pointer = std::numeric_limits<uintptr_t>::max();
    if (pa > max_pointer - a_bytes || pb > max_pointer - b_bytes || pc > max_pointer - c_bytes) {
        throw std::invalid_argument("Interleave pointer range overflow");
    }
    if ((pc < pa + a_bytes && pa < pc + c_bytes) || (pc < pb + b_bytes && pb < pc + c_bytes)) {
        throw std::invalid_argument("Interleave output must not overlap either input");
    }
    const uint64_t blocks = uint64_t(m / 256) * (n / 256);
    if (blocks > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("Interleave grid exceeds uint32");
    }
    interleave_gfx950_detail::interleave_kernel<scalar_t>
        <<<dim3(static_cast<uint32_t>(blocks)), 256, 0, stream>>>(c, a, b, m, n, k);
}

} // namespace peak_gemm::kernel
