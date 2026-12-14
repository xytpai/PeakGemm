#pragma once

#include "peak_gemm/backend/arch_gfx950.hpp"
#include "peak_gemm/core/swizzle.hpp"
#include "peak_gemm/kernel/hgemm_gfx950.hpp"

// Leave a wait counter unspecified; the helper maps this to its hardware maximum.
#define PEAKGEMM_WAITCNT_DEFAULT 0xffffffffu

namespace peak_gemm::kernel {

// gfx950 memory waits. Specify only the counters that need an explicit wait:
// wait_memory_counters<8>()                              : VM only
// wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>()     : LGKM only
// wait_memory_counters<8, 0, true>()                     : both, then CTA barrier
// Scheduling fences constrain compiler motion; they do not synchronize waves.
template <uint32_t Vmcnt = PEAKGEMM_WAITCNT_DEFAULT,
          uint32_t Lgkmcnt = PEAKGEMM_WAITCNT_DEFAULT, bool Barrier = false>
PEAKGEMM_DEVICE_INLINE void wait_memory_counters() {
    static_assert(Vmcnt == PEAKGEMM_WAITCNT_DEFAULT || Vmcnt <= 63, "gfx950 vmcnt must be in [0, 63] or DEFAULT");
    static_assert(Lgkmcnt == PEAKGEMM_WAITCNT_DEFAULT || Lgkmcnt <= 15, "gfx950 lgkmcnt must be in [0, 15] or DEFAULT");
    constexpr uint32_t vm = Vmcnt == PEAKGEMM_WAITCNT_DEFAULT ? 63 : Vmcnt;
    constexpr uint32_t lgkm = Lgkmcnt == PEAKGEMM_WAITCNT_DEFAULT ? 15 : Lgkmcnt;
    // VM[3:0] -> [3:0], VM[5:4] -> [15:14], LGKM -> [11:8]; EXP stays at max.
    constexpr uint32_t waitcnt = (vm & 0xf) | ((vm & 0x30) << 10) | (lgkm << 8) | 0x70;
    schedule_barrier();
    __builtin_amdgcn_s_waitcnt(waitcnt);
    if constexpr (Barrier) __builtin_amdgcn_s_barrier();
    schedule_barrier();
}

// Return the DMA instruction to issue at this compute step, or -1.
// Pure index arithmetic: no memory access, wait, or scheduling side effects.
template <uint32_t First, uint32_t Loads, uint32_t MmaCount>
PEAKGEMM_DEVICE_INLINE int interleave_copy_index(uint32_t step) {
    constexpr uint32_t stride = MmaCount - First >= 2 * Loads ? 2 : 1;
    if (step >= First && step < First + stride * Loads && (step - First) % stride == 0)
        return (step - First) / stride;
    return -1;
}

// NT GEMM, two LDS slots, four adjacent quadrants per wave, no wave phases.
// The block-tile operations follow HTI; the explicit pipeline is in the kernel.
template <typename scalar_t, typename wmma_t, typename swizzle_t, uint32_t BLOCK_K, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_M_WARPS,
          uint32_t BLOCK_N_WARPS>
class HgemmBlockTileInterleave {
public:
    using FragmentAT = typename wmma_t::FragmentAT;
    using FragmentBT = typename wmma_t::FragmentBT;
    using FragmentCT = typename wmma_t::FragmentCT;

    enum : uint32_t {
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
        NUM_A_FRAGMENTS = WARP_K_STEPS * WARP_M_STEPS,
        NUM_B_FRAGMENTS = WARP_K_STEPS * WARP_N_STEPS,
        NUM_MFMA = WARP_M_STEPS * WARP_N_STEPS * WARP_K_STEPS,
        DMA_BYTES = 16,
        BLOCK_DMA_STRIDE = BLOCK_THREADS * DMA_BYTES,
        LDS_BYTES = 2 * (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(scalar_t),
    };

    static_assert(std::is_same_v<scalar_t, __half> || std::is_same_v<scalar_t, __bfloat16>,
                  "Interleave supports fp16 and bf16 inputs");
    static_assert(wmma_t::M == 16 && wmma_t::N == 16 && wmma_t::K == 32);
    static_assert(BLOCK_M > 0 && BLOCK_N > 0 && BLOCK_K >= 32 && (BLOCK_K & (BLOCK_K - 1)) == 0);
    static_assert(BLOCK_M_WARPS > 0 && BLOCK_N_WARPS > 0 && BLOCK_M_WARPS * BLOCK_N_WARPS <= 16);
    static_assert(WARP_M_STEPS >= 2 && BLOCK_M % (2 * BLOCK_M_WARPS * WARP_ATOM_M) == 0);
    static_assert(WARP_N_STEPS >= 2 && BLOCK_N % (2 * BLOCK_N_WARPS * WARP_ATOM_N) == 0);
    static_assert(16 * WARP_M_STEPS * WARP_N_STEPS <= 256, "Wave accumulators exceed 256 AGPRs");
    static_assert(LDS_BYTES <= 128 * 1024, "Two-slot tile exceeds 128 KiB LDS");
    static_assert(NUM_A_LOADS > 0 && VEC_SIZE * BLOCK_THREADS * NUM_A_LOADS == HALF_BLOCK_M * BLOCK_K);
    static_assert(NUM_B_LOADS > 0 && VEC_SIZE * BLOCK_THREADS * NUM_B_LOADS == HALF_BLOCK_N * BLOCK_K);
    static_assert(3 * NUM_A_LOADS + 4 * NUM_B_LOADS <= 63, "Seed DMA must fit the VM counter");

    PEAKGEMM_DEVICE_INLINE HgemmBlockTileInterleave(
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
        uint32_t half_m, uint32_t k_buffer, BufferResource &resource, uint32_t source_begin, uint32_t k_size, const swizzle_t &swizzle,
        uint32_t begin = 0, uint32_t end = NUM_A_LOADS) {
        const uint32_t shared_offset = (k_buffer * 2 + half_m) * HALF_BLOCK_M * BLOCK_K;
        const uint32_t shared_wave = shared_a_address_ + shared_offset * sizeof(scalar_t);
#pragma unroll
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t global_thread = BLOCK_THREADS * i + thread_;
            const uint32_t swizzled_offset = swizzle(global_thread * VEC_SIZE);
            const uint32_t physical_row = swizzled_offset / BLOCK_K;
            // Pack each wave's two local halves next to one another in M.
            const uint32_t logical_row = physical_row / WARP_M * (2 * WARP_M) + physical_row % WARP_M;
            const uint32_t source_offset = logical_row * k_size + swizzled_offset % BLOCK_K;
            raw_buffer_load_lds(resource, (SharedPointer) static_cast<uintptr_t>(shared_wave + i * BLOCK_DMA_STRIDE), DMA_BYTES,
                                (source_begin + source_offset) * sizeof(scalar_t), 0, 0, 0);
        }
    }

    PEAKGEMM_DEVICE_INLINE void copy_async_b(
        uint32_t half_n, uint32_t k_buffer, BufferResource &resource, uint32_t source_begin, uint32_t k_size, const swizzle_t &swizzle,
        uint32_t begin = 0, uint32_t end = NUM_B_LOADS) {
        const uint32_t shared_offset = (k_buffer * 2 + half_n) * HALF_BLOCK_N * BLOCK_K;
        const uint32_t shared_wave = shared_b_address_ + shared_offset * sizeof(scalar_t);
#pragma unroll
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t global_thread = BLOCK_THREADS * i + thread_;
            const uint32_t swizzled_offset = swizzle(global_thread * VEC_SIZE);
            const uint32_t physical_row = swizzled_offset / BLOCK_K;
            // B uses the same local-half mapping along N.
            const uint32_t logical_row = physical_row / WARP_N * (2 * WARP_N) + physical_row % WARP_N;
            const uint32_t source_offset = logical_row * k_size + swizzled_offset % BLOCK_K;
            raw_buffer_load_lds(resource, (SharedPointer) static_cast<uintptr_t>(shared_wave + i * BLOCK_DMA_STRIDE), DMA_BYTES,
                                (source_begin + source_offset) * sizeof(scalar_t), 0, 0, 0);
        }
    }

    template <uint32_t Buffer>
    PEAKGEMM_DEVICE_INLINE void load_matrix_a(
        scalar_t *shared, const swizzle_t &swizzle, uint32_t index) {
        wmma_t wmma;
        wmma.init(thread_ & WARP_MASK);
        const uint32_t warp_m = warp_ / BLOCK_N_WARPS * WARP_M;
        const uint32_t m = index % WARP_M_STEPS, k = index / WARP_M_STEPS;
        wmma.load_matrix_a(fragment_a_[Buffer][k][m], shared, warp_m + m * WARP_ATOM_M, k * WARP_ATOM_K, BLOCK_K, swizzle);
    }

    template <uint32_t Buffer>
    PEAKGEMM_DEVICE_INLINE void load_matrix_b(
        scalar_t *shared, const swizzle_t &swizzle, uint32_t index) {
        wmma_t wmma;
        wmma.init(thread_ & WARP_MASK);
        const uint32_t warp_n = warp_ % BLOCK_N_WARPS * WARP_N;
        const uint32_t n = index % WARP_N_STEPS, k = index / WARP_N_STEPS;
        wmma.load_matrix_b(fragment_b_[Buffer][k][n], shared, warp_n + n * WARP_ATOM_N, k * WARP_ATOM_K, BLOCK_K, swizzle);
    }

    template <uint32_t HalfM, uint32_t HalfN>
    PEAKGEMM_DEVICE_INLINE void consume(uint32_t index) {
        const wmma_t wmma;
        const uint32_t step = index / WARP_K_STEPS, k = index % WARP_K_STEPS;
        const uint32_t m = step / WARP_N_STEPS;
        const uint32_t n = step % WARP_N_STEPS;
        wmma(output_[HalfM][HalfN][m][n], fragment_a_[HalfM][k][m], fragment_b_[HalfN][k][n], output_[HalfM][HalfN][m][n]);
    }

    template <uint32_t HalfM, uint32_t HalfN>
    PEAKGEMM_DEVICE_INLINE void store_matrix(scalar_t *c, uint32_t block_m_idx, uint32_t block_n_idx, uint32_t n_size) {
        wmma_t wmma;
        wmma.init(thread_ & WARP_MASK);
        const uint32_t warp_m = (warp_ / BLOCK_N_WARPS * 2 + HalfM) * WARP_M;
        const uint32_t warp_n = (warp_ % BLOCK_N_WARPS * 2 + HalfN) * WARP_N;
#pragma unroll
        for (uint32_t m = 0; m < WARP_M_STEPS; ++m) {
#pragma unroll
            for (uint32_t n = 0; n < WARP_N_STEPS; ++n) {
                auto *destination = c + (block_m_idx * BLOCK_M + warp_m + m * WARP_ATOM_M) * n_size
                                    + block_n_idx * BLOCK_N + warp_n + n * WARP_ATOM_N;
                wmma.store_matrix(destination, n_size, output_[HalfM][HalfN][m][n]);
            }
        }
    }

private:
    uint32_t thread_;
    uint32_t warp_;
    uint32_t shared_a_address_;
    uint32_t shared_b_address_;
    FragmentAT fragment_a_[2][WARP_K_STEPS][WARP_M_STEPS];
    FragmentBT fragment_b_[2][WARP_K_STEPS][WARP_N_STEPS];
    FragmentCT output_[2][2][WARP_M_STEPS][WARP_N_STEPS];
};

template <typename scalar_t, uint32_t HALF_BLOCK_M, uint32_t HALF_BLOCK_N, uint32_t BLOCK_K>
struct alignas(16) HgemmSharedStorageInterleave {
    scalar_t a[2][2][HALF_BLOCK_M][BLOCK_K];
    scalar_t b[2][2][HALF_BLOCK_N][BLOCK_K];
};

template <typename scalar_t, typename wmma_t, typename swizzle_t, uint32_t BLOCK_K, uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t BLOCK_M_WARPS, uint32_t BLOCK_N_WARPS, uint32_t SWIZZLE_M>
__attribute__((amdgpu_waves_per_eu(1, 1),
               amdgpu_flat_work_group_size(BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE, BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE)))
__global__ void
hgemm_interleave_kernel(
    scalar_t *c, const scalar_t *a, const scalar_t *b, uint32_t m_size, uint32_t n_size, uint32_t k_size) {
    using BlockTile = HgemmBlockTileInterleave<scalar_t, wmma_t, swizzle_t, BLOCK_K, BLOCK_M, BLOCK_N, BLOCK_M_WARPS, BLOCK_N_WARPS>;
    constexpr uint32_t HALF_BLOCK_M = BlockTile::HALF_BLOCK_M;
    constexpr uint32_t HALF_BLOCK_N = BlockTile::HALF_BLOCK_N;
    const auto block_idx = core::block_swizzle<SWIZZLE_M>(blockIdx.x, m_size / BLOCK_M, n_size / BLOCK_N);
    const uint32_t block_m_idx = block_idx.m;
    const uint32_t block_n_idx = block_idx.n;
    uint32_t a_begin = block_m_idx * BLOCK_M * k_size;
    uint32_t b_begin = block_n_idx * BLOCK_N * k_size;
    const uint32_t a_end = a_begin + k_size;
    __shared__ HgemmSharedStorageInterleave<scalar_t, HALF_BLOCK_M, HALF_BLOCK_N, BLOCK_K> shared;
    const swizzle_t swizzle;
    BlockTile block_tile(threadIdx.x, &shared.a[0][0][0][0], &shared.b[0][0][0][0]);
    auto a_resource = make_buffer_resource(a);
    auto b_resource = make_buffer_resource(b);

// Whole-half copies for the prologue; one-instruction copies for overlap.
#define INTERLEAVE_LDG_A(M, K, FETCH) \
    block_tile.copy_async_a(M, K, a_resource, a_begin + (M) * BlockTile::WARP_M * k_size + ((FETCH) + (K)) * BLOCK_K, k_size, swizzle)
#define INTERLEAVE_LDG_B(N, K, FETCH) \
    block_tile.copy_async_b(N, K, b_resource, b_begin + (N) * BlockTile::WARP_N * k_size + ((FETCH) + (K)) * BLOCK_K, k_size, swizzle)
#define INTERLEAVE_LDG_A_ONE(M, K, FETCH, I) \
    block_tile.copy_async_a(M, K, a_resource, a_begin + (M) * BlockTile::WARP_M * k_size + ((FETCH) + (K)) * BLOCK_K, k_size, swizzle, I, (I) + 1)
#define INTERLEAVE_LDG_B_ONE(N, K, FETCH, I) \
    block_tile.copy_async_b(N, K, b_resource, b_begin + (N) * BlockTile::WARP_N * k_size + ((FETCH) + (K)) * BLOCK_K, k_size, swizzle, I, (I) + 1)
// Each operation emits one MFMA / LDS read. Hints constrain compiler scheduling;
// the explicit waitcnt and workgroup barriers below synchronize execution.
#define INTERLEAVE_LDMAT_A(M, K, I)                                              \
    do {                                                                         \
        block_tile.template load_matrix_a<M>(&shared.a[K][M][0][0], swizzle, I); \
        __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);                       \
    } while (false)
#define INTERLEAVE_LDMAT_B(N, K, I)                                              \
    do {                                                                         \
        block_tile.template load_matrix_b<N>(&shared.b[K][N][0][0], swizzle, I); \
        __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);                       \
    } while (false)
#define INTERLEAVE_CONSUME(M, N, I)                      \
    do {                                                 \
        block_tile.template consume<M, N>(I);            \
        __builtin_amdgcn_sched_group_barrier(0x8, 1, 0); \
    } while (false)

    constexpr uint32_t A_LOADS = BlockTile::NUM_A_LOADS, B_LOADS = BlockTile::NUM_B_LOADS;
    constexpr uint32_t A_FRAGS = BlockTile::NUM_A_FRAGMENTS, B_FRAGS = BlockTile::NUM_B_FRAGMENTS;
    constexpr uint32_t MMA = BlockTile::NUM_MFMA;
    INTERLEAVE_LDG_B(0, 0, 0);
    INTERLEAVE_LDG_A(0, 0, 0);
    INTERLEAVE_LDG_B(1, 0, 0);
    INTERLEAVE_LDG_A(1, 0, 0);
    schedule_barrier();
    INTERLEAVE_LDG_B(0, 1, 0);
    INTERLEAVE_LDG_A(0, 1, 0);
    INTERLEAVE_LDG_B(1, 1, 0);
    wait_memory_counters<B_LOADS, 0, true>();
#pragma unroll
    for (uint32_t i = 0; i < (A_FRAGS > B_FRAGS ? A_FRAGS : B_FRAGS); ++i) {
        if (i < B_FRAGS) INTERLEAVE_LDMAT_B(0, 0, i);
        if (i < A_FRAGS) INTERLEAVE_LDMAT_A(0, 0, i);
    }
    schedule_barrier();

    for (; a_begin < a_end - 2 * BLOCK_K; a_begin += 2 * BLOCK_K, b_begin += 2 * BLOCK_K) {
        wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
        INTERLEAVE_LDG_A(1, 1, 0);
        schedule_barrier();
        // Slot 0: C00.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(0, 0, i);
            if (i < B_FRAGS) INTERLEAVE_LDMAT_B(1, 0, i);
            if (i == MMA / 2 - 1) wait_memory_counters<A_LOADS + B_LOADS, 0, true>();
            if (int load = interleave_copy_index<MMA / 2, B_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_B_ONE(0, 0, 2, load);
        }
        wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
        // Slot 0: C01.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(0, 1, i);
            if (i < A_FRAGS) INTERLEAVE_LDMAT_A(1, 0, i);
            if (int load = interleave_copy_index<MMA / 4, A_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_A_ONE(0, 0, 2, load);
        }
        wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
        // Slot 0: C10.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(1, 0, i);
            if (i < A_FRAGS) INTERLEAVE_LDMAT_A(0, 1, i);
            if (int load = interleave_copy_index<MMA / 4, B_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_B_ONE(1, 0, 2, load);
            if (i == MMA - 1) wait_memory_counters<A_LOADS + 2 * B_LOADS, 0, true>();
        }
        // Slot 0: C11.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(1, 1, i);
            if (i < B_FRAGS) INTERLEAVE_LDMAT_B(0, 1, i);
            if (int load = interleave_copy_index<0, A_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_A_ONE(1, 0, 2, load);
        }
        wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
        // Slot 1: C00.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(0, 0, i);
            if (i < B_FRAGS) INTERLEAVE_LDMAT_B(1, 1, i);
            if (i == MMA / 2 - 1) wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0, true>();
            if (int load = interleave_copy_index<MMA / 2, B_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_B_ONE(0, 1, 2, load);
        }
        wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
        // Slot 1: C01.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(0, 1, i);
            if (i < A_FRAGS) INTERLEAVE_LDMAT_A(1, 1, i);
            if (int load = interleave_copy_index<MMA / 4, A_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_A_ONE(0, 1, 2, load);
        }
        wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
        // Slot 1: C10.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(1, 0, i);
            if (int load = interleave_copy_index<MMA / 4, B_LOADS, MMA>(i); load >= 0)
                INTERLEAVE_LDG_B_ONE(1, 1, 2, load);
            if (i == MMA - 1) wait_memory_counters<A_LOADS + 2 * B_LOADS, 0, true>();
        }
        // Slot 1: C11.
#pragma unroll
        for (uint32_t i = 0; i < MMA; ++i) {
            INTERLEAVE_CONSUME(1, 1, i);
            if (i < B_FRAGS) INTERLEAVE_LDMAT_B(0, 0, i);
            if (i >= B_FRAGS && i < A_FRAGS + B_FRAGS) INTERLEAVE_LDMAT_A(0, 0, i - B_FRAGS);
        }
    }

    // Final K pair: keep the same compute/LDS ordering, but issue no next-pair DMA.
    wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
    INTERLEAVE_LDG_A(1, 1, 0);
    schedule_barrier();
    // Slot 0: C00.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(0, 0, i);
        if (i < B_FRAGS) INTERLEAVE_LDMAT_B(1, 0, i);
        if (i == MMA / 2 - 1) wait_memory_counters<A_LOADS + B_LOADS, 0, true>();
    }
    wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
    // Slot 0: C01.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(0, 1, i);
        if (i < A_FRAGS) INTERLEAVE_LDMAT_A(1, 0, i);
    }
    wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
    // Slot 0: C10.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(1, 0, i);
        if (i < A_FRAGS) INTERLEAVE_LDMAT_A(0, 1, i);
        if (i == MMA - 1) wait_memory_counters<0, 0, true>();
    }
    // Slot 0: C11.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(1, 1, i);
        if (i < B_FRAGS) INTERLEAVE_LDMAT_B(0, 1, i);
    }
    wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
    // Slot 1: C00.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(0, 0, i);
        if (i < B_FRAGS) INTERLEAVE_LDMAT_B(1, 1, i);
        if (i == MMA / 2 - 1) wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0, true>();
    }
    wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
    // Slot 1: C01.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(0, 1, i);
        if (i < A_FRAGS) INTERLEAVE_LDMAT_A(1, 1, i);
    }
    wait_memory_counters<PEAKGEMM_WAITCNT_DEFAULT, 0>();
    // Slot 1: C10.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(1, 0, i);
        if (i == MMA - 1) wait_memory_counters<0, 0, true>();
    }
    // Slot 1: C11.
#pragma unroll
    for (uint32_t i = 0; i < MMA; ++i) {
        INTERLEAVE_CONSUME(1, 1, i);
    }
    wait_memory_counters<0, 0>();
    block_tile.template store_matrix<0, 0>(c, block_m_idx, block_n_idx, n_size);
    block_tile.template store_matrix<0, 1>(c, block_m_idx, block_n_idx, n_size);
    block_tile.template store_matrix<1, 0>(c, block_m_idx, block_n_idx, n_size);
    block_tile.template store_matrix<1, 1>(c, block_m_idx, block_n_idx, n_size);

#undef INTERLEAVE_LDG_A
#undef INTERLEAVE_LDG_B
#undef INTERLEAVE_LDG_A_ONE
#undef INTERLEAVE_LDG_B_ONE
#undef INTERLEAVE_LDMAT_A
#undef INTERLEAVE_LDMAT_B
#undef INTERLEAVE_CONSUME
}

// Requires gfx950 and full tiles. Tile geometry is compile-time; dimensions
// and pointer ranges are checked before launch. The pipeline has two LDS slots.
// Example: hgemm_interleave_gpu<T, 128, 256, 64, 2, 2>(a, b, c, m, n, k);
// M/N must be multiples of BLOCK_M/BLOCK_N; K must be a positive multiple of 2*BLOCK_K.
template <typename scalar_t, uint32_t BLOCK_M = 256, uint32_t BLOCK_N = 256, uint32_t BLOCK_K = 64, uint32_t BLOCK_M_WARPS = 2, uint32_t BLOCK_N_WARPS = 2>
void hgemm_interleave_gpu(const scalar_t *a, const scalar_t *b, scalar_t *c,
                          uint32_t m, uint32_t n, uint32_t k,
                          gpuStream_t stream = nullptr) {
    // Compiler-visible MFMA plus AGPR allocation, with no kernel-side MFMA specialization.
    using wmma_t = backend::WmmaDefault<scalar_t, float, true, true>;
    using swizzle_t = core::XorSwizzle<3, 3, 3>;
    using BlockTile = HgemmBlockTileInterleave<scalar_t, wmma_t, swizzle_t, BLOCK_K, BLOCK_M, BLOCK_N, BLOCK_M_WARPS, BLOCK_N_WARPS>;
    static_assert(std::is_same_v<scalar_t, __half> || std::is_same_v<scalar_t, __bfloat16>,
                  "Interleave supports only FP16/BF16");
    if (m == 0 || n == 0 || k == 0) {
        throw std::invalid_argument("Interleave dimensions must be positive");
    }
    if (m % BLOCK_M != 0 || n % BLOCK_N != 0 || k < 2 * BLOCK_K || k % (2 * BLOCK_K) != 0) {
        throw std::invalid_argument("Interleave requires M/N multiples of BLOCK_M/BLOCK_N and "
                                    "K a positive multiple of 2*BLOCK_K");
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
    const uint64_t blocks = uint64_t(m / BLOCK_M) * (n / BLOCK_N);
    if (blocks > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("Interleave grid exceeds uint32");
    }
    hgemm_interleave_kernel<scalar_t, wmma_t, swizzle_t, BLOCK_K, BLOCK_M, BLOCK_N, BLOCK_M_WARPS, BLOCK_N_WARPS, 0>
        <<<dim3(static_cast<uint32_t>(blocks)), BlockTile::BLOCK_THREADS, 0, stream>>>(c, a, b, m, n, k);
}

} // namespace peak_gemm::kernel
