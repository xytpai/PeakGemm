#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "peak_gemm/backend/runtime.hpp"
#include "peak_gemm/backend/arch_gfx950.hpp"
#include "peak_gemm/kernel/hgemm_gfx950.hpp"

namespace peak_gemm::kernel {

// C[M,N] = A[M,K] * B[N,K]^T, FP16/BF16 input/output, FP32 AGPR accumulation.
// Two LDS slots, no wave-group phases. Each wave owns four adjacent quadrants
// and traverses C00 -> C01 -> C10 -> C11. Tile/wave parameters remain compile-time.
// Ordinary unrolled C++ interleaves MFMA and independent prefetches; only the
// pipeline boundaries use scheduling fences and runtime waits/barriers.

template <typename scalar_t, int BLOCK_M, int BLOCK_N, int BLOCK_K, int BLOCK_M_WARPS, int BLOCK_N_WARPS>
class HgemmBlockTileInterleave {
public:
    using wmma_t = backend::WmmaDefault<scalar_t, float, true>;
    using swizzle_t = core::XorSwizzle<3, 3, 3>;
    // Packed input bits are shared by FP16 and BF16; conversion is at MFMA.
    using FragmentAT = backend::fp16x8_t;
    using FragmentBT = backend::fp16x8_t;
    using FragmentCT = backend::floatx4_t;
    using SharedVector = FragmentCT __attribute__((address_space(3)));
    // Geometry follows the same BLOCK_*/WARP_* convention as the HTI kernel.
    static constexpr int WARP_ATOM_M = wmma_t::M, WARP_ATOM_N = wmma_t::N, WARP_ATOM_K = wmma_t::K;
    static constexpr int HALF_BLOCK_M = BLOCK_M / 2, HALF_BLOCK_N = BLOCK_N / 2;
    // Keep byte-offset arithmetic 32-bit, matching the buffer/LDS interfaces.
    static constexpr int ELEMENT_BYTES = sizeof(scalar_t);
    static constexpr int DMA_BYTES = 16, VEC_SIZE = DMA_BYTES / ELEMENT_BYTES;

    static_assert(BLOCK_M > 0 && BLOCK_N > 0 && BLOCK_K >= 32 && (BLOCK_K & (BLOCK_K - 1)) == 0,
                  "Positive M/N tiles and power-of-two BLOCK_K >= 32 required");
    static_assert(BLOCK_M_WARPS > 0 && BLOCK_N_WARPS > 0 && BLOCK_M_WARPS * BLOCK_N_WARPS <= 16, "Wave grid requires 1..16 waves");
    static_assert(BLOCK_M % (32 * BLOCK_M_WARPS) == 0 && BLOCK_N % (32 * BLOCK_N_WARPS) == 0,
                  "Each wave quadrant must be a multiple of 16x16");
    static constexpr int BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE;
    static constexpr int WARP_M_STEPS = HALF_BLOCK_M / BLOCK_M_WARPS / WARP_ATOM_M;
    static constexpr int WARP_N_STEPS = HALF_BLOCK_N / BLOCK_N_WARPS / WARP_ATOM_N;
    static constexpr int WARP_K_STEPS = BLOCK_K / WARP_ATOM_K;
    static constexpr int WARP_M = WARP_M_STEPS * WARP_ATOM_M, WARP_N = WARP_N_STEPS * WARP_ATOM_N;
    static constexpr int HALF_A_BYTES = HALF_BLOCK_M * BLOCK_K * ELEMENT_BYTES;
    static constexpr int HALF_B_BYTES = HALF_BLOCK_N * BLOCK_K * ELEMENT_BYTES;
    static constexpr int LDS_BYTES = 4 * (HALF_A_BYTES + HALF_B_BYTES), BLOCK_DMA_STRIDE = BLOCK_THREADS * DMA_BYTES;
    static constexpr int NUM_A_LOADS = HALF_A_BYTES / BLOCK_DMA_STRIDE, NUM_B_LOADS = HALF_B_BYTES / BLOCK_DMA_STRIDE;
    static constexpr int NUM_A_FRAGMENTS = WARP_M_STEPS * WARP_K_STEPS, NUM_B_FRAGMENTS = WARP_N_STEPS * WARP_K_STEPS;
    static constexpr int NUM_MFMA = WARP_M_STEPS * WARP_N_STEPS * WARP_K_STEPS;
    static_assert(WARP_M_STEPS >= 2 && WARP_N_STEPS >= 2, "Wave quadrants must be at least 32x32");
    static_assert(16 * WARP_M_STEPS * WARP_N_STEPS <= 256, "Wave accumulators exceed 256 AGPRs");
    static_assert(LDS_BYTES <= 128 * 1024, "Two-slot tile exceeds gfx950's 128 KiB LDS");
    static_assert(HALF_A_BYTES % BLOCK_DMA_STRIDE == 0 && HALF_B_BYTES % BLOCK_DMA_STRIDE == 0,
                  "Each half must contain whole cooperative DMA rounds");
    static_assert(NUM_A_LOADS > 0 && NUM_B_LOADS > 0 && 3 * NUM_A_LOADS + 4 * NUM_B_LOADS <= 63,
                  "Seven seeded halves must fit the 6-bit VM counter");
    static_assert(NUM_B_FRAGMENTS <= NUM_MFMA / 2 && NUM_A_FRAGMENTS + NUM_B_FRAGMENTS <= NUM_MFMA && NUM_B_LOADS <= NUM_MFMA / 2 && NUM_A_LOADS <= NUM_MFMA - NUM_MFMA / 4,
                  "Fragment prefetch and DMA must fit their compute windows");
    // Keep the measured default instruction form; compiler-visible MFMA is
    // needed for safe dependency handling with other register/fragment layouts.
    static constexpr bool USE_BACKEND_MFMA = BLOCK_M == 256 && BLOCK_N == 256 && BLOCK_K == 64 && BLOCK_M_WARPS == 2 && BLOCK_N_WARPS == 2;

    PEAKGEMM_DEVICE_INLINE HgemmBlockTileInterleave(uint32_t thread, scalar_t *shared_a, scalar_t *shared_b,
                                                    uint32_t a_begin, uint32_t b_begin, uint32_t k_size) {
        const uint32_t warp = thread / WARP_SIZE, lane = thread % WARP_SIZE;
        const swizzle_t swizzle;
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
            const uint32_t shared_address =
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(operand ? shared_b : shared_a));
            const uint32_t warp_offset = (operand ? warp % BLOCK_N_WARPS * WARP_N_STEPS : warp / BLOCK_N_WARPS * WARP_M_STEPS) * WARP_ATOM_M;
            shared_copy_address_[operand] = __builtin_amdgcn_readfirstlane(shared_address + warp * WARP_SIZE * DMA_BYTES);
#pragma unroll
            for (int k = 0; k < WARP_K_STEPS; ++k) {
                const uint32_t fragment_offset =
                    (warp_offset + lane % WARP_ATOM_M) * BLOCK_K + k * WARP_ATOM_K + lane / WARP_ATOM_M * VEC_SIZE;
                shared_fragment_address_[operand][k] = shared_address + ELEMENT_BYTES * swizzle(fragment_offset);
            }
#pragma unroll
            for (int i = 0; i < (operand ? NUM_B_LOADS : NUM_A_LOADS); ++i) {
                const uint32_t swizzled_offset = swizzle((thread + i * BLOCK_THREADS) * VEC_SIZE);
                const uint32_t physical_row = swizzled_offset / BLOCK_K;
                const uint32_t warp_rows = operand ? WARP_N : WARP_M;
                // Each LDS half packs one local half from each wave-row/column.
                const uint32_t logical_row = physical_row / warp_rows * (2 * warp_rows) + physical_row % warp_rows;
                global_offset_[operand][0][i] =
                    ((operand ? b_begin : a_begin) + logical_row * k_size + swizzled_offset % BLOCK_K) * ELEMENT_BYTES;
                global_offset_[operand][1][i] = global_offset_[operand][0][i] + k_size * warp_rows * ELEMENT_BYTES;
            }
        }
    }

    // lgkmcnt(0), expcnt=max; VM=63 leaves DMA outstanding.
    // sched_barrier is only a compiler fence; waitcnt/barrier synchronize GPU work.
    template <int VM = 63, bool Barrier = false>
    PEAKGEMM_DEVICE_INLINE static void wait_for_memory() {
        schedule_barrier();
        __builtin_amdgcn_s_waitcnt((VM & 15) | 0x70 | ((VM & 48) << 10));
        if constexpr (Barrier) __builtin_amdgcn_s_barrier();
        schedule_barrier();
    }

    template <int HalfM, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void copy_async_a(BufferResource &resource, uint32_t k_offset) {
        copy_async<0, HalfM, KBuffer>(resource, k_offset);
    }

    template <int HalfN, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void copy_async_b(BufferResource &resource, uint32_t k_offset) {
        copy_async<1, HalfN, KBuffer>(resource, k_offset);
    }

    template <int HalfM, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void load_matrix_a(int fragment_index) {
        load_matrix<0, HalfM, KBuffer>(fragment_index);
    }

    template <int HalfN, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void load_matrix_b(int fragment_index) {
        load_matrix<1, HalfN, KBuffer>(fragment_index);
    }

    // Consume one quadrant while prefetching independent fragments and DMA.
    // IsTail disables the next pair's global loads, not this pair's LDS reads.
    template <int HalfM, int HalfN, int KBuffer, bool IsTail>
    PEAKGEMM_DEVICE_INLINE void consume(BufferResource &a_resource, BufferResource &b_resource, uint32_t k_offset) {
        constexpr int Quadrant = HalfM * 2 + HalfN;
#pragma unroll
        for (int i = 0; i < NUM_MFMA; ++i) {
            const int mn_step = i / WARP_K_STEPS, k = i % WARP_K_STEPS;
            const int m = Quadrant < 2 ? mn_step % WARP_M_STEPS : mn_step / WARP_N_STEPS;
            const int n = Quadrant < 2 ? mn_step / WARP_M_STEPS : mn_step % WARP_N_STEPS;
            auto fragment_a = fragment_a_[HalfM][k][m], fragment_b = fragment_b_[HalfN][k][n];
            auto accumulator = output_[HalfM][HalfN][m][n];
            if constexpr (std::is_same_v<scalar_t, __half>) {
                if constexpr (USE_BACKEND_MFMA)
                    accumulator = backend::mfma_f32_16x16x32_f16_agpr(fragment_a, fragment_b, accumulator);
                else
                    accumulator = __builtin_amdgcn_mfma_f32_16x16x32_f16(fragment_a, fragment_b, accumulator, 0, 0, 0);
            } else {
                auto bfloat_a = __builtin_bit_cast(backend::bf16x8_t, fragment_a), bfloat_b = __builtin_bit_cast(backend::bf16x8_t, fragment_b);
                if constexpr (USE_BACKEND_MFMA)
                    accumulator = backend::mfma_f32_16x16x32_bf16_agpr(bfloat_a, bfloat_b, accumulator);
                else
                    accumulator = __builtin_amdgcn_mfma_f32_16x16x32_bf16(bfloat_a, bfloat_b, accumulator, 0, 0, 0);
            }
            // Empty constraint emits no instruction; keep builtin results in AGPRs.
            if constexpr (!USE_BACKEND_MFMA) asm volatile("" ::"a"(accumulator));
            output_[HalfM][HalfN][m][n] = accumulator;

            // Local half order (slot 0 shown): C00 -> B01, C01 -> A01,
            // C10 -> A10, C11 -> B10. Slot 1 seeds the next pair at C11.
            if constexpr (HalfM == 0 && HalfN == 0) {
                if (i < NUM_B_FRAGMENTS) load_matrix_b<1, KBuffer>(i);
            }
            if constexpr (HalfM == 0 && HalfN == 1) {
                if (i < NUM_A_FRAGMENTS) load_matrix_a<1, KBuffer>(i);
            }
            if constexpr (HalfM == 1 && KBuffer == 0) {
                if constexpr (HalfN == 0) {
                    if (i < NUM_A_FRAGMENTS) load_matrix_a<0, 1>(i);
                } else {
                    if (i < NUM_B_FRAGMENTS) load_matrix_b<0, 1>(i);
                }
            }
            if (Quadrant == 3 && KBuffer == 1 && !IsTail && i < NUM_A_FRAGMENTS + NUM_B_FRAGMENTS) {
                if (i < NUM_B_FRAGMENTS)
                    load_matrix_b<0, 0>(i);
                else
                    load_matrix_a<0, 0>(i - NUM_B_FRAGMENTS);
            }
            if (Quadrant == 0 && i == NUM_MFMA / 2 - 1) wait_for_memory<KBuffer == 0 ? NUM_A_LOADS + NUM_B_LOADS : 63, true>();
            constexpr int first = Quadrant == 0 ? NUM_MFMA / 2 : (Quadrant == 3 ? 0 : NUM_MFMA / 4);
            constexpr int copies = HalfN ? NUM_A_LOADS : NUM_B_LOADS;
            constexpr int spacing = NUM_MFMA - first >= 2 * copies ? 2 : 1;
            // Suggest early DMA without constraining per-instruction issue order.
            if (!IsTail && !(Quadrant == 3 && KBuffer == 1) && i >= first && i < first + spacing * copies && (i - first) % spacing == 0)
                copy_async<1 - HalfN, HalfM, KBuffer>(HalfN ? a_resource : b_resource, k_offset + (KBuffer + 2) * BLOCK_K * ELEMENT_BYTES, (i - first) / spacing);
            if (Quadrant == 2 && i == NUM_MFMA - 1) wait_for_memory<IsTail ? 0 : NUM_A_LOADS + 2 * NUM_B_LOADS, true>();
        }
    }

    template <int KBuffer, bool IsTail>
    PEAKGEMM_DEVICE_INLINE void consume_tile(BufferResource &a_resource, BufferResource &b_resource, uint32_t k_offset) {
        consume<0, 0, KBuffer, IsTail>(a_resource, b_resource, k_offset);
        wait_for_memory<>();
        consume<0, 1, KBuffer, IsTail>(a_resource, b_resource, k_offset);
        wait_for_memory<>();
        consume<1, 0, KBuffer, IsTail>(a_resource, b_resource, k_offset);
        consume<1, 1, KBuffer, IsTail>(a_resource, b_resource, k_offset);
    }

    template <bool IsTail>
    PEAKGEMM_DEVICE_INLINE void consume_pair(BufferResource &a_resource, BufferResource &b_resource, uint32_t k_offset) {
        wait_for_memory<>();
        copy_async_a<1, 1>(a_resource, k_offset + BLOCK_K * ELEMENT_BYTES);
        schedule_barrier();
        consume_tile<0, IsTail>(a_resource, b_resource, k_offset);
        wait_for_memory<>();
        consume_tile<1, IsTail>(a_resource, b_resource, k_offset);
    }

    PEAKGEMM_DEVICE_INLINE void store_matrix(scalar_t *c, uint32_t block_m_idx, uint32_t block_n_idx, uint32_t n_size) {
        const uint32_t warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
#pragma unroll
        for (int hm = 0; hm < 2; ++hm)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int m = 0; m < WARP_M_STEPS; ++m)
#pragma unroll
                    for (int n = 0; n < WARP_N_STEPS; ++n)
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const uint32_t row = block_m_idx * BLOCK_M + (warp / BLOCK_N_WARPS * 2 + hm) * WARP_M + m * 16 + lane / 16 * 4 + r;
                            const uint32_t col = block_n_idx * BLOCK_N + (warp % BLOCK_N_WARPS * 2 + hn) * WARP_N + n * 16 + lane % 16;
                            c[row * n_size + col] = static_cast<scalar_t>(output_[hm][hn][m][n][r]);
                        }
    }

private:
    // Operand: 0=A, 1=B; NUM_A_LOADS/NUM_B_LOADS cooperative 16-byte-per-lane instructions / half.
    template <int Operand, int Half, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void copy_async(BufferResource &resource, uint32_t k_offset, int load_index) {
        constexpr uint32_t shared_offset = (KBuffer * 2 + Half) * (Operand ? HALF_B_BYTES : HALF_A_BYTES);
        const uint32_t shared_wave = shared_copy_address_[Operand] + shared_offset + load_index * BLOCK_DMA_STRIDE;
        raw_buffer_load_lds(resource, (SharedPointer) static_cast<uintptr_t>(shared_wave), DMA_BYTES,
                            global_offset_[Operand][Half][load_index], __builtin_amdgcn_readfirstlane(k_offset), 0, 0);
    }

    template <int Operand, int Half, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void copy_async(BufferResource &resource, uint32_t k_offset) {
#pragma unroll
        for (int i = 0; i < (Operand ? NUM_B_LOADS : NUM_A_LOADS); ++i) copy_async<Operand, Half, KBuffer>(resource, k_offset, i);
    }

    template <int Operand, int Half, int KBuffer>
    PEAKGEMM_DEVICE_INLINE void load_matrix(int fragment_index) {
        constexpr int atoms = Operand ? WARP_N_STEPS : WARP_M_STEPS;
        const int k = fragment_index / atoms, atom = fragment_index % atoms;
        const uint32_t shared_offset = (KBuffer * 2 + Half) * (Operand ? HALF_B_BYTES : HALF_A_BYTES)
                                       + atom * WARP_ATOM_M * BLOCK_K * ELEMENT_BYTES;
        const auto *source = reinterpret_cast<SharedVector *>(static_cast<uintptr_t>(shared_fragment_address_[Operand][k] + shared_offset));
        const FragmentCT value = *source;
        if constexpr (Operand == 0)
            fragment_a_[Half][k][atom] = __builtin_bit_cast(FragmentAT, value);
        else
            fragment_b_[Half][k][atom] = __builtin_bit_cast(FragmentBT, value);
    }

    FragmentAT fragment_a_[2][WARP_K_STEPS][WARP_M_STEPS];
    FragmentBT fragment_b_[2][WARP_K_STEPS][WARP_N_STEPS];
    FragmentCT output_[2][2][WARP_M_STEPS][WARP_N_STEPS]{};
    uint32_t global_offset_[2][2][NUM_A_LOADS > NUM_B_LOADS ? NUM_A_LOADS : NUM_B_LOADS];
    uint32_t shared_copy_address_[2];
    uint32_t shared_fragment_address_[2][WARP_K_STEPS];
};

template <typename scalar_t, int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct alignas(16) HgemmSharedStorageInterleave {
    scalar_t a[2][2][BLOCK_M / 2][BLOCK_K];
    scalar_t b[2][2][BLOCK_N / 2][BLOCK_K];
};

template <typename scalar_t, int BLOCK_M, int BLOCK_N, int BLOCK_K, int BLOCK_M_WARPS, int BLOCK_N_WARPS>
__attribute__((amdgpu_waves_per_eu(1, 1),
               amdgpu_flat_work_group_size(BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE,
                                           BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE)))
__global__ void
hgemm_interleave_kernel(
    scalar_t *c, const scalar_t *a, const scalar_t *b, uint32_t n_size, uint32_t k_size) {
    using BlockTile = HgemmBlockTileInterleave<scalar_t, BLOCK_M, BLOCK_N, BLOCK_K, BLOCK_M_WARPS, BLOCK_N_WARPS>;
    constexpr int ELEMENT_BYTES = sizeof(scalar_t);
    __shared__ HgemmSharedStorageInterleave<scalar_t, BLOCK_M, BLOCK_N, BLOCK_K> shared;
    const uint32_t block_m_idx = blockIdx.x / (n_size / BLOCK_N);
    const uint32_t block_n_idx = blockIdx.x % (n_size / BLOCK_N);
    BlockTile block_tile(threadIdx.x, &shared.a[0][0][0][0], &shared.b[0][0][0][0],
                         block_m_idx * BLOCK_M * k_size, block_n_idx * BLOCK_N * k_size, k_size);
    auto a_resource = make_buffer_resource(a), b_resource = make_buffer_resource(b);
    // Prologue: seed seven halves; consume_pair() issues the eighth (This A11).
    // Wait past the last B1 before loading the initial A00/B00 fragments.
    // C10 leaves next B0/A0/B1 (NUM_A_LOADS+2*NUM_B_LOADS) in flight; next C00's
    // wait(NUM_A_LOADS+NUM_B_LOADS) completes B0/A0 after This A11 has been issued.
    block_tile.template copy_async_b<0, 0>(b_resource, 0);
    block_tile.template copy_async_a<0, 0>(a_resource, 0);
    block_tile.template copy_async_b<1, 0>(b_resource, 0);
    block_tile.template copy_async_a<1, 0>(a_resource, 0);
    schedule_barrier();
    block_tile.template copy_async_b<0, 1>(b_resource, BLOCK_K * ELEMENT_BYTES);
    block_tile.template copy_async_a<0, 1>(a_resource, BLOCK_K * ELEMENT_BYTES);
    block_tile.template copy_async_b<1, 1>(b_resource, BLOCK_K * ELEMENT_BYTES);
    block_tile.template wait_for_memory<BlockTile::NUM_B_LOADS, true>();
#pragma unroll
    for (int i = 0; i < (BlockTile::NUM_A_FRAGMENTS > BlockTile::NUM_B_FRAGMENTS ? BlockTile::NUM_A_FRAGMENTS : BlockTile::NUM_B_FRAGMENTS); ++i) {
        if (i < BlockTile::NUM_B_FRAGMENTS) block_tile.template load_matrix_b<0, 0>(i);
        if (i < BlockTile::NUM_A_FRAGMENTS) block_tile.template load_matrix_a<0, 0>(i);
    }
    schedule_barrier();
    // Main loop consumes two K tiles; the final pair suppresses future DMA.
    for (uint32_t k_offset = 0; k_offset < (k_size - 2 * BLOCK_K) * ELEMENT_BYTES; k_offset += 2 * BLOCK_K * ELEMENT_BYTES) {
        block_tile.template consume_pair<false>(a_resource, b_resource, k_offset);
    }
    block_tile.template consume_pair<true>(a_resource, b_resource, (k_size - 2 * BLOCK_K) * ELEMENT_BYTES);
    block_tile.template wait_for_memory<0>();
    // Retire the default inline MFMA before AGPR -> VGPR conversion.
    // Builtin variants let the compiler insert the required hazard waits.
    if constexpr (BlockTile::USE_BACKEND_MFMA) asm volatile("s_nop 15\n\ts_nop 15");
    schedule_barrier();
    block_tile.store_matrix(c, block_m_idx, block_n_idx, n_size);
}

// Requires gfx950 and full tiles. Tile geometry is compile-time; dimensions
// and pointer ranges are checked before launch. The pipeline has two LDS slots.
// Example: hgemm_interleave_gpu<T, 128, 256, 64, 2, 2>(a, b, c, m, n, k);
// M/N must be multiples of BLOCK_M/BLOCK_N; K must be a positive multiple of 2*BLOCK_K.
template <typename scalar_t, int BLOCK_M = 256, int BLOCK_N = 256, int BLOCK_K = 64, int BLOCK_M_WARPS = 2, int BLOCK_N_WARPS = 2>
void hgemm_interleave_gpu(const scalar_t *a, const scalar_t *b, scalar_t *c,
                          uint32_t m, uint32_t n, uint32_t k,
                          gpuStream_t stream = nullptr) {
    using BlockTile = HgemmBlockTileInterleave<scalar_t, BLOCK_M, BLOCK_N, BLOCK_K, BLOCK_M_WARPS, BLOCK_N_WARPS>;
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
    hgemm_interleave_kernel<scalar_t, BLOCK_M, BLOCK_N, BLOCK_K, BLOCK_M_WARPS, BLOCK_N_WARPS>
        <<<dim3(static_cast<uint32_t>(blocks)), BlockTile::BLOCK_THREADS, 0, stream>>>(c, a, b, n, k);
}

} // namespace peak_gemm::kernel
