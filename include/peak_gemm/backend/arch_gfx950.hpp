// reviewed: xytpai

#pragma once

#include <cstdint>
#include <type_traits>

#include "peak_gemm/core/config.hpp"
#include "peak_gemm/core/vector.hpp"

namespace peak_gemm::backend {

using floatx4_t = float __attribute__((__vector_size__(4 * sizeof(float))));
using fp16x8_t = __fp16 __attribute__((__vector_size__(8 * sizeof(__fp16))));
using bf16x8_t = __bf16 __attribute__((__vector_size__(8 * sizeof(__bf16))));

PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE floatx4_t mfma_f32_16x16x32_f16_agpr(
    fp16x8_t &lhs,
    fp16x8_t &rhs,
    floatx4_t &accumulator) {
    asm volatile(
        "v_mfma_f32_16x16x32_f16 %0, %1, %2, %0"
        : "+a"(accumulator)
        : "v"(lhs), "v"(rhs));
    return accumulator;
}

PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE floatx4_t mfma_f32_16x16x32_bf16_agpr(
    bf16x8_t &lhs,
    bf16x8_t &rhs,
    floatx4_t &accumulator) {
    asm volatile(
        "v_mfma_f32_16x16x32_bf16 %0, %1, %2, %0"
        : "+a"(accumulator)
        : "v"(lhs), "v"(rhs));
    return accumulator;
}

template <typename Scalar, typename Accumulator, bool UseAgpr = false, bool CompilerScheduled = false>
struct MfmaM16N16K32 {
    static constexpr uint32_t m = 16, n = 16, k = 32;
    enum : uint32_t { M = m,
                      N = n,
                      K = k };
    using FragmentAT = core::Vector<Scalar, 8>;
    using FragmentBT = core::Vector<Scalar, 8>;
    using FragmentCT = core::Vector<Accumulator, 4>;
    using ComputeT = Scalar;

    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void init(uint32_t lane) {
        lane_ = lane; // 0, 1, ..., warp_size - 1.
    }

    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void operator()(
        FragmentCT &destination,
        const FragmentAT &lhs,
        const FragmentBT &rhs,
        const FragmentCT &accumulator) const {
        auto *a = reinterpret_cast<uint32_t *>(const_cast<FragmentAT *>(&lhs));
        auto *b = reinterpret_cast<uint32_t *>(const_cast<FragmentBT *>(&rhs));
        const auto *c = reinterpret_cast<const Accumulator *>(&accumulator);
        if constexpr (std::is_same_v<Scalar, __half>) {
            if constexpr (UseAgpr && !CompilerScheduled) {
                mfma_f32_16x16x32_f16_agpr(
                    *reinterpret_cast<fp16x8_t *>(a),
                    *reinterpret_cast<fp16x8_t *>(b),
                    *reinterpret_cast<floatx4_t *>(const_cast<Accumulator *>(c)));
            } else {
                auto *d = reinterpret_cast<Accumulator *>(&destination);
                *reinterpret_cast<floatx4_t *>(d) =
                    __builtin_amdgcn_mfma_f32_16x16x32_f16(
                        *reinterpret_cast<const fp16x8_t *>(a),
                        *reinterpret_cast<const fp16x8_t *>(b),
                        *reinterpret_cast<const floatx4_t *>(c), 0, 0, 0);
            }
        } else if constexpr (UseAgpr && !CompilerScheduled) {
            mfma_f32_16x16x32_bf16_agpr(
                *reinterpret_cast<bf16x8_t *>(a),
                *reinterpret_cast<bf16x8_t *>(b),
                *reinterpret_cast<floatx4_t *>(const_cast<Accumulator *>(c)));
        } else {
            auto *d = reinterpret_cast<Accumulator *>(&destination);
            *reinterpret_cast<floatx4_t *>(d) =
                __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                    *reinterpret_cast<const bf16x8_t *>(a),
                    *reinterpret_cast<const bf16x8_t *>(b),
                    *reinterpret_cast<const floatx4_t *>(c), 0, 0, 0);
        }
        if constexpr (UseAgpr && CompilerScheduled) {
            // Keep MFMA visible to LLVM's dependency/hazard handling while
            // requesting AGPR allocation. The empty constraint emits no code.
            const auto value = *reinterpret_cast<const floatx4_t *>(&destination);
            asm volatile("" ::"a"(value));
        }
    }

    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void reset_fragment_c(
        FragmentCT &fragment, Accumulator value = 0) const {
        fragment.fill(value);
    }

    template <typename Fragment, typename Swizzle>
    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void load_matrix(
        Fragment &fragment,
        Scalar *base,
        uint32_t warp_row,
        uint32_t warp_column,
        uint32_t row_stride,
        const Swizzle &swizzle) const {
        const auto target_row = warp_row + lane_ % 16;
        const auto offset = swizzle(target_row * row_stride + warp_column + lane_ / 16 * 8);
        fragment = *reinterpret_cast<Fragment *>(base + offset);
    }

    template <typename Swizzle>
    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void load_matrix_a(
        FragmentAT &fragment, Scalar *base, uint32_t mma_m_begin,
        uint32_t mma_k_begin, uint32_t m_stride, const Swizzle &swizzle) const {
        load_matrix(fragment, base, mma_m_begin, mma_k_begin, m_stride, swizzle);
    }

    template <typename Swizzle>
    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void load_matrix_b(
        FragmentBT &fragment, Scalar *base, uint32_t mma_n_begin,
        uint32_t mma_k_begin, uint32_t n_stride, const Swizzle &swizzle) const {
        load_matrix(fragment, base, mma_n_begin, mma_k_begin, n_stride, swizzle);
    }

    PEAKGEMM_DEVICE PEAKGEMM_FORCEINLINE void store_matrix(
        Scalar *pointer, uint32_t m_stride, const FragmentCT &fragment) const {
        const auto x = lane_ % 16;
        const auto y = lane_ / 16 * 4;
#pragma unroll
        for (uint32_t index = 0; index < 4; ++index) {
            pointer[(y + index) * m_stride + x] =
                static_cast<Scalar>(fragment[index]);
        }
    }

private:
    uint32_t lane_ = 0;
};

template <typename Scalar, typename Accumulator, bool UseAgpr = false, bool CompilerScheduled = false>
using WmmaDefault = MfmaM16N16K32<Scalar, Accumulator, UseAgpr, CompilerScheduled>;

} // namespace peak_gemm::backend
