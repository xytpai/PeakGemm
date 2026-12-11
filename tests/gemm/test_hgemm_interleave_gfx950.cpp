#if defined(__HIPCC__) && ROCM_TARGET == 950

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "peak_gemm/kernel/hgemm_interleave_gfx950.hpp"
#include "peak_gemm/kernel/gemm_naive.hpp"
#include "peak_gemm/data.hpp"

namespace {
namespace kernel = peak_gemm::kernel;
using peak_gemm::Data;
constexpr auto gpu = peak_gemm::DataDevice::gpu;

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template <typename Function>
void rejects(const Function &function) {
    try {
        function();
    } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("expected invalid_argument before launch");
}

template <typename T>
void check_arguments() {
    // Invalid calls must be rejected on the host, without dereferencing pointers.
    const auto *a = reinterpret_cast<const T *>(uintptr_t(0x100000));
    const auto *b = reinterpret_cast<const T *>(uintptr_t(0x200000));
    auto *c = reinterpret_cast<T *>(uintptr_t(0x300000));
    auto call = [&](const T *pa, const T *pb, T *pc, uint32_t m, uint32_t n, uint32_t k) {
        kernel::hgemm_interleave_gpu(pa, pb, pc, m, n, k);
    };
    rejects([&] { call(a, b, c, 0, 256, 128); });
    rejects([&] { call(a, b, c, 256, 0, 128); });
    rejects([&] { call(a, b, c, 256, 256, 0); });
    rejects([&] { call(a, b, c, 255, 256, 128); });
    rejects([&] { call(a, b, c, 256, 257, 128); });
    rejects([&] { call(a, b, c, 256, 256, 64); });
    rejects([&] { call(a, b, c, 256, 256, 192); });
    rejects([&] { call(nullptr, b, c, 256, 256, 128); });
    rejects([&] { call(a, nullptr, c, 256, 256, 128); });
    rejects([&] { call(a, b, nullptr, 256, 256, 128); });
    rejects([&] { call(reinterpret_cast<const T *>(uintptr_t(0x100002)), b, c, 256, 256, 128); });
    rejects([&] { call(a, reinterpret_cast<const T *>(uintptr_t(0x200002)), c, 256, 256, 128); });
    rejects([&] { call(a, b, reinterpret_cast<T *>(uintptr_t(0x300002)), 256, 256, 128); });
    rejects([&] { call(a, b, const_cast<T *>(a), 256, 256, 128); });
    rejects([&] { call(a, b, reinterpret_cast<T *>(uintptr_t(0x200010)), 256, 256, 128); });
    rejects([&] { call(a, b, reinterpret_cast<T *>(uintptr_t(0x0ffff0)), 256, 256, 128); });
    rejects([&] { call(a, b, c, 65536, 65536, 128); });
    rejects([&] { call(a, b, c, 65536, 256, 65536); });
    rejects([&] { call(a, b, c, 256, 65536, 65536); });
    // Products near 2^64 must not wrap during byte-size checks.
    rejects([&] { call(a, b, c, 0xffffff00U, 0xffffff00U, 0xffffff80U); });
    const auto *top = reinterpret_cast<const T *>(std::numeric_limits<uintptr_t>::max() & ~uintptr_t(15));
    rejects([&] { call(top, b, c, 256, 256, 128); });
}

template <typename T>
void check_shape(uint32_t m, uint32_t n, uint32_t k, bool exact, hipStream_t stream) {
    constexpr size_t guard = 64; // preserves 16-byte alignment while testing nonzero offsets
    const size_t na = size_t(m) * k, nb = size_t(n) * k, nc = size_t(m) * n;
    std::vector<T> a(na + 2 * guard, T(123)), b(nb + 2 * guard, T(123));
    std::mt19937 rng(exact ? 731 : 12345);
    std::uniform_real_distribution<float> random(-1.0F, 1.0F);
    for (size_t i = guard; i < na + guard; ++i) a[i] = T(exact ? (int(rng() % 33) - 16) / 16.0F : random(rng));
    for (size_t i = guard; i < nb + guard; ++i) b[i] = T(exact ? (int(rng() % 33) - 16) / 16.0F : random(rng));

    Data<T> da({a.size()}, gpu), db({b.size()}, gpu), dc({nc + 2 * guard}, gpu), dr({nc}, gpu);
    check(hipMemcpy(da.data(), a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice));
    check(hipMemcpy(db.data(), b.data(), b.size() * sizeof(T), hipMemcpyHostToDevice));

    // Independent GPU reference: scalar float FMA loop, not the optimized HTI.
    kernel::gemm_naive_gpu(da.data() + guard, db.data() + guard, dr.data(), m, n, k, static_cast<const T *>(nullptr), stream);
    check(hipGetLastError());
    check(hipStreamSynchronize(stream));
    std::vector<T> reference(nc), actual(nc + 2 * guard);
    check(hipMemcpy(reference.data(), dr.data(), nc * sizeof(T), hipMemcpyDeviceToHost));

    auto launch = [&] {
        kernel::hgemm_interleave_gpu(da.data() + guard, db.data() + guard, dc.data() + guard, m, n, k, stream);
        check(hipGetLastError());
    };
    // Prove direct stream operation, then reuse the same allocations across graph replays.
    const double tolerance = (std::is_same_v<T, __half> ? 0.002 : 0.02) * std::sqrt(double(k));
    auto validate = [&] {
        check(hipStreamSynchronize(stream));
        check(hipMemcpy(actual.data(), dc.data(), actual.size() * sizeof(T), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < guard; ++i) {
            if (float(actual[i]) != 123 || float(actual[nc + guard + i]) != 123)
                throw std::runtime_error("output guard overwritten");
        }
        double maximum = 0;
        for (size_t i = 0; i < nc; ++i) {
            const double error = std::abs(double(float(actual[guard + i])) - float(reference[i]));
            if (!std::isfinite(error) || error > tolerance || (exact && error != 0))
                throw std::runtime_error("interleave/reference mismatch");
            maximum = std::max(maximum, error);
        }
        // CPU double dot products provide a separate accumulation oracle.
        for (int sample = 0; sample < 32; ++sample) {
            const uint32_t row = rng() % m, column = rng() % n;
            double sum = 0;
            for (uint32_t q = 0; q < k; ++q)
                sum += double(float(a[guard + size_t(row) * k + q])) * float(b[guard + size_t(column) * k + q]);
            const double error = std::abs(double(float(actual[guard + size_t(row) * n + column])) - float(T(sum)));
            if (!std::isfinite(error) || error > tolerance || (exact && error != 0))
                throw std::runtime_error("interleave/CPU mismatch");
        }
        return maximum;
    };

    dc.fill(T(123));
    launch();
    double maximum = validate();
    hipGraph_t graph;
    hipGraphExec_t executable;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < 16; ++i) launch();
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int repeat = 0; repeat < 3; ++repeat) {
        dc.fill(T(123));
        check(hipGraphLaunch(executable, stream));
        maximum = std::max(maximum, validate());
    }
    check(hipGraphExecDestroy(executable));
    check(hipGraphDestroy(graph));
    std::vector<T> copied_a(a.size()), copied_b(b.size());
    check(hipMemcpy(copied_a.data(), da.data(), a.size() * sizeof(T), hipMemcpyDeviceToHost));
    check(hipMemcpy(copied_b.data(), db.data(), b.size() * sizeof(T), hipMemcpyDeviceToHost));
    if (std::memcmp(a.data(), copied_a.data(), a.size() * sizeof(T)) != 0 || std::memcmp(b.data(), copied_b.data(), b.size() * sizeof(T)) != 0)
        throw std::runtime_error("input modified");
    std::printf("pass %s %ux%ux%u exact=%d max_abs=%g direct+graph guards+CPU\n",
                std::is_same_v<T, __half> ? "fp16" : "bf16", m, n, k, exact, maximum);
}

template <typename T>
void suite(hipStream_t stream) {
    check_arguments<T>();
    for (const auto shape : std::vector<std::array<uint32_t, 3>>{
             {256, 256, 128}, {256, 512, 256}, {512, 256, 384}, {512, 512, 512}, {512, 768, 640}, {768, 512, 768}, {1024, 768, 1152}, {1024, 1024, 1024}, {256, 256, 8192}, {256, 256, 16384}}) {
        for (bool exact : {false, true}) check_shape<T>(shape[0], shape[1], shape[2], exact, stream);
    }
}
} // namespace

int main() {
    try {
        int device;
        check(hipGetDevice(&device));
        hipDeviceProp_t properties{};
        check(hipGetDeviceProperties(&properties, device));
        if (std::strncmp(properties.gcnArchName, "gfx950", 6) != 0 || (properties.gcnArchName[6] != ':' && properties.gcnArchName[6] != '\0')) {
            std::puts("[skip] unsupported GPU architecture");
            return 0;
        }
        hipStream_t stream;
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        suite<__half>(stream);
        suite<__bfloat16>(stream);
        check(hipStreamDestroy(stream));
        std::puts("ok");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

#else
#include <cstdio>
int main() {
    std::puts("[skip] requires ROCm gfx950");
}
#endif
