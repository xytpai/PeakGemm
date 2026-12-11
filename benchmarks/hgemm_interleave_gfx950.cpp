#if defined(__HIPCC__) && ROCM_TARGET == 950
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <random>
#include <cmath>
#include "peak_gemm/backend/runtime.hpp"
#include "peak_gemm/kernel/hgemm_interleave_gfx950.hpp"
#include "peak_gemm/kernel/hgemm_hti_gfx950.hpp"

#define H(x)                                                       \
    do {                                                           \
        auto e = (x);                                              \
        if (e != hipSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e)); \
            exit(2);                                               \
        }                                                          \
    } while (0)
#define R(x)                                         \
    do {                                             \
        auto e = (x);                                \
        if (e != rocblas_status_success) {           \
            fprintf(stderr, "%s: %d\n", #x, int(e)); \
            exit(3);                                 \
        }                                            \
    } while (0)
template <class T>
void run(int N, int K, int rounds, int iters) {
    size_t ni = size_t(N) * K, no = size_t(N) * N;
    std::vector<T> a(ni), b(ni), out(no), ref(no);
    std::mt19937 rng(2231);
    std::uniform_real_distribution<float> d(-1, 1);
    for (auto &v : a) v = T(d(rng));
    for (auto &v : b) v = T(d(rng));
    T *da, *db, *dc, *dr;
    H(hipMalloc(&da, ni * 2));
    H(hipMalloc(&db, ni * 2));
    H(hipMalloc(&dc, no * 2));
    H(hipMalloc(&dr, no * 2));
    H(hipMemcpy(da, a.data(), ni * 2, hipMemcpyHostToDevice));
    H(hipMemcpy(db, b.data(), ni * 2, hipMemcpyHostToDevice));
    hipStream_t stream;
    H(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    auto launch = [&](int mode) {
        if (mode == 0) peak_gemm::kernel::hgemm_hti_template<T, 256, 256, 64, 2, 4, 0, false>(da, db, dc, N, N, K, nullptr, stream);
        if (mode == 1) peak_gemm::kernel::hgemm_interleave_gpu<T>(da, db, dc, N, N, K, stream);
        H(hipGetLastError());
    };
    const char *names[] = {"hti", "interleave"};
    const char *dt = std::is_same_v<T, __half> ? "fp16" : "bf16";
    rocblas_handle h;
    R(rocblas_create_handle(&h));
    float alpha = 1, beta = 0;
    auto typ = std::is_same_v<T, __half> ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
    R(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, N, N, K, &alpha, db, typ, K, da, typ, K, &beta, dr, typ, N, dr, typ, N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    H(hipDeviceSynchronize());
    H(hipMemcpy(ref.data(), dr, no * 2, hipMemcpyDeviceToHost));
    for (int mode = 0; mode < 2; ++mode) {
        launch(mode);
        H(hipDeviceSynchronize());
        H(hipMemcpy(out.data(), dc, no * 2, hipMemcpyDeviceToHost));
        size_t bad = 0;
        double mx = 0, tol = (std::is_same_v<T, __half> ? .002 : .02) * sqrt(double(K));
        for (size_t i = 0; i < no; ++i) {
            double e = fabs(float(out[i]) - float(ref[i]));
            mx = std::max(mx, e);
            if (!std::isfinite(e) || e > tol) ++bad;
        }
        printf("CHECK,%s,%s,%d,%d,max_abs=%.9g,bad=%zu\n", names[mode], dt, N, K, mx, bad);
        fflush(stdout);
        if (bad) exit(4);
    }
    for (int i = 0; i < 600; ++i)
        for (int m = 0; m < 2; ++m) launch(m);
    H(hipDeviceSynchronize());
    hipGraph_t graphs[2]{};
    hipGraphExec_t execs[2]{};
#ifdef GRAPH_MODE
    for (int mode = 0; mode < 2; ++mode) {
        H(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        for (int i = 0; i < iters; ++i) launch(mode);
        H(hipStreamEndCapture(stream, &graphs[mode]));
        H(hipGraphInstantiate(&execs[mode], graphs[mode], nullptr, nullptr, 0));
    }
    for (int i = 0; i < 8; ++i)
        for (int m = 0; m < 2; ++m) H(hipGraphLaunch(execs[m], stream));
    H(hipDeviceSynchronize());
#endif
    printf("TIMING_BEGIN,%s,%d,%d\n", dt, N, K);
    fflush(stdout);
    hipEvent_t st, en;
    H(hipEventCreate(&st));
    H(hipEventCreate(&en));
    std::vector<double> ts[2];
    for (int r = 0; r < rounds; ++r)
        for (int j = 0; j < 2; ++j) {
            int m = (r & 1) ? 1 - j : j;
            H(hipEventRecord(st, stream));
#ifdef GRAPH_MODE
            H(hipGraphLaunch(execs[m], stream));
#else
            for (int i = 0; i < iters; ++i) launch(m);
#endif
            H(hipEventRecord(en, stream));
            H(hipEventSynchronize(en));
            float ms;
            H(hipEventElapsedTime(&ms, st, en));
            ts[m].push_back(ms / iters);
            printf("SAMPLE,%s,%s,%d,%d,%d,%.9f\n", names[m], dt, N, K, r, ms / iters);
        }
    for (int m = 0; m < 2; ++m) {
        auto &t = ts[m];
        std::sort(t.begin(), t.end());
        double med = t.size() % 2 ? t[t.size() / 2] : (t[t.size() / 2 - 1] + t[t.size() / 2]) / 2;
        printf("SUMMARY,%s,%s,%d,%d,median_ms=%.9f,p10_ms=%.9f,p90_ms=%.9f,tflops=%.3f\n", names[m], dt, N, K, med, t[t.size() / 10], t[t.size() * 9 / 10], 2. * N * N * K / med / 1e9);
    }
    printf("TIMING_END,%s\n", dt);
    fflush(stdout);
#ifdef GRAPH_MODE
    for (int m = 0; m < 2; ++m) {
        H(hipGraphExecDestroy(execs[m]));
        H(hipGraphDestroy(graphs[m]));
    }
#endif
    H(hipStreamDestroy(stream));
    H(hipEventDestroy(st));
    H(hipEventDestroy(en));
    H(hipFree(da));
    H(hipFree(db));
    H(hipFree(dc));
    H(hipFree(dr));
    R(rocblas_destroy_handle(h));
}
int main(int argc, char **argv) {
    int K = argc > 1 ? atoi(argv[1]) : 8192, t = argc > 2 ? atoi(argv[2]) : -1, r = argc > 3 ? atoi(argv[3]) : 13, i = argc > 4 ? atoi(argv[4]) : 80;
    int N = argc > 5 ? atoi(argv[5]) : 8192;
    if (N <= 0 || N % 256 || K < 128 || K % 128 || r < 1 || i < 1 || t < -1 || t > 1) {
        std::fprintf(stderr, "usage: bench [K>=128,multiple128] [dtype:-1=both,0=fp16,1=bf16] [rounds>0] [iterations>0] [N>0,multiple256]\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    int dev;
    H(hipGetDevice(&dev));
    H(hipGetDeviceProperties(&prop, dev));
    if (std::strncmp(prop.gcnArchName, "gfx950", 6) != 0 || (prop.gcnArchName[6] != ':' && prop.gcnArchName[6] != '\0')) {
        std::fprintf(stderr, "requires gfx950\n");
        return 1;
    }
    char bus[64];
    H(hipDeviceGetPCIBusId(bus, sizeof(bus), dev));
    printf("DEVICE,%s,%s,CU=%d,PCI=%s\n", prop.name, prop.gcnArchName, prop.multiProcessorCount, bus);
    if (t != 1) run<__half>(N, K, r, i);
    if (t != 0) run<__bfloat16>(N, K, r, i);
}

#else
#include <cstdio>
int main() {
    std::puts("[skip] requires ROCm gfx950");
}
#endif
