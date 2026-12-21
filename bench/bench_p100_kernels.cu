// bench/bench_p100_kernels.cu - Low-VRAM (<32 MiB) Tesla P100 (sm_60) microbenchmark for p100-kit kernels.
#include "p100_kit/p100_gguf_dot.cuh"
#include "p100_kit/p100_planar.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CK(expr)                                                                                \
    do {                                                                                             \
        cudaError_t _e = (expr);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,          \
                         cudaGetErrorString(_e));                                                    \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

template <typename Fn>
static double time_ms(Fn&& fn, int warmup = 10, int iters = 50) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CUDA_CK(cudaEventCreate(&t0));
    CUDA_CK(cudaEventCreate(&t1));
    CUDA_CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CK(cudaEventRecord(t1));
    CUDA_CK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CK(cudaEventDestroy(t0));
    CUDA_CK(cudaEventDestroy(t1));
    return static_cast<double>(ms) / iters;
}

template <int TYPE>
static void bench_mmvq(const char* name, int N, int K, int M) {
    const std::size_t wbytes = static_cast<std::size_t>(N) * p100::gguf::row_bytes(TYPE, K);
    const std::size_t xbytes = static_cast<std::size_t>(M) * (K / 32) * sizeof(p100::gguf::Q81Block);
    const std::size_t ybytes = static_cast<std::size_t>(M) * N * sizeof(float);
    void *d_w = nullptr, *d_x = nullptr;
    float* d_y = nullptr;
    CUDA_CK(cudaMalloc(&d_w, wbytes));
    CUDA_CK(cudaMalloc(&d_x, xbytes));
    CUDA_CK(cudaMalloc(&d_y, ybytes));
    CUDA_CK(cudaMemset(d_w, 0x11, wbytes));
    CUDA_CK(cudaMemset(d_x, 0x11, xbytes));

    const double ms = time_ms([&] {
        p100::gguf::launch_mmvq<TYPE>(d_w, d_x, d_y, K, N, M, 224, nullptr);
    });
    const double gbps = (static_cast<double>(wbytes + xbytes + ybytes) / 1e9) / (ms / 1e3);
    std::printf("  %-14s %4dx%4d M=%d : %7.3f ms  (%6.1f GB/s)\n", name, N, K, M, ms, gbps);

    CUDA_CK(cudaFree(d_w));
    CUDA_CK(cudaFree(d_x));
    CUDA_CK(cudaFree(d_y));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("p100-kit microbenchmark on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    constexpr int N = 2048, K = 2048;
    for (int M : {1, 4}) {
        bench_mmvq<p100::gguf::kTypeQ8_0>("XMAD Q8_0", N, K, M);
        bench_mmvq<p100::gguf::kTypeQ4_K>("XMAD Q4_K", N, K, M);
        bench_mmvq<p100::gguf::kTypeQ6_K>("XMAD Q6_K", N, K, M);
        bench_mmvq<p100::gguf::kTypeIQ4_NL>("XMAD IQ4_NL", N, K, M);

        const auto L8 = p100::planar::make_q8p_layout(N, K);
        void* d_p8 = nullptr;
        __half* d_a = nullptr;
        float* d_c = nullptr;
        CUDA_CK(cudaMalloc(&d_p8, L8.total_bytes));
        CUDA_CK(cudaMalloc(&d_a, static_cast<std::size_t>(M) * K * sizeof(__half)));
        CUDA_CK(cudaMalloc(&d_c, static_cast<std::size_t>(M) * N * sizeof(float)));
        CUDA_CK(cudaMemset(d_p8, 0x11, L8.total_bytes));
        CUDA_CK(cudaMemset(d_a, 0x3C, static_cast<std::size_t>(M) * K * sizeof(__half)));
        const double ms8 = time_ms([&] { p100::planar::launch_q8p_hfma2_gemv(L8, d_p8, d_a, d_c, M, nullptr); });
        const double gb8 = (static_cast<double>(L8.total_bytes + M * K * 2 + M * N * 4) / 1e9) / (ms8 / 1e3);
        std::printf("  %-14s %4dx%4d M=%d : %7.3f ms  (%6.1f GB/s)\n", "HFMA2 Q8_P", N, K, M, ms8, gb8);
        CUDA_CK(cudaFree(d_p8));

        const auto L4 = p100::planar::make_q4p_layout(N, K);
        void* d_p4 = nullptr;
        CUDA_CK(cudaMalloc(&d_p4, L4.total_bytes));
        CUDA_CK(cudaMemset(d_p4, 0x11, L4.total_bytes));
        const double ms4 = time_ms([&] { p100::planar::launch_q4p_hfma2_gemv(L4, d_p4, d_a, d_c, M, nullptr); });
        const double gb4 = (static_cast<double>(L4.total_bytes + M * K * 2 + M * N * 4) / 1e9) / (ms4 / 1e3);
        std::printf("  %-14s %4dx%4d M=%d : %7.3f ms  (%6.1f GB/s)\n", "HFMA2 Q4_P", N, K, M, ms4, gb4);
        CUDA_CK(cudaFree(d_p4));
        CUDA_CK(cudaFree(d_a));
        CUDA_CK(cudaFree(d_c));
    }
    return 0;
}
