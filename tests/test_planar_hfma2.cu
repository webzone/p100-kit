// tests/test_planar_hfma2.cu - Standalone P100 (sm_60) bit-exact Q8_P/Q4_P repack and HFMA2 GEMV FP64 oracle tests.
#include "p100_kit/p100_planar.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

namespace G = p100::gguf;
namespace P = p100::planar;

static int test_q8p(int N, int K) {
    int fails = 0;
    const P::PlanarLayout L = P::make_q8p_layout(N, K);
    const std::size_t raw_bytes = static_cast<std::size_t>(N) * G::row_bytes(G::kTypeQ8_0, K);

    std::mt19937 rng(8008 + N);
    std::vector<uint8_t> h_raw(raw_bytes);
    for (auto& b : h_raw) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::uniform_real_distribution<float> sd(0.01f, 0.25f);
    for (int r = 0; r < N; ++r) {
        auto* blks = reinterpret_cast<G::Q80Block*>(h_raw.data() + static_cast<std::size_t>(r) * (K / 32) * 34u);
        for (int b = 0; b < K / 32; ++b) blks[b].d = __float2half(sd(rng));
    }

    // 1. Host bit-exact round-trip
    std::vector<uint8_t> h_p(L.total_bytes, 0), h_rt(raw_bytes, 0);
    P::pack_q8_host(L, h_raw.data(), h_p.data());
    P::unpack_q8_host(L, h_p.data(), h_rt.data());
    if (h_rt != h_raw) {
        std::fprintf(stderr, "FAIL: Q8_P host round-trip mismatch\n");
        ++fails;
    }

    // 2. GPU pack/unpack bit-exact parity vs host
    uint8_t *d_raw = nullptr, *d_p = nullptr, *d_rt = nullptr;
    CUDA_CK(cudaMalloc(&d_raw, raw_bytes));
    CUDA_CK(cudaMalloc(&d_p, L.total_bytes));
    CUDA_CK(cudaMalloc(&d_rt, raw_bytes));
    CUDA_CK(cudaMemcpy(d_raw, h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemset(d_p, 0, L.total_bytes));
    CUDA_CK(cudaMemset(d_rt, 0, raw_bytes));

    P::launch_pack_q8_gpu(L, d_raw, d_p, nullptr);
    P::launch_unpack_q8_gpu(L, d_p, d_rt, nullptr);
    CUDA_CK(cudaDeviceSynchronize());

    std::vector<uint8_t> gpu_p(L.total_bytes), gpu_rt(raw_bytes);
    CUDA_CK(cudaMemcpy(gpu_p.data(), d_p, L.total_bytes, cudaMemcpyDeviceToHost));
    CUDA_CK(cudaMemcpy(gpu_rt.data(), d_rt, raw_bytes, cudaMemcpyDeviceToHost));
    if (gpu_p != h_p) {
        std::fprintf(stderr, "FAIL: Q8_P GPU pack != host pack\n");
        ++fails;
    }
    if (gpu_rt != h_raw) {
        std::fprintf(stderr, "FAIL: Q8_P GPU round-trip mismatch\n");
        ++fails;
    }

    // 3. HFMA2 GEMV vs independent FP64 oracle (both float and __half activations, M in {1, 3, 6, 8})
    constexpr int kMaxM = 8;
    std::uniform_real_distribution<float> ad(-1.5f, 1.5f);
    std::vector<float> h_af(static_cast<std::size_t>(kMaxM) * K);
    std::vector<__half> h_ah(static_cast<std::size_t>(kMaxM) * K);
    for (std::size_t i = 0; i < h_af.size(); ++i) {
        h_af[i] = ad(rng);
        h_ah[i] = __float2half(h_af[i]);
    }

    std::vector<double> ref(static_cast<std::size_t>(kMaxM) * N, 0.0);
    for (int r = 0; r < N; ++r) {
        const auto* blks = reinterpret_cast<const G::Q80Block*>(h_raw.data() + static_cast<std::size_t>(r) * (K / 32) * 34u);
        for (int m = 0; m < kMaxM; ++m) {
            double s = 0.0;
            for (int b = 0; b < K / 32; ++b) {
                const double d = static_cast<double>(__half2float(blks[b].d));
                for (int i = 0; i < 32; ++i) {
                    s += d * static_cast<double>(blks[b].qs[i]) * static_cast<double>(h_af[static_cast<std::size_t>(m) * K + b * 32 + i]);
                }
            }
            ref[static_cast<std::size_t>(m) * N + r] = s;
        }
    }

    float* d_af = nullptr;
    __half* d_ah = nullptr;
    float* d_c = nullptr;
    CUDA_CK(cudaMalloc(&d_af, h_af.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_ah, h_ah.size() * sizeof(__half)));
    CUDA_CK(cudaMalloc(&d_c, static_cast<std::size_t>(kMaxM) * N * sizeof(float)));
    CUDA_CK(cudaMemcpy(d_af, h_af.data(), h_af.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_ah, h_ah.data(), h_ah.size() * sizeof(__half), cudaMemcpyHostToDevice));

    for (int M : {1, 3, 6, 8}) {
        std::vector<float> got(static_cast<std::size_t>(M) * N);
        P::launch_q8p_hfma2_gemv(L, d_p, d_af, d_c, M, nullptr);
        CUDA_CK(cudaDeviceSynchronize());
        CUDA_CK(cudaMemcpy(got.data(), d_c, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double e2 = 0.0, r2 = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) ++fails;
            const double diff = static_cast<double>(got[i]) - ref[i];
            e2 += diff * diff;
            r2 += ref[i] * ref[i];
        }
        const double rel_f = std::sqrt(e2 / std::max(r2, 1e-30));
        if (rel_f > 2e-3) {
            std::fprintf(stderr, "FAIL: Q8_P float HFMA2 M=%d rel_l2=%.3e\n", M, rel_f);
            ++fails;
        }

        P::launch_q8p_hfma2_gemv(L, d_p, d_ah, d_c, M, nullptr);
        CUDA_CK(cudaDeviceSynchronize());
        CUDA_CK(cudaMemcpy(got.data(), d_c, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        e2 = 0.0; r2 = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) ++fails;
            const double diff = static_cast<double>(got[i]) - ref[i];
            e2 += diff * diff;
            r2 += ref[i] * ref[i];
        }
        const double rel_h = std::sqrt(e2 / std::max(r2, 1e-30));
        if (rel_h > 2e-3) {
            std::fprintf(stderr, "FAIL: Q8_P half HFMA2 M=%d rel_l2=%.3e\n", M, rel_h);
            ++fails;
        }
    }

    CUDA_CK(cudaFree(d_raw));
    CUDA_CK(cudaFree(d_p));
    CUDA_CK(cudaFree(d_rt));
    CUDA_CK(cudaFree(d_af));
    CUDA_CK(cudaFree(d_ah));
    CUDA_CK(cudaFree(d_c));
    std::printf("  Q8_P N=%d K=%d: %s\n", N, K, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

static int test_q4p(int N, int K) {
    int fails = 0;
    const P::PlanarLayout L = P::make_q4p_layout(N, K);
    const std::size_t raw_bytes = static_cast<std::size_t>(N) * G::row_bytes(G::kTypeQ4_0, K);

    std::mt19937 rng(4004 + N);
    std::vector<uint8_t> h_raw(raw_bytes);
    for (auto& b : h_raw) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::uniform_real_distribution<float> sd(0.01f, 0.25f);
    for (int r = 0; r < N; ++r) {
        auto* blks = reinterpret_cast<G::Q40Block*>(h_raw.data() + static_cast<std::size_t>(r) * (K / 32) * 18u);
        for (int b = 0; b < K / 32; ++b) blks[b].d = __float2half(sd(rng));
    }

    std::vector<uint8_t> h_p(L.total_bytes, 0), h_rt(raw_bytes, 0);
    P::pack_q4_host(L, h_raw.data(), h_p.data());
    P::unpack_q4_host(L, h_p.data(), h_rt.data());
    if (h_rt != h_raw) {
        std::fprintf(stderr, "FAIL: Q4_P host round-trip mismatch\n");
        ++fails;
    }

    uint8_t *d_raw = nullptr, *d_p = nullptr, *d_rt = nullptr;
    CUDA_CK(cudaMalloc(&d_raw, raw_bytes));
    CUDA_CK(cudaMalloc(&d_p, L.total_bytes));
    CUDA_CK(cudaMalloc(&d_rt, raw_bytes));
    CUDA_CK(cudaMemcpy(d_raw, h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemset(d_p, 0, L.total_bytes));
    CUDA_CK(cudaMemset(d_rt, 0, raw_bytes));

    P::launch_pack_q4_gpu(L, d_raw, d_p, nullptr);
    P::launch_unpack_q4_gpu(L, d_p, d_rt, nullptr);
    CUDA_CK(cudaDeviceSynchronize());

    std::vector<uint8_t> gpu_p(L.total_bytes), gpu_rt(raw_bytes);
    CUDA_CK(cudaMemcpy(gpu_p.data(), d_p, L.total_bytes, cudaMemcpyDeviceToHost));
    CUDA_CK(cudaMemcpy(gpu_rt.data(), d_rt, raw_bytes, cudaMemcpyDeviceToHost));
    if (gpu_p != h_p || gpu_rt != h_raw) {
        std::fprintf(stderr, "FAIL: Q4_P GPU pack/unpack mismatch\n");
        ++fails;
    }

    constexpr int kMaxM = 8;
    std::uniform_real_distribution<float> ad(-1.5f, 1.5f);
    std::vector<float> h_af(static_cast<std::size_t>(kMaxM) * K);
    std::vector<__half> h_ah(static_cast<std::size_t>(kMaxM) * K);
    for (std::size_t i = 0; i < h_af.size(); ++i) {
        h_af[i] = ad(rng);
        h_ah[i] = __float2half(h_af[i]);
    }

    std::vector<double> ref(static_cast<std::size_t>(kMaxM) * N, 0.0);
    for (int r = 0; r < N; ++r) {
        const auto* blks = reinterpret_cast<const G::Q40Block*>(h_raw.data() + static_cast<std::size_t>(r) * (K / 32) * 18u);
        for (int m = 0; m < kMaxM; ++m) {
            double s = 0.0;
            for (int b = 0; b < K / 32; ++b) {
                const double d = static_cast<double>(__half2float(blks[b].d));
                for (int i = 0; i < 16; ++i) {
                    const double q0 = static_cast<double>(static_cast<int>(blks[b].qs[i] & 0x0F) - 8);
                    const double q1 = static_cast<double>(static_cast<int>(blks[b].qs[i] >> 4) - 8);
                    s += d * q0 * static_cast<double>(h_af[static_cast<std::size_t>(m) * K + b * 32 + i]);
                    s += d * q1 * static_cast<double>(h_af[static_cast<std::size_t>(m) * K + b * 32 + 16 + i]);
                }
            }
            ref[static_cast<std::size_t>(m) * N + r] = s;
        }
    }

    float* d_af = nullptr;
    __half* d_ah = nullptr;
    float* d_c = nullptr;
    CUDA_CK(cudaMalloc(&d_af, h_af.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_ah, h_ah.size() * sizeof(__half)));
    CUDA_CK(cudaMalloc(&d_c, static_cast<std::size_t>(kMaxM) * N * sizeof(float)));
    CUDA_CK(cudaMemcpy(d_af, h_af.data(), h_af.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_ah, h_ah.data(), h_ah.size() * sizeof(__half), cudaMemcpyHostToDevice));

    for (int M : {1, 3, 6, 8}) {
        std::vector<float> got(static_cast<std::size_t>(M) * N);
        P::launch_q4p_hfma2_gemv(L, d_p, d_af, d_c, M, nullptr);
        CUDA_CK(cudaDeviceSynchronize());
        CUDA_CK(cudaMemcpy(got.data(), d_c, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double e2 = 0.0, r2 = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) ++fails;
            const double diff = static_cast<double>(got[i]) - ref[i];
            e2 += diff * diff;
            r2 += ref[i] * ref[i];
        }
        const double rel_f = std::sqrt(e2 / std::max(r2, 1e-30));
        if (rel_f > 2e-3) {
            std::fprintf(stderr, "FAIL: Q4_P float HFMA2 M=%d rel_l2=%.3e\n", M, rel_f);
            ++fails;
        }

        P::launch_q4p_hfma2_gemv(L, d_p, d_ah, d_c, M, nullptr);
        CUDA_CK(cudaDeviceSynchronize());
        CUDA_CK(cudaMemcpy(got.data(), d_c, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        e2 = 0.0; r2 = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) ++fails;
            const double diff = static_cast<double>(got[i]) - ref[i];
            e2 += diff * diff;
            r2 += ref[i] * ref[i];
        }
        const double rel_h = std::sqrt(e2 / std::max(r2, 1e-30));
        if (rel_h > 2e-3) {
            std::fprintf(stderr, "FAIL: Q4_P half HFMA2 M=%d rel_l2=%.3e\n", M, rel_h);
            ++fails;
        }
    }

    CUDA_CK(cudaFree(d_raw));
    CUDA_CK(cudaFree(d_p));
    CUDA_CK(cudaFree(d_rt));
    CUDA_CK(cudaFree(d_af));
    CUDA_CK(cudaFree(d_ah));
    CUDA_CK(cudaFree(d_c));
    std::printf("  Q4_P N=%d K=%d: %s\n", N, K, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("test_planar_hfma2 on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    int fails = 0;
    fails += test_q8p(259, 1024);
    fails += test_q4p(259, 1024);
    std::printf("test_planar_hfma2: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
