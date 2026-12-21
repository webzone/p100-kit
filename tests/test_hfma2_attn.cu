// tests/test_hfma2_attn.cu - Standalone P100 (sm_60) FP64 oracle tests for HFMA2 Split-K int8 FlashDecoding.
#include "p100_kit/p100_attn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

template <int HD>
static int run_case(int n_kv, int G, int seq_len, int kv_stride, int n_splits) {
    const int n_q = n_kv * G;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::mt19937 rng(9000 + HD + G * 17 + seq_len);
    std::uniform_real_distribution<float> qd(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sd(0.005f, 0.08f);
    std::uniform_int_distribution<int> id(-127, 127);

    std::vector<float> h_Q(static_cast<std::size_t>(n_q) * HD);
    std::vector<int8_t> h_K(static_cast<std::size_t>(n_kv) * kv_stride * HD);
    std::vector<int8_t> h_V(static_cast<std::size_t>(n_kv) * kv_stride * HD);
    std::vector<float> h_Ks(static_cast<std::size_t>(n_kv) * kv_stride);
    std::vector<float> h_Vs(static_cast<std::size_t>(n_kv) * kv_stride);

    for (auto& v : h_Q) v = qd(rng);
    for (auto& v : h_K) v = static_cast<int8_t>(id(rng));
    for (auto& v : h_V) v = static_cast<int8_t>(id(rng));
    for (auto& v : h_Ks) v = sd(rng);
    for (auto& v : h_Vs) v = sd(rng);

    // Independent host FP64 attention oracle
    std::vector<double> ref(static_cast<std::size_t>(n_q) * HD, 0.0);
    for (int kvh = 0; kvh < n_kv; ++kvh) {
        for (int gh = 0; gh < G; ++gh) {
            const int qh = kvh * G + gh;
            std::vector<double> scores(seq_len, 0.0);
            double mmax = -1e300;
            for (int c = 0; c < seq_len; ++c) {
                double dot = 0.0;
                const std::size_t kbase = (static_cast<std::size_t>(kvh) * kv_stride + c) * HD;
                for (int d = 0; d < HD; ++d) {
                    dot += static_cast<double>(h_Q[static_cast<std::size_t>(qh) * HD + d]) *
                           static_cast<double>(h_K[kbase + d]);
                }
                const double s = dot * static_cast<double>(h_Ks[static_cast<std::size_t>(kvh) * kv_stride + c]) *
                                 static_cast<double>(attn_scale);
                scores[c] = s;
                if (s > mmax) mmax = s;
            }
            double lsum = 0.0;
            std::vector<double> probs(seq_len, 0.0);
            for (int c = 0; c < seq_len; ++c) {
                probs[c] = std::exp(scores[c] - mmax);
                lsum += probs[c];
            }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int c = 0; c < seq_len; ++c) {
                    const std::size_t vbase = (static_cast<std::size_t>(kvh) * kv_stride + c) * HD;
                    acc += probs[c] * static_cast<double>(h_Vs[static_cast<std::size_t>(kvh) * kv_stride + c]) *
                           static_cast<double>(h_V[vbase + d]);
                }
                ref[static_cast<std::size_t>(qh) * HD + d] = acc / lsum;
            }
        }
    }

    float *d_Q = nullptr, *d_Ks = nullptr, *d_Vs = nullptr, *d_O = nullptr, *d_scratch = nullptr;
    int8_t *d_K = nullptr, *d_V = nullptr;
    const std::size_t sfloats = p100::attn::decode_scratch_floats(n_q, HD, n_splits);

    CUDA_CK(cudaMalloc(&d_Q, h_Q.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_K, h_K.size()));
    CUDA_CK(cudaMalloc(&d_V, h_V.size()));
    CUDA_CK(cudaMalloc(&d_Ks, h_Ks.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_Vs, h_Vs.size() * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_O, static_cast<std::size_t>(n_q) * HD * sizeof(float)));
    CUDA_CK(cudaMalloc(&d_scratch, sfloats * sizeof(float)));

    CUDA_CK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_K, h_K.data(), h_K.size(), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_V, h_V.data(), h_V.size(), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_Ks, h_Ks.data(), h_Ks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_Vs, h_Vs.data(), h_Vs.size() * sizeof(float), cudaMemcpyHostToDevice));

    const bool ok = p100::attn::launch_hfma2_decode_attn<HD>(
        d_Q, d_K, d_Ks, d_V, d_Vs, d_O, d_scratch, sfloats,
        n_kv, G, seq_len, kv_stride, n_splits, attn_scale, nullptr);
    CUDA_CK(cudaGetLastError());
    CUDA_CK(cudaDeviceSynchronize());

    std::vector<float> got(static_cast<std::size_t>(n_q) * HD);
    CUDA_CK(cudaMemcpy(got.data(), d_O, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CK(cudaFree(d_Q));
    CUDA_CK(cudaFree(d_K));
    CUDA_CK(cudaFree(d_V));
    CUDA_CK(cudaFree(d_Ks));
    CUDA_CK(cudaFree(d_Vs));
    CUDA_CK(cudaFree(d_O));
    CUDA_CK(cudaFree(d_scratch));

    int fails = ok ? 0 : 1;
    double e2 = 0.0, r2 = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) ++fails;
        const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
        max_abs = std::max(max_abs, diff);
        e2 += diff * diff;
        r2 += ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(e2 / std::max(r2, 1e-30));
    if (rel_l2 > 5e-3 || max_abs > 3e-2) {
        std::fprintf(stderr, "FAIL: HD=%d G=%d seq=%d splits=%d rel_l2=%.3e max_abs=%.3e\n",
                     HD, G, seq_len, n_splits, rel_l2, max_abs);
        ++fails;
    }
    std::printf("  HD=%3d n_kv=%d G=%2d seq=%4d splits=%2d rel_l2=%.2e max_abs=%.2e: %s\n",
                HD, n_kv, G, seq_len, n_splits, rel_l2, max_abs, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("test_hfma2_attn on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    int fails = 0;
    fails += run_case<128>(2, 4, 257, 300, 4);
    fails += run_case<256>(2, 8, 513, 520, 8);
    fails += run_case<256>(2, 12, 513, 520, 8);
    fails += run_case<256>(1, 8, 5, 16, 8);   // empty trailing splits edge case
    std::printf("test_hfma2_attn: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
