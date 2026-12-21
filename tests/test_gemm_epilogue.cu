// tests/test_gemm_epilogue.cu - Standalone P100 (sm_60) unit tests for bf16_compat.cuh and splitk_reduce.cuh.
#include "p100_kit/p100_gemm_epilogue.cuh"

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

static uint16_t float_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // 1. BF16 -> FP16 saturating cast (including > 65504 clamp and NaN preservation)
    {
        const std::vector<float> vals = {0.0f, -1.5f, 42.25f, 100000.0f, -200000.0f, NAN};
        std::vector<uint16_t> h_bf16(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) h_bf16[i] = float_to_bf16_bits(vals[i]);

        uint16_t* d_in = nullptr;
        __half* d_out = nullptr;
        CUDA_CK(cudaMalloc(&d_in, h_bf16.size() * sizeof(uint16_t)));
        CUDA_CK(cudaMalloc(&d_out, h_bf16.size() * sizeof(__half)));
        CUDA_CK(cudaMemcpy(d_in, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        p100::launch_bf16_to_f16_sat(d_in, d_out, static_cast<int64_t>(vals.size()), nullptr);
        CUDA_CK(cudaDeviceSynchronize());

        std::vector<__half> h_out(vals.size());
        CUDA_CK(cudaMemcpy(h_out.data(), d_out, vals.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CK(cudaFree(d_in));
        CUDA_CK(cudaFree(d_out));

        check(__half2float(h_out[0]) == 0.0f, "bf16_to_f16 zero");
        check(__half2float(h_out[1]) == -1.5f, "bf16_to_f16 -1.5");
        check(__half2float(h_out[2]) == 42.25f, "bf16_to_f16 42.25");
        check(__half2float(h_out[3]) == 65504.0f, "bf16_to_f16 +clamp");
        check(__half2float(h_out[4]) == -65504.0f, "bf16_to_f16 -clamp");
        check(std::isnan(__half2float(h_out[5])), "bf16_to_f16 NaN preserved");
    }

    // 2. Widen rows FP16 -> FP32 in-place (both aligned fast path and odd/narrow generic fallback)
    const int test_shapes[][3] = {
        {4, 256, 256},     // aligned vectorized path
        {3, 2048, 2048},   // aligned vectorized path
        {5, 1, 1},         // narrow generic fallback
        {4, 13, 17},       // odd N and odd ldy generic fallback
        {3, 65, 68},       // non-multiple-of-8 generic fallback
    };
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    for (const auto& s : test_shapes) {
        const int T = s[0], N = s[1], ldy = s[2];
        std::vector<float> h_buf(static_cast<std::size_t>(T) * ldy, 0.0f);
        std::vector<float> h_exp(static_cast<std::size_t>(T) * N, 0.0f);
        for (int t = 0; t < T; ++t) {
            auto* row_h = reinterpret_cast<__half*>(h_buf.data() + static_cast<std::size_t>(t) * ldy);
            for (int c = 0; c < N; ++c) {
                const __half hv = __float2half(dist(rng));
                row_h[c] = hv;
                h_exp[static_cast<std::size_t>(t) * N + c] = __half2float(hv);
            }
        }
        float* d_y = nullptr;
        unsigned long long* d_nf = nullptr;
        CUDA_CK(cudaMalloc(&d_y, h_buf.size() * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_nf, sizeof(unsigned long long)));
        CUDA_CK(cudaMemcpy(d_y, h_buf.data(), h_buf.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemset(d_nf, 0, sizeof(unsigned long long)));

        p100::launch_widen_rows_f16_inplace(d_y, T, N, ldy, nullptr, 1, d_nf);
        CUDA_CK(cudaDeviceSynchronize());

        std::vector<float> h_got(h_buf.size());
        unsigned long long h_nf = 999;
        CUDA_CK(cudaMemcpy(h_got.data(), d_y, h_buf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CK(cudaMemcpy(&h_nf, d_nf, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CK(cudaFree(d_y));
        CUDA_CK(cudaFree(d_nf));

        check(h_nf == 0, "widen_rows_f16 nonfinite == 0");
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < N; ++c) {
                if (h_got[static_cast<std::size_t>(t) * ldy + c] != h_exp[static_cast<std::size_t>(t) * N + c]) {
                    check(false, "widen_rows_f16 exact match");
                    break;
                }
            }
        }
    }

    // 3. Split-K S=4 FP16 partial reduction + nonfinite detection
    {
        constexpr int S = 4;
        const int T = 8, N = 512, ldy = 512;
        const int64_t stride_h = static_cast<int64_t>(T) * N;
        std::vector<__half> h_part(static_cast<std::size_t>(S) * stride_h);
        std::vector<float> h_exp(static_cast<std::size_t>(T) * N, 0.0f);
        for (int s = 0; s < S; ++s) {
            for (int i = 0; i < T * N; ++i) {
                const __half hv = __float2half(dist(rng) * 0.25f);
                h_part[static_cast<std::size_t>(s) * stride_h + i] = hv;
                h_exp[i] += __half2float(hv);
            }
        }
        __half* d_part = nullptr;
        float* d_y = nullptr;
        unsigned long long* d_nf = nullptr;
        CUDA_CK(cudaMalloc(&d_part, h_part.size() * sizeof(__half)));
        CUDA_CK(cudaMalloc(&d_y, h_exp.size() * sizeof(float)));
        CUDA_CK(cudaMalloc(&d_nf, sizeof(unsigned long long)));
        CUDA_CK(cudaMemcpy(d_part, h_part.data(), h_part.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CK(cudaMemset(d_nf, 0, sizeof(unsigned long long)));

        p100::launch_reduce_widen_f16<S>(d_part, d_y, T, N, ldy, stride_h, nullptr, 1, d_nf);
        CUDA_CK(cudaDeviceSynchronize());

        std::vector<float> h_got(h_exp.size());
        unsigned long long h_nf = 999;
        CUDA_CK(cudaMemcpy(h_got.data(), d_y, h_exp.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CK(cudaMemcpy(&h_nf, d_nf, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CK(cudaFree(d_part));
        CUDA_CK(cudaFree(d_y));
        CUDA_CK(cudaFree(d_nf));

        check(h_nf == 0, "reduce_widen_f16 nonfinite == 0");
        double max_err = 0.0;
        for (std::size_t i = 0; i < h_exp.size(); ++i) {
            max_err = std::max<double>(max_err, std::fabs(h_got[i] - h_exp[i]));
        }
        check(max_err < 1e-5, "reduce_widen_f16 accuracy");
    }

    std::printf("test_gemm_epilogue: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
