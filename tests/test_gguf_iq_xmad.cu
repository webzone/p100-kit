// test_gguf_iq_xmad.cu - FP64 oracle parity tests for GP100 I-quant XMAD decoders & MMVQ (IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S).
#include <p100_kit/p100_gguf_dot.cuh>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CK(call) do {                                                                     \
    cudaError_t _e = (call);                                                              \
    if (_e != cudaSuccess) {                                                              \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1);                                                                     \
    }                                                                                     \
} while (0)

struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() & 0xFFFFFFu) / 16777216.0f);
    }
};

uint32_t host_unpack_ksigns(uint8_t s) {
    uint32_t v = static_cast<uint32_t>(s) & 0x7Fu;
    uint32_t pop = 0;
    for (int b = 0; b < 7; ++b) pop += (v >> b) & 1u;
    return v | ((pop & 1u) << 7);
}

uint32_t host_ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

template <int T>
void ref_iq_mmvq(const uint8_t* W, const p100::gguf::Q81Block* X, const uint32_t* grid,
                 double* Y, int K, int N, int M) {
    const int nb256 = K / 256;
    const int nb32 = K / 32;
    const std::size_t row_b = static_cast<std::size_t>(nb256) * p100::gguf::IqTraits<T>::kBlockBytes;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
            const uint8_t* wrow = W + static_cast<std::size_t>(r) * row_b;
            double acc = 0.0;
            for (int lb = 0; lb < nb256; ++lb) {
                const uint8_t* blk = wrow + static_cast<std::size_t>(lb) * p100::gguf::IqTraits<T>::kBlockBytes;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const double d = static_cast<double>(__half2float(*reinterpret_cast<const __half*>(&dh)));
                for (int sub = 0; sub < 8; ++sub) {
                    const p100::gguf::Q81Block& xb = X[static_cast<std::size_t>(m) * nb32 + lb * 8 + sub];
                    const double dx = static_cast<double>(__half2float(__low2half(xb.ds)));
                    int s0 = 0, s1 = 0;
                    int ls = 0, ls0 = 0, ls1 = 0;
                    uint32_t qs0 = 0, qs1 = 0, aux32 = 0, signs32 = 0, qh_b = 0;
                    if constexpr (T == p100::gguf::kTypeIQ3_S) {
                        qs0 = host_ld32(blk + 2 + 8 * sub);
                        qs1 = host_ld32(blk + 6 + 8 * sub);
                        qh_b = blk[66 + sub];
                        signs32 = host_ld32(blk + 74 + 4 * sub);
                        uint8_t scb = blk[106 + (sub >> 1)];
                        ls = 1 + 2 * static_cast<int>((sub & 1) ? (scb >> 4) : (scb & 0x0Fu));
                    } else if constexpr (T == p100::gguf::kTypeIQ3_XXS) {
                        qs0 = host_ld32(blk + 2 + 8 * sub);
                        qs1 = host_ld32(blk + 6 + 8 * sub);
                        aux32 = host_ld32(blk + 66 + 4 * sub);
                        ls = static_cast<int>(aux32 >> 28);
                    } else if constexpr (T == p100::gguf::kTypeIQ2_XXS) {
                        qs0 = host_ld32(blk + 2 + 8 * sub);
                        aux32 = host_ld32(blk + 6 + 8 * sub);
                        ls = static_cast<int>(aux32 >> 27) | 1;
                    } else if constexpr (T == p100::gguf::kTypeIQ2_XS) {
                        qs0 = host_ld32(blk + 2 + 8 * sub);
                        qs1 = host_ld32(blk + 6 + 8 * sub);
                        uint8_t scb = blk[66 + sub];
                        ls0 = scb & 0x0Fu;
                        ls1 = scb >> 4;
                    } else if constexpr (T == p100::gguf::kTypeIQ2_S) {
                        qs0 = host_ld32(blk + 2 + 4 * sub);
                        signs32 = host_ld32(blk + 34 + 4 * sub);
                        qh_b = blk[66 + sub];
                        uint8_t scb = blk[74 + sub];
                        ls0 = scb & 0x0Fu;
                        ls1 = scb >> 4;
                    }
                    for (int i = 0; i < 4; ++i) {
                        uint32_t g0 = 0, g1 = 0;
                        uint32_t sg = 0;
                        if constexpr (T == p100::gguf::kTypeIQ3_S) {
                            uint32_t qw = (i < 2) ? (qs0 >> (16 * i)) : (qs1 >> (16 * (i - 2)));
                            uint32_t qe = (qw & 0xFFu) | ((qh_b << (8 - 2 * i)) & 0x100u);
                            uint32_t qo = ((qw >> 8) & 0xFFu) | ((qh_b << (7 - 2 * i)) & 0x100u);
                            g0 = grid[qe]; g1 = grid[qo];
                            sg = (signs32 >> (8 * i)) & 0xFFu;
                        } else if constexpr (T == p100::gguf::kTypeIQ3_XXS) {
                            uint32_t qw = (i < 2) ? (qs0 >> (16 * i)) : (qs1 >> (16 * (i - 2)));
                            g0 = grid[qw & 0xFFu]; g1 = grid[(qw >> 8) & 0xFFu];
                            sg = host_unpack_ksigns(static_cast<uint8_t>(aux32 >> (7 * i)));
                        } else if constexpr (T == p100::gguf::kTypeIQ2_XXS) {
                            uint32_t idx = (qs0 >> (8 * i)) & 0xFFu;
                            g0 = grid[2 * idx]; g1 = grid[2 * idx + 1];
                            sg = host_unpack_ksigns(static_cast<uint8_t>(aux32 >> (7 * i)));
                        } else if constexpr (T == p100::gguf::kTypeIQ2_XS) {
                            uint32_t q16 = ((i < 2) ? (qs0 >> (16 * i)) : (qs1 >> (16 * (i - 2)))) & 0xFFFFu;
                            uint32_t idx = q16 & 0x1FFu;
                            g0 = grid[2 * idx]; g1 = grid[2 * idx + 1];
                            sg = host_unpack_ksigns(static_cast<uint8_t>(q16 >> 9));
                        } else if constexpr (T == p100::gguf::kTypeIQ2_S) {
                            uint32_t idx = ((qs0 >> (8 * i)) & 0xFFu) | ((qh_b << (8 - 2 * i)) & 0x300u);
                            g0 = grid[2 * idx]; g1 = grid[2 * idx + 1];
                            sg = (signs32 >> (8 * i)) & 0xFFu;
                        }
                        int dot8 = 0;
                        for (int k = 0; k < 4; ++k) {
                            int8_t w = static_cast<int8_t>((g0 >> (8 * k)) & 0xFFu);
                            if ((sg >> k) & 1u) w = static_cast<int8_t>(-w);
                            dot8 += static_cast<int>(w) * static_cast<int>(xb.qs[8 * i + k]);
                        }
                        for (int k = 0; k < 4; ++k) {
                            int8_t w = static_cast<int8_t>((g1 >> (8 * k)) & 0xFFu);
                            if ((sg >> (4 + k)) & 1u) w = static_cast<int8_t>(-w);
                            dot8 += static_cast<int>(w) * static_cast<int>(xb.qs[8 * i + 4 + k]);
                        }
                        if constexpr (T == p100::gguf::kTypeIQ2_XS || T == p100::gguf::kTypeIQ2_S) {
                            if (i >= 2) s1 += dot8; else s0 += dot8;
                        } else {
                            s0 += dot8;
                        }
                    }
                    int fin = 0;
                    if constexpr (T == p100::gguf::kTypeIQ3_S)        fin = s0 * ls;
                    else if constexpr (T == p100::gguf::kTypeIQ3_XXS) fin = (ls * s0 + s0 / 2) / 2;
                    else if constexpr (T == p100::gguf::kTypeIQ2_XXS) fin = s0 * ls / 8;
                    else                                              fin = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
                    acc += d * dx * static_cast<double>(fin);
                }
            }
            Y[static_cast<std::size_t>(m) * N + r] = acc;
        }
    }
}

template <int T>
void run_iq_test(const char* name) {
    Rng rng{0x123456789ABCDEF0ull ^ static_cast<uint64_t>(T) * 997ull};
    constexpr int K = 512, N = 64;
    const int nb256 = K / 256, nb32 = K / 32;
    const std::size_t row_b = static_cast<std::size_t>(nb256) * p100::gguf::IqTraits<T>::kBlockBytes;

    // Realistic non-negative codebook entries in [1..15] (signed int8, safe to negate without -128 overflow).
    std::vector<uint32_t> h_grid(p100::gguf::IqTraits<T>::kGridU32);
    for (auto& g : h_grid) {
        uint32_t b0 = 1u + (rng.next() % 13u);
        uint32_t b1 = 1u + (rng.next() % 13u);
        uint32_t b2 = 1u + (rng.next() % 13u);
        uint32_t b3 = 1u + (rng.next() % 13u);
        g = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    std::vector<uint8_t> h_W(static_cast<std::size_t>(N) * row_b);
    for (int r = 0; r < N; ++r) {
        for (int lb = 0; lb < nb256; ++lb) {
            uint8_t* blk = h_W.data() + static_cast<std::size_t>(r) * row_b + static_cast<std::size_t>(lb) * p100::gguf::IqTraits<T>::kBlockBytes;
            const __half dh = __float2half(rng.uniform(-0.08f, 0.08f));
            std::memcpy(blk, &dh, 2);
            for (int b = 2; b < p100::gguf::IqTraits<T>::kBlockBytes; ++b) {
                blk[b] = static_cast<uint8_t>(rng.next() & 0xFFu);
            }
        }
    }

    uint8_t* d_W = nullptr;
    uint32_t* d_grid = nullptr;
    CK(cudaMalloc(&d_W, h_W.size()));
    CK(cudaMalloc(&d_grid, h_grid.size() * sizeof(uint32_t)));
    CK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grid, h_grid.data(), h_grid.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    for (int M : {1, 2, 4}) {
        std::vector<p100::gguf::Q81Block> h_X(static_cast<std::size_t>(M) * nb32);
        for (auto& xb : h_X) {
            float sc = rng.uniform(0.01f, 0.1f);
            int sum = 0;
            for (int k = 0; k < 32; ++k) {
                int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 251u) - 125);
                xb.qs[k] = q;
                sum += q;
            }
            xb.ds = __halves2half2(__float2half(sc), __float2half(sc * static_cast<float>(sum)));
        }

        p100::gguf::Q81Block* d_X = nullptr;
        float* d_Y = nullptr;
        CK(cudaMalloc(&d_X, h_X.size() * sizeof(p100::gguf::Q81Block)));
        CK(cudaMalloc(&d_Y, static_cast<std::size_t>(M) * N * sizeof(float)));
        CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(p100::gguf::Q81Block), cudaMemcpyHostToDevice));

        if (!p100::gguf::launch_mmvq_iq_xmad<T>(d_W, d_X, d_grid, d_Y, K, N, M, nullptr)) {
            std::fprintf(stderr, "FAIL %s M=%d: launch returned false\n", name, M);
            std::exit(1);
        }
        CK(cudaDeviceSynchronize());

        std::vector<float> h_Y(static_cast<std::size_t>(M) * N);
        CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<double> ref(static_cast<std::size_t>(M) * N);
        ref_iq_mmvq<T>(h_W.data(), h_X.data(), h_grid.data(), ref.data(), K, N, M);

        double max_abs = 0.0, num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < h_Y.size(); ++i) {
            const double diff = static_cast<double>(h_Y[i]) - ref[i];
            if (std::fabs(diff) > max_abs) max_abs = std::fabs(diff);
            num += diff * diff;
            den += ref[i] * ref[i];
        }
        const double rel_rms = std::sqrt(num / (den + 1e-30));
        std::printf("[IQ] %-8s M=%d max_abs=%.3e rel_rms=%.3e\n", name, M, max_abs, rel_rms);
        if (rel_rms > 1e-5) {
            std::fprintf(stderr, "FAIL %s M=%d: rel_rms=%.3e\n", name, M, rel_rms);
            std::exit(1);
        }
        CK(cudaFree(d_X));
        CK(cudaFree(d_Y));
    }

    CK(cudaFree(d_W));
    CK(cudaFree(d_grid));
}

}  // namespace

int main() {
    run_iq_test<p100::gguf::kTypeIQ2_XXS>("IQ2_XXS");
    run_iq_test<p100::gguf::kTypeIQ2_XS>("IQ2_XS");
    run_iq_test<p100::gguf::kTypeIQ3_XXS>("IQ3_XXS");
    run_iq_test<p100::gguf::kTypeIQ3_S>("IQ3_S");
    run_iq_test<p100::gguf::kTypeIQ2_S>("IQ2_S");
    std::printf("PASS test_gguf_iq_xmad\n");
    return 0;
}
