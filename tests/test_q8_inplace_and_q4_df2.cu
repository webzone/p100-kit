// test_q8_inplace_and_q4_df2.cu - FP64 oracle parity tests for K-tiled Q8_0 [qs|d] HFMA2/XMAD GEMV and Q4_0 DF2 small-batch GEMM.
#include <p100_kit/p100_planar.cuh>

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

void test_q8_inplace_case(int K, int N, int M, bool use_hfma2) {
    Rng rng{0xBEEF0001ull ^ (static_cast<uint64_t>(K) << 16) ^ (static_cast<uint64_t>(M) << 4) ^ (use_hfma2 ? 1ull : 0ull)};
    const int nb = K / 32;
    const std::size_t total_blks = static_cast<std::size_t>(N) * nb;

    std::vector<uint8_t> raw(total_blks * 34u);
    for (std::size_t b = 0; b < total_blks; ++b) {
        uint8_t* p = raw.data() + b * 34u;
        const __half d = __float2half(rng.uniform(-0.05f, 0.05f));
        std::memcpy(p, &d, 2);
        for (int k = 0; k < 32; ++k) {
            int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127);
            p[2 + k] = static_cast<uint8_t>(q);
        }
    }

    // Tight host repack + roundtrip check
    std::vector<uint8_t> tight(total_blks * 34u), roundtrip(total_blks * 34u);
    p100::planar::pack_q8_0_tight_host(raw.data(), tight.data(), total_blks);
    p100::planar::unpack_q8_0_tight_host(tight.data(), roundtrip.data(), total_blks);
    if (std::memcmp(raw.data(), roundtrip.data(), raw.size()) != 0) {
        std::fprintf(stderr, "FAIL tight Q8_0 repack roundtrip!\n");
        std::exit(1);
    }

    std::vector<p100::gguf::Q81Block> h_X(static_cast<std::size_t>(M) * nb);
    for (auto& xb : h_X) {
        const float sc = rng.uniform(0.01f, 0.08f);
        int sum = 0;
        for (int k = 0; k < 32; ++k) {
            int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127);
            xb.qs[k] = q;
            sum += q;
        }
        xb.ds = __halves2half2(__float2half(sc), __float2half(sc * static_cast<float>(sum)));
    }

    uint8_t* d_W = nullptr;
    p100::gguf::Q81Block* d_X = nullptr;
    float* d_Y = nullptr;
    CK(cudaMalloc(&d_W, tight.size()));
    CK(cudaMalloc(&d_X, h_X.size() * sizeof(p100::gguf::Q81Block)));
    CK(cudaMalloc(&d_Y, static_cast<std::size_t>(M) * N * sizeof(float)));
    CK(cudaMemcpy(d_W, tight.data(), tight.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(p100::gguf::Q81Block), cudaMemcpyHostToDevice));

    const int8_t* d_qs = reinterpret_cast<const int8_t*>(d_W);
    const __half* d_d  = reinterpret_cast<const __half*>(d_W + total_blks * 32u);
    if (!p100::planar::launch_q8_inplace_gemv(d_qs, d_d, d_X, d_Y, K, N, M, use_hfma2, 56 * 8, nullptr)) {
        std::fprintf(stderr, "FAIL q8_inplace launch K=%d N=%d M=%d\n", K, N, M);
        std::exit(1);
    }
    CK(cudaDeviceSynchronize());

    std::vector<float> h_Y(static_cast<std::size_t>(M) * N);
    CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Exact FP64 oracle
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = raw.data() + (static_cast<std::size_t>(r) * nb + b) * 34u;
                uint16_t dh;
                std::memcpy(&dh, bp, 2);
                const double dw = static_cast<double>(__half2float(*reinterpret_cast<const __half*>(&dh)));
                const p100::gguf::Q81Block& xb = h_X[static_cast<std::size_t>(m) * nb + b];
                const double dx = static_cast<double>(__half2float(__low2half(xb.ds)));
                int s = 0;
                for (int k = 0; k < 32; ++k) s += static_cast<int>(static_cast<int8_t>(bp[2 + k])) * static_cast<int>(xb.qs[k]);
                acc += dw * dx * static_cast<double>(s);
            }
            const double diff = static_cast<double>(h_Y[static_cast<std::size_t>(m) * N + r]) - acc;
            if (std::fabs(diff) > max_abs) max_abs = std::fabs(diff);
            num += diff * diff;
            den += acc * acc;
        }
    }
    const double rel_rms = std::sqrt(num / (den + 1e-30));
    const double tol = use_hfma2 ? 2e-3 : 1e-5;
    std::printf("[Q8_INPLACE] mode=%-5s K=%4d N=%4d M=%d max_abs=%.3e rel_rms=%.3e\n",
                use_hfma2 ? "HFMA2" : "XMAD", K, N, M, max_abs, rel_rms);
    if (rel_rms > tol) {
        std::fprintf(stderr, "FAIL Q8_INPLACE rel_rms=%.3e > %.3e\n", rel_rms, tol);
        std::exit(1);
    }

    CK(cudaFree(d_W));
    CK(cudaFree(d_X));
    CK(cudaFree(d_Y));
}

void test_df2_q4_case(int K, int N, int ncols, bool use_hfma2) {
    Rng rng{0xCAFE0002ull ^ (static_cast<uint64_t>(ncols) << 8) ^ (use_hfma2 ? 1ull : 0ull)};
    const int nb = K / 32;
    const int steps = nb / 16;

    // Build DFlash2 8-row-tiled Q4_0 layout and parallel dense row-major ground truth.
    std::vector<uint8_t> h_q(static_cast<std::size_t>(N) * (K / 2), 0);
    std::vector<__half> h_d(static_cast<std::size_t>(N) * nb);
    std::vector<int8_t> h_xq(static_cast<std::size_t>(ncols) * K);
    std::vector<float> h_xd(static_cast<std::size_t>(ncols) * nb);

    // Populate tiled Q4_0 weights: for each 8-row group, step st, row r in 0..7, lane in 0..31 -> 8 bytes (16 nibbles)
    // Mapping of 16 elements inside lane's 8 bytes (uint2 raw = {raw.x, raw.y}):
    //   w0=(raw.x & 0x000F000F) -> elems (0,2), w1=((raw.x>>8) & 0x000F000F) -> elems (1,3)
    //   w2=((raw.x>>4) & 0x000F000F) -> elems (4,6), w3=((raw.x>>12) & 0x000F000F) -> elems (5,7)
    //   w4..w7 from raw.y -> elems (8..15).
    for (int i = 0; i < static_cast<int>(h_q.size()); ++i) h_q[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
    for (auto& d : h_d) d = __float2half(rng.uniform(-0.1f, 0.1f));
    for (auto& q : h_xq) q = static_cast<int8_t>(static_cast<int>(rng.next() % 251u) - 125);
    for (auto& d : h_xd) d = rng.uniform(0.01f, 0.1f);

    uint8_t* d_q = nullptr;
    __half* d_d = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xd = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_q, h_q.size()));
    CK(cudaMalloc(&d_d, h_d.size() * sizeof(__half)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_xd, h_xd.size() * sizeof(float)));
    CK(cudaMalloc(&d_out, static_cast<std::size_t>(ncols) * N * sizeof(float)));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_d, h_d.data(), h_d.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xd, h_xd.data(), h_xd.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (use_hfma2) {
        if (ncols == 8) p100::df2::q4_smallbatch_gemm_kernel<8, 2, true, true><<<N / 16, 256, 0, nullptr>>>(d_q, d_d, d_xq, d_xd, d_out, K, N, ncols);
        else            p100::df2::q4_smallbatch_gemm_kernel<4, 1, false, true><<<N / 4, 128, 0, nullptr>>>(d_q, d_d, d_xq, d_xd, d_out, K, N, ncols);
    } else {
        if (ncols == 8) p100::df2::q4_smallbatch_gemm_kernel<8, 2, true, false><<<N / 16, 256, 0, nullptr>>>(d_q, d_d, d_xq, d_xd, d_out, K, N, ncols);
        else            p100::df2::q4_smallbatch_gemm_kernel<4, 1, false, false><<<N / 4, 128, 0, nullptr>>>(d_q, d_d, d_xq, d_xd, d_out, K, N, ncols);
    }
    CK(cudaDeviceSynchronize());

    std::vector<float> h_out(static_cast<std::size_t>(ncols) * N);
    CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Exact FP64 oracle matching the exact 8-row-tiled Q4_0 layout
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (int row_g = 0; row_g < N; row_g += 8) {
        const uint2* wq_base = reinterpret_cast<const uint2*>(h_q.data() + static_cast<std::size_t>(row_g) * (K / 2));
        const __half* wd_base = h_d.data() + static_cast<std::size_t>(row_g) * nb;
        for (int r = 0; r < 8; ++r) {
            const int row = row_g + r;
            for (int c = 0; c < ncols; ++c) {
                double acc = 0.0;
                for (int st = 0; st < steps; ++st) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint2 raw = wq_base[static_cast<std::size_t>(st) * 256 + r * 32 + lane];
                        const double dw = static_cast<double>(__half2float(wd_base[static_cast<std::size_t>(st) * 128 + r * 16 + (lane >> 1)]));
                        const double xsc = static_cast<double>(h_xd[static_cast<std::size_t>(c) * nb + st * 16 + (lane >> 1)]);
                        const int8_t* xp = h_xq.data() + static_cast<std::size_t>(c) * K + (st * 32 + lane) * 16;
                        int nib[16];
                        uint32_t words[2] = {raw.x, raw.y};
                        for (int w = 0; w < 2; ++w) {
                            uint32_t u = words[w];
                            nib[w * 8 + 0] = static_cast<int>(u & 0xFu) - 8;
                            nib[w * 8 + 1] = static_cast<int>((u >> 8) & 0xFu) - 8;
                            nib[w * 8 + 2] = static_cast<int>((u >> 16) & 0xFu) - 8;
                            nib[w * 8 + 3] = static_cast<int>((u >> 24) & 0xFu) - 8;
                            nib[w * 8 + 4] = static_cast<int>((u >> 4) & 0xFu) - 8;
                            nib[w * 8 + 5] = static_cast<int>((u >> 12) & 0xFu) - 8;
                            nib[w * 8 + 6] = static_cast<int>((u >> 20) & 0xFu) - 8;
                            nib[w * 8 + 7] = static_cast<int>((u >> 28) & 0xFu) - 8;
                        }
                        int dot16 = 0;
                        for (int k = 0; k < 16; ++k) dot16 += nib[k] * static_cast<int>(xp[k]);
                        acc += dw * xsc * static_cast<double>(dot16);
                    }
                }
                const double diff = static_cast<double>(h_out[static_cast<std::size_t>(c) * N + row]) - acc;
                if (std::fabs(diff) > max_abs) max_abs = std::fabs(diff);
                num += diff * diff;
                den += acc * acc;
            }
        }
    }
    const double rel_rms = std::sqrt(num / (den + 1e-30));
    const double tol = use_hfma2 ? 2e-3 : 1e-5;
    std::printf("[DF2_Q4]     mode=%-5s K=%4d N=%4d M=%d max_abs=%.3e rel_rms=%.3e\n",
                use_hfma2 ? "HFMA2" : "XMAD", K, N, ncols, max_abs, rel_rms);
    if (rel_rms > tol) {
        std::fprintf(stderr, "FAIL DF2_Q4 rel_rms=%.3e > %.3e\n", rel_rms, tol);
        std::exit(1);
    }

    CK(cudaFree(d_q));
    CK(cudaFree(d_d));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_xd));
    CK(cudaFree(d_out));
}

}  // namespace

int main() {
    for (bool hfma2 : {false, true}) {
        test_q8_inplace_case(512, 256, 1, hfma2);
        test_q8_inplace_case(2048, 512, 4, hfma2);
        test_q8_inplace_case(4096, 128, 8, hfma2);   // exercises K-tiling <= 32 KB!
    }
    for (bool hfma2 : {false, true}) {
        test_df2_q4_case(2048, 256, 1, hfma2);
        test_df2_q4_case(2048, 256, 4, hfma2);
        test_df2_q4_case(2048, 512, 8, hfma2);
    }
    std::printf("PASS test_q8_inplace_and_q4_df2\n");
    return 0;
}
