// tests/test_primitives.cu - Standalone Tesla P100 (sm_60) unit tests for p100_kit/core/*.h.
#include "p100_kit/p100_primitives.h"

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

struct PrimOut {
    int dp4a_extreme;
    int dp4a_neg;
    int dp4a_rand_fails;
    uint32_t iq4nl_lut8_t0;
    uint32_t iq4nl_lut8_t1;
    int iq4nl_lut4_vals[4];
    float s8x4_h2_vals[256];
    float s8_div128_vals[256];
    float u4_h2_vals[16];
    uint32_t ld32_a0;
    uint32_t ld32_a2;
    uint32_t funnel_a0[8];
    uint32_t funnel_a2[8];
    float sum4_out[32];
    float sum8_out[32];
    float sum16_out[32];
    float sum32_out[32];
    float max32_out[32];
    float red8_out[32];
    float red12_out[32];
};

__global__ void test_primitives_kernel(const uint8_t* raw_buf, const int* rand_a, const int* rand_b,
                                       const int* rand_c, const int* rand_ref, int n_rand, PrimOut* out) {
    const int lane = static_cast<int>(threadIdx.x);   // 0..31 (one warp32)

    if (lane == 0) {
        // 1. dp4a_xmad signed extremes: {-128, 127, -5, 13} . {-128, -1, 10, 7} + 100 = 16398
        const int a = static_cast<int>(0x0DFB7F80u);
        const int b = static_cast<int>(0x070AFF80u);
        out->dp4a_extreme = p100::dp4a_xmad(a, b, 100);
        // {127, -128, 100, -100} . {-128, 127, -50, 50} = -42512
        out->dp4a_neg = p100::dp4a_xmad(static_cast<int>(0x9C64807Fu), static_cast<int>(0x32CE7F80u), 0);

        int rfails = 0;
        for (int i = 0; i < n_rand; ++i) {
            if (p100::dp4a_xmad(rand_a[i], rand_b[i], rand_c[i]) != rand_ref[i]) ++rfails;
        }
        out->dp4a_rand_fails = rfails;

        // 2. IQ4_NL PRMT LUTs
        // q4 = 0x76543210 -> nibbles [0,1,2,3,4,5,6,7] -> t0 = lut[0..3], t1 = lut[4..7]
        p100::iq4nl_lut8_prmt(0x76543210u, out->iq4nl_lut8_t0, out->iq4nl_lut8_t1);
        const uint32_t iq_nibs[4] = {0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu};
        for (int i = 0; i < 4; ++i) out->iq4nl_lut4_vals[i] = p100::iq4nl_lut4_prmt(iq_nibs[i]);

        // 3. s8x4_to_h2 across all 256 signed int8 values [-128..127]
        for (int g = 0; g < 64; ++g) {
            const uint8_t b0 = static_cast<uint8_t>(static_cast<int8_t>(4 * g + 0 - 128));
            const uint8_t b1 = static_cast<uint8_t>(static_cast<int8_t>(4 * g + 1 - 128));
            const uint8_t b2 = static_cast<uint8_t>(static_cast<int8_t>(4 * g + 2 - 128));
            const uint8_t b3 = static_cast<uint8_t>(static_cast<int8_t>(4 * g + 3 - 128));
            const uint32_t packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                                    (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
            __half2 lo, hi;
            p100::s8x4_to_h2(packed, lo, hi);
            const float2 fl = __half22float2(lo);
            const float2 fh = __half22float2(hi);
            out->s8x4_h2_vals[4 * g + 0] = fl.x;
            out->s8x4_h2_vals[4 * g + 1] = fl.y;
            out->s8x4_h2_vals[4 * g + 2] = fh.x;
            out->s8x4_h2_vals[4 * g + 3] = fh.y;
        }

        // 4. s8_pair_to_h2_div128 across all 256 biased values [0..255] -> (i - 128) / 128.0
        for (int i = 0; i < 128; ++i) {
            const uint32_t pair = static_cast<uint32_t>(2 * i) | (static_cast<uint32_t>(2 * i + 1) << 16);
            const float2 f = __half22float2(p100::s8_pair_to_h2_div128(pair));
            out->s8_div128_vals[2 * i + 0] = f.x;
            out->s8_div128_vals[2 * i + 1] = f.y;
        }

        // 5. u4_pair_to_h2 across all 16 nibble values [0..15] -> (i - 8)
        for (int i = 0; i < 8; ++i) {
            const uint32_t pair = static_cast<uint32_t>(2 * i) | (static_cast<uint32_t>(2 * i + 1) << 16);
            const float2 f = __half22float2(p100::u4_pair_to_h2(pair));
            out->u4_h2_vals[2 * i + 0] = f.x;
            out->u4_h2_vals[2 * i + 1] = f.y;
        }

        // 6. Unaligned 2-byte loaders (aligned mod 4 vs offset +2)
        out->ld32_a0 = p100::ld32_a2(raw_buf + 0);
        out->ld32_a2 = p100::ld32_a2(raw_buf + 2);
        uint32_t tmp0[8], tmp2[8];
        p100::load32_a2_funnel(raw_buf + 0, tmp0);
        p100::load32_a2_funnel(raw_buf + 2, tmp2);
        for (int i = 0; i < 8; ++i) {
            out->funnel_a0[i] = tmp0[i];
            out->funnel_a2[i] = tmp2[i];
        }
    }

    // 7. Warp32 reductions and half-warp reduce-scatter
    const float fv = static_cast<float>(lane + 1);
    out->sum4_out[lane]  = p100::subwarp_sum<4>(fv);
    out->sum8_out[lane]  = p100::subwarp_sum<8>(fv);
    out->sum16_out[lane] = p100::subwarp_sum<16>(fv);
    out->sum32_out[lane] = p100::subwarp_sum<32>(fv);
    out->max32_out[lane] = p100::warp32_max(static_cast<float>((lane * 17) % 31 + 3));

    const int lane16 = lane & 15;
    out->red8_out[lane] = p100::reduce8_16(
        static_cast<float>(100 + lane16), static_cast<float>(200 + lane16),
        static_cast<float>(300 + lane16), static_cast<float>(400 + lane16),
        static_cast<float>(500 + lane16), static_cast<float>(600 + lane16),
        static_cast<float>(700 + lane16), static_cast<float>(800 + lane16), lane16);

    float p12[12];
    for (int h = 0; h < 12; ++h) p12[h] = static_cast<float>((h + 1) * 100 + lane16);
    out->red12_out[lane] = p100::reduce12_16(p12, lane16);
}

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // Host arch & clock snapper checks
    check(p100::is_sm60_arch(6, 0), "is_sm60_arch(6, 0)");
    check(!p100::is_sm60_arch(6, 1), "reject sm_61");
    check(!p100::is_sm60_arch(7, 0), "reject sm_70");
    check(p100::align_warp32_threads(1) == 32u, "align_warp32(1)");
    check(p100::align_warp32_threads(33) == 64u, "align_warp32(33)");
    check(p100::align_warp32_threads(1024, 512u) == 512u, "align_warp32 clamp");
    check(p100::snap_p100_sm_clock_mhz(1101) == 1101, "snap 1101");
    check(p100::snap_p100_sm_clock_mhz(1100) == 1088, "snap 1100 -> 1088");
    check(p100::snap_p100_sm_clock_mhz(1328) == 1328, "snap 1328");
    check(p100::snap_p100_sm_clock_mhz(9999) == 1328, "snap 9999 -> 1328");

    cudaDeviceProp prop{};
    CUDA_CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("test_primitives on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // Random dp4a vectors
    constexpr int kRand = 1024;
    std::mt19937 rng(6060);
    std::vector<int> h_a(kRand), h_b(kRand), h_c(kRand), h_ref(kRand);
    for (int i = 0; i < kRand; ++i) {
        h_a[i] = static_cast<int>(rng());
        h_b[i] = static_cast<int>(rng());
        h_c[i] = static_cast<int>(rng());
        int8_t va[4], vb[4];
        std::memcpy(va, &h_a[i], 4);
        std::memcpy(vb, &h_b[i], 4);
        int64_t acc = h_c[i];
        for (int k = 0; k < 4; ++k) acc += static_cast<int64_t>(va[k]) * static_cast<int64_t>(vb[k]);
        h_ref[i] = static_cast<int>(static_cast<uint32_t>(acc));
    }

    std::vector<uint8_t> h_raw(64);
    for (std::size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFFu);

    uint8_t* d_raw = nullptr;
    int *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_ref = nullptr;
    PrimOut* d_out = nullptr;
    CUDA_CK(cudaMalloc(&d_raw, h_raw.size()));
    CUDA_CK(cudaMalloc(&d_a, kRand * sizeof(int)));
    CUDA_CK(cudaMalloc(&d_b, kRand * sizeof(int)));
    CUDA_CK(cudaMalloc(&d_c, kRand * sizeof(int)));
    CUDA_CK(cudaMalloc(&d_ref, kRand * sizeof(int)));
    CUDA_CK(cudaMalloc(&d_out, sizeof(PrimOut)));

    CUDA_CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_a, h_a.data(), kRand * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_b, h_b.data(), kRand * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_c, h_c.data(), kRand * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(d_ref, h_ref.data(), kRand * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemset(d_out, 0, sizeof(PrimOut)));

    test_primitives_kernel<<<1, 32>>>(d_raw, d_a, d_b, d_c, d_ref, kRand, d_out);
    CUDA_CK(cudaGetLastError());
    CUDA_CK(cudaDeviceSynchronize());

    PrimOut h{};
    CUDA_CK(cudaMemcpy(&h, d_out, sizeof(PrimOut), cudaMemcpyDeviceToHost));
    CUDA_CK(cudaFree(d_raw));
    CUDA_CK(cudaFree(d_a));
    CUDA_CK(cudaFree(d_b));
    CUDA_CK(cudaFree(d_c));
    CUDA_CK(cudaFree(d_ref));
    CUDA_CK(cudaFree(d_out));

    check(h.dp4a_extreme == 16398, "dp4a_xmad signed extremes");
    check(h.dp4a_neg == -42512, "dp4a_xmad negative signed extremes");
    check(h.dp4a_rand_fails == 0, "dp4a_xmad 1024 random bit-exact");

    const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    int8_t lut8_lo[4], lut8_hi[4];
    std::memcpy(lut8_lo, &h.iq4nl_lut8_t0, 4);
    std::memcpy(lut8_hi, &h.iq4nl_lut8_t1, 4);
    for (int k = 0; k < 4; ++k) {
        check(lut8_lo[k] == kIQ4NL[k], "iq4nl_lut8_prmt t0");
        check(lut8_hi[k] == kIQ4NL[k + 4], "iq4nl_lut8_prmt t1");
    }
    for (int g = 0; g < 4; ++g) {
        int8_t got[4];
        std::memcpy(got, &h.iq4nl_lut4_vals[g], 4);
        for (int k = 0; k < 4; ++k) check(got[k] == kIQ4NL[g * 4 + k], "iq4nl_lut4_prmt");
    }

    for (int i = 0; i < 256; ++i) {
        check(h.s8x4_h2_vals[i] == static_cast<float>(i - 128), "s8x4_to_h2 exact");
        check(h.s8_div128_vals[i] == static_cast<float>(i - 128) / 128.0f, "s8_pair_to_h2_div128 exact");
    }
    for (int i = 0; i < 16; ++i) {
        check(h.u4_h2_vals[i] == static_cast<float>(i - 8), "u4_pair_to_h2 exact");
    }

    uint32_t exp0 = 0, exp2 = 0;
    std::memcpy(&exp0, h_raw.data() + 0, 4);
    std::memcpy(&exp2, h_raw.data() + 2, 4);
    check(h.ld32_a0 == exp0, "ld32_a2 offset 0");
    check(h.ld32_a2 == exp2, "ld32_a2 offset 2");
    for (int i = 0; i < 8; ++i) {
        uint32_t w0 = 0, w2 = 0;
        std::memcpy(&w0, h_raw.data() + 4 * i, 4);
        std::memcpy(&w2, h_raw.data() + 2 + 4 * i, 4);
        check(h.funnel_a0[i] == w0, "load32_a2_funnel offset 0");
        check(h.funnel_a2[i] == w2, "load32_a2_funnel offset 2");
    }

    for (int lane = 0; lane < 32; ++lane) {
        auto exp_sum = [&](int W) {
            const int base = lane & ~(W - 1);
            float s = 0.0f;
            for (int k = 0; k < W; ++k) s += static_cast<float>(base + k + 1);
            return s;
        };
        check(h.sum4_out[lane]  == exp_sum(4),  "subwarp_sum<4>");
        check(h.sum8_out[lane]  == exp_sum(8),  "subwarp_sum<8>");
        check(h.sum16_out[lane] == exp_sum(16), "subwarp_sum<16>");
        check(h.sum32_out[lane] == exp_sum(32), "subwarp_sum<32>");
        check(h.max32_out[lane] == 33.0f,       "warp32_max");

        const int l16 = lane & 15;
        const int h8 = l16 >> 1;
        const float exp_r8 = 16.0f * static_cast<float>((h8 + 1) * 100) + 120.0f;
        check(h.red8_out[lane] == exp_r8, "reduce8_16");
        if (l16 < 12) {
            const float exp_r12 = 16.0f * static_cast<float>((l16 + 1) * 100) + 120.0f;
            check(h.red12_out[lane] == exp_r12, "reduce12_16");
        }
    }

    std::printf("test_primitives: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
