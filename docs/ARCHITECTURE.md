# `p100-kit` Architecture & Design Contract

## 1. Silicon Model: NVIDIA Tesla P100 (GP100, `sm_60`)

| Property | Value | Design Implication |
|---|---|---|
| Architecture | Pascal GP100 (`sm_60`), 56 SMs | Warp size 32; 64 KiB SMEM/SM (48 KiB default/CTA); 4 MiB L2 |
| Memory | 16 GiB HBM2, `732 GB/s` peak (`715 MHz`) | Decode is HBM2 bandwidth-bound; coalesce 128-bit `LDG.128` loads |
| INT8 `dp4a` | **Absent** (added in `sm_61`) | Replace `vmad.s32` with `prmt.b32` sign-extension + full-rate 16-bit `mad.wide.s16` (`XMAD`) |
| Tensor Cores | **Absent** (added in `sm_70`) | Use GP100's 2x-rate native FP16 `__hfma2` (`18.7-21.2 TFLOPS`) and `cublasHgemm` |
| L1 Data Cache | Bypasses ordinary global loads by default | Use `__ldg()` read-only cache path or opt-in `-Xptxas=-dlcm=ca` for lookup-heavy kernels |
| CUDA Toolkit | **CUDA 12.x** (tested: CUDA 12.9) | CUDA 13+ removed `sm_60`; CMake fails fast if `CUDAToolkit_VERSION_MAJOR >= 13` |

## 2. Hub-and-Spoke Contract

Mirrors `webzone/gfx906-kit`:

1. **Layer 1 Hub (`p100-kit`):** Header-only C++20/CUDA library. Zero AI engine headers, zero model structs, zero engine build-system coupling. Every module ships standalone `ctest` FP64-oracle verification.
2. **Layer 2 Spokes (`strata-p100`, `inkling2-p100`, `llama-p100`, `vllm-p100`):** Vendor a tagged `p100-kit` release via `tools/sync_to_spoke.py`. `P100_KIT_MANIFEST.json` pins every vendored file by SHA-256. Spokes run `verify_p100_kit.py` before merge to reject local drift.

## 3. Attribution & License Cleanliness

- `p100-kit` is licensed under Apache-2.0.
- GGUF binary block definitions match MIT-licensed `ggml`/`llama.cpp`.
- Pascal GP100 XMAD, PRMT LUT, planar `Q8_P`/`Q4_P` HFMA2 GEMV, and HFMA2 int8 decode attention algorithms draw on MIT-licensed commits (`<= eb3d2e4`) of `zzzprojectpage/P100-Strata-Special-Kernels` (prior to the post-`eb3d2e4` license change at `86d5528`), re-engineered into clean, standalone Layer-1 headers with independent FP64-oracle test coverage.
