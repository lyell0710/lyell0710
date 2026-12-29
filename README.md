<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner_light.svg">
    <img alt="Yuzhang Li — CUDA / Hopper PTX / Triton Kernel Engineering & LLM Inference Systems" src="assets/banner_light.svg" width="100%">
  </picture>
</p>

Focused on hand-written GPU kernels (`CUDA C++ / PTX / Triton`) and LLM inference system co-optimization across **Ampere A100**, **Ada RTX 4090**, **Hopper H100 NVL**, and **Blackwell SM121**—pairing instruction-level optimization with full-model `CUDA Graph` capture, strict numerical/memory safety gates (`0 spill`, `memcheck 0 errors`), and transparent hardware-regime attribution.

---

### Featured Repositories

#### 1. [`Kernel_Optimazation-public`](https://github.com/lyell0710/Kernel_Optimazation-public) — Hopper `sm_90a` PTX GEMM & 3-Gen MoE Grouped GEMM

[![CI](https://github.com/lyell0710/Kernel_Optimazation-public/actions/workflows/ci.yml/badge.svg)](https://github.com/lyell0710/Kernel_Optimazation-public/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0-0969DA)](https://github.com/lyell0710/Kernel_Optimazation-public/releases/tag/v1.0.0)
![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2013.2-76B900?logo=nvidia&logoColor=white)
![Arch](https://img.shields.io/badge/Arch-sm__80%20%7C%20sm__89%20%7C%20sm__90a-0B5FFF)

- **Hopper `sm_90a` GEMM (`v8a → v8e`):** Pure inline `sm_90a` PTX (`WGMMA m64n256k16` + 2D TMA Load/Store + 4-stage `mbarrier` + 1P/2C Warp Specialization + 2D L2 Swizzle `8192³ +28.1%`) achieves **`99.4% / 100.8% / 101.2%`** of live `cuBLAS` on H100 NVL under 400W sustained steady-state (`nsys` 6,140-run mean **`99.5%`**) and **`486.5 TFLOPS (90.6%)`** at unthrottled boost clocks (`0 bytes spill`, `rel_L2 = 0`).
- **3-Gen Variable-Length MoE Grouped GEMM (`v1 → v3`):** Zero-D2H GPU exclusive-scan task table ($Q \le \lceil R/B_M \rceil + E - 1$, `4096/4096` CPU bounds PASS) proves `Static ≈ Tight` and exposes the **3-gen reversal**: `Persistent` beats `Static` **`1.44–1.94×`** on A100/4090 (suppressing 346 MB weight L2 thrashing), flipping back to `Static` on H100 (`3.4 TB/s` HBM3); register-fused SwiGLU cuts H100 latency **`25.5%–35.1%`** (`memcheck 0 errors`).

#### 2. [`triton-kernels`](https://github.com/lyell0710/triton-kernels) — Shared-Table Triton Fused MoE (`26L CUDA Graph`), FA2 & Pipelined GEMM

[![CI](https://github.com/lyell0710/triton-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/lyell0710/triton-kernels/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0-0969DA)](https://github.com/lyell0710/triton-kernels/releases/tag/v1.0.0)
![Triton](https://img.shields.io/badge/Triton-3.6%20%7C%203.8-00A67E)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%202.14-EE4C2C?logo=pytorch&logoColor=white)

- **Shared-Table Triton Fused MoE & 26-Layer `DeepSeek-V2-Lite`:** Hits **`250.9 TFLOPS` (`2.00×`** PyTorch 2.14.1 `torch._grouped_mm`) on H100 NVL; 26-layer drop-in achieves **`144/144`** exact greedy match (Decode **`4.76×`** vs. HF), bit-exact full-model **`CUDA Graph` (`diff = 0.0`, `44×` host launch collapse, `B=1 11.13 ms`)**, and `vLLM`-aligned `fused_moe` crossover (`T ≤ 512` wins `1.07–1.28×`, yields `1.25–1.41×` at `T = 2048`).
- **FlashAttention-2 & Pipelined GEMM:** Triton FA2 reaches **`87%` fwd / `91.2%` bwd** of `SDPA-flash` (`6/6` autograd gates, contrasted with `28%` CUDA `wmma` architecture tax); 3-stage pipelined GEMM matches live `cuBLAS` at **`159.4 ± 1.2 TFLOPS`** (`metadata.shared` proves Triton 3.6 `num_stages = N` allocates `N − 1` SMEM buffers).

---

### Core Stack

- **GPU Kernels:** `CUDA C++` · `Triton` · Hopper PTX (`WGMMA` / 2D `TMA` / `mbarrier` / Warp Specialization) · `mma.sync` / `cp.async` · MoE Grouped GEMM
- **Inference & Systems:** `SGLang` / `vLLM` · MoE Routing & Epilogue Fusion · `CUDA Graph` · Tree Speculative Decoding · KV / Mamba Cache · `W4A4 MXMMA`
- **Profiling & Verification:** `Nsight Systems` / `Nsight Compute` / `cuobjdump` (PTX & SASS) · `compute-sanitizer` · Roofline & Power-Cap Attribution · `C++17` / `Python` / `PyTorch`

---

### Engineering Protocol

- **Paired Live Baselines & Multi-Round Stability:** Every speedup is measured side-by-side against live official libraries (`cuBLAS`, `SDPA-flash`, `torch._grouped_mm`, `vLLM`-aligned `fused_moe`) with variance tracking.
- **Zero-Compromise Verification:** Full-element FP32/FP64 error gates (`rel_L2`, `144/144` exact greedy tokens), `0 bytes spill`, and `compute-sanitizer memcheck` (`0 errors`).
- **Transparent Boundaries & Negative Results:** Power-cap throttling (`400W` steady-state vs. boost), `T = 2048` prefill crossovers, and hardware-dependent reversals are documented alongside wins.

---

Contact: `lyell0710@gmail.com`
