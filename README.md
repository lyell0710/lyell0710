## Yuzhang Li (李玉章)

**M.S. in Electrical & Computer Engineering, UC Davis** (2027) · **CUDA Kernel Engineering · LLM Inference Optimization · AI Infra**

Focused on hand-written GPU kernels (`CUDA C++ / PTX / Triton`) and LLM inference system co-optimization across **Ampere A100**, **Ada RTX 4090**, **Hopper H100 NVL**, and **Blackwell SM121**—pairing instruction-level optimization with full-model `CUDA Graph` capture, strict numerical/memory safety gates (`0 spill`, `memcheck 0 errors`), and transparent hardware-regime attribution.

---

### Featured Repositories

| Repository | Scope | Key Verified Results |
|---|---|---|
| **[Kernel_Optimazation-public](https://github.com/lyell0710/Kernel_Optimazation-public)** | **Hopper `sm_90a` PTX GEMM (`v8a → v8e`) & 3-Gen Variable-Length MoE Grouped GEMM (`v1 → v3`)** | Pure `sm_90a` PTX (`WGMMA m64n256k16` + 2D TMA Load/Store + 4-stage `mbarrier` + 1P/2C Warp Spec + 2D L2 Swizzle `8192³ +28.1%`) hits **`99.4%–101.2%`** of live `cuBLAS` on H100 NVL (400W sustained steady-state; **`486.5 TFLOPS / 90.6%`** unthrottled boost, `0 spill`, `rel_L2=0`). Zero-D2H GPU-table MoE Grouped GEMM proves `Static ≈ Tight` and reveals the **3-gen reversal** (`Persistent` wins **`1.44–1.94×`** on A100/4090, flipping to `Static` on H100 `3.4 TB/s` HBM3); register-fused SwiGLU cuts H100 latency **`25–35%`**. |
| **[triton-kernels](https://github.com/lyell0710/triton-kernels)** | **Shared-Table Triton Fused MoE (26L `DeepSeek-V2-Lite` `CUDA Graph`), FlashAttention-2 & Pipelined GEMM** | Shared-table Triton MoE hits **`250.9 TFLOPS` (`2.00×`** PyTorch 2.14.1 `torch._grouped_mm`) on H100 NVL. Full 26-layer `DeepSeek-V2-Lite` drop-in achieves **`144/144`** exact greedy match (Decode **`4.76×`** vs. HF), bit-exact full-model **`CUDA Graph` (`diff=0.0`, `44×` host launch collapse, `B=1 11.13 ms`)**, and `vLLM`-style `fused_moe` crossover (`T ≤ 512` wins `1.07–1.28×`). Triton FA2 reaches **`87% / 91%`** of `SDPA-flash` fwd/bwd (contrasted with `28%` CUDA `wmma` tax); 3-stage pipelined GEMM matches `cuBLAS` at **`159.4 TFLOPS`** (`num_stages=N` → `N−1` buffers). |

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

📮 Contact: `lyell0710@gmail.com`
