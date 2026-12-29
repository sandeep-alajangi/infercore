# infercore

**A clean-room, first-principles C++20 / Apple Metal MSL / Accelerate AMX+NEON / CUDA LLM inference engine and serving runtime.**

Built to expose every critical systems lever of modern autoregressive serving without hiding behind opaque frameworks: zero-copy POSIX `mmap` Safetensors loading, hardware-specialized quantization & online-softmax FlashAttention-2 kernels, OS-style Paged KV-Cache virtual memory with Copy-on-Write (CoW) and preemption, SGLang-style Radix-Tree prefix caching, Sarathi chunked-prefill continuous batching, and lock-free `/inferz` roofline telemetry + Perfetto tracing.

Verified end-to-end on real **Qwen2.5-1.5B-Instruct** (`1.54B` parameters, `3.10 GB` BF16 Safetensors) on an **Apple M5 Pro** (18-core CPU, 20-core Metal 4 GPU, 48 GB unified memory) against a clean-room PyTorch FP32 reference (`cosine_similarity = 1.000000`, `max_abs_err = 0.00025`, `5/5` top-5 token match), with **5/5 ASan+UBSan** and **5/5 TSan** sanitizer verification.

> **Companion Technical Deep Dive:** Read the full first-principles architecture & math walkthrough at **[sandeep-alajangi.github.io/posts/infercore-llm-inference-from-scratch.html](https://sandeep-alajangi.github.io/posts/infercore-llm-inference-from-scratch.html)**.

---

## Live `/inferz` Profiler Preview

![infercore /inferz Live Profiler Preview](docs/assets/inferz_preview.png)

---

## Architecture Overview

```mermaid
flowchart TB
    Client["Client / OpenAI POST /v1/completions & GET /inferz"] --> HTTP["POSIX HTTP/1.1 Server<br/>src/server/http_server.cpp"]
    HTTP --> Sched["ContinuousBatchScheduler<br/>Sarathi Chunked Prefill + SLO Goodput<br/>src/scheduler/scheduler.cpp"]
    Sched --> Radix["RadixPrefixCache<br/>Compressed Trie + Pinning + Cost-Aware LRU<br/>src/memory/radix_cache.cpp"]
    Radix --> PagedKV["PagedKVCache Virtual Memory<br/>BlockTable + CoW + Swap/Recompute<br/>src/memory/kv_cache.cpp"]
    Sched --> Engine["AcceleratedEngine + TransformerModel<br/>Zero-Copy POSIX mmap Safetensors<br/>src/core/engine.cpp"]
    Engine --> CPU["CpuBackend: Accelerate AMX + ARM64 NEON<br/>F32/F16/INT8/INT4 + FlashAttention-2<br/>src/backends/cpu_backend.cpp"]
    Engine --> Metal["MetalBackend: Runtime MSL GPU Shaders<br/>RMSNorm, FlashAttention-2, F16/I8/I4 GEMV<br/>src/backends/metal_backend.mm"]
    Engine -.-> CUDA["Portable NVIDIA CUDA / Cloud Runner<br/>backends/cuda/cuda_kernels.cu<br/>cloud/run_cuda_bench.py"]
    Sched --> SPSC["Lock-Free SPSC Ring Buffer (alignas 64)<br/>Perfetto Trace JSON + Roofline Classifier<br/>src/profiler/telemetry.cpp"]
    SPSC --> HTTP
```

---

## Real Apple M5 Pro Benchmarks (Qwen2.5-1.5B-Instruct)

All charts below are generated directly from [`benchmarks/results/summary.json`](benchmarks/results/summary.json), [`benchmarks/results/kernels.csv`](benchmarks/results/kernels.csv), [`benchmarks/results/scheduler_sweep.csv`](benchmarks/results/scheduler_sweep.csv), and [`benchmarks/results/pytorch_verification.json`](benchmarks/results/pytorch_verification.json) via [`python/plot_benchmarks.py`](python/plot_benchmarks.py).

### 1. Real Qwen2.5-1.5B-Instruct Decode Speed & Single-Kernel DRAM Bandwidth

![Hardware Kernels and Real Qwen2.5-1.5B-Instruct Throughput](docs/assets/roofline_decode.png)

### 2. Virtual-Memory Paged KV-Cache & Radix-Tree Prefix Reuse

![Paged KV-Cache Fragmentation, CoW, and Radix Prefix Cache](docs/assets/kv_fragmentation_radix.png)

### 3. Sarathi Chunked Prefill Sweep & Joint-SLO Goodput Frontier

![Sarathi Chunked Prefill Pareto Curve](docs/assets/sarathi_pareto.png)

> **Methodology note on Suite 4 (Sarathi sweep):** Suite 4 executes the real C++20 `ContinuousBatchScheduler`, `PagedKVCache`, `RadixPrefixCache`, and `PerfettoTracer` over a 24-request mixed chat + 1K RAG arrival trace against a roofline-calibrated M5 Pro step-latency model (`T(N) = 11.5 + 0.14·N ms`) to isolate scheduling & SLO dynamics cleanly. Suites 1 & 5 measure real hardware kernel and real Qwen2.5-1.5B-Instruct weight wall-clock execution directly on the Apple M5 Pro.

### Summary Table

| Subsystem / Benchmark | Metric | Measured Result |
| :--- | :--- | :--- |
| **Zero-Copy `mmap` Load** | 3.10 GB `model.safetensors` open + header parse | **5.47 ms** |
| **PyTorch Logit Parity** | `cpu_f32_amx` vs PyTorch FP32 (151,936 vocab) | `max_err = 0.000247`, `cos = 1.000000`, **5/5 top-5** |
| **PyTorch Logit Parity** | `metal_f16` (runtime MSL GPU) vs PyTorch FP32 | `max_err = 0.000250`, `cos = 1.000000`, **5/5 top-5** |
| **Real Qwen2.5-1.5B Decode** | `cpu_accelerate_neon` INT8 (`g=32`, 1.74 GB) | **43.67 tok/s** (TPOT **22.90 ms**) |
| **Real Qwen2.5-1.5B Decode** | `cpu_accelerate_neon` INT4 (`g=32`, 0.97 GB) | **39.98 tok/s** (TPOT **25.02 ms**, 3.2× smaller) |
| **Real Qwen2.5-1.5B Decode** | `cpu_accelerate_neon` FP16 (3.09 GB) | **38.05 tok/s** (TPOT **26.28 ms**, **117.49 GB/s**) |
| **Real Qwen2.5-1.5B Prefill** | `cpu_accelerate_neon` FP32 AMX (`cblas_sgemm`) | **202.99 tok/s** (137.94 ms for 28-token prompt) |
| **Real Qwen2.5-1.5B Metal GPU** | `metal_msl_gpu` INT8 / INT4 / FP16 (per-op sync) | **18.86 / 18.57 / 17.09 tok/s** (`kHostSchedulerBound`; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)) |
| **Single-Kernel Bandwidth** | GEMV `32768 × 1536` CPU NEON FP16 / Metal GPU INT8 | **213.73 GB/s** (CPU F16) / **140.67 GB/s** (Metal I8) |
| **FlashAttention-2 (S=512, GQA)** | CPU NEON & Metal GPU vs Naive Scalar Attention | **17.40×** (2.97 ms) / **13.66×** (3.79 ms) vs 51.74 ms |
| **Paged KV-Cache Memory** | Fragmentation vs naive contiguous (`max_seq=512`) | **47.96% → 2.67%** internal (**0.00%** external) |
| **Paged KV-Cache CoW Fork** | 8-way parallel sampling on 256-tok shared prompt | **23 vs 136 blocks** (**83.09%** KV memory saved) |
| **Radix-Tree Prefix Cache** | 45 multi-turn persona requests (18,000 query toks) | **83.73% token hit rate** (**6.15×** prefill speedup, **3.13 µs/op**) |
| **Sarathi Chunked Prefill** | `B=128` vs unchunked baseline (calibrated step model) | **ITL P99: 157.80 → 29.42 ms** (**5.36×**), **Goodput: 5.41 → 7.23 req/s** (**+33.6%**) |

---

## 60-Second Quickstart

### 1. Build & Run Full Unit + Sanitizer Suite (ASan/UBSan, Full TSan, Release)

```bash
# AddressSanitizer + UndefinedBehaviorSanitizer (5/5 suites, 25 tests)
cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan --output-on-failure

# Full ThreadSanitizer across all 5 suites (zero data races)
cmake --preset debug-tsan && cmake --build --preset debug-tsan && ctest --preset debug-tsan --output-on-failure

# Release Native (-O3 -mcpu=native)
cmake --preset release-native && cmake --build --preset release-native && ctest --preset release-native --output-on-failure
```

### 2. Run Real Qwen2.5-1.5B Benchmarks, PyTorch Verification & Charts

```bash
# Run all 5 benchmark suites + export compact 28 KB Perfetto trace
./build/release-native/infercore_bench \
  --model-dir /path/to/qwen2.5-1.5b \
  --out-dir benchmarks/results

# Verify exact FP32/FP16/INT8/INT4 logits & greedy text generation against PyTorch
python3 python/verify_pytorch.py \
  --model-dir /path/to/qwen2.5-1.5b \
  --cli build/release-native/infercore_cli \
  --out benchmarks/results/pytorch_verification.json

# Regenerate all 4 visual charts in docs/assets/
python3 python/plot_benchmarks.py
```

Open [`benchmarks/results/infercore_trace.json`](benchmarks/results/infercore_trace.json) directly in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect the Sarathi chunked-prefill timeline.

### 3. Start Live `/inferz` Profiler & OpenAI-Compatible Server

```bash
./build/release-native/infercore_cli \
  --model-dir /path/to/qwen2.5-1.5b \
  --backend cpu --precision i8 --serve 8080
# Live endpoints: http://127.0.0.1:8080/inferz | /inferz.json | /trace.json | POST /v1/completions
```

### 4. Portable Cloud NVIDIA GPU Validation (1x–4x A100 / H100 / L4)

```bash
python3 cloud/run_cuda_bench.py --out benchmarks/results/cuda_summary.json
```

---

## Learn From First Principles (Commit-by-Commit Guide)

This repository is structured as clean, self-contained engineering milestones you can read bottom-up in `git log`:

| Milestone | Commit | What You Learn & Key Files |
| :--- | :---: | :--- |
| **1. Core Model & Zero-Copy Loader** | `9ae2dc2` | POSIX `mmap` Safetensors parsing, IEEE-754 BF16/FP16 RNE math, Qwen2/Llama NeoX RoPE, GQA, SwiGLU, roofline equations (`src/core/`) |
| **2. Hardware Kernels (AMX, NEON, Metal, CUDA)** | `b83a031` | Apple Accelerate AMX `cblas_sgemm`, ARM64 NEON vector nibble unpacking, runtime-compiled Metal MSL shaders (`newLibraryWithSource`), FlashAttention-2 online softmax, portable CUDA (`src/backends/`, `backends/cuda/`) |
| **3. Virtual-Memory Paged KV-Cache** | `cda99d1` | Fixed-size physical page pool (`block_size=16`), per-sequence `BlockTable`, Copy-on-Write (`fork_sequence`, `cow_materialize`), `SwapToHostRam` vs `Recompute` preemption (`src/memory/kv_cache.cpp`) |
| **4. SGLang-Style Radix Prefix Cache** | `db1e0ac` | Compressed token-block trie, handle-stable mid-edge `split_node`, active-path pin protection, leaf-first cost-aware LRU eviction (`src/memory/radix_cache.cpp`) |
| **5. Continuous Batching, `/inferz` & Perfetto** | `afdf6ef` | Sarathi chunked prefill piggybacking, joint TTFT/TPOT Goodput, cache-line-isolated lock-free SPSC ring buffer (`alignas(64)`), Chrome/Perfetto JSON export, POSIX HTTP server (`src/scheduler/`, `src/profiler/`, `src/server/`) |
| **6. Real Qwen2.5-1.5B Benchmarks & Deep Docs** | `92f026a` | Multi-threaded `AcceleratedEngine`, PyTorch logit equivalence check, real M5 Pro roofline & scheduler sweep (`benchmarks/`, `python/verify_pytorch.py`, `docs/`) |
| **7. Independent Cross-Model Hardening** | `e916459` | Swap-in/preemption livelock fix, `Recompute` state/TTFT preservation, Metal/CUDA alignment & cache-ID guards, JSON/Safetensors overflow hardening, HTTP `SIGPIPE`/413/XSS defense + regression suite |

---

## Documentation

- [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md) — Exact parameter, KV-cache, roofline arithmetic-intensity, online-softmax FlashAttention-2, paged fragmentation, queueing, and C++20 acquire/release memory-ordering math.
- [`docs/DESIGN.md`](docs/DESIGN.md) — Subsystem architecture, invariants, data structures, and tradeoffs across memory, kernels, scheduling, and telemetry.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete real Apple M5 Pro benchmark tables, PyTorch verification breakdown, roofline gap analysis, and Sarathi chunk-budget sweep.
- [`docs/DEEP_DIVE_QA.md`](docs/DEEP_DIVE_QA.md) — Staff ML Systems whiteboard deep-dive questions and quantitative answers mapped to `infercore` internals.

---

## License

MIT License — see [`LICENSE`](LICENSE). Clean-room implementation built strictly on open standards (Safetensors, IEEE-754, Metal MSL, CUDA, Chrome/Perfetto Trace Event JSON).
