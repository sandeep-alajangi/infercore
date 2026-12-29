# infercore

**A clean-room, first-principles C++20 / Apple Metal MSL / Accelerate AMX+NEON / CUDA LLM inference engine and serving runtime.**

Built from scratch to expose every critical systems lever of modern autoregressive serving: zero-copy POSIX `mmap` single-file & multi-shard Safetensors loading, GPU-resident single-command-buffer Metal MSL decode + Apple Accelerate AMX/NEON kernels, OS-style Paged KV-Cache virtual memory with Copy-on-Write (CoW) and preemption, SGLang-style Radix-Tree prefix caching, Sarathi chunked-prefill continuous batching, and lock-free `/inferz` roofline telemetry + Perfetto tracing.

Verified end-to-end on real **Qwen2.5-1.5B-Instruct** (`1.54B` params, `3.10 GB`) and **Qwen2.5-7B-Instruct** (`7.62B` params, `15.23 GB` 4-shard checkpoint) on an **Apple M5 Pro** (18-core CPU, 20-core Metal 4 GPU, 48 GB unified memory):
- **138.95 tok/s** (`7.20 ms` TPOT) on Qwen2.5-1.5B INT4 (**9.85×** faster than per-op sync Metal!)
- **49.02 tok/s** (`20.40 ms` TPOT) on Qwen2.5-7B INT4 in **4.42 GB** RAM, and **262.28 GB/s** sustained FP16 decode bandwidth (**~96%** of M5 Pro theoretical DRAM bandwidth!)
- **PyTorch FP32 logit parity**: `cosine_similarity = 1.000000`, `max_abs_err = 0.00028`, **5/5 top-5 match** across single-command-buffer Metal FP16 and CPU AMX FP32
- **5/5 ASan+UBSan** and **5/5 Full TSan** clean (zero warnings, zero leaks, zero data races)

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
    Sched --> Engine["MetalResidentEngine & AcceleratedEngine<br/>Zero-Copy Sharded POSIX mmap Safetensors<br/>src/core/engine.cpp"]
    Engine --> Metal["MetalResidentEngine: 1 MTLCommandBuffer/tok<br/>Fused Bias/Residual GEMV, RoPE, SwiGLU, GQA<br/>src/backends/metal_backend.mm"]
    Engine --> CPU["CpuBackend: Accelerate AMX + ARM64 NEON<br/>F32/F16/INT8/INT4 + FlashAttention-2<br/>src/backends/cpu_backend.cpp"]
    Engine -.-> CUDA["Portable NVIDIA CUDA / Cloud Runner<br/>backends/cuda/cuda_kernels.cu<br/>cloud/run_cuda_bench.py"]
    Sched --> SPSC["Lock-Free SPSC Ring Buffer (alignas 64)<br/>Perfetto Trace JSON + Roofline Classifier<br/>src/profiler/telemetry.cpp"]
    SPSC --> HTTP
```

---

## Real Apple M5 Pro Benchmarks (Qwen2.5-1.5B & Qwen2.5-7B-Instruct)

All charts below are generated directly from [`benchmarks/results/summary.json`](benchmarks/results/summary.json), [`benchmarks/results/qwen7b_summary.json`](benchmarks/results/qwen7b_summary.json), [`benchmarks/results/kernels.csv`](benchmarks/results/kernels.csv), [`benchmarks/results/scheduler_sweep.csv`](benchmarks/results/scheduler_sweep.csv), and [`benchmarks/results/pytorch_verification.json`](benchmarks/results/pytorch_verification.json) via [`python/plot_benchmarks.py`](python/plot_benchmarks.py).

### 1. Profiling-Driven Optimization: 280 GPU Syncs → 1 Command Buffer & 7.6B Scaling

`/inferz` initially flagged Metal GPU decode as **`kHostSchedulerBound`**: single-kernel Metal GEMV hit `140 GB/s`, yet end-to-end 1.5B decode sat at `14–19 tok/s` because ~280 per-op `waitUntilCompleted` roundtrips burned ~42 ms/token. Moving activations, KV cache, RoPE, SwiGLU, and fused bias/residual GEMVs into **one GPU-resident `MTLCommandBuffer` per token** unlocked **3.1×–9.9× higher Metal throughput** on 1.5B and **262.3 GB/s sustained DRAM bandwidth** on 7.6B:

![Metal Single-Command-Buffer Optimization and Qwen2.5-7B Scaling](docs/assets/metal_before_after_7b.png)

### 2. Hardware Kernels & 1.5B Precision Roofline

![Hardware Kernels and Real Qwen2.5-1.5B-Instruct Throughput](docs/assets/roofline_decode.png)

### 3. Virtual-Memory Paged KV-Cache & Radix-Tree Prefix Reuse

![Paged KV-Cache Fragmentation, CoW, and Radix Prefix Cache](docs/assets/kv_fragmentation_radix.png)

### 4. Sarathi Chunked Prefill Sweep & Joint-SLO Goodput Frontier

![Sarathi Chunked Prefill Pareto Curve](docs/assets/sarathi_pareto.png)

> **Methodology note on Suite 4 (Sarathi sweep):** Suite 4 executes the real C++20 `ContinuousBatchScheduler`, `PagedKVCache`, `RadixPrefixCache`, and `PerfettoTracer` over a 24-request mixed chat + 1K RAG arrival trace against a roofline-calibrated M5 Pro step-latency model (`T(N) = 11.5 + 0.14·N ms`) to isolate scheduling & SLO dynamics cleanly. Suites 1, 5, and 6 measure real hardware kernel and real Qwen2.5-1.5B / Qwen2.5-7B-Instruct weight wall-clock execution directly on the Apple M5 Pro.

### Summary Table

| Subsystem / Benchmark | Metric | Measured Result |
| :--- | :--- | :--- |
| **Zero-Copy Sharded `mmap`** | 15.23 GB 4-shard `Qwen2.5-7B` (`index.json`) / 3.10 GB `1.5B` | **8.69 ms** (7B) / **8.90 ms** (1.5B) |
| **PyTorch Logit Parity (1.5B)** | Single-CmdBuf `metal_f16` & `cpu_f32_amx` vs PyTorch FP32 | `max_err = 0.00028` / `0.00025`, `cos = 1.000000`, **5/5 top-5** |
| **Qwen2.5-1.5B Batched Metal** | `metal_msl_single_cmdbuf` INT4 / INT8 / FP16 | **138.95 / 93.89 / 55.35 tok/s** (vs `14.1 / 18.5 / 17.6` per-op sync) |
| **Qwen2.5-7B Batched Metal** | `metal_msl_single_cmdbuf` INT4 (4.42 GB) / INT8 (7.95 GB) | **49.02 tok/s** (20.4 ms) / **30.79 tok/s** (32.5 ms, **244.9 GB/s**) |
| **Qwen2.5-7B Batched Metal** | `metal_msl_single_cmdbuf` FP16 (14.14 GB linear weights) | **18.55 tok/s** (53.9 ms, **262.28 GB/s ≈ 96% peak BW**) |
| **Qwen2.5-7B CPU NEON** | `cpu_accelerate_neon` INT8 / INT4 / FP16 | **15.97 / 13.70 / 11.93 tok/s** (up to **168.7 GB/s** F16) |
| **Single-Kernel Bandwidth** | GEMV `32768 × 1536` CPU NEON F16 / Metal I8 / Metal I4 | **207.34 GB/s** / **140.79 GB/s** / **110.29 GB/s** (`uchar4`) |
| **FlashAttention-2 (S=512, GQA)** | CPU NEON & Metal GPU vs Naive Scalar Attention | **17.87×** (3.05 ms) / **13.93×** (3.91 ms) vs 54.54 ms |
| **Paged KV-Cache Memory** | Fragmentation vs naive contiguous (`max_seq=512`) | **47.96% → 2.67%** internal (**0.00%** external) |
| **Paged KV-Cache CoW Fork** | 8-way parallel sampling on 256-tok shared prompt | **23 vs 136 blocks** (**83.09%** KV memory saved) |
| **Radix-Tree Prefix Cache** | 45 multi-turn persona requests (18,000 query toks) | **83.73% token hit rate** (**6.15×** prefill speedup, **2.48 µs/op**) |
| **Sarathi Chunked Prefill** | `B=128` vs unchunked baseline (calibrated step model) | **ITL P99: 157.80 → 29.42 ms** (**5.36×**), **Goodput: 5.41 → 7.23 req/s** (**+33.6%**) |

---

## 60-Second Quickstart

### 1. Build & Run Full Unit + Sanitizer Suite (Works on Any 8–16 GB Mac / Linux Host)

All unit and sanitizer tests run on synthetic tiny models (`< 64 MB` RAM):

```bash
# AddressSanitizer + UndefinedBehaviorSanitizer (5/5 suites, 27 tests)
cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan --output-on-failure

# Full ThreadSanitizer across all 5 suites (zero data races)
cmake --preset debug-tsan && cmake --build --preset debug-tsan && ctest --preset debug-tsan --output-on-failure

# Release Native (-O3 -mcpu=native)
cmake --preset release-native && cmake --build --preset release-native && ctest --preset release-native --output-on-failure
```

### 2. Run Real Qwen2.5-1.5B & Qwen2.5-7B Benchmarks, PyTorch Verification & Charts

```bash
# Run kernel, Paged KV, Radix, Sarathi + real Qwen2.5-1.5B & 7B benchmarks (omit --model-7b-dir on 16 GB Macs)
./build/release-native/infercore_bench \
  --model-dir /path/to/qwen2.5-1.5b \
  --model-7b-dir /path/to/qwen2.5-7b \
  --out-dir benchmarks/results

# Verify exact FP32/FP16/INT8/INT4 logits & greedy text generation against PyTorch
python3 python/verify_pytorch.py \
  --model-dir /path/to/qwen2.5-1.5b \
  --cli build/release-native/infercore_cli \
  --out benchmarks/results/pytorch_verification.json

# Regenerate all 5 visual charts in docs/assets/
python3 python/plot_benchmarks.py
```

Open [`benchmarks/results/infercore_trace.json`](benchmarks/results/infercore_trace.json) or [`benchmarks/results/metal_batched_before_after_trace.json`](benchmarks/results/metal_batched_before_after_trace.json) directly in [ui.perfetto.dev](https://ui.perfetto.dev).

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

## Current Status & Roadmap (Next Steps)

- **Completed & Verified on Apple M5 Pro (48 GB)**:
  - Zero-copy single-file & multi-shard (`model.safetensors.index.json`) POSIX `mmap` loader (`8.69 ms` for 15.23 GB 7B).
  - Single-command-buffer GPU-resident Metal MSL engine (`138.95 tok/s` Qwen2.5-1.5B INT4, `49.02 tok/s` Qwen2.5-7B INT4, `262.28 GB/s` sustained 7B FP16 bandwidth) + Accelerate AMX/NEON backend.
  - Paged KV-Cache virtual memory (CoW + Swap/Recompute), SGLang-style Radix-Tree prefix cache (pinning + cost-aware LRU), Sarathi chunked-prefill scheduler, lock-free SPSC Perfetto tracer, and hardened POSIX `/inferz` HTTP server.
  - Cross-model Staff code review (`10/10` P0 + `5/5` P1 fixes with dedicated regression tests), **5/5 ASan+UBSan**, **5/5 Full TSan**, and PyTorch logit parity (`cos = 1.000000`).
- **Low-RAM Laptop Resume Commands (16 GB Mac / Linux)**:
  - Run full C++20 builds + 27-test ASan/TSan/Release suite (`< 64 MB` RAM) with `cmake --preset debug-asan && cmake --build --preset debug-asan && ctest --preset debug-asan` (and `debug-tsan`, `release-native`).
  - Run `Qwen2.5-1.5B` INT4 (`0.97 GB` RAM) or `Qwen2.5-7B` INT4 (`4.42 GB` RAM) comfortably on a 16 GB MacBook using `./build/release-native/infercore_cli --backend metal --precision i4 ...`.
- **Next Steps (Cloud GPU & Future Production Extensions)**:
  1. **Cloud NVIDIA GPU Run**: Execute `python3 cloud/run_cuda_bench.py` on a 1×–4× A100/H100/L4 instance to compile `backends/cuda/cuda_kernels.cu` via `nvcc`, verify CUDA FlashAttention-2 / INT4 GEMV parity against PyTorch SDPA, and record HBM3 roofline numbers into `benchmarks/results/cuda_summary.json`.
  2. **Batched Prefill GEMM on Metal (`simdgroup_matrix`)**: Replace token-sequential GPU prefill inside `MetalResidentEngine::forward_prefill` with tiled `simdgroup_matrix_multiply_accumulate` FP16 GEMM for >1,000 tok/s long-context prompt prefill.
  3. **Live Batched Metal Continuous Serving**: Wire `MetalResidentEngine` directly onto `PagedKVCache` physical block tables (paged Metal attention kernel) so `/v1/completions` serves concurrent multi-user requests on GPU with zero-copy Radix prefix reuse.
  4. **Fused QKV + Gate/Up Projections & Speculative Decoding**: Fuse Q/K/V and Gate/Up weight matrices into single GEMVs and add draft-model speculative verification (`Qwen2.5-0.5B` drafting for `Qwen2.5-7B`).

---

## Learn From First Principles (Commit-by-Commit Guide)

Read the system bottom-up directly via `git log`:

| Milestone | Commit | What You Learn & Key Files |
| :--- | :---: | :--- |
| **1. Core Model & Zero-Copy Loader** | `9ae2dc2` | POSIX `mmap` Safetensors parsing, IEEE-754 BF16/FP16 RNE math, Qwen2/Llama NeoX RoPE, GQA, SwiGLU, roofline equations (`src/core/`) |
| **2. Hardware Kernels (AMX, NEON, Metal, CUDA)** | `b83a031` | Apple Accelerate AMX `cblas_sgemm`, ARM64 NEON vector nibble unpacking, runtime Metal MSL shaders, FlashAttention-2 online softmax, portable CUDA (`src/backends/`, `backends/cuda/`) |
| **3. Virtual-Memory Paged KV-Cache** | `cda99d1` | Fixed-size physical page pool (`block_size=16`), per-sequence `BlockTable`, Copy-on-Write, `SwapToHostRam` vs `Recompute` (`src/memory/kv_cache.cpp`) |
| **4. SGLang-Style Radix Prefix Cache** | `db1e0ac` | Compressed token-block trie, handle-stable `split_node`, pin protection, leaf-first cost-aware LRU eviction (`src/memory/radix_cache.cpp`) |
| **5. Continuous Batching, `/inferz` & Perfetto** | `afdf6ef` | Sarathi chunked prefill piggybacking, joint TTFT/TPOT Goodput, lock-free SPSC ring buffer (`alignas(64)`), Chrome/Perfetto JSON, POSIX HTTP server (`src/scheduler/`, `src/profiler/`, `src/server/`) |
| **6. Real Qwen2.5-1.5B Benchmarks & Docs** | `92f026a` | Multi-threaded `AcceleratedEngine`, PyTorch logit equivalence, M5 Pro roofline & scheduler sweep (`benchmarks/`, `python/verify_pytorch.py`, `docs/`) |
| **7. Independent Cross-Model Hardening** | `e916459` | Swap-in livelock fix, `Recompute` preservation, Metal/CUDA alignment & cache-ID guards, JSON/Safetensors overflow hardening, HTTP `SIGPIPE`/413/XSS defense |
| **8. Single-CmdBuf Metal GPU Decode** | `40e9130` | Eliminated 280 syncs/token → 1 `MTLCommandBuffer`/token (`uchar4` INT4, fused bias/residual GEMV, GPU-resident KV/RoPE/SwiGLU) for **3.1×–9.9× Metal speedup** (`139.0 tok/s` 1.5B INT4) |
| **9. Multi-Shard Loader & Real 7.6B Scaling** | *(HEAD)* | Zero-copy `ShardedSafetensors` (`model.safetensors.index.json`), real **Qwen2.5-7B-Instruct** benchmarks (**49.0 tok/s** INT4, **262.3 GB/s** FP16) & visual charts |

---

## Documentation

- [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md) — Exact parameter, KV-cache, roofline arithmetic-intensity, online-softmax FlashAttention-2, paged fragmentation, queueing, and C++20 acquire/release memory-ordering math.
- [`docs/DESIGN.md`](docs/DESIGN.md) — Subsystem architecture, invariants, data structures, and tradeoffs across memory, kernels, scheduling, and telemetry.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete real Apple M5 Pro benchmark tables (1.5B + 7B + Before/After Metal), PyTorch verification, roofline gap analysis, and Sarathi sweep.
- [`docs/DEEP_DIVE_QA.md`](docs/DEEP_DIVE_QA.md) — Staff ML Systems whiteboard deep-dive questions and quantitative answers mapped to `infercore` internals.

---

## License

MIT License — see [`LICENSE`](LICENSE). Clean-room implementation built strictly on open standards (Safetensors, IEEE-754, Metal MSL, CUDA, Chrome/Perfetto Trace Event JSON).
