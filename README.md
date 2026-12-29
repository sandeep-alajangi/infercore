# infercore

A clean-room, first-principles **C++20 / Apple Metal MSL / Accelerate AMX+NEON / CUDA** LLM inference engine and serving runtime built to expose every critical systems lever of modern autoregressive serving: zero-copy `mmap` weight loading, hardware-specialized quantization & online-softmax FlashAttention-2 kernels, OS-style Paged KV-Cache virtual memory with Copy-on-Write (CoW) and preemption, SGLang-style Radix-Tree prefix caching, Sarathi chunked-prefill continuous batching, and lock-free `/inferz` roofline telemetry + Perfetto tracing.

Verified end-to-end on real **Qwen2.5-1.5B-Instruct** (`1.54B` parameters, `3.10 GB` BF16 Safetensors) on an **Apple M5 Pro** (18-core CPU, 20-core Metal 4 GPU, 48 GB unified memory) against a clean-room PyTorch reference (`cosine_similarity = 1.000000`, `max_abs_err = 0.00025`, `5/5` top-5 token match).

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

## Measured Headline Results (Apple M5 Pro, Real Qwen2.5-1.5B-Instruct)

All numbers below are **real hardware measurements** captured in [`benchmarks/results/summary.json`](benchmarks/results/summary.json) and [`benchmarks/results/pytorch_verification.json`](benchmarks/results/pytorch_verification.json):

| Subsystem / Benchmark | Metric | Measured Result |
| :--- | :--- | :--- |
| **Zero-Copy `mmap` Load** | 3.10 GB `model.safetensors` open + header parse | **5.64 ms** |
| **PyTorch Logit Equivalence** | `cpu_f32_amx` vs PyTorch FP32 (151,936 vocab) | `max_err = 0.000247`, `cos = 1.000000`, **5/5 top-5** |
| **PyTorch Logit Equivalence** | `metal_f16` (runtime MSL GPU) vs PyTorch FP32 | `max_err = 0.000250`, `cos = 1.000000`, **5/5 top-5** |
| **Real Qwen2.5-1.5B Decode** | `cpu_accelerate_neon` INT8 (`g=32`, 1.74 GB) | **44.36 tok/s** (TPOT **22.54 ms**) |
| **Real Qwen2.5-1.5B Decode** | `cpu_accelerate_neon` INT4 (`g=32`, 0.97 GB) | **40.35 tok/s** (TPOT **24.78 ms**, 3.2x weight compression) |
| **Real Qwen2.5-1.5B Decode** | `cpu_accelerate_neon` FP16 (3.09 GB) | **38.08 tok/s** (TPOT **26.26 ms**, **117.58 GB/s**) |
| **Real Qwen2.5-1.5B Prefill** | `cpu_accelerate_neon` FP32 AMX (`cblas_sgemm`) | **199.78 tok/s** (140.15 ms for 28-token prompt) |
| **Real Qwen2.5-1.5B Metal GPU** | `metal_msl_gpu` INT8 / INT4 / FP16 (per-op sync) | **18.73 / 18.64 / 16.83 tok/s** (sync-bound; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)) |
| **Single-Kernel Bandwidth** | GEMV `32768 x 1536` CPU NEON FP16 / Metal GPU INT8 | **183.73 GB/s** (CPU F16) / **138.02 GB/s** (Metal I8) |
| **FlashAttention-2 (S=512, GQA)** | CPU NEON & Metal GPU vs Naive Scalar Attention | **17.65x** (2.97 ms) / **13.04x** (4.02 ms) vs 52.36 ms |
| **Paged KV-Cache Memory** | Fragmentation vs naive contiguous (`max_seq=512`) | **47.96% → 2.67%** internal (**0.00%** external) |
| **Paged KV-Cache CoW Fork** | 8-way parallel sampling on 256-tok shared prompt | **23 vs 136 blocks** (**83.09%** KV memory saved) |
| **Radix-Tree Prefix Cache** | 45 multi-turn persona requests (18,000 query toks) | **83.73% token hit rate** (**6.15x** prefill speedup, **2.36 µs/op**) |
| **Sarathi Chunked Prefill** | `B=128` vs unchunked baseline under mixed 1K RAG | **ITL P99: 157.80 → 29.42 ms** (**5.36x**), **Goodput: 5.41 → 7.23 req/s** (**+33.6%**) |

---

## Quickstart

### 1. Build & Verify (ASan/UBSan, TSan, and Release Native)

```bash
# AddressSanitizer + UndefinedBehaviorSanitizer (all 5 test suites, 19 unit tests)
cmake --preset debug-asan
cmake --build --preset debug-asan
ctest --preset debug-asan --output-on-failure

# ThreadSanitizer (lock-free SPSC ring buffer, Perfetto tracer, POSIX HTTP server)
cmake --preset debug-tsan
cmake --build --preset debug-tsan
ctest --preset debug-tsan -R "test_core|test_kv_cache|test_radix_cache|test_scheduler_telemetry" --output-on-failure

# Release Native (-O3 -mcpu=native)
cmake --preset release-native
cmake --build --preset release-native
ctest --preset release-native --output-on-failure
```

### 2. Run Real Qwen2.5-1.5B Benchmarks & Export Perfetto Trace

```bash
./build/release-native/infercore_bench \
  --model-dir /path/to/qwen2.5-1.5b \
  --out-dir benchmarks/results
```

Open `benchmarks/results/infercore_trace.json` directly in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect the Sarathi chunked-prefill piggybacking timeline.

### 3. Verify Exact Logits & Text Generation Against PyTorch

```bash
python3 python/verify_pytorch.py \
  --model-dir /path/to/qwen2.5-1.5b \
  --cli build/release-native/infercore_cli \
  --out benchmarks/results/pytorch_verification.json
```

### 4. Start Live `/inferz` Profiler & OpenAI-Compatible Server

```bash
./build/release-native/infercore_cli \
  --model-dir /path/to/qwen2.5-1.5b \
  --backend cpu --precision i8 --serve 8080
# Inspect http://127.0.0.1:8080/inferz, /inferz.json, /trace.json
```

### 5. Portable Cloud NVIDIA GPU Validation (1x–4x A100/H100/L4)

```bash
python3 cloud/run_cuda_bench.py --out benchmarks/results/cuda_summary.json
```

---

## Documentation

- [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md) — Exact parameter, KV-cache, roofline arithmetic-intensity, online-softmax FlashAttention-2, paged fragmentation, queueing, and C++20 acquire/release memory-ordering math.
- [`docs/DESIGN.md`](docs/DESIGN.md) — Subsystem architecture, invariants, data structures, and tradeoffs across memory, kernels, scheduling, and telemetry.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete real Apple M5 Pro benchmark tables, PyTorch verification breakdown, roofline gap analysis, and Sarathi chunk-budget sweep.
- [`docs/DEEP_DIVE_QA.md`](docs/DEEP_DIVE_QA.md) — Staff ML Systems whiteboard deep-dive questions and quantitative answers mapped to `infercore` internals.

---

## License

MIT License — see [`LICENSE`](LICENSE). Clean-room implementation built strictly on open standards (Safetensors, IEEE-754, Metal MSL, CUDA, Chrome/Perfetto Trace Event JSON).
