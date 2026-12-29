# Benchmarks & Empirical Roofline Analysis

All hardware numbers in this document were measured directly on an **Apple M5 Pro** (18-core CPU, 20-core Metal 4 GPU, 48 GB unified memory, macOS, Apple clang 21.0.0, `-O3 -mcpu=native`) using real **Qwen2.5-1.5B-Instruct** weights (`1,543,714,304` parameters, `3.10 GB` BF16 `model.safetensors`).

Raw artifacts:
* [`benchmarks/results/summary.json`](../benchmarks/results/summary.json)
* [`benchmarks/results/kernels.csv`](../benchmarks/results/kernels.csv)
* [`benchmarks/results/scheduler_sweep.csv`](../benchmarks/results/scheduler_sweep.csv)
* [`benchmarks/results/pytorch_verification.json`](../benchmarks/results/pytorch_verification.json)
* [`benchmarks/results/infercore_trace.json`](../benchmarks/results/infercore_trace.json) (28 KB Perfetto trace)

---

## 1. PyTorch Numerical Equivalence & Real Text Generation (Qwen2.5-1.5B-Instruct)

Prompt (34 tokens, Qwen2.5 chat template): *"What is the capital of France? Answer in one short sentence."*
PyTorch FP32 reference forward pass (`python/verify_pytorch.py`): `324.0 ms`, top-1 token = `785` (`'The'`).

| Backend & Precision | Max Abs Logit Err | Mean Abs Logit Err | Cosine Similarity | Top-1 Match | Top-5 Overlap | Real Greedy Output |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **`cpu_f32_amx`** | `0.000247` | `0.000040` | **`1.000000`** | ✅ | **5 / 5** | *(exact reference)* |
| **`metal_f16`** (Runtime MSL GPU) | `0.000250` | `0.000038` | **`1.000000`** | ✅ | **5 / 5** | `"The capital of France is Paris."` |
| **`metal_i8_g32`** (Group-wise INT8) | `0.274128` | `0.046903` | **`0.999943`** | ✅ | **5 / 5** | *(matches FP16 top-5)* |
| **`metal_i4_g32`** (RTN INT4, all 28 layers + lm_head) | `6.158779` | `1.173040` | **`0.968617`** | ✅ | **5 / 5** | `"The capital of France is Paris."` |

> **Engineering insight on RTN INT4 accuracy**: Even when quantizing all 28 transformer blocks *and* the 151,936-row tied `lm_head` via zero-calibration symmetric RTN (`group_size=32`), all top-5 next-token predictions match PyTorch FP32 and greedy generation produces the exact same sentence. Keeping `lm_head` in FP16/INT8 (as in production AWQ / GGUF Q4_K_M) eliminates most of the remaining logit variance while adding only ~233 MB.

---

## 2. Real End-to-End Qwen2.5-1.5B-Instruct Throughput on Apple M5 Pro

Zero-copy POSIX `mmap` of the 3.10 GB `model.safetensors` completed in **5.47 ms**. Each configuration prefilled a 28-token chat prompt and autoregressively decoded 16 tokens:

![Hardware Kernels and Real Qwen2.5-1.5B-Instruct Throughput](assets/roofline_decode.png)

| Backend | Precision | Weight Footprint | Pack Time | Prefill Latency | Prefill Tok/s | Decode Tok/s | TPOT | Achieved Decode BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_accelerate_neon` | `f32_amx` | 6.17 GB | 175.7 ms | **137.94 ms** | **202.99 tok/s** | 21.28 tok/s | 46.99 ms | **131.41 GB/s** |
| `cpu_accelerate_neon` | `f16` | 3.09 GB | 437.0 ms | 628.99 ms | 44.52 tok/s | 38.05 tok/s | 26.28 ms | **117.49 GB/s** |
| `cpu_accelerate_neon` | **`i8_g32`** | **1.74 GB** | 885.8 ms | 559.59 ms | 50.04 tok/s | **43.67 tok/s** | **22.90 ms** | 75.85 GB/s |
| `cpu_accelerate_neon` | **`i4_g32`** | **0.97 GB** | 849.7 ms | 613.81 ms | 45.62 tok/s | **39.98 tok/s** | **25.02 ms** | 38.59 GB/s |
| `metal_msl_gpu` | `f16` | 3.09 GB | 427.7 ms | 1146.42 ms | 24.42 tok/s | 17.09 tok/s | 58.51 ms | 52.78 GB/s |
| `metal_msl_gpu` | `i8_g32` | 1.74 GB | 886.0 ms | 1003.64 ms | 27.90 tok/s | 18.86 tok/s | 53.02 ms | 32.76 GB/s |
| `metal_msl_gpu` | `i4_g32` | 0.97 GB | 849.6 ms | 1073.92 ms | 26.07 tok/s | 18.57 tok/s | 53.86 ms | 17.92 GB/s |

### Roofline & Bottleneck Diagnosis (Why CPU NEON Outran Per-Op Sync Metal GPU)
This benchmark surface directly validates `infercore`'s `/inferz` bottleneck taxonomy:

1. **Compute-Bound Prefill (`kComputeBound`)**: `f32_amx` batches all prompt tokens into `[S, H] @ W^T` on Apple's AMX coprocessor, delivering **202.99 tok/s** (`4.56×` faster than unbatched FP16 GEMV loops).
2. **Memory-Bandwidth-Bound CPU Decode (`kMemoryBandwidthBound`)**: On CPU, cutting weights from FP32 (6.17 GB) → FP16 (3.09 GB) → INT8 (1.74 GB) speeds decode directly from **21.28 → 38.05 → 43.67 tok/s**. INT4 shrinks RAM to **0.97 GB** (3.2× smaller than FP16) while sustaining **39.98 tok/s** (slightly below INT8 due to extra NEON nibble-unpack instructions per byte read).
3. **Host-Dispatch-Bound Metal Decode (`kHostSchedulerBound`)**: Single-kernel Metal GPU INT8 GEMV hits **140.67 GB/s**, yet end-to-end Metal decode achieves **18.86 tok/s** (**32.76 GB/s**). Because `AcceleratedEngine` currently dispatches ~280 discrete ops per token with a synchronous `[cb commit]; [cb waitUntilCompleted];` per op (~150 µs/roundtrip), **~42 ms of the 53 ms TPOT is CPU↔GPU synchronization overhead**, leaving INT8 and INT4 nearly tied (`18.86` vs `18.57 tok/s`).
   * **Production fix**: Encode all 28 layers into a **single `MTLCommandBuffer`** with GPU-resident activation `MTLBuffer`s and fused QKV / gate+up GEMVs, collapsing 280 sync points down to 1 sync point per token.

---

## 3. Hardware Kernel Microbenchmarks (Apple M5 Pro)

| Kernel | Backend | Shape (Qwen2.5-1.5B) | Latency | Throughput / Bandwidth | Speedup vs Baseline |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gemm_f32_amx` | CPU Accelerate AMX | `128 × 8960 × 1536` | 2.72 ms | **1.30 TFLOP/s** | — |
| `gemm_f32_amx` | CPU Accelerate AMX | `512 × 8960 × 1536` | 7.95 ms | **1.77 TFLOP/s** | — |
| `gemv_f16` | CPU NEON (18 threads) | `32768 × 1536` | 0.47 ms | **213.73 GB/s** | 1.00× |
| `gemv_i8_g32` | CPU NEON (18 threads) | `32768 × 1536` | **0.35 ms** | **160.77 GB/s** | **1.34×** faster than F16 |
| `gemv_i4_g32` | CPU NEON (18 threads) | `32768 × 1536` | 0.39 ms | **80.20 GB/s** | **1.20×** faster than F16 |
| `gemv_f16` | Metal MSL GPU | `32768 × 1536` | 1.19 ms | 84.80 GB/s | — |
| `gemv_i8_g32` | Metal MSL GPU | `32768 × 1536` | **0.40 ms** | **140.67 GB/s** | **2.95×** faster than Metal F16 |
| `gemv_i4_g32` | Metal MSL GPU | `32768 × 1536` | 0.45 ms | 70.85 GB/s | **2.66×** faster than Metal F16 |
| `attention_naive` | CPU Scalar O(S²) | `S=512, Hq=12, Hkv=2, D=128` | 51.74 ms | — | 1.00× |
| `flash_attention_v2` | CPU NEON (online softmax) | `S=512, Hq=12, Hkv=2, D=128` | **2.97 ms** | — | **17.40×** |
| `flash_attention_v2` | Metal MSL GPU (online softmax) | `S=512, Hq=12, Hkv=2, D=128` | **3.79 ms** | — | **13.66×** |

---

## 4. Paged KV-Cache & Radix-Tree Prefix Cache Results

![Paged KV-Cache Fragmentation, CoW, and Radix Prefix Cache](assets/kv_fragmentation_radix.png)

| Memory System Benchmark | Baseline | `infercore` Result | Improvement |
| :--- | :--- | :--- | :--- |
| **KV-Cache Fragmentation** (64 active seqs, len 48–488, `max_seq=512`) | **47.96%** static waste | **2.67%** internal, **0.00%** external | **18.0×** less KV waste |
| **Copy-on-Write Parallel Sampling** (8 beams, 256-tok shared prompt + 16-tok diverge) | 136 physical blocks | **23 physical blocks** | **83.09%** KV memory saved |
| **Radix-Tree Multi-Turn Prefix Cache** (45 requests across 3 personas, 18,000 query toks) | 18,000 prefill tokens | **15,072 tokens skipped** (3.13 µs/op) | **83.73% hit rate** (**6.15×** prefill speedup) |

---

## 5. Sarathi Chunked Prefill Sweep & Joint-SLO Goodput

> **Simulation Methodology Disclosure**: Suite 4 executes the **real C++20 `ContinuousBatchScheduler`, `PagedKVCache`, `RadixPrefixCache`, and `PerfettoTracer`** across all 5 policies, paired with a **roofline-calibrated M5 Pro step-latency model** (`T(N) = 11.5 + 0.14·N ms`, reflecting ~11.5 ms base weight-load latency + 0.14 ms/token marginal prefill compute). This decouples scheduler queuing/chunking dynamics from host OS jitter while faithfully reflecting M5 Pro roofline scaling.

![Sarathi Chunked Prefill Pareto Curve](assets/sarathi_pareto.png)

Mixed 24-request workload arriving at 20 req/s (combining short chat turns, shared 128-token system prompts, and heavy 1,024-token RAG prompts) under joint SLOs (**TTFT ≤ 650 ms**, **TPOT ≤ 35 ms**):

| Scheduling Policy | Chunk Budget `B` | TTFT P50 | TTFT P99 | TPOT P50 | TPOT P99 | ITL P99 (Stall) | Joint SLO Attainment | Goodput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unchunked_baseline` | 4096 | 249.81 ms | 470.44 ms | 39.28 ms | 60.03 ms | **157.80 ms** | 45.83% | 5.41 req/s |
| `sarathi_chunked` | 64 | 856.85 ms | 1565.03 ms | 20.46 ms | 20.46 ms | 20.46 ms | 37.50% | 3.05 req/s |
| **`sarathi_chunked` (Optimal)** | **128** | 515.30 ms | 898.22 ms | **29.03 ms** | **29.42 ms** | **29.42 ms** | **70.83%** | **7.23 req/s** |
| `sarathi_chunked` | 256 | 361.81 ms | 608.58 ms | 37.40 ms | 47.34 ms | 47.34 ms | 45.83% | 5.21 req/s |
| `sarathi_chunked` | 512 | 281.65 ms | 453.47 ms | 38.51 ms | 76.14 ms | 83.18 ms | 45.83% | 5.54 req/s |

**Key Takeaways**:
* **Unchunked baseline** suffers severe **157.80 ms ITL stalls** whenever a 1,024-token RAG prompt executes atomically, breaking the 35 ms TPOT SLO for over half of active chat users.
* **`B = 64`** crushes ITL P99 to 20.46 ms, but slices 1K prompts into 16 sequential steps, blowing through the 650 ms TTFT SLO (`TTFT P99 = 1565 ms`).
* **`B = 128`** hits the exact Sarathi Pareto knee: **5.36× lower decode stall latency** (`157.80 → 29.42 ms`), lifting joint-SLO attainment from **45.83% → 70.83%** and increasing Goodput by **+33.6%** (`5.41 → 7.23 req/s`).
* Inspect the exact step-by-step timeline in [`benchmarks/results/infercore_trace.json`](../benchmarks/results/infercore_trace.json) via `ui.perfetto.dev`.
