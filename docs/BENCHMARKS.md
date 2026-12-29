# Benchmarks & Empirical Roofline Analysis

All results in this document were measured directly on an **Apple M5 Pro** (18-core CPU, 20-core Metal 4 GPU, 48 GB unified memory, macOS, Apple clang 21.0.0, `-O3 -mcpu=native`) using real **Qwen2.5-1.5B-Instruct** weights (`1,543,714,304` parameters, `3.10 GB` BF16 `model.safetensors`).

Raw artifacts:
* [`benchmarks/results/summary.json`](../benchmarks/results/summary.json)
* [`benchmarks/results/kernels.csv`](../benchmarks/results/kernels.csv)
* [`benchmarks/results/scheduler_sweep.csv`](../benchmarks/results/scheduler_sweep.csv)
* [`benchmarks/results/pytorch_verification.json`](../benchmarks/results/pytorch_verification.json)
* [`benchmarks/results/infercore_trace.json`](../benchmarks/results/infercore_trace.json) (28 KB Perfetto trace)

---

## 1. PyTorch Numerical Equivalence & Real Text Generation (Qwen2.5-1.5B-Instruct)

Prompt (34 tokens, Qwen2.5 chat template): *"What is the capital of France? Answer in one short sentence."*
PyTorch FP32 reference forward pass (`python/verify_pytorch.py`): `312.6 ms`, top-1 token = `785` (`'The'`).

| Backend & Precision | Max Abs Logit Err | Mean Abs Logit Err | Cosine Similarity | Top-1 Match | Top-5 Overlap | Real Greedy Output |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **`cpu_f32_amx`** | `0.000247` | `0.000040` | **`1.000000`** | ✅ | **5 / 5** | *(exact reference)* |
| **`metal_f16`** (Runtime MSL GPU) | `0.000250` | `0.000038` | **`1.000000`** | ✅ | **5 / 5** | `"The capital of France is Paris."` |
| **`metal_i8_g32`** (Group-wise INT8) | `0.274128` | `0.046903` | **`0.999943`** | ✅ | **5 / 5** | *(matches FP16 top-5)* |
| **`metal_i4_g32`** (RTN INT4, all 28 layers + lm_head) | `6.158779` | `1.173040` | **`0.968617`** | ✅ | **5 / 5** | `"The capital of France is Paris."` |

> **Engineering insight on RTN INT4 accuracy**: Even when quantizing all 28 transformer blocks *and* the 151,936-row tied `lm_head` via zero-calibration symmetric RTN (`group_size=32`), all top-5 next-token predictions match PyTorch FP32 and greedy generation produces the exact same sentence. Keeping `lm_head` in FP16/INT8 (as in production AWQ / GGUF Q4_K_M) eliminates the majority of the remaining logit variance while adding only ~233 MB.

---

## 2. Real End-to-End Qwen2.5-1.5B-Instruct Throughput on Apple M5 Pro

Zero-copy POSIX `mmap` of the 3.10 GB `model.safetensors` completed in **5.64 ms**. Each configuration prefilled a 28-token chat prompt and autoregressively decoded 16 tokens:

| Backend | Precision | Weight Footprint | Pack Time | Prefill Latency | Prefill Tok/s | Decode Tok/s | TPOT | Achieved Decode BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_accelerate_neon` | `f32_amx` | 6.17 GB | 179.5 ms | **140.15 ms** | **199.78 tok/s** | 20.95 tok/s | 47.73 ms | **129.37 GB/s** |
| `cpu_accelerate_neon` | `f16` | 3.09 GB | 421.2 ms | 628.02 ms | 44.58 tok/s | 38.08 tok/s | 26.26 ms | **117.58 GB/s** |
| `cpu_accelerate_neon` | **`i8_g32`** | **1.74 GB** | 343.1 ms | 555.84 ms | 50.37 tok/s | **44.36 tok/s** | **22.54 ms** | 77.06 GB/s |
| `cpu_accelerate_neon` | **`i4_g32`** | **0.97 GB** | 336.5 ms | 608.21 ms | 46.04 tok/s | **40.35 tok/s** | **24.78 ms** | 38.95 GB/s |
| `metal_msl_gpu` | `f16` | 3.09 GB | 466.4 ms | 1157.77 ms | 24.18 tok/s | 16.83 tok/s | 59.42 ms | 51.96 GB/s |
| `metal_msl_gpu` | `i8_g32` | 1.74 GB | 346.0 ms | 1007.13 ms | 27.80 tok/s | 18.73 tok/s | 53.39 ms | 32.53 GB/s |
| `metal_msl_gpu` | `i4_g32` | 0.97 GB | 328.2 ms | 1080.78 ms | 25.91 tok/s | 18.64 tok/s | 53.65 ms | 17.99 GB/s |

### Roofline & Bottleneck Diagnosis (Why CPU NEON Outran Per-Op Sync Metal GPU!)
This benchmark surface directly validates `infercore`'s `/inferz` bottleneck taxonomy:

1. **Compute-Bound Prefill (`kComputeBound`)**: `f32_amx` batches all prompt tokens into `[S, H] @ W^T` on Apple's AMX coprocessor, delivering **199.78 tok/s** (`4.5x` faster than unbatched FP16 GEMV loops).
2. **Memory-Bandwidth-Bound CPU Decode (`kMemoryBandwidthBound`)**: On CPU, cutting weights from FP32 (6.17 GB) → FP16 (3.09 GB) → INT8 (1.74 GB) speeds decode directly from **20.95 → 38.08 → 44.36 tok/s**. INT4 shrinks RAM to **0.97 GB** (3.2x smaller than FP16) while sustaining **40.35 tok/s** (slightly below INT8 due to extra NEON nibble-unpack instructions per byte read).
3. **Host-Dispatch-Bound Metal Decode (`kHostSchedulerBound`)**: Look at the contrast between Suite 1 (single large Metal GPU kernel: **138.02 GB/s** on INT8 GEMV) and Suite 5 (end-to-end Metal decode: **18.73 tok/s** / **32.53 GB/s**). Why the 4.2x gap? Because `AcceleratedEngine` dispatches ~280 individual ops per decode token (28 layers × 7 projections + 2 RMSNorms + FlashAttention + `lm_head`), and `MetalBackend` currently performs a synchronous `[cb commit]; [cb waitUntilCompleted];` per op. At ~150 µs per CPU↔GPU roundtrip, **~42 ms of the 53 ms TPOT is host synchronization overhead**, leaving INT8 and INT4 nearly tied (`18.73` vs `18.64 tok/s`).
   * **Production fix**: Encode all 28 layers into a **single persistent `MTLCommandBuffer`** (keeping activations resident in GPU `MTLBuffer`s across layers with zero mid-layer `waitUntilCompleted` and fused QKV / gate+up projections). That eliminates ~42 ms/token of host sync, unlocking the measured 138+ GB/s Metal GPU memory bandwidth (~75–120+ tok/s).

---

## 3. Hardware Kernel Microbenchmarks (Apple M5 Pro)

| Kernel | Backend | Shape (Qwen2.5-1.5B) | Latency | Throughput / Bandwidth | Speedup vs Baseline |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gemm_f32_amx` | CPU Accelerate AMX | `128 × 8960 × 1536` | 2.63 ms | **1.34 TFLOP/s** | — |
| `gemm_f32_amx` | CPU Accelerate AMX | `512 × 8960 × 1536` | 7.93 ms | **1.78 TFLOP/s** | — |
| `gemv_f16` | CPU NEON (18 threads) | `32768 × 1536` | 0.55 ms | **183.73 GB/s** | 1.00x |
| `gemv_i8_g32` | CPU NEON (18 threads) | `32768 × 1536` | **0.37 ms** | **152.97 GB/s** | **1.48x** faster than F16 |
| `gemv_i4_g32` | CPU NEON (18 threads) | `32768 × 1536` | 0.43 ms | 74.11 GB/s | **1.29x** faster than F16 |
| `gemv_f16` | Metal MSL GPU | `32768 × 1536` | 0.92 ms | **109.38 GB/s** | — |
| `gemv_i8_g32` | Metal MSL GPU | `32768 × 1536` | **0.41 ms** | **138.02 GB/s** | **2.24x** faster than Metal F16 |
| `gemv_i4_g32` | Metal MSL GPU | `32768 × 1536` | 0.44 ms | 72.30 GB/s | **2.11x** faster than Metal F16 |
| `attention_naive` | CPU Scalar O(S²) | `S=512, Hq=12, Hkv=2, D=128` | 52.36 ms | — | 1.00x |
| `flash_attention_v2` | CPU NEON (online softmax) | `S=512, Hq=12, Hkv=2, D=128` | **2.97 ms** | — | **17.65x** |
| `flash_attention_v2` | Metal MSL GPU (online softmax) | `S=512, Hq=12, Hkv=2, D=128` | **4.02 ms** | — | **13.04x** |

---

## 4. Paged KV-Cache & Radix-Tree Prefix Cache Results

| Memory System Benchmark | Baseline | `infercore` Result | Improvement |
| :--- | :--- | :--- | :--- |
| **KV-Cache Fragmentation** (64 active seqs, len 48–488, `max_seq=512`) | **47.96%** static waste | **2.67%** internal, **0.00%** external | **18.0x** less KV waste |
| **Copy-on-Write Parallel Sampling** (8 beams, 256-tok shared prompt + 16-tok diverge) | 136 physical blocks | **23 physical blocks** | **83.09%** KV memory saved |
| **Radix-Tree Multi-Turn Prefix Cache** (45 requests across 3 personas, 18,000 query toks) | 18,000 prefill tokens | **15,072 tokens skipped** (2.36 µs/op) | **83.73% hit rate** (**6.15x** prefill speedup) |

---

## 5. Sarathi Chunked Prefill Sweep & Joint-SLO Goodput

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
* **`B = 128`** hits the exact Sarathi Pareto knee: **5.36x lower decode stall latency** (`157.80 → 29.42 ms`), lifting joint-SLO attainment from **45.83% → 70.83%** and increasing Goodput by **+33.6%** (`5.41 → 7.23 req/s`).
* Inspect the exact step-by-step timeline in [`benchmarks/results/infercore_trace.json`](../benchmarks/results/infercore_trace.json) via `ui.perfetto.dev`.
