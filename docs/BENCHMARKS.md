# Benchmarks & Empirical Roofline Analysis

All hardware numbers in this document were measured directly on an **Apple M5 Pro** (18-core CPU, 20-core Metal 4 GPU, 48 GB unified memory, macOS, Apple clang 21.0.0, `-O3 -mcpu=native`) using real **Qwen2.5-1.5B-Instruct** (`1.54B` params, `3.10 GB`) and **Qwen2.5-7B-Instruct** (`7.62B` params, `15.23 GB` 4-shard checkpoint) weights.

Raw artifacts:
* [`benchmarks/results/summary.json`](../benchmarks/results/summary.json)
* [`benchmarks/results/qwen7b_summary.json`](../benchmarks/results/qwen7b_summary.json)
* [`benchmarks/results/kernels.csv`](../benchmarks/results/kernels.csv)
* [`benchmarks/results/scheduler_sweep.csv`](../benchmarks/results/scheduler_sweep.csv)
* [`benchmarks/results/pytorch_verification.json`](../benchmarks/results/pytorch_verification.json)
* [`benchmarks/results/infercore_trace.json`](../benchmarks/results/infercore_trace.json) (28 KB Sarathi Perfetto trace)
* [`benchmarks/results/metal_batched_before_after_trace.json`](../benchmarks/results/metal_batched_before_after_trace.json) (3.3 KB Metal 280-sync vs 1-sync Perfetto trace)

---

## 1. PyTorch Numerical Equivalence & Real Text Generation

### Qwen2.5-1.5B-Instruct Logit Parity (`python/verify_pytorch.py`)
Prompt (34 tokens, Qwen2.5 chat template): *"What is the capital of France? Answer in one short sentence."*
PyTorch FP32 reference top-1 token = `785` (`'The'`). Metal runs use the single-command-buffer `MetalResidentEngine`:

| Backend & Precision | Max Abs Logit Err | Mean Abs Logit Err | Cosine Similarity | Top-1 Match | Top-5 Overlap | Real Greedy Output |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **`cpu_f32_amx`** | `0.000247` | `0.000040` | **`1.000000`** | ✅ | **5 / 5** | *(exact reference)* |
| **`metal_f16`** (Single-CmdBuf GPU) | `0.000276` | `0.000042` | **`1.000000`** | ✅ | **5 / 5** | `"The capital of France is Paris."` (`69.04 tok/s`) |
| **`metal_i8_g32`** (Single-CmdBuf GPU) | `0.274122` | `0.046902` | **`0.999943`** | ✅ | **5 / 5** | *(matches FP16 top-5)* |
| **`metal_i4_g32`** (Single-CmdBuf GPU) | `6.158786` | `1.173042` | **`0.968617`** | ✅ | **5 / 5** | `"The capital of France is Paris."` (`136.17 tok/s`) |

### Real Qwen2.5-7B-Instruct Generation Verification (4-Shard `15.23 GB` Checkpoint)
Prompt: *"Explain PagedAttention in one clear sentence."*
* **Metal FP16 (`17.89 tok/s`) & Metal INT8 (`30.18 tok/s`)** — *token-for-token identical*:
  > `"PagedAttention is a mechanism that divides the input into smaller segments or \"pages\" to reduce computational complexity and improve efficiency in self-attention mechanisms."`
* **Metal INT4 (`46.61 tok/s`, `4.42 GB` RAM)**:
  > `"PagedAttention is an optimization technique for self-attention mechanisms that reduces computational complexity by processing the query, key, and value matrices in smaller, sequential pages."`

---

## 2. Profiling-Driven Metal Optimization: Before (280 Syncs/Tok) vs. After (1 CmdBuf/Tok)

Initially, `/inferz` diagnosed per-op synchronous Metal decode as **`kHostSchedulerBound`**: single large Metal kernels hit `140+ GB/s`, yet end-to-end 1.5B decode stalled at `14–19 tok/s` because ~280 `[cb waitUntilCompleted]` calls/token consumed ~42 ms in CPU↔GPU barriers.

Implementing `MetalResidentEngine` (packing weights directly into `MTLResourceStorageModeShared` buffers, keeping activations & KV cache resident on GPU, adding `uchar4` vectorized INT4 + fused bias/residual GEMVs, precomputed-FP64 RoPE, SwiGLU, and direct KV-cache GQA attention inside **one `MTLCommandBuffer` per token**) delivered **3.1×–9.9× higher Metal throughput** on 1.5B and saturated **96% of M5 Pro peak memory bandwidth** on 7.6B:

![Metal Single-Command-Buffer Optimization and Qwen2.5-7B Scaling](assets/metal_before_after_7b.png)

### Qwen2.5-1.5B-Instruct Full Matrix (`1,543,714,304` params, `mmap = 8.90 ms`)

| Backend | Precision | Weight Footprint | Prefill Tok/s | Decode Tok/s | TPOT | Achieved Decode BW | Speedup vs Per-Op Sync |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_accelerate_neon` | `f32_amx` | 6.17 GB | 198.08 tok/s | 19.95 tok/s | 50.13 ms | 123.17 GB/s | — |
| `cpu_accelerate_neon` | `f16` | 3.09 GB | 44.34 tok/s | 35.92 tok/s | 27.84 ms | 110.90 GB/s | — |
| `cpu_accelerate_neon` | `i8_g32` | 1.74 GB | 50.12 tok/s | 40.69 tok/s | 24.58 ms | 70.68 GB/s | — |
| `cpu_accelerate_neon` | `i4_g32` | 0.97 GB | 45.50 tok/s | 37.30 tok/s | 26.81 ms | 36.01 GB/s | — |
| `metal_msl_per_op_sync` *(Before)* | `f16` | 3.09 GB | 24.83 tok/s | 17.64 tok/s | 56.68 ms | 54.48 GB/s | 1.00× |
| `metal_msl_per_op_sync` *(Before)* | `i8_g32` | 1.74 GB | 28.31 tok/s | 18.51 tok/s | 54.02 ms | 32.16 GB/s | 1.00× |
| `metal_msl_per_op_sync` *(Before)* | `i4_g32` | 0.97 GB | 19.49 tok/s | 14.10 tok/s | 70.90 ms | 13.61 GB/s | 1.00× |
| **`metal_msl_single_cmdbuf`** *(After)* | **`f16`** | 3.09 GB | 74.27 tok/s | **55.35 tok/s** *(69.04 standalone)* | **18.07 ms** | **170.90 GB/s** | **3.14×** |
| **`metal_msl_single_cmdbuf`** *(After)* | **`i8_g32`** | 1.74 GB | 130.68 tok/s | **93.89 tok/s** | **10.65 ms** | **163.07 GB/s** | **5.07×** |
| **`metal_msl_single_cmdbuf`** *(After)* | **`i4_g32`** | **0.97 GB** | **203.78 tok/s** | **138.95 tok/s** | **7.20 ms** | **134.10 GB/s** | **9.85×** |

### Real Qwen2.5-7B-Instruct Matrix (`7,615,616,512` params, 4-shard zero-copy `mmap = 8.69 ms`)

Note: `embed_tokens` (`152064 × 3584` = `1.09 GB` BF16) remains zero-copy `mmap`-backed for single-row lookup; linear projection weights packed into GPU shared buffers total `7.07B` active params (`14.14 GB` FP16 / `7.95 GB` INT8 / `4.42 GB` INT4):

| Backend | Precision | Active Weight RAM | Pack Time | Prefill Tok/s | Decode Tok/s | TPOT | Sustained Decode BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_accelerate_neon` | `f16` | 14.14 GB | 3552.7 ms | 13.27 tok/s | 11.93 tok/s | 83.83 ms | 168.70 GB/s |
| `cpu_accelerate_neon` | `i8_g32` | 7.96 GB | 2142.8 ms | 18.69 tok/s | 15.97 tok/s | 62.62 ms | 127.04 GB/s |
| `cpu_accelerate_neon` | `i4_g32` | 4.42 GB | 8168.0 ms | 15.99 tok/s | 13.70 tok/s | 73.00 ms | 60.55 GB/s |
| **`metal_msl_single_cmdbuf`** | **`f16`** | 14.14 GB | 1668.0 ms | 20.88 tok/s | **18.55 tok/s** | 53.92 ms | **262.28 GB/s (96.1% peak!)** |
| **`metal_msl_single_cmdbuf`** | **`i8_g32`** | 7.95 GB | 1968.0 ms | 35.12 tok/s | **30.79 tok/s** | **32.48 ms** | **244.90 GB/s (89.7% peak!)** |
| **`metal_msl_single_cmdbuf`** | **`i4_g32`** | **4.42 GB** | 2385.5 ms | **58.61 tok/s** | **49.02 tok/s** | **20.40 ms** | **216.65 GB/s (79.4% peak!)** |

> **Why did 7B reach 262.3 GB/s while 1.5B reached 170.9 GB/s in FP16?** Because larger weight matrices (`[18944, 3584]` vs `[8960, 1536]`) amortize the remaining ~1 ms per-token GPU launch/barrier overhead over 4.6× more bytes per layer, pushing the M5 Pro 20-core GPU right against its physical DRAM roofline!

---

## 3. Hardware Kernel Microbenchmarks (Apple M5 Pro)

![Hardware Kernels and Real Qwen2.5-1.5B-Instruct Throughput](assets/roofline_decode.png)

| Kernel | Backend | Shape (Qwen2.5-1.5B) | Latency | Throughput / Bandwidth | Speedup vs Baseline |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gemm_f32_amx` | CPU Accelerate AMX | `128 × 8960 × 1536` | 2.66 ms | **1.32 TFLOP/s** | — |
| `gemm_f32_amx` | CPU Accelerate AMX | `512 × 8960 × 1536` | 7.97 ms | **1.77 TFLOP/s** | — |
| `gemv_f16` | CPU NEON (18 threads) | `32768 × 1536` | 0.49 ms | **207.34 GB/s** | 1.00× |
| `gemv_i8_g32` | CPU NEON (18 threads) | `32768 × 1536` | **0.32 ms** | **176.70 GB/s** | **1.53×** faster than F16 |
| `gemv_i4_g32` | CPU NEON (18 threads) | `32768 × 1536` | 0.40 ms | **79.86 GB/s** | **1.23×** faster than F16 |
| `gemv_f16` | Metal MSL GPU | `32768 × 1536` | 0.95 ms | 106.37 GB/s | — |
| `gemv_i8_g32` | Metal MSL GPU | `32768 × 1536` | 0.40 ms | **140.79 GB/s** | **2.38×** faster than Metal F16 |
| `gemv_i4_g32` (`uchar4`) | Metal MSL GPU | `32768 × 1536` | **0.29 ms** | **110.29 GB/s** | **3.28×** faster than Metal F16 |
| `attention_naive` | CPU Scalar O(S²) | `S=512, Hq=12, Hkv=2, D=128` | 54.54 ms | — | 1.00× |
| `flash_attention_v2` | CPU NEON (online softmax) | `S=512, Hq=12, Hkv=2, D=128` | **3.05 ms** | — | **17.87×** |
| `flash_attention_v2` | Metal MSL GPU (online softmax) | `S=512, Hq=12, Hkv=2, D=128` | **3.91 ms** | — | **13.93×** |

---

## 4. Paged KV-Cache & Radix-Tree Prefix Cache Results

![Paged KV-Cache Fragmentation, CoW, and Radix Prefix Cache](assets/kv_fragmentation_radix.png)

| Memory System Benchmark | Baseline | `infercore` Result | Improvement |
| :--- | :--- | :--- | :--- |
| **KV-Cache Fragmentation** (64 active seqs, len 48–488, `max_seq=512`) | **47.96%** static waste | **2.67%** internal, **0.00%** external | **18.0×** less KV waste |
| **Copy-on-Write Parallel Sampling** (8 beams, 256-tok shared prompt + 16-tok diverge) | 136 physical blocks | **23 physical blocks** | **83.09%** KV memory saved |
| **Radix-Tree Multi-Turn Prefix Cache** (45 requests across 3 personas, 18,000 query toks) | 18,000 prefill tokens | **15,072 tokens skipped** (2.48 µs/op) | **83.73% hit rate** (**6.15×** prefill speedup) |

---

## 5. Sarathi Chunked Prefill Sweep & Joint-SLO Goodput

> **Simulation Methodology Disclosure**: Suite 4 executes the **real C++20 `ContinuousBatchScheduler`, `PagedKVCache`, `RadixPrefixCache`, and `PerfettoTracer`** across all 5 policies, paired with a **roofline-calibrated M5 Pro step-latency model** (`T(N) = 11.5 + 0.14·N ms`, reflecting ~11.5 ms base weight-load latency + 0.14 ms/token marginal prefill compute). This isolates scheduler queueing and chunking tradeoffs cleanly without host OS jitter.

![Sarathi Chunked Prefill Pareto Curve](assets/sarathi_pareto.png)

Mixed 24-request workload arriving at 20 req/s (combining short chat turns, shared 128-token system prompts, and heavy 1,024-token RAG prompts) under joint SLOs (**TTFT ≤ 650 ms**, **TPOT ≤ 35 ms**):

| Scheduling Policy | Chunk Budget `B` | TTFT P50 | TTFT P99 | TPOT P50 | TPOT P99 | ITL P99 (Stall) | Joint SLO Attainment | Goodput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unchunked_baseline` | 4096 | 249.81 ms | 470.44 ms | 39.28 ms | 60.03 ms | **157.80 ms** | 45.83% | 5.41 req/s |
| `sarathi_chunked` | 64 | 856.85 ms | 1565.03 ms | 20.46 ms | 20.46 ms | 20.46 ms | 37.50% | 3.05 req/s |
| **`sarathi_chunked` (Optimal)** | **128** | 515.30 ms | 898.22 ms | **29.03 ms** | **29.42 ms** | **29.42 ms** | **70.83%** | **7.23 req/s** |
| `sarathi_chunked` | 256 | 361.81 ms | 608.58 ms | 37.40 ms | 47.34 ms | 47.34 ms | 45.83% | 5.21 req/s |
| `sarathi_chunked` | 512 | 281.65 ms | 453.47 ms | 38.51 ms | 76.14 ms | 83.18 ms | 45.83% | 5.54 req/s |

---

## 6. Roadmap Extensions Benchmarks (`Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM`)

> **Environment Separation Disclosure**: Sections 1–5 above were measured on **Apple M5 Pro** (real Qwen2.5-1.5B & Qwen2.5-7B weights) and remain untouched. Section 6 below was measured separately on **Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz (AVX2/FMA/F16C) · 15 GiB RAM** (GCC 13.3, `-O3 -march=native`, `cpu_avx2_fma` backend, no NVIDIA or Apple Metal GPU) via `./build/release-native/infercore_ext_bench --out benchmarks/results/extensions_x86_64.json`. Raw artifact: [`benchmarks/results/extensions_x86_64.json`](../benchmarks/results/extensions_x86_64.json).

### 6a. Batched Prefill GEMM (`64 × 4096 × 1536` Kernel & 64-Token E2E Prefill)

| Precision / Workload | Token-by-Token Baseline | Batched Prefill (`MR=4` AVX2) | Speedup | Achieved Compute / Tok/s | Max Abs Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gemm_f32` (`64 × 4096 × 1536`) | 43.25 ms | **12.53 ms** | **3.45×** | **64.26 GFLOP/s** | `3.58e-7` |
| `gemm_f16` (`64 × 4096 × 1536`, F16C) | 18.15 ms | **6.14 ms** | **2.95×** | **131.05 GFLOP/s** | `3.58e-7` |
| `gemm_i8` (`64 × 4096 × 1536`) | 24.00 ms | 26.78 ms | 0.90× | 30.07 GFLOP/s | `0.00` |
| `gemm_i4` (`64 × 4096 × 1536`) | 35.91 ms | **32.43 ms** | **1.11×** | **24.83 GFLOP/s** | `0.00` |
| E2E 64-tok Prefill (`8L H=512 I=1536` F16) | 378.51 ms | **48.50 ms** | **7.80×** | **1,319.67 tok/s** | `7.15e-7` |

### 6b. Fused QKV + Gate/Up Projections (`8L H=512 I=1536`, 16-tok Prefill + 32-tok Decode)

| Precision | Unfused Projections | Fused QKV + Gate/Up | Speedup | Max Abs Logit Err |
| :--- | ---: | ---: | ---: | ---: |
| **FP16 (`F16`)** | 263.15 ms | **177.81 ms** | **1.48×** | **`0.00`** (bit-exact) |
| **INT4 (`I4_G32`)** | 286.74 ms | **205.00 ms** | **1.40×** | **`0.00`** (bit-exact) |

### 6c. Live Concurrent Continuous Serving on `PagedKVCache` + Radix Prefix Reuse

16 concurrent multi-user requests (`8L H=512 I=1536` FP16, 64-token shared system prompt + 16-token distinct suffix, 10 generated tokens each):

| Serving Mode | Wall-Clock Time | Output Throughput | Speedup | Radix Hit Rate | Saved Prefill Tokens | Multi-Seq Batched Steps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential Uncached (`ContiguousKVCache`) | 1,738.03 ms | 92.06 out-tok/s | 1.00× | 0.00% | 0 | 0 |
| **Live `ContinuousServingRuntime` (`PagedKVCache` + Radix)** | **425.08 ms** | **376.40 out-tok/s** | **4.09×** | **75.29%** | **1,024** | **12** |

### 6d. Exact Speculative Decoding (`16L H=512 I=2048` Target, `K=4`, 40 Generated Tokens)

| Target vs Draft Configuration | Target-Only Decode | Speculative Decode | Speedup | Acceptance Rate | Target Forward Passes | Exact Greedy Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`16L` FP16 target vs `2L` FP16 draft (8:1 depth)** | 465.95 ms (83.70 tok/s) | **236.51 ms (164.90 tok/s)** | **1.97×** | 100.00% | **8** (vs 39) | ✅ |
| `16L` FP32 target vs `16L` INT4 draft (same-depth) | 555.94 ms (70.15 tok/s) | 889.79 ms (43.83 tok/s) | 0.62× | 100.00% | 8 (vs 39) | ✅ |

> **Roofline insight from 6d**: Exact speculative decoding accelerates wall-clock latency when draft per-token cost is a small fraction of target cost (`2L / 16L = 0.125`, yielding **1.97×** real speedup with 100% exact greedy token match). When an unaccelerated same-depth INT4 draft costs nearly as much per token as the target on 4 CPU cores, 4 draft steps + 1 batched verify exceeds target-only cost (`0.62×`). In addition, `test_extensions` verifies Leviathan et al. stochastic rejection sampling against the exact analytical marginal distribution across 600 trials (`max_bin_err = 0.0069`).

### 6e. Cloud NVIDIA CUDA Audit Status

[`backends/cuda/cuda_kernels.cu`](../backends/cuda/cuda_kernels.cu) (RMSNorm, FP16/INT4 GEMV, fused epilogue FP16 GEMV, 16×16 tiled FP16 prefill GEMM, FlashAttention-2, and PagedKVCache causal GQA attention) and [`cloud/run_cuda_bench.py`](../cloud/run_cuda_bench.py) have been audited and syntax-verified, and remain **ready-to-run on an actual 1×–4× NVIDIA A100/H100/L4 host** (this Linux VM has no NVIDIA GPU).
