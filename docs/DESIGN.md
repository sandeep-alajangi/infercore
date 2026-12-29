# infercore System Design

`infercore` is organized into six cleanly decoupled C++20 libraries so each layer can be reasoned about, unit-tested under ASan/TSan, and benchmarked independently.

---

## 1. Zero-Copy Tensor & Safetensors Layer (`src/core/`)

* **`TensorView` & `OwnedTensor`** ([`include/infercore/tensor.hpp`](../include/infercore/tensor.hpp)): Non-owning read-only views (`const std::byte*`, `DType`, shape, byte length) decouple weight storage from compute. `OwnedTensor` allocates 64-byte cache-line aligned memory (`posix_memalign`) for SIMD safety. Exact bit-level IEEE-754 RNE converters handle `BF16 ↔ F32` and `F16 ↔ F32` (including subnormals, infinities, and quiet NaNs).
* **`SafetensorsFile`** ([`src/core/safetensors.cpp`](../src/core/safetensors.cpp)): Uses POSIX `open()` + `fstat()` + `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_SEQUENTIAL)` to map multi-GB checkpoint files directly into virtual address space in ~5.6 ms without heap copying. Validates header length bounds (`<= 256 MB`), monotonic `data_offsets`, payload size bounds, and `shape * dtype == span_bytes` before exposing any `TensorView`.
* **`TransformerModel` & `AcceleratedEngine`** ([`src/core/transformer.cpp`](../src/core/transformer.cpp), [`src/core/engine.cpp`](../src/core/engine.cpp)): Supports both Qwen2 (QKV biases, tied `lm_head`, `rope_theta=1e6`, GQA 12:2) and Llama (no QKV bias, optional untied `lm_head`). Implements NeoX/HuggingFace half-split RoPE (`[0..D/2)` paired with `[D/2..D)`), exact SwiGLU (`silu(gate) * up`), and deterministic greedy/top-k/top-p nucleus sampling.

---

## 2. Compute Backends (`src/backends/`, `backends/cuda/`)

All kernels implement the narrow polymorphic [`ComputeBackend`](../include/infercore/backend.hpp) interface: `rms_norm`, `gemm_f32`, `gemv_f16`, `gemv_i8`, `gemv_i4`, and `flash_attention_causal`.

### CPU Backend: Apple Accelerate AMX + ARM64 NEON (`src/backends/cpu_backend.cpp`)
* **AMX GEMM**: Dispatches `gemm_f32` directly to Apple's `cblas_sgemm` (`Accelerate.framework`), executing matrix-matrix prefill projections on Apple Silicon's dedicated AMX matrix coprocessor.
* **Persistent Static Thread Pool**: Eliminates per-layer `std::thread` spawn jitter across 197+ projections/token by waking persistent worker threads via generation-stamped condition variables.
* **NEON Vectorized Kernels**:
  * `gemv_f16`: Hardware `__fp16` `vld1q_f16` + `vcvt_f32_f16` + dual-accumulator `vfmaq_f32`.
  * `gemv_i8`: Group-wise symmetric INT8 (`group_size=32`), widening `int8x8 → int16x8 → float32x4` with per-group FP32 rescaling.
  * `gemv_i4`: Pure NEON vector nibble unpacking — loads 8 packed bytes (16 INT4 weights) in one `vld1_u8`, isolates low/high nibbles via `vand_u8` / `vshr_n_u8`, de-biases `-8`, and deinterleaves activations with `vld2q_f32`.
  * `flash_attention_causal`: Online-softmax tiled GQA attention (`kTileKV = 64`) parallelized across `(seq_q * num_q_heads)` with NEON dot-product and AXPY inner loops.

### Apple Metal GPU Backend (`src/backends/metal_backend.mm`)
* **Zero-Toolchain Runtime MSL Compilation**: Compiles embedded Metal Shading Language source at startup using `[MTLDevice newLibraryWithSource:options:error:]` — no external `xcrun metal` offline compiler needed.
* **Persistent Unified-Memory Weight Cache**: Caches `MTLResourceStorageModeShared` buffers keyed by `(host_ptr, nbytes, head/tail 64-bit tag)` so repeated decode steps stream weights directly from unified DRAM without host-to-device copies.
* **GPU Shaders**:
  * `rmsnorm_f32`: Threadgroup-cooperative two-level `simd_sum` reduction across 256 threads.
  * `gemv_f16` / `gemv_i8_group` / `gemv_i4_group`: 4 SIMD-groups (128 threads) per threadgroup, 1 SIMD-group (32 lanes) per output row using vectorized `half4` / `char4` / packed nibble loads and `simd_sum`.
  * `flash_attention_causal_f32`: 1 SIMD-group per `(q_pos, q_head)` streaming K/V tiles of 32 while holding `Q` and running `(m_i, l_i, O_i)` entirely in thread registers.
* **Graceful Fallback**: If no Metal GPU is present (headless CI or non-Apple OS), `create_metal_backend()` returns `nullptr` cleanly.

### Portable NVIDIA CUDA Backend (`backends/cuda/cuda_kernels.cu`, `cloud/run_cuda_bench.py`)
* Implements warp-shuffle (`__shfl_down_sync`) `rmsnorm_f32_kernel`, `__half2` `gemv_f16_kernel`, packed `gemv_i4_group_kernel`, and register-tiled `flash_attention_causal_f32_kernel` with C-ABI launchers compiled on demand by `cloud/run_cuda_bench.py` for 1x–4x NVIDIA GPUs.

---

## 3. Paged KV-Cache Virtual Memory (`src/memory/kv_cache.cpp`)

Modeled after OS virtual memory paging (vLLM PagedAttention):
* **Unified Physical Pool**: Pre-allocates `num_blocks` fixed-size physical pages (`block_size = 16` tokens), each storing K and V across all layers, paired with an O(1) free-list stack and per-block `ref_counts_`.
* **Per-Sequence `BlockTable`**: Translates logical token index `pos` to `(block_table[pos / 16], pos % 16)`.
* **Zero-Copy Copy-on-Write (`fork_sequence`, `cow_materialize`)**: Forking a sequence copies only the integer `BlockTable` and increments `ref_count` on every block. Writes into any block with `ref_count > 1` trigger `cow_materialize` to clone only that single mutated tail block.
* **OOM Preemption**: Supports both `SwapToHostRam` (copies victim physical pages to host swap buffer and restores bit-exactly via `swap_in_sequence`) and `Recompute` (frees blocks immediately and re-queues prompt+generated tokens for prefill).
* **Direct Paged Attention (`paged_gqa_attention_step`)**: Runs online-softmax GQA directly across non-contiguous physical pages with zero gather copy.

---

## 4. SGLang-Style Radix-Tree Prefix Cache (`src/memory/radix_cache.cpp`)

* **Block-Aligned Compressed Trie**: Each edge holds a compressed vector of `TokenBlockKey`s (16-token blocks hashed with FNV-1a + SplitMix64 + exact equality check) mapped 1:1 to retained physical `BlockId`s in `PagedKVCache`.
* **Handle-Stable Node Splitting (`split_node`)**: When a new prefix diverges mid-edge at index `k`, a fresh `upper` node is inserted holding `[0, k)` and inheriting `child->pin_count`, while the existing node shrinks in-place to `[k, end)` keeping its `RadixNodeHandle` valid forever. Zero physical KV blocks are copied or freed during a split.
* **Pin Protection**: `match_prefix(..., pin=true)` splits mid-edge matches if needed and increments `pin_count` along the path to root, preventing eviction of any block backing an active request.
* **Leaf-First Cost-Aware LRU Eviction (`evict`)**: Only unpinned leaves (`children.empty() && pin_count == 0`) are eviction candidates. Retention score combines recency with recomputation value:
  $$\text{score}(\text{leaf}) = \text{last\_access\_tick} + w_{\text{cost}} \cdot \log_2(1 + \text{hit\_count}) \cdot \text{edge\_blocks}$$
  Evicting a leaf releases its blocks back to `PagedKVCache` (or truncates its suffix if fewer blocks are needed) and naturally exposes its parent as a new leaf once all children drain.

---

## 5. Continuous Batching & Sarathi Chunked Prefill (`src/scheduler/scheduler.cpp`)

Each call to `schedule_step()` executes a three-phase token-budgeted policy (`max_num_batched_tokens = B`):
1. **Swap-In Recovery**: Restores previously swapped-out sequences when free KV blocks rebound.
2. **Decode-First Protection**: Admits all active `RunningDecode` sequences first (1 token each). If KV blocks run out, first evicts unpinned leaves from `RadixPrefixCache`, then performs LIFO preemption on the newest running request.
3. **Prefill Piggybacking**: Spends the remaining budget `B - decode_tokens` continuing partially prefilled requests, then admitting queued `Waiting` requests after querying `RadixPrefixCache` for zero-copy prefix reuse.

Tracks per-request TTFT, mean TPOT, per-step inter-token latency (ITL P99), and joint-SLO Goodput (requests/sec meeting both TTFT and TPOT SLOs).

---

## 6. Lock-Free Telemetry, Perfetto Tracing & `/inferz` Server (`src/profiler/`, `src/server/`)

* **`SpscRingBuffer<TraceEvent, 16384>`**: Fixed-size POD trace spans pushed wait-free on the hot inference thread and drained by a dedicated background consumer thread into a bounded circular buffer serialized as standard Chrome/Perfetto JSON (`/trace.json`).
* **Roofline Bottleneck Classifier**: Diagnoses every serving window into one of four actionable states — `kKvCapacityBound`, `kHostSchedulerBound`, `kMemoryBandwidthBound`, or `kComputeBound` — using live FLOPs, bytes moved, host scheduling fraction, and KV pool utilization.
* **POSIX `/inferz` HTTP/1.1 Server**: Zero-dependency `poll()`-driven TCP server with a bounded multi-threaded worker pool (`num_workers = 8`) exposing `/healthz`, `/inferz` (live HTML profiling dashboard), `/inferz.json`, `/trace.json`, and concurrent OpenAI-compatible `POST /v1/completions` (supporting both string `"prompt"` and exact `"prompt_tokens"`).

---

## 7. Production Roadmap Extensions (`src/backends/`, `src/core/{engine,serving,speculative}.cpp`)

### Batched Prefill GEMM (`ComputeBackend::gemm_f16/i8/i4` & Metal `simdgroup_matrix`)
* **CPU (`src/backends/cpu_backend.cpp`)**: Implements `MR=4` register-blocked multi-token prefill GEMMs across F32, FP16 (AVX2+F16C `_mm256_cvtph_ps` / NEON `vcvt_f32_f16`), INT8, and INT4, loading and dequantizing each weight row once across 4 prompt tokens simultaneously.
* **Apple Metal (`src/backends/metal_backend.mm`)**: Adds `gemm_f16_simdgroup` (32×32 output tiles, 4 SIMD-groups, `simdgroup_half8x8` + `simdgroup_float8x8` `simdgroup_multiply_accumulate`, bounds-checked threadgroup staging epilogue) and wires `MetalResidentEngine::forward_prefill` to execute batched FP16 prefill chunks + `rope_batch_inplace_f32` + `flash_attention_causal_f32`.
* **NVIDIA CUDA (`backends/cuda/cuda_kernels.cu`)**: Adds 16×16 shared-memory tiled `gemm_f16_tiled_kernel` and fused epilogue `gemv_f16_fused_kernel`.

### Live Batched Continuous Serving on `PagedKVCache` + Radix Reuse
* **Paged Attention Kernels**: `ComputeBackend::paged_attention_causal` (CPU SIMD, Metal MSL `paged_gqa_attention_causal_f32`, and CUDA `paged_gqa_attention_causal_f32_kernel`) executes online-softmax causal GQA directly over physical `PagedKVCache` block tables with zero gather copy for both decode (`seq_q = 1`) and chunked prefill (`seq_q > 1`).
* **Mixed Batch Execution (`AcceleratedEngine::forward_mixed_batch_paged`)**: Packs all active decode tokens and prefill chunks from a `ScheduledBatch` into one shared activation batch so linear weights stream from DRAM once across all concurrent users, while writing K/V through `PagedKVCache::write_kv` (preserving CoW isolation) and reading Radix-cached prefix blocks zero-copy.
* **`ContinuousServingRuntime` (`src/core/serving.cpp`)**: Runs a dedicated background scheduler+executor thread fed by concurrent HTTP worker threads via a mutex/condvar ingress queue, committing completed KV-populated prefixes (`bt.num_tokens`) into `RadixPrefixCache` without exposing uncomputed tail slots.

### Fused QKV + Gate/Up Projections & Exact Speculative Decoding
* **Fused Projections (`enable_fused_projections = true`)**: Vertically stacks `[Q, K, V]` into `[Q + 2*KV, H]` and `[Gate, Up]` into `[2*I, H]` via `concat_f16_rows` / `concat_i8_rows` / `concat_i4_rows` with zero extra weight memory and bit-exact per-row quantization scales, eliminating redundant input loads and thread-pool dispatch barriers.
* **Exact `SpeculativeDecoder` (`src/core/speculative.cpp`)**: Draft model proposes `K` candidate tokens auto-regressively; target verifies all `K + 1` positions in a single batched `forward_prefill_all_logits` pass. Supports deterministic greedy exact-match verification (100% token-for-token identical to target-only decode) and Leviathan et al. (2023) stochastic rejection sampling (`accept_prob = min(1, p(x)/q(x))`, residual resampling `norm(max(0, p - q))`, bonus token on full acceptance) with clean KV-cache rollback on both caches.
