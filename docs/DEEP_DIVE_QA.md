# Staff ML Systems Deep-Dive Q&A

Whiteboard-ready answers to 12 deep systems questions grounded in `infercore`'s exact code and Apple M5 Pro measurements.

---

### 1. Walk through the real profiling-driven optimization that sped up Metal GPU decode by 3.1×–9.9× (from 14–19 tok/s to 139.0 tok/s on 1.5B and 262.3 GB/s on 7.6B)!
* **Diagnosis (`/inferz` `kHostSchedulerBound`)**: Initially, single-kernel Metal INT8 GEMV hit `140.8 GB/s`, yet end-to-end 1.5B decode sat at `14.1–18.5 tok/s` because `AcceleratedEngine` called `MetalBackend` per op — incurring ~280 `[cb waitUntilCompleted]` CPU↔GPU barriers/token (~42 ms/token pure sync overhead!).
* **Fix (`MetalResidentEngine`, `src/backends/metal_backend.mm`)**:
  1. Packed weights directly into `MTLResourceStorageModeShared` buffers (zero duplicate RAM — critical for fitting 7.6B FP16 cleanly in unified memory).
  2. Kept all activations and the full KV cache resident in GPU unified memory, writing K/V projections directly into the KV cache slot offset and fusing QKV bias + O/down residual adds into the GEMV epilogue.
  3. Vectorized INT4 GEMV with `uchar4` (8 INT4 weights + 2 `float4` x-loads per iteration, jumping single-kernel Metal INT4 from `70.8 → 110.3 GB/s`) and precomputed FP64 RoPE `inv_freq` on host so MSL matches PyTorch FP32 (`cos = 1.000000`).
  4. Encoded all 28 layers + final norm + `lm_head` into **ONE `MTLCommandBuffer` + ONE `waitUntilCompleted` per token**.
* **Measured Result**: Qwen2.5-1.5B INT4 jumped **14.10 → 138.95 tok/s (9.85×)** (`7.20 ms` TPOT); Qwen2.5-7B-Instruct hit **49.02 tok/s** in INT4 (`4.42 GB`) and **262.28 GB/s** sustained FP16 bandwidth (**96.1%** of Apple M5 Pro peak!).

### 2. Why is `batch_size = 1` autoregressive decode fundamentally memory-bandwidth bound, and how do quantization vs. continuous batching attack it differently?
* At $B=1$ in FP16 on Qwen2.5-1.5B, one decode step performs $3.09\text{ GFLOP}$ while reading $3.09\text{ GB}$ of weights $\Rightarrow \text{AI} \approx 1.02\text{ FLOP/Byte}$ vs. hardware ridge points of $73\text{–}300\text{ FLOP/Byte}$.
* **Weight quantization** (FP16 → INT8 → INT4) lowers the **denominator** (bytes read per token: `3.09 GB → 1.74 GB → 0.97 GB`), directly improving **single-user TPOT** even at $B=1$.
* **Continuous batching** raises the **numerator** (FLOPs amortized over one weight read), scaling **system throughput** linearly with $B$ until either KV-cache memory fills up or $\text{AI}$ crosses the hardware ridge point.

### 3. Why did `infercore`'s CPU NEON INT4 GEMV initially lag INT8, and how did pure vector nibble unpacking double its bandwidth?
* Initially (`src/backends/cpu_backend.cpp`), unpacking 4-bit nibbles used a scalar 4-element loop into a stack array before `vld1q_f32`, stalling the ARM64 load/store pipeline (`41.14 GB/s`, `0.77 ms`).
* Replacing it with pure NEON vector instructions — loading 16 packed 4-bit weights in a single `vld1_u8`, masking (`vand_u8`) and shifting (`vshr_n_u8`), widening + subtracting bias (`vsubq_s16`), and pairing with `vld2q_f32` deinterleaved activation loads — jumped kernel bandwidth to **80.20 GB/s** (`0.39 ms`) and lifted real Qwen2.5-1.5B INT4 decode to **39.98 tok/s** in just **0.97 GB** of RAM.

### 4. Why does `PagedKVCache` eliminate external fragmentation completely, and what determines the optimal `block_size`?
* Because every physical allocation is a fixed-size page (`block_size = 16` tokens), any free block can serve any logical page of any sequence — external fragmentation is mathematically **0.0%**.
* **Choosing `block_size`**:
  * *Too small* (e.g., `block_size = 1` or `4`): shrinks internal fragmentation, but explodes page-table indirection, degrades GPU memory coalescing (KV heads aren't contiguous across warp loads), and increases Radix-Tree metadata overhead.
  * *Too large* (e.g., `block_size = 128`): improves contiguous burst loads, but increases average tail-block internal waste ($(128-1)/2 = 63.5$ tokens/seq) and reduces prefix-cache match granularity.
  * `block_size = 16` (or `32`) hits the sweet spot: **2.67%** measured internal fragmentation while matching 16/32-lane SIMD/warp vectorization.

### 5. Walk through Copy-on-Write (CoW) safety when two forked sequences share a partially filled tail block.
Suppose seq 1 has 20 tokens (`block_size=16`): block 0 holds `[0..15]` (full) and block 1 holds `[16..19]` (4/16 slots filled).
1. `fork_sequence(1, 2)` copies only the `BlockTable` (`[B0, B1]`) and increments `ref_count[B0]=2, ref_count[B1]=2`. Zero KV floats copied.
2. When seq 2 calls `append_slots(2, 1)` to write token 20 into partial block 1 (`20 % 16 != 0` and `ref_count[B1] == 2`), `PagedKVCache` triggers `cow_materialize(2, 1)`: allocates fresh block `B2`, `memcpy`s `B1 → B2`, decrements `ref_count[B1] → 1`, and updates seq 2's page table to `[B0, B2]`.
3. Block `B0` remains shared (`ref_count=2`) forever! Both `append_slots` and `write_kv` guard against mutating any physical block with `ref_count > 1` (`src/memory/kv_cache.cpp`).

### 6. When should an inference engine preempt via `SwapToHostRam` vs. `Recompute`?
Compare the time to swap $S$ tokens across PCIe/unified fabric vs. the compute time to re-prefill $S$ tokens:
* On **small models / short sequences / fast compute (high FLOPs, slow PCIe Gen4 ~25 GB/s)**, `Recompute` often beats `SwapToHostRam` because recomputing 512 tokens takes a few milliseconds on Tensor Cores whereas swapping large KV blocks over PCIe stalls the bus — and `Recompute` requires zero host RAM buffer.
* On **very long contexts ($S \ge 8\text{K–}32\text{K}$)** where prefill attention scales as $O(S^2)$ (or on unified memory / NVLink-C2C with high host bandwidth), `SwapToHostRam` avoids quadratic recomputation cost. `PagedKVCache` supports both policies cleanly (`include/infercore/kv_cache.hpp`).

### 7. How does `RadixPrefixCache` guarantee handle stability and exact `pin_count` invariants across dynamic mid-edge splits?
In `src/memory/radix_cache.cpp`:
* When `match_prefix(..., pin=true)` matches partway down a compressed edge `child` (`[B0, B1, B2, B3]` matched up to index 2), `split_node(child, 2)` creates a new `upper` node for `[B0, B1]` inheriting `upper->pin_count = child->pin_count`, and shrinks `child` **in-place** to `[B2, B3]` keeping `child->id` unchanged!
* Consequently: (1) every previously issued `RadixNodeHandle` pointing at `child` or any descendant remains valid, (2) every active request pinned at or below `child` automatically counts toward `upper->pin_count`, and (3) zero physical blocks are copied or freed in `PagedKVCache`.

### 8. Why does `RadixPrefixCache::evict` enforce leaf-first eviction, and why add a cost-aware term to pure LRU?
* **Leaf-first**: In causal transformers, token block $k$'s KV tensors depend causally on blocks $[0..k-1]$. Evicting an internal node while leaving its child cached would create an unusable orphaned suffix. Evicting only unpinned leaves preserves prefix validity at every instant.
* **Cost-aware LRU**: Pure LRU can evict a deeply reused 256-token system prompt during a momentary burst of one-off RAG requests. Weighting retention score by `last_access_tick + cost_weight * log2(1 + hit_count) * edge_blocks` protects hot shared prefixes while immediately reclaiming cold one-shot leaves.

### 9. Explain the exact mechanism of Sarathi chunked prefill and why `B=128` outperformed both `B=64` and `B=512` in our sweep.
* Unchunked prefill forces all active decoding requests to wait for an entire 1,024-token prompt (`ITL P99 = 157.80 ms`), violating the 35 ms TPOT SLO.
* Sarathi piggybacks prefill chunks into the spare compute capacity of decode steps up to token budget `B`:
  * At `B=64`, decodes are super smooth (`ITL P99 = 20.46 ms`), but each 1,024-token prompt requires ~16 weight-load iterations, pushing `TTFT P99` to `1565 ms` (violating TTFT SLO!).
  * At `B=512`, TTFT drops to `453 ms`, but each chunked step takes `83 ms`, breaking the TPOT SLO!
  * At **`B=128`**, both constraints are balanced simultaneously: `ITL P99 = 29.42 ms` (**5.36x** stall reduction), raising joint-SLO attainment from **45.83% → 70.83%** and Goodput from **5.41 → 7.23 req/s (+33.6%)**.

### 10. Why does `infercore` use a lock-free SPSC ring buffer for telemetry instead of a `std::mutex`-protected vector?
* On high-frequency serving loops (20–100+ steps/sec), taking a mutex shared with HTTP `/inferz` scraping or file I/O risks priority inversion and tail-latency spikes on the inference worker thread.
* `SpscRingBuffer<TraceEvent, 16384>` (`include/infercore/telemetry.hpp`) pads `write_idx_` and `read_idx_` onto distinct 64-byte cache lines (`alignas(64)`), stores fixed-size POD `TraceEvent`s with zero heap allocation, and uses non-blocking `try_push` (dropping trace events gracefully rather than ever stalling inference).

### 11. How does `infercore` handle exact RoPE and tied weights across Qwen2.5 and Llama checkpoints?
* **RoPE**: Both HuggingFace Qwen2 and Llama use half-split (NeoX) rotary pairing (`x[i]` paired with `x[i + head_dim/2]`, computed in FP64 `inv_freq = 1 / rope_theta^(2i/D)` to avoid phase drift at `rope_theta = 1,000,000` and long context positions).
* **Tied embeddings & QKV biases**: `TransformerModel::load_from_directory` inspects `SafetensorsFile::has_tensor("lm_head.weight")` — aliasing `lm_head_` directly to `embed_tokens_` zero-copy when tied (Qwen2.5-1.5B) and loading distinct weights when untied (Llama-3 8B) — and binds `q/k/v_proj.bias` optionally per layer.

### 12. How does `infercore` scale from 1 Apple Silicon workstation to 4x–8x NVIDIA GPUs in production?
1. **Single-GPU CUDA**: Compile `backends/cuda/cuda_kernels.cu` via `nvcc` (validated by `cloud/run_cuda_bench.py`) and swap `MetalBackend` for a `CudaBackend` using CUDA Graphs to eliminate host launch overhead completely.
2. **Multi-GPU Tensor Parallelism (TP=2/4/8)**: Shard `W_q, W_k, W_v, W_gate, W_up` column-wise and `W_o, W_down` row-wise across GPUs with just **2 `NCCL AllReduce` collectives per decoder layer** (after `o_proj` and `down_proj`). Since `PagedKVCache` shards cleanly along `num_key_value_heads` (for Qwen2.5-1.5B, `H_kv=2` supports TP=2 natively without KV replication!), the scheduler and Radix-Tree stay centralized on rank 0 broadcasting only compact `ScheduledBatch` metadata.
3. **Prefill/Decode Disaggregation**: Split pools into high-compute Prefill workers (FP8/BF16 AMX/TensorCore GEMM + Radix cache) transferring populated KV pages over RDMA/NVLink to high-bandwidth Decode workers running continuous batching.
