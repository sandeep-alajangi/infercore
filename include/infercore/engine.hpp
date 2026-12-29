#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/transformer.hpp"

namespace infercore {

/// Packed weight precision executed by AcceleratedEngine.
enum class WeightPrecision : uint8_t {
    F32_AMX = 0,  // FP32 weights targeting Apple Accelerate AMX cblas_sgemm / AVX2 blocked GEMM
    F16 = 1,      // FP16 weights (2.0 B/param) on Metal GPU or CPU SIMD
    I8_G32 = 2,   // Group-wise INT8 (1.125 B/param, group_size=32) on Metal GPU or CPU SIMD
    I4_G32 = 3,   // Group-wise packed INT4 (0.625 B/param, group_size=32) on Metal GPU or CPU SIMD
};

[[nodiscard]] std::string_view precision_name(WeightPrecision p) noexcept;
[[nodiscard]] WeightPrecision parse_precision(std::string_view name);

/// Timing and throughput telemetry returned by AcceleratedEngine::generate().
struct GenerationResult {
    std::vector<int32_t> tokens;
    std::vector<float> last_logits;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_sec = 0.0;
    double decode_tok_per_sec = 0.0;
    double weight_pack_ms = 0.0;
};

/// One sequence slice (single decode token or chunked prefill slice) inside a mixed
/// continuous-batching forward pass over PagedKVCache.
struct PagedSeqInput {
    SequenceId seq_id = 0;
    std::vector<int32_t> tokens;
    int64_t start_pos = 0;         // Absolute token position of tokens[0] in this sequence
    bool emit_last_logits = true;  // True for decode steps and final prefill chunks
};

/// Hardware-accelerated Qwen2/Llama execution engine pairing a mmap'd `TransformerModel`
/// with any `ComputeBackend` (Accelerate AMX/NEON, AVX2+FMA, or Metal MSL GPU)
/// and packed F32/F16/INT8/INT4 weights with optional fused QKV & Gate/Up projections.
class AcceleratedEngine {
public:
    AcceleratedEngine(const TransformerModel& model,
                      ComputeBackend& backend,
                      WeightPrecision precision,
                      bool enable_fused_projections = true);

    [[nodiscard]] const ModelConfig& config() const noexcept { return model_.config(); }
    [[nodiscard]] WeightPrecision precision() const noexcept { return precision_; }
    [[nodiscard]] bool fused_projections_enabled() const noexcept { return fused_projections_; }
    [[nodiscard]] double pack_time_ms() const noexcept { return pack_time_ms_; }
    [[nodiscard]] size_t packed_weight_bytes() const noexcept { return packed_weight_bytes_; }

    /// Single-token decode step at position `pos`, updating `kv_cache` and writing `[vocab_size]` logits.
    void forward_token(int32_t token_id,
                       int64_t pos,
                       ContiguousKVCache& kv_cache,
                       std::vector<float>& logits_out) const;

    /// Causal prefill over `tokens` starting at `start_pos`.
    /// Uses true batched GEMM across ALL precisions (F32/F16/INT8/INT4) and `flash_attention_causal`.
    void forward_prefill(std::span<const int32_t> tokens,
                         int64_t start_pos,
                         ContiguousKVCache& kv_cache,
                         std::vector<float>& last_logits_out) const;

    /// Batched causal forward over `tokens` starting at `start_pos`, returning logits for ALL
    /// `S = tokens.size()` positions as a contiguous `[S * vocab_size]` vector (used by
    /// single-pass speculative decoding verification).
    void forward_prefill_all_logits(std::span<const int32_t> tokens,
                                    int64_t start_pos,
                                    ContiguousKVCache& kv_cache,
                                    std::vector<float>& all_logits_out) const;

    /// Execute a mixed Sarathi continuous batch (concurrent decodes + chunked prefills) in one
    /// batched linear-projection pass backed directly by physical `PagedKVCache` block tables
    /// (zero KV gather copy, full Copy-on-Write & Radix prefix reuse).
    void forward_mixed_batch_paged(std::span<const PagedSeqInput> seqs,
                                   PagedKVCache& kv_cache,
                                   std::vector<std::vector<float>>& logits_out) const;

    /// End-to-end prefill + autoregressive decode loop with precise TTFT & TPOT measurement.
    [[nodiscard]] GenerationResult generate(std::span<const int32_t> prompt_tokens,
                                            int32_t max_new_tokens,
                                            const SamplingParams& params = {}) const;

private:
    struct PackedWeight {
        int64_t rows = 0;
        int64_t cols = 0;
        std::vector<float> f32;
        MatrixF16 f16;
        QuantizedMatrixI8 i8;
        QuantizedMatrixI4 i4;

        [[nodiscard]] size_t nbytes() const noexcept;
    };

    struct PackedLayer {
        std::vector<float> input_norm;
        std::vector<float> post_attn_norm;
        // Unfused projections (populated when fused_projections_ == false)
        PackedWeight q_w;
        std::vector<float> q_b;
        PackedWeight k_w;
        std::vector<float> k_b;
        PackedWeight v_w;
        std::vector<float> v_b;
        // Fused QKV projection [Q + 2*KV, H] (populated when fused_projections_ == true)
        PackedWeight qkv_w;
        std::vector<float> qkv_b;

        PackedWeight o_w;

        // Unfused MLP projections (populated when fused_projections_ == false)
        PackedWeight gate_w;
        PackedWeight up_w;
        // Fused Gate+Up projection [2*I, H] (populated when fused_projections_ == true)
        PackedWeight gate_up_w;

        PackedWeight down_w;
    };

    [[nodiscard]] PackedWeight pack_weight(const TensorView& tv) const;
    [[nodiscard]] PackedWeight pack_fused_weights(std::span<const TensorView> tvs) const;
    void linear_1(const float* x, const PackedWeight& w, const std::vector<float>& bias, float* y) const;
    void linear_batch(const float* x, int64_t m, const PackedWeight& w, const std::vector<float>& bias, float* y) const;
    void forward_prefill_impl(std::span<const int32_t> tokens,
                              int64_t start_pos,
                              ContiguousKVCache& kv_cache,
                              std::vector<float>& logits_out,
                              bool return_all_positions) const;

    const TransformerModel& model_;
    ComputeBackend& backend_;
    WeightPrecision precision_;
    bool fused_projections_ = true;
    double pack_time_ms_ = 0.0;
    size_t packed_weight_bytes_ = 0;

    std::vector<PackedLayer> layers_;
    std::vector<float> final_norm_;
    PackedWeight lm_head_;
};

/// GPU-resident single-command-buffer Apple Metal decode & prefill engine.
///
/// Eliminates per-op CPU<->GPU `waitUntilCompleted` synchronization (~280 barriers/token) by:
///   1. Packing weights directly into persistent `MTLResourceStorageModeShared` buffers in
///      parallel across host CPU threads (zero duplicate RAM allocation on Apple Silicon).
///   2. Keeping all intermediate activations and the KV cache resident in GPU unified memory.
///   3. Encoding all decoder layers (RMSNorm, fused bias/residual GEMV, RoPE, SwiGLU, GQA
///      attention) + final norm + lm_head into ONE `MTLCommandBuffer` and ONE sync per token.
class MetalResidentEngine {
public:
    MetalResidentEngine(const TransformerModel& model,
                        WeightPrecision precision,
                        int64_t max_seq_len = 2048);
    ~MetalResidentEngine();

    MetalResidentEngine(const MetalResidentEngine&) = delete;
    MetalResidentEngine& operator=(const MetalResidentEngine&) = delete;
    MetalResidentEngine(MetalResidentEngine&&) noexcept;
    MetalResidentEngine& operator=(MetalResidentEngine&&) noexcept;

    [[nodiscard]] static bool is_available() noexcept;

    [[nodiscard]] const ModelConfig& config() const noexcept;
    [[nodiscard]] WeightPrecision precision() const noexcept;
    [[nodiscard]] std::string device_name() const;
    [[nodiscard]] double pack_time_ms() const noexcept;
    [[nodiscard]] size_t packed_weight_bytes() const noexcept;
    [[nodiscard]] int64_t max_seq_len() const noexcept;

    void reset_kv_cache() noexcept;

    /// Single-token forward pass encoded in ONE MTLCommandBuffer with ONE waitUntilCompleted.
    void forward_token(int32_t token_id,
                       int64_t pos,
                       std::vector<float>& logits_out,
                       bool compute_logits = true);

    /// Causal prefill over `tokens` starting at `start_pos`, encoding all prompt tokens into
    /// ONE single MTLCommandBuffer and returning only the final token's logits.
    void forward_prefill(std::span<const int32_t> tokens,
                         int64_t start_pos,
                         std::vector<float>& last_logits_out);

    /// End-to-end prefill + autoregressive decode with wall-clock TTFT & TPOT measurement.
    [[nodiscard]] GenerationResult generate(std::span<const int32_t> prompt_tokens,
                                            int32_t max_new_tokens,
                                            const SamplingParams& params = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infercore
