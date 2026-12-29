#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "infercore/model_config.hpp"
#include "infercore/safetensors.hpp"
#include "infercore/tensor.hpp"

namespace infercore {

/// Reference first-principles transformer primitives (FP32 compute, exact Qwen2/Llama semantics).
namespace ops {

/// RMSNorm: y_i = x_i * w_i / sqrt(mean(x^2) + eps)
void rms_norm(const float* x, const float* weight, float* out, int64_t dim, float eps) noexcept;

/// Rotary Position Embeddings (HuggingFace / NeoX half-split convention used by Qwen2 and Llama):
///   x1 = x[0 : head_dim/2], x2 = x[head_dim/2 : head_dim]
///   out[0 : half]     = x1 * cos(theta) - x2 * sin(theta)
///   out[half : dim]   = x2 * cos(theta) + x1 * sin(theta)
/// where inv_freq[i] = 1.0 / (rope_theta^(2*i / head_dim)).
void apply_rope_inplace(float* x,
                        int64_t num_heads,
                        int64_t head_dim,
                        int64_t position,
                        float rope_theta) noexcept;

/// SwiGLU element-wise activation: out[i] = silu(gate[i]) * up[i], where silu(z) = z / (1 + exp(-z)).
void swiglu_inplace(const float* gate, const float* up, float* out, int64_t dim) noexcept;

/// Numerically stable in-place softmax.
void softmax_inplace(float* x, int64_t len) noexcept;

/// Dense linear projection: out[m, n] = x[m, k] @ W[n, k]^T + bias[n] (bias optional).
/// Supports weights stored in F32, BF16, or F16.
void linear_project(const float* x,
                    int64_t m,
                    const TensorView& weight,
                    const TensorView* bias,
                    float* out);

/// Exact reference Grouped-Query Attention (GQA) for a single query position attending to [0..seq_len-1].
/// q: [num_q_heads, head_dim]
/// k_cache, v_cache: [seq_len, num_kv_heads, head_dim] (stride between tokens = num_kv_heads * head_dim)
/// out: [num_q_heads, head_dim]
void gqa_attention_single_step(const float* q,
                               const float* k_cache,
                               const float* v_cache,
                               int64_t seq_len,
                               int64_t num_q_heads,
                               int64_t num_kv_heads,
                               int64_t head_dim,
                               float* out);

}  // namespace ops

/// Contiguous single-sequence KV cache used by the core transformer forward pass.
/// Layout per layer: [max_seq_len, num_kv_heads, head_dim] in FP32.
/// (Milestone 3 introduces virtual-memory PagedKVCache with CoW sharing for multi-request serving.)
class ContiguousKVCache {
public:
    ContiguousKVCache(const ModelConfig& config, int64_t max_seq_len);

    void clear() noexcept { current_len_ = 0; }
    [[nodiscard]] int64_t current_len() const noexcept { return current_len_; }
    [[nodiscard]] int64_t max_seq_len() const noexcept { return max_seq_len_; }
    [[nodiscard]] int64_t kv_dim() const noexcept { return kv_dim_; }

    float* k_at(int64_t layer, int64_t pos) noexcept;
    float* v_at(int64_t layer, int64_t pos) noexcept;
    [[nodiscard]] const float* k_layer(int64_t layer) const noexcept;
    [[nodiscard]] const float* v_layer(int64_t layer) const noexcept;

    void advance_to(int64_t new_len);

private:
    int64_t num_layers_ = 0;
    int64_t max_seq_len_ = 0;
    int64_t kv_dim_ = 0;
    int64_t current_len_ = 0;
    std::vector<float> k_data_;
    std::vector<float> v_data_;
};

/// Sampling configuration for autoregressive decoding.
struct SamplingParams {
    float temperature = 0.0f;  // 0.0 => deterministic greedy argmax
    float top_p = 1.0f;        // Nucleus probability mass threshold in (0, 1]
    int32_t top_k = 0;         // 0 => disabled
    uint64_t seed = 42;
};

/// Deterministic greedy / top-k / top-p (nucleus) token sampler.
class Sampler {
public:
    explicit Sampler(uint64_t seed = 42) noexcept : rng_state_(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    [[nodiscard]] int32_t sample(std::span<const float> logits, const SamplingParams& params);
    [[nodiscard]] static int32_t argmax(std::span<const float> logits) noexcept;

private:
    uint64_t next_u64() noexcept;
    float next_unit_float() noexcept;

    uint64_t rng_state_;
};

/// Weight view bundle for one transformer decoder block.
struct LayerWeights {
    TensorView input_layernorm;
    TensorView q_weight;
    std::optional<TensorView> q_bias;
    TensorView k_weight;
    std::optional<TensorView> k_bias;
    TensorView v_weight;
    std::optional<TensorView> v_bias;
    TensorView o_weight;
    TensorView post_attention_layernorm;
    TensorView gate_weight;
    TensorView up_weight;
    TensorView down_weight;
};

/// Complete Qwen2 / Llama decoder-only causal language model backed either by
/// zero-copy mmap'd safetensors weights or owned synthetic tensors.
class TransformerModel {
public:
    TransformerModel() = default;

    /// Load model from a HuggingFace directory containing `config.json` and `model.safetensors`.
    [[nodiscard]] static TransformerModel load_from_directory(const std::filesystem::path& model_dir);

    /// Construct a deterministic synthetic model (useful for fast unit & sanitizer testing).
    [[nodiscard]] static TransformerModel create_synthetic(const ModelConfig& config,
                                                           uint64_t seed = 1337,
                                                           DType weight_dtype = DType::F32);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const LayerWeights& layer(int64_t idx) const { return layers_.at(idx); }
    [[nodiscard]] const TensorView& embed_tokens() const noexcept { return embed_tokens_; }
    [[nodiscard]] const TensorView& final_norm() const noexcept { return final_norm_; }
    [[nodiscard]] const TensorView& lm_head() const noexcept { return lm_head_; }

    /// Run a single-token decode step at position `pos`, updating `kv_cache` and writing
    /// `[vocab_size]` logits into `logits_out`.
    void forward_token(int32_t token_id,
                       int64_t pos,
                       ContiguousKVCache& kv_cache,
                       std::vector<float>& logits_out) const;

    /// Run causal prefill over `tokens` starting at `start_pos`, updating `kv_cache`,
    /// and writing the final token's `[vocab_size]` logits into `last_logits_out`.
    void forward_prefill(std::span<const int32_t> tokens,
                         int64_t start_pos,
                         ContiguousKVCache& kv_cache,
                         std::vector<float>& last_logits_out) const;

    /// Autoregressive generation loop (prefill + decode).
    [[nodiscard]] std::vector<int32_t> generate(std::span<const int32_t> prompt_tokens,
                                                int32_t max_new_tokens,
                                                const SamplingParams& params = {}) const;

private:
    /// Materialized FP32 copies of small 1D norm/bias vectors to avoid repeated BF16 conversion.
    struct LayerNormCache {
        std::vector<float> input_norm;
        std::vector<float> post_attn_norm;
    };

    void cache_small_tensors();

    ModelConfig config_;
    std::unique_ptr<ShardedSafetensors> mmap_shards_;
    std::vector<OwnedTensor> owned_tensors_;  // Populated only for synthetic models

    TensorView embed_tokens_;
    TensorView final_norm_;
    TensorView lm_head_;
    std::vector<LayerWeights> layers_;

    std::vector<LayerNormCache> norm_cache_;
    std::vector<float> final_norm_f32_;
};

}  // namespace infercore
