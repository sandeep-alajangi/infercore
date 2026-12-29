#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace infercore {

/// Decoder-only transformer architectural hyperparameters (Qwen2 / Llama family).
struct ModelConfig {
    std::string model_type = "qwen2";
    int64_t vocab_size = 151936;
    int64_t hidden_size = 1536;
    int64_t intermediate_size = 8960;
    int64_t num_hidden_layers = 28;
    int64_t num_attention_heads = 12;
    int64_t num_key_value_heads = 2;
    int64_t head_dim = 128;
    int64_t max_position_embeddings = 32768;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    bool tie_word_embeddings = true;
    bool has_qkv_bias = true;
    int32_t bos_token_id = 151643;
    int32_t eos_token_id = 151645;

    /// Parse standard HuggingFace `config.json`.
    [[nodiscard]] static ModelConfig from_json_file(const std::filesystem::path& path);

    /// Built-in preset matching Qwen2.5-1.5B-Instruct.
    [[nodiscard]] static ModelConfig qwen2_5_1_5b();

    /// Compact synthetic configuration for fast unit/sanitizer tests.
    [[nodiscard]] static ModelConfig tiny_test();

    [[nodiscard]] int64_t gqa_group_size() const noexcept {
        return num_attention_heads / num_key_value_heads;
    }
    [[nodiscard]] int64_t q_dim() const noexcept { return num_attention_heads * head_dim; }
    [[nodiscard]] int64_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }

    /// Exact parameter count (accounts for GQA, SwiGLU 3-matrix MLP, QKV bias, and tied embeddings).
    [[nodiscard]] uint64_t parameter_count() const noexcept;

    /// Active parameters exercised by linear projections per token (excludes token embedding lookup).
    [[nodiscard]] uint64_t linear_projection_params() const noexcept;

    /// Model weight footprint in bytes at a given effective bytes-per-parameter (e.g., 2.0 for BF16/FP16, 0.625 for I4_G32 with FP32 scales).
    [[nodiscard]] double weight_bytes(double bytes_per_param) const noexcept;

    /// KV-cache memory consumed by a single token across all layers (K + V):
    ///   2 * num_hidden_layers * num_key_value_heads * head_dim * kv_elem_bytes
    [[nodiscard]] size_t kv_bytes_per_token(size_t kv_elem_bytes = 2) const noexcept;

    /// Total KV-cache bytes for a sequence of `seq_len` tokens.
    [[nodiscard]] size_t kv_bytes_for_sequence(int64_t seq_len, size_t kv_elem_bytes = 2) const noexcept;

    /// Linear-projection FLOPs per token (2 * M * N per matvec/matmul, including lm_head).
    [[nodiscard]] double linear_flops_per_token() const noexcept;

    /// Decode-step attention FLOPs for a single sequence at context length `context_len`:
    ///   QK^T: 2 * L * H_q * D * context_len
    ///   PV:   2 * L * H_q * D * context_len
    ///   Total: 4 * L * H_q * D * context_len
    [[nodiscard]] double decode_attention_flops_per_seq(int64_t context_len) const noexcept;

    /// Causal prefill FLOPs for a prompt of length `seq_len`:
    ///   Linear:    seq_len * linear_flops_per_token()
    ///   Attention: 2 * L * H_q * D * seq_len * (seq_len + 1)  (lower-triangular causal mask)
    [[nodiscard]] double prefill_flops(int64_t seq_len) const noexcept;
};

/// Analytical roofline projection for a decode or prefill batch.
struct RooflineEstimate {
    double total_flops = 0.0;
    double weight_bytes_read = 0.0;
    double kv_bytes_read = 0.0;
    double total_bytes_moved = 0.0;
    double arithmetic_intensity = 0.0;       // FLOPs / Byte
    double ridge_point = 0.0;                // Peak FLOPs/s / Peak Bytes/s
    bool is_memory_bandwidth_bound = true;
    double compute_bound_time_ms = 0.0;
    double memory_bound_time_ms = 0.0;
    double theoretical_step_time_ms = 0.0;
    double theoretical_tokens_per_sec = 0.0;
};

/// Compute first-principles roofline bounds for a single batched decode iteration.
[[nodiscard]] RooflineEstimate estimate_decode_roofline(const ModelConfig& cfg,
                                                        int64_t batch_size,
                                                        int64_t context_len,
                                                        double peak_tflops,
                                                        double memory_bw_gbps,
                                                        double weight_bytes_per_param = 2.0,
                                                        size_t kv_elem_bytes = 2) noexcept;

/// Compute first-principles roofline bounds for a causal prefill iteration.
[[nodiscard]] RooflineEstimate estimate_prefill_roofline(const ModelConfig& cfg,
                                                         int64_t seq_len,
                                                         double peak_tflops,
                                                         double memory_bw_gbps,
                                                         double weight_bytes_per_param = 2.0) noexcept;

}  // namespace infercore
