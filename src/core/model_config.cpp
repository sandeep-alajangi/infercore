#include "infercore/model_config.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "infercore/json_min.hpp"

namespace infercore {

ModelConfig ModelConfig::from_json_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open config.json: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const JsonValue root = parse_json(ss.str());

    ModelConfig cfg;
    if (root.contains("model_type")) cfg.model_type = root.at("model_type").as_string();
    cfg.vocab_size = root.at("vocab_size").as_int();
    cfg.hidden_size = root.at("hidden_size").as_int();
    cfg.intermediate_size = root.at("intermediate_size").as_int();
    cfg.num_hidden_layers = root.at("num_hidden_layers").as_int();
    cfg.num_attention_heads = root.at("num_attention_heads").as_int();
    cfg.num_key_value_heads = root.contains("num_key_value_heads")
                                  ? root.at("num_key_value_heads").as_int()
                                  : cfg.num_attention_heads;
    cfg.head_dim = root.contains("head_dim")
                       ? root.at("head_dim").as_int()
                       : (cfg.hidden_size / cfg.num_attention_heads);
    if (root.contains("max_position_embeddings")) {
        cfg.max_position_embeddings = root.at("max_position_embeddings").as_int();
    }
    if (root.contains("rms_norm_eps")) {
        cfg.rms_norm_eps = static_cast<float>(root.at("rms_norm_eps").as_double());
    }
    if (root.contains("rope_theta")) {
        cfg.rope_theta = static_cast<float>(root.at("rope_theta").as_double());
    }
    if (root.contains("tie_word_embeddings")) {
        cfg.tie_word_embeddings = root.at("tie_word_embeddings").as_bool();
    }
    if (root.contains("bos_token_id") && root.at("bos_token_id").is_number()) {
        cfg.bos_token_id = static_cast<int32_t>(root.at("bos_token_id").as_int());
    }
    if (root.contains("eos_token_id") && root.at("eos_token_id").is_number()) {
        cfg.eos_token_id = static_cast<int32_t>(root.at("eos_token_id").as_int());
    }
    // Qwen2 uses QKV biases by default; Llama omits them (runtime loader also inspects actual keys).
    cfg.has_qkv_bias = (cfg.model_type == "qwen2");

    if (cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
        (cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
        throw std::runtime_error("Invalid GQA head configuration in config.json");
    }
    return cfg;
}

ModelConfig ModelConfig::qwen2_5_1_5b() {
    ModelConfig cfg;
    cfg.model_type = "qwen2";
    cfg.vocab_size = 151936;
    cfg.hidden_size = 1536;
    cfg.intermediate_size = 8960;
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 12;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.max_position_embeddings = 32768;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.tie_word_embeddings = true;
    cfg.has_qkv_bias = true;
    cfg.bos_token_id = 151643;
    cfg.eos_token_id = 151645;
    return cfg;
}

ModelConfig ModelConfig::tiny_test() {
    ModelConfig cfg;
    cfg.model_type = "qwen2";
    cfg.vocab_size = 256;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 192;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 512;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = true;
    cfg.has_qkv_bias = true;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = 2;
    return cfg;
}

uint64_t ModelConfig::parameter_count() const noexcept {
    const uint64_t H = static_cast<uint64_t>(hidden_size);
    const uint64_t I = static_cast<uint64_t>(intermediate_size);
    const uint64_t L = static_cast<uint64_t>(num_hidden_layers);
    const uint64_t V = static_cast<uint64_t>(vocab_size);
    const uint64_t Q = static_cast<uint64_t>(q_dim());
    const uint64_t KV = static_cast<uint64_t>(kv_dim());

    // Per decoder block:
    //   Attention weights: W_q (Q*H) + W_k (KV*H) + W_v (KV*H) + W_o (H*Q)
    //   Optional QKV bias: Q + KV + KV
    //   SwiGLU MLP:        W_gate (I*H) + W_up (I*H) + W_down (H*I) = 3 * I * H
    //   RMSNorms:          input_layernorm (H) + post_attention_layernorm (H)
    uint64_t per_layer = (Q * H) + (2 * KV * H) + (H * Q) + (3 * I * H) + (2 * H);
    if (has_qkv_bias) {
        per_layer += Q + 2 * KV;
    }

    const uint64_t embed_params = V * H;
    const uint64_t lm_head_params = tie_word_embeddings ? 0 : (V * H);
    const uint64_t final_norm_params = H;
    return embed_params + lm_head_params + final_norm_params + L * per_layer;
}

uint64_t ModelConfig::linear_projection_params() const noexcept {
    const uint64_t H = static_cast<uint64_t>(hidden_size);
    const uint64_t I = static_cast<uint64_t>(intermediate_size);
    const uint64_t L = static_cast<uint64_t>(num_hidden_layers);
    const uint64_t V = static_cast<uint64_t>(vocab_size);
    const uint64_t Q = static_cast<uint64_t>(q_dim());
    const uint64_t KV = static_cast<uint64_t>(kv_dim());

    // Even when embed_tokens and lm_head share storage (tie_word_embeddings=true),
    // computing the output logits reads the full [V, H] weight matrix every token!
    const uint64_t per_layer_mat = (Q * H) + (2 * KV * H) + (H * Q) + (3 * I * H);
    return L * per_layer_mat + (V * H);
}

double ModelConfig::weight_bytes(double bytes_per_param) const noexcept {
    return static_cast<double>(parameter_count()) * bytes_per_param;
}

size_t ModelConfig::kv_bytes_per_token(size_t kv_elem_bytes) const noexcept {
    // 2 tensors (K and V) * L layers * H_kv heads * head_dim * elem_bytes.
    return 2ULL * static_cast<size_t>(num_hidden_layers) *
           static_cast<size_t>(num_key_value_heads) *
           static_cast<size_t>(head_dim) * kv_elem_bytes;
}

size_t ModelConfig::kv_bytes_for_sequence(int64_t seq_len, size_t kv_elem_bytes) const noexcept {
    if (seq_len <= 0) return 0;
    return static_cast<size_t>(seq_len) * kv_bytes_per_token(kv_elem_bytes);
}

double ModelConfig::linear_flops_per_token() const noexcept {
    // Each multiply-accumulate (MAC) counts as 2 FLOPs.
    return 2.0 * static_cast<double>(linear_projection_params());
}

double ModelConfig::decode_attention_flops_per_seq(int64_t context_len) const noexcept {
    if (context_len <= 0) return 0.0;
    return 4.0 * static_cast<double>(num_hidden_layers) *
           static_cast<double>(num_attention_heads) *
           static_cast<double>(head_dim) *
           static_cast<double>(context_len);
}

double ModelConfig::prefill_flops(int64_t seq_len) const noexcept {
    if (seq_len <= 0) return 0.0;
    const double s = static_cast<double>(seq_len);
    const double linear = s * linear_flops_per_token();
    // Causal lower-triangular attention attends to s*(s+1)/2 (q,k) pairs:
    // 4 FLOPs/pair (2 for QK^T, 2 for PV) * (s*(s+1)/2) = 2 * L * H_q * D * s * (s+1).
    const double attn = 2.0 * static_cast<double>(num_hidden_layers) *
                        static_cast<double>(num_attention_heads) *
                        static_cast<double>(head_dim) * s * (s + 1.0);
    return linear + attn;
}

RooflineEstimate estimate_decode_roofline(const ModelConfig& cfg,
                                          int64_t batch_size,
                                          int64_t context_len,
                                          double peak_tflops,
                                          double memory_bw_gbps,
                                          double weight_bytes_per_param,
                                          size_t kv_elem_bytes) noexcept {
    RooflineEstimate est;
    const double b = static_cast<double>(std::max<int64_t>(1, batch_size));
    const double linear_flops = b * cfg.linear_flops_per_token();
    const double attn_flops = b * cfg.decode_attention_flops_per_seq(context_len);
    est.total_flops = linear_flops + attn_flops;

    // Weights are streamed ONCE per decode step and amortized across `batch_size` sequences.
    // KV cache is read independently per sequence across all layers.
    est.weight_bytes_read = static_cast<double>(cfg.linear_projection_params()) * weight_bytes_per_param;
    est.kv_bytes_read = b * static_cast<double>(cfg.kv_bytes_for_sequence(context_len, kv_elem_bytes));
    est.total_bytes_moved = est.weight_bytes_read + est.kv_bytes_read;

    const double peak_flops_per_s = peak_tflops * 1e12;
    const double peak_bytes_per_s = memory_bw_gbps * 1e9;

    est.arithmetic_intensity =
        (est.total_bytes_moved > 0.0) ? (est.total_flops / est.total_bytes_moved) : 0.0;
    est.ridge_point = (peak_bytes_per_s > 0.0) ? (peak_flops_per_s / peak_bytes_per_s) : 0.0;
    est.is_memory_bandwidth_bound = est.arithmetic_intensity < est.ridge_point;

    est.compute_bound_time_ms = (peak_flops_per_s > 0.0) ? (est.total_flops / peak_flops_per_s) * 1e3 : 0.0;
    est.memory_bound_time_ms =
        (peak_bytes_per_s > 0.0) ? (est.total_bytes_moved / peak_bytes_per_s) * 1e3 : 0.0;
    est.theoretical_step_time_ms = std::max(est.compute_bound_time_ms, est.memory_bound_time_ms);
    est.theoretical_tokens_per_sec =
        (est.theoretical_step_time_ms > 0.0) ? (b * 1000.0 / est.theoretical_step_time_ms) : 0.0;
    return est;
}

RooflineEstimate estimate_prefill_roofline(const ModelConfig& cfg,
                                           int64_t seq_len,
                                           double peak_tflops,
                                           double memory_bw_gbps,
                                           double weight_bytes_per_param) noexcept {
    RooflineEstimate est;
    const double s = static_cast<double>(std::max<int64_t>(1, seq_len));
    est.total_flops = cfg.prefill_flops(seq_len);
    est.weight_bytes_read = static_cast<double>(cfg.linear_projection_params()) * weight_bytes_per_param;
    // Prefill writes KV cache once for the prompt (negligible compared to weights for short prompts).
    est.kv_bytes_read = static_cast<double>(cfg.kv_bytes_for_sequence(seq_len, 2));
    est.total_bytes_moved = est.weight_bytes_read + est.kv_bytes_read;

    const double peak_flops_per_s = peak_tflops * 1e12;
    const double peak_bytes_per_s = memory_bw_gbps * 1e9;

    est.arithmetic_intensity =
        (est.total_bytes_moved > 0.0) ? (est.total_flops / est.total_bytes_moved) : 0.0;
    est.ridge_point = (peak_bytes_per_s > 0.0) ? (peak_flops_per_s / peak_bytes_per_s) : 0.0;
    est.is_memory_bandwidth_bound = est.arithmetic_intensity < est.ridge_point;

    est.compute_bound_time_ms = (peak_flops_per_s > 0.0) ? (est.total_flops / peak_flops_per_s) * 1e3 : 0.0;
    est.memory_bound_time_ms =
        (peak_bytes_per_s > 0.0) ? (est.total_bytes_moved / peak_bytes_per_s) * 1e3 : 0.0;
    est.theoretical_step_time_ms = std::max(est.compute_bound_time_ms, est.memory_bound_time_ms);
    est.theoretical_tokens_per_sec =
        (est.theoretical_step_time_ms > 0.0) ? (s * 1000.0 / est.theoretical_step_time_ms) : 0.0;
    return est;
}

}  // namespace infercore
