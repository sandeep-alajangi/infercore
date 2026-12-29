#include "infercore/transformer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace infercore {

namespace ops {

void rms_norm(const float* x, const float* weight, float* out, int64_t dim, float eps) noexcept {
    double sum_sq = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) +
                                                             static_cast<double>(eps)));
    for (int64_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void apply_rope_inplace(float* x,
                        int64_t num_heads,
                        int64_t head_dim,
                        int64_t position,
                        float rope_theta) noexcept {
    const int64_t half = head_dim / 2;
    const double pos_d = static_cast<double>(position);
    const double dim_d = static_cast<double>(head_dim);
    const double theta_d = static_cast<double>(rope_theta);

    for (int64_t i = 0; i < half; ++i) {
        // inv_freq[i] = 1.0 / (theta ^ (2*i / head_dim))
        const double inv_freq = 1.0 / std::pow(theta_d, (2.0 * static_cast<double>(i)) / dim_d);
        const double angle = pos_d * inv_freq;
        const float cos_a = static_cast<float>(std::cos(angle));
        const float sin_a = static_cast<float>(std::sin(angle));

        for (int64_t h = 0; h < num_heads; ++h) {
            float* head = x + h * head_dim;
            const float x1 = head[i];
            const float x2 = head[i + half];
            head[i] = x1 * cos_a - x2 * sin_a;
            head[i + half] = x2 * cos_a + x1 * sin_a;
        }
    }
}

void swiglu_inplace(const float* gate, const float* up, float* out, int64_t dim) noexcept {
    for (int64_t i = 0; i < dim; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void softmax_inplace(float* x, int64_t len) noexcept {
    if (len <= 0) return;
    float max_val = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < len; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    double sum = 0.0;
    for (int64_t i = 0; i < len; ++i) {
        const float e = std::exp(x[i] - max_val);
        x[i] = e;
        sum += static_cast<double>(e);
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (int64_t i = 0; i < len; ++i) {
        x[i] *= inv_sum;
    }
}

void linear_project(const float* x,
                    int64_t m,
                    const TensorView& weight,
                    const TensorView* bias,
                    float* out) {
    if (weight.rank() != 2) {
        throw std::invalid_argument("linear_project requires 2D weight [N, K]");
    }
    const int64_t n = weight.dim(0);
    const int64_t k = weight.dim(1);

    std::vector<float> bias_f32;
    if (bias != nullptr && !bias->empty()) {
        bias_f32 = bias->to_f32_vector();
        if (static_cast<int64_t>(bias_f32.size()) != n) {
            throw std::invalid_argument("linear_project bias size mismatch");
        }
    }

    if (weight.dtype() == DType::F32) {
        const float* w = weight.as_f32().data();
        for (int64_t row = 0; row < m; ++row) {
            const float* xr = x + row * k;
            float* yr = out + row * n;
            for (int64_t col = 0; col < n; ++col) {
                const float* wc = w + col * k;
                float acc = bias_f32.empty() ? 0.0f : bias_f32[static_cast<size_t>(col)];
                for (int64_t j = 0; j < k; ++j) {
                    acc += xr[j] * wc[j];
                }
                yr[col] = acc;
            }
        }
        return;
    }

    if (weight.dtype() == DType::BF16) {
        const uint16_t* w = weight.as_u16().data();
        for (int64_t row = 0; row < m; ++row) {
            const float* xr = x + row * k;
            float* yr = out + row * n;
            for (int64_t col = 0; col < n; ++col) {
                const uint16_t* wc = w + col * k;
                float acc = bias_f32.empty() ? 0.0f : bias_f32[static_cast<size_t>(col)];
                for (int64_t j = 0; j < k; ++j) {
                    acc += xr[j] * bf16_to_f32(wc[j]);
                }
                yr[col] = acc;
            }
        }
        return;
    }

    if (weight.dtype() == DType::F16) {
        const uint16_t* w = weight.as_u16().data();
        for (int64_t row = 0; row < m; ++row) {
            const float* xr = x + row * k;
            float* yr = out + row * n;
            for (int64_t col = 0; col < n; ++col) {
                const uint16_t* wc = w + col * k;
                float acc = bias_f32.empty() ? 0.0f : bias_f32[static_cast<size_t>(col)];
                for (int64_t j = 0; j < k; ++j) {
                    acc += xr[j] * f16_to_f32(wc[j]);
                }
                yr[col] = acc;
            }
        }
        return;
    }

    throw std::runtime_error("linear_project: unsupported weight dtype");
}

void gqa_attention_single_step(const float* q,
                               const float* k_cache,
                               const float* v_cache,
                               int64_t seq_len,
                               int64_t num_q_heads,
                               int64_t num_kv_heads,
                               int64_t head_dim,
                               float* out) {
    const int64_t group_size = num_q_heads / num_kv_heads;
    const int64_t kv_stride = num_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(static_cast<size_t>(seq_len));

    for (int64_t qh = 0; qh < num_q_heads; ++qh) {
        const int64_t kvh = qh / group_size;
        const float* q_head = q + qh * head_dim;
        float* o_head = out + qh * head_dim;

        // 1. Attention scores: s_t = (q . k_t) / sqrt(d)
        for (int64_t t = 0; t < seq_len; ++t) {
            const float* k_t = k_cache + t * kv_stride + kvh * head_dim;
            float dot = 0.0f;
            for (int64_t d = 0; d < head_dim; ++d) {
                dot += q_head[d] * k_t[d];
            }
            scores[static_cast<size_t>(t)] = dot * scale;
        }

        // 2. Numerically stable softmax over [0..seq_len-1]
        softmax_inplace(scores.data(), seq_len);

        // 3. Weighted sum of values
        std::fill(o_head, o_head + head_dim, 0.0f);
        for (int64_t t = 0; t < seq_len; ++t) {
            const float p = scores[static_cast<size_t>(t)];
            const float* v_t = v_cache + t * kv_stride + kvh * head_dim;
            for (int64_t d = 0; d < head_dim; ++d) {
                o_head[d] += p * v_t[d];
            }
        }
    }
}

}  // namespace ops

// -----------------------------------------------------------------------------
// ContiguousKVCache
// -----------------------------------------------------------------------------

ContiguousKVCache::ContiguousKVCache(const ModelConfig& config, int64_t max_seq_len)
    : num_layers_(config.num_hidden_layers),
      max_seq_len_(max_seq_len),
      kv_dim_(config.kv_dim()),
      k_data_(static_cast<size_t>(num_layers_ * max_seq_len_ * kv_dim_), 0.0f),
      v_data_(static_cast<size_t>(num_layers_ * max_seq_len_ * kv_dim_), 0.0f) {}

float* ContiguousKVCache::k_at(int64_t layer, int64_t pos) noexcept {
    return k_data_.data() + ((layer * max_seq_len_ + pos) * kv_dim_);
}

float* ContiguousKVCache::v_at(int64_t layer, int64_t pos) noexcept {
    return v_data_.data() + ((layer * max_seq_len_ + pos) * kv_dim_);
}

const float* ContiguousKVCache::k_layer(int64_t layer) const noexcept {
    return k_data_.data() + (layer * max_seq_len_ * kv_dim_);
}

const float* ContiguousKVCache::v_layer(int64_t layer) const noexcept {
    return v_data_.data() + (layer * max_seq_len_ * kv_dim_);
}

void ContiguousKVCache::advance_to(int64_t new_len) {
    if (new_len < 0 || new_len > max_seq_len_) {
        throw std::out_of_range("ContiguousKVCache length exceeds max_seq_len");
    }
    current_len_ = new_len;
}

// -----------------------------------------------------------------------------
// Sampler
// -----------------------------------------------------------------------------

uint64_t Sampler::next_u64() noexcept {
    // SplitMix64 / xorshift64* mixing
    uint64_t z = (rng_state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float Sampler::next_unit_float() noexcept {
    // Uniform in [0, 1) using top 24 bits of precision.
    return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
}

int32_t Sampler::argmax(std::span<const float> logits) noexcept {
    if (logits.empty()) return 0;
    int32_t best_idx = 0;
    float best_val = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = static_cast<int32_t>(i);
        }
    }
    return best_idx;
}

int32_t Sampler::sample(std::span<const float> logits, const SamplingParams& params) {
    if (logits.empty()) {
        throw std::invalid_argument("Sampler::sample called with empty logits");
    }
    if (params.temperature <= 1e-6f) {
        return argmax(logits);
    }

    const size_t n = logits.size();
    std::vector<std::pair<float, int32_t>> scored(n);
    const float inv_temp = 1.0f / params.temperature;
    for (size_t i = 0; i < n; ++i) {
        scored[i] = {logits[i] * inv_temp, static_cast<int32_t>(i)};
    }

    size_t keep = n;
    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < n) {
        keep = static_cast<size_t>(params.top_k);
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep),
                          scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        scored.resize(keep);
    } else if (params.top_p < 1.0f) {
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    // Softmax over retained candidates.
    float max_l = -std::numeric_limits<float>::infinity();
    for (const auto& [val, _] : scored) {
        if (val > max_l) max_l = val;
    }
    double sum = 0.0;
    for (auto& [val, _] : scored) {
        val = std::exp(val - max_l);
        sum += static_cast<double>(val);
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (auto& [val, _] : scored) {
        val *= inv_sum;
    }

    // Apply top-p nucleus cutoff (assumes descending probability order).
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        size_t cutoff = scored.size();
        for (size_t i = 0; i < scored.size(); ++i) {
            cum += scored[i].first;
            if (cum >= params.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        scored.resize(cutoff);
        // Renormalize truncated nucleus.
        double renorm = 0.0;
        for (const auto& [p, _] : scored) renorm += static_cast<double>(p);
        const float inv_r = static_cast<float>(1.0 / renorm);
        for (auto& [p, _] : scored) p *= inv_r;
    }

    const float u = next_unit_float();
    float cdf = 0.0f;
    for (const auto& [p, idx] : scored) {
        cdf += p;
        if (u <= cdf) return idx;
    }
    return scored.back().second;
}

// -----------------------------------------------------------------------------
// TransformerModel
// -----------------------------------------------------------------------------

TransformerModel TransformerModel::load_from_directory(const std::filesystem::path& model_dir) {
    TransformerModel model;
    model.config_ = ModelConfig::from_json_file(model_dir / "config.json");
    model.mmap_shards_ = std::make_unique<ShardedSafetensors>(
        ShardedSafetensors::open_directory(model_dir));
    model.mmap_shards_->prefetch_hint();

    const ShardedSafetensors& sf = *model.mmap_shards_;
    model.embed_tokens_ = sf.get_tensor("model.embed_tokens.weight");
    model.final_norm_ = sf.get_tensor("model.norm.weight");
    if (sf.has_tensor("lm_head.weight")) {
        model.lm_head_ = sf.get_tensor("lm_head.weight");
    } else {
        model.lm_head_ = model.embed_tokens_;
    }

    model.layers_.reserve(static_cast<size_t>(model.config_.num_hidden_layers));
    bool observed_qkv_bias = false;
    for (int64_t l = 0; l < model.config_.num_hidden_layers; ++l) {
        const std::string prefix = "model.layers." + std::to_string(l) + ".";
        LayerWeights lw;
        lw.input_layernorm = sf.get_tensor(prefix + "input_layernorm.weight");
        lw.q_weight = sf.get_tensor(prefix + "self_attn.q_proj.weight");
        lw.k_weight = sf.get_tensor(prefix + "self_attn.k_proj.weight");
        lw.v_weight = sf.get_tensor(prefix + "self_attn.v_proj.weight");
        lw.o_weight = sf.get_tensor(prefix + "self_attn.o_proj.weight");
        if (sf.has_tensor(prefix + "self_attn.q_proj.bias")) {
            lw.q_bias = sf.get_tensor(prefix + "self_attn.q_proj.bias");
            observed_qkv_bias = true;
        }
        if (sf.has_tensor(prefix + "self_attn.k_proj.bias")) {
            lw.k_bias = sf.get_tensor(prefix + "self_attn.k_proj.bias");
        }
        if (sf.has_tensor(prefix + "self_attn.v_proj.bias")) {
            lw.v_bias = sf.get_tensor(prefix + "self_attn.v_proj.bias");
        }
        lw.post_attention_layernorm = sf.get_tensor(prefix + "post_attention_layernorm.weight");
        lw.gate_weight = sf.get_tensor(prefix + "mlp.gate_proj.weight");
        lw.up_weight = sf.get_tensor(prefix + "mlp.up_proj.weight");
        lw.down_weight = sf.get_tensor(prefix + "mlp.down_proj.weight");
        model.layers_.push_back(std::move(lw));
    }
    model.config_.has_qkv_bias = observed_qkv_bias;
    model.cache_small_tensors();
    return model;
}

TransformerModel TransformerModel::create_synthetic(const ModelConfig& config,
                                                    uint64_t seed,
                                                    DType weight_dtype) {
    TransformerModel model;
    model.config_ = config;

    // Simple deterministic LCG/SplitMix PRNG generating small Gaussian-like weights in [-0.1, 0.1].
    uint64_t state = seed ? seed : 0xCAFEBABE12345678ULL;
    auto next_f32 = [&state](float scale) -> float {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);  // [0, 1)
        return (u * 2.0f - 1.0f) * scale;
    };

    auto make_tensor = [&](std::vector<int64_t> shape, float scale, bool ones = false) -> TensorView {
        size_t numel = 1;
        for (int64_t d : shape) numel *= static_cast<size_t>(d);
        std::vector<float> vals(numel);
        if (ones) {
            std::fill(vals.begin(), vals.end(), 1.0f);
        } else {
            for (float& v : vals) v = next_f32(scale);
        }
        OwnedTensor t = (weight_dtype == DType::BF16)
                            ? OwnedTensor::from_f32_as_bf16(vals, shape)
                            : (weight_dtype == DType::F16)
                                  ? OwnedTensor::from_f32_as_f16(vals, shape)
                                  : OwnedTensor::from_f32(vals, shape);
        model.owned_tensors_.push_back(std::move(t));
        return model.owned_tensors_.back().view();
    };

    const int64_t H = config.hidden_size;
    const int64_t I = config.intermediate_size;
    const int64_t Q = config.q_dim();
    const int64_t KV = config.kv_dim();
    const int64_t V = config.vocab_size;

    // Reserve owned_tensors_ so references/views stay valid across pushes (raw heap pointers are stable regardless).
    model.owned_tensors_.reserve(static_cast<size_t>(config.num_hidden_layers * 14 + 4));

    const float std_h = 0.2f / std::sqrt(static_cast<float>(H));
    const float std_i = 0.2f / std::sqrt(static_cast<float>(I));

    model.embed_tokens_ = make_tensor({V, H}, 0.1f);
    model.final_norm_ = make_tensor({H}, 1.0f, /*ones=*/true);
    model.lm_head_ = config.tie_word_embeddings ? model.embed_tokens_ : make_tensor({V, H}, std_h);

    model.layers_.reserve(static_cast<size_t>(config.num_hidden_layers));
    for (int64_t l = 0; l < config.num_hidden_layers; ++l) {
        LayerWeights lw;
        lw.input_layernorm = make_tensor({H}, 1.0f, /*ones=*/true);
        lw.q_weight = make_tensor({Q, H}, std_h);
        lw.k_weight = make_tensor({KV, H}, std_h);
        lw.v_weight = make_tensor({KV, H}, std_h);
        lw.o_weight = make_tensor({H, Q}, std_h);
        if (config.has_qkv_bias) {
            lw.q_bias = make_tensor({Q}, 0.02f);
            lw.k_bias = make_tensor({KV}, 0.02f);
            lw.v_bias = make_tensor({KV}, 0.02f);
        }
        lw.post_attention_layernorm = make_tensor({H}, 1.0f, /*ones=*/true);
        lw.gate_weight = make_tensor({I, H}, std_h);
        lw.up_weight = make_tensor({I, H}, std_h);
        lw.down_weight = make_tensor({H, I}, std_i);
        model.layers_.push_back(std::move(lw));
    }

    model.cache_small_tensors();
    return model;
}

void TransformerModel::cache_small_tensors() {
    final_norm_f32_ = final_norm_.to_f32_vector();
    norm_cache_.resize(layers_.size());
    for (size_t l = 0; l < layers_.size(); ++l) {
        norm_cache_[l].input_norm = layers_[l].input_layernorm.to_f32_vector();
        norm_cache_[l].post_attn_norm = layers_[l].post_attention_layernorm.to_f32_vector();
    }
}

void TransformerModel::forward_token(int32_t token_id,
                                     int64_t pos,
                                     ContiguousKVCache& kv_cache,
                                     std::vector<float>& logits_out) const {
    if (token_id < 0 || token_id >= config_.vocab_size) {
        throw std::out_of_range("token_id out of vocab range");
    }
    if (pos < 0 || pos >= kv_cache.max_seq_len()) {
        throw std::out_of_range("position exceeds KV cache max_seq_len");
    }

    const int64_t H = config_.hidden_size;
    const int64_t I = config_.intermediate_size;
    const int64_t Q = config_.q_dim();
    const int64_t KV = config_.kv_dim();

    std::vector<float> h(static_cast<size_t>(H));
    std::vector<float> norm_buf(static_cast<size_t>(H));
    std::vector<float> q_buf(static_cast<size_t>(Q));
    std::vector<float> attn_out(static_cast<size_t>(Q));
    std::vector<float> proj_out(static_cast<size_t>(H));
    std::vector<float> gate_buf(static_cast<size_t>(I));
    std::vector<float> up_buf(static_cast<size_t>(I));

    // 1. Token embedding lookup
    embed_tokens_.decode_row_to_f32(token_id, h.data());

    // 2. Decoder transformer blocks
    for (int64_t l = 0; l < config_.num_hidden_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const LayerNormCache& nc = norm_cache_[static_cast<size_t>(l)];

        // Pre-attention RMSNorm
        ops::rms_norm(h.data(), nc.input_norm.data(), norm_buf.data(), H, config_.rms_norm_eps);

        // Q, K, V projections (K and V written directly into KV cache slot `pos`)
        float* k_slot = kv_cache.k_at(l, pos);
        float* v_slot = kv_cache.v_at(l, pos);
        ops::linear_project(norm_buf.data(), 1, lw.q_weight,
                            lw.q_bias ? &(*lw.q_bias) : nullptr, q_buf.data());
        ops::linear_project(norm_buf.data(), 1, lw.k_weight,
                            lw.k_bias ? &(*lw.k_bias) : nullptr, k_slot);
        ops::linear_project(norm_buf.data(), 1, lw.v_weight,
                            lw.v_bias ? &(*lw.v_bias) : nullptr, v_slot);

        // Rotary Position Embeddings on Q and K
        ops::apply_rope_inplace(q_buf.data(), config_.num_attention_heads, config_.head_dim, pos,
                                config_.rope_theta);
        ops::apply_rope_inplace(k_slot, config_.num_key_value_heads, config_.head_dim, pos,
                                config_.rope_theta);

        // Grouped-Query Attention over [0 .. pos]
        ops::gqa_attention_single_step(q_buf.data(), kv_cache.k_layer(l), kv_cache.v_layer(l),
                                       pos + 1, config_.num_attention_heads,
                                       config_.num_key_value_heads, config_.head_dim,
                                       attn_out.data());

        // Output projection + residual connection
        ops::linear_project(attn_out.data(), 1, lw.o_weight, nullptr, proj_out.data());
        for (int64_t i = 0; i < H; ++i) {
            h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
        }

        // Pre-MLP RMSNorm
        ops::rms_norm(h.data(), nc.post_attn_norm.data(), norm_buf.data(), H, config_.rms_norm_eps);

        // SwiGLU MLP: down(silu(gate(x)) * up(x)) + residual
        ops::linear_project(norm_buf.data(), 1, lw.gate_weight, nullptr, gate_buf.data());
        ops::linear_project(norm_buf.data(), 1, lw.up_weight, nullptr, up_buf.data());
        ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), I);
        ops::linear_project(gate_buf.data(), 1, lw.down_weight, nullptr, proj_out.data());
        for (int64_t i = 0; i < H; ++i) {
            h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
        }
    }

    kv_cache.advance_to(std::max(kv_cache.current_len(), pos + 1));

    // 3. Final RMSNorm + LM head projection
    ops::rms_norm(h.data(), final_norm_f32_.data(), norm_buf.data(), H, config_.rms_norm_eps);
    logits_out.resize(static_cast<size_t>(config_.vocab_size));
    ops::linear_project(norm_buf.data(), 1, lm_head_, nullptr, logits_out.data());
    (void)KV;
}

void TransformerModel::forward_prefill(std::span<const int32_t> tokens,
                                       int64_t start_pos,
                                       ContiguousKVCache& kv_cache,
                                       std::vector<float>& last_logits_out) const {
    if (tokens.empty()) {
        throw std::invalid_argument("forward_prefill requires non-empty token span");
    }
    const int64_t H = config_.hidden_size;
    const int64_t I = config_.intermediate_size;
    const int64_t Q = config_.q_dim();

    std::vector<float> h(static_cast<size_t>(H));
    std::vector<float> norm_buf(static_cast<size_t>(H));
    std::vector<float> q_buf(static_cast<size_t>(Q));
    std::vector<float> attn_out(static_cast<size_t>(Q));
    std::vector<float> proj_out(static_cast<size_t>(H));
    std::vector<float> gate_buf(static_cast<size_t>(I));
    std::vector<float> up_buf(static_cast<size_t>(I));

    for (size_t idx = 0; idx < tokens.size(); ++idx) {
        const int32_t tok = tokens[idx];
        const int64_t pos = start_pos + static_cast<int64_t>(idx);
        if (tok < 0 || tok >= config_.vocab_size) {
            throw std::out_of_range("token_id out of vocab range during prefill");
        }
        if (pos < 0 || pos >= kv_cache.max_seq_len()) {
            throw std::out_of_range("prefill position exceeds KV cache max_seq_len");
        }

        embed_tokens_.decode_row_to_f32(tok, h.data());
        for (int64_t l = 0; l < config_.num_hidden_layers; ++l) {
            const LayerWeights& lw = layers_[static_cast<size_t>(l)];
            const LayerNormCache& nc = norm_cache_[static_cast<size_t>(l)];

            ops::rms_norm(h.data(), nc.input_norm.data(), norm_buf.data(), H, config_.rms_norm_eps);

            float* k_slot = kv_cache.k_at(l, pos);
            float* v_slot = kv_cache.v_at(l, pos);
            ops::linear_project(norm_buf.data(), 1, lw.q_weight,
                                lw.q_bias ? &(*lw.q_bias) : nullptr, q_buf.data());
            ops::linear_project(norm_buf.data(), 1, lw.k_weight,
                                lw.k_bias ? &(*lw.k_bias) : nullptr, k_slot);
            ops::linear_project(norm_buf.data(), 1, lw.v_weight,
                                lw.v_bias ? &(*lw.v_bias) : nullptr, v_slot);

            ops::apply_rope_inplace(q_buf.data(), config_.num_attention_heads, config_.head_dim,
                                    pos, config_.rope_theta);
            ops::apply_rope_inplace(k_slot, config_.num_key_value_heads, config_.head_dim, pos,
                                    config_.rope_theta);

            ops::gqa_attention_single_step(q_buf.data(), kv_cache.k_layer(l), kv_cache.v_layer(l),
                                           pos + 1, config_.num_attention_heads,
                                           config_.num_key_value_heads, config_.head_dim,
                                           attn_out.data());

            ops::linear_project(attn_out.data(), 1, lw.o_weight, nullptr, proj_out.data());
            for (int64_t i = 0; i < H; ++i) {
                h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
            }

            ops::rms_norm(h.data(), nc.post_attn_norm.data(), norm_buf.data(), H,
                          config_.rms_norm_eps);
            ops::linear_project(norm_buf.data(), 1, lw.gate_weight, nullptr, gate_buf.data());
            ops::linear_project(norm_buf.data(), 1, lw.up_weight, nullptr, up_buf.data());
            ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), I);
            ops::linear_project(gate_buf.data(), 1, lw.down_weight, nullptr, proj_out.data());
            for (int64_t i = 0; i < H; ++i) {
                h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
            }
        }
        kv_cache.advance_to(std::max(kv_cache.current_len(), pos + 1));
    }

    // Only project LM head for the final token in the prefill prompt.
    ops::rms_norm(h.data(), final_norm_f32_.data(), norm_buf.data(), H, config_.rms_norm_eps);
    last_logits_out.resize(static_cast<size_t>(config_.vocab_size));
    ops::linear_project(norm_buf.data(), 1, lm_head_, nullptr, last_logits_out.data());
}

std::vector<int32_t> TransformerModel::generate(std::span<const int32_t> prompt_tokens,
                                                int32_t max_new_tokens,
                                                const SamplingParams& params) const {
    if (prompt_tokens.empty() || max_new_tokens <= 0) return {};

    const int64_t total_cap = static_cast<int64_t>(prompt_tokens.size()) + max_new_tokens + 1;
    ContiguousKVCache kv(config_, total_cap);
    Sampler sampler(params.seed);

    std::vector<float> logits;
    forward_prefill(prompt_tokens, 0, kv, logits);

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_new_tokens));

    int32_t next_tok = sampler.sample(logits, params);
    generated.push_back(next_tok);

    int64_t pos = static_cast<int64_t>(prompt_tokens.size());
    for (int32_t step = 1; step < max_new_tokens; ++step) {
        if (next_tok == config_.eos_token_id) break;
        forward_token(next_tok, pos, kv, logits);
        ++pos;
        next_tok = sampler.sample(logits, params);
        generated.push_back(next_tok);
    }
    return generated;
}

}  // namespace infercore
