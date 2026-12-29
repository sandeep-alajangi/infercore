#include "infercore/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace infercore {

std::string_view precision_name(WeightPrecision p) noexcept {
    switch (p) {
        case WeightPrecision::F32_AMX: return "f32_amx";
        case WeightPrecision::F16: return "f16";
        case WeightPrecision::I8_G32: return "i8_g32";
        case WeightPrecision::I4_G32: return "i4_g32";
    }
    return "unknown";
}

WeightPrecision parse_precision(std::string_view name) {
    if (name == "f32" || name == "f32_amx") return WeightPrecision::F32_AMX;
    if (name == "f16" || name == "fp16") return WeightPrecision::F16;
    if (name == "i8" || name == "int8" || name == "i8_g32") return WeightPrecision::I8_G32;
    if (name == "i4" || name == "int4" || name == "i4_g32") return WeightPrecision::I4_G32;
    throw std::invalid_argument("Unsupported precision: " + std::string(name));
}

size_t AcceleratedEngine::PackedWeight::nbytes() const noexcept {
    return f32.size() * sizeof(float) + f16.nbytes() + i8.nbytes() + i4.nbytes();
}

AcceleratedEngine::PackedWeight AcceleratedEngine::pack_weight(const TensorView& tv) const {
    PackedWeight pw;
    pw.rows = tv.dim(0);
    pw.cols = tv.dim(1);
    switch (precision_) {
        case WeightPrecision::F32_AMX:
            pw.f32 = tv.to_f32_vector();
            break;
        case WeightPrecision::F16:
            pw.f16 = convert_to_f16_matrix(tv);
            break;
        case WeightPrecision::I8_G32:
            pw.i8 = quantize_matrix_i8(tv, 32);
            break;
        case WeightPrecision::I4_G32:
            pw.i4 = quantize_matrix_i4(tv, 32);
            break;
    }
    return pw;
}

AcceleratedEngine::AcceleratedEngine(const TransformerModel& model,
                                     ComputeBackend& backend,
                                     WeightPrecision precision)
    : model_(model), backend_(backend), precision_(precision) {
    const auto t0 = std::chrono::steady_clock::now();
    const ModelConfig& cfg = model_.config();
    const size_t num_layers = static_cast<size_t>(cfg.num_hidden_layers);
    layers_.resize(num_layers);

    // Parallelize weight conversion/quantization across layers on host CPU cores.
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t num_workers = std::min<size_t>(hw, num_layers + 1);

    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    std::mutex err_mu;
    std::exception_ptr first_error = nullptr;

    auto capture_error = [&](std::exception_ptr ep) {
        std::lock_guard<std::mutex> lock(err_mu);
        if (!first_error) first_error = ep;
    };

    auto pack_layer_range = [this, &capture_error](size_t l0, size_t l1) {
        try {
            for (size_t l = l0; l < l1; ++l) {
                const LayerWeights& src = model_.layer(static_cast<int64_t>(l));
                PackedLayer& dst = layers_[l];
                dst.input_norm = src.input_layernorm.to_f32_vector();
                dst.post_attn_norm = src.post_attention_layernorm.to_f32_vector();
                dst.q_w = pack_weight(src.q_weight);
                if (src.q_bias) dst.q_b = src.q_bias->to_f32_vector();
                dst.k_w = pack_weight(src.k_weight);
                if (src.k_bias) dst.k_b = src.k_bias->to_f32_vector();
                dst.v_w = pack_weight(src.v_weight);
                if (src.v_bias) dst.v_b = src.v_bias->to_f32_vector();
                dst.o_w = pack_weight(src.o_weight);
                dst.gate_w = pack_weight(src.gate_weight);
                dst.up_w = pack_weight(src.up_weight);
                dst.down_w = pack_weight(src.down_weight);
            }
        } catch (...) {
            capture_error(std::current_exception());
        }
    };

    // Dedicated worker packs the large lm_head while remaining workers pack transformer layers.
    std::thread lm_thread([this, &capture_error]() {
        try {
            final_norm_ = model_.final_norm().to_f32_vector();
            lm_head_ = pack_weight(model_.lm_head());
        } catch (...) {
            capture_error(std::current_exception());
        }
    });

    const size_t layer_workers = std::max<size_t>(1, num_workers - 1);
    const size_t chunk = (num_layers + layer_workers - 1) / layer_workers;
    for (size_t w = 0; w < layer_workers; ++w) {
        const size_t l0 = w * chunk;
        const size_t l1 = std::min(num_layers, l0 + chunk);
        if (l0 < l1) {
            workers.emplace_back(pack_layer_range, l0, l1);
        }
    }
    for (auto& th : workers) th.join();
    lm_thread.join();
    if (first_error) {
        std::rethrow_exception(first_error);
    }

    size_t total_bytes = lm_head_.nbytes() + final_norm_.size() * sizeof(float);
    for (const auto& l : layers_) {
        total_bytes += l.q_w.nbytes() + l.k_w.nbytes() + l.v_w.nbytes() + l.o_w.nbytes() +
                       l.gate_w.nbytes() + l.up_w.nbytes() + l.down_w.nbytes() +
                       (l.input_norm.size() + l.post_attn_norm.size() + l.q_b.size() +
                        l.k_b.size() + l.v_b.size()) * sizeof(float);
    }
    packed_weight_bytes_ = total_bytes;

    const auto t1 = std::chrono::steady_clock::now();
    pack_time_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void AcceleratedEngine::linear_1(const float* x,
                                 const PackedWeight& w,
                                 const std::vector<float>& bias,
                                 float* y) const {
    switch (precision_) {
        case WeightPrecision::F32_AMX:
            backend_.gemm_f32(x, w.f32.data(), y, 1, w.rows, w.cols);
            break;
        case WeightPrecision::F16:
            backend_.gemv_f16(x, w.f16, y);
            break;
        case WeightPrecision::I8_G32:
            backend_.gemv_i8(x, w.i8, y);
            break;
        case WeightPrecision::I4_G32:
            backend_.gemv_i4(x, w.i4, y);
            break;
    }
    if (!bias.empty()) {
        for (int64_t i = 0; i < w.rows; ++i) {
            y[i] += bias[static_cast<size_t>(i)];
        }
    }
}

void AcceleratedEngine::linear_batch(const float* x,
                                     int64_t m,
                                     const PackedWeight& w,
                                     const std::vector<float>& bias,
                                     float* y) const {
    if (m == 1) {
        linear_1(x, w, bias, y);
        return;
    }
    if (precision_ == WeightPrecision::F32_AMX) {
        backend_.gemm_f32(x, w.f32.data(), y, m, w.rows, w.cols);
        if (!bias.empty()) {
            for (int64_t r = 0; r < m; ++r) {
                float* yr = y + r * w.rows;
                for (int64_t i = 0; i < w.rows; ++i) {
                    yr[i] += bias[static_cast<size_t>(i)];
                }
            }
        }
        return;
    }
    for (int64_t r = 0; r < m; ++r) {
        linear_1(x + r * w.cols, w, bias, y + r * w.rows);
    }
}

void AcceleratedEngine::forward_token(int32_t token_id,
                                      int64_t pos,
                                      ContiguousKVCache& kv_cache,
                                      std::vector<float>& logits_out) const {
    const ModelConfig& cfg = model_.config();
    if (token_id < 0 || token_id >= cfg.vocab_size) {
        throw std::out_of_range("AcceleratedEngine::forward_token token_id out of vocab range");
    }
    if (pos < 0 || pos >= kv_cache.max_seq_len()) {
        throw std::out_of_range("AcceleratedEngine::forward_token pos exceeds KV cache max_seq_len");
    }
    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t Q = cfg.q_dim();

    std::vector<float> h(static_cast<size_t>(H));
    std::vector<float> norm_buf(static_cast<size_t>(H));
    std::vector<float> q_buf(static_cast<size_t>(Q));
    std::vector<float> attn_out(static_cast<size_t>(Q));
    std::vector<float> proj_out(static_cast<size_t>(H));
    std::vector<float> gate_buf(static_cast<size_t>(I));
    std::vector<float> up_buf(static_cast<size_t>(I));

    model_.embed_tokens().decode_row_to_f32(token_id, h.data());

    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const PackedLayer& pl = layers_[static_cast<size_t>(l)];

        backend_.rms_norm(h.data(), pl.input_norm.data(), norm_buf.data(), 1, H, cfg.rms_norm_eps);

        float* k_slot = kv_cache.k_at(l, pos);
        float* v_slot = kv_cache.v_at(l, pos);
        linear_1(norm_buf.data(), pl.q_w, pl.q_b, q_buf.data());
        linear_1(norm_buf.data(), pl.k_w, pl.k_b, k_slot);
        linear_1(norm_buf.data(), pl.v_w, pl.v_b, v_slot);

        ops::apply_rope_inplace(q_buf.data(), cfg.num_attention_heads, cfg.head_dim, pos, cfg.rope_theta);
        ops::apply_rope_inplace(k_slot, cfg.num_key_value_heads, cfg.head_dim, pos, cfg.rope_theta);

        backend_.flash_attention_causal(q_buf.data(), kv_cache.k_layer(l), kv_cache.v_layer(l),
                                        attn_out.data(), /*seq_q=*/1, /*seq_kv=*/pos + 1,
                                        cfg.num_attention_heads, cfg.num_key_value_heads,
                                        cfg.head_dim, /*query_pos_offset=*/pos);

        linear_1(attn_out.data(), pl.o_w, {}, proj_out.data());
        for (int64_t i = 0; i < H; ++i) h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];

        backend_.rms_norm(h.data(), pl.post_attn_norm.data(), norm_buf.data(), 1, H, cfg.rms_norm_eps);
        linear_1(norm_buf.data(), pl.gate_w, {}, gate_buf.data());
        linear_1(norm_buf.data(), pl.up_w, {}, up_buf.data());
        ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), I);
        linear_1(gate_buf.data(), pl.down_w, {}, proj_out.data());
        for (int64_t i = 0; i < H; ++i) h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
    }

    kv_cache.advance_to(std::max(kv_cache.current_len(), pos + 1));

    backend_.rms_norm(h.data(), final_norm_.data(), norm_buf.data(), 1, H, cfg.rms_norm_eps);
    logits_out.resize(static_cast<size_t>(cfg.vocab_size));
    linear_1(norm_buf.data(), lm_head_, {}, logits_out.data());
}

void AcceleratedEngine::forward_prefill(std::span<const int32_t> tokens,
                                        int64_t start_pos,
                                        ContiguousKVCache& kv_cache,
                                        std::vector<float>& last_logits_out) const {
    if (tokens.empty()) {
        throw std::invalid_argument("AcceleratedEngine::forward_prefill requires non-empty tokens");
    }
    const ModelConfig& cfg = model_.config();
    const int64_t S = static_cast<int64_t>(tokens.size());
    if (start_pos < 0 || start_pos > kv_cache.max_seq_len() - S) {
        throw std::out_of_range("AcceleratedEngine::forward_prefill range exceeds KV cache max_seq_len");
    }
    for (int32_t tok : tokens) {
        if (tok < 0 || tok >= cfg.vocab_size) {
            throw std::out_of_range("AcceleratedEngine::forward_prefill token_id out of vocab range");
        }
    }
    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t Q = cfg.q_dim();
    const int64_t KV = cfg.kv_dim();

    std::vector<float> h(static_cast<size_t>(S * H));
    std::vector<float> norm_buf(static_cast<size_t>(S * H));
    std::vector<float> q_buf(static_cast<size_t>(S * Q));
    std::vector<float> attn_out(static_cast<size_t>(S * Q));
    std::vector<float> proj_out(static_cast<size_t>(S * H));
    std::vector<float> gate_buf(static_cast<size_t>(S * I));
    std::vector<float> up_buf(static_cast<size_t>(S * I));

    for (int64_t t = 0; t < S; ++t) {
        model_.embed_tokens().decode_row_to_f32(tokens[static_cast<size_t>(t)], h.data() + t * H);
    }

    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const PackedLayer& pl = layers_[static_cast<size_t>(l)];

        backend_.rms_norm(h.data(), pl.input_norm.data(), norm_buf.data(), S, H, cfg.rms_norm_eps);

        float* k_dst = kv_cache.k_at(l, start_pos);
        float* v_dst = kv_cache.v_at(l, start_pos);
        linear_batch(norm_buf.data(), S, pl.q_w, pl.q_b, q_buf.data());
        linear_batch(norm_buf.data(), S, pl.k_w, pl.k_b, k_dst);
        linear_batch(norm_buf.data(), S, pl.v_w, pl.v_b, v_dst);

        for (int64_t t = 0; t < S; ++t) {
            ops::apply_rope_inplace(q_buf.data() + t * Q, cfg.num_attention_heads, cfg.head_dim,
                                    start_pos + t, cfg.rope_theta);
            ops::apply_rope_inplace(k_dst + t * KV, cfg.num_key_value_heads, cfg.head_dim,
                                    start_pos + t, cfg.rope_theta);
        }

        backend_.flash_attention_causal(q_buf.data(), kv_cache.k_layer(l), kv_cache.v_layer(l),
                                        attn_out.data(), /*seq_q=*/S, /*seq_kv=*/start_pos + S,
                                        cfg.num_attention_heads, cfg.num_key_value_heads,
                                        cfg.head_dim, /*query_pos_offset=*/start_pos);

        linear_batch(attn_out.data(), S, pl.o_w, {}, proj_out.data());
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];

        backend_.rms_norm(h.data(), pl.post_attn_norm.data(), norm_buf.data(), S, H, cfg.rms_norm_eps);
        linear_batch(norm_buf.data(), S, pl.gate_w, {}, gate_buf.data());
        linear_batch(norm_buf.data(), S, pl.up_w, {}, up_buf.data());
        ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), S * I);
        linear_batch(gate_buf.data(), S, pl.down_w, {}, proj_out.data());
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];
    }

    kv_cache.advance_to(std::max(kv_cache.current_len(), start_pos + S));

    // Only project LM head for the final token in the prompt.
    const float* last_h = h.data() + (S - 1) * H;
    std::vector<float> last_norm(static_cast<size_t>(H));
    backend_.rms_norm(last_h, final_norm_.data(), last_norm.data(), 1, H, cfg.rms_norm_eps);
    last_logits_out.resize(static_cast<size_t>(cfg.vocab_size));
    linear_1(last_norm.data(), lm_head_, {}, last_logits_out.data());
}

GenerationResult AcceleratedEngine::generate(std::span<const int32_t> prompt_tokens,
                                             int32_t max_new_tokens,
                                             const SamplingParams& params) const {
    GenerationResult res;
    res.weight_pack_ms = pack_time_ms_;
    if (prompt_tokens.empty() || max_new_tokens <= 0) return res;

    const ModelConfig& cfg = model_.config();
    ContiguousKVCache kv(cfg, static_cast<int64_t>(prompt_tokens.size()) + max_new_tokens + 1);
    Sampler sampler(params.seed);

    const auto tp0 = std::chrono::steady_clock::now();
    forward_prefill(prompt_tokens, 0, kv, res.last_logits);
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    res.prefill_tok_per_sec =
        (res.prefill_ms > 0.0) ? (static_cast<double>(prompt_tokens.size()) * 1000.0 / res.prefill_ms) : 0.0;

    int32_t next_tok = sampler.sample(res.last_logits, params);
    res.tokens.push_back(next_tok);

    const auto td0 = std::chrono::steady_clock::now();
    int64_t pos = static_cast<int64_t>(prompt_tokens.size());
    int32_t decode_steps = 0;
    for (int32_t step = 1; step < max_new_tokens; ++step) {
        if (next_tok == cfg.eos_token_id) break;
        forward_token(next_tok, pos, kv, res.last_logits);
        ++pos;
        ++decode_steps;
        next_tok = sampler.sample(res.last_logits, params);
        res.tokens.push_back(next_tok);
    }
    const auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.decode_tok_per_sec =
        (res.decode_ms > 0.0 && decode_steps > 0)
            ? (static_cast<double>(decode_steps) * 1000.0 / res.decode_ms)
            : 0.0;
    return res;
}

#if !defined(__APPLE__)
struct MetalResidentEngine::Impl {};
MetalResidentEngine::MetalResidentEngine(const TransformerModel&, WeightPrecision, int64_t) {
    throw std::runtime_error("MetalResidentEngine is only supported on Apple Silicon macOS");
}
MetalResidentEngine::~MetalResidentEngine() = default;
MetalResidentEngine::MetalResidentEngine(MetalResidentEngine&&) noexcept = default;
MetalResidentEngine& MetalResidentEngine::operator=(MetalResidentEngine&&) noexcept = default;
bool MetalResidentEngine::is_available() noexcept { return false; }
const ModelConfig& MetalResidentEngine::config() const noexcept { std::terminate(); }
WeightPrecision MetalResidentEngine::precision() const noexcept { return WeightPrecision::F16; }
std::string MetalResidentEngine::device_name() const { return "unavailable"; }
double MetalResidentEngine::pack_time_ms() const noexcept { return 0.0; }
size_t MetalResidentEngine::packed_weight_bytes() const noexcept { return 0; }
int64_t MetalResidentEngine::max_seq_len() const noexcept { return 0; }
void MetalResidentEngine::reset_kv_cache() noexcept {}
void MetalResidentEngine::forward_token(int32_t, int64_t, std::vector<float>&, bool) {}
void MetalResidentEngine::forward_prefill(std::span<const int32_t>, int64_t, std::vector<float>&) {}
GenerationResult MetalResidentEngine::generate(std::span<const int32_t>, int32_t, const SamplingParams&) {
    return {};
}
#endif

}  // namespace infercore
