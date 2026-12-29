#include "infercore/engine.hpp"

#include <algorithm>
#include <array>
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

AcceleratedEngine::PackedWeight AcceleratedEngine::pack_fused_weights(
    std::span<const TensorView> tvs) const {
    if (tvs.empty()) {
        throw std::invalid_argument("pack_fused_weights requires non-empty tensor list");
    }
    PackedWeight pw;
    pw.cols = tvs[0].dim(1);
    for (const auto& tv : tvs) {
        if (tv.rank() != 2 || tv.dim(1) != pw.cols) {
            throw std::invalid_argument("pack_fused_weights shape mismatch");
        }
        pw.rows += tv.dim(0);
    }

    switch (precision_) {
        case WeightPrecision::F32_AMX: {
            pw.f32.reserve(static_cast<size_t>(pw.rows * pw.cols));
            for (const auto& tv : tvs) {
                const std::vector<float> part = tv.to_f32_vector();
                pw.f32.insert(pw.f32.end(), part.begin(), part.end());
            }
            break;
        }
        case WeightPrecision::F16: {
            std::vector<MatrixF16> parts;
            parts.reserve(tvs.size());
            for (const auto& tv : tvs) parts.push_back(convert_to_f16_matrix(tv));
            pw.f16 = concat_f16_rows(parts);
            break;
        }
        case WeightPrecision::I8_G32: {
            std::vector<QuantizedMatrixI8> parts;
            parts.reserve(tvs.size());
            for (const auto& tv : tvs) parts.push_back(quantize_matrix_i8(tv, 32));
            pw.i8 = concat_i8_rows(parts);
            break;
        }
        case WeightPrecision::I4_G32: {
            std::vector<QuantizedMatrixI4> parts;
            parts.reserve(tvs.size());
            for (const auto& tv : tvs) parts.push_back(quantize_matrix_i4(tv, 32));
            pw.i4 = concat_i4_rows(parts);
            break;
        }
    }
    return pw;
}

AcceleratedEngine::AcceleratedEngine(const TransformerModel& model,
                                     ComputeBackend& backend,
                                     WeightPrecision precision,
                                     bool enable_fused_projections)
    : model_(model),
      backend_(backend),
      precision_(precision),
      fused_projections_(enable_fused_projections) {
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

    const int64_t Q = cfg.q_dim();
    const int64_t KV = cfg.kv_dim();

    auto pack_layer_range = [this, Q, KV, &capture_error](size_t l0, size_t l1) {
        try {
            for (size_t l = l0; l < l1; ++l) {
                const LayerWeights& src = model_.layer(static_cast<int64_t>(l));
                PackedLayer& dst = layers_[l];
                dst.input_norm = src.input_layernorm.to_f32_vector();
                dst.post_attn_norm = src.post_attention_layernorm.to_f32_vector();

                if (fused_projections_) {
                    const std::array<TensorView, 3> qkv_views = {src.q_weight, src.k_weight, src.v_weight};
                    dst.qkv_w = pack_fused_weights(qkv_views);
                    if (src.q_bias || src.k_bias || src.v_bias) {
                        dst.qkv_b.assign(static_cast<size_t>(Q + 2 * KV), 0.0f);
                        if (src.q_bias) {
                            const auto qb = src.q_bias->to_f32_vector();
                            std::copy(qb.begin(), qb.end(), dst.qkv_b.begin());
                        }
                        if (src.k_bias) {
                            const auto kb = src.k_bias->to_f32_vector();
                            std::copy(kb.begin(), kb.end(), dst.qkv_b.begin() + Q);
                        }
                        if (src.v_bias) {
                            const auto vb = src.v_bias->to_f32_vector();
                            std::copy(vb.begin(), vb.end(), dst.qkv_b.begin() + Q + KV);
                        }
                    }
                    const std::array<TensorView, 2> gu_views = {src.gate_weight, src.up_weight};
                    dst.gate_up_w = pack_fused_weights(gu_views);
                } else {
                    dst.q_w = pack_weight(src.q_weight);
                    if (src.q_bias) dst.q_b = src.q_bias->to_f32_vector();
                    dst.k_w = pack_weight(src.k_weight);
                    if (src.k_bias) dst.k_b = src.k_bias->to_f32_vector();
                    dst.v_w = pack_weight(src.v_weight);
                    if (src.v_bias) dst.v_b = src.v_bias->to_f32_vector();
                    dst.gate_w = pack_weight(src.gate_weight);
                    dst.up_w = pack_weight(src.up_weight);
                }

                dst.o_w = pack_weight(src.o_weight);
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
        total_bytes += l.q_w.nbytes() + l.k_w.nbytes() + l.v_w.nbytes() + l.qkv_w.nbytes() +
                       l.o_w.nbytes() + l.gate_w.nbytes() + l.up_w.nbytes() +
                       l.gate_up_w.nbytes() + l.down_w.nbytes() +
                       (l.input_norm.size() + l.post_attn_norm.size() + l.q_b.size() +
                        l.k_b.size() + l.v_b.size() + l.qkv_b.size()) * sizeof(float);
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
    if (m <= 0) return;
    if (m == 1) {
        linear_1(x, w, bias, y);
        return;
    }
    switch (precision_) {
        case WeightPrecision::F32_AMX:
            backend_.gemm_f32(x, w.f32.data(), y, m, w.rows, w.cols);
            break;
        case WeightPrecision::F16:
            backend_.gemm_f16(x, w.f16, y, m);
            break;
        case WeightPrecision::I8_G32:
            backend_.gemm_i8(x, w.i8, y, m);
            break;
        case WeightPrecision::I4_G32:
            backend_.gemm_i4(x, w.i4, y, m);
            break;
    }
    if (!bias.empty()) {
        for (int64_t r = 0; r < m; ++r) {
            float* yr = y + r * w.rows;
            for (int64_t i = 0; i < w.rows; ++i) {
                yr[i] += bias[static_cast<size_t>(i)];
            }
        }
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
    const int64_t KV = cfg.kv_dim();

    std::vector<float> h(static_cast<size_t>(H));
    std::vector<float> norm_buf(static_cast<size_t>(H));
    std::vector<float> q_buf(static_cast<size_t>(fused_projections_ ? (Q + 2 * KV) : Q));
    std::vector<float> attn_out(static_cast<size_t>(Q));
    std::vector<float> proj_out(static_cast<size_t>(H));
    std::vector<float> gate_buf(static_cast<size_t>(fused_projections_ ? (2 * I) : I));
    std::vector<float> up_buf(static_cast<size_t>(fused_projections_ ? 0 : I));

    model_.embed_tokens().decode_row_to_f32(token_id, h.data());

    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const PackedLayer& pl = layers_[static_cast<size_t>(l)];

        backend_.rms_norm(h.data(), pl.input_norm.data(), norm_buf.data(), 1, H, cfg.rms_norm_eps);

        float* k_slot = kv_cache.k_at(l, pos);
        float* v_slot = kv_cache.v_at(l, pos);
        if (fused_projections_) {
            linear_1(norm_buf.data(), pl.qkv_w, pl.qkv_b, q_buf.data());
            std::memcpy(k_slot, q_buf.data() + Q, static_cast<size_t>(KV) * sizeof(float));
            std::memcpy(v_slot, q_buf.data() + Q + KV, static_cast<size_t>(KV) * sizeof(float));
        } else {
            linear_1(norm_buf.data(), pl.q_w, pl.q_b, q_buf.data());
            linear_1(norm_buf.data(), pl.k_w, pl.k_b, k_slot);
            linear_1(norm_buf.data(), pl.v_w, pl.v_b, v_slot);
        }

        ops::apply_rope_inplace(q_buf.data(), cfg.num_attention_heads, cfg.head_dim, pos, cfg.rope_theta);
        ops::apply_rope_inplace(k_slot, cfg.num_key_value_heads, cfg.head_dim, pos, cfg.rope_theta);

        backend_.flash_attention_causal(q_buf.data(), kv_cache.k_layer(l), kv_cache.v_layer(l),
                                        attn_out.data(), /*seq_q=*/1, /*seq_kv=*/pos + 1,
                                        cfg.num_attention_heads, cfg.num_key_value_heads,
                                        cfg.head_dim, /*query_pos_offset=*/pos);

        linear_1(attn_out.data(), pl.o_w, {}, proj_out.data());
        for (int64_t i = 0; i < H; ++i) h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];

        backend_.rms_norm(h.data(), pl.post_attn_norm.data(), norm_buf.data(), 1, H, cfg.rms_norm_eps);
        if (fused_projections_) {
            linear_1(norm_buf.data(), pl.gate_up_w, {}, gate_buf.data());
            ops::swiglu_inplace(gate_buf.data(), gate_buf.data() + I, gate_buf.data(), I);
        } else {
            linear_1(norm_buf.data(), pl.gate_w, {}, gate_buf.data());
            linear_1(norm_buf.data(), pl.up_w, {}, up_buf.data());
            ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), I);
        }
        linear_1(gate_buf.data(), pl.down_w, {}, proj_out.data());
        for (int64_t i = 0; i < H; ++i) h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
    }

    kv_cache.advance_to(std::max(kv_cache.current_len(), pos + 1));

    backend_.rms_norm(h.data(), final_norm_.data(), norm_buf.data(), 1, H, cfg.rms_norm_eps);
    logits_out.resize(static_cast<size_t>(cfg.vocab_size));
    linear_1(norm_buf.data(), lm_head_, {}, logits_out.data());
}

void AcceleratedEngine::forward_prefill_impl(std::span<const int32_t> tokens,
                                             int64_t start_pos,
                                             ContiguousKVCache& kv_cache,
                                             std::vector<float>& logits_out,
                                             bool return_all_positions) const {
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
    const int64_t QKV = Q + 2 * KV;

    std::vector<float> h(static_cast<size_t>(S * H));
    std::vector<float> norm_buf(static_cast<size_t>(S * H));
    std::vector<float> q_buf(static_cast<size_t>(S * Q));
    std::vector<float> qkv_buf(static_cast<size_t>(fused_projections_ ? (S * QKV) : 0));
    std::vector<float> attn_out(static_cast<size_t>(S * Q));
    std::vector<float> proj_out(static_cast<size_t>(S * H));
    std::vector<float> gate_buf(static_cast<size_t>(S * I));
    std::vector<float> up_buf(static_cast<size_t>(fused_projections_ ? 0 : (S * I)));
    std::vector<float> gate_up_buf(static_cast<size_t>(fused_projections_ ? (S * 2 * I) : 0));

    for (int64_t t = 0; t < S; ++t) {
        model_.embed_tokens().decode_row_to_f32(tokens[static_cast<size_t>(t)], h.data() + t * H);
    }

    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const PackedLayer& pl = layers_[static_cast<size_t>(l)];

        backend_.rms_norm(h.data(), pl.input_norm.data(), norm_buf.data(), S, H, cfg.rms_norm_eps);

        float* k_dst = kv_cache.k_at(l, start_pos);
        float* v_dst = kv_cache.v_at(l, start_pos);
        if (fused_projections_) {
            linear_batch(norm_buf.data(), S, pl.qkv_w, pl.qkv_b, qkv_buf.data());
            for (int64_t t = 0; t < S; ++t) {
                const float* row = qkv_buf.data() + t * QKV;
                std::memcpy(q_buf.data() + t * Q, row, static_cast<size_t>(Q) * sizeof(float));
                std::memcpy(k_dst + t * KV, row + Q, static_cast<size_t>(KV) * sizeof(float));
                std::memcpy(v_dst + t * KV, row + Q + KV, static_cast<size_t>(KV) * sizeof(float));
            }
        } else {
            linear_batch(norm_buf.data(), S, pl.q_w, pl.q_b, q_buf.data());
            linear_batch(norm_buf.data(), S, pl.k_w, pl.k_b, k_dst);
            linear_batch(norm_buf.data(), S, pl.v_w, pl.v_b, v_dst);
        }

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
        if (fused_projections_) {
            linear_batch(norm_buf.data(), S, pl.gate_up_w, {}, gate_up_buf.data());
            for (int64_t t = 0; t < S; ++t) {
                const float* row = gate_up_buf.data() + t * (2 * I);
                ops::swiglu_inplace(row, row + I, gate_buf.data() + t * I, I);
            }
        } else {
            linear_batch(norm_buf.data(), S, pl.gate_w, {}, gate_buf.data());
            linear_batch(norm_buf.data(), S, pl.up_w, {}, up_buf.data());
            ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), S * I);
        }
        linear_batch(gate_buf.data(), S, pl.down_w, {}, proj_out.data());
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];
    }

    kv_cache.advance_to(std::max(kv_cache.current_len(), start_pos + S));

    if (return_all_positions) {
        backend_.rms_norm(h.data(), final_norm_.data(), norm_buf.data(), S, H, cfg.rms_norm_eps);
        logits_out.resize(static_cast<size_t>(S * cfg.vocab_size));
        linear_batch(norm_buf.data(), S, lm_head_, {}, logits_out.data());
    } else {
        const float* last_h = h.data() + (S - 1) * H;
        std::vector<float> last_norm(static_cast<size_t>(H));
        backend_.rms_norm(last_h, final_norm_.data(), last_norm.data(), 1, H, cfg.rms_norm_eps);
        logits_out.resize(static_cast<size_t>(cfg.vocab_size));
        linear_1(last_norm.data(), lm_head_, {}, logits_out.data());
    }
}

void AcceleratedEngine::forward_prefill(std::span<const int32_t> tokens,
                                        int64_t start_pos,
                                        ContiguousKVCache& kv_cache,
                                        std::vector<float>& last_logits_out) const {
    forward_prefill_impl(tokens, start_pos, kv_cache, last_logits_out, /*return_all_positions=*/false);
}

void AcceleratedEngine::forward_prefill_all_logits(std::span<const int32_t> tokens,
                                                   int64_t start_pos,
                                                   ContiguousKVCache& kv_cache,
                                                   std::vector<float>& all_logits_out) const {
    forward_prefill_impl(tokens, start_pos, kv_cache, all_logits_out, /*return_all_positions=*/true);
}

void AcceleratedEngine::forward_mixed_batch_paged(std::span<const PagedSeqInput> seqs,
                                                  PagedKVCache& kv_cache,
                                                  std::vector<std::vector<float>>& logits_out) const {
    logits_out.assign(seqs.size(), {});
    if (seqs.empty()) return;

    const ModelConfig& cfg = model_.config();
    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t Q = cfg.q_dim();
    const int64_t KV = cfg.kv_dim();
    const int64_t QKV = Q + 2 * KV;

    std::vector<int64_t> seq_offsets(seqs.size(), 0);
    int64_t total_tokens = 0;
    for (size_t s = 0; s < seqs.size(); ++s) {
        const auto& inp = seqs[s];
        if (inp.tokens.empty()) {
            throw std::invalid_argument("forward_mixed_batch_paged requires non-empty tokens per sequence");
        }
        if (!kv_cache.has_sequence(inp.seq_id)) {
            throw std::out_of_range("forward_mixed_batch_paged sequence missing from PagedKVCache");
        }
        const auto& bt = kv_cache.block_table(inp.seq_id);
        if (bt.swapped_out) {
            throw std::logic_error("forward_mixed_batch_paged called on swapped-out sequence");
        }
        const int64_t len = static_cast<int64_t>(inp.tokens.size());
        if (inp.start_pos < 0 || inp.start_pos + len > bt.num_tokens) {
            throw std::out_of_range("forward_mixed_batch_paged token range exceeds PagedKVCache slots");
        }
        for (int32_t tok : inp.tokens) {
            if (tok < 0 || tok >= cfg.vocab_size) {
                throw std::out_of_range("forward_mixed_batch_paged token_id out of vocab range");
            }
        }
        seq_offsets[s] = total_tokens;
        total_tokens += len;
    }

    std::vector<float> h(static_cast<size_t>(total_tokens * H));
    std::vector<float> norm_buf(static_cast<size_t>(total_tokens * H));
    std::vector<float> q_buf(static_cast<size_t>(total_tokens * Q));
    std::vector<float> k_buf(static_cast<size_t>(fused_projections_ ? 0 : (total_tokens * KV)));
    std::vector<float> v_buf(static_cast<size_t>(fused_projections_ ? 0 : (total_tokens * KV)));
    std::vector<float> qkv_buf(static_cast<size_t>(fused_projections_ ? (total_tokens * QKV) : 0));
    std::vector<float> attn_out(static_cast<size_t>(total_tokens * Q));
    std::vector<float> proj_out(static_cast<size_t>(total_tokens * H));
    std::vector<float> gate_buf(static_cast<size_t>(total_tokens * I));
    std::vector<float> up_buf(static_cast<size_t>(fused_projections_ ? 0 : (total_tokens * I)));
    std::vector<float> gate_up_buf(static_cast<size_t>(fused_projections_ ? (total_tokens * 2 * I) : 0));

    // 1. Gather embeddings for ALL tokens across ALL concurrent sequences in the mixed batch.
    for (size_t s = 0; s < seqs.size(); ++s) {
        const auto& inp = seqs[s];
        const int64_t base = seq_offsets[s];
        for (size_t t = 0; t < inp.tokens.size(); ++t) {
            model_.embed_tokens().decode_row_to_f32(
                inp.tokens[t], h.data() + (base + static_cast<int64_t>(t)) * H);
        }
    }

    // 2. Shared batched transformer layers: linear weights streamed ONCE for all concurrent users!
    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const PackedLayer& pl = layers_[static_cast<size_t>(l)];

        backend_.rms_norm(h.data(), pl.input_norm.data(), norm_buf.data(), total_tokens, H, cfg.rms_norm_eps);

        if (fused_projections_) {
            linear_batch(norm_buf.data(), total_tokens, pl.qkv_w, pl.qkv_b, qkv_buf.data());
        } else {
            linear_batch(norm_buf.data(), total_tokens, pl.q_w, pl.q_b, q_buf.data());
            linear_batch(norm_buf.data(), total_tokens, pl.k_w, pl.k_b, k_buf.data());
            linear_batch(norm_buf.data(), total_tokens, pl.v_w, pl.v_b, v_buf.data());
        }

        // Apply per-sequence positional RoPE, write K/V into PagedKVCache (CoW safe!), and run paged attention.
        for (size_t s = 0; s < seqs.size(); ++s) {
            const auto& inp = seqs[s];
            const int64_t base = seq_offsets[s];
            const int64_t len = static_cast<int64_t>(inp.tokens.size());

            for (int64_t t = 0; t < len; ++t) {
                const int64_t row_idx = base + t;
                const int64_t pos = inp.start_pos + t;
                float* q_row = q_buf.data() + row_idx * Q;
                float* k_row = nullptr;
                const float* v_row = nullptr;
                if (fused_projections_) {
                    float* qkv_row = qkv_buf.data() + row_idx * QKV;
                    std::memcpy(q_row, qkv_row, static_cast<size_t>(Q) * sizeof(float));
                    k_row = qkv_row + Q;
                    v_row = qkv_row + Q + KV;
                } else {
                    k_row = k_buf.data() + row_idx * KV;
                    v_row = v_buf.data() + row_idx * KV;
                }
                ops::apply_rope_inplace(q_row, cfg.num_attention_heads, cfg.head_dim, pos, cfg.rope_theta);
                ops::apply_rope_inplace(k_row, cfg.num_key_value_heads, cfg.head_dim, pos, cfg.rope_theta);
                kv_cache.write_kv(inp.seq_id, l, pos, k_row, v_row);
            }

            const auto& bt = kv_cache.block_table(inp.seq_id);
            backend_.paged_attention_causal(
                q_buf.data() + base * Q,
                kv_cache.k_pool_data(),
                kv_cache.v_pool_data(),
                bt.blocks.data(),
                attn_out.data() + base * Q,
                /*seq_q=*/len,
                /*context_len=*/inp.start_pos + len,
                /*num_layers=*/kv_cache.num_layers(),
                /*layer_idx=*/l,
                /*block_size=*/kv_cache.block_size(),
                /*num_q_heads=*/cfg.num_attention_heads,
                /*num_kv_heads=*/cfg.num_key_value_heads,
                /*head_dim=*/cfg.head_dim,
                /*query_pos_offset=*/inp.start_pos);
        }

        linear_batch(attn_out.data(), total_tokens, pl.o_w, {}, proj_out.data());
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];

        backend_.rms_norm(h.data(), pl.post_attn_norm.data(), norm_buf.data(), total_tokens, H, cfg.rms_norm_eps);
        if (fused_projections_) {
            linear_batch(norm_buf.data(), total_tokens, pl.gate_up_w, {}, gate_up_buf.data());
            for (int64_t t = 0; t < total_tokens; ++t) {
                const float* row = gate_up_buf.data() + t * (2 * I);
                ops::swiglu_inplace(row, row + I, gate_buf.data() + t * I, I);
            }
        } else {
            linear_batch(norm_buf.data(), total_tokens, pl.gate_w, {}, gate_buf.data());
            linear_batch(norm_buf.data(), total_tokens, pl.up_w, {}, up_buf.data());
            ops::swiglu_inplace(gate_buf.data(), up_buf.data(), gate_buf.data(), total_tokens * I);
        }
        linear_batch(gate_buf.data(), total_tokens, pl.down_w, {}, proj_out.data());
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];
    }

    // 3. Project final_norm + lm_head ONLY for sequences emitting next-token logits (batched!).
    std::vector<size_t> emit_seq_indices;
    emit_seq_indices.reserve(seqs.size());
    for (size_t s = 0; s < seqs.size(); ++s) {
        if (seqs[s].emit_last_logits) emit_seq_indices.push_back(s);
    }
    if (emit_seq_indices.empty()) return;

    const int64_t E = static_cast<int64_t>(emit_seq_indices.size());
    std::vector<float> emit_h(static_cast<size_t>(E * H));
    std::vector<float> emit_norm(static_cast<size_t>(E * H));
    for (int64_t e = 0; e < E; ++e) {
        const size_t s = emit_seq_indices[static_cast<size_t>(e)];
        const int64_t last_row = seq_offsets[s] + static_cast<int64_t>(seqs[s].tokens.size()) - 1;
        std::memcpy(emit_h.data() + e * H, h.data() + last_row * H, static_cast<size_t>(H) * sizeof(float));
    }
    backend_.rms_norm(emit_h.data(), final_norm_.data(), emit_norm.data(), E, H, cfg.rms_norm_eps);

    std::vector<float> flat_logits(static_cast<size_t>(E * cfg.vocab_size));
    linear_batch(emit_norm.data(), E, lm_head_, {}, flat_logits.data());

    for (int64_t e = 0; e < E; ++e) {
        const size_t s = emit_seq_indices[static_cast<size_t>(e)];
        logits_out[s].assign(flat_logits.begin() + e * cfg.vocab_size,
                             flat_logits.begin() + (e + 1) * cfg.vocab_size);
    }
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

}  // namespace infercore
