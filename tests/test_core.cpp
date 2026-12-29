#include "test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <vector>

#include "infercore/json_min.hpp"
#include "infercore/model_config.hpp"
#include "infercore/safetensors.hpp"
#include "infercore/tensor.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

INFERCORE_TEST(dtype_bf16_and_f16_conversions) {
    const std::vector<float> samples = {0.0f, -0.0f, 1.0f, -1.0f, 3.1415926f, -0.00390625f, 42.5f, 1e-4f};
    for (float v : samples) {
        const uint16_t bf = f32_to_bf16(v);
        const float bf_back = bf16_to_f32(bf);
        EXPECT_NEAR(bf_back, v, std::max(1e-5f, std::abs(v) * 1e-2f));

        const uint16_t f16 = f32_to_f16(v);
        const float f16_back = f16_to_f32(f16);
        EXPECT_NEAR(f16_back, v, std::max(1e-5f, std::abs(v) * 2e-3f));
    }

    // Special IEEE-754 cases
    EXPECT_TRUE(std::isinf(f16_to_f32(f32_to_f16(std::numeric_limits<float>::infinity()))));
    EXPECT_TRUE(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));
    EXPECT_TRUE(std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));
}

INFERCORE_TEST(safetensors_mmap_roundtrip) {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "infercore_test_roundtrip.safetensors";

    const std::vector<float> w_f32 = {1.0f, -2.5f, 3.25f, 4.5f, -0.125f, 6.0f};
    const std::vector<float> w_bf16 = {0.5f, -1.5f, 2.0f, 8.0f};
    const std::vector<float> w_f16 = {0.25f, -0.75f, 1.5f, 3.5f};

    OwnedTensor t_f32 = OwnedTensor::from_f32(w_f32, {2, 3});
    OwnedTensor t_bf16 = OwnedTensor::from_f32_as_bf16(w_bf16, {2, 2});
    OwnedTensor t_f16 = OwnedTensor::from_f32_as_f16(w_f16, {4});

    write_safetensors(
        tmp_path,
        {{"layer.weight_f32", t_f32.view()},
         {"layer.weight_bf16", t_bf16.view()},
         {"layer.weight_f16", t_f16.view()}},
        {{"format", "pt"}, {"engine", "infercore"}});

    SafetensorsFile sf = SafetensorsFile::open(tmp_path);
    EXPECT_TRUE(sf.is_open());
    EXPECT_EQ(sf.num_tensors(), 3u);
    EXPECT_EQ(sf.metadata().at("engine"), "infercore");

    TensorView v_f32 = sf.get_tensor("layer.weight_f32");
    EXPECT_EQ(v_f32.dtype(), DType::F32);
    EXPECT_EQ(v_f32.dim(0), 2);
    EXPECT_EQ(v_f32.dim(1), 3);
    auto out_f32 = v_f32.to_f32_vector();
    for (size_t i = 0; i < w_f32.size(); ++i) {
        EXPECT_NEAR(out_f32[i], w_f32[i], 1e-6f);
    }

    auto out_bf16 = sf.get_tensor("layer.weight_bf16").to_f32_vector();
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        EXPECT_NEAR(out_bf16[i], w_bf16[i], 1e-3f);
    }

    auto out_f16 = sf.get_tensor("layer.weight_f16").to_f32_vector();
    for (size_t i = 0; i < w_f16.size(); ++i) {
        EXPECT_NEAR(out_f16[i], w_f16[i], 1e-3f);
    }

    std::filesystem::remove(tmp_path);
}

INFERCORE_TEST(model_config_qwen2_5_1_5b_roofline_math) {
    const ModelConfig cfg = ModelConfig::qwen2_5_1_5b();
    EXPECT_EQ(cfg.gqa_group_size(), 6);
    EXPECT_EQ(cfg.kv_dim(), 256);

    // Qwen2.5-1.5B has ~1.5437B parameters (with tied embeddings).
    const uint64_t params = cfg.parameter_count();
    EXPECT_TRUE(params > 1'540'000'000ULL && params < 1'550'000'000ULL);

    // KV cache per token in FP16/BF16: 2 * 28 * 2 * 128 * 2 = 28,672 bytes = 28 KiB/token.
    EXPECT_EQ(cfg.kv_bytes_per_token(2), 28672u);

    // Batch=1 decode must be strictly memory-bandwidth bound on a 20 TFLOPS / 273 GB/s chip.
    const RooflineEstimate dec_b1 = estimate_decode_roofline(cfg, 1, 512, 20.0, 273.0, 2.0, 2);
    EXPECT_TRUE(dec_b1.is_memory_bandwidth_bound);
    EXPECT_TRUE(dec_b1.arithmetic_intensity < 2.0);  // ~1.0 FLOP/byte for FP16 batch=1 decode!

    // Prefill of 512 tokens pushes arithmetic intensity well above the ridge point (~73 FLOP/B).
    const RooflineEstimate pref_512 = estimate_prefill_roofline(cfg, 512, 20.0, 273.0, 2.0);
    EXPECT_TRUE(!pref_512.is_memory_bandwidth_bound);
    EXPECT_TRUE(pref_512.arithmetic_intensity > pref_512.ridge_point);
}

INFERCORE_TEST(ops_rmsnorm_rope_swiglu_gqa) {
    // RMSNorm: x = [3, 4], rms = sqrt((9+16)/2) = sqrt(12.5), weight = [1, 2]
    const float x[2] = {3.0f, 4.0f};
    const float w[2] = {1.0f, 2.0f};
    float y[2] = {0.0f, 0.0f};
    ops::rms_norm(x, w, y, 2, 1e-6f);
    const float inv_rms = 1.0f / std::sqrt(12.5f + 1e-6f);
    EXPECT_NEAR(y[0], 3.0f * inv_rms, 1e-5f);
    EXPECT_NEAR(y[1], 8.0f * inv_rms, 1e-5f);

    // RoPE norm preservation (orthogonal rotation preserves L2 norm of every head).
    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.5f, -3.0f};
    auto l2 = [](const std::vector<float>& v) {
        double s = 0.0;
        for (float f : v) s += static_cast<double>(f) * f;
        return std::sqrt(s);
    };
    const double norm_before = l2(q);
    ops::apply_rope_inplace(q.data(), /*num_heads=*/2, /*head_dim=*/4, /*position=*/17, 10000.0f);
    EXPECT_NEAR(l2(q), norm_before, 1e-5);

    // RoPE relative-position inner product invariance: <RoPE(q, p+d), RoPE(k, p)> == <RoPE(q, d), RoPE(k, 0)>
    std::vector<float> q1 = {0.5f, -1.2f, 0.8f, 0.3f};
    std::vector<float> k1 = {-0.4f, 0.7f, 1.1f, -0.2f};
    std::vector<float> q2 = q1;
    std::vector<float> k2 = k1;
    ops::apply_rope_inplace(q1.data(), 1, 4, 25, 10000.0f);
    ops::apply_rope_inplace(k1.data(), 1, 4, 10, 10000.0f);
    ops::apply_rope_inplace(q2.data(), 1, 4, 15, 10000.0f);
    ops::apply_rope_inplace(k2.data(), 1, 4, 0, 10000.0f);
    const float dot1 = std::inner_product(q1.begin(), q1.end(), k1.begin(), 0.0f);
    const float dot2 = std::inner_product(q2.begin(), q2.end(), k2.begin(), 0.0f);
    EXPECT_NEAR(dot1, dot2, 1e-5f);

    // SwiGLU: silu(0) * 5 = 0, silu(2) * 3
    const float gate[2] = {0.0f, 2.0f};
    const float up[2] = {5.0f, 3.0f};
    float sw_out[2] = {0.0f, 0.0f};
    ops::swiglu_inplace(gate, up, sw_out, 2);
    EXPECT_NEAR(sw_out[0], 0.0f, 1e-6f);
    EXPECT_NEAR(sw_out[1], (2.0f / (1.0f + std::exp(-2.0f))) * 3.0f, 1e-6f);

    // GQA single-step: 2 query heads sharing 1 KV head; identical K vectors -> uniform average of V.
    const float q_gqa[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float k_gqa[4] = {1.0f, 1.0f, 1.0f, 1.0f};  // seq_len=2, kv_heads=1, head_dim=2
    const float v_gqa[4] = {2.0f, 4.0f, 6.0f, 8.0f};
    float o_gqa[4] = {};
    ops::gqa_attention_single_step(q_gqa, k_gqa, v_gqa, 2, 2, 1, 2, o_gqa);
    EXPECT_NEAR(o_gqa[0], 4.0f, 1e-5f);
    EXPECT_NEAR(o_gqa[1], 6.0f, 1e-5f);
    EXPECT_NEAR(o_gqa[2], 4.0f, 1e-5f);
    EXPECT_NEAR(o_gqa[3], 6.0f, 1e-5f);
}

INFERCORE_TEST(synthetic_transformer_forward_and_bf16_consistency) {
    const ModelConfig cfg = ModelConfig::tiny_test();
    const TransformerModel m_f32 = TransformerModel::create_synthetic(cfg, 42, DType::F32);
    const TransformerModel m_bf16 = TransformerModel::create_synthetic(cfg, 42, DType::BF16);

    const std::vector<int32_t> prompt = {1, 17, 42, 99, 5};
    ContiguousKVCache kv_prefill(cfg, 64);
    ContiguousKVCache kv_step(cfg, 64);

    std::vector<float> logits_prefill;
    m_f32.forward_prefill(prompt, 0, kv_prefill, logits_prefill);

    std::vector<float> logits_step;
    for (size_t i = 0; i < prompt.size(); ++i) {
        m_f32.forward_token(prompt[i], static_cast<int64_t>(i), kv_step, logits_step);
    }

    EXPECT_EQ(logits_prefill.size(), static_cast<size_t>(cfg.vocab_size));
    for (size_t i = 0; i < logits_prefill.size(); ++i) {
        EXPECT_NEAR(logits_prefill[i], logits_step[i], 1e-6f);
    }

    // BF16 weights should match FP32 closely and preserve top-1 prediction on well-conditioned synthetic model.
    ContiguousKVCache kv_bf16(cfg, 64);
    std::vector<float> logits_bf16;
    m_bf16.forward_prefill(prompt, 0, kv_bf16, logits_bf16);
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_prefill.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(logits_prefill[i] - logits_bf16[i]));
    }
    EXPECT_TRUE(max_diff < 5e-2f);

    // Deterministic greedy generation reproducibility
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    auto gen1 = m_f32.generate(prompt, 6, greedy);
    auto gen2 = m_f32.generate(prompt, 6, greedy);
    EXPECT_EQ(gen1.size(), 6u);
    EXPECT_TRUE(gen1 == gen2);

    // Top-p / Top-k sampling stays in valid vocab range
    SamplingParams stochastic;
    stochastic.temperature = 0.8f;
    stochastic.top_p = 0.9f;
    stochastic.top_k = 16;
    stochastic.seed = 999;
    auto gen_s = m_f32.generate(prompt, 6, stochastic);
    EXPECT_EQ(gen_s.size(), 6u);
    for (int32_t tok : gen_s) {
        EXPECT_TRUE(tok >= 0 && tok < cfg.vocab_size);
    }
}

INFERCORE_TEST(overflow_scalar_tensor_and_json_hardening_regressions) {
    // 1. dtype_nbytes overflow throws std::overflow_error instead of wrapping silently.
    bool threw_nbytes = false;
    try {
        (void)dtype_nbytes(DType::F32, std::numeric_limits<size_t>::max() / 2);
    } catch (const std::overflow_error&) {
        threw_nbytes = true;
    }
    EXPECT_TRUE(threw_nbytes);

    // 2. 0-D scalar tensor (`shape: []`) has numel() == 1 and roundtrips cleanly via mmap safetensors!
    const float scalar_val = 3.5f;
    OwnedTensor scalar_t = OwnedTensor::from_f32(std::span<const float>(&scalar_val, 1), {});
    EXPECT_EQ(scalar_t.numel(), 1u);
    EXPECT_EQ(scalar_t.nbytes(), 4u);
    const std::filesystem::path tmp_scalar =
        std::filesystem::temp_directory_path() / "infercore_test_scalar.safetensors";
    write_safetensors(tmp_scalar, {{"scalar_bias", scalar_t.view()}});
    {
        SafetensorsFile sf = SafetensorsFile::open(tmp_scalar);
        TensorView v = sf.get_tensor("scalar_bias");
        EXPECT_EQ(v.rank(), 0u);
        EXPECT_EQ(v.numel(), 1u);
        EXPECT_NEAR(v.to_f32_vector()[0], 3.5f, 1e-6f);
    }
    std::filesystem::remove(tmp_scalar);

    // 3. JsonValue::as_int() rejects out-of-range and non-integral doubles cleanly.
    const JsonValue big_d = parse_json("1e30");
    bool threw_big = false;
    try {
        (void)big_d.as_int();
    } catch (const std::overflow_error&) {
        threw_big = true;
    }
    EXPECT_TRUE(threw_big);

    const JsonValue frac_d = parse_json("3.25");
    bool threw_frac = false;
    try {
        (void)frac_d.as_int();
    } catch (const std::overflow_error&) {
        threw_frac = true;
    }
    EXPECT_TRUE(threw_frac);

    // 4. Deep JSON nesting (> 128) throws cleanly without stack overflow.
    std::string deep(200, '[');
    deep.append(200, ']');
    bool threw_depth = false;
    try {
        (void)parse_json(deep);
    } catch (const std::runtime_error&) {
        threw_depth = true;
    }
    EXPECT_TRUE(threw_depth);
}

INFERCORE_TEST(sharded_safetensors_index_json_roundtrip_and_safety) {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "infercore_test_sharded_model";
    std::filesystem::create_directories(dir);

    const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> b = {-5.0f, 6.5f};
    OwnedTensor ta = OwnedTensor::from_f32(a, {2, 2});
    OwnedTensor tb = OwnedTensor::from_f32_as_bf16(b, {2});

    write_safetensors(dir / "model-00001-of-00002.safetensors", {{"w.a", ta.view()}});
    write_safetensors(dir / "model-00002-of-00002.safetensors", {{"w.b", tb.view()}});

    {
        std::ofstream idx(dir / "model.safetensors.index.json", std::ios::trunc);
        idx << "{\"metadata\":{\"total_size\":20},\"weight_map\":{"
            << "\"w.a\":\"model-00001-of-00002.safetensors\","
            << "\"w.b\":\"model-00002-of-00002.safetensors\"}}";
    }

    ShardedSafetensors ss = ShardedSafetensors::open_directory(dir);
    EXPECT_EQ(ss.num_shards(), 2u);
    EXPECT_EQ(ss.num_tensors(), 2u);
    EXPECT_TRUE(ss.has_tensor("w.a"));
    EXPECT_TRUE(ss.has_tensor("w.b"));
    EXPECT_NEAR(ss.get_tensor("w.a").to_f32_vector()[3], 4.0f, 1e-6f);
    EXPECT_NEAR(ss.get_tensor("w.b").to_f32_vector()[1], 6.5f, 1e-2f);

    // Path traversal rejection in shard index
    {
        std::ofstream idx(dir / "model.safetensors.index.json", std::ios::trunc);
        idx << "{\"weight_map\":{\"evil\":\"../escape.safetensors\"}}";
    }
    bool threw_traversal = false;
    try {
        (void)ShardedSafetensors::open_directory(dir);
    } catch (const std::runtime_error&) {
        threw_traversal = true;
    }
    EXPECT_TRUE(threw_traversal);
    std::filesystem::remove_all(dir);
}

INFERCORE_TEST_MAIN()
