#include "test_harness.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"
#include "infercore/http_server.hpp"
#include "infercore/json_min.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/serving.hpp"
#include "infercore/speculative.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

namespace {

std::vector<float> make_random_vec(size_t n, uint64_t seed, float scale = 0.4f) {
    std::vector<float> v(n);
    uint64_t st = seed ? seed : 0xCAFE12345678ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        v[i] = (u * 2.0f - 1.0f) * scale;
    }
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(a[i] - b[i]));
    }
    return mx;
}

std::string http_exchange(uint16_t port, const std::string& raw_request) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("connect() failed");
    }
    size_t sent = 0;
    while (sent < raw_request.size()) {
        const ssize_t n = ::send(fd, raw_request.data() + sent, raw_request.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

std::string tokens_to_json_array(const std::vector<int32_t>& toks) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) oss << ",";
        oss << toks[i];
    }
    oss << "]";
    return oss.str();
}

std::string tokens_to_space_string(const std::vector<int32_t>& toks) {
    std::ostringstream oss;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) oss << " ";
        oss << toks[i];
    }
    return oss.str();
}

}  // namespace

// -----------------------------------------------------------------------------
// Extension #2: Batched Prefill GEMM Parity (F32, F16, INT8, INT4)
// -----------------------------------------------------------------------------
INFERCORE_TEST(batched_prefill_gemm_numerical_parity_all_precisions) {
    auto cpu = create_cpu_backend(4);

    // 1. Kernel-level batched GEMM vs row-by-row GEMV across aligned & unaligned shapes
    struct Shape { int64_t M, N, K; };
    for (const Shape s : {Shape{16, 128, 256}, Shape{13, 71, 96}, Shape{5, 64, 64}}) {
        auto A = make_random_vec(static_cast<size_t>(s.M * s.K), 1001 + static_cast<uint64_t>(s.M));
        auto W = make_random_vec(static_cast<size_t>(s.N * s.K), 2002 + static_cast<uint64_t>(s.N), 0.15f);
        OwnedTensor wt = OwnedTensor::from_f32(W, {s.N, s.K});

        // F32 batched GEMM vs scalar reference
        std::vector<float> c_f32(static_cast<size_t>(s.M * s.N), 0.0f);
        std::vector<float> c_ref(static_cast<size_t>(s.M * s.N), 0.0f);
        cpu->gemm_f32(A.data(), W.data(), c_f32.data(), s.M, s.N, s.K);
        for (int64_t r = 0; r < s.M; ++r) {
            for (int64_t c = 0; c < s.N; ++c) {
                float acc = 0.0f;
                for (int64_t j = 0; j < s.K; ++j) acc += A[static_cast<size_t>(r * s.K + j)] * W[static_cast<size_t>(c * s.K + j)];
                c_ref[static_cast<size_t>(r * s.N + c)] = acc;
            }
        }
        EXPECT_TRUE(max_abs_diff(c_f32, c_ref) < 1e-4f);

        // F16 batched GEMM vs gemv_f16
        MatrixF16 wf16 = convert_to_f16_matrix(wt.view());
        std::vector<float> c_f16(static_cast<size_t>(s.M * s.N), 0.0f);
        std::vector<float> c_f16_ref(static_cast<size_t>(s.M * s.N), 0.0f);
        cpu->gemm_f16(A.data(), wf16, c_f16.data(), s.M);
        for (int64_t r = 0; r < s.M; ++r) {
            cpu->gemv_f16(A.data() + r * s.K, wf16, c_f16_ref.data() + r * s.N);
        }
        EXPECT_TRUE(max_abs_diff(c_f16, c_f16_ref) < 1e-4f);

        // INT8 batched GEMM vs gemv_i8
        QuantizedMatrixI8 wi8 = quantize_matrix_i8(wt.view(), 32);
        std::vector<float> c_i8(static_cast<size_t>(s.M * s.N), 0.0f);
        std::vector<float> c_i8_ref(static_cast<size_t>(s.M * s.N), 0.0f);
        cpu->gemm_i8(A.data(), wi8, c_i8.data(), s.M);
        for (int64_t r = 0; r < s.M; ++r) {
            cpu->gemv_i8(A.data() + r * s.K, wi8, c_i8_ref.data() + r * s.N);
        }
        EXPECT_TRUE(max_abs_diff(c_i8, c_i8_ref) < 1e-4f);

        // INT4 batched GEMM vs gemv_i4
        QuantizedMatrixI4 wi4 = quantize_matrix_i4(wt.view(), 32);
        std::vector<float> c_i4(static_cast<size_t>(s.M * s.N), 0.0f);
        std::vector<float> c_i4_ref(static_cast<size_t>(s.M * s.N), 0.0f);
        cpu->gemm_i4(A.data(), wi4, c_i4.data(), s.M);
        for (int64_t r = 0; r < s.M; ++r) {
            cpu->gemv_i4(A.data() + r * s.K, wi4, c_i4_ref.data() + r * s.N);
        }
        EXPECT_TRUE(max_abs_diff(c_i4, c_i4_ref) < 1e-4f);
    }

    // 2. End-to-end AcceleratedEngine::forward_prefill (batched) vs token-by-token forward_token
    const ModelConfig cfg = ModelConfig::tiny_test();
    const TransformerModel m = TransformerModel::create_synthetic(cfg, /*seed=*/777, DType::F32);
    const std::vector<int32_t> prompt = {1, 14, 29, 77, 8, 53, 102, 41, 19, 64, 33};

    for (WeightPrecision prec : {WeightPrecision::F32_AMX, WeightPrecision::F16,
                                 WeightPrecision::I8_G32, WeightPrecision::I4_G32}) {
        AcceleratedEngine eng(m, *cpu, prec, /*enable_fused_projections=*/true);
        ContiguousKVCache kv_batch(cfg, 64);
        ContiguousKVCache kv_seq(cfg, 64);

        std::vector<float> logits_batch;
        eng.forward_prefill(prompt, 0, kv_batch, logits_batch);

        std::vector<float> logits_seq;
        for (size_t t = 0; t < prompt.size(); ++t) {
            eng.forward_token(prompt[t], static_cast<int64_t>(t), kv_seq, logits_seq);
        }
        const float diff = max_abs_diff(logits_batch, logits_seq);
        EXPECT_TRUE(diff < 1e-4f);
        EXPECT_EQ(Sampler::argmax(logits_batch), Sampler::argmax(logits_seq));
    }
}

// -----------------------------------------------------------------------------
// Extension #4a: Fused QKV + Gate/Up Projection Exact Parity
// -----------------------------------------------------------------------------
INFERCORE_TEST(fused_qkv_and_gate_up_exact_numerical_parity) {
    auto cpu = create_cpu_backend(4);
    const std::vector<int32_t> prompt = {2, 11, 45, 89, 23, 61, 17};

    for (bool has_qkv_bias : {true, false}) {
        ModelConfig cfg = ModelConfig::tiny_test();
        cfg.has_qkv_bias = has_qkv_bias;
        const TransformerModel m = TransformerModel::create_synthetic(cfg, has_qkv_bias ? 1234 : 5678, DType::F32);

        for (WeightPrecision prec : {WeightPrecision::F32_AMX, WeightPrecision::F16,
                                     WeightPrecision::I8_G32, WeightPrecision::I4_G32}) {
            AcceleratedEngine eng_unfused(m, *cpu, prec, /*enable_fused_projections=*/false);
            AcceleratedEngine eng_fused(m, *cpu, prec, /*enable_fused_projections=*/true);

            EXPECT_TRUE(!eng_unfused.fused_projections_enabled());
            EXPECT_TRUE(eng_fused.fused_projections_enabled());
            // Fused packing stores the exact same number of weight bytes with zero duplication!
            EXPECT_EQ(eng_fused.packed_weight_bytes(), eng_unfused.packed_weight_bytes());

            ContiguousKVCache kv_u(cfg, 64), kv_f(cfg, 64);
            std::vector<float> lu, lf;
            eng_unfused.forward_prefill(prompt, 0, kv_u, lu);
            eng_fused.forward_prefill(prompt, 0, kv_f, lf);
            EXPECT_TRUE(max_abs_diff(lu, lf) < 1e-5f);

            const int32_t tok0 = Sampler::argmax(lu);
            EXPECT_EQ(Sampler::argmax(lf), tok0);

            eng_unfused.forward_token(tok0, static_cast<int64_t>(prompt.size()), kv_u, lu);
            eng_fused.forward_token(tok0, static_cast<int64_t>(prompt.size()), kv_f, lf);
            EXPECT_TRUE(max_abs_diff(lu, lf) < 1e-5f);

            SamplingParams greedy;
            greedy.temperature = 0.0f;
            auto gu = eng_unfused.generate(prompt, 8, greedy);
            auto gf = eng_fused.generate(prompt, 8, greedy);
            EXPECT_TRUE(gu.tokens == gf.tokens);
        }
    }
}

// -----------------------------------------------------------------------------
// Extension #3a: Paged Causal GQA Attention + Mixed Continuous Batch Parity
// -----------------------------------------------------------------------------
INFERCORE_TEST(paged_attention_causal_and_mixed_batch_parity_with_radix_reuse) {
    auto cpu = create_cpu_backend(4);
    const ModelConfig cfg = ModelConfig::tiny_test();

    // 1. Kernel parity: paged_attention_causal over shuffled physical blocks vs naive reference
    {
        PagedKVCache kv(cfg, /*num_blocks=*/32, /*block_size=*/16);
        const int64_t seq_kv = 67;
        const int64_t hq = cfg.num_attention_heads;
        const int64_t hkv = cfg.num_key_value_heads;
        const int64_t d = cfg.head_dim;
        const int64_t kv_dim = cfg.kv_dim();

        // Allocate dummy blocks first so target sequence receives non-contiguous physical pages!
        kv.create_sequence(99);
        EXPECT_TRUE(kv.append_slots(99, 16));
        kv.create_sequence(1);
        EXPECT_TRUE(kv.append_slots(1, 32));
        kv.create_sequence(98);
        EXPECT_TRUE(kv.append_slots(98, 32));
        EXPECT_TRUE(kv.append_slots(1, seq_kv - 32));

        auto K = make_random_vec(static_cast<size_t>(seq_kv * kv_dim), 4101, 0.3f);
        auto V = make_random_vec(static_cast<size_t>(seq_kv * kv_dim), 4202, 0.3f);
        const int64_t layer_idx = 1;
        for (int64_t p = 0; p < seq_kv; ++p) {
            kv.write_kv(1, layer_idx, p, K.data() + p * kv_dim, V.data() + p * kv_dim);
        }

        const auto& bt = kv.block_table(1);
        struct AttnCase { int64_t seq_q; int64_t offset; };
        for (AttnCase ac : {AttnCase{1, seq_kv - 1}, AttnCase{seq_kv, 0}, AttnCase{19, 48}}) {
            auto Q = make_random_vec(static_cast<size_t>(ac.seq_q * hq * d), 4300 + static_cast<uint64_t>(ac.seq_q), 0.3f);
            std::vector<float> o_paged(Q.size(), 0.0f);
            std::vector<float> o_ref(Q.size(), 0.0f);

            cpu->paged_attention_causal(
                Q.data(), kv.k_pool_data(), kv.v_pool_data(), bt.blocks.data(),
                o_paged.data(), ac.seq_q, seq_kv, kv.num_layers(), layer_idx,
                kv.block_size(), hq, hkv, d, ac.offset);
            naive_attention_causal_ref(
                Q.data(), K.data(), V.data(), o_ref.data(),
                ac.seq_q, seq_kv, hq, hkv, d, ac.offset);
            EXPECT_TRUE(max_abs_diff(o_paged, o_ref) < 1e-4f);
        }
    }

    // 2. Mixed batch parity (decode + chunked prefill + Radix zero-copy prefix reuse) vs ContiguousKVCache
    {
        const TransformerModel m = TransformerModel::create_synthetic(cfg, /*seed=*/9001, DType::F32);
        AcceleratedEngine eng(m, *cpu, WeightPrecision::F32_AMX, true);

        PagedKVCache kv(cfg, /*num_blocks=*/64, /*block_size=*/16);
        RadixPrefixCache radix(kv);

        // Shared 32-token system prompt (2 full physical blocks)
        std::vector<int32_t> sys_prefix(32);
        for (size_t i = 0; i < 32; ++i) sys_prefix[i] = static_cast<int32_t>((i * 7 + 3) % cfg.vocab_size);

        std::vector<int32_t> p1 = sys_prefix;
        p1.insert(p1.end(), {10, 20, 30, 40});  // len 36
        std::vector<int32_t> p2 = sys_prefix;
        p2.insert(p2.end(), {55, 66, 77, 88, 99});  // len 37 (reuses 32-tok Radix prefix!)
        std::vector<int32_t> p3 = {5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175};

        // Ground-truth contiguous reference logits for p1(+1 decode), p2, p3
        ContiguousKVCache ref_kv1(cfg, 64), ref_kv2(cfg, 64), ref_kv3(cfg, 64);
        std::vector<float> ref_l1_pref, ref_l1_dec, ref_l2, ref_l3;
        eng.forward_prefill(p1, 0, ref_kv1, ref_l1_pref);
        const int32_t p1_tok0 = Sampler::argmax(ref_l1_pref);
        eng.forward_token(p1_tok0, static_cast<int64_t>(p1.size()), ref_kv1, ref_l1_dec);
        eng.forward_prefill(p2, 0, ref_kv2, ref_l2);
        eng.forward_prefill(p3, 0, ref_kv3, ref_l3);

        // Prefill seq 1 on PagedKVCache, then insert its prefix into RadixPrefixCache
        kv.create_sequence(1);
        EXPECT_TRUE(kv.append_slots(1, static_cast<int64_t>(p1.size())));
        std::vector<std::vector<float>> out_step0;
        std::vector<PagedSeqInput> step0 = {{1, p1, 0, true}};
        eng.forward_mixed_batch_paged(step0, kv, out_step0);
        EXPECT_TRUE(max_abs_diff(out_step0[0], ref_l1_pref) < 1e-4f);
        EXPECT_EQ(radix.insert_prefix(p1, kv.block_table(1).blocks), 2u);

        // Now run ONE mixed Sarathi step containing:
        //   - seq 1: single-token decode at pos 36
        //   - seq 2: Radix zero-copy prefix hit (32 toks skipped!) + 5-token uncached suffix prefill
        //   - seq 3: chunk 1 (10 toks) of chunked prefill (followed by chunk 2 of 8 toks)
        EXPECT_TRUE(kv.append_slots(1, 1));
        auto hit = radix.match_prefix(p2, /*pin=*/true);
        EXPECT_EQ(hit.matched_tokens, 32u);
        kv.create_sequence_with_prefix(2, hit.matched_blocks, 32);
        EXPECT_TRUE(kv.append_slots(2, static_cast<int64_t>(p2.size() - 32)));
        kv.create_sequence(3);
        EXPECT_TRUE(kv.append_slots(3, 10));

        std::vector<PagedSeqInput> mixed = {
            {1, {p1_tok0}, static_cast<int64_t>(p1.size()), true},
            {2, std::vector<int32_t>(p2.begin() + 32, p2.end()), 32, true},
            {3, std::vector<int32_t>(p3.begin(), p3.begin() + 10), 0, false},
        };
        std::vector<std::vector<float>> out_mixed;
        eng.forward_mixed_batch_paged(mixed, kv, out_mixed);

        EXPECT_TRUE(max_abs_diff(out_mixed[0], ref_l1_dec) < 1e-4f);
        EXPECT_TRUE(max_abs_diff(out_mixed[1], ref_l2) < 1e-4f);
        EXPECT_TRUE(out_mixed[2].empty());  // non-final prefill chunk skipped lm_head!

        // Finish seq 3 chunk 2 (positions 10..17)
        EXPECT_TRUE(kv.append_slots(3, static_cast<int64_t>(p3.size() - 10)));
        std::vector<PagedSeqInput> chunk2 = {
            {3, std::vector<int32_t>(p3.begin() + 10, p3.end()), 10, true},
        };
        std::vector<std::vector<float>> out_c2;
        eng.forward_mixed_batch_paged(chunk2, kv, out_c2);
        EXPECT_TRUE(max_abs_diff(out_c2[0], ref_l3) < 1e-4f);

        radix.unpin(hit.pinned_handle);
        kv.free_sequence(1);
        kv.free_sequence(2);
        kv.free_sequence(3);
        radix.clear();
        EXPECT_EQ(kv.free_block_count(), kv.num_blocks());
    }
}

// -----------------------------------------------------------------------------
// Extension #3b: Live Concurrent Multi-User Continuous Serving over HTTP
//                (Sarathi + PagedKVCache + RadixPrefixCache — ASan & TSan Clean!)
// -----------------------------------------------------------------------------
INFERCORE_TEST(live_concurrent_continuous_serving_http_and_radix_reuse) {
    auto cpu = create_cpu_backend(2);
    const ModelConfig cfg = ModelConfig::tiny_test();
    const TransformerModel m = TransformerModel::create_synthetic(cfg, /*seed=*/2026, DType::F32);
    AcceleratedEngine eng(m, *cpu, WeightPrecision::F16, /*enable_fused_projections=*/true);

    PerfettoTracer tracer(512);
    ServingConfig scfg;
    scfg.model_name = "tiny-qwen-test";
    scfg.backend_name = std::string(cpu->name());
    scfg.kv_num_blocks = 128;
    scfg.kv_block_size = 16;
    scfg.scheduler.max_num_batched_tokens = 64;
    scfg.scheduler.max_running_sequences = 16;
    scfg.scheduler.enable_chunked_prefill = true;
    scfg.scheduler.enable_prefix_cache = true;

    ContinuousServingRuntime runtime(eng, scfg, &tracer);
    runtime.start();

    InferzHttpServer server(
        [&]() { return runtime.snapshot(); },
        [&](const CompletionRequest& req) { return runtime.handle_completion(req); },
        &tracer,
        /*num_workers=*/8);
    server.start("127.0.0.1", /*port=*/0);
    const uint16_t port = server.bound_port();
    EXPECT_TRUE(port > 0);

    // Build shared 32-token system prompt (2 full physical KV blocks)
    std::vector<int32_t> sys_prompt(32);
    for (size_t i = 0; i < 32; ++i) sys_prompt[i] = static_cast<int32_t>((i * 5 + 1) % cfg.vocab_size);

    auto send_completion = [port](const std::vector<int32_t>& prompt_toks, int32_t max_toks) -> std::string {
        const std::string body = "{\"model\":\"tiny-qwen-test\",\"prompt_tokens\":" +
                                 tokens_to_json_array(prompt_toks) +
                                 ",\"max_tokens\":" + std::to_string(max_toks) +
                                 ",\"temperature\":0.0}";
        const std::string req =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        const std::string resp = http_exchange(port, req);
        const size_t pos = resp.find("\r\n\r\n");
        if (pos == std::string::npos || resp.find("200 OK") == std::string::npos) {
            throw std::runtime_error("HTTP /v1/completions failed: " + resp);
        }
        const JsonValue j = parse_json(resp.substr(pos + 4));
        return j.at("choices").as_array()[0].at("text").as_string();
    };

    // Warmup request populates the 32-token shared prefix into RadixPrefixCache
    std::vector<int32_t> warm_prompt = sys_prompt;
    warm_prompt.push_back(7);
    warm_prompt.push_back(8);
    const std::string warm_text = send_completion(warm_prompt, 4);
    EXPECT_TRUE(!warm_text.empty());

    // Prepare 8 distinct concurrent user prompts sharing the 32-token prefix
    constexpr int kNumUsers = 8;
    constexpr int32_t kGenTokens = 5;
    std::vector<std::vector<int32_t>> user_prompts(kNumUsers);
    std::vector<std::string> expected_outputs(kNumUsers);
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    for (int u = 0; u < kNumUsers; ++u) {
        user_prompts[static_cast<size_t>(u)] = sys_prompt;
        for (int k = 0; k < 4 + (u % 3); ++k) {
            user_prompts[static_cast<size_t>(u)].push_back(
                static_cast<int32_t>((100 + u * 17 + k * 3) % cfg.vocab_size));
        }
        // Compute exact sequential greedy ground truth (matching scheduler's exact max_new_tokens)
        ContiguousKVCache ref_kv(cfg, 64);
        std::vector<float> logits;
        eng.forward_prefill(user_prompts[static_cast<size_t>(u)], 0, ref_kv, logits);
        std::vector<int32_t> ref_toks;
        int32_t cur = Sampler::argmax(logits);
        ref_toks.push_back(cur);
        for (int32_t step = 1; step < kGenTokens; ++step) {
            eng.forward_token(cur, static_cast<int64_t>(user_prompts[static_cast<size_t>(u)].size()) + step - 1,
                              ref_kv, logits);
            cur = Sampler::argmax(logits);
            ref_toks.push_back(cur);
        }
        expected_outputs[static_cast<size_t>(u)] = tokens_to_space_string(ref_toks);
    }

    // Fire all 8 HTTP requests concurrently!
    std::vector<std::string> actual_outputs(kNumUsers);
    std::vector<std::thread> clients;
    clients.reserve(kNumUsers);
    for (int u = 0; u < kNumUsers; ++u) {
        clients.emplace_back([&, u]() {
            actual_outputs[static_cast<size_t>(u)] =
                send_completion(user_prompts[static_cast<size_t>(u)], kGenTokens);
        });
    }
    for (auto& th : clients) th.join();

    // Every single concurrent user MUST match sequential ground-truth greedy output token-for-token!
    for (int u = 0; u < kNumUsers; ++u) {
        EXPECT_EQ(actual_outputs[static_cast<size_t>(u)], expected_outputs[static_cast<size_t>(u)]);
    }

    // Check /inferz.json telemetry confirms completion count, Radix prefix hits, and zero KV leaks
    const std::string jresp = http_exchange(port, "GET /inferz.json HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const size_t body_pos = jresp.find("\r\n\r\n");
    EXPECT_TRUE(body_pos != std::string::npos);
    const JsonValue snap = parse_json(jresp.substr(body_pos + 4));
    EXPECT_EQ(snap.at("scheduler").at("completed").as_int(), kNumUsers + 1);
    EXPECT_TRUE(snap.at("radix_cache").at("saved_prefill_tokens").as_int() >= kNumUsers * 32);
    EXPECT_EQ(snap.at("kv_cache").at("used_blocks").as_int(),
              snap.at("radix_cache").at("cached_blocks").as_int());

    std::cout << "  Concurrent HTTP serving: " << (kNumUsers + 1)
              << " reqs exact match, radix_saved_tokens="
              << snap.at("radix_cache").at("saved_prefill_tokens").as_int()
              << ", multi_seq_steps=" << runtime.multi_seq_batched_steps() << "\n";

    server.stop();
    runtime.stop();
}

// -----------------------------------------------------------------------------
// Extension #4b: Speculative Decoding Exact Greedy & Stochastic Parity
// -----------------------------------------------------------------------------
INFERCORE_TEST(speculative_decoding_exact_greedy_and_stochastic_distribution_parity) {
    auto cpu = create_cpu_backend(4);

    // Build target model (4 layers) and smaller draft model (1 layer, same vocab)
    ModelConfig target_cfg = ModelConfig::tiny_test();
    target_cfg.num_hidden_layers = 4;
    ModelConfig draft_cfg = target_cfg;
    draft_cfg.num_hidden_layers = 1;
    draft_cfg.intermediate_size = 64;

    const TransformerModel target_model = TransformerModel::create_synthetic(target_cfg, /*seed=*/3001, DType::F32);
    const TransformerModel draft_model = TransformerModel::create_synthetic(draft_cfg, /*seed=*/3002, DType::F32);

    AcceleratedEngine target_eng(target_model, *cpu, WeightPrecision::F32_AMX, true);
    AcceleratedEngine draft_small_eng(draft_model, *cpu, WeightPrecision::F32_AMX, true);
    AcceleratedEngine draft_i4_eng(target_model, *cpu, WeightPrecision::I4_G32, true);

    const std::vector<int32_t> prompt = {1, 13, 42, 71, 9, 25};
    SamplingParams greedy;
    greedy.temperature = 0.0f;

    const GenerationResult baseline = target_eng.generate(prompt, 20, greedy);
    EXPECT_EQ(baseline.tokens.size(), 20u);

    // 1. Self-draft greedy: 100% acceptance + exact token-for-token parity + ~5x fewer target passes!
    {
        SpeculativeDecoder spec(target_eng, target_eng, SpeculativeConfig{/*draft_k=*/4});
        const SpeculativeResult sr = spec.generate(prompt, 20, greedy);
        EXPECT_TRUE(sr.tokens == baseline.tokens);
        EXPECT_NEAR(sr.acceptance_rate, 1.0, 1e-9);
        EXPECT_TRUE(sr.target_forward_passes <= 5u);
    }

    // 2. Quantized INT4 draft -> FP32 target: exact greedy parity regardless of quantization divergence!
    {
        SpeculativeDecoder spec(target_eng, draft_i4_eng, SpeculativeConfig{/*draft_k=*/4});
        const SpeculativeResult sr = spec.generate(prompt, 20, greedy);
        EXPECT_TRUE(sr.tokens == baseline.tokens);
        EXPECT_TRUE(sr.total_draft_tokens > 0u);
    }

    // 3. Independent smaller 1-layer draft -> 4-layer target (triggers rejections & rollbacks!):
    //    MUST still match target-only greedy tokens 100% identically across different draft_k values!
    for (int32_t k : {1, 3, 5}) {
        SpeculativeDecoder spec(target_eng, draft_small_eng, SpeculativeConfig{k});
        const SpeculativeResult sr = spec.generate(prompt, 20, greedy);
        EXPECT_TRUE(sr.tokens == baseline.tokens);
    }

    // Edge case: max_new_tokens = 1
    {
        SpeculativeDecoder spec(target_eng, draft_small_eng, SpeculativeConfig{4});
        const SpeculativeResult sr = spec.generate(prompt, 1, greedy);
        EXPECT_EQ(sr.tokens.size(), 1u);
        EXPECT_EQ(sr.tokens[0], baseline.tokens[0]);
    }

    // 4. Stochastic Leviathan et al. rejection sampling statistical distribution verification!
    //    Tiny 8-token vocab: verify empirical distribution at step 1 matches exact target p(x)!
    {
        ModelConfig small_v = ModelConfig::tiny_test();
        small_v.vocab_size = 8;
        small_v.num_hidden_layers = 2;
        small_v.eos_token_id = 999;  // Disable EOS so all trials produce full 2 tokens

        const TransformerModel tm = TransformerModel::create_synthetic(small_v, /*seed=*/8001, DType::F32);
        const TransformerModel dm = TransformerModel::create_synthetic(small_v, /*seed=*/8002, DType::F32);
        AcceleratedEngine t_eng(tm, *cpu, WeightPrecision::F32_AMX, true);
        AcceleratedEngine d_eng(dm, *cpu, WeightPrecision::F32_AMX, true);

        const std::vector<int32_t> p_small = {0, 3, 5, 2};
        SamplingParams stoch;
        stoch.temperature = 0.8f;

        // Exact conditional distribution at position 1 given the greedy-fixed token 0?
        // Better: compute exact marginal distribution of token 1 = sum_{t0} P_target(t0) * P_target(t1 | t0)!
        ContiguousKVCache kv0(small_v, 16);
        std::vector<float> logits0;
        t_eng.forward_prefill(p_small, 0, kv0, logits0);
        const std::vector<float> p_t0 = logits_to_probs(logits0, stoch);

        std::vector<double> exact_marginal_t1(8, 0.0);
        for (int32_t t0 = 0; t0 < 8; ++t0) {
            ContiguousKVCache kv1(small_v, 16);
            std::vector<float> ltmp;
            t_eng.forward_prefill(p_small, 0, kv1, ltmp);
            t_eng.forward_token(t0, static_cast<int64_t>(p_small.size()), kv1, ltmp);
            const std::vector<float> p_t1_given_t0 = logits_to_probs(ltmp, stoch);
            for (int32_t t1 = 0; t1 < 8; ++t1) {
                exact_marginal_t1[static_cast<size_t>(t1)] +=
                    static_cast<double>(p_t0[static_cast<size_t>(t0)]) *
                    static_cast<double>(p_t1_given_t0[static_cast<size_t>(t1)]);
            }
        }

        // Run 600 independent speculative decoding trials with distinct seeds
        constexpr int kTrials = 600;
        std::vector<int> counts(8, 0);
        SpeculativeDecoder spec(t_eng, d_eng, SpeculativeConfig{/*draft_k=*/2});
        for (int tr = 0; tr < kTrials; ++tr) {
            SamplingParams sp = stoch;
            sp.seed = static_cast<uint64_t>(tr + 1) * 2654435761ULL;
            const SpeculativeResult sr = spec.generate(p_small, 2, sp);
            EXPECT_EQ(sr.tokens.size(), 2u);
            counts[static_cast<size_t>(sr.tokens[1])]++;
        }

        double max_bin_err = 0.0;
        for (int v = 0; v < 8; ++v) {
            const double emp = static_cast<double>(counts[static_cast<size_t>(v)]) / kTrials;
            max_bin_err = std::max(max_bin_err, std::abs(emp - exact_marginal_t1[static_cast<size_t>(v)]));
        }
        std::cout << "  Leviathan stochastic speculative distribution max_bin_err=" << max_bin_err
                  << " across " << kTrials << " trials\n";
        // For N=600, 4-sigma binomial margin for p<=0.25 is ~0.07; verify tight statistical agreement!
        EXPECT_TRUE(max_bin_err < 0.08);
    }
}

INFERCORE_TEST_MAIN()
