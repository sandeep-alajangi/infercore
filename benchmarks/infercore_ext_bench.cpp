#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"
#include "infercore/http_server.hpp"
#include "infercore/json_min.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/model_config.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/scheduler.hpp"
#include "infercore/serving.hpp"
#include "infercore/speculative.hpp"
#include "infercore/telemetry.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

namespace {

std::vector<float> make_rand(size_t n, uint64_t seed, float scale = 0.25f) {
    std::vector<float> v(n);
    uint64_t s = seed ? seed : 0x55AA55AA12345678ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        v[i] = (u * 2.0f - 1.0f) * scale;
    }
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(a[i] - b[i]));
    return mx;
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

ModelConfig make_bench_config(int64_t num_layers, int64_t hidden, int64_t intermediate, int64_t vocab) {
    ModelConfig cfg;
    cfg.model_type = "qwen2_synthetic_bench";
    cfg.vocab_size = vocab;
    cfg.hidden_size = hidden;
    cfg.intermediate_size = intermediate;
    cfg.num_hidden_layers = num_layers;
    cfg.num_attention_heads = hidden / 64;
    cfg.num_key_value_heads = std::max<int64_t>(1, cfg.num_attention_heads / 4);
    cfg.head_dim = 64;
    cfg.max_position_embeddings = 2048;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.tie_word_embeddings = true;
    cfg.has_qkv_bias = true;
    cfg.bos_token_id = 1;
    cfg.eos_token_id = static_cast<int32_t>(vocab - 1);
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path out_path = "benchmarks/results/extensions_x86_64.json";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }
    std::filesystem::create_directories(out_path.parent_path());

    auto cpu = create_cpu_backend();
    const DeviceCapabilities caps = cpu->capabilities();

    std::cout << "=== infercore Roadmap Extensions Benchmark (Linux x86_64) ===\n"
              << "Host: Linux x86_64 · " << caps.hardware_threads << "-core " << caps.device_name << "\n"
              << "Backend: " << caps.backend_name << "\n\n";

    // =========================================================================
    // Suite A: Extension #2 — Batched Prefill GEMM vs Token-by-Token GEMV
    // =========================================================================
    const int64_t M_gemm = 64, N_gemm = 4096, K_gemm = 1536;
    auto A_mat = make_rand(static_cast<size_t>(M_gemm * K_gemm), 101, 0.2f);
    auto W_mat = make_rand(static_cast<size_t>(N_gemm * K_gemm), 202, 0.08f);
    OwnedTensor W_t = OwnedTensor::from_f32(W_mat, {N_gemm, K_gemm});
    MatrixF16 W_f16 = convert_to_f16_matrix(W_t.view());
    QuantizedMatrixI8 W_i8 = quantize_matrix_i8(W_t.view(), 32);
    QuantizedMatrixI4 W_i4 = quantize_matrix_i4(W_t.view(), 32);
    std::vector<float> C_batched(static_cast<size_t>(M_gemm * N_gemm));
    std::vector<float> C_seq(static_cast<size_t>(M_gemm * N_gemm));
    const double gemm_flops = 2.0 * static_cast<double>(M_gemm) * N_gemm * K_gemm;

    const double f32_seq_ms = bench_ms([&]() {
        for (int64_t r = 0; r < M_gemm; ++r) {
            cpu->gemm_f32(A_mat.data() + r * K_gemm, W_mat.data(), C_seq.data() + r * N_gemm, 1, N_gemm, K_gemm);
        }
    }, 1, 4);
    const double f32_batched_ms = bench_ms([&]() {
        cpu->gemm_f32(A_mat.data(), W_mat.data(), C_batched.data(), M_gemm, N_gemm, K_gemm);
    }, 1, 6);
    const float f32_gemm_err = max_abs_diff(C_batched, C_seq);

    const double f16_seq_ms = bench_ms([&]() {
        for (int64_t r = 0; r < M_gemm; ++r) {
            cpu->gemv_f16(A_mat.data() + r * K_gemm, W_f16, C_seq.data() + r * N_gemm);
        }
    }, 1, 4);
    const double f16_batched_ms = bench_ms([&]() {
        cpu->gemm_f16(A_mat.data(), W_f16, C_batched.data(), M_gemm);
    }, 1, 6);
    const float f16_gemm_err = max_abs_diff(C_batched, C_seq);

    const double i8_seq_ms = bench_ms([&]() {
        for (int64_t r = 0; r < M_gemm; ++r) {
            cpu->gemv_i8(A_mat.data() + r * K_gemm, W_i8, C_seq.data() + r * N_gemm);
        }
    }, 1, 4);
    const double i8_batched_ms = bench_ms([&]() {
        cpu->gemm_i8(A_mat.data(), W_i8, C_batched.data(), M_gemm);
    }, 1, 6);
    const float i8_gemm_err = max_abs_diff(C_batched, C_seq);

    const double i4_seq_ms = bench_ms([&]() {
        for (int64_t r = 0; r < M_gemm; ++r) {
            cpu->gemv_i4(A_mat.data() + r * K_gemm, W_i4, C_seq.data() + r * N_gemm);
        }
    }, 1, 4);
    const double i4_batched_ms = bench_ms([&]() {
        cpu->gemm_i4(A_mat.data(), W_i4, C_batched.data(), M_gemm);
    }, 1, 6);
    const float i4_gemm_err = max_abs_diff(C_batched, C_seq);

    // End-to-end 64-token prefill speedup on synthetic 8-layer Qwen2-architecture model
    const ModelConfig mcfg = make_bench_config(/*layers=*/8, /*hidden=*/512, /*inter=*/1536, /*vocab=*/2048);
    const TransformerModel synth_model = TransformerModel::create_synthetic(mcfg, /*seed=*/4242, DType::F32);
    std::vector<int32_t> prompt64(64);
    for (size_t i = 0; i < 64; ++i) prompt64[i] = static_cast<int32_t>((i * 13 + 7) % (mcfg.vocab_size - 2));

    AcceleratedEngine eng_f16_fused(synth_model, *cpu, WeightPrecision::F16, /*fused=*/true);
    ContiguousKVCache kv_e2e(mcfg, 128);
    std::vector<float> logits_e2e_batch, logits_e2e_seq;
    const double e2e_prefill_seq_ms = bench_ms([&]() {
        kv_e2e.clear();
        for (size_t t = 0; t < prompt64.size(); ++t) {
            eng_f16_fused.forward_token(prompt64[t], static_cast<int64_t>(t), kv_e2e, logits_e2e_seq);
        }
    }, 1, 3);
    const double e2e_prefill_batched_ms = bench_ms([&]() {
        kv_e2e.clear();
        eng_f16_fused.forward_prefill(prompt64, 0, kv_e2e, logits_e2e_batch);
    }, 1, 5);
    const float e2e_prefill_err = max_abs_diff(logits_e2e_batch, logits_e2e_seq);

    std::cout << "[Suite A: Batched Prefill GEMM (64x4096x1536, AVX2+FMA+F16C)]\n"
              << "  F32: seq=" << std::fixed << std::setprecision(2) << f32_seq_ms << " ms -> batched="
              << f32_batched_ms << " ms (" << (f32_seq_ms / f32_batched_ms) << "x, "
              << (gemm_flops / (f32_batched_ms * 1e-3) / 1e9) << " GFLOP/s, max_err=" << std::scientific << f32_gemm_err << ")\n"
              << "  F16: seq=" << std::fixed << f16_seq_ms << " ms -> batched="
              << f16_batched_ms << " ms (" << (f16_seq_ms / f16_batched_ms) << "x, "
              << (gemm_flops / (f16_batched_ms * 1e-3) / 1e9) << " GFLOP/s, max_err=" << std::scientific << f16_gemm_err << ")\n"
              << "  I8 : seq=" << std::fixed << i8_seq_ms << " ms -> batched="
              << i8_batched_ms << " ms (" << (i8_seq_ms / i8_batched_ms) << "x, "
              << (gemm_flops / (i8_batched_ms * 1e-3) / 1e9) << " GFLOP/s, max_err=" << std::scientific << i8_gemm_err << ")\n"
              << "  I4 : seq=" << std::fixed << i4_seq_ms << " ms -> batched="
              << i4_batched_ms << " ms (" << (i4_seq_ms / i4_batched_ms) << "x, "
              << (gemm_flops / (i4_batched_ms * 1e-3) / 1e9) << " GFLOP/s, max_err=" << std::scientific << i4_gemm_err << ")\n"
              << "  E2E 64-tok Prefill (8L H=512 F16): seq=" << std::fixed << e2e_prefill_seq_ms
              << " ms -> batched=" << e2e_prefill_batched_ms << " ms ("
              << (e2e_prefill_seq_ms / e2e_prefill_batched_ms) << "x, "
              << (64.0 * 1000.0 / e2e_prefill_batched_ms) << " tok/s, max_err=" << std::scientific << e2e_prefill_err << ")\n\n";

    // =========================================================================
    // Suite B: Extension #4a — Fused QKV + Gate/Up vs Unfused Projections
    // =========================================================================
    AcceleratedEngine eng_f16_unfused(synth_model, *cpu, WeightPrecision::F16, /*fused=*/false);
    AcceleratedEngine eng_i4_fused(synth_model, *cpu, WeightPrecision::I4_G32, /*fused=*/true);
    AcceleratedEngine eng_i4_unfused(synth_model, *cpu, WeightPrecision::I4_G32, /*fused=*/false);

    auto bench_decode_32 = [&](const AcceleratedEngine& eng, std::vector<float>& out_logits) -> double {
        return bench_ms([&]() {
            ContiguousKVCache kv(mcfg, 128);
            eng.forward_prefill(std::span<const int32_t>(prompt64.data(), 16), 0, kv, out_logits);
            int32_t tok = Sampler::argmax(out_logits);
            for (int step = 0; step < 32; ++step) {
                eng.forward_token(tok, 16 + step, kv, out_logits);
                tok = Sampler::argmax(out_logits);
            }
        }, 1, 4);
    };

    std::vector<float> lf_u, lf_f, li4_u, li4_f;
    const double unfused_f16_ms = bench_decode_32(eng_f16_unfused, lf_u);
    const double fused_f16_ms = bench_decode_32(eng_f16_fused, lf_f);
    const float fused_f16_err = max_abs_diff(lf_u, lf_f);

    const double unfused_i4_ms = bench_decode_32(eng_i4_unfused, li4_u);
    const double fused_i4_ms = bench_decode_32(eng_i4_fused, li4_f);
    const float fused_i4_err = max_abs_diff(li4_u, li4_f);

    std::cout << "[Suite B: Fused QKV + Gate/Up Projections (8L H=512, 32-tok decode)]\n"
              << "  F16: unfused=" << std::fixed << std::setprecision(2) << unfused_f16_ms
              << " ms -> fused=" << fused_f16_ms << " ms (" << (unfused_f16_ms / fused_f16_ms)
              << "x, max_err=" << std::scientific << fused_f16_err << ")\n"
              << "  I4 : unfused=" << std::fixed << unfused_i4_ms
              << " ms -> fused=" << fused_i4_ms << " ms (" << (unfused_i4_ms / fused_i4_ms)
              << "x, max_err=" << std::scientific << fused_i4_err << ")\n\n";

    // =========================================================================
    // Suite C: Extension #3 — Live Continuous Batching on PagedKVCache + Radix Reuse
    // =========================================================================
    std::vector<int32_t> sys_prefix(64);
    for (size_t i = 0; i < 64; ++i) sys_prefix[i] = static_cast<int32_t>((i * 11 + 5) % (mcfg.vocab_size - 2));

    constexpr int kServeReqs = 16;
    constexpr int32_t kServeNewToks = 10;
    std::vector<std::vector<int32_t>> req_prompts(kServeReqs);
    for (int r = 0; r < kServeReqs; ++r) {
        req_prompts[static_cast<size_t>(r)] = sys_prefix;
        for (int s = 0; s < 16; ++s) {
            req_prompts[static_cast<size_t>(r)].push_back(
                static_cast<int32_t>((200 + r * 31 + s * 7) % (mcfg.vocab_size - 2)));
        }
    }

    // C1. Sequential baseline (no continuous batching, no Radix prefix reuse)
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    const auto t_seq0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kServeReqs; ++r) {
        ContiguousKVCache kv(mcfg, 128);
        std::vector<float> logits;
        eng_f16_fused.forward_prefill(req_prompts[static_cast<size_t>(r)], 0, kv, logits);
        int32_t tok = Sampler::argmax(logits);
        for (int32_t st = 1; st < kServeNewToks; ++st) {
            eng_f16_fused.forward_token(tok, static_cast<int64_t>(req_prompts[static_cast<size_t>(r)].size()) + st - 1,
                                        kv, logits);
            tok = Sampler::argmax(logits);
        }
    }
    const auto t_seq1 = std::chrono::steady_clock::now();
    const double seq_serve_ms = std::chrono::duration<double, std::milli>(t_seq1 - t_seq0).count();
    const double seq_serve_tok_s = static_cast<double>(kServeReqs * kServeNewToks) * 1000.0 / seq_serve_ms;

    // C2. Live ContinuousServingRuntime with 8 concurrent clients + PagedKVCache + Radix reuse
    PerfettoTracer serve_tracer(1024);
    ServingConfig scfg;
    scfg.model_name = "qwen2-synth-8L-512";
    scfg.backend_name = std::string(cpu->name());
    scfg.kv_num_blocks = 512;
    scfg.kv_block_size = 16;
    scfg.scheduler.max_num_batched_tokens = 128;
    scfg.scheduler.max_running_sequences = 16;
    scfg.scheduler.enable_chunked_prefill = true;
    scfg.scheduler.enable_prefix_cache = true;

    ContinuousServingRuntime runtime(eng_f16_fused, scfg, &serve_tracer);
    runtime.start();

    // Warm up 1 request first so the 64-token system prompt is resident in RadixPrefixCache, then run 16 concurrent!
    (void)runtime.submit_tokens_and_wait(req_prompts[0], 2, greedy);

    const auto t_cb0 = std::chrono::steady_clock::now();
    std::vector<std::thread> clients;
    std::vector<TokenCompletionResult> cb_results(kServeReqs);
    for (int r = 0; r < kServeReqs; ++r) {
        clients.emplace_back([&, r]() {
            cb_results[static_cast<size_t>(r)] =
                runtime.submit_tokens_and_wait(req_prompts[static_cast<size_t>(r)], kServeNewToks, greedy);
        });
    }
    for (auto& th : clients) th.join();
    const auto t_cb1 = std::chrono::steady_clock::now();
    const double cb_serve_ms = std::chrono::duration<double, std::milli>(t_cb1 - t_cb0).count();
    const double cb_serve_tok_s = static_cast<double>(kServeReqs * kServeNewToks) * 1000.0 / cb_serve_ms;
    const InferzSnapshot cb_snap = runtime.snapshot();
    const uint64_t cb_multi_steps = runtime.multi_seq_batched_steps();
    runtime.stop();

    std::cout << "[Suite C: Live Continuous Batching on PagedKVCache + Radix Reuse (16 concurrent reqs)]\n"
              << "  Sequential uncached: " << std::fixed << std::setprecision(2) << seq_serve_ms
              << " ms (" << seq_serve_tok_s << " out-tok/s)\n"
              << "  Continuous + Radix : " << cb_serve_ms << " ms (" << cb_serve_tok_s
              << " out-tok/s, " << (seq_serve_ms / cb_serve_ms) << "x speedup)\n"
              << "  Radix hit rate=" << (cb_snap.radix.token_hit_rate() * 100.0)
              << "%, saved_prefill_tokens=" << cb_snap.radix.saved_prefill_tokens
              << ", multi_seq_batched_steps=" << cb_multi_steps << "\n\n";

    // =========================================================================
    // Suite D: Extension #4b — Exact Speculative Decoding (Target vs Draft+Verify)
    // =========================================================================
    // D1. Realistic 8:1 depth ratio (2-layer shallow F16 draft -> 16-layer deep F16 target,
    //     modeling a small draft model like Qwen2.5-0.5B drafting for a deep target model).
    //     Draft shares embedding/lm_head/first-2-layer geometry; target adds 14 residual
    //     refinement layers. Every emitted token is verified exact-match against target!
    const ModelConfig deep_cfg = make_bench_config(/*layers=*/16, /*hidden=*/512, /*inter=*/2048, /*vocab=*/2048);
    ModelConfig shallow_cfg = deep_cfg;
    shallow_cfg.num_hidden_layers = 2;

    const TransformerModel deep_target_model = TransformerModel::create_synthetic(deep_cfg, /*seed=*/8888, DType::F32);
    // Construct genuine 2-layer draft model using the same seed so embed_tokens, lm_head, and
    // layers 0..1 match the deep target's early layers (natural high draft-target agreement, 8x fewer layers!).
    const TransformerModel shallow_draft_model = TransformerModel::create_synthetic(shallow_cfg, /*seed=*/8888, DType::F32);

    AcceleratedEngine deep_target_f16(deep_target_model, *cpu, WeightPrecision::F16, /*fused=*/true);
    AcceleratedEngine shallow_draft_f16(shallow_draft_model, *cpu, WeightPrecision::F16, /*fused=*/true);

    std::vector<int32_t> spec_prompt(32);
    for (size_t i = 0; i < 32; ++i) spec_prompt[i] = static_cast<int32_t>((i * 19 + 3) % (deep_cfg.vocab_size - 2));
    constexpr int32_t kSpecGen = 40;

    // Warmup once, then measure
    (void)deep_target_f16.generate(spec_prompt, 8, greedy);
    const GenerationResult base_16l = deep_target_f16.generate(spec_prompt, kSpecGen, greedy);

    SpeculativeDecoder spec_shallow_dec(deep_target_f16, shallow_draft_f16, SpeculativeConfig{/*draft_k=*/4});
    (void)spec_shallow_dec.generate(spec_prompt, 8, greedy);
    const SpeculativeResult spec_res_shallow = spec_shallow_dec.generate(spec_prompt, kSpecGen, greedy);
    const bool shallow_exact_match = (spec_res_shallow.tokens == base_16l.tokens);

    // D2. Same-depth quantized self-speculation (16L I4 draft -> 16L F32 target)
    AcceleratedEngine deep_target_f32(deep_target_model, *cpu, WeightPrecision::F32_AMX, /*fused=*/true);
    AcceleratedEngine deep_draft_i4(deep_target_model, *cpu, WeightPrecision::I4_G32, /*fused=*/true);
    const GenerationResult base_16l_f32 = deep_target_f32.generate(spec_prompt, kSpecGen, greedy);
    SpeculativeDecoder spec_i4_dec(deep_target_f32, deep_draft_i4, SpeculativeConfig{/*draft_k=*/4});
    const SpeculativeResult spec_res_i4 = spec_i4_dec.generate(spec_prompt, kSpecGen, greedy);
    const bool i4_exact_match = (spec_res_i4.tokens == base_16l_f32.tokens);

    std::cout << "[Suite D: Exact Speculative Decoding (16L H=512 I=2048, K=4, 40 new toks)]\n"
              << "  16L F16 target vs 2L F16 draft (8:1 depth): base=" << std::fixed << std::setprecision(2)
              << base_16l.decode_tok_per_sec << " tok/s (" << base_16l.decode_ms << " ms) -> spec="
              << spec_res_shallow.decode_tok_per_sec << " tok/s (" << spec_res_shallow.decode_ms << " ms, "
              << (base_16l.decode_ms / std::max(1e-6, spec_res_shallow.decode_ms)) << "x, accept="
              << (spec_res_shallow.acceptance_rate * 100.0) << "%, target_passes="
              << spec_res_shallow.target_forward_passes << ", exact_match="
              << (shallow_exact_match ? "true" : "false") << ")\n"
              << "  16L F32 target vs 16L I4 draft (same-depth): base=" << base_16l_f32.decode_tok_per_sec
              << " tok/s (" << base_16l_f32.decode_ms << " ms) -> spec=" << spec_res_i4.decode_tok_per_sec
              << " tok/s (" << spec_res_i4.decode_ms << " ms, "
              << (base_16l_f32.decode_ms / std::max(1e-6, spec_res_i4.decode_ms)) << "x, accept="
              << (spec_res_i4.acceptance_rate * 100.0) << "%, target_passes="
              << spec_res_i4.target_forward_passes << ", exact_match="
              << (i4_exact_match ? "true" : "false") << ")\n\n";

    // Write structured JSON report explicitly tagged with Linux x86_64 host metadata!
    std::ofstream jf(out_path, std::ios::trunc);
    jf << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"environment\": \"Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM\",\n"
       << "  \"hardware\": {\n"
       << "    \"os\": \"Linux x86_64\",\n"
       << "    \"cpu_brand\": \"" << json_escape(caps.device_name) << "\",\n"
       << "    \"hardware_threads\": " << caps.hardware_threads << ",\n"
       << "    \"backend_name\": \"" << json_escape(caps.backend_name) << "\",\n"
       << "    \"has_nvidia_gpu\": false,\n"
       << "    \"has_apple_metal_gpu\": false\n"
       << "  },\n"
       << "  \"batched_prefill_gemm\": {\n"
       << "    \"kernel_shape\": \"64x4096x1536\",\n"
       << "    \"f32_seq_ms\": " << f32_seq_ms << ",\n"
       << "    \"f32_batched_ms\": " << f32_batched_ms << ",\n"
       << "    \"f32_speedup\": " << (f32_seq_ms / f32_batched_ms) << ",\n"
       << "    \"f32_gflops\": " << (gemm_flops / (f32_batched_ms * 1e-3) / 1e9) << ",\n"
       << "    \"f32_max_abs_err\": " << std::setprecision(8) << f32_gemm_err << std::setprecision(4) << ",\n"
       << "    \"f16_seq_ms\": " << f16_seq_ms << ",\n"
       << "    \"f16_batched_ms\": " << f16_batched_ms << ",\n"
       << "    \"f16_speedup\": " << (f16_seq_ms / f16_batched_ms) << ",\n"
       << "    \"f16_gflops\": " << (gemm_flops / (f16_batched_ms * 1e-3) / 1e9) << ",\n"
       << "    \"f16_max_abs_err\": " << std::setprecision(8) << f16_gemm_err << std::setprecision(4) << ",\n"
       << "    \"i8_seq_ms\": " << i8_seq_ms << ",\n"
       << "    \"i8_batched_ms\": " << i8_batched_ms << ",\n"
       << "    \"i8_speedup\": " << (i8_seq_ms / i8_batched_ms) << ",\n"
       << "    \"i8_gflops\": " << (gemm_flops / (i8_batched_ms * 1e-3) / 1e9) << ",\n"
       << "    \"i8_max_abs_err\": " << std::setprecision(8) << i8_gemm_err << std::setprecision(4) << ",\n"
       << "    \"i4_seq_ms\": " << i4_seq_ms << ",\n"
       << "    \"i4_batched_ms\": " << i4_batched_ms << ",\n"
       << "    \"i4_speedup\": " << (i4_seq_ms / i4_batched_ms) << ",\n"
       << "    \"i4_gflops\": " << (gemm_flops / (i4_batched_ms * 1e-3) / 1e9) << ",\n"
       << "    \"i4_max_abs_err\": " << std::setprecision(8) << i4_gemm_err << std::setprecision(4) << ",\n"
       << "    \"e2e_64tok_f16_model\": \"synthetic_8L_H512_I1536_V2048\",\n"
       << "    \"e2e_64tok_f16_seq_ms\": " << e2e_prefill_seq_ms << ",\n"
       << "    \"e2e_64tok_f16_batched_ms\": " << e2e_prefill_batched_ms << ",\n"
       << "    \"e2e_64tok_f16_speedup\": " << (e2e_prefill_seq_ms / e2e_prefill_batched_ms) << ",\n"
       << "    \"e2e_64tok_f16_tok_per_sec\": " << (64.0 * 1000.0 / e2e_prefill_batched_ms) << ",\n"
       << "    \"e2e_64tok_f16_max_abs_err\": " << std::setprecision(8) << e2e_prefill_err << std::setprecision(4) << "\n"
       << "  },\n"
       << "  \"fused_qkv_gate_up\": {\n"
       << "    \"model\": \"synthetic_8L_H512_I1536_V2048\",\n"
       << "    \"workload\": \"16_tok_prefill_plus_32_tok_decode\",\n"
       << "    \"f16_unfused_ms\": " << unfused_f16_ms << ",\n"
       << "    \"f16_fused_ms\": " << fused_f16_ms << ",\n"
       << "    \"f16_speedup\": " << (unfused_f16_ms / fused_f16_ms) << ",\n"
       << "    \"f16_max_abs_err\": " << std::setprecision(8) << fused_f16_err << std::setprecision(4) << ",\n"
       << "    \"i4_unfused_ms\": " << unfused_i4_ms << ",\n"
       << "    \"i4_fused_ms\": " << fused_i4_ms << ",\n"
       << "    \"i4_speedup\": " << (unfused_i4_ms / fused_i4_ms) << ",\n"
       << "    \"i4_max_abs_err\": " << std::setprecision(8) << fused_i4_err << std::setprecision(4) << "\n"
       << "  },\n"
       << "  \"live_paged_continuous_serving\": {\n"
       << "    \"model\": \"synthetic_8L_H512_I1536_V2048_F16\",\n"
       << "    \"concurrent_requests\": " << kServeReqs << ",\n"
       << "    \"shared_prefix_tokens\": 64,\n"
       << "    \"suffix_tokens\": 16,\n"
       << "    \"new_tokens_per_request\": " << kServeNewToks << ",\n"
       << "    \"sequential_uncached_ms\": " << seq_serve_ms << ",\n"
       << "    \"sequential_uncached_out_tok_per_sec\": " << seq_serve_tok_s << ",\n"
       << "    \"continuous_paged_radix_ms\": " << cb_serve_ms << ",\n"
       << "    \"continuous_paged_radix_out_tok_per_sec\": " << cb_serve_tok_s << ",\n"
       << "    \"speedup\": " << (seq_serve_ms / cb_serve_ms) << ",\n"
       << "    \"radix_token_hit_rate_pct\": " << (cb_snap.radix.token_hit_rate() * 100.0) << ",\n"
       << "    \"radix_saved_prefill_tokens\": " << cb_snap.radix.saved_prefill_tokens << ",\n"
       << "    \"multi_seq_batched_steps\": " << cb_multi_steps << ",\n"
       << "    \"kv_internal_fragmentation_pct\": " << (cb_snap.kv.internal_fragmentation * 100.0) << "\n"
       << "  },\n"
       << "  \"speculative_decoding\": {\n"
       << "    \"target_model\": \"synthetic_16L_H512_I2048_V2048\",\n"
       << "    \"draft_k\": 4,\n"
       << "    \"generated_tokens\": " << kSpecGen << ",\n"
       << "    \"shallow_2l_f16_draft_to_16l_f16_target\": {\n"
       << "      \"baseline_decode_ms\": " << base_16l.decode_ms << ",\n"
       << "      \"baseline_decode_tok_per_sec\": " << base_16l.decode_tok_per_sec << ",\n"
       << "      \"speculative_decode_ms\": " << spec_res_shallow.decode_ms << ",\n"
       << "      \"speculative_decode_tok_per_sec\": " << spec_res_shallow.decode_tok_per_sec << ",\n"
       << "      \"speedup\": " << (base_16l.decode_ms / std::max(1e-6, spec_res_shallow.decode_ms)) << ",\n"
       << "      \"acceptance_rate_pct\": " << (spec_res_shallow.acceptance_rate * 100.0) << ",\n"
       << "      \"mean_tokens_per_target_pass\": " << spec_res_shallow.mean_tokens_per_target << ",\n"
       << "      \"target_forward_passes\": " << spec_res_shallow.target_forward_passes << ",\n"
       << "      \"exact_greedy_match\": " << (shallow_exact_match ? "true" : "false") << "\n"
       << "    },\n"
       << "    \"same_depth_16l_i4_draft_to_16l_f32_target\": {\n"
       << "      \"baseline_decode_ms\": " << base_16l_f32.decode_ms << ",\n"
       << "      \"baseline_decode_tok_per_sec\": " << base_16l_f32.decode_tok_per_sec << ",\n"
       << "      \"speculative_decode_ms\": " << spec_res_i4.decode_ms << ",\n"
       << "      \"speculative_decode_tok_per_sec\": " << spec_res_i4.decode_tok_per_sec << ",\n"
       << "      \"speedup\": " << (base_16l_f32.decode_ms / std::max(1e-6, spec_res_i4.decode_ms)) << ",\n"
       << "      \"acceptance_rate_pct\": " << (spec_res_i4.acceptance_rate * 100.0) << ",\n"
       << "      \"mean_tokens_per_target_pass\": " << spec_res_i4.mean_tokens_per_target << ",\n"
       << "      \"target_forward_passes\": " << spec_res_i4.target_forward_passes << ",\n"
       << "      \"exact_greedy_match\": " << (i4_exact_match ? "true" : "false") << "\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
    jf.close();
    std::cout << "Saved Linux x86_64 extension benchmark results to " << out_path << "\n";
    return 0;
}
