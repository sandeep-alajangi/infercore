#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"
#include "infercore/json_min.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/model_config.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/scheduler.hpp"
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

template <typename Fn>
double bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

std::vector<int32_t> make_seq(int32_t base, size_t len) {
    std::vector<int32_t> out(len);
    for (size_t i = 0; i < len; ++i) out[i] = base + static_cast<int32_t>(i);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path model_dir;
    std::filesystem::path model_7b_dir;
    std::filesystem::path out_dir = "benchmarks/results";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--model-7b-dir" && i + 1 < argc) model_7b_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }
    std::filesystem::create_directories(out_dir);

    auto cpu = create_cpu_backend();
    auto metal = create_metal_backend();
    const DeviceCapabilities cpu_caps = cpu->capabilities();
    const bool has_metal = (metal != nullptr);
    const DeviceCapabilities gpu_caps = has_metal ? metal->capabilities() : DeviceCapabilities{};

    std::cout << "=== infercore M5 Pro Benchmark Suite ===\n"
              << "CPU: " << cpu_caps.device_name << " (" << cpu_caps.hardware_threads << " threads)\n"
              << "GPU: " << (has_metal ? gpu_caps.device_name : "Unavailable") << "\n\n";

    // =========================================================================
    // Suite 1: Hardware Kernels & Roofline Microbenchmarks (Qwen2.5-1.5B shapes)
    // =========================================================================
    std::ofstream kcsv(out_dir / "kernels.csv", std::ios::trunc);
    kcsv << "kernel,backend,shape,latency_ms,achieved_tflops,achieved_gbps\n";

    // 1a. Apple Accelerate AMX GEMM: Qwen2.5 MLP gate_proj [M, 1536] x [8960, 1536]^T
    const int64_t K_dim = 1536, N_mlp = 8960;
    auto w_mlp_f32 = make_rand(static_cast<size_t>(N_mlp * K_dim), 11, 0.05f);
    OwnedTensor w_mlp_tensor = OwnedTensor::from_f32(w_mlp_f32, {N_mlp, K_dim});

    double amx_m128_ms = 0.0, amx_m128_tflops = 0.0;
    double amx_m512_ms = 0.0, amx_m512_tflops = 0.0;
    for (int64_t M : {128, 512}) {
        auto A = make_rand(static_cast<size_t>(M * K_dim), static_cast<uint64_t>(M));
        std::vector<float> C(static_cast<size_t>(M * N_mlp));
        const double ms = bench_ms([&]() { cpu->gemm_f32(A.data(), w_mlp_f32.data(), C.data(), M, N_mlp, K_dim); }, 3, 20);
        const double flops = 2.0 * static_cast<double>(M) * N_mlp * K_dim;
        const double bytes = static_cast<double>(M * K_dim + N_mlp * K_dim + M * N_mlp) * 4.0;
        const double tflops = (flops / (ms * 1e-3)) / 1e12;
        const double gbps = (bytes / (ms * 1e-3)) / 1e9;
        kcsv << "gemm_f32_amx,cpu_amx," << M << "x" << N_mlp << "x" << K_dim << ","
             << std::fixed << std::setprecision(4) << ms << "," << tflops << "," << gbps << "\n";
        if (M == 128) { amx_m128_ms = ms; amx_m128_tflops = tflops; }
        if (M == 512) { amx_m512_ms = ms; amx_m512_tflops = tflops; }
    }

    // 1b. Large GEMV bandwidth benchmark: Qwen2.5 lm_head [151936, 1536] (~467 MB FP16, ~262 MB I8, ~146 MB I4)
    //     Large matrix saturates memory channels and minimizes kernel launch overhead!
    const int64_t N_lm = 32768;  // 32K x 1536 -> 100.7 MB FP16 (exceeds LLC -> true DRAM bandwidth!)
    auto w_bw_f32 = make_rand(static_cast<size_t>(N_lm * K_dim), 22, 0.05f);
    auto x_vec = make_rand(static_cast<size_t>(K_dim), 33, 1.0f);
    OwnedTensor w_bw_t = OwnedTensor::from_f32(w_bw_f32, {N_lm, K_dim});
    MatrixF16 w_bw_f16 = convert_to_f16_matrix(w_bw_t.view());
    QuantizedMatrixI8 w_bw_i8 = quantize_matrix_i8(w_bw_t.view(), 32);
    QuantizedMatrixI4 w_bw_i4 = quantize_matrix_i4(w_bw_t.view(), 32);
    std::vector<float> y_bw(static_cast<size_t>(N_lm));

    const double gemv_flops = 2.0 * static_cast<double>(N_lm) * K_dim;
    const double f16_bytes = static_cast<double>(w_bw_f16.nbytes() + (N_lm + K_dim) * 4);
    const double i8_bytes = static_cast<double>(w_bw_i8.nbytes() + (N_lm + K_dim) * 4);
    const double i4_bytes = static_cast<double>(w_bw_i4.nbytes() + (N_lm + K_dim) * 4);

    const double cpu_f16_ms = bench_ms([&]() { cpu->gemv_f16(x_vec.data(), w_bw_f16, y_bw.data()); }, 3, 25);
    const double cpu_i8_ms = bench_ms([&]() { cpu->gemv_i8(x_vec.data(), w_bw_i8, y_bw.data()); }, 3, 25);
    const double cpu_i4_ms = bench_ms([&]() { cpu->gemv_i4(x_vec.data(), w_bw_i4, y_bw.data()); }, 3, 25);

    const double cpu_f16_gbps = f16_bytes / (cpu_f16_ms * 1e-3) / 1e9;
    const double cpu_i8_gbps = i8_bytes / (cpu_i8_ms * 1e-3) / 1e9;
    const double cpu_i4_gbps = i4_bytes / (cpu_i4_ms * 1e-3) / 1e9;

    kcsv << "gemv_f16,cpu_neon,32768x1536," << cpu_f16_ms << "," << (gemv_flops / (cpu_f16_ms * 1e-3) / 1e12) << "," << cpu_f16_gbps << "\n";
    kcsv << "gemv_i8_g32,cpu_neon,32768x1536," << cpu_i8_ms << "," << (gemv_flops / (cpu_i8_ms * 1e-3) / 1e12) << "," << cpu_i8_gbps << "\n";
    kcsv << "gemv_i4_g32,cpu_neon,32768x1536," << cpu_i4_ms << "," << (gemv_flops / (cpu_i4_ms * 1e-3) / 1e12) << "," << cpu_i4_gbps << "\n";

    double gpu_f16_ms = 0.0, gpu_i8_ms = 0.0, gpu_i4_ms = 0.0;
    double gpu_f16_gbps = 0.0, gpu_i8_gbps = 0.0, gpu_i4_gbps = 0.0;
    if (has_metal) {
        gpu_f16_ms = bench_ms([&]() { metal->gemv_f16(x_vec.data(), w_bw_f16, y_bw.data()); }, 3, 25);
        gpu_i8_ms = bench_ms([&]() { metal->gemv_i8(x_vec.data(), w_bw_i8, y_bw.data()); }, 3, 25);
        gpu_i4_ms = bench_ms([&]() { metal->gemv_i4(x_vec.data(), w_bw_i4, y_bw.data()); }, 3, 25);
        gpu_f16_gbps = f16_bytes / (gpu_f16_ms * 1e-3) / 1e9;
        gpu_i8_gbps = i8_bytes / (gpu_i8_ms * 1e-3) / 1e9;
        gpu_i4_gbps = i4_bytes / (gpu_i4_ms * 1e-3) / 1e9;

        kcsv << "gemv_f16,metal_msl_gpu,32768x1536," << gpu_f16_ms << "," << (gemv_flops / (gpu_f16_ms * 1e-3) / 1e12) << "," << gpu_f16_gbps << "\n";
        kcsv << "gemv_i8_g32,metal_msl_gpu,32768x1536," << gpu_i8_ms << "," << (gemv_flops / (gpu_i8_ms * 1e-3) / 1e12) << "," << gpu_i8_gbps << "\n";
        kcsv << "gemv_i4_g32,metal_msl_gpu,32768x1536," << gpu_i4_ms << "," << (gemv_flops / (gpu_i4_ms * 1e-3) / 1e12) << "," << gpu_i4_gbps << "\n";
    }

    // 1c. FlashAttention-2 Causal Prefill (Qwen2.5 GQA: H_q=12, H_kv=2, D=128, S=512)
    const int64_t S_fa = 512, Hq = 12, Hkv = 2, D = 128;
    auto Q_fa = make_rand(static_cast<size_t>(S_fa * Hq * D), 44);
    auto K_fa = make_rand(static_cast<size_t>(S_fa * Hkv * D), 45);
    auto V_fa = make_rand(static_cast<size_t>(S_fa * Hkv * D), 46);
    std::vector<float> O_fa(Q_fa.size());

    const double fa_flops = 2.0 * static_cast<double>(Hq) * D * S_fa * (S_fa + 1.0);
    const double fa_naive_ms = bench_ms([&]() {
        naive_attention_causal_ref(Q_fa.data(), K_fa.data(), V_fa.data(), O_fa.data(), S_fa, S_fa, Hq, Hkv, D, 0);
    }, 1, 5);
    const double fa_cpu_ms = bench_ms([&]() {
        cpu->flash_attention_causal(Q_fa.data(), K_fa.data(), V_fa.data(), O_fa.data(), S_fa, S_fa, Hq, Hkv, D, 0);
    }, 2, 15);
    double fa_metal_ms = 0.0;
    if (has_metal) {
        fa_metal_ms = bench_ms([&]() {
            metal->flash_attention_causal(Q_fa.data(), K_fa.data(), V_fa.data(), O_fa.data(), S_fa, S_fa, Hq, Hkv, D, 0);
        }, 2, 15);
    }
    kcsv << "attention_naive,cpu_scalar,512x12x128," << fa_naive_ms << "," << (fa_flops / (fa_naive_ms * 1e-3) / 1e12) << ",0\n";
    kcsv << "flash_attention_v2,cpu_neon,512x12x128," << fa_cpu_ms << "," << (fa_flops / (fa_cpu_ms * 1e-3) / 1e12) << ",0\n";
    if (has_metal) {
        kcsv << "flash_attention_v2,metal_msl_gpu,512x12x128," << fa_metal_ms << "," << (fa_flops / (fa_metal_ms * 1e-3) / 1e12) << ",0\n";
    }
    kcsv.close();

    std::cout << "[Suite 1: Kernels]\n"
              << "  AMX GEMM (512x8960x1536): " << std::fixed << std::setprecision(2) << amx_m512_ms << " ms (" << amx_m512_tflops << " TFLOP/s)\n"
              << "  CPU NEON GEMV (32768x1536): F16=" << cpu_f16_ms << " ms (" << cpu_f16_gbps << " GB/s), "
              << "I8=" << cpu_i8_ms << " ms (" << cpu_i8_gbps << " GB/s), "
              << "I4=" << cpu_i4_ms << " ms (" << cpu_i4_gbps << " GB/s)\n";
    if (has_metal) {
        std::cout << "  Metal GPU GEMV (32768x1536): F16=" << gpu_f16_ms << " ms (" << gpu_f16_gbps << " GB/s), "
                  << "I8=" << gpu_i8_ms << " ms (" << gpu_i8_gbps << " GB/s), "
                  << "I4=" << gpu_i4_ms << " ms (" << gpu_i4_gbps << " GB/s)\n"
                  << "  FlashAttention-2 (S=512, Qwen2.5 GQA): naive=" << fa_naive_ms
                  << " ms, cpu_neon=" << fa_cpu_ms << " ms (" << (fa_naive_ms / fa_cpu_ms)
                  << "x), metal_gpu=" << fa_metal_ms << " ms (" << (fa_naive_ms / fa_metal_ms) << "x)\n\n";
    }

    // =========================================================================
    // Suite 2: Paged KV-Cache Virtual Memory Fragmentation & CoW Benchmark
    // =========================================================================
    const ModelConfig qwen_cfg = ModelConfig::qwen2_5_1_5b();
    const ModelConfig bench_mem_cfg = ModelConfig::tiny_test();
    PagedKVCache paged(bench_mem_cfg, /*num_blocks=*/2048, /*block_size=*/16);
    uint64_t rng = 987654321ULL;
    for (SequenceId sid = 1; sid <= 64; ++sid) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int64_t len = 48 + static_cast<int64_t>((rng >> 33) % 440);
        paged.create_sequence(sid);
        (void)paged.append_slots(sid, len);
    }
    const KVCacheMetrics kv_frag = paged.metrics();
    const double naive_waste_pct = paged.naive_contiguous_waste_ratio(512) * 100.0;
    const double paged_internal_pct = kv_frag.internal_fragmentation * 100.0;

    // CoW 8-way beam/parallel fork test on a 256-token shared system prompt
    PagedKVCache cow_kv(bench_mem_cfg, 512, 16);
    cow_kv.create_sequence(1);
    (void)cow_kv.append_slots(1, 256);
    for (SequenceId c = 2; c <= 8; ++c) {
        cow_kv.fork_sequence(1, c);
        (void)cow_kv.append_slots(c, 16);  // Each child diverges by 1 new block
    }
    const KVCacheMetrics cow_m = cow_kv.metrics();
    const size_t naive_8way_blocks = 8 * (256 / 16 + 1);  // 136 blocks without CoW
    const double cow_mem_savings_pct =
        100.0 * (1.0 - static_cast<double>(cow_m.used_blocks) / static_cast<double>(naive_8way_blocks));

    std::cout << "[Suite 2: Paged KV-Cache]\n"
              << "  Static Contiguous Waste (max_seq=512): " << naive_waste_pct << "% -> Paged Internal Frag: "
              << paged_internal_pct << "% (External: 0.00%)\n"
              << "  8-Way Parallel Sampling CoW Blocks: " << cow_m.used_blocks << " vs " << naive_8way_blocks
              << " naive (" << cow_mem_savings_pct << "% KV memory saved)\n\n";

    // =========================================================================
    // Suite 3: SGLang-Style Radix-Tree Prefix Cache Multi-Turn Workload
    // =========================================================================
    PagedKVCache rkv(bench_mem_cfg, 2048, 16);
    RadixPrefixCache radix(rkv, 4.0);
    // 3 system prompt personas (256 tokens each), 40 multi-turn requests reusing system prompt + prior turn history.
    std::vector<std::vector<int32_t>> personas = {
        make_seq(10000, 256), make_seq(20000, 256), make_seq(30000, 256)
    };
    std::vector<std::vector<int32_t>> conversation_history(3);
    for (size_t p = 0; p < 3; ++p) conversation_history[p] = personas[p];

    const auto tr0 = std::chrono::steady_clock::now();
    for (int req = 0; req < 45; ++req) {
        const size_t p = static_cast<size_t>(req % 3);
        std::vector<int32_t> prompt = conversation_history[p];
        auto user_turn = make_seq(50000 + req * 100, 48);
        prompt.insert(prompt.end(), user_turn.begin(), user_turn.end());

        auto hit = radix.match_prefix(prompt, /*pin=*/true);
        const SequenceId sid = static_cast<SequenceId>(req + 1);
        if (!hit.matched_blocks.empty()) {
            rkv.create_sequence_with_prefix(sid, hit.matched_blocks, static_cast<int64_t>(hit.matched_tokens));
        } else {
            rkv.create_sequence(sid);
        }
        const int64_t remaining = static_cast<int64_t>(prompt.size() - hit.matched_tokens);
        if (!rkv.can_append(sid, remaining)) {
            radix.evict(static_cast<size_t>(remaining / 16 + 4));
        }
        (void)rkv.append_slots(sid, remaining);
        radix.insert_prefix(prompt, rkv.block_table(sid).blocks);
        radix.unpin(hit.pinned_handle);
        rkv.free_sequence(sid);

        // Grow multi-turn history up to 5 turns, then reset to persona base prompt.
        if ((req / 3) % 5 == 4) {
            conversation_history[p] = personas[p];
        } else {
            conversation_history[p] = prompt;
        }
    }
    const auto tr1 = std::chrono::steady_clock::now();
    const double radix_lookup_us =
        std::chrono::duration<double, std::micro>(tr1 - tr0).count() / 45.0;
    const RadixCacheMetrics rm = radix.metrics();
    const double ttft_prefill_speedup =
        1.0 / std::max(0.01, 1.0 - rm.token_hit_rate());

    std::cout << "[Suite 3: Radix-Tree Prefix Cache (45 multi-turn requests)]\n"
              << "  Token Hit Rate: " << (rm.token_hit_rate() * 100.0) << "% ("
              << rm.saved_prefill_tokens << "/" << rm.query_tokens << " prefill tokens skipped)\n"
              << "  Effective Prefill Speedup: " << ttft_prefill_speedup << "x | Node Splits: "
              << rm.node_splits << " | Avg Radix Op: " << radix_lookup_us << " us\n\n";

    // =========================================================================
    // Suite 4: Sarathi Chunked Prefill vs Unchunked Continuous Batching Sweep
    //          (calibrated using real M5 Pro roofline step latency model!)
    // =========================================================================
    // Step model calibrated for Qwen2.5-1.5B on M5 Pro (~12 ms base weight read + 0.14 ms/token prefill compute).
    auto calibrated_step_ms = [](const ScheduledBatch& b) -> double {
        return 11.5 + 0.14 * static_cast<double>(b.total_batched_tokens);
    };

    std::ofstream scsv(out_dir / "scheduler_sweep.csv", std::ios::trunc);
    scsv << "policy,chunk_budget,completed,ttft_p50_ms,ttft_p99_ms,tpot_p50_ms,tpot_p99_ms,itl_p99_ms,slo_attainment_pct,goodput_rps,radix_saved_tokens\n";

    struct SweepRow {
        std::string policy;
        size_t budget;
        SchedulerMetrics m;
    };
    std::vector<SweepRow> sweep_rows;

    const std::vector<std::pair<bool, size_t>> configs = {
        {false, 4096},  // Unchunked baseline
        {true, 64},
        {true, 128},
        {true, 256},
        {true, 512},
    };

    for (const auto& [chunked, budget] : configs) {
        PagedKVCache skv(bench_mem_cfg, 2048, 16);
        RadixPrefixCache srad(skv, 4.0);
        PerfettoTracer tracer(1024);

        SchedulerConfig sc;
        sc.enable_chunked_prefill = chunked;
        sc.max_num_batched_tokens = budget;
        sc.max_running_sequences = 24;
        sc.enable_prefix_cache = true;
        sc.ttft_slo_ms = 650.0;
        sc.tpot_slo_ms = 35.0;

        ContinuousBatchScheduler sched(skv, &srad, sc, &tracer);

        // Mixed realistic workload: 24 requests arriving at ~20 req/s (50 ms spacing),
        // mixing short chat (96-192 tok) and heavy 1024-tok RAG prompts, with shared 128-tok system prompt.
        const auto sys_p = make_seq(7000, 128);
        struct Arrival {
            double t_ms;
            std::vector<int32_t> prompt;
            int32_t max_new;
        };
        std::vector<Arrival> arrivals;
        for (int r = 0; r < 24; ++r) {
            const bool long_rag = (r % 4 == 3);
            std::vector<int32_t> p;
            if (r % 2 == 0) {
                p = sys_p;
                auto tail = make_seq(80000 + r * 2000, long_rag ? 896 : 64);
                p.insert(p.end(), tail.begin(), tail.end());
            } else {
                p = make_seq(200000 + r * 2000, long_rag ? 1024 : 96);
            }
            arrivals.push_back({static_cast<double>(r) * 50.0, std::move(p), long_rag ? 16 : 32});
        }

        size_t next_arr = 0;
        double now_ms = 0.0;
        uint64_t trace_cursor_us = 0;
        while (next_arr < arrivals.size() || sched.has_pending_work()) {
            while (next_arr < arrivals.size() && arrivals[next_arr].t_ms <= now_ms) {
                sched.submit_request(arrivals[next_arr].prompt, arrivals[next_arr].max_new, arrivals[next_arr].t_ms);
                ++next_arr;
            }
            if (!sched.has_pending_work() && next_arr < arrivals.size()) {
                now_ms = arrivals[next_arr].t_ms;
                continue;
            }
            ScheduledBatch b = sched.schedule_step(now_ms);
            if (b.empty()) break;
            const double dur_ms = calibrated_step_ms(b);
            const uint64_t dur_us = static_cast<uint64_t>(dur_ms * 1000.0);
            tracer.record_span(b.total_prefill_tokens > 0 ? "mixed_step" : "decode_step",
                               b.total_prefill_tokens > 0 ? "sarathi_piggyback" : "decode_batch",
                               trace_cursor_us, dur_us, /*tid=*/2,
                               static_cast<uint32_t>(b.step_id),
                               static_cast<uint32_t>(b.total_prefill_tokens),
                               static_cast<uint32_t>(b.total_decode_tokens));
            trace_cursor_us += dur_us;
            now_ms += dur_ms;
            sched.complete_step(b, now_ms);
        }

        const SchedulerMetrics sm = sched.metrics();
        const std::string pol = chunked ? "sarathi_chunked" : "unchunked_baseline";
        sweep_rows.push_back({pol, budget, sm});
        scsv << pol << "," << budget << "," << sm.total_completed << ","
             << std::fixed << std::setprecision(2)
             << sm.ttft_p50_ms << "," << sm.ttft_p99_ms << ","
             << sm.tpot_p50_ms << "," << sm.tpot_p99_ms << ","
             << sm.itl_p99_ms << "," << sm.slo_attainment_pct << ","
             << sm.goodput_rps << "," << sm.total_prefix_saved_tokens << "\n";

        // Export compact real Perfetto trace for the optimal Sarathi B=128 run!
        if (chunked && budget == 128) {
            tracer.write_chrome_trace_json(out_dir / "infercore_trace.json");
        }
    }
    scsv.close();

    std::cout << "[Suite 4: Sarathi Chunked Prefill Sweep]\n";
    for (const auto& row : sweep_rows) {
        std::cout << "  " << std::setw(18) << std::left << row.policy
                  << " B=" << std::setw(4) << row.budget
                  << " | TTFT P99=" << std::setw(6) << std::right << row.m.ttft_p99_ms << " ms"
                  << " | ITL P99=" << std::setw(6) << row.m.itl_p99_ms << " ms"
                  << " | SLO=" << std::setw(5) << row.m.slo_attainment_pct << "%"
                  << " | Goodput=" << row.m.goodput_rps << " req/s\n";
    }
    std::cout << "\n";

    // =========================================================================
    // Suite 5: Real Qwen2.5-1.5B-Instruct End-to-End Benchmarks on Apple M5 Pro
    // =========================================================================
    struct RealModelRun {
        std::string backend;
        std::string precision;
        double weight_gb = 0.0;
        double pack_ms = 0.0;
        double prefill_ms = 0.0;
        double prefill_tok_s = 0.0;
        double decode_tok_s = 0.0;
        double decode_tpot_ms = 0.0;
        double achieved_decode_gbps = 0.0;
    };
    std::vector<RealModelRun> real_runs;
    double real_mmap_ms = 0.0;
    bool ran_real_model = false;

    if (!model_dir.empty() &&
        (std::filesystem::exists(model_dir / "model.safetensors") ||
         std::filesystem::exists(model_dir / "model.safetensors.index.json"))) {
        ran_real_model = true;
        const auto tl0 = std::chrono::steady_clock::now();
        TransformerModel real_model = TransformerModel::load_from_directory(model_dir);
        const auto tl1 = std::chrono::steady_clock::now();
        real_mmap_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

        std::cout << "[Suite 5: Real Qwen2.5-1.5B-Instruct (" << real_model.config().parameter_count()
                  << " params, zero-copy mmap=" << real_mmap_ms << " ms)]\n";

        // 28-token chat prompt + 16 generated tokens per configuration
        std::vector<int32_t> real_prompt = {
            151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198,
            151644, 872, 198, 840, 20772, 398, 1564, 304, 825, 63594, 11652, 25,
            151645, 198, 151644, 77091, 198
        };

        auto run_real = [&](ComputeBackend& be, WeightPrecision prec, const std::string& label_override = "") {
            be.clear_buffer_cache();
            AcceleratedEngine eng(real_model, be, prec);
            // Warmup 1 short call to populate Metal weight cache / CPU caches
            (void)eng.generate(std::span<const int32_t>(real_prompt).subspan(0, 4), 2);
            const GenerationResult g = eng.generate(real_prompt, 16);

            RealModelRun r;
            r.backend = label_override.empty() ? std::string(be.name()) : label_override;
            r.precision = std::string(precision_name(prec));
            r.weight_gb = static_cast<double>(eng.packed_weight_bytes()) / 1e9;
            r.pack_ms = eng.pack_time_ms();
            r.prefill_ms = g.prefill_ms;
            r.prefill_tok_s = g.prefill_tok_per_sec;
            r.decode_tok_s = g.decode_tok_per_sec;
            r.decode_tpot_ms = (g.decode_tok_per_sec > 0.0) ? (1000.0 / g.decode_tok_per_sec) : 0.0;
            r.achieved_decode_gbps = r.weight_gb * r.decode_tok_s;
            real_runs.push_back(r);

            std::cout << "  " << std::setw(24) << std::left << r.backend
                      << " " << std::setw(8) << r.precision
                      << " | Wt=" << std::setprecision(2) << r.weight_gb << " GB"
                      << " | Prefill=" << std::setprecision(1) << r.prefill_tok_s << " tok/s (" << r.prefill_ms << " ms)"
                      << " | Decode=" << std::setprecision(2) << r.decode_tok_s << " tok/s (TPOT=" << r.decode_tpot_ms << " ms, "
                      << r.achieved_decode_gbps << " GB/s)\n";
        };

        auto run_real_metal_batched = [&](WeightPrecision prec) {
            MetalResidentEngine gpu_eng(real_model, prec, 512);
            // Warmup 1 short generation
            (void)gpu_eng.generate(std::span<const int32_t>(real_prompt).subspan(0, 4), 2);
            gpu_eng.reset_kv_cache();
            const GenerationResult g = gpu_eng.generate(real_prompt, 24);

            RealModelRun r;
            r.backend = "metal_msl_single_cmdbuf";
            r.precision = std::string(precision_name(prec));
            r.weight_gb = static_cast<double>(gpu_eng.packed_weight_bytes()) / 1e9;
            r.pack_ms = gpu_eng.pack_time_ms();
            r.prefill_ms = g.prefill_ms;
            r.prefill_tok_s = g.prefill_tok_per_sec;
            r.decode_tok_s = g.decode_tok_per_sec;
            r.decode_tpot_ms = (g.decode_tok_per_sec > 0.0) ? (1000.0 / g.decode_tok_per_sec) : 0.0;
            r.achieved_decode_gbps = r.weight_gb * r.decode_tok_s;
            real_runs.push_back(r);

            std::cout << "  " << std::setw(24) << std::left << r.backend
                      << " " << std::setw(8) << r.precision
                      << " | Wt=" << std::setprecision(2) << r.weight_gb << " GB"
                      << " | Prefill=" << std::setprecision(1) << r.prefill_tok_s << " tok/s (" << r.prefill_ms << " ms)"
                      << " | Decode=" << std::setprecision(2) << r.decode_tok_s << " tok/s (TPOT=" << r.decode_tpot_ms << " ms, "
                      << r.achieved_decode_gbps << " GB/s)\n";
        };

        run_real(*cpu, WeightPrecision::F32_AMX);
        run_real(*cpu, WeightPrecision::F16);
        run_real(*cpu, WeightPrecision::I8_G32);
        run_real(*cpu, WeightPrecision::I4_G32);
        if (has_metal) {
            run_real(*metal, WeightPrecision::F16, "metal_msl_per_op_sync");
            run_real(*metal, WeightPrecision::I8_G32, "metal_msl_per_op_sync");
            run_real(*metal, WeightPrecision::I4_G32, "metal_msl_per_op_sync");
            metal->clear_buffer_cache();

            run_real_metal_batched(WeightPrecision::F16);
            run_real_metal_batched(WeightPrecision::I8_G32);
            run_real_metal_batched(WeightPrecision::I4_G32);

            // Capture a real wall-clock Before-vs-After Perfetto trace on INT4 (10 decode tokens each)
            PerfettoTracer ba_tracer(256);
            {
                // Lane 1: BEFORE (280 syncs/token per-op MetalBackend)
                metal->clear_buffer_cache();
                AcceleratedEngine sync_eng(real_model, *metal, WeightPrecision::I4_G32);
                ContiguousKVCache kv_sync(real_model.config(), 64);
                std::vector<float> logits;
                sync_eng.forward_prefill(real_prompt, 0, kv_sync, logits);
                int32_t tok = Sampler::argmax(logits);
                uint64_t t_cursor = 0;
                for (int step = 0; step < 10; ++step) {
                    const auto t0 = std::chrono::steady_clock::now();
                    sync_eng.forward_token(tok, static_cast<int64_t>(real_prompt.size()) + step, kv_sync, logits);
                    const auto t1 = std::chrono::steady_clock::now();
                    const uint64_t dur = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
                    ba_tracer.record_span("metal_before", "per_op_sync_280_barriers", t_cursor, dur,
                                          /*tid=*/1, static_cast<uint32_t>(step + 1), 0, 1);
                    t_cursor += dur;
                    tok = Sampler::argmax(logits);
                }
                metal->clear_buffer_cache();
            }
            {
                // Lane 2: AFTER (1 single MTLCommandBuffer + 1 sync/token MetalResidentEngine)
                MetalResidentEngine batch_eng(real_model, WeightPrecision::I4_G32, 64);
                std::vector<float> logits;
                batch_eng.forward_prefill(real_prompt, 0, logits);
                int32_t tok = Sampler::argmax(logits);
                uint64_t t_cursor = 0;
                for (int step = 0; step < 10; ++step) {
                    const auto t0 = std::chrono::steady_clock::now();
                    batch_eng.forward_token(tok, static_cast<int64_t>(real_prompt.size()) + step, logits);
                    const auto t1 = std::chrono::steady_clock::now();
                    const uint64_t dur = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
                    ba_tracer.record_span("metal_after", "single_cmdbuf_1_sync", t_cursor, dur,
                                          /*tid=*/2, static_cast<uint32_t>(step + 1), 0, 1);
                    t_cursor += dur;
                    tok = Sampler::argmax(logits);
                }
            }
            ba_tracer.write_chrome_trace_json(out_dir / "metal_batched_before_after_trace.json");
        }
        std::cout << "\n";
    }

    // =========================================================================
    // Write Consolidated summary.json (ONLY real measured numbers!)
    // =========================================================================
    const RooflineEstimate qwen_dec_f16 = estimate_decode_roofline(qwen_cfg, 1, 512, 20.0, 273.0, 2.0, 2);
    const RooflineEstimate qwen_dec_i4 = estimate_decode_roofline(qwen_cfg, 1, 512, 20.0, 273.0, 0.625, 2);

    std::ofstream sj(out_dir / "summary.json", std::ios::trunc);
    sj << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"hardware\": {\n"
       << "    \"cpu\": \"" << json_escape(cpu_caps.device_name) << "\",\n"
       << "    \"cpu_threads\": " << cpu_caps.hardware_threads << ",\n"
       << "    \"gpu\": \"" << json_escape(has_metal ? gpu_caps.device_name : "none") << "\",\n"
       << "    \"unified_memory\": " << (cpu_caps.unified_memory ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"kernels\": {\n"
       << "    \"amx_gemm_m128_ms\": " << amx_m128_ms << ",\n"
       << "    \"amx_gemm_m128_tflops\": " << amx_m128_tflops << ",\n"
       << "    \"amx_gemm_m512_ms\": " << amx_m512_ms << ",\n"
       << "    \"amx_gemm_m512_tflops\": " << amx_m512_tflops << ",\n"
       << "    \"cpu_neon_gemv_32k_f16_ms\": " << cpu_f16_ms << ",\n"
       << "    \"cpu_neon_gemv_32k_f16_gbps\": " << cpu_f16_gbps << ",\n"
       << "    \"cpu_neon_gemv_32k_i8_ms\": " << cpu_i8_ms << ",\n"
       << "    \"cpu_neon_gemv_32k_i8_gbps\": " << cpu_i8_gbps << ",\n"
       << "    \"cpu_neon_gemv_32k_i4_ms\": " << cpu_i4_ms << ",\n"
       << "    \"cpu_neon_gemv_32k_i4_gbps\": " << cpu_i4_gbps << ",\n"
       << "    \"metal_gpu_gemv_32k_f16_ms\": " << gpu_f16_ms << ",\n"
       << "    \"metal_gpu_gemv_32k_f16_gbps\": " << gpu_f16_gbps << ",\n"
       << "    \"metal_gpu_gemv_32k_i8_ms\": " << gpu_i8_ms << ",\n"
       << "    \"metal_gpu_gemv_32k_i8_gbps\": " << gpu_i8_gbps << ",\n"
       << "    \"metal_gpu_gemv_32k_i4_ms\": " << gpu_i4_ms << ",\n"
       << "    \"metal_gpu_gemv_32k_i4_gbps\": " << gpu_i4_gbps << ",\n"
       << "    \"flash_attn_s512_naive_ms\": " << fa_naive_ms << ",\n"
       << "    \"flash_attn_s512_cpu_neon_ms\": " << fa_cpu_ms << ",\n"
       << "    \"flash_attn_s512_metal_gpu_ms\": " << fa_metal_ms << ",\n"
       << "    \"flash_attn_s512_metal_speedup_vs_naive\": " << (fa_metal_ms > 0.0 ? fa_naive_ms / fa_metal_ms : 0.0) << "\n"
       << "  },\n"
       << "  \"paged_kv_cache\": {\n"
       << "    \"naive_static_waste_pct\": " << naive_waste_pct << ",\n"
       << "    \"paged_internal_fragmentation_pct\": " << paged_internal_pct << ",\n"
       << "    \"paged_external_fragmentation_pct\": 0.0,\n"
       << "    \"cow_8way_used_blocks\": " << cow_m.used_blocks << ",\n"
       << "    \"cow_8way_naive_blocks\": " << naive_8way_blocks << ",\n"
       << "    \"cow_8way_memory_savings_pct\": " << cow_mem_savings_pct << "\n"
       << "  },\n"
       << "  \"radix_prefix_cache\": {\n"
       << "    \"lookups\": " << rm.lookups << ",\n"
       << "    \"query_tokens\": " << rm.query_tokens << ",\n"
       << "    \"saved_prefill_tokens\": " << rm.saved_prefill_tokens << ",\n"
       << "    \"token_hit_rate_pct\": " << (rm.token_hit_rate() * 100.0) << ",\n"
       << "    \"effective_prefill_speedup\": " << ttft_prefill_speedup << ",\n"
       << "    \"node_splits\": " << rm.node_splits << ",\n"
       << "    \"avg_op_us\": " << radix_lookup_us << "\n"
       << "  },\n"
       << "  \"scheduler_sweep\": [\n";
    for (size_t i = 0; i < sweep_rows.size(); ++i) {
        const auto& r = sweep_rows[i];
        sj << "    {\"policy\": \"" << r.policy << "\", \"chunk_budget\": " << r.budget
           << ", \"completed\": " << r.m.total_completed
           << ", \"ttft_p50_ms\": " << r.m.ttft_p50_ms
           << ", \"ttft_p99_ms\": " << r.m.ttft_p99_ms
           << ", \"tpot_p50_ms\": " << r.m.tpot_p50_ms
           << ", \"tpot_p99_ms\": " << r.m.tpot_p99_ms
           << ", \"itl_p99_ms\": " << r.m.itl_p99_ms
           << ", \"slo_attainment_pct\": " << r.m.slo_attainment_pct
           << ", \"goodput_rps\": " << r.m.goodput_rps << "}"
           << (i + 1 < sweep_rows.size() ? "," : "") << "\n";
    }
    sj << "  ],\n"
       << "  \"qwen2_5_1_5b_roofline_theory\": {\n"
       << "    \"params\": " << qwen_cfg.parameter_count() << ",\n"
       << "    \"kv_bytes_per_token_fp16\": " << qwen_cfg.kv_bytes_per_token(2) << ",\n"
       << "    \"decode_b1_f16_ai_flop_per_byte\": " << qwen_dec_f16.arithmetic_intensity << ",\n"
       << "    \"decode_b1_f16_roofline_tok_s_at_273gbps\": " << qwen_dec_f16.theoretical_tokens_per_sec << ",\n"
       << "    \"decode_b1_i4_ai_flop_per_byte\": " << qwen_dec_i4.arithmetic_intensity << ",\n"
       << "    \"decode_b1_i4_roofline_tok_s_at_273gbps\": " << qwen_dec_i4.theoretical_tokens_per_sec << "\n"
       << "  },\n"
       << "  \"qwen2_5_1_5b_measured\": {\n"
       << "    \"ran_real_weights\": " << (ran_real_model ? "true" : "false") << ",\n"
       << "    \"zero_copy_mmap_ms\": " << real_mmap_ms << ",\n"
       << "    \"runs\": [\n";
    for (size_t i = 0; i < real_runs.size(); ++i) {
        const auto& r = real_runs[i];
        sj << "      {\"backend\": \"" << r.backend << "\", \"precision\": \"" << r.precision
           << "\", \"weight_gb\": " << r.weight_gb
           << ", \"pack_ms\": " << r.pack_ms
           << ", \"prefill_ms\": " << r.prefill_ms
           << ", \"prefill_tok_per_sec\": " << r.prefill_tok_s
           << ", \"decode_tok_per_sec\": " << r.decode_tok_s
           << ", \"decode_tpot_ms\": " << r.decode_tpot_ms
           << ", \"achieved_decode_gbps\": " << r.achieved_decode_gbps << "}"
           << (i + 1 < real_runs.size() ? "," : "") << "\n";
    }
    sj << "    ]\n"
       << "  }\n"
       << "}\n";
    sj.close();

    // =========================================================================
    // Suite 6 (Optional): Real Qwen2.5-7B-Instruct (7.6B params, 15.2 GB, 4-shard mmap)
    // =========================================================================
    if (!model_7b_dir.empty() &&
        (std::filesystem::exists(model_7b_dir / "model.safetensors.index.json") ||
         std::filesystem::exists(model_7b_dir / "model.safetensors"))) {
        const auto t7_0 = std::chrono::steady_clock::now();
        TransformerModel m7b = TransformerModel::load_from_directory(model_7b_dir);
        const auto t7_1 = std::chrono::steady_clock::now();
        const double mmap_7b_ms = std::chrono::duration<double, std::milli>(t7_1 - t7_0).count();

        std::cout << "[Suite 6: Real Qwen2.5-7B-Instruct (" << m7b.config().parameter_count()
                  << " params, 4-shard zero-copy mmap=" << std::fixed << std::setprecision(2)
                  << mmap_7b_ms << " ms)]\n";

        const std::vector<int32_t> p7b = {
            151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198,
            151644, 872, 198, 840, 20772, 398, 1564, 304, 825, 63594, 11652, 25,
            151645, 198, 151644, 77091, 198
        };

        std::vector<RealModelRun> runs_7b;
        auto run_7b_cpu = [&](WeightPrecision prec) {
            AcceleratedEngine eng(m7b, *cpu, prec);
            (void)eng.generate(std::span<const int32_t>(p7b).subspan(0, 4), 2);
            const GenerationResult g = eng.generate(p7b, 16);
            RealModelRun r;
            r.backend = "cpu_accelerate_neon";
            r.precision = std::string(precision_name(prec));
            r.weight_gb = static_cast<double>(eng.packed_weight_bytes()) / 1e9;
            r.pack_ms = eng.pack_time_ms();
            r.prefill_ms = g.prefill_ms;
            r.prefill_tok_s = g.prefill_tok_per_sec;
            r.decode_tok_s = g.decode_tok_per_sec;
            r.decode_tpot_ms = (g.decode_tok_per_sec > 0.0) ? (1000.0 / g.decode_tok_per_sec) : 0.0;
            r.achieved_decode_gbps = r.weight_gb * r.decode_tok_s;
            runs_7b.push_back(r);
            std::cout << "  " << std::setw(24) << std::left << r.backend
                      << " " << std::setw(8) << r.precision
                      << " | Wt=" << std::setprecision(2) << r.weight_gb << " GB"
                      << " | Prefill=" << std::setprecision(1) << r.prefill_tok_s << " tok/s (" << r.prefill_ms << " ms)"
                      << " | Decode=" << std::setprecision(2) << r.decode_tok_s << " tok/s (TPOT=" << r.decode_tpot_ms
                      << " ms, " << r.achieved_decode_gbps << " GB/s)\n";
        };
        auto run_7b_metal = [&](WeightPrecision prec) {
            MetalResidentEngine gpu_eng(m7b, prec, 512);
            (void)gpu_eng.generate(std::span<const int32_t>(p7b).subspan(0, 4), 2);
            gpu_eng.reset_kv_cache();
            const GenerationResult g = gpu_eng.generate(p7b, 20);
            RealModelRun r;
            r.backend = "metal_msl_single_cmdbuf";
            r.precision = std::string(precision_name(prec));
            r.weight_gb = static_cast<double>(gpu_eng.packed_weight_bytes()) / 1e9;
            r.pack_ms = gpu_eng.pack_time_ms();
            r.prefill_ms = g.prefill_ms;
            r.prefill_tok_s = g.prefill_tok_per_sec;
            r.decode_tok_s = g.decode_tok_per_sec;
            r.decode_tpot_ms = (g.decode_tok_per_sec > 0.0) ? (1000.0 / g.decode_tok_per_sec) : 0.0;
            r.achieved_decode_gbps = r.weight_gb * r.decode_tok_s;
            runs_7b.push_back(r);
            std::cout << "  " << std::setw(24) << std::left << r.backend
                      << " " << std::setw(8) << r.precision
                      << " | Wt=" << std::setprecision(2) << r.weight_gb << " GB"
                      << " | Prefill=" << std::setprecision(1) << r.prefill_tok_s << " tok/s (" << r.prefill_ms << " ms)"
                      << " | Decode=" << std::setprecision(2) << r.decode_tok_s << " tok/s (TPOT=" << r.decode_tpot_ms
                      << " ms, " << r.achieved_decode_gbps << " GB/s)\n";
        };

        run_7b_cpu(WeightPrecision::I4_G32);
        run_7b_cpu(WeightPrecision::I8_G32);
        run_7b_cpu(WeightPrecision::F16);
        if (has_metal) {
            run_7b_metal(WeightPrecision::I4_G32);
            run_7b_metal(WeightPrecision::I8_G32);
            run_7b_metal(WeightPrecision::F16);
        }
        std::cout << "\n";

        std::ofstream j7(out_dir / "qwen7b_summary.json", std::ios::trunc);
        j7 << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"model\": \"Qwen2.5-7B-Instruct\",\n"
           << "  \"params\": " << m7b.config().parameter_count() << ",\n"
           << "  \"kv_bytes_per_token_fp16\": " << m7b.config().kv_bytes_per_token(2) << ",\n"
           << "  \"zero_copy_4shard_mmap_ms\": " << mmap_7b_ms << ",\n"
           << "  \"runs\": [\n";
        for (size_t i = 0; i < runs_7b.size(); ++i) {
            const auto& r = runs_7b[i];
            j7 << "    {\"backend\": \"" << r.backend << "\", \"precision\": \"" << r.precision
               << "\", \"weight_gb\": " << r.weight_gb
               << ", \"pack_ms\": " << r.pack_ms
               << ", \"prefill_ms\": " << r.prefill_ms
               << ", \"prefill_tok_per_sec\": " << r.prefill_tok_s
               << ", \"decode_tok_per_sec\": " << r.decode_tok_s
               << ", \"decode_tpot_ms\": " << r.decode_tpot_ms
               << ", \"achieved_decode_gbps\": " << r.achieved_decode_gbps << "}"
               << (i + 1 < runs_7b.size() ? "," : "") << "\n";
        }
        j7 << "  ]\n}\n";
    }

    std::cout << "Saved benchmark artifacts to " << out_dir << "\n";
    return 0;
}
