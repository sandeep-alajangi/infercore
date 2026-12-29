#include "test_harness.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"
#include "infercore/http_server.hpp"
#include "infercore/json_min.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/scheduler.hpp"
#include "infercore/telemetry.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

namespace {

std::string http_exchange(uint16_t port, const std::string& raw_request) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("test socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("test connect() failed");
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

std::vector<int32_t> make_prompt(int32_t base, size_t len) {
    std::vector<int32_t> v(len);
    for (size_t i = 0; i < len; ++i) v[i] = base + static_cast<int32_t>(i);
    return v;
}

// Simulated step execution time (ms): fixed weight-load latency + marginal compute per batched token.
double step_cost_ms(const ScheduledBatch& b) {
    return 10.0 + 0.12 * static_cast<double>(b.total_batched_tokens);
}

}  // namespace

INFERCORE_TEST(lock_free_spsc_ring_buffer_multithreaded_tsan) {
    constexpr uint64_t kCount = 50000;
    SpscRingBuffer<uint64_t, 1024> ring;
    std::atomic<uint64_t> checksum_prod{0};
    std::atomic<uint64_t> checksum_cons{0};
    std::atomic<uint64_t> order_errors{0};

    std::thread producer([&]() {
        uint64_t sum = 0;
        for (uint64_t i = 1; i <= kCount; ++i) {
            while (!ring.try_push(i)) {
                std::this_thread::yield();
            }
            sum += i;
        }
        checksum_prod.store(sum, std::memory_order_release);
    });

    std::thread consumer([&]() {
        uint64_t sum = 0;
        uint64_t expected = 1;
        uint64_t val = 0;
        while (expected <= kCount) {
            if (ring.try_pop(val)) {
                if (val != expected) {
                    order_errors.fetch_add(1, std::memory_order_relaxed);
                }
                sum += val;
                ++expected;
            } else {
                std::this_thread::yield();
            }
        }
        checksum_cons.store(sum, std::memory_order_release);
    });

    producer.join();
    consumer.join();

    EXPECT_EQ(order_errors.load(), 0u);
    EXPECT_EQ(checksum_prod.load(), checksum_cons.load());
    EXPECT_EQ(checksum_cons.load(), kCount * (kCount + 1) / 2);
}

INFERCORE_TEST(sarathi_chunked_prefill_eliminates_decode_itl_stalls) {
    const ModelConfig cfg = ModelConfig::tiny_test();

    auto run_workload = [&](bool enable_chunked_prefill) -> SchedulerMetrics {
        PagedKVCache kv(cfg, /*num_blocks=*/256, /*block_size=*/16);
        RadixPrefixCache radix(kv);
        PerfettoTracer tracer(512);

        SchedulerConfig scfg;
        scfg.enable_chunked_prefill = enable_chunked_prefill;
        scfg.max_num_batched_tokens = 128;  // Sarathi chunk budget
        scfg.max_running_sequences = 16;
        scfg.ttft_slo_ms = 500.0;
        scfg.tpot_slo_ms = 35.0;

        ContinuousBatchScheduler sched(kv, &radix, scfg, &tracer);

        // 4 short active decode users start at t=0, followed by 3 heavy 768-token prompts arriving mid-decode!
        double now_ms = 0.0;
        for (int i = 0; i < 4; ++i) {
            sched.submit_request(make_prompt(1000 * (i + 1), 32), /*max_new=*/24, now_ms);
        }

        int heavy_submitted = 0;
        int steps = 0;
        while (sched.has_pending_work() && steps < 500) {
            if (steps == 4 && heavy_submitted == 0) {
                for (int h = 0; h < 3; ++h) {
                    sched.submit_request(make_prompt(50000 + h * 2000, 768), /*max_new=*/8, now_ms);
                }
                heavy_submitted = 3;
            }
            ScheduledBatch b = sched.schedule_step(now_ms);
            if (b.empty()) break;
            now_ms += step_cost_ms(b);
            sched.complete_step(b, now_ms);
            ++steps;
        }
        return sched.metrics();
    };

    const SchedulerMetrics unchunked = run_workload(/*enable_chunked_prefill=*/false);
    const SchedulerMetrics chunked = run_workload(/*enable_chunked_prefill=*/true);

    std::cout << "  Unchunked ITL P99=" << unchunked.itl_p99_ms
              << " ms vs Sarathi Chunked ITL P99=" << chunked.itl_p99_ms
              << " ms (SLO attainment: " << unchunked.slo_attainment_pct
              << "% -> " << chunked.slo_attainment_pct << "%)\n";

    EXPECT_EQ(unchunked.total_completed, 7u);
    EXPECT_EQ(chunked.total_completed, 7u);
    // Chunked prefill caps per-step tokens to 128 (~25 ms/step) instead of stalling decodes behind 768-token spikes (~102 ms)!
    EXPECT_TRUE(chunked.itl_p99_ms < unchunked.itl_p99_ms * 0.5);
}

INFERCORE_TEST(roofline_bottleneck_classifier_and_perfetto_json) {
    // 1. Memory-bandwidth bound (low AI)
    StepRooflineSample mem_s;
    mem_s.step_flops = 3.0e9;
    mem_s.step_bytes = 3.0e9;  // AI = 1.0 FLOP/B < ridge ~73
    mem_s.kernel_time_ms = 12.0;
    mem_s.host_sched_time_ms = 0.5;
    mem_s.kv_pool_utilization = 0.40;
    EXPECT_EQ(classify_roofline_bottleneck(mem_s).classification,
              BottleneckClass::kMemoryBandwidthBound);

    // 2. Compute bound (high AI prefill)
    StepRooflineSample cmp_s = mem_s;
    cmp_s.step_flops = 500.0e9;
    cmp_s.step_bytes = 3.2e9;  // AI ~156 > ridge ~73
    EXPECT_EQ(classify_roofline_bottleneck(cmp_s).classification,
              BottleneckClass::kComputeBound);

    // 3. Host scheduler bound (>20% host overhead)
    StepRooflineSample host_s = mem_s;
    host_s.host_sched_time_ms = 8.0;  // 8 / 20 = 40%
    EXPECT_EQ(classify_roofline_bottleneck(host_s).classification,
              BottleneckClass::kHostSchedulerBound);

    // 4. KV capacity bound
    StepRooflineSample kv_s = mem_s;
    kv_s.kv_pool_utilization = 0.98;
    EXPECT_EQ(classify_roofline_bottleneck(kv_s).classification,
              BottleneckClass::kKvCapacityBound);

    // Perfetto tracer outputs valid parseable JSON with traceEvents array
    PerfettoTracer tracer(64);
    {
        ScopedTraceSpan sp(&tracer, "prefill", "chunk_0", 2, 1, 128, 4);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const std::string json_str = tracer.to_chrome_trace_json();
    const JsonValue parsed = parse_json(json_str);
    EXPECT_TRUE(parsed.contains("traceEvents"));
    EXPECT_TRUE(parsed.at("traceEvents").as_array().size() >= 4u);
}

INFERCORE_TEST(http_server_inferz_and_v1_completions_roundtrip) {
    PerfettoTracer tracer(64);
    tracer.record_span("decode", "step_1", 10, 500, 2, 1, 0, 8);

    InferzHttpServer server(
        []() {
            InferzSnapshot snap;
            snap.model_name = "Qwen2.5-1.5B-Instruct";
            snap.backend_name = "metal_msl_gpu";
            snap.kv.total_blocks = 512;
            snap.kv.used_blocks = 128;
            snap.kv.free_blocks = 384;
            snap.kv.pool_utilization = 0.25;
            snap.kv.internal_fragmentation = 0.025;
            snap.radix.cached_blocks = 64;
            snap.radix.lookups = 10;
            snap.radix.query_tokens = 1000;
            snap.radix.saved_prefill_tokens = 640;
            snap.scheduler.total_completed = 25;
            snap.scheduler.goodput_rps = 12.5;
            snap.roofline.classification = BottleneckClass::kMemoryBandwidthBound;
            snap.roofline.arithmetic_intensity = 1.8;
            snap.roofline.ridge_point = 73.2;
            return snap;
        },
        [](const CompletionRequest& req) {
            CompletionResponse resp;
            resp.id = "cmpl-test-42";
            resp.model = req.model.empty() ? "qwen2.5-1.5b" : req.model;
            resp.text = "Echo: " + req.prompt;
            resp.prompt_tokens = 4;
            resp.completion_tokens = 6;
            resp.ttft_ms = 14.2;
            resp.total_ms = 55.0;
            return resp;
        },
        &tracer);

    server.start("127.0.0.1", /*port=*/0);
    const uint16_t port = server.bound_port();
    EXPECT_TRUE(port > 0);

    // 1. GET /healthz
    const std::string health = http_exchange(port, "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n");
    EXPECT_TRUE(health.find("200 OK") != std::string::npos);
    EXPECT_TRUE(health.find("\"status\":\"ok\"") != std::string::npos);

    // 2. GET /inferz (HTML dashboard)
    const std::string html = http_exchange(port, "GET /inferz HTTP/1.1\r\nHost: localhost\r\n\r\n");
    EXPECT_TRUE(html.find("200 OK") != std::string::npos);
    EXPECT_TRUE(html.find("infercore /inferz Live Profiler") != std::string::npos);
    EXPECT_TRUE(html.find("kMemoryBandwidthBound") != std::string::npos);

    // 3. GET /inferz.json (valid JSON)
    const std::string jresp = http_exchange(port, "GET /inferz.json HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const size_t body_pos = jresp.find("\r\n\r\n");
    EXPECT_TRUE(body_pos != std::string::npos);
    const JsonValue snap_json = parse_json(jresp.substr(body_pos + 4));
    EXPECT_EQ(snap_json.at("model").as_string(), "Qwen2.5-1.5B-Instruct");
    EXPECT_NEAR(snap_json.at("radix_cache").at("token_hit_rate").as_double(), 0.64, 1e-4);

    // 4. POST /v1/completions
    const std::string payload = "{\"model\":\"qwen2.5-1.5b\",\"prompt\":\"Hello infercore\",\"max_tokens\":8}";
    const std::string post_req =
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(payload.size()) + "\r\n\r\n" + payload;
    const std::string cresp = http_exchange(port, post_req);
    const size_t cbody = cresp.find("\r\n\r\n");
    EXPECT_TRUE(cbody != std::string::npos);
    const JsonValue cjson = parse_json(cresp.substr(cbody + 4));
    EXPECT_EQ(cjson.at("choices").as_array()[0].at("text").as_string(), "Echo: Hello infercore");

    server.stop();
    EXPECT_TRUE(!server.is_running());
}

INFERCORE_TEST(scheduler_swap_livelock_and_recompute_preservation_regressions) {
    const ModelConfig cfg = ModelConfig::tiny_test();

    // 1. Tight 4-block pool under SwapToHostRam: 2 sequences each needing 3 blocks (16 prompt + 24 decode = 40 toks).
    //    Previously caused swap-in/preempt livelock! Now MUST complete both cleanly in bounded steps.
    {
        PagedKVCache kv(cfg, /*num_blocks=*/4, /*block_size=*/16);
        SchedulerConfig sc;
        sc.enable_chunked_prefill = true;
        sc.enable_prefix_cache = false;
        sc.max_num_batched_tokens = 64;
        sc.preemption_policy = PreemptionPolicy::SwapToHostRam;
        ContinuousBatchScheduler sched(kv, nullptr, sc);

        const SequenceId s1 = sched.submit_request(make_prompt(10, 16), /*max_new=*/24, 0.0);
        const SequenceId s2 = sched.submit_request(make_prompt(50, 16), /*max_new=*/24, 0.0);

        double now = 0.0;
        int steps = 0;
        while (sched.has_pending_work() && steps < 120) {
            ScheduledBatch b = sched.schedule_step(now);
            EXPECT_TRUE(!b.empty());
            now += 10.0;
            sched.complete_step(b, now);
            ++steps;
        }
        EXPECT_TRUE(!sched.has_pending_work());
        EXPECT_EQ(sched.metrics().total_completed, 2u);
        EXPECT_EQ(sched.request(s1).output_tokens.size(), 24u);
        EXPECT_EQ(sched.request(s2).output_tokens.size(), 24u);
        EXPECT_EQ(kv.free_block_count(), 4u);
    }

    // 2. Tight 3-block pool under PreemptionPolicy::Recompute:
    //    Verifies prompt_tokens remain immutable, output_tokens preserve exact count, and TTFT is not overwritten!
    {
        PagedKVCache kv(cfg, /*num_blocks=*/3, /*block_size=*/16);
        SchedulerConfig sc;
        sc.enable_chunked_prefill = true;
        sc.enable_prefix_cache = false;
        sc.max_num_batched_tokens = 64;
        sc.preemption_policy = PreemptionPolicy::Recompute;
        ContinuousBatchScheduler sched(kv, nullptr, sc);

        const auto p1 = make_prompt(100, 16);
        const auto p2 = make_prompt(200, 16);
        const SequenceId s1 = sched.submit_request(p1, /*max_new=*/20, 0.0);
        const SequenceId s2 = sched.submit_request(p2, /*max_new=*/20, 0.0);

        double now = 0.0;
        double s2_first_tok_seen = -1.0;
        int steps = 0;
        while (sched.has_pending_work() && steps < 150) {
            ScheduledBatch b = sched.schedule_step(now);
            EXPECT_TRUE(!b.empty());
            now += 10.0;
            sched.complete_step(b, now);
            if (s2_first_tok_seen < 0.0 && sched.request(s2).first_token_time_ms >= 0.0) {
                s2_first_tok_seen = sched.request(s2).first_token_time_ms;
            }
            ++steps;
        }
        EXPECT_TRUE(!sched.has_pending_work());
        EXPECT_TRUE(sched.metrics().total_preemptions > 0u);
        EXPECT_EQ(sched.metrics().total_completed, 2u);
        EXPECT_TRUE(sched.request(s1).prompt_tokens == p1);
        EXPECT_TRUE(sched.request(s2).prompt_tokens == p2);
        EXPECT_EQ(sched.request(s1).output_tokens.size(), 20u);
        EXPECT_EQ(sched.request(s2).output_tokens.size(), 20u);
        EXPECT_NEAR(sched.request(s2).first_token_time_ms, s2_first_tok_seen, 1e-6);
        EXPECT_EQ(kv.free_block_count(), 3u);
    }
}

INFERCORE_TEST(perfetto_multiproducer_http_hardening_and_engine_bounds_regressions) {
    // 1. Multi-producer PerfettoTracer stress test (TSan verified)
    {
        PerfettoTracer tracer(512);
        std::vector<std::thread> producers;
        for (uint32_t t = 0; t < 4; ++t) {
            producers.emplace_back([&tracer, t]() {
                for (uint32_t i = 0; i < 500; ++i) {
                    tracer.record_span("stress", "span", i * 10, 5, t + 1, i, 1, 1);
                }
            });
        }
        for (auto& th : producers) th.join();
        const std::string j = tracer.to_chrome_trace_json();
        EXPECT_TRUE(parse_json(j).at("traceEvents").as_array().size() > 10u);
    }

    // 2. HTTP hardening: Content-Length overflow -> 413, truncated body -> 400, XSS escaped in /inferz!
    {
        InferzHttpServer server(
            []() {
                InferzSnapshot s;
                s.model_name = "<script>alert(1)</script>";
                s.backend_name = "cpu&metal\"'";
                s.roofline.recommendation = "<img src=x onerror=alert(1)>";
                return s;
            },
            [](const CompletionRequest&) { return CompletionResponse{}; });
        server.start("127.0.0.1", 0);
        const uint16_t port = server.bound_port();

        // 2a. Oversized Content-Length -> 413
        const std::string r413 = http_exchange(
            port,
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999999999999\r\n\r\n{}");
        EXPECT_TRUE(r413.find("413 Payload Too Large") != std::string::npos);

        // 2b. Truncated body (Content-Length: 100 but only 5 bytes sent) -> 400
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
        const std::string partial =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{\"a\":";
        (void)::send(fd, partial.data(), partial.size(), 0);
        ::shutdown(fd, SHUT_WR);
        std::string r400;
        char buf[1024];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            r400.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        EXPECT_TRUE(r400.find("400 Bad Request") != std::string::npos);

        // 2c. XSS escaping in /inferz HTML
        const std::string html = http_exchange(port, "GET /inferz HTTP/1.1\r\nHost: localhost\r\n\r\n");
        EXPECT_TRUE(html.find("<script>") == std::string::npos);
        EXPECT_TRUE(html.find("&lt;script&gt;alert(1)&lt;/script&gt;") != std::string::npos);
        EXPECT_TRUE(html.find("&lt;img src=x onerror=alert(1)&gt;") != std::string::npos);

        server.stop();
    }

    // 3. AcceleratedEngine bounds checks on invalid token_id and pos >= max_seq_len
    {
        const ModelConfig cfg = ModelConfig::tiny_test();
        const TransformerModel m = TransformerModel::create_synthetic(cfg, 7);
        auto cpu = create_cpu_backend(2);
        AcceleratedEngine eng(m, *cpu, WeightPrecision::F32_AMX);
        ContiguousKVCache kv(cfg, 8);
        std::vector<float> logits;

        bool threw_tok = false;
        try { eng.forward_token(static_cast<int32_t>(cfg.vocab_size), 0, kv, logits); } catch (const std::out_of_range&) { threw_tok = true; }
        EXPECT_TRUE(threw_tok);

        bool threw_pos = false;
        try { eng.forward_token(1, 8, kv, logits); } catch (const std::out_of_range&) { threw_pos = true; }
        EXPECT_TRUE(threw_pos);

        bool threw_pref = false;
        const std::vector<int32_t> p = {1, 2, 3, 4};
        try { eng.forward_prefill(p, 6, kv, logits); } catch (const std::out_of_range&) { threw_pref = true; }
        EXPECT_TRUE(threw_pref);
    }
}

INFERCORE_TEST_MAIN()
