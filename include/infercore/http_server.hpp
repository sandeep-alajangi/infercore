#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/scheduler.hpp"
#include "infercore/telemetry.hpp"

namespace infercore {

/// Live telemetry snapshot served by `/inferz` and `/inferz.json`.
struct InferzSnapshot {
    std::string model_name = "Qwen2.5-1.5B-Instruct";
    std::string backend_name = "metal_msl_gpu";
    KVCacheMetrics kv;
    RadixCacheMetrics radix;
    SchedulerMetrics scheduler;
    BottleneckDiagnosis roofline;
};

/// OpenAI-compatible completion request/response payloads for `POST /v1/completions`.
struct CompletionRequest {
    std::string model;
    std::string prompt;
    std::vector<int32_t> prompt_tokens;  // Optional exact token IDs (overrides byte-tokenized prompt)
    int32_t max_tokens = 32;
    float temperature = 0.0f;
};

struct CompletionResponse {
    std::string id = "cmpl-infercore-1";
    std::string model = "infercore";
    std::string text;
    int32_t prompt_tokens = 0;
    int32_t completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
};

/// Lightweight zero-dependency concurrent POSIX HTTP/1.1 server exposing:
///   - `GET  /healthz`        — Liveness probe
///   - `GET  /inferz`         — Live HTML profiling & roofline bottleneck dashboard
///   - `GET  /inferz.json`    — Structured JSON metrics for dashboards/alerts
///   - `GET  /trace.json`     — Chrome/Perfetto Trace Event JSON stream
///   - `POST /v1/completions` — Concurrent OpenAI-compatible completion endpoint
class InferzHttpServer {
public:
    using SnapshotProvider = std::function<InferzSnapshot()>;
    using CompletionHandler = std::function<CompletionResponse(const CompletionRequest&)>;

    InferzHttpServer(SnapshotProvider snapshot_provider,
                     CompletionHandler completion_handler,
                     PerfettoTracer* tracer = nullptr,
                     size_t num_workers = 8);
    ~InferzHttpServer();

    InferzHttpServer(const InferzHttpServer&) = delete;
    InferzHttpServer& operator=(const InferzHttpServer&) = delete;

    /// Bind and begin serving on `host:port` (pass `port = 0` for an ephemeral OS port).
    void start(const std::string& host = "127.0.0.1", uint16_t port = 8080);

    /// Gracefully stop the accept loop and join all worker threads.
    void stop();

    [[nodiscard]] bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }

    /// Format a snapshot as JSON or HTML (also useful for offline rendering & tests).
    [[nodiscard]] static std::string render_inferz_json(const InferzSnapshot& snap);
    [[nodiscard]] static std::string render_inferz_html(const InferzSnapshot& snap);

private:
    void serve_loop();
    void worker_loop();
    void handle_client(int client_fd);

    SnapshotProvider snapshot_provider_;
    CompletionHandler completion_handler_;
    PerfettoTracer* tracer_ = nullptr;
    size_t num_workers_ = 8;

    int listen_fd_ = -1;
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread server_thread_;

    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    std::deque<int> conn_queue_;
    bool workers_stop_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace infercore
