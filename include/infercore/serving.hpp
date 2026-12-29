#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "infercore/engine.hpp"
#include "infercore/http_server.hpp"
#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/scheduler.hpp"
#include "infercore/telemetry.hpp"

namespace infercore {

/// Configuration for the live continuous-batching serving runtime.
struct ServingConfig {
    std::string model_name = "infercore";
    std::string backend_name = "cpu";
    size_t kv_num_blocks = 256;
    int64_t kv_block_size = 16;
    double radix_cost_weight = 4.0;
    SchedulerConfig scheduler;
};

/// Result returned for a single token-level request served through ContinuousServingRuntime.
struct TokenCompletionResult {
    SequenceId seq_id = 0;
    std::vector<int32_t> output_tokens;
    size_t prompt_tokens = 0;
    size_t prefix_cache_hit_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
};

/// Live multi-user continuous-batching serving runtime wiring:
///   Concurrent HTTP/client threads -> Sarathi ContinuousBatchScheduler
///                                  -> RadixPrefixCache (zero-copy prefix reuse)
///                                  -> PagedKVCache (physical KV blocks + CoW + preemption)
///                                  -> AcceleratedEngine::forward_mixed_batch_paged
///                                  -> Lock-free PerfettoTracer & /inferz telemetry.
class ContinuousServingRuntime {
public:
    ContinuousServingRuntime(const AcceleratedEngine& engine,
                             ServingConfig config = {},
                             PerfettoTracer* tracer = nullptr);
    ~ContinuousServingRuntime();

    ContinuousServingRuntime(const ContinuousServingRuntime&) = delete;
    ContinuousServingRuntime& operator=(const ContinuousServingRuntime&) = delete;

    /// Start the dedicated background continuous-batching scheduler & execution loop.
    void start();

    /// Gracefully stop the background loop, waking any pending callers, and join the thread.
    void stop();

    [[nodiscard]] bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

    /// Thread-safe token-level submission: blocks the caller until all tokens are generated
    /// while concurrently batching with all other in-flight requests on the PagedKVCache.
    [[nodiscard]] TokenCompletionResult submit_tokens_and_wait(std::vector<int32_t> prompt_tokens,
                                                               int32_t max_new_tokens,
                                                               const SamplingParams& params = {});

    /// Thread-safe OpenAI `/v1/completions` handler adapter.
    [[nodiscard]] CompletionResponse handle_completion(const CompletionRequest& req);

    /// Thread-safe live `/inferz` snapshot of KV, Radix, Scheduler, and Roofline metrics.
    [[nodiscard]] InferzSnapshot snapshot() const;

    /// Total number of mixed Sarathi steps that batched >= 2 concurrent sequences together.
    [[nodiscard]] uint64_t multi_seq_batched_steps() const noexcept {
        return multi_seq_steps_.load(std::memory_order_acquire);
    }

private:
    struct RequestSlot {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        TokenCompletionResult result;
        std::string error;
    };

    struct PendingIngress {
        std::vector<int32_t> prompt_tokens;
        int32_t max_new_tokens = 16;
        SamplingParams params;
        std::chrono::steady_clock::time_point submit_tp;
        std::shared_ptr<RequestSlot> slot;
    };

    struct ActiveState {
        SamplingParams params;
        Sampler sampler;
        std::chrono::steady_clock::time_point submit_tp;
        std::shared_ptr<RequestSlot> slot;

        ActiveState(const SamplingParams& p,
                    std::chrono::steady_clock::time_point tp,
                    std::shared_ptr<RequestSlot> s)
            : params(p), sampler(p.seed), submit_tp(tp), slot(std::move(s)) {}
    };

    void serving_loop();
    [[nodiscard]] double elapsed_ms() const noexcept;

    const AcceleratedEngine& engine_;
    ServingConfig config_;
    PerfettoTracer* tracer_ = nullptr;
    std::chrono::steady_clock::time_point epoch_;

    PagedKVCache kv_cache_;
    RadixPrefixCache radix_cache_;
    ContinuousBatchScheduler scheduler_;

    mutable std::mutex state_mu_;
    StepRooflineSample last_sample_;

    std::mutex ingress_mu_;
    std::condition_variable ingress_cv_;
    std::deque<PendingIngress> ingress_queue_;

    std::unordered_map<SequenceId, ActiveState> active_;
    std::atomic<uint64_t> next_cmpl_id_{1};
    std::atomic<uint64_t> multi_seq_steps_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread loop_thread_;
};

}  // namespace infercore
