#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

#include "infercore/kv_cache.hpp"
#include "infercore/radix_cache.hpp"
#include "infercore/telemetry.hpp"

namespace infercore {

/// Lifecycle state of an inference request inside ContinuousBatchScheduler.
enum class RequestState : uint8_t {
    Waiting = 0,
    RunningPrefill = 1,
    RunningDecode = 2,
    Swapped = 3,
    Finished = 4,
};

/// Scheduler tuning parameters (supports Sarathi chunked prefill vs unchunked baseline).
struct SchedulerConfig {
    size_t max_num_batched_tokens = 256;   // Token budget B per forward iteration
    size_t max_running_sequences = 64;
    bool enable_chunked_prefill = true;    // False => atomic full-prompt prefill (causes decode stalls)
    bool enable_prefix_cache = true;       // True => query/insert RadixPrefixCache
    PreemptionPolicy preemption_policy = PreemptionPolicy::SwapToHostRam;
    double ttft_slo_ms = 250.0;            // Joint SLO: Time-To-First-Token target
    double tpot_slo_ms = 50.0;             // Joint SLO: Mean Time-Per-Output-Token target
};

/// Single user request tracked through prefill chunks and autoregressive decode iterations.
struct InferenceRequest {
    SequenceId id = 0;
    std::vector<int32_t> prompt_tokens;
    int32_t max_new_tokens = 32;

    RequestState state = RequestState::Waiting;
    size_t prompt_tokens_computed = 0;
    size_t prefix_cache_hit_tokens = 0;
    RadixNodeHandle pinned_prefix_handle = kInvalidRadixHandle;
    std::vector<int32_t> output_tokens;

    double arrival_time_ms = 0.0;
    double first_token_time_ms = -1.0;
    double completion_time_ms = -1.0;
    std::vector<double> token_timestamps_ms;  // Includes first token + every subsequent decode token

    [[nodiscard]] size_t target_prefill_tokens() const noexcept {
        return prompt_tokens.size() + output_tokens.size();
    }
    [[nodiscard]] size_t uncomputed_prompt_tokens() const noexcept {
        const size_t target = target_prefill_tokens();
        return (target > prompt_tokens_computed) ? (target - prompt_tokens_computed) : 0;
    }
    [[nodiscard]] double ttft_ms() const noexcept {
        return (first_token_time_ms >= arrival_time_ms) ? (first_token_time_ms - arrival_time_ms) : 0.0;
    }
    [[nodiscard]] double mean_tpot_ms() const noexcept {
        if (token_timestamps_ms.size() < 2) return 0.0;
        return (token_timestamps_ms.back() - token_timestamps_ms.front()) /
               static_cast<double>(token_timestamps_ms.size() - 1);
    }
};

/// One prefill chunk scheduled inside a mixed Sarathi iteration.
struct ScheduledPrefillChunk {
    SequenceId seq_id = 0;
    size_t start_pos = 0;
    size_t chunk_len = 0;
    bool is_final_chunk = false;  // True => emits the request's first output token
};

/// One active decode token scheduled inside a mixed iteration.
struct ScheduledDecodeItem {
    SequenceId seq_id = 0;
    size_t position = 0;
};

/// Output of one iteration-level scheduling decision (piggybacks prefill chunks alongside decodes).
struct ScheduledBatch {
    uint64_t step_id = 0;
    std::vector<ScheduledDecodeItem> decodes;
    std::vector<ScheduledPrefillChunk> prefill_chunks;
    size_t total_decode_tokens = 0;
    size_t total_prefill_tokens = 0;
    size_t total_batched_tokens = 0;
    size_t preemptions_triggered = 0;
    size_t radix_blocks_evicted = 0;

    [[nodiscard]] bool empty() const noexcept { return total_batched_tokens == 0; }
};

/// Aggregated latency, throughput, and joint-SLO Goodput telemetry.
struct SchedulerMetrics {
    uint64_t total_submitted = 0;
    uint64_t total_completed = 0;
    size_t waiting_count = 0;
    size_t running_count = 0;
    size_t swapped_count = 0;

    uint64_t total_steps = 0;
    uint64_t total_prefill_tokens = 0;
    uint64_t total_decode_tokens = 0;
    uint64_t total_prefix_saved_tokens = 0;
    uint64_t total_preemptions = 0;

    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double ttft_p99_ms = 0.0;
    double tpot_p50_ms = 0.0;
    double tpot_p95_ms = 0.0;
    double tpot_p99_ms = 0.0;
    double itl_p99_ms = 0.0;        // 99th-percentile single inter-token latency (detects decode stalls!)

    uint64_t slo_compliant_requests = 0;
    double slo_attainment_pct = 0.0;
    double elapsed_sec = 0.0;
    double goodput_rps = 0.0;
    double output_tokens_per_sec = 0.0;
};

/// Iteration-level continuous batching scheduler with Sarathi chunked prefill,
/// Radix-Tree prefix cache admission, PagedKVCache memory pressure preemption,
/// and joint TTFT/TPOT Goodput tracking.
class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(PagedKVCache& kv_cache,
                             RadixPrefixCache* radix_cache,
                             SchedulerConfig config,
                             PerfettoTracer* tracer = nullptr);

    /// Enqueue a new inference request arriving at `arrival_time_ms`.
    SequenceId submit_request(std::vector<int32_t> prompt_tokens,
                              int32_t max_new_tokens,
                              double arrival_time_ms);

    /// Compute the next iteration-level batch mixing active decodes and prefill chunks
    /// subject to `max_num_batched_tokens` and available PagedKVCache physical blocks.
    [[nodiscard]] ScheduledBatch schedule_step(double now_ms);

    /// Commit completion of a scheduled step at `step_end_ms`, updating sequence progress,
    /// Radix prefix cache insertions, KV block reclamation, and TTFT/TPOT/Goodput metrics.
    void complete_step(const ScheduledBatch& batch,
                       double step_end_ms,
                       const std::unordered_map<SequenceId, int32_t>& sampled_tokens = {});

    [[nodiscard]] bool has_pending_work() const noexcept;
    [[nodiscard]] const InferenceRequest& request(SequenceId id) const { return requests_.at(id); }
    [[nodiscard]] SchedulerMetrics metrics() const;
    [[nodiscard]] const SchedulerConfig& config() const noexcept { return config_; }

private:
    bool ensure_kv_capacity_for(SequenceId target_seq,
                                int64_t tokens_needed,
                                size_t min_preemptable_decode_idx,
                                size_t& radix_evicted,
                                size_t& preemptions);
    bool ensure_free_blocks(size_t blocks_needed,
                            SequenceId protected_seq,
                            size_t min_preemptable_decode_idx,
                            size_t& radix_evicted,
                            size_t& preemptions);
    void preempt_request(SequenceId victim_id, size_t& preemptions);
    void release_request_resources(InferenceRequest& req);

    PagedKVCache& kv_cache_;
    RadixPrefixCache* radix_cache_ = nullptr;
    SchedulerConfig config_;
    PerfettoTracer* tracer_ = nullptr;

    SequenceId next_seq_id_ = 1;
    uint64_t step_counter_ = 0;

    std::unordered_map<SequenceId, InferenceRequest> requests_;
    std::deque<SequenceId> waiting_queue_;
    std::vector<SequenceId> running_decode_;
    std::vector<SequenceId> running_prefill_;
    std::deque<SequenceId> swapped_queue_;

    uint64_t total_completed_ = 0;
    uint64_t total_prefill_tokens_ = 0;
    uint64_t total_decode_tokens_ = 0;
    uint64_t total_prefix_saved_tokens_ = 0;
    uint64_t total_preemptions_ = 0;
    double first_arrival_ms_ = -1.0;
    double last_completion_ms_ = 0.0;

    std::vector<double> ttft_samples_ms_;
    std::vector<double> tpot_samples_ms_;
    std::vector<double> itl_samples_ms_;
    uint64_t slo_compliant_count_ = 0;
};

}  // namespace infercore
