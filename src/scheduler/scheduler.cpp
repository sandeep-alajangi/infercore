#include "infercore/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infercore {

namespace {

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = p * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

}  // namespace

ContinuousBatchScheduler::ContinuousBatchScheduler(PagedKVCache& kv_cache,
                                                   RadixPrefixCache* radix_cache,
                                                   SchedulerConfig config,
                                                   PerfettoTracer* tracer)
    : kv_cache_(kv_cache),
      radix_cache_(radix_cache),
      config_(config),
      tracer_(tracer) {}

SequenceId ContinuousBatchScheduler::submit_request(std::vector<int32_t> prompt_tokens,
                                                    int32_t max_new_tokens,
                                                    double arrival_time_ms) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("submit_request requires non-empty prompt_tokens");
    }
    const SequenceId id = next_seq_id_++;
    InferenceRequest req;
    req.id = id;
    req.prompt_tokens = std::move(prompt_tokens);
    req.max_new_tokens = std::max<int32_t>(1, max_new_tokens);
    req.arrival_time_ms = arrival_time_ms;
    req.state = RequestState::Waiting;

    if (first_arrival_ms_ < 0.0 || arrival_time_ms < first_arrival_ms_) {
        first_arrival_ms_ = arrival_time_ms;
    }

    requests_.emplace(id, std::move(req));
    waiting_queue_.push_back(id);
    return id;
}

bool ContinuousBatchScheduler::has_pending_work() const noexcept {
    return !waiting_queue_.empty() || !running_decode_.empty() ||
           !running_prefill_.empty() || !swapped_queue_.empty();
}

bool ContinuousBatchScheduler::ensure_free_blocks(size_t blocks_needed,
                                                  SequenceId protected_seq,
                                                  size_t& radix_evicted,
                                                  size_t& preemptions) {
    if (kv_cache_.free_block_count() >= blocks_needed) {
        return true;
    }

    // 1. First reclaim unpinned cached blocks from RadixPrefixCache (zero wasted compute on live requests).
    if (radix_cache_ != nullptr) {
        const size_t deficit = blocks_needed - kv_cache_.free_block_count();
        radix_evicted += radix_cache_->evict(deficit);
    }
    if (kv_cache_.free_block_count() >= blocks_needed) {
        return true;
    }

    // 2. LIFO preemption: evict most-recently-admitted running sequence (preferring running_prefill_ then running_decode_).
    auto try_preempt_from = [&](std::vector<SequenceId>& vec) -> bool {
        while (kv_cache_.free_block_count() < blocks_needed && !vec.empty()) {
            // Find last element != protected_seq.
            auto it = vec.end();
            while (it != vec.begin()) {
                --it;
                if (*it != protected_seq) break;
            }
            if (*it == protected_seq) return false;

            const SequenceId victim_id = *it;
            vec.erase(it);
            InferenceRequest& victim = requests_.at(victim_id);
            if (radix_cache_ != nullptr && victim.pinned_prefix_handle != kInvalidRadixHandle) {
                radix_cache_->unpin(victim.pinned_prefix_handle);
                victim.pinned_prefix_handle = kInvalidRadixHandle;
            }
            kv_cache_.preempt_sequence(victim_id, config_.preemption_policy);
            ++preemptions;
            ++total_preemptions_;

            if (config_.preemption_policy == PreemptionPolicy::SwapToHostRam) {
                victim.state = RequestState::Swapped;
                swapped_queue_.push_front(victim_id);
            } else {
                // Recompute: prepend already-generated output tokens to prompt and re-queue for prefill!
                if (!victim.output_tokens.empty()) {
                    victim.prompt_tokens.insert(victim.prompt_tokens.end(),
                                                victim.output_tokens.begin(),
                                                victim.output_tokens.end());
                    victim.max_new_tokens = std::max<int32_t>(
                        1, victim.max_new_tokens - static_cast<int32_t>(victim.output_tokens.size()));
                    victim.output_tokens.clear();
                }
                kv_cache_.free_sequence(victim_id);
                victim.prompt_tokens_computed = 0;
                victim.state = RequestState::Waiting;
                waiting_queue_.push_front(victim_id);
            }
        }
        return kv_cache_.free_block_count() >= blocks_needed;
    };

    if (try_preempt_from(running_prefill_)) return true;
    if (try_preempt_from(running_decode_)) return true;
    return kv_cache_.free_block_count() >= blocks_needed;
}

bool ContinuousBatchScheduler::ensure_kv_capacity_for(SequenceId target_seq,
                                                      int64_t tokens_needed,
                                                      size_t& radix_evicted,
                                                      size_t& preemptions) {
    if (kv_cache_.can_append(target_seq, tokens_needed)) {
        return true;
    }
    const auto& bt = kv_cache_.block_table(target_seq);
    const size_t new_blocks =
        static_cast<size_t>((bt.num_tokens + tokens_needed + kv_cache_.block_size() - 1) /
                            kv_cache_.block_size());
    const size_t blocks_needed = (new_blocks > bt.blocks.size()) ? (new_blocks - bt.blocks.size() + 1) : 1;
    if (!ensure_free_blocks(blocks_needed, target_seq, radix_evicted, preemptions)) {
        return false;
    }
    return kv_cache_.can_append(target_seq, tokens_needed);
}

ScheduledBatch ContinuousBatchScheduler::schedule_step(double now_ms) {
    (void)now_ms;
    ScheduledBatch batch;
    batch.step_id = ++step_counter_;

    ScopedTraceSpan span(tracer_, "scheduler", "schedule_step", /*tid=*/1,
                         static_cast<uint32_t>(batch.step_id));

    const size_t token_budget = config_.max_num_batched_tokens;
    size_t remaining_budget = token_budget;

    // -------------------------------------------------------------------------
    // Phase 1: Resume swapped-out sequences if KV pool has recovered free blocks.
    // -------------------------------------------------------------------------
    while (!swapped_queue_.empty() &&
           (running_decode_.size() + running_prefill_.size()) < config_.max_running_sequences) {
        const SequenceId sid = swapped_queue_.front();
        if (!kv_cache_.swap_in_sequence(sid)) {
            break;
        }
        swapped_queue_.pop_front();
        InferenceRequest& req = requests_.at(sid);
        if (req.uncomputed_prompt_tokens() == 0) {
            req.state = RequestState::RunningDecode;
            running_decode_.push_back(sid);
        } else {
            req.state = RequestState::RunningPrefill;
            running_prefill_.push_back(sid);
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Prioritize ALL active decode sequences (1 token each -> prevents
    //          decode generation stalls / ITL spikes!).
    // -------------------------------------------------------------------------
    size_t i = 0;
    while (i < running_decode_.size() && remaining_budget > 0) {
        const SequenceId sid = running_decode_[i];
        if (!ensure_kv_capacity_for(sid, 1, batch.radix_blocks_evicted, batch.preemptions_triggered)) {
            ++i;
            continue;
        }
        // `sid` could have been preempted only if it wasn't protected; it WAS protected so still valid.
        if (!kv_cache_.append_slots(sid, 1)) {
            ++i;
            continue;
        }
        const auto& bt = kv_cache_.block_table(sid);
        batch.decodes.push_back(ScheduledDecodeItem{sid, static_cast<size_t>(bt.num_tokens - 1)});
        ++batch.total_decode_tokens;
        --remaining_budget;
        ++i;
    }

    // -------------------------------------------------------------------------
    // Phase 3: Piggyback prefill chunks onto remaining token budget!
    //   - Sarathi chunked prefill (`enable_chunked_prefill=true`): slices prompts
    //     to `min(uncomputed, remaining_budget)` so decode latency stays smooth.
    //   - Unchunked baseline (`enable_chunked_prefill=false`): admits entire prompt
    //     atomically (ignoring budget cap once admitted -> creates classic decode stall!).
    // -------------------------------------------------------------------------
    // 3a. Continue already-started RunningPrefill requests first.
    for (SequenceId sid : running_prefill_) {
        if (config_.enable_chunked_prefill && remaining_budget == 0) break;
        InferenceRequest& req = requests_.at(sid);
        const size_t uncomputed = req.uncomputed_prompt_tokens();
        if (uncomputed == 0) continue;

        const size_t chunk = config_.enable_chunked_prefill
                                 ? std::min(uncomputed, remaining_budget)
                                 : uncomputed;
        if (!ensure_kv_capacity_for(sid, static_cast<int64_t>(chunk),
                                    batch.radix_blocks_evicted, batch.preemptions_triggered)) {
            continue;
        }
        if (!kv_cache_.append_slots(sid, static_cast<int64_t>(chunk))) {
            continue;
        }
        batch.prefill_chunks.push_back(ScheduledPrefillChunk{
            sid,
            req.prompt_tokens_computed,
            chunk,
            (req.prompt_tokens_computed + chunk) == req.prompt_tokens.size(),
        });
        batch.total_prefill_tokens += chunk;
        remaining_budget = (chunk <= remaining_budget) ? (remaining_budget - chunk) : 0;
        if (!config_.enable_chunked_prefill) break;  // Unchunked baseline runs one full prompt
    }

    // 3b. Admit new requests from waiting_queue_ while capacity & budget remain.
    while (!waiting_queue_.empty() &&
           (running_decode_.size() + running_prefill_.size()) < config_.max_running_sequences &&
           (remaining_budget > 0 || (!config_.enable_chunked_prefill && batch.prefill_chunks.empty()))) {
        const SequenceId sid = waiting_queue_.front();
        InferenceRequest& req = requests_.at(sid);

        // Query Radix-Tree prefix cache before allocating fresh KV blocks!
        PrefixMatchResult hit;
        if (config_.enable_prefix_cache && radix_cache_ != nullptr) {
            hit = radix_cache_->match_prefix(req.prompt_tokens, /*pin=*/true,
                                             /*leave_one_token_uncached=*/true);
        }

        const size_t uncomputed = req.prompt_tokens.size() - hit.matched_tokens;
        const size_t chunk = config_.enable_chunked_prefill
                                 ? std::min(uncomputed, remaining_budget)
                                 : uncomputed;
        const size_t needed_blocks =
            static_cast<size_t>((static_cast<int64_t>(chunk) + kv_cache_.block_size() - 1) /
                                kv_cache_.block_size());

        // Check if we can allocate blocks (evicting unpinned radix blocks if needed, without preempting live decodes just to admit new waiting req).
        if (kv_cache_.free_block_count() < needed_blocks && radix_cache_ != nullptr) {
            batch.radix_blocks_evicted +=
                radix_cache_->evict(needed_blocks - kv_cache_.free_block_count());
        }
        if (kv_cache_.free_block_count() < needed_blocks) {
            // Unpin and defer admission until memory frees up!
            if (radix_cache_ != nullptr && hit.pinned_handle != kInvalidRadixHandle) {
                radix_cache_->unpin(hit.pinned_handle);
            }
            break;
        }

        waiting_queue_.pop_front();
        req.prefix_cache_hit_tokens = hit.matched_tokens;
        req.prompt_tokens_computed = hit.matched_tokens;
        req.pinned_prefix_handle = hit.pinned_handle;
        total_prefix_saved_tokens_ += hit.matched_tokens;

        if (!hit.matched_blocks.empty()) {
            kv_cache_.create_sequence_with_prefix(sid, hit.matched_blocks,
                                                  static_cast<int64_t>(hit.matched_tokens));
        } else {
            kv_cache_.create_sequence(sid);
        }
        (void)kv_cache_.append_slots(sid, static_cast<int64_t>(chunk));

        req.state = RequestState::RunningPrefill;
        running_prefill_.push_back(sid);

        batch.prefill_chunks.push_back(ScheduledPrefillChunk{
            sid,
            req.prompt_tokens_computed,
            chunk,
            (req.prompt_tokens_computed + chunk) == req.prompt_tokens.size(),
        });
        batch.total_prefill_tokens += chunk;
        remaining_budget = (chunk <= remaining_budget) ? (remaining_budget - chunk) : 0;

        if (!config_.enable_chunked_prefill) {
            break;  // Unchunked baseline processes one full prompt per prefill wave
        }
    }

    batch.total_batched_tokens = batch.total_decode_tokens + batch.total_prefill_tokens;
    return batch;
}

void ContinuousBatchScheduler::release_request_resources(InferenceRequest& req) {
    // Insert full prompt + generated tokens into RadixPrefixCache for future reuse!
    if (config_.enable_prefix_cache && radix_cache_ != nullptr && kv_cache_.has_sequence(req.id)) {
        std::vector<int32_t> full_seq = req.prompt_tokens;
        full_seq.insert(full_seq.end(), req.output_tokens.begin(), req.output_tokens.end());
        radix_cache_->insert_prefix(full_seq, kv_cache_.block_table(req.id).blocks);
    }
    if (radix_cache_ != nullptr && req.pinned_prefix_handle != kInvalidRadixHandle) {
        radix_cache_->unpin(req.pinned_prefix_handle);
        req.pinned_prefix_handle = kInvalidRadixHandle;
    }
    kv_cache_.free_sequence(req.id);
}

void ContinuousBatchScheduler::complete_step(const ScheduledBatch& batch,
                                             double step_end_ms,
                                             const std::unordered_map<SequenceId, int32_t>& sampled_tokens) {
    total_prefill_tokens_ += batch.total_prefill_tokens;
    total_decode_tokens_ += batch.total_decode_tokens;

    auto lookup_tok = [&](SequenceId sid, size_t step_idx) -> int32_t {
        auto it = sampled_tokens.find(sid);
        if (it != sampled_tokens.end()) return it->second;
        return static_cast<int32_t>(100 + ((sid * 31 + step_idx) % 1000));
    };

    std::vector<SequenceId> finished_ids;

    // 1. Complete active decode steps
    for (const auto& item : batch.decodes) {
        InferenceRequest& req = requests_.at(item.seq_id);
        if (!req.token_timestamps_ms.empty()) {
            const double itl = step_end_ms - req.token_timestamps_ms.back();
            itl_samples_ms_.push_back(itl);
        }
        req.token_timestamps_ms.push_back(step_end_ms);
        req.output_tokens.push_back(lookup_tok(item.seq_id, req.output_tokens.size()));

        if (static_cast<int32_t>(req.output_tokens.size()) >= req.max_new_tokens) {
            finished_ids.push_back(item.seq_id);
        }
    }

    // 2. Complete prefill chunks
    for (const auto& chunk : batch.prefill_chunks) {
        InferenceRequest& req = requests_.at(chunk.seq_id);
        req.prompt_tokens_computed += chunk.chunk_len;
        if (chunk.is_final_chunk) {
            req.first_token_time_ms = step_end_ms;
            req.token_timestamps_ms.push_back(step_end_ms);
            req.output_tokens.push_back(lookup_tok(chunk.seq_id, 0));

            // Move from running_prefill_ -> running_decode_ (or finish if max_new_tokens == 1)
            auto pit = std::find(running_prefill_.begin(), running_prefill_.end(), chunk.seq_id);
            if (pit != running_prefill_.end()) running_prefill_.erase(pit);

            if (static_cast<int32_t>(req.output_tokens.size()) >= req.max_new_tokens) {
                finished_ids.push_back(chunk.seq_id);
            } else {
                req.state = RequestState::RunningDecode;
                running_decode_.push_back(chunk.seq_id);
            }
        }
    }

    // 3. Finalize completed requests, record TTFT/TPOT/SLO metrics, and release KV pages.
    for (SequenceId sid : finished_ids) {
        auto dit = std::find(running_decode_.begin(), running_decode_.end(), sid);
        if (dit != running_decode_.end()) running_decode_.erase(dit);

        InferenceRequest& req = requests_.at(sid);
        req.state = RequestState::Finished;
        req.completion_time_ms = step_end_ms;
        last_completion_ms_ = std::max(last_completion_ms_, step_end_ms);

        const double ttft = req.ttft_ms();
        const double tpot = req.mean_tpot_ms();
        ttft_samples_ms_.push_back(ttft);
        if (req.token_timestamps_ms.size() >= 2) {
            tpot_samples_ms_.push_back(tpot);
        }

        // Joint SLO check: request must satisfy BOTH TTFT <= SLO AND mean TPOT <= SLO!
        if (ttft <= config_.ttft_slo_ms && tpot <= config_.tpot_slo_ms) {
            ++slo_compliant_count_;
        }
        ++total_completed_;

        release_request_resources(req);
    }
}

SchedulerMetrics ContinuousBatchScheduler::metrics() const {
    SchedulerMetrics m;
    m.total_submitted = requests_.size();
    m.total_completed = total_completed_;
    m.waiting_count = waiting_queue_.size();
    m.running_count = running_decode_.size() + running_prefill_.size();
    m.swapped_count = swapped_queue_.size();

    m.total_steps = step_counter_;
    m.total_prefill_tokens = total_prefill_tokens_;
    m.total_decode_tokens = total_decode_tokens_;
    m.total_prefix_saved_tokens = total_prefix_saved_tokens_;
    m.total_preemptions = total_preemptions_;

    m.ttft_p50_ms = percentile(ttft_samples_ms_, 0.50);
    m.ttft_p95_ms = percentile(ttft_samples_ms_, 0.95);
    m.ttft_p99_ms = percentile(ttft_samples_ms_, 0.99);
    m.tpot_p50_ms = percentile(tpot_samples_ms_, 0.50);
    m.tpot_p95_ms = percentile(tpot_samples_ms_, 0.95);
    m.tpot_p99_ms = percentile(tpot_samples_ms_, 0.99);
    m.itl_p99_ms = percentile(itl_samples_ms_, 0.99);

    m.slo_compliant_requests = slo_compliant_count_;
    m.slo_attainment_pct =
        (total_completed_ > 0)
            ? (100.0 * static_cast<double>(slo_compliant_count_) / static_cast<double>(total_completed_))
            : 0.0;
    m.elapsed_sec = (first_arrival_ms_ >= 0.0 && last_completion_ms_ > first_arrival_ms_)
                        ? ((last_completion_ms_ - first_arrival_ms_) / 1000.0)
                        : 0.0;
    m.goodput_rps = (m.elapsed_sec > 0.0) ? (static_cast<double>(slo_compliant_count_) / m.elapsed_sec) : 0.0;
    m.output_tokens_per_sec =
        (m.elapsed_sec > 0.0) ? (static_cast<double>(total_decode_tokens_ + total_completed_) / m.elapsed_sec) : 0.0;
    return m;
}

}  // namespace infercore
