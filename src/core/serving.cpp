#include "infercore/serving.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace infercore {

ContinuousServingRuntime::ContinuousServingRuntime(const AcceleratedEngine& engine,
                                                   ServingConfig config,
                                                   PerfettoTracer* tracer)
    : engine_(engine),
      config_(std::move(config)),
      tracer_(tracer),
      epoch_(std::chrono::steady_clock::now()),
      kv_cache_(engine_.config(), config_.kv_num_blocks, config_.kv_block_size),
      radix_cache_(kv_cache_, config_.radix_cost_weight),
      scheduler_(kv_cache_, &radix_cache_, config_.scheduler, tracer_) {
    last_sample_.step_flops = engine_.config().linear_flops_per_token();
    last_sample_.step_bytes = static_cast<double>(engine_.packed_weight_bytes());
    last_sample_.kernel_time_ms = 1.0;
    last_sample_.host_sched_time_ms = 0.05;
}

ContinuousServingRuntime::~ContinuousServingRuntime() {
    stop();
}

void ContinuousServingRuntime::start() {
    if (running_.load(std::memory_order_acquire)) {
        throw std::logic_error("ContinuousServingRuntime already running");
    }
    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    loop_thread_ = std::thread([this]() { serving_loop(); });
}

void ContinuousServingRuntime::stop() {
    stop_requested_.store(true, std::memory_order_release);
    ingress_cv_.notify_all();
    if (loop_thread_.joinable()) {
        loop_thread_.join();
    }
    // Fail any unserved requests cleanly if shutdown occurred mid-flight.
    {
        std::lock_guard<std::mutex> lock(ingress_mu_);
        while (!ingress_queue_.empty()) {
            auto item = std::move(ingress_queue_.front());
            ingress_queue_.pop_front();
            std::lock_guard<std::mutex> sl(item.slot->mu);
            item.slot->error = "ContinuousServingRuntime stopped before completion";
            item.slot->done = true;
            item.slot->cv.notify_all();
        }
    }
    for (auto& [sid, st] : active_) {
        (void)sid;
        std::lock_guard<std::mutex> sl(st.slot->mu);
        st.slot->error = "ContinuousServingRuntime stopped mid-request";
        st.slot->done = true;
        st.slot->cv.notify_all();
    }
    active_.clear();
    running_.store(false, std::memory_order_release);
}

double ContinuousServingRuntime::elapsed_ms() const noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - epoch_)
        .count();
}

TokenCompletionResult ContinuousServingRuntime::submit_tokens_and_wait(
    std::vector<int32_t> prompt_tokens,
    int32_t max_new_tokens,
    const SamplingParams& params) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("submit_tokens_and_wait requires non-empty prompt_tokens");
    }
    if (!running_.load(std::memory_order_acquire)) {
        throw std::logic_error("ContinuousServingRuntime is not running");
    }
    const int64_t V = engine_.config().vocab_size;
    for (int32_t tok : prompt_tokens) {
        if (tok < 0 || tok >= V) {
            throw std::out_of_range("submit_tokens_and_wait token_id out of vocab range");
        }
    }

    auto slot = std::make_shared<RequestSlot>();
    {
        std::lock_guard<std::mutex> lock(ingress_mu_);
        ingress_queue_.push_back(PendingIngress{
            std::move(prompt_tokens),
            std::max<int32_t>(1, max_new_tokens),
            params,
            std::chrono::steady_clock::now(),
            slot,
        });
    }
    ingress_cv_.notify_one();

    std::unique_lock<std::mutex> sl(slot->mu);
    slot->cv.wait(sl, [&slot]() { return slot->done; });
    if (!slot->error.empty()) {
        throw std::runtime_error(slot->error);
    }
    return std::move(slot->result);
}

CompletionResponse ContinuousServingRuntime::handle_completion(const CompletionRequest& req) {
    const ModelConfig& cfg = engine_.config();
    std::vector<int32_t> toks;
    if (!req.prompt_tokens.empty()) {
        toks = req.prompt_tokens;
    } else {
        toks.reserve(req.prompt.size() + 1);
        toks.push_back(cfg.bos_token_id % static_cast<int32_t>(cfg.vocab_size));
        for (unsigned char c : req.prompt) {
            toks.push_back(static_cast<int32_t>(c) % static_cast<int32_t>(cfg.vocab_size));
        }
    }

    const uint64_t cid = next_cmpl_id_.fetch_add(1, std::memory_order_relaxed);
    SamplingParams sp;
    sp.temperature = req.temperature;
    sp.seed = cid * 1337ULL;

    const TokenCompletionResult tr = submit_tokens_and_wait(std::move(toks), std::max<int32_t>(1, req.max_tokens), sp);

    CompletionResponse resp;
    resp.id = "cmpl-infercore-" + std::to_string(cid);
    resp.model = req.model.empty() ? config_.model_name : req.model;
    std::ostringstream oss;
    for (size_t i = 0; i < tr.output_tokens.size(); ++i) {
        if (i > 0) oss << " ";
        oss << tr.output_tokens[i];
    }
    resp.text = oss.str();
    resp.prompt_tokens = static_cast<int32_t>(tr.prompt_tokens);
    resp.completion_tokens = static_cast<int32_t>(tr.output_tokens.size());
    resp.ttft_ms = tr.ttft_ms;
    resp.total_ms = tr.total_ms;
    return resp;
}

InferzSnapshot ContinuousServingRuntime::snapshot() const {
    std::lock_guard<std::mutex> lock(state_mu_);
    InferzSnapshot snap;
    snap.model_name = config_.model_name;
    snap.backend_name = config_.backend_name;
    snap.kv = kv_cache_.metrics();
    snap.radix = radix_cache_.metrics();
    snap.scheduler = scheduler_.metrics();
    StepRooflineSample s = last_sample_;
    s.kv_pool_utilization = snap.kv.pool_utilization;
    s.recent_preemptions = snap.scheduler.total_preemptions;
    snap.roofline = classify_roofline_bottleneck(s);
    return snap;
}

void ContinuousServingRuntime::serving_loop() {
    while (true) {
        // 1. Drain newly arrived requests (blocking only if scheduler has zero pending work).
        std::deque<PendingIngress> arrived;
        {
            std::unique_lock<std::mutex> lock(ingress_mu_);
            if (ingress_queue_.empty() && !scheduler_.has_pending_work()) {
                ingress_cv_.wait(lock, [this]() {
                    return stop_requested_.load(std::memory_order_acquire) || !ingress_queue_.empty();
                });
            }
            arrived.swap(ingress_queue_);
        }

        if (stop_requested_.load(std::memory_order_acquire) && arrived.empty() && !scheduler_.has_pending_work()) {
            break;
        }

        // Submit all arrived requests into the continuous batching scheduler together!
        if (!arrived.empty()) {
            std::lock_guard<std::mutex> lock(state_mu_);
            while (!arrived.empty()) {
                auto item = std::move(arrived.front());
                arrived.pop_front();
                const double arrival_ms =
                    std::chrono::duration<double, std::milli>(item.submit_tp - epoch_).count();
                const SequenceId sid = scheduler_.submit_request(
                    std::move(item.prompt_tokens), item.max_new_tokens, arrival_ms);
                active_.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(sid),
                    std::forward_as_tuple(item.params, item.submit_tp, std::move(item.slot)));
            }
        }

        if (!scheduler_.has_pending_work()) {
            if (stop_requested_.load(std::memory_order_acquire)) break;
            continue;
        }

        // 2. Schedule one Sarathi mixed continuous-batching step (decodes + chunked prefills).
        ScheduledBatch batch;
        std::vector<PagedSeqInput> seq_inputs;
        std::vector<SequenceId> input_sids;
        double sched_ms = 0.0;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            const auto ts0 = std::chrono::steady_clock::now();
            batch = scheduler_.schedule_step(elapsed_ms());
            const auto ts1 = std::chrono::steady_clock::now();
            sched_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            if (!batch.empty()) {
                seq_inputs.reserve(batch.prefill_chunks.size() + batch.decodes.size());
                input_sids.reserve(batch.prefill_chunks.size() + batch.decodes.size());

                for (const auto& ch : batch.prefill_chunks) {
                    const InferenceRequest& req = scheduler_.request(ch.seq_id);
                    PagedSeqInput inp;
                    inp.seq_id = ch.seq_id;
                    inp.start_pos = static_cast<int64_t>(ch.start_pos);
                    inp.emit_last_logits = ch.is_final_chunk;
                    inp.tokens.reserve(ch.chunk_len);
                    for (size_t idx = 0; idx < ch.chunk_len; ++idx) {
                        const size_t pos = ch.start_pos + idx;
                        if (pos < req.prompt_tokens.size()) {
                            inp.tokens.push_back(req.prompt_tokens[pos]);
                        } else {
                            inp.tokens.push_back(req.output_tokens[pos - req.prompt_tokens.size()]);
                        }
                    }
                    seq_inputs.push_back(std::move(inp));
                    input_sids.push_back(ch.seq_id);
                }

                for (const auto& dec : batch.decodes) {
                    const InferenceRequest& req = scheduler_.request(dec.seq_id);
                    PagedSeqInput inp;
                    inp.seq_id = dec.seq_id;
                    inp.start_pos = static_cast<int64_t>(dec.position);
                    inp.emit_last_logits = true;
                    inp.tokens = {req.output_tokens.back()};
                    seq_inputs.push_back(std::move(inp));
                    input_sids.push_back(dec.seq_id);
                }
            }
        }

        if (batch.empty()) {
            // Transiently unable to schedule (e.g., waiting for capacity); avoid busy spin.
            if (stop_requested_.load(std::memory_order_acquire)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        if (seq_inputs.size() >= 2) {
            multi_seq_steps_.fetch_add(1, std::memory_order_relaxed);
        }

        // 3. Execute ONE mixed batched forward pass directly over PagedKVCache physical blocks!
        std::vector<std::vector<float>> logits_out;
        const auto tk0 = std::chrono::steady_clock::now();
        {
            ScopedTraceSpan span(
                tracer_,
                batch.total_prefill_tokens > 0 ? "prefill" : "decode",
                batch.total_prefill_tokens > 0 ? "paged_mixed_step" : "paged_decode_step",
                /*tid=*/2,
                static_cast<uint32_t>(batch.step_id),
                static_cast<uint32_t>(batch.total_prefill_tokens),
                static_cast<uint32_t>(batch.total_decode_tokens));
            std::lock_guard<std::mutex> lock(state_mu_);
            engine_.forward_mixed_batch_paged(seq_inputs, kv_cache_, logits_out);
        }
        const auto tk1 = std::chrono::steady_clock::now();
        const double kernel_ms = std::chrono::duration<double, std::milli>(tk1 - tk0).count();

        // 4. Sample emitted tokens, commit step, and notify any finished client threads!
        std::unordered_map<SequenceId, int32_t> emitted;
        for (size_t i = 0; i < seq_inputs.size(); ++i) {
            if (!seq_inputs[i].emit_last_logits) continue;
            const SequenceId sid = input_sids[i];
            auto it = active_.find(sid);
            if (it != active_.end()) {
                emitted[sid] = it->second.sampler.sample(logits_out[i], it->second.params);
            }
        }

        std::vector<std::pair<std::shared_ptr<RequestSlot>, TokenCompletionResult>> completed_notify;
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            last_sample_.step_flops =
                static_cast<double>(batch.total_batched_tokens) * engine_.config().linear_flops_per_token();
            last_sample_.step_bytes = static_cast<double>(engine_.packed_weight_bytes());
            last_sample_.kernel_time_ms = std::max(1e-3, kernel_ms);
            last_sample_.host_sched_time_ms = sched_ms;

            const double now_ms = elapsed_ms();
            scheduler_.complete_step(batch, now_ms, emitted);

            std::unordered_set<SequenceId> touched(input_sids.begin(), input_sids.end());
            for (SequenceId sid : touched) {
                const InferenceRequest& req = scheduler_.request(sid);
                if (req.state == RequestState::Finished) {
                    auto it = active_.find(sid);
                    if (it != active_.end()) {
                        TokenCompletionResult tr;
                        tr.seq_id = sid;
                        tr.output_tokens = req.output_tokens;
                        tr.prompt_tokens = req.prompt_tokens.size();
                        tr.prefix_cache_hit_tokens = req.prefix_cache_hit_tokens;
                        tr.ttft_ms = req.ttft_ms();
                        tr.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - it->second.submit_tp)
                                          .count();
                        completed_notify.emplace_back(std::move(it->second.slot), std::move(tr));
                        active_.erase(it);
                    }
                }
            }
        }

        for (auto& [slot, result] : completed_notify) {
            std::lock_guard<std::mutex> sl(slot->mu);
            slot->result = std::move(result);
            slot->done = true;
            slot->cv.notify_all();
        }
    }
}

}  // namespace infercore
