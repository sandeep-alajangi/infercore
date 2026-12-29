#include "infercore/telemetry.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "infercore/json_min.hpp"

namespace infercore {

namespace {

void copy_fixed_str(char* dst, size_t cap, std::string_view src) noexcept {
    if (cap == 0) return;
    const size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

}  // namespace

PerfettoTracer::PerfettoTracer(size_t max_retained_events)
    : epoch_(std::chrono::steady_clock::now()),
      max_retained_events_(std::max<size_t>(1, max_retained_events)) {
    retained_.reserve(max_retained_events_);
    consumer_thread_ = std::thread([this]() { drain_loop(); });
}

PerfettoTracer::~PerfettoTracer() {
    stop_.store(true, std::memory_order_release);
    if (consumer_thread_.joinable()) {
        consumer_thread_.join();
    }
    drain_available();
}

uint64_t PerfettoTracer::now_us() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - epoch_).count());
}

void PerfettoTracer::record_span(std::string_view cat,
                                 std::string_view name,
                                 uint64_t ts_us,
                                 uint64_t dur_us,
                                 uint32_t tid,
                                 uint32_t step_id,
                                 uint32_t prefill_tokens,
                                 uint32_t decode_tokens) noexcept {
    TraceEvent ev;
    ev.ts_us = ts_us;
    ev.dur_us = dur_us;
    ev.tid = tid;
    ev.step_id = step_id;
    ev.prefill_tokens = prefill_tokens;
    ev.decode_tokens = decode_tokens;
    copy_fixed_str(ev.cat, sizeof(ev.cat), cat);
    copy_fixed_str(ev.name, sizeof(ev.name), name);
    // Serialize concurrent producers safely via lightweight atomic spinlock while keeping
    // the consumer drain path completely lock-free wrt the SPSC ring handoff.
    while (producer_lock_.test_and_set(std::memory_order_acquire)) {
        // Spin briefly (critical section is ~10 ns).
    }
    (void)ring_.try_push(ev);
    producer_lock_.clear(std::memory_order_release);
}

void PerfettoTracer::drain_available() {
    TraceEvent ev;
    std::vector<TraceEvent> batch;
    batch.reserve(256);
    while (ring_.try_pop(ev)) {
        batch.push_back(ev);
    }
    if (batch.empty()) return;

    std::lock_guard<std::mutex> lock(store_mu_);
    for (const auto& item : batch) {
        if (retained_.size() < max_retained_events_) {
            retained_.push_back(item);
        } else {
            retained_[retained_cursor_] = item;
            retained_cursor_ = (retained_cursor_ + 1) % max_retained_events_;
            retained_wrapped_ = true;
        }
    }
}

void PerfettoTracer::drain_loop() {
    while (!stop_.load(std::memory_order_acquire)) {
        if (ring_.approx_size() > 0) {
            drain_available();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    drain_available();
}

void PerfettoTracer::flush() {
    // Wait briefly for consumer thread to finish draining lock-free ring without touching consumer side.
    for (int i = 0; i < 100 && ring_.approx_size() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

size_t PerfettoTracer::retained_event_count() {
    flush();
    std::lock_guard<std::mutex> lock(store_mu_);
    return retained_.size();
}

std::string PerfettoTracer::to_chrome_trace_json() {
    flush();
    std::vector<TraceEvent> snapshot;
    {
        std::lock_guard<std::mutex> lock(store_mu_);
        snapshot.reserve(retained_.size());
        if (!retained_wrapped_) {
            snapshot = retained_;
        } else {
            for (size_t i = retained_cursor_; i < retained_.size(); ++i) snapshot.push_back(retained_[i]);
            for (size_t i = 0; i < retained_cursor_; ++i) snapshot.push_back(retained_[i]);
        }
    }

    std::ostringstream out;
    out << "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[";
    // Emit Perfetto thread metadata labels for readability.
    out << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"Scheduler\"}},"
        << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":2,\"args\":{\"name\":\"Prefill/Decode Compute\"}},"
        << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":3,\"args\":{\"name\":\"KV & Radix Memory\"}}";

    for (const auto& ev : snapshot) {
        out << ",{\"name\":\"" << json_escape(ev.name)
            << "\",\"cat\":\"" << json_escape(ev.cat)
            << "\",\"ph\":\"X\",\"pid\":1,\"tid\":" << ev.tid
            << ",\"ts\":" << ev.ts_us
            << ",\"dur\":" << ev.dur_us
            << ",\"args\":{\"step\":" << ev.step_id
            << ",\"prefill_tokens\":" << ev.prefill_tokens
            << ",\"decode_tokens\":" << ev.decode_tokens
            << "}}";
    }
    out << "]}\n";
    return out.str();
}

void PerfettoTracer::write_chrome_trace_json(const std::filesystem::path& path) {
    const std::string payload = to_chrome_trace_json();
    std::ofstream f(path, std::ios::trunc);
    if (!f) {
        throw std::runtime_error("Failed to open trace output path: " + path.string());
    }
    f << payload;
}

ScopedTraceSpan::ScopedTraceSpan(PerfettoTracer* tracer,
                                 std::string_view cat,
                                 std::string_view name,
                                 uint32_t tid,
                                 uint32_t step_id,
                                 uint32_t prefill_tokens,
                                 uint32_t decode_tokens) noexcept
    : tracer_(tracer),
      cat_(cat),
      name_(name),
      start_us_(tracer ? tracer->now_us() : 0),
      tid_(tid),
      step_id_(step_id),
      prefill_tokens_(prefill_tokens),
      decode_tokens_(decode_tokens) {}

ScopedTraceSpan::~ScopedTraceSpan() {
    if (tracer_) {
        const uint64_t end_us = tracer_->now_us();
        const uint64_t dur = (end_us >= start_us_) ? (end_us - start_us_) : 0;
        tracer_->record_span(cat_, name_, start_us_, dur, tid_, step_id_,
                             prefill_tokens_, decode_tokens_);
    }
}

std::string_view bottleneck_name(BottleneckClass cls) noexcept {
    switch (cls) {
        case BottleneckClass::kComputeBound: return "kComputeBound";
        case BottleneckClass::kMemoryBandwidthBound: return "kMemoryBandwidthBound";
        case BottleneckClass::kHostSchedulerBound: return "kHostSchedulerBound";
        case BottleneckClass::kKvCapacityBound: return "kKvCapacityBound";
    }
    return "kUnknown";
}

BottleneckDiagnosis classify_roofline_bottleneck(const StepRooflineSample& s) {
    BottleneckDiagnosis d;
    const double total_ms = std::max(1e-9, s.kernel_time_ms + s.host_sched_time_ms);
    const double kernel_s = std::max(1e-9, s.kernel_time_ms * 1e-3);

    d.arithmetic_intensity = (s.step_bytes > 0.0) ? (s.step_flops / s.step_bytes) : 0.0;
    d.ridge_point = (s.hardware_mem_bw_gbps > 0.0)
                        ? ((s.hardware_peak_tflops * 1e12) / (s.hardware_mem_bw_gbps * 1e9))
                        : 0.0;
    d.achieved_tflops = (s.step_flops / kernel_s) / 1e12;
    d.achieved_gbps = (s.step_bytes / kernel_s) / 1e9;
    d.host_overhead_ratio = s.host_sched_time_ms / total_ms;
    d.kv_utilization = s.kv_pool_utilization;

    if (s.kv_pool_utilization >= 0.95 || s.recent_preemptions > 0) {
        d.classification = BottleneckClass::kKvCapacityBound;
        d.recommendation =
            "KV block pool saturated: increase KV pool size, enable FP8/INT8 KV quantization, or increase Radix prefix sharing.";
    } else if (d.host_overhead_ratio > 0.20) {
        d.classification = BottleneckClass::kHostSchedulerBound;
        d.recommendation =
            "Host scheduler/dispatch latency > 20% of step time: batch command buffers, reduce per-token syncs, or increase chunk budget.";
    } else if (d.arithmetic_intensity < d.ridge_point) {
        d.classification = BottleneckClass::kMemoryBandwidthBound;
        d.recommendation =
            "Arithmetic intensity below hardware ridge point: increase continuous batch size, apply INT4/INT8 weight quantization, or piggyback prefill chunks.";
    } else {
        d.classification = BottleneckClass::kComputeBound;
        d.recommendation =
            "Step is compute-bound near peak FLOPs: tune chunked-prefill token budget (max_num_batched_tokens) to protect decode TPOT SLO.";
    }
    return d;
}

}  // namespace infercore
