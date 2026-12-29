#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace infercore {

/// Wait-free, lock-free Single-Producer Single-Consumer (SPSC) bounded ring buffer.
///
/// Memory ordering proof:
///   - `write_idx_` and `read_idx_` are padded to distinct 64-byte cache lines (`alignas(64)`)
///     to prevent false sharing between the inference worker thread (producer) and the
///     telemetry collector thread (consumer).
///   - Producer writes payload into `slots_[w & mask]` BEFORE publishing `write_idx_` with
///     `memory_order_release`. Consumer reads `write_idx_` with `memory_order_acquire` BEFORE
///     reading `slots_[r & mask]`. This establishes a strict happens-before edge.
///   - Symmetrically, consumer publishes `read_idx_` with `memory_order_release` after copying
///     out `slots_[r & mask]`, and producer reads `read_idx_` with `memory_order_acquire`.
template <typename T, size_t CapacityPow2>
class SpscRingBuffer {
    static_assert((CapacityPow2 >= 2) && ((CapacityPow2 & (CapacityPow2 - 1)) == 0),
                  "CapacityPow2 must be a power of two >= 2");

public:
    static constexpr size_t kCapacity = CapacityPow2;
    static constexpr size_t kMask = CapacityPow2 - 1;

    SpscRingBuffer() = default;
    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

    /// Producer-only wait-free enqueue. Returns false if buffer is full (non-blocking drop).
    [[nodiscard]] bool try_push(const T& item) noexcept {
        const uint64_t w = write_idx_.load(std::memory_order_relaxed);
        const uint64_t r = read_idx_.load(std::memory_order_acquire);
        if ((w - r) >= kCapacity) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        slots_[w & kMask] = item;
        write_idx_.store(w + 1, std::memory_order_release);
        return true;
    }

    /// Consumer-only wait-free dequeue. Returns false if buffer is empty.
    [[nodiscard]] bool try_pop(T& out) noexcept {
        const uint64_t r = read_idx_.load(std::memory_order_relaxed);
        const uint64_t w = write_idx_.load(std::memory_order_acquire);
        if (r == w) {
            return false;
        }
        out = slots_[r & kMask];
        read_idx_.store(r + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] size_t approx_size() const noexcept {
        const uint64_t w = write_idx_.load(std::memory_order_acquire);
        const uint64_t r = read_idx_.load(std::memory_order_acquire);
        return static_cast<size_t>(w - r);
    }

    [[nodiscard]] uint64_t dropped_count() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

private:
    alignas(64) std::atomic<uint64_t> write_idx_{0};
    alignas(64) std::atomic<uint64_t> read_idx_{0};
    alignas(64) std::atomic<uint64_t> dropped_{0};
    alignas(64) std::array<T, CapacityPow2> slots_{};
};

/// Fixed-size POD trace event pushed onto the lock-free SPSC ring buffer (zero heap alloc on hot path).
struct TraceEvent {
    uint64_t ts_us = 0;         // Start timestamp in microseconds since tracer epoch
    uint64_t dur_us = 0;        // Duration in microseconds
    uint32_t tid = 1;           // Logical lane/thread ID in Perfetto timeline
    uint32_t step_id = 0;       // Scheduler iteration index
    uint32_t prefill_tokens = 0;
    uint32_t decode_tokens = 0;
    char cat[24] = {};
    char name[40] = {};
};

/// Asynchronous lock-free Perfetto / Chrome Trace Event JSON recorder.
class PerfettoTracer {
public:
    explicit PerfettoTracer(size_t max_retained_events = 2048);
    ~PerfettoTracer();

    PerfettoTracer(const PerfettoTracer&) = delete;
    PerfettoTracer& operator=(const PerfettoTracer&) = delete;

    /// Record a complete duration event (hot-path safe, lock-free SPSC push).
    void record_span(std::string_view cat,
                     std::string_view name,
                     uint64_t ts_us,
                     uint64_t dur_us,
                     uint32_t tid = 1,
                     uint32_t step_id = 0,
                     uint32_t prefill_tokens = 0,
                     uint32_t decode_tokens = 0) noexcept;

    /// Microseconds elapsed since tracer start.
    [[nodiscard]] uint64_t now_us() const noexcept;

    /// Drain all currently queued events into the retained ring synchronously.
    void flush();

    /// Serialize retained events to Chrome/Perfetto Trace Event JSON format (`ui.perfetto.dev`).
    [[nodiscard]] std::string to_chrome_trace_json();

    /// Write Chrome/Perfetto JSON trace to disk.
    void write_chrome_trace_json(const std::filesystem::path& path);

    [[nodiscard]] size_t retained_event_count();
    [[nodiscard]] uint64_t dropped_event_count() const noexcept { return ring_.dropped_count(); }

private:
    void drain_loop();
    void drain_available();

    std::chrono::steady_clock::time_point epoch_;
    alignas(64) std::atomic_flag producer_lock_ = ATOMIC_FLAG_INIT;
    SpscRingBuffer<TraceEvent, 16384> ring_;
    size_t max_retained_events_ = 2048;

    std::atomic<bool> stop_{false};
    std::thread consumer_thread_;

    std::mutex store_mu_;
    std::vector<TraceEvent> retained_;
    size_t retained_cursor_ = 0;
    bool retained_wrapped_ = false;
};

/// RAII span helper recording elapsed wall time into a PerfettoTracer.
class ScopedTraceSpan {
public:
    ScopedTraceSpan(PerfettoTracer* tracer,
                    std::string_view cat,
                    std::string_view name,
                    uint32_t tid = 1,
                    uint32_t step_id = 0,
                    uint32_t prefill_tokens = 0,
                    uint32_t decode_tokens = 0) noexcept;
    ~ScopedTraceSpan();

    ScopedTraceSpan(const ScopedTraceSpan&) = delete;
    ScopedTraceSpan& operator=(const ScopedTraceSpan&) = delete;

private:
    PerfettoTracer* tracer_ = nullptr;
    std::string_view cat_;
    std::string_view name_;
    uint64_t start_us_ = 0;
    uint32_t tid_ = 1;
    uint32_t step_id_ = 0;
    uint32_t prefill_tokens_ = 0;
    uint32_t decode_tokens_ = 0;
};

/// Live serving bottleneck taxonomy reported by `/inferz`.
enum class BottleneckClass : uint8_t {
    kComputeBound = 0,
    kMemoryBandwidthBound = 1,
    kHostSchedulerBound = 2,
    kKvCapacityBound = 3,
};

[[nodiscard]] std::string_view bottleneck_name(BottleneckClass cls) noexcept;

/// Input measurements for RooflineClassifier.
struct StepRooflineSample {
    double step_flops = 0.0;
    double step_bytes = 0.0;
    double kernel_time_ms = 0.0;
    double host_sched_time_ms = 0.0;
    double kv_pool_utilization = 0.0;
    uint64_t recent_preemptions = 0;
    double hardware_peak_tflops = 20.0;
    double hardware_mem_bw_gbps = 273.0;
};

/// Actionable bottleneck diagnosis emitted by `/inferz`.
struct BottleneckDiagnosis {
    BottleneckClass classification = BottleneckClass::kMemoryBandwidthBound;
    double arithmetic_intensity = 0.0;  // FLOPs / Byte
    double ridge_point = 0.0;           // Peak FLOP/s / Peak Byte/s
    double achieved_tflops = 0.0;
    double achieved_gbps = 0.0;
    double host_overhead_ratio = 0.0;
    double kv_utilization = 0.0;
    std::string recommendation;
};

/// Classify the active serving bottleneck from measured hardware + scheduler counters.
[[nodiscard]] BottleneckDiagnosis classify_roofline_bottleneck(const StepRooflineSample& sample);

}  // namespace infercore
