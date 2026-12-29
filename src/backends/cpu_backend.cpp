#include "infercore/backend.hpp"
#include "infercore/engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#include <sys/sysctl.h>
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define INFERCORE_HAS_NEON 1
#else
#define INFERCORE_HAS_NEON 0
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define INFERCORE_HAS_AVX2 1
#else
#define INFERCORE_HAS_AVX2 0
#endif

#if INFERCORE_HAS_AVX2 && defined(__F16C__)
#define INFERCORE_HAS_F16C 1
#else
#define INFERCORE_HAS_F16C 0
#endif

namespace infercore {

// -----------------------------------------------------------------------------
// Quantization & Matrix Conversion Helpers
// -----------------------------------------------------------------------------

uint64_t allocate_matrix_cache_id() noexcept {
    static std::atomic<uint64_t> next_id{1};
    return next_id.fetch_add(1, std::memory_order_relaxed);
}

MatrixF16 convert_to_f16_matrix(const TensorView& weight) {
    if (weight.rank() != 2) {
        throw std::invalid_argument("convert_to_f16_matrix expects a 2D weight tensor");
    }
    MatrixF16 m;
    m.rows = weight.dim(0);
    m.cols = weight.dim(1);
    m.cache_id = allocate_matrix_cache_id();
    const size_t n = static_cast<size_t>(m.rows * m.cols);
    m.data.resize(n);

    if (weight.dtype() == DType::F16) {
        std::memcpy(m.data.data(), weight.raw_data(), n * sizeof(uint16_t));
        return m;
    }
    const std::vector<float> f32 = weight.to_f32_vector();
    for (size_t i = 0; i < n; ++i) {
        m.data[i] = f32_to_f16(f32[i]);
    }
    return m;
}

QuantizedMatrixI8 quantize_matrix_i8(const TensorView& weight, int64_t group_size) {
    if (weight.rank() != 2) {
        throw std::invalid_argument("quantize_matrix_i8 expects a 2D weight tensor");
    }
    const int64_t rows = weight.dim(0);
    const int64_t cols = weight.dim(1);
    if (group_size <= 0 || (cols % group_size) != 0) {
        throw std::invalid_argument("cols must be divisible by group_size for quantize_matrix_i8");
    }

    const std::vector<float> f32 = weight.to_f32_vector();
    const int64_t groups_per_row = cols / group_size;

    QuantizedMatrixI8 q;
    q.rows = rows;
    q.cols = cols;
    q.group_size = group_size;
    q.cache_id = allocate_matrix_cache_id();
    q.data.resize(static_cast<size_t>(rows * cols));
    q.scales.resize(static_cast<size_t>(rows * groups_per_row));

    for (int64_t r = 0; r < rows; ++r) {
        const float* row_in = f32.data() + r * cols;
        int8_t* row_out = q.data.data() + r * cols;
        float* row_scales = q.scales.data() + r * groups_per_row;
        for (int64_t g = 0; g < groups_per_row; ++g) {
            const float* grp_in = row_in + g * group_size;
            int8_t* grp_out = row_out + g * group_size;
            float max_abs = 0.0f;
            for (int64_t i = 0; i < group_size; ++i) {
                if (std::isfinite(grp_in[i])) {
                    max_abs = std::max(max_abs, std::abs(grp_in[i]));
                }
            }
            const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
            const float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
            row_scales[g] = scale;
            for (int64_t i = 0; i < group_size; ++i) {
                const float raw_s = grp_in[i] * inv_scale;
                const float clamped = std::isfinite(raw_s) ? std::clamp(raw_s, -127.0f, 127.0f) : 0.0f;
                grp_out[i] = static_cast<int8_t>(std::lround(clamped));
            }
        }
    }
    return q;
}

QuantizedMatrixI4 quantize_matrix_i4(const TensorView& weight, int64_t group_size) {
    if (weight.rank() != 2) {
        throw std::invalid_argument("quantize_matrix_i4 expects a 2D weight tensor");
    }
    const int64_t rows = weight.dim(0);
    const int64_t cols = weight.dim(1);
    if (group_size <= 0 || (group_size % 2) != 0 || (cols % group_size) != 0) {
        throw std::invalid_argument("cols must be divisible by even group_size for quantize_matrix_i4");
    }

    const std::vector<float> f32 = weight.to_f32_vector();
    const int64_t groups_per_row = cols / group_size;
    const int64_t packed_cols = cols / 2;

    QuantizedMatrixI4 q;
    q.rows = rows;
    q.cols = cols;
    q.group_size = group_size;
    q.cache_id = allocate_matrix_cache_id();
    q.packed.resize(static_cast<size_t>(rows * packed_cols));
    q.scales.resize(static_cast<size_t>(rows * groups_per_row));

    for (int64_t r = 0; r < rows; ++r) {
        const float* row_in = f32.data() + r * cols;
        uint8_t* row_out = q.packed.data() + r * packed_cols;
        float* row_scales = q.scales.data() + r * groups_per_row;
        for (int64_t g = 0; g < groups_per_row; ++g) {
            const float* grp_in = row_in + g * group_size;
            uint8_t* grp_out = row_out + g * (group_size / 2);
            float max_abs = 0.0f;
            for (int64_t i = 0; i < group_size; ++i) {
                if (std::isfinite(grp_in[i])) {
                    max_abs = std::max(max_abs, std::abs(grp_in[i]));
                }
            }
            const float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f;
            const float inv_scale = (max_abs > 0.0f) ? (7.0f / max_abs) : 0.0f;
            row_scales[g] = scale;
            for (int64_t i = 0; i < group_size; i += 2) {
                const float s0 = grp_in[i] * inv_scale;
                const float s1 = grp_in[i + 1] * inv_scale;
                const int q0 = static_cast<int>(std::lround(std::isfinite(s0) ? std::clamp(s0, -8.0f, 7.0f) : 0.0f));
                const int q1 = static_cast<int>(std::lround(std::isfinite(s1) ? std::clamp(s1, -8.0f, 7.0f) : 0.0f));
                const uint8_t lo = static_cast<uint8_t>(q0 + 8) & 0x0Fu;
                const uint8_t hi = static_cast<uint8_t>(q1 + 8) & 0x0Fu;
                grp_out[i / 2] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    return q;
}

std::vector<float> dequantize_matrix_i8(const QuantizedMatrixI8& q) {
    std::vector<float> out(static_cast<size_t>(q.rows * q.cols));
    const int64_t groups_per_row = q.cols / q.group_size;
    for (int64_t r = 0; r < q.rows; ++r) {
        for (int64_t g = 0; g < groups_per_row; ++g) {
            const float s = q.scales[static_cast<size_t>(r * groups_per_row + g)];
            const int64_t base = r * q.cols + g * q.group_size;
            for (int64_t i = 0; i < q.group_size; ++i) {
                out[static_cast<size_t>(base + i)] = static_cast<float>(q.data[static_cast<size_t>(base + i)]) * s;
            }
        }
    }
    return out;
}

std::vector<float> dequantize_matrix_i4(const QuantizedMatrixI4& q) {
    std::vector<float> out(static_cast<size_t>(q.rows * q.cols));
    const int64_t groups_per_row = q.cols / q.group_size;
    const int64_t packed_cols = q.cols / 2;
    for (int64_t r = 0; r < q.rows; ++r) {
        for (int64_t g = 0; g < groups_per_row; ++g) {
            const float s = q.scales[static_cast<size_t>(r * groups_per_row + g)];
            const int64_t out_base = r * q.cols + g * q.group_size;
            const int64_t pack_base = r * packed_cols + g * (q.group_size / 2);
            for (int64_t i = 0; i < q.group_size / 2; ++i) {
                const uint8_t b = q.packed[static_cast<size_t>(pack_base + i)];
                const int lo = static_cast<int>(b & 0x0Fu) - 8;
                const int hi = static_cast<int>((b >> 4) & 0x0Fu) - 8;
                out[static_cast<size_t>(out_base + 2 * i)] = static_cast<float>(lo) * s;
                out[static_cast<size_t>(out_base + 2 * i + 1)] = static_cast<float>(hi) * s;
            }
        }
    }
    return out;
}

MatrixF16 concat_f16_rows(std::span<const MatrixF16> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("concat_f16_rows requires non-empty parts");
    }
    const int64_t cols = parts[0].cols;
    int64_t total_rows = 0;
    size_t total_elems = 0;
    for (const auto& p : parts) {
        if (p.cols != cols) {
            throw std::invalid_argument("concat_f16_rows column mismatch");
        }
        total_rows += p.rows;
        total_elems += p.data.size();
    }
    MatrixF16 out;
    out.rows = total_rows;
    out.cols = cols;
    out.cache_id = allocate_matrix_cache_id();
    out.data.reserve(total_elems);
    for (const auto& p : parts) {
        out.data.insert(out.data.end(), p.data.begin(), p.data.end());
    }
    return out;
}

QuantizedMatrixI8 concat_i8_rows(std::span<const QuantizedMatrixI8> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("concat_i8_rows requires non-empty parts");
    }
    const int64_t cols = parts[0].cols;
    const int64_t gs = parts[0].group_size;
    int64_t total_rows = 0;
    size_t total_data = 0;
    size_t total_scales = 0;
    for (const auto& p : parts) {
        if (p.cols != cols || p.group_size != gs) {
            throw std::invalid_argument("concat_i8_rows shape/group_size mismatch");
        }
        total_rows += p.rows;
        total_data += p.data.size();
        total_scales += p.scales.size();
    }
    QuantizedMatrixI8 out;
    out.rows = total_rows;
    out.cols = cols;
    out.group_size = gs;
    out.cache_id = allocate_matrix_cache_id();
    out.data.reserve(total_data);
    out.scales.reserve(total_scales);
    for (const auto& p : parts) {
        out.data.insert(out.data.end(), p.data.begin(), p.data.end());
        out.scales.insert(out.scales.end(), p.scales.begin(), p.scales.end());
    }
    return out;
}

QuantizedMatrixI4 concat_i4_rows(std::span<const QuantizedMatrixI4> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("concat_i4_rows requires non-empty parts");
    }
    const int64_t cols = parts[0].cols;
    const int64_t gs = parts[0].group_size;
    int64_t total_rows = 0;
    size_t total_packed = 0;
    size_t total_scales = 0;
    for (const auto& p : parts) {
        if (p.cols != cols || p.group_size != gs) {
            throw std::invalid_argument("concat_i4_rows shape/group_size mismatch");
        }
        total_rows += p.rows;
        total_packed += p.packed.size();
        total_scales += p.scales.size();
    }
    QuantizedMatrixI4 out;
    out.rows = total_rows;
    out.cols = cols;
    out.group_size = gs;
    out.cache_id = allocate_matrix_cache_id();
    out.packed.reserve(total_packed);
    out.scales.reserve(total_scales);
    for (const auto& p : parts) {
        out.packed.insert(out.packed.end(), p.packed.begin(), p.packed.end());
        out.scales.insert(out.scales.end(), p.scales.begin(), p.scales.end());
    }
    return out;
}

// -----------------------------------------------------------------------------
// Exact Naive Reference Causal GQA Attention (O(seq_q * seq_kv) materialization)
// -----------------------------------------------------------------------------

void naive_attention_causal_ref(const float* q,
                                const float* k,
                                const float* v,
                                float* out,
                                int64_t seq_q,
                                int64_t seq_kv,
                                int64_t num_q_heads,
                                int64_t num_kv_heads,
                                int64_t head_dim,
                                int64_t query_pos_offset) {
    const int64_t group_size = num_q_heads / num_kv_heads;
    const int64_t q_tok_stride = num_q_heads * head_dim;
    const int64_t kv_tok_stride = num_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(static_cast<size_t>(seq_kv));

    for (int64_t qi = 0; qi < seq_q; ++qi) {
        const int64_t max_kv = std::min<int64_t>(seq_kv - 1, query_pos_offset + qi);
        for (int64_t qh = 0; qh < num_q_heads; ++qh) {
            const int64_t kvh = qh / group_size;
            const float* q_ptr = q + qi * q_tok_stride + qh * head_dim;
            float* o_ptr = out + qi * q_tok_stride + qh * head_dim;

            float max_s = -std::numeric_limits<float>::infinity();
            for (int64_t ki = 0; ki <= max_kv; ++ki) {
                const float* k_ptr = k + ki * kv_tok_stride + kvh * head_dim;
                float dot = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }
                const float s = dot * scale;
                scores[static_cast<size_t>(ki)] = s;
                if (s > max_s) max_s = s;
            }

            double sum = 0.0;
            for (int64_t ki = 0; ki <= max_kv; ++ki) {
                const float p = std::exp(scores[static_cast<size_t>(ki)] - max_s);
                scores[static_cast<size_t>(ki)] = p;
                sum += static_cast<double>(p);
            }
            const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;

            std::fill(o_ptr, o_ptr + head_dim, 0.0f);
            for (int64_t ki = 0; ki <= max_kv; ++ki) {
                const float w = scores[static_cast<size_t>(ki)] * inv_sum;
                const float* v_ptr = v + ki * kv_tok_stride + kvh * head_dim;
                for (int64_t d = 0; d < head_dim; ++d) {
                    o_ptr[d] += w * v_ptr[d];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// NEON + Accelerate AMX CPU Backend
// -----------------------------------------------------------------------------

namespace {

#if INFERCORE_HAS_AVX2
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

inline float dot_f32_simd(const float* a, const float* b, int64_t len) noexcept {
#if INFERCORE_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t acc = vaddq_f32(acc0, acc1);
    for (; i + 4 <= len; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < len; ++i) sum += a[i] * b[i];
    return sum;
#elif INFERCORE_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= len; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= len; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < len; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int64_t i = 0; i < len; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void axpy_f32_simd(float alpha, const float* x, float* y, int64_t len) noexcept {
#if INFERCORE_HAS_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), va, vld1q_f32(x + i + 4)));
    }
    for (; i + 4 <= len; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < len; ++i) y[i] += alpha * x[i];
#elif INFERCORE_HAS_AVX2
    const __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    }
    for (; i + 8 <= len; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < len; ++i) y[i] += alpha * x[i];
#else
    for (int64_t i = 0; i < len; ++i) y[i] += alpha * x[i];
#endif
}

inline void scale_f32_simd(float alpha, float* y, int64_t len) noexcept {
#if INFERCORE_HAS_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    int64_t i = 0;
    for (; i + 4 <= len; i += 4) {
        vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), va));
    }
    for (; i < len; ++i) y[i] *= alpha;
#elif INFERCORE_HAS_AVX2
    const __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), va));
    }
    for (; i < len; ++i) y[i] *= alpha;
#else
    for (int64_t i = 0; i < len; ++i) y[i] *= alpha;
#endif
}

class StaticThreadPool {
public:
    explicit StaticThreadPool(int num_threads) : num_threads_(std::max(1, num_threads)) {
        workers_.reserve(static_cast<size_t>(num_threads_ - 1));
        for (int t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~StaticThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    StaticThreadPool(const StaticThreadPool&) = delete;
    StaticThreadPool& operator=(const StaticThreadPool&) = delete;

    template <typename Fn>
    void parallel_for(int64_t total, int64_t min_chunk, Fn&& fn) {
        if (total <= 0) return;
        const int64_t safe_chunk = std::max<int64_t>(1, min_chunk);
        const int64_t max_chunks = (total - 1) / safe_chunk + 1;
        const int active = static_cast<int>(
            std::max<int64_t>(1, std::min<int64_t>(num_threads_, max_chunks)));
        if (active <= 1) {
            fn(0, total);
            return;
        }
        const int64_t chunk = (total + active - 1) / active;
        std::function<void(int)> task = [total, chunk, &fn](int tid) {
            const int64_t begin = static_cast<int64_t>(tid) * chunk;
            const int64_t end = std::min<int64_t>(total, begin + chunk);
            if (begin < end) fn(begin, end);
        };

        std::unique_lock<std::mutex> lock(dispatch_mu_);
        {
            std::lock_guard<std::mutex> gl(mu_);
            current_task_ = &task;
            active_workers_ = active;
            pending_workers_ = active - 1;
            ++generation_;
        }
        cv_start_.notify_all();

        // Main thread runs shard 0
        task(0);

        std::unique_lock<std::mutex> gl(mu_);
        cv_done_.wait(gl, [this]() { return pending_workers_ == 0; });
        current_task_ = nullptr;
    }

    [[nodiscard]] int size() const noexcept { return num_threads_; }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            std::function<void(int)>* task_ptr = nullptr;
            bool run = false;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_start_.wait(lock, [this, seen_gen]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                if (tid < active_workers_ && current_task_ != nullptr) {
                    task_ptr = current_task_;
                    run = true;
                }
            }
            if (run) {
                (*task_ptr)(tid);
                std::lock_guard<std::mutex> lock(mu_);
                if (--pending_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int)>* current_task_ = nullptr;
    int active_workers_ = 0;
    int pending_workers_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

std::string query_cpu_brand() {
#if defined(__APPLE__)
    char buf[128] = {};
    size_t sz = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return std::string(buf);
    }
    return "Apple Silicon CPU";
#elif defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("model name", 0) == 0) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos) {
                size_t start = colon + 1;
                while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
                if (start < line.size()) return line.substr(start);
            }
        }
    }
    return "Linux CPU";
#else
    return "Generic CPU";
#endif
}

class CpuBackend final : public ComputeBackend {
public:
    explicit CpuBackend(int num_threads)
        : num_threads_((num_threads > 0) ? num_threads
                                         : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()))),
          pool_(num_threads_) {
#if defined(__APPLE__)
        caps_.backend_name = "cpu_accelerate_neon";
#elif INFERCORE_HAS_AVX2
        caps_.backend_name = "cpu_avx2_fma";
#else
        caps_.backend_name = "cpu_portable";
#endif
        caps_.device_name = query_cpu_brand();
        caps_.is_gpu = false;
        caps_.unified_memory = true;
        caps_.hardware_threads = static_cast<uint32_t>(num_threads_);
    }

    std::string_view name() const noexcept override { return caps_.backend_name; }
    DeviceCapabilities capabilities() const override { return caps_; }

    void rms_norm(const float* x,
                  const float* weight,
                  float* out,
                  int64_t num_rows,
                  int64_t dim,
                  float eps) override {
        pool_.parallel_for(num_rows, 16, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const float* xr = x + r * dim;
                float* yr = out + r * dim;
                const float sum_sq = dot_f32_simd(xr, xr, dim);
                const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
#if INFERCORE_HAS_NEON
                const float32x4_t vinv = vdupq_n_f32(inv_rms);
                int64_t i = 0;
                for (; i + 4 <= dim; i += 4) {
                    const float32x4_t vx = vld1q_f32(xr + i);
                    const float32x4_t vw = vld1q_f32(weight + i);
                    vst1q_f32(yr + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
                }
                for (; i < dim; ++i) yr[i] = xr[i] * inv_rms * weight[i];
#elif INFERCORE_HAS_AVX2
                const __m256 vinv = _mm256_set1_ps(inv_rms);
                int64_t i = 0;
                for (; i + 8 <= dim; i += 8) {
                    const __m256 vx = _mm256_loadu_ps(xr + i);
                    const __m256 vw = _mm256_loadu_ps(weight + i);
                    _mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
                }
                for (; i < dim; ++i) yr[i] = xr[i] * inv_rms * weight[i];
#else
                for (int64_t i = 0; i < dim; ++i) yr[i] = xr[i] * inv_rms * weight[i];
#endif
            }
        });
    }

    void gemm_f32(const float* a,
                  const float* b,
                  float* c,
                  int64_t m,
                  int64_t n,
                  int64_t k) override {
        if (m <= 0 || n <= 0 || k <= 0) return;
#if defined(__APPLE__)
        // Dispatches directly to Apple Accelerate AMX matrix coprocessor!
        // C[M, N] = A[M, K] @ B[N, K]^T
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                    1.0f, a, static_cast<int>(k),
                    b, static_cast<int>(k),
                    0.0f, c, static_cast<int>(n));
#else
        if (m == 1) {
            pool_.parallel_for(n, 64, [&](int64_t c0, int64_t c1) {
                for (int64_t col = c0; col < c1; ++col) {
                    c[col] = dot_f32_simd(a, b + col * k, k);
                }
            });
            return;
        }
        // Blocked MR=4 multi-token GEMM: streams each weight row B[col, :] ONCE across 4 tokens!
        constexpr int64_t kMr = 4;
        constexpr int64_t kTileN = 64;
        const int64_t num_n_tiles = (n + kTileN - 1) / kTileN;
        const int64_t num_m_panels = (m + kMr - 1) / kMr;
        const int64_t total_tiles = num_m_panels * num_n_tiles;

        pool_.parallel_for(total_tiles, 1, [&](int64_t t0, int64_t t1) {
            for (int64_t ti = t0; ti < t1; ++ti) {
                const int64_t mp = ti / num_n_tiles;
                const int64_t nt = ti % num_n_tiles;
                const int64_t row0 = mp * kMr;
                const int64_t rows_here = std::min<int64_t>(kMr, m - row0);
                const int64_t col0 = nt * kTileN;
                const int64_t col1 = std::min<int64_t>(n, col0 + kTileN);

                if (rows_here == 4) {
                    const float* a0 = a + (row0 + 0) * k;
                    const float* a1 = a + (row0 + 1) * k;
                    const float* a2 = a + (row0 + 2) * k;
                    const float* a3 = a + (row0 + 3) * k;
                    float* c0 = c + (row0 + 0) * n;
                    float* c1 = c + (row0 + 1) * n;
                    float* c2 = c + (row0 + 2) * n;
                    float* c3 = c + (row0 + 3) * n;

                    for (int64_t col = col0; col < col1; ++col) {
                        const float* brow = b + col * k;
#if INFERCORE_HAS_AVX2
                        __m256 v0 = _mm256_setzero_ps();
                        __m256 v1 = _mm256_setzero_ps();
                        __m256 v2 = _mm256_setzero_ps();
                        __m256 v3 = _mm256_setzero_ps();
                        int64_t j = 0;
                        for (; j + 8 <= k; j += 8) {
                            const __m256 bw = _mm256_loadu_ps(brow + j);
                            v0 = _mm256_fmadd_ps(bw, _mm256_loadu_ps(a0 + j), v0);
                            v1 = _mm256_fmadd_ps(bw, _mm256_loadu_ps(a1 + j), v1);
                            v2 = _mm256_fmadd_ps(bw, _mm256_loadu_ps(a2 + j), v2);
                            v3 = _mm256_fmadd_ps(bw, _mm256_loadu_ps(a3 + j), v3);
                        }
                        float s0 = hsum256_ps(v0);
                        float s1 = hsum256_ps(v1);
                        float s2 = hsum256_ps(v2);
                        float s3 = hsum256_ps(v3);
                        for (; j < k; ++j) {
                            const float wv = brow[j];
                            s0 += wv * a0[j];
                            s1 += wv * a1[j];
                            s2 += wv * a2[j];
                            s3 += wv * a3[j];
                        }
                        c0[col] = s0;
                        c1[col] = s1;
                        c2[col] = s2;
                        c3[col] = s3;
#else
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (int64_t j = 0; j < k; ++j) {
                            const float wv = brow[j];
                            s0 += wv * a0[j];
                            s1 += wv * a1[j];
                            s2 += wv * a2[j];
                            s3 += wv * a3[j];
                        }
                        c0[col] = s0;
                        c1[col] = s1;
                        c2[col] = s2;
                        c3[col] = s3;
#endif
                    }
                } else {
                    for (int64_t r = row0; r < row0 + rows_here; ++r) {
                        const float* ar = a + r * k;
                        float* cr = c + r * n;
                        for (int64_t col = col0; col < col1; ++col) {
                            cr[col] = dot_f32_simd(ar, b + col * k, k);
                        }
                    }
                }
            }
        });
#endif
    }

    void gemv_f16(const float* x, const MatrixF16& w, float* y) override {
        const int64_t n = w.rows;
        const int64_t k = w.cols;
        const uint16_t* wdata = w.data.data();

        pool_.parallel_for(n, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint16_t* row = wdata + r * k;
#if INFERCORE_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                int64_t j = 0;
                for (; j + 8 <= k; j += 8) {
                    const float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(row + j));
                    const float32x4_t w0 = vcvt_f32_f16(vget_low_f16(vh));
                    const float32x4_t w1 = vcvt_f32_f16(vget_high_f16(vh));
                    acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + j));
                    acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + j + 4));
                }
                float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
                for (; j < k; ++j) sum += f16_to_f32(row[j]) * x[j];
                y[r] = sum;
#elif INFERCORE_HAS_F16C
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                int64_t j = 0;
                for (; j + 16 <= k; j += 16) {
                    const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j)));
                    const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j + 8)));
                    acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j), acc0);
                    acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + j + 8), acc1);
                }
                __m256 acc = _mm256_add_ps(acc0, acc1);
                for (; j + 8 <= k; j += 8) {
                    const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j)));
                    acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j), acc);
                }
                float sum = hsum256_ps(acc);
                for (; j < k; ++j) sum += f16_to_f32(row[j]) * x[j];
                y[r] = sum;
#else
                float sum = 0.0f;
                for (int64_t j = 0; j < k; ++j) {
                    sum += f16_to_f32(row[j]) * x[j];
                }
                y[r] = sum;
#endif
            }
        });
    }

    // Batched FP16 prefill GEMM: converts each FP16 weight row ONCE across MR=4 tokens!
    void gemm_f16(const float* a, const MatrixF16& w, float* c, int64_t m) override {
        if (m <= 0 || w.rows <= 0 || w.cols <= 0) return;
        if (m == 1) {
            gemv_f16(a, w, c);
            return;
        }
        const int64_t n = w.rows;
        const int64_t k = w.cols;
        const uint16_t* wdata = w.data.data();

        constexpr int64_t kMr = 4;
        constexpr int64_t kTileN = 64;
        const int64_t num_n_tiles = (n + kTileN - 1) / kTileN;
        const int64_t num_m_panels = (m + kMr - 1) / kMr;
        const int64_t total_tiles = num_m_panels * num_n_tiles;

        pool_.parallel_for(total_tiles, 1, [&](int64_t t0, int64_t t1) {
            for (int64_t ti = t0; ti < t1; ++ti) {
                const int64_t mp = ti / num_n_tiles;
                const int64_t nt = ti % num_n_tiles;
                const int64_t row0 = mp * kMr;
                const int64_t rows_here = std::min<int64_t>(kMr, m - row0);
                const int64_t col0 = nt * kTileN;
                const int64_t col1 = std::min<int64_t>(n, col0 + kTileN);

                if (rows_here == 4) {
                    const float* a0 = a + (row0 + 0) * k;
                    const float* a1 = a + (row0 + 1) * k;
                    const float* a2 = a + (row0 + 2) * k;
                    const float* a3 = a + (row0 + 3) * k;
                    float* c0 = c + (row0 + 0) * n;
                    float* c1 = c + (row0 + 1) * n;
                    float* c2 = c + (row0 + 2) * n;
                    float* c3 = c + (row0 + 3) * n;

                    for (int64_t col = col0; col < col1; ++col) {
                        const uint16_t* wrow = wdata + col * k;
#if INFERCORE_HAS_F16C
                        __m256 v0 = _mm256_setzero_ps();
                        __m256 v1 = _mm256_setzero_ps();
                        __m256 v2 = _mm256_setzero_ps();
                        __m256 v3 = _mm256_setzero_ps();
                        int64_t j = 0;
                        for (; j + 8 <= k; j += 8) {
                            const __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + j)));
                            v0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a0 + j), v0);
                            v1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a1 + j), v1);
                            v2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a2 + j), v2);
                            v3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a3 + j), v3);
                        }
                        float s0 = hsum256_ps(v0);
                        float s1 = hsum256_ps(v1);
                        float s2 = hsum256_ps(v2);
                        float s3 = hsum256_ps(v3);
                        for (; j < k; ++j) {
                            const float wf = f16_to_f32(wrow[j]);
                            s0 += wf * a0[j];
                            s1 += wf * a1[j];
                            s2 += wf * a2[j];
                            s3 += wf * a3[j];
                        }
#elif INFERCORE_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        float32x4_t v0 = vdupq_n_f32(0.0f);
                        float32x4_t v1 = vdupq_n_f32(0.0f);
                        float32x4_t v2 = vdupq_n_f32(0.0f);
                        float32x4_t v3 = vdupq_n_f32(0.0f);
                        int64_t j = 0;
                        for (; j + 4 <= k; j += 4) {
                            const float32x4_t wf = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(wrow + j)));
                            v0 = vfmaq_f32(v0, wf, vld1q_f32(a0 + j));
                            v1 = vfmaq_f32(v1, wf, vld1q_f32(a1 + j));
                            v2 = vfmaq_f32(v2, wf, vld1q_f32(a2 + j));
                            v3 = vfmaq_f32(v3, wf, vld1q_f32(a3 + j));
                        }
                        float s0 = vaddvq_f32(v0);
                        float s1 = vaddvq_f32(v1);
                        float s2 = vaddvq_f32(v2);
                        float s3 = vaddvq_f32(v3);
                        for (; j < k; ++j) {
                            const float wf = f16_to_f32(wrow[j]);
                            s0 += wf * a0[j];
                            s1 += wf * a1[j];
                            s2 += wf * a2[j];
                            s3 += wf * a3[j];
                        }
#else
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (int64_t j = 0; j < k; ++j) {
                            const float wf = f16_to_f32(wrow[j]);
                            s0 += wf * a0[j];
                            s1 += wf * a1[j];
                            s2 += wf * a2[j];
                            s3 += wf * a3[j];
                        }
#endif
                        c0[col] = s0;
                        c1[col] = s1;
                        c2[col] = s2;
                        c3[col] = s3;
                    }
                } else {
                    for (int64_t col = col0; col < col1; ++col) {
                        const uint16_t* wrow = wdata + col * k;
                        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if INFERCORE_HAS_F16C
                        __m256 acc[4];
                        for (int64_t r = 0; r < rows_here; ++r) acc[r] = _mm256_setzero_ps();
                        int64_t j = 0;
                        for (; j + 8 <= k; j += 8) {
                            const __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + j)));
                            for (int64_t r = 0; r < rows_here; ++r) {
                                acc[r] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a + (row0 + r) * k + j), acc[r]);
                            }
                        }
                        for (int64_t r = 0; r < rows_here; ++r) s[r] = hsum256_ps(acc[r]);
                        for (; j < k; ++j) {
                            const float wf = f16_to_f32(wrow[j]);
                            for (int64_t r = 0; r < rows_here; ++r) s[r] += wf * a[(row0 + r) * k + j];
                        }
#else
                        for (int64_t j = 0; j < k; ++j) {
                            const float wf = f16_to_f32(wrow[j]);
                            for (int64_t r = 0; r < rows_here; ++r) s[r] += wf * a[(row0 + r) * k + j];
                        }
#endif
                        for (int64_t r = 0; r < rows_here; ++r) c[(row0 + r) * n + col] = s[r];
                    }
                }
            }
        });
    }

    void gemv_i8(const float* x, const QuantizedMatrixI8& w, float* y) override {
        const int64_t n = w.rows;
        const int64_t k = w.cols;
        const int64_t gs = w.group_size;
        const int64_t groups_per_row = k / gs;
        const int8_t* qdata = w.data.data();
        const float* scales = w.scales.data();

        pool_.parallel_for(n, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const int8_t* row_q = qdata + r * k;
                const float* row_s = scales + r * groups_per_row;
                float total = 0.0f;
                for (int64_t g = 0; g < groups_per_row; ++g) {
                    const int8_t* gq = row_q + g * gs;
                    const float* gx = x + g * gs;
#if INFERCORE_HAS_NEON
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    int64_t i = 0;
                    for (; i + 8 <= gs; i += 8) {
                        const int8x8_t q8 = vld1_s8(gq + i);
                        const int16x8_t q16 = vmovl_s8(q8);
                        const float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                        const float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                        acc0 = vfmaq_f32(acc0, qf0, vld1q_f32(gx + i));
                        acc1 = vfmaq_f32(acc1, qf1, vld1q_f32(gx + i + 4));
                    }
                    float gsum = vaddvq_f32(vaddq_f32(acc0, acc1));
                    for (; i < gs; ++i) gsum += static_cast<float>(gq[i]) * gx[i];
#elif INFERCORE_HAS_AVX2
                    __m256 acc = _mm256_setzero_ps();
                    int64_t i = 0;
                    for (; i + 8 <= gs; i += 8) {
                        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(gq + i));
                        const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                        acc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(gx + i), acc);
                    }
                    float gsum = hsum256_ps(acc);
                    for (; i < gs; ++i) gsum += static_cast<float>(gq[i]) * gx[i];
#else
                    float gsum = 0.0f;
                    for (int64_t i = 0; i < gs; ++i) gsum += static_cast<float>(gq[i]) * gx[i];
#endif
                    total += gsum * row_s[g];
                }
                y[r] = total;
            }
        });
    }

    // Batched INT8 prefill GEMM: dequantizes each INT8 weight group ONCE across MR=4 tokens!
    void gemm_i8(const float* a, const QuantizedMatrixI8& w, float* c, int64_t m) override {
        if (m <= 0 || w.rows <= 0 || w.cols <= 0) return;
        if (m == 1) {
            gemv_i8(a, w, c);
            return;
        }
        const int64_t n = w.rows;
        const int64_t k = w.cols;
        const int64_t gs = w.group_size;
        const int64_t groups_per_row = k / gs;
        const int8_t* qdata = w.data.data();
        const float* scales = w.scales.data();

        constexpr int64_t kMr = 4;
        constexpr int64_t kTileN = 64;
        const int64_t num_n_tiles = (n + kTileN - 1) / kTileN;
        const int64_t num_m_panels = (m + kMr - 1) / kMr;
        const int64_t total_tiles = num_m_panels * num_n_tiles;

        pool_.parallel_for(total_tiles, 1, [&](int64_t t0, int64_t t1) {
            for (int64_t ti = t0; ti < t1; ++ti) {
                const int64_t mp = ti / num_n_tiles;
                const int64_t nt = ti % num_n_tiles;
                const int64_t row0 = mp * kMr;
                const int64_t rows_here = std::min<int64_t>(kMr, m - row0);
                const int64_t col0 = nt * kTileN;
                const int64_t col1 = std::min<int64_t>(n, col0 + kTileN);

                for (int64_t col = col0; col < col1; ++col) {
                    const int8_t* row_q = qdata + col * k;
                    const float* row_s = scales + col * groups_per_row;
                    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int64_t g = 0; g < groups_per_row; ++g) {
                        const int8_t* gq = row_q + g * gs;
                        const float s = row_s[g];
                        const int64_t goff = g * gs;
#if INFERCORE_HAS_AVX2
                        __m256 acc[4];
                        for (int64_t r = 0; r < rows_here; ++r) acc[r] = _mm256_setzero_ps();
                        int64_t i = 0;
                        for (; i + 8 <= gs; i += 8) {
                            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(gq + i));
                            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                            for (int64_t r = 0; r < rows_here; ++r) {
                                acc[r] = _mm256_fmadd_ps(qf, _mm256_loadu_ps(a + (row0 + r) * k + goff + i), acc[r]);
                            }
                        }
                        float gsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int64_t r = 0; r < rows_here; ++r) gsum[r] = hsum256_ps(acc[r]);
                        for (; i < gs; ++i) {
                            const float qf = static_cast<float>(gq[i]);
                            for (int64_t r = 0; r < rows_here; ++r) gsum[r] += qf * a[(row0 + r) * k + goff + i];
                        }
                        for (int64_t r = 0; r < rows_here; ++r) tot[r] += gsum[r] * s;
#else
                        float gsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int64_t i = 0; i < gs; ++i) {
                            const float qf = static_cast<float>(gq[i]);
                            for (int64_t r = 0; r < rows_here; ++r) {
                                gsum[r] += qf * a[(row0 + r) * k + goff + i];
                            }
                        }
                        for (int64_t r = 0; r < rows_here; ++r) tot[r] += gsum[r] * s;
#endif
                    }
                    for (int64_t r = 0; r < rows_here; ++r) c[(row0 + r) * n + col] = tot[r];
                }
            }
        });
    }

    void gemv_i4(const float* x, const QuantizedMatrixI4& w, float* y) override {
        const int64_t n = w.rows;
        const int64_t k = w.cols;
        const int64_t gs = w.group_size;
        const int64_t groups_per_row = k / gs;
        const int64_t packed_cols = k / 2;
        const int64_t packed_gs = gs / 2;
        const uint8_t* pdata = w.packed.data();
        const float* scales = w.scales.data();

        pool_.parallel_for(n, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* row_p = pdata + r * packed_cols;
                const float* row_s = scales + r * groups_per_row;
                float total = 0.0f;
                for (int64_t g = 0; g < groups_per_row; ++g) {
                    const uint8_t* gp = row_p + g * packed_gs;
                    const float* gx = x + g * gs;
                    float gsum = 0.0f;
#if INFERCORE_HAS_NEON
                    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
                    const int16x8_t bias_8 = vdupq_n_s16(8);
                    float32x4_t acc_even = vdupq_n_f32(0.0f);
                    float32x4_t acc_odd = vdupq_n_f32(0.0f);
                    int64_t bi = 0;
                    for (; bi + 8 <= packed_gs; bi += 8) {
                        const uint8x8_t raw = vld1_u8(gp + bi);
                        const int16x8_t lo16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vand_u8(raw, mask_lo))), bias_8);
                        const int16x8_t hi16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vshr_n_u8(raw, 4))), bias_8);

                        const float32x4_t qe0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                        const float32x4_t qe1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                        const float32x4_t qo0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                        const float32x4_t qo1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));

                        const float32x4x2_t xv0 = vld2q_f32(gx + 2 * bi);
                        const float32x4x2_t xv1 = vld2q_f32(gx + 2 * bi + 8);
                        acc_even = vfmaq_f32(acc_even, qe0, xv0.val[0]);
                        acc_odd = vfmaq_f32(acc_odd, qo0, xv0.val[1]);
                        acc_even = vfmaq_f32(acc_even, qe1, xv1.val[0]);
                        acc_odd = vfmaq_f32(acc_odd, qo1, xv1.val[1]);
                    }
                    gsum = vaddvq_f32(vaddq_f32(acc_even, acc_odd));
                    for (; bi < packed_gs; ++bi) {
                        const uint8_t b = gp[bi];
                        const float q0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                        const float q1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                        gsum += q0 * gx[2 * bi] + q1 * gx[2 * bi + 1];
                    }
#elif INFERCORE_HAS_AVX2
                    const __m128i mask_lo = _mm_set1_epi8(0x0F);
                    const __m256i bias8 = _mm256_set1_epi32(8);
                    __m256 acc = _mm256_setzero_ps();
                    int64_t bi = 0;
                    for (; bi + 4 <= packed_gs; bi += 4) {
                        uint32_t raw4 = 0;
                        std::memcpy(&raw4, gp + bi, 4);
                        const __m128i bytes = _mm_cvtsi32_si128(static_cast<int>(raw4));
                        const __m128i lo = _mm_and_si128(bytes, mask_lo);
                        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
                        const __m128i inter = _mm_unpacklo_epi8(lo, hi);
                        const __m256 qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(inter), bias8));
                        acc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(gx + 2 * bi), acc);
                    }
                    gsum = hsum256_ps(acc);
                    for (; bi < packed_gs; ++bi) {
                        const uint8_t b = gp[bi];
                        const float q0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                        const float q1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                        gsum += q0 * gx[2 * bi] + q1 * gx[2 * bi + 1];
                    }
#else
                    for (int64_t bi = 0; bi < packed_gs; ++bi) {
                        const uint8_t b = gp[bi];
                        const float q0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                        const float q1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                        gsum += q0 * gx[2 * bi] + q1 * gx[2 * bi + 1];
                    }
#endif
                    total += gsum * row_s[g];
                }
                y[r] = total;
            }
        });
    }

    // Batched INT4 prefill GEMM: unpacks packed INT4 nibbles ONCE across MR=4 tokens!
    void gemm_i4(const float* a, const QuantizedMatrixI4& w, float* c, int64_t m) override {
        if (m <= 0 || w.rows <= 0 || w.cols <= 0) return;
        if (m == 1) {
            gemv_i4(a, w, c);
            return;
        }
        const int64_t n = w.rows;
        const int64_t k = w.cols;
        const int64_t gs = w.group_size;
        const int64_t groups_per_row = k / gs;
        const int64_t packed_cols = k / 2;
        const int64_t packed_gs = gs / 2;
        const uint8_t* pdata = w.packed.data();
        const float* scales = w.scales.data();

        constexpr int64_t kMr = 4;
        constexpr int64_t kTileN = 64;
        const int64_t num_n_tiles = (n + kTileN - 1) / kTileN;
        const int64_t num_m_panels = (m + kMr - 1) / kMr;
        const int64_t total_tiles = num_m_panels * num_n_tiles;

        pool_.parallel_for(total_tiles, 1, [&](int64_t t0, int64_t t1) {
            for (int64_t ti = t0; ti < t1; ++ti) {
                const int64_t mp = ti / num_n_tiles;
                const int64_t nt = ti % num_n_tiles;
                const int64_t row0 = mp * kMr;
                const int64_t rows_here = std::min<int64_t>(kMr, m - row0);
                const int64_t col0 = nt * kTileN;
                const int64_t col1 = std::min<int64_t>(n, col0 + kTileN);

                for (int64_t col = col0; col < col1; ++col) {
                    const uint8_t* row_p = pdata + col * packed_cols;
                    const float* row_s = scales + col * groups_per_row;
                    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int64_t g = 0; g < groups_per_row; ++g) {
                        const uint8_t* gp = row_p + g * packed_gs;
                        const float s = row_s[g];
                        const int64_t goff = g * gs;
#if INFERCORE_HAS_AVX2
                        const __m128i mask_lo = _mm_set1_epi8(0x0F);
                        const __m256i bias8 = _mm256_set1_epi32(8);
                        __m256 acc[4];
                        for (int64_t r = 0; r < rows_here; ++r) acc[r] = _mm256_setzero_ps();
                        int64_t bi = 0;
                        for (; bi + 4 <= packed_gs; bi += 4) {
                            uint32_t raw4 = 0;
                            std::memcpy(&raw4, gp + bi, 4);
                            const __m128i bytes = _mm_cvtsi32_si128(static_cast<int>(raw4));
                            const __m128i lo = _mm_and_si128(bytes, mask_lo);
                            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
                            const __m128i inter = _mm_unpacklo_epi8(lo, hi);
                            const __m256 qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(inter), bias8));
                            for (int64_t r = 0; r < rows_here; ++r) {
                                acc[r] = _mm256_fmadd_ps(qf, _mm256_loadu_ps(a + (row0 + r) * k + goff + 2 * bi), acc[r]);
                            }
                        }
                        float gsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int64_t r = 0; r < rows_here; ++r) gsum[r] = hsum256_ps(acc[r]);
                        for (; bi < packed_gs; ++bi) {
                            const uint8_t b = gp[bi];
                            const float q0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                            const float q1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                            for (int64_t r = 0; r < rows_here; ++r) {
                                const float* ax = a + (row0 + r) * k + goff;
                                gsum[r] += q0 * ax[2 * bi] + q1 * ax[2 * bi + 1];
                            }
                        }
                        for (int64_t r = 0; r < rows_here; ++r) tot[r] += gsum[r] * s;
#else
                        float gsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int64_t bi = 0; bi < packed_gs; ++bi) {
                            const uint8_t b = gp[bi];
                            const float q0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                            const float q1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                            for (int64_t r = 0; r < rows_here; ++r) {
                                const float* ax = a + (row0 + r) * k + goff;
                                gsum[r] += q0 * ax[2 * bi] + q1 * ax[2 * bi + 1];
                            }
                        }
                        for (int64_t r = 0; r < rows_here; ++r) tot[r] += gsum[r] * s;
#endif
                    }
                    for (int64_t r = 0; r < rows_here; ++r) c[(row0 + r) * n + col] = tot[r];
                }
            }
        });
    }

    // Tiled Online-Softmax FlashAttention-2 (O(B_c) scratch memory per head, zero O(N^2) matrix).
    void flash_attention_causal(const float* q,
                                const float* k,
                                const float* v,
                                float* out,
                                int64_t seq_q,
                                int64_t seq_kv,
                                int64_t num_q_heads,
                                int64_t num_kv_heads,
                                int64_t head_dim,
                                int64_t query_pos_offset) override {
        constexpr int64_t kTileKV = 64;
        const int64_t group_size = num_q_heads / num_kv_heads;
        const int64_t q_tok_stride = num_q_heads * head_dim;
        const int64_t kv_tok_stride = num_kv_heads * head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        const int64_t total_work = seq_q * num_q_heads;
        pool_.parallel_for(total_work, 4, [&](int64_t w0, int64_t w1) {
            alignas(64) float tile_scores[kTileKV];
            for (int64_t wi = w0; wi < w1; ++wi) {
                const int64_t qi = wi / num_q_heads;
                const int64_t qh = wi % num_q_heads;
                const int64_t kvh = qh / group_size;
                const int64_t max_kv = std::min<int64_t>(seq_kv - 1, query_pos_offset + qi);

                const float* q_ptr = q + qi * q_tok_stride + qh * head_dim;
                float* o_ptr = out + qi * q_tok_stride + qh * head_dim;
                std::fill(o_ptr, o_ptr + head_dim, 0.0f);

                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;

                for (int64_t kv_start = 0; kv_start <= max_kv; kv_start += kTileKV) {
                    const int64_t kv_end = std::min<int64_t>(max_kv + 1, kv_start + kTileKV);
                    const int64_t tile_len = kv_end - kv_start;

                    float tile_max = -std::numeric_limits<float>::infinity();
                    for (int64_t t = 0; t < tile_len; ++t) {
                        const float* k_ptr = k + (kv_start + t) * kv_tok_stride + kvh * head_dim;
                        const float s = dot_f32_simd(q_ptr, k_ptr, head_dim) * scale;
                        tile_scores[t] = s;
                        if (s > tile_max) tile_max = s;
                    }

                    const float m_new = std::max(m_i, tile_max);
                    const float alpha = (l_i > 0.0f) ? std::exp(m_i - m_new) : 0.0f;
                    if (alpha != 1.0f && l_i > 0.0f) {
                        scale_f32_simd(alpha, o_ptr, head_dim);
                    }

                    float tile_sum = 0.0f;
                    for (int64_t t = 0; t < tile_len; ++t) {
                        const float p = std::exp(tile_scores[t] - m_new);
                        tile_sum += p;
                        const float* v_ptr = v + (kv_start + t) * kv_tok_stride + kvh * head_dim;
                        axpy_f32_simd(p, v_ptr, o_ptr, head_dim);
                    }
                    l_i = alpha * l_i + tile_sum;
                    m_i = m_new;
                }

                if (l_i > 0.0f) {
                    scale_f32_simd(1.0f / l_i, o_ptr, head_dim);
                }
            }
        });
    }

    // Online-Softmax Causal GQA Attention directly over PagedKVCache physical block tables (zero gather copy).
    void paged_attention_causal(const float* q,
                                const float* k_pool,
                                const float* v_pool,
                                const int32_t* block_table,
                                float* out,
                                int64_t seq_q,
                                int64_t context_len,
                                int64_t num_layers,
                                int64_t layer_idx,
                                int64_t block_size,
                                int64_t num_q_heads,
                                int64_t num_kv_heads,
                                int64_t head_dim,
                                int64_t query_pos_offset) override {
        if (seq_q <= 0 || context_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
            head_dim <= 0 || block_size <= 0) {
            return;
        }
        const int64_t group_size = num_q_heads / num_kv_heads;
        const int64_t q_tok_stride = num_q_heads * head_dim;
        const int64_t kv_dim = num_kv_heads * head_dim;
        const size_t block_floats = static_cast<size_t>(num_layers * block_size * kv_dim);
        const size_t layer_offset = static_cast<size_t>(layer_idx * block_size * kv_dim);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        const int64_t total_work = seq_q * num_q_heads;
        pool_.parallel_for(total_work, 4, [&](int64_t w0, int64_t w1) {
            alignas(64) float stack_scores[64];
            std::vector<float> heap_scores;
            float* blk_scores = stack_scores;
            if (block_size > 64) {
                heap_scores.resize(static_cast<size_t>(block_size));
                blk_scores = heap_scores.data();
            }

            for (int64_t wi = w0; wi < w1; ++wi) {
                const int64_t qi = wi / num_q_heads;
                const int64_t qh = wi % num_q_heads;
                const int64_t kvh = qh / group_size;
                const int64_t max_kv = std::min<int64_t>(context_len - 1, query_pos_offset + qi);

                const float* q_ptr = q + qi * q_tok_stride + qh * head_dim;
                float* o_ptr = out + qi * q_tok_stride + qh * head_dim;
                std::fill(o_ptr, o_ptr + head_dim, 0.0f);
                if (max_kv < 0) continue;

                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;

                const int64_t attend_len = max_kv + 1;
                const int64_t num_blks = (attend_len + block_size - 1) / block_size;
                for (int64_t lb = 0; lb < num_blks; ++lb) {
                    const int32_t phys = block_table[lb];
                    const int64_t tokens_in_blk = std::min<int64_t>(block_size, attend_len - lb * block_size);
                    const size_t blk_base = static_cast<size_t>(phys) * block_floats + layer_offset;

                    float blk_max = -std::numeric_limits<float>::infinity();
                    for (int64_t s = 0; s < tokens_in_blk; ++s) {
                        const float* k_ptr = k_pool + blk_base + static_cast<size_t>(s * kv_dim + kvh * head_dim);
                        const float sc = dot_f32_simd(q_ptr, k_ptr, head_dim) * scale;
                        blk_scores[s] = sc;
                        if (sc > blk_max) blk_max = sc;
                    }

                    const float m_new = std::max(m_i, blk_max);
                    const float alpha = (l_i > 0.0f) ? std::exp(m_i - m_new) : 0.0f;
                    if (alpha != 1.0f && l_i > 0.0f) {
                        scale_f32_simd(alpha, o_ptr, head_dim);
                    }

                    float blk_sum = 0.0f;
                    for (int64_t s = 0; s < tokens_in_blk; ++s) {
                        const float p = std::exp(blk_scores[s] - m_new);
                        blk_sum += p;
                        const float* v_ptr = v_pool + blk_base + static_cast<size_t>(s * kv_dim + kvh * head_dim);
                        axpy_f32_simd(p, v_ptr, o_ptr, head_dim);
                    }
                    l_i = alpha * l_i + blk_sum;
                    m_i = m_new;
                }

                if (l_i > 0.0f) {
                    scale_f32_simd(1.0f / l_i, o_ptr, head_dim);
                }
            }
        });
    }

private:
    int num_threads_ = 1;
    StaticThreadPool pool_;
    DeviceCapabilities caps_;
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_backend(int num_threads) {
    return std::make_unique<CpuBackend>(num_threads);
}

#if !defined(__APPLE__)
std::unique_ptr<ComputeBackend> create_metal_backend() {
    return nullptr;
}

struct MetalResidentEngine::Impl {};
MetalResidentEngine::MetalResidentEngine(const TransformerModel&, WeightPrecision, int64_t) {
    throw std::runtime_error("MetalResidentEngine is only supported on Apple Silicon macOS");
}
MetalResidentEngine::~MetalResidentEngine() = default;
MetalResidentEngine::MetalResidentEngine(MetalResidentEngine&&) noexcept = default;
MetalResidentEngine& MetalResidentEngine::operator=(MetalResidentEngine&&) noexcept = default;
bool MetalResidentEngine::is_available() noexcept { return false; }
const ModelConfig& MetalResidentEngine::config() const noexcept { std::terminate(); }
WeightPrecision MetalResidentEngine::precision() const noexcept { return WeightPrecision::F16; }
std::string MetalResidentEngine::device_name() const { return "unavailable"; }
double MetalResidentEngine::pack_time_ms() const noexcept { return 0.0; }
size_t MetalResidentEngine::packed_weight_bytes() const noexcept { return 0; }
int64_t MetalResidentEngine::max_seq_len() const noexcept { return 0; }
void MetalResidentEngine::reset_kv_cache() noexcept {}
void MetalResidentEngine::forward_token(int32_t, int64_t, std::vector<float>&, bool) {}
void MetalResidentEngine::forward_prefill(std::span<const int32_t>, int64_t, std::vector<float>&) {}
GenerationResult MetalResidentEngine::generate(std::span<const int32_t>, int32_t, const SamplingParams&) {
    return {};
}
#endif

}  // namespace infercore
