#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "infercore/tensor.hpp"

namespace infercore {

/// Hardware capabilities reported by an active ComputeBackend.
struct DeviceCapabilities {
    std::string backend_name;
    std::string device_name;
    bool is_gpu = false;
    bool unified_memory = true;
    uint32_t hardware_threads = 1;
    uint64_t recommended_working_set_bytes = 0;
};

/// Group-wise symmetric INT8 weight matrix [rows, cols].
/// Each contiguous group of `group_size` weights along `cols` shares one FP32 scale:
///   w_approx = static_cast<float>(q[r, c]) * scales[r * groups_per_row + c / group_size]
/// Storage cost: 1.0 + (4.0 / group_size) bytes/param (1.125 B/param at group_size=32).
struct QuantizedMatrixI8 {
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t group_size = 32;
    uint64_t cache_id = 0;       // Unique monotonic ID for GPU persistent buffer caching
    std::vector<int8_t> data;    // [rows * cols]
    std::vector<float> scales;   // [rows * (cols / group_size)]

    [[nodiscard]] size_t nbytes() const noexcept {
        return data.size() * sizeof(int8_t) + scales.size() * sizeof(float);
    }
    [[nodiscard]] double bytes_per_param() const noexcept {
        return (rows * cols > 0) ? static_cast<double>(nbytes()) / static_cast<double>(rows * cols)
                                 : 0.0;
    }
};

/// Group-wise symmetric packed INT4 weight matrix [rows, cols] (cols must be even).
/// Two 4-bit signed values in [-8, +7] are biased by +8 into [0, 15] and packed per byte:
///   low nibble  (byte & 0x0F) - 8  -> even column (2*j)
///   high nibble (byte >> 4)   - 8  -> odd column  (2*j + 1)
/// Storage cost: 0.5 + (4.0 / group_size) bytes/param (0.625 B/param at group_size=32).
struct QuantizedMatrixI4 {
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t group_size = 32;
    uint64_t cache_id = 0;        // Unique monotonic ID for GPU persistent buffer caching
    std::vector<uint8_t> packed;  // [rows * (cols / 2)]
    std::vector<float> scales;    // [rows * (cols / group_size)]

    [[nodiscard]] size_t nbytes() const noexcept {
        return packed.size() * sizeof(uint8_t) + scales.size() * sizeof(float);
    }
    [[nodiscard]] double bytes_per_param() const noexcept {
        return (rows * cols > 0) ? static_cast<double>(nbytes()) / static_cast<double>(rows * cols)
                                 : 0.0;
    }
};

/// FP16 contiguous row-major weight matrix [rows, cols] (IEEE-754 binary16).
struct MatrixF16 {
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t cache_id = 0;       // Unique monotonic ID for GPU persistent buffer caching
    std::vector<uint16_t> data;  // [rows * cols]

    [[nodiscard]] size_t nbytes() const noexcept { return data.size() * sizeof(uint16_t); }
};

/// Monotonic cache ID allocator for immutable weight matrices.
[[nodiscard]] uint64_t allocate_matrix_cache_id() noexcept;

/// Quantization and conversion helpers.
[[nodiscard]] MatrixF16 convert_to_f16_matrix(const TensorView& weight);
[[nodiscard]] QuantizedMatrixI8 quantize_matrix_i8(const TensorView& weight, int64_t group_size = 32);
[[nodiscard]] QuantizedMatrixI4 quantize_matrix_i4(const TensorView& weight, int64_t group_size = 32);
[[nodiscard]] std::vector<float> dequantize_matrix_i8(const QuantizedMatrixI8& q);
[[nodiscard]] std::vector<float> dequantize_matrix_i4(const QuantizedMatrixI4& q);

/// Vertical row-concatenation helpers for Fused QKV and Fused Gate+Up projections.
/// Preserves exact per-row quantized weights and group scales with zero precision loss.
[[nodiscard]] MatrixF16 concat_f16_rows(std::span<const MatrixF16> parts);
[[nodiscard]] QuantizedMatrixI8 concat_i8_rows(std::span<const QuantizedMatrixI8> parts);
[[nodiscard]] QuantizedMatrixI4 concat_i4_rows(std::span<const QuantizedMatrixI4> parts);

/// Abstract hardware compute backend (CPU AVX2/AMX+NEON, Apple Metal MSL, CUDA).
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual DeviceCapabilities capabilities() const = 0;

    /// Batched RMSNorm: for each row r in [0, num_rows), out[r] = rms_norm(x[r], weight, eps).
    virtual void rms_norm(const float* x,
                          const float* weight,
                          float* out,
                          int64_t num_rows,
                          int64_t dim,
                          float eps) = 0;

    /// Row-major GEMM: C[M, N] = A[M, K] @ B[N, K]^T.
    virtual void gemm_f32(const float* a,
                          const float* b,
                          float* c,
                          int64_t m,
                          int64_t n,
                          int64_t k) = 0;

    /// FP16-weight / FP32-activation GEMV: y[N] = W_f16[N, K] @ x[K].
    virtual void gemv_f16(const float* x, const MatrixF16& w, float* y) = 0;

    /// Group-wise INT8 quantized GEMV: y[N] = dequant(W_q8[N, K]) @ x[K].
    virtual void gemv_i8(const float* x, const QuantizedMatrixI8& w, float* y) = 0;

    /// Group-wise INT4 packed quantized GEMV: y[N] = dequant(W_q4[N, K]) @ x[K].
    virtual void gemv_i4(const float* x, const QuantizedMatrixI4& w, float* y) = 0;

    /// Batched FP16-weight / FP32-activation prefill GEMM: C[M, N] = A[M, K] @ W_f16[N, K]^T.
    virtual void gemm_f16(const float* a, const MatrixF16& w, float* c, int64_t m) {
        for (int64_t r = 0; r < m; ++r) {
            gemv_f16(a + r * w.cols, w, c + r * w.rows);
        }
    }

    /// Batched group-wise INT8 prefill GEMM: C[M, N] = A[M, K] @ dequant(W_q8[N, K])^T.
    virtual void gemm_i8(const float* a, const QuantizedMatrixI8& w, float* c, int64_t m) {
        for (int64_t r = 0; r < m; ++r) {
            gemv_i8(a + r * w.cols, w, c + r * w.rows);
        }
    }

    /// Batched group-wise INT4 prefill GEMM: C[M, N] = A[M, K] @ dequant(W_q4[N, K])^T.
    virtual void gemm_i4(const float* a, const QuantizedMatrixI4& w, float* c, int64_t m) {
        for (int64_t r = 0; r < m; ++r) {
            gemv_i4(a + r * w.cols, w, c + r * w.rows);
        }
    }

    /// Tiled online-softmax FlashAttention-2 with Grouped-Query Attention (GQA) and causal mask.
    ///
    /// Shapes (contiguous row-major):
    ///   q: [seq_q, num_q_heads, head_dim]
    ///   k: [seq_kv, num_kv_heads, head_dim]
    ///   v: [seq_kv, num_kv_heads, head_dim]
    ///   out: [seq_q, num_q_heads, head_dim]
    ///
    /// Causal constraint: query at index `qi` occupies absolute sequence position
    /// `q_pos = query_pos_offset + qi` and attends to all KV positions `kv_pos <= q_pos`.
    ///   - Full prefill:    seq_q = S, seq_kv = S, query_pos_offset = 0
    ///   - Chunked prefill: seq_q = C, seq_kv = offset + C, query_pos_offset = offset
    ///   - Single decode:   seq_q = 1, seq_kv = T, query_pos_offset = T - 1
    virtual void flash_attention_causal(const float* q,
                                        const float* k,
                                        const float* v,
                                        float* out,
                                        int64_t seq_q,
                                        int64_t seq_kv,
                                        int64_t num_q_heads,
                                        int64_t num_kv_heads,
                                        int64_t head_dim,
                                        int64_t query_pos_offset = 0) = 0;

    /// Online-softmax causal GQA attention directly over PagedKVCache physical block tables.
    /// Zero gather copy: reads K/V from `k_pool`/`v_pool` using layout:
    ///   offset(phys_block, layer_idx, slot) = ((phys_block * num_layers + layer_idx) * block_size + slot) * kv_dim
    /// where `phys_block = block_table[kv_pos / block_size]` and `slot = kv_pos % block_size`.
    virtual void paged_attention_causal(const float* q,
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
                                        int64_t query_pos_offset = 0) = 0;

    /// Optional hook for GPU backends to release cached persistent weight buffers.
    virtual void clear_buffer_cache() {}
};

/// Create the CPU backend (Apple Accelerate AMX + ARM64 NEON / x86_64 AVX2+FMA multithreaded kernels).
[[nodiscard]] std::unique_ptr<ComputeBackend> create_cpu_backend(int num_threads = 0);

/// Create the runtime-compiled Apple Metal MSL GPU backend.
/// Returns nullptr cleanly if Metal is unsupported or no GPU device is available.
[[nodiscard]] std::unique_ptr<ComputeBackend> create_metal_backend();

/// Exact scalar O(N^2) reference causal GQA attention (for numerical verification).
void naive_attention_causal_ref(const float* q,
                                const float* k,
                                const float* v,
                                float* out,
                                int64_t seq_q,
                                int64_t seq_kv,
                                int64_t num_q_heads,
                                int64_t num_kv_heads,
                                int64_t head_dim,
                                int64_t query_pos_offset = 0);

}  // namespace infercore
