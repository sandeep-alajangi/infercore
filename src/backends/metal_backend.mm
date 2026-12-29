#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "infercore/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace infercore {

namespace {

// Runtime-compiled Metal Shading Language (MSL) kernel library.
// Compiled on the fly via MTLDevice::newLibraryWithSource — requires zero `xcrun metal` toolchain!
static const char* kInfercoreMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// 1. Batched RMSNorm: threadgroup-cooperative parallel reduction
//    One threadgroup per row, 256 threads per threadgroup (8 SIMD groups of 32).
// -----------------------------------------------------------------------------
struct RmsNormParams {
    uint dim;
    float eps;
};

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float* xr = x + row * p.dim;
    device float* yr = out + row * p.dim;

    float local_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = xr[i];
        local_sq = fma(v, v, local_sq);
    }

    float sg_sum = simd_sum(local_sq);
    threadgroup float shared_sums[32];
    if (simd_lane == 0) {
        shared_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31) / 32;
    float total_sq = 0.0f;
    if (simd_id == 0) {
        float val = (simd_lane < num_sg) ? shared_sums[simd_lane] : 0.0f;
        total_sq = simd_sum(val);
        if (simd_lane == 0) {
            shared_sums[0] = rsqrt(total_sq / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sums[0];
    for (uint i = tid; i < p.dim; i += tg_size) {
        yr[i] = xr[i] * inv_rms * weight[i];
    }
}

// -----------------------------------------------------------------------------
// 2. FP16-weight / FP32-activation GEMV: y[row] = dot(W_f16[row], x)
//    4 SIMD-groups (128 threads) per threadgroup; each SIMD-group computes 1 row.
// -----------------------------------------------------------------------------
struct GemvParams {
    uint rows;
    uint cols;
    uint group_size;
    uint groups_per_row;
};

kernel void gemv_f16(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    device const half* wrow = w + row * p.cols;
    float acc = 0.0f;
    if ((p.cols & 3u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const half4* w4 = reinterpret_cast<device const half4*>(wrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint j = lane; j < cols4; j += 32u) {
            float4 wf = float4(w4[j]);
            float4 xf = x4[j];
            acc += dot(wf, xf);
        }
    } else {
        for (uint j = lane; j < p.cols; j += 32u) {
            acc = fma(float(wrow[j]), x[j], acc);
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = sum;
    }
}

// -----------------------------------------------------------------------------
// 3. Group-wise INT8 quantized GEMV: y[row] = sum_g scale[row,g] * dot(q[row,g], x[g])
// -----------------------------------------------------------------------------
kernel void gemv_i8_group(
    device const float* x [[buffer(0)]],
    device const char* q [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    device const char* qrow = q + row * p.cols;
    device const float* srow = scales + row * p.groups_per_row;
    float acc = 0.0f;

    if ((p.cols & 3u) == 0u && (p.group_size & 3u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const char4* q4 = reinterpret_cast<device const char4*>(qrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint j4 = lane; j4 < cols4; j4 += 32u) {
            uint col = j4 * 4u;
            float s = srow[col / p.group_size];
            float4 qf = float4(q4[j4]);
            acc = fma(dot(qf, x4[j4]), s, acc);
        }
    } else {
        for (uint j = lane; j < p.cols; j += 32u) {
            float s = srow[j / p.group_size];
            acc = fma(float(qrow[j]) * x[j], s, acc);
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = sum;
    }
}

// -----------------------------------------------------------------------------
// 4. Group-wise packed INT4 quantized GEMV (2 biased nibbles per byte)
// -----------------------------------------------------------------------------
kernel void gemv_i4_group(
    device const float* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    uint packed_cols = p.cols / 2u;
    device const uchar* prow = packed + row * packed_cols;
    device const float* srow = scales + row * p.groups_per_row;
    float acc = 0.0f;

    for (uint bi = lane; bi < packed_cols; bi += 32u) {
        uchar b = prow[bi];
        uint col0 = bi * 2u;
        float s = srow[col0 / p.group_size];
        float q0 = float(int(b & 0x0Fu) - 8);
        float q1 = float(int((b >> 4u) & 0x0Fu) - 8);
        acc = fma(q0 * x[col0] + q1 * x[col0 + 1u], s, acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = sum;
    }
}

// -----------------------------------------------------------------------------
// 5. Tiled Online-Softmax FlashAttention-2 with GQA and Causal Mask
//    Grid: (num_q_heads, seq_q, 1), Threadgroup: (32, 1, 1) — 1 SIMD-group per (q_pos, q_head).
//    Each SIMD-group tiles over KV positions in blocks of 32, maintaining running
//    (m_i, l_i, O_i) in thread registers with zero O(N^2) device memory materialization!
// -----------------------------------------------------------------------------
struct FlashAttnParams {
    int seq_q;
    int seq_kv;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    int query_pos_offset;
    float scale;
};

kernel void flash_attention_causal_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant FlashAttnParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint qh = gid.x;
    int qi = int(gid.y);
    if (qh >= p.num_q_heads || qi >= p.seq_q) return;

    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    int max_kv = min(p.seq_kv - 1, p.query_pos_offset + qi);

    uint q_stride = p.num_q_heads * p.head_dim;
    uint kv_stride = p.num_kv_heads * p.head_dim;
    device const float* q_ptr = Q + uint(qi) * q_stride + qh * p.head_dim;
    device float* o_ptr = O + uint(qi) * q_stride + qh * p.head_dim;

    uint chunks = (p.head_dim + 31u) / 32u;
    if (max_kv < 0) {
        for (uint c = 0; c < chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) o_ptr[d] = 0.0f;
        }
        return;
    }

    // Support head_dim up to 256 in registers (max 8 floats/lane for 32 lanes).
    float q_reg[8];
    float o_reg[8];
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Stream over causal KV keys/values one tile of 32 at a time
    constexpr int kTile = 32;
    threadgroup float tile_scores[32];

    for (int kv_start = 0; kv_start <= max_kv; kv_start += kTile) {
        int kv_end = min(max_kv + 1, kv_start + kTile);
        uint tile_len = uint(kv_end - kv_start);

        // Compute Q . K_t for each t in tile using cooperative SIMD dot product
        for (uint t = 0; t < tile_len; ++t) {
            device const float* k_ptr = K + uint(kv_start + int(t)) * kv_stride + kvh * p.head_dim;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    partial = fma(q_reg[c], k_ptr[d], partial);
                }
            }
            float dot_qk = simd_sum(partial) * p.scale;
            if (lane == 0) {
                tile_scores[t] = dot_qk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute tile max across lanes
        float s_lane = (lane < tile_len) ? tile_scores[lane] : -INFINITY;
        float tile_max = simd_max(s_lane);
        float m_new = max(m_i, tile_max);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;

        // Rescale previous output accumulator
        if (l_i > 0.0f && alpha != 1.0f) {
            for (uint c = 0; c < chunks; ++c) {
                o_reg[c] *= alpha;
            }
        }

        // Compute tile probabilities and accumulate P @ V into register O
        float p_lane = (lane < tile_len) ? exp(s_lane - m_new) : 0.0f;
        float tile_sum = simd_sum(p_lane);
        if (lane < tile_len) {
            tile_scores[lane] = p_lane;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < tile_len; ++t) {
            float p_val = tile_scores[t];
            device const float* v_ptr = V + uint(kv_start + int(t)) * kv_stride + kvh * p.head_dim;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    o_reg[c] = fma(p_val, v_ptr[d], o_reg[c]);
                }
            }
        }

        l_i = fma(alpha, l_i, tile_sum);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) {
            o_ptr[d] = o_reg[c] * inv_l;
        }
    }
}
)MSL";

struct RmsNormParamsCPU {
    uint32_t dim;
    float eps;
};

struct GemvParamsCPU {
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t groups_per_row;
};

struct FlashAttnParamsCPU {
    int32_t seq_q;
    int32_t seq_kv;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    int32_t query_pos_offset;
    float scale;
};

struct CacheKey {
    uint64_t matrix_id = 0;
    uint8_t slot = 0;
    bool operator==(const CacheKey& o) const noexcept {
        return matrix_id == o.matrix_id && slot == o.slot;
    }
};

struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const noexcept {
        return static_cast<size_t>((k.matrix_id * 11400714819323198485ULL) ^ k.slot);
    }
};

struct CachedBuffer {
    id<MTLBuffer> buf = nil;
    size_t nbytes = 0;
};

class MetalBackend final : public ComputeBackend {
public:
    MetalBackend(id<MTLDevice> device,
                 id<MTLCommandQueue> queue,
                 id<MTLComputePipelineState> pso_rmsnorm,
                 id<MTLComputePipelineState> pso_gemv_f16,
                 id<MTLComputePipelineState> pso_gemv_i8,
                 id<MTLComputePipelineState> pso_gemv_i4,
                 id<MTLComputePipelineState> pso_flash_attn)
        : device_(device),
          queue_(queue),
          pso_rmsnorm_(pso_rmsnorm),
          pso_gemv_f16_(pso_gemv_f16),
          pso_gemv_i8_(pso_gemv_i8),
          pso_gemv_i4_(pso_gemv_i4),
          pso_flash_attn_(pso_flash_attn),
          cpu_fallback_(create_cpu_backend()) {
        caps_.backend_name = "metal_msl_gpu";
        caps_.device_name = device_.name ? std::string([device_.name UTF8String]) : "Apple Metal GPU";
        caps_.is_gpu = true;
        caps_.unified_memory = device_.hasUnifiedMemory;
        caps_.hardware_threads = static_cast<uint32_t>(pso_flash_attn_.maxTotalThreadsPerThreadgroup);
        caps_.recommended_working_set_bytes = device_.recommendedMaxWorkingSetSize;
    }

    ~MetalBackend() override {
        clear_buffer_cache();
        @autoreleasepool {
            pso_rmsnorm_ = nil;
            pso_gemv_f16_ = nil;
            pso_gemv_i8_ = nil;
            pso_gemv_i4_ = nil;
            pso_flash_attn_ = nil;
            queue_ = nil;
            device_ = nil;
        }
    }

    std::string_view name() const noexcept override { return "metal_msl_gpu"; }
    DeviceCapabilities capabilities() const override { return caps_; }

    void clear_buffer_cache() override {
        std::lock_guard<std::mutex> lock(cache_mu_);
        @autoreleasepool {
            weight_cache_.clear();
            cache_fifo_.clear();
        }
    }

    void rms_norm(const float* x,
                  const float* weight,
                  float* out,
                  int64_t num_rows,
                  int64_t dim,
                  float eps) override {
        if (num_rows <= 0 || dim <= 0) return;
        @autoreleasepool {
            const size_t x_bytes = static_cast<size_t>(num_rows * dim) * sizeof(float);
            const size_t w_bytes = static_cast<size_t>(dim) * sizeof(float);
            id<MTLBuffer> bx = [device_ newBufferWithBytes:x length:x_bytes options:MTLResourceStorageModeShared];
            // Do not cache tiny 1D norm vectors to avoid pointer-reuse collisions and cache churn.
            id<MTLBuffer> bw = [device_ newBufferWithBytes:weight length:w_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [device_ newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];

            RmsNormParamsCPU params{static_cast<uint32_t>(dim), eps};
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_rmsnorm_];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bo offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];

            const NSUInteger tg_threads = std::min<NSUInteger>(256, pso_rmsnorm_.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_rows), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::memcpy(out, [bo contents], x_bytes);
        }
    }

    void gemm_f32(const float* a,
                  const float* b,
                  float* c,
                  int64_t m,
                  int64_t n,
                  int64_t k) override {
        // Delegate F32 GEMM to Apple Accelerate AMX coprocessor (highest FP32 throughput on Apple Silicon).
        cpu_fallback_->gemm_f32(a, b, c, m, n, k);
    }

    void gemv_f16(const float* x, const MatrixF16& w, float* y) override {
        if (w.rows <= 0 || w.cols <= 0) return;
        @autoreleasepool {
            const size_t x_bytes = static_cast<size_t>(w.cols) * sizeof(float);
            const size_t y_bytes = static_cast<size_t>(w.rows) * sizeof(float);
            id<MTLBuffer> bx = [device_ newBufferWithBytes:x length:x_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bw = get_or_upload_cached(w.cache_id, 0, w.data.data(), w.nbytes());
            id<MTLBuffer> by = [device_ newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

            GemvParamsCPU params{static_cast<uint32_t>(w.rows), static_cast<uint32_t>(w.cols), 0, 0};
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_gemv_f16_];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];

            const NSUInteger num_tg = static_cast<NSUInteger>((w.rows + 3) / 4);
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::memcpy(y, [by contents], y_bytes);
        }
    }

    void gemv_i8(const float* x, const QuantizedMatrixI8& w, float* y) override {
        if (w.rows <= 0 || w.cols <= 0) return;
        @autoreleasepool {
            const size_t x_bytes = static_cast<size_t>(w.cols) * sizeof(float);
            const size_t y_bytes = static_cast<size_t>(w.rows) * sizeof(float);
            id<MTLBuffer> bx = [device_ newBufferWithBytes:x length:x_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bq = get_or_upload_cached(w.cache_id, 0, w.data.data(), w.data.size() * sizeof(int8_t));
            id<MTLBuffer> bs = get_or_upload_cached(w.cache_id, 1, w.scales.data(), w.scales.size() * sizeof(float));
            id<MTLBuffer> by = [device_ newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

            GemvParamsCPU params{
                static_cast<uint32_t>(w.rows),
                static_cast<uint32_t>(w.cols),
                static_cast<uint32_t>(w.group_size),
                static_cast<uint32_t>(w.cols / w.group_size),
            };
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_gemv_i8_];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bq offset:0 atIndex:1];
            [enc setBuffer:bs offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            const NSUInteger num_tg = static_cast<NSUInteger>((w.rows + 3) / 4);
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::memcpy(y, [by contents], y_bytes);
        }
    }

    void gemv_i4(const float* x, const QuantizedMatrixI4& w, float* y) override {
        if (w.rows <= 0 || w.cols <= 0) return;
        @autoreleasepool {
            const size_t x_bytes = static_cast<size_t>(w.cols) * sizeof(float);
            const size_t y_bytes = static_cast<size_t>(w.rows) * sizeof(float);
            id<MTLBuffer> bx = [device_ newBufferWithBytes:x length:x_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bp = get_or_upload_cached(w.cache_id, 0, w.packed.data(), w.packed.size() * sizeof(uint8_t));
            id<MTLBuffer> bs = get_or_upload_cached(w.cache_id, 1, w.scales.data(), w.scales.size() * sizeof(float));
            id<MTLBuffer> by = [device_ newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

            GemvParamsCPU params{
                static_cast<uint32_t>(w.rows),
                static_cast<uint32_t>(w.cols),
                static_cast<uint32_t>(w.group_size),
                static_cast<uint32_t>(w.cols / w.group_size),
            };
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_gemv_i4_];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bp offset:0 atIndex:1];
            [enc setBuffer:bs offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            const NSUInteger num_tg = static_cast<NSUInteger>((w.rows + 3) / 4);
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::memcpy(y, [by contents], y_bytes);
        }
    }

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
        if (seq_q <= 0 || seq_kv <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
            return;
        }
        if (head_dim > 256) {
            cpu_fallback_->flash_attention_causal(q, k, v, out, seq_q, seq_kv,
                                                  num_q_heads, num_kv_heads, head_dim,
                                                  query_pos_offset);
            return;
        }
        @autoreleasepool {
            const size_t q_bytes = static_cast<size_t>(seq_q * num_q_heads * head_dim) * sizeof(float);
            const size_t kv_bytes = static_cast<size_t>(seq_kv * num_kv_heads * head_dim) * sizeof(float);

            id<MTLBuffer> bq = [device_ newBufferWithBytes:q length:q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [device_ newBufferWithBytes:k length:kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [device_ newBufferWithBytes:v length:kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [device_ newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];

            FlashAttnParamsCPU params{
                static_cast<int32_t>(seq_q),
                static_cast<int32_t>(seq_kv),
                static_cast<uint32_t>(num_q_heads),
                static_cast<uint32_t>(num_kv_heads),
                static_cast<uint32_t>(head_dim),
                static_cast<int32_t>(query_pos_offset),
                1.0f / std::sqrt(static_cast<float>(head_dim)),
            };

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_flash_attn_];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bo offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_q_heads),
                                                  static_cast<NSUInteger>(seq_q), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::memcpy(out, [bo contents], q_bytes);
        }
    }

private:
    static constexpr size_t kMaxCachedBuffers = 512;

    // Cache persistent shared-memory MTLBuffers keyed by immutable matrix cache_id (never raw ptr).
    id<MTLBuffer> get_or_upload_cached(uint64_t matrix_id, uint8_t slot, const void* ptr, size_t nbytes) {
        if (nbytes == 0 || ptr == nullptr) {
            return nil;
        }
        if (matrix_id == 0) {
            return [device_ newBufferWithBytes:ptr length:nbytes options:MTLResourceStorageModeShared];
        }
        const CacheKey key{matrix_id, slot};
        std::lock_guard<std::mutex> lock(cache_mu_);
        auto it = weight_cache_.find(key);
        if (it != weight_cache_.end() && it->second.nbytes == nbytes) {
            return it->second.buf;
        }
        while (weight_cache_.size() >= kMaxCachedBuffers && !cache_fifo_.empty()) {
            const CacheKey victim = cache_fifo_.front();
            cache_fifo_.pop_front();
            weight_cache_.erase(victim);
        }
        id<MTLBuffer> buf = [device_ newBufferWithBytes:ptr
                                                 length:nbytes
                                                options:MTLResourceStorageModeShared];
        weight_cache_[key] = CachedBuffer{buf, nbytes};
        cache_fifo_.push_back(key);
        return buf;
    }

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_ = nil;
    id<MTLComputePipelineState> pso_gemv_f16_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_ = nil;
    id<MTLComputePipelineState> pso_gemv_i4_ = nil;
    id<MTLComputePipelineState> pso_flash_attn_ = nil;
    std::unique_ptr<ComputeBackend> cpu_fallback_;
    DeviceCapabilities caps_;

    std::mutex cache_mu_;
    std::unordered_map<CacheKey, CachedBuffer, CacheKeyHash> weight_cache_;
    std::deque<CacheKey> cache_fifo_;
};

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device,
                                          id<MTLLibrary> lib,
                                          NSString* fn_name) {
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso || err) return nil;
    return pso;
}

}  // namespace

std::unique_ptr<ComputeBackend> create_metal_backend() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return nullptr;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            return nullptr;
        }
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kInfercoreMslSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib || err) {
            return nullptr;
        }

        auto pso_rms = make_pipeline(device, lib, @"rmsnorm_f32");
        auto pso_f16 = make_pipeline(device, lib, @"gemv_f16");
        auto pso_i8 = make_pipeline(device, lib, @"gemv_i8_group");
        auto pso_i4 = make_pipeline(device, lib, @"gemv_i4_group");
        auto pso_fa = make_pipeline(device, lib, @"flash_attention_causal_f32");
        if (!pso_rms || !pso_f16 || !pso_i8 || !pso_i4 || !pso_fa) {
            return nullptr;
        }
        return std::make_unique<MetalBackend>(device, queue, pso_rms, pso_f16, pso_i8, pso_i4, pso_fa);
    }
}

}  // namespace infercore
