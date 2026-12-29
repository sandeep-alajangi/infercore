#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "infercore/backend.hpp"
#include "infercore/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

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

    uint num_sg = (tg_size + 31u) / 32u;
    if (simd_id == 0) {
        float val = (simd_lane < num_sg) ? shared_sums[simd_lane] : 0.0f;
        float total_sq = simd_sum(val);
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
// 2. Standalone GEMV kernels (used by ComputeBackend interface)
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
    if ((p.cols & 7u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const half4* w4 = reinterpret_cast<device const half4*>(wrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint j = lane * 2u; j < cols4; j += 64u) {
            acc0 += dot(float4(w4[j]), x4[j]);
            acc1 += dot(float4(w4[j + 1u]), x4[j + 1u]);
        }
        acc = acc0 + acc1;
    } else if ((p.cols & 3u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const half4* w4 = reinterpret_cast<device const half4*>(wrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint j = lane; j < cols4; j += 32u) {
            acc += dot(float4(w4[j]), x4[j]);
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
            acc = fma(dot(float4(q4[j4]), x4[j4]), s, acc);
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

// Vectorized uchar4 INT4 GEMV: reads 4 packed bytes = 8 INT4 weights + 2 float4 x-loads per iter!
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

    if ((p.cols & 7u) == 0u && (p.group_size & 7u) == 0u) {
        uint packed4 = packed_cols / 4u;
        device const uchar4* p4 = reinterpret_cast<device const uchar4*>(prow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint b4 = lane; b4 < packed4; b4 += 32u) {
            uchar4 raw = p4[b4];
            uint col0 = b4 * 8u;
            float s = srow[col0 / p.group_size];

            float4 q01 = float4(
                float(int(raw.x & 0x0Fu) - 8),
                float(int((raw.x >> 4u) & 0x0Fu) - 8),
                float(int(raw.y & 0x0Fu) - 8),
                float(int((raw.y >> 4u) & 0x0Fu) - 8));
            float4 q23 = float4(
                float(int(raw.z & 0x0Fu) - 8),
                float(int((raw.z >> 4u) & 0x0Fu) - 8),
                float(int(raw.w & 0x0Fu) - 8),
                float(int((raw.w >> 4u) & 0x0Fu) - 8));

            float partial = dot(q01, x4[b4 * 2u]) + dot(q23, x4[b4 * 2u + 1u]);
            acc = fma(partial, s, acc);
        }
    } else {
        for (uint bi = lane; bi < packed_cols; bi += 32u) {
            uchar b = prow[bi];
            uint col0 = bi * 2u;
            float s = srow[col0 / p.group_size];
            float q0 = float(int(b & 0x0Fu) - 8);
            float q1 = float(int((b >> 4u) & 0x0Fu) - 8);
            acc = fma(q0 * x[col0] + q1 * x[col0 + 1u], s, acc);
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = sum;
    }
}

// -----------------------------------------------------------------------------
// 3. Fused Epilogue GEMV kernels for Single-Command-Buffer GPU-Resident Decode
//    Supports optional bias addition, optional residual accumulation, and output
//    element offset (writes K/V directly into the GPU-resident KV cache!).
// -----------------------------------------------------------------------------
struct FusedGemvParams {
    uint rows;
    uint cols;
    uint group_size;
    uint groups_per_row;
    uint has_bias;
    uint add_residual;
    uint out_offset_elems;
};

kernel void gemv_f32_fused(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant FusedGemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    device const float* wrow = w + row * p.cols;
    float acc = 0.0f;
    if ((p.cols & 3u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const float4* w4 = reinterpret_cast<device const float4*>(wrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint j = lane; j < cols4; j += 32u) {
            acc += dot(w4[j], x4[j]);
        }
    } else {
        for (uint j = lane; j < p.cols; j += 32u) {
            acc = fma(wrow[j], x[j], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        if (p.has_bias != 0u) sum += bias[row];
        uint dst = p.out_offset_elems + row;
        y[dst] = (p.add_residual != 0u) ? (y[dst] + sum) : sum;
    }
}

kernel void gemv_f16_fused(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant FusedGemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    device const half* wrow = w + row * p.cols;
    float acc = 0.0f;
    if ((p.cols & 7u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const half4* w4 = reinterpret_cast<device const half4*>(wrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint j = lane * 2u; j < cols4; j += 64u) {
            acc0 += dot(float4(w4[j]), x4[j]);
            acc1 += dot(float4(w4[j + 1u]), x4[j + 1u]);
        }
        acc = acc0 + acc1;
    } else if ((p.cols & 3u) == 0u) {
        uint cols4 = p.cols / 4u;
        device const half4* w4 = reinterpret_cast<device const half4*>(wrow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint j = lane; j < cols4; j += 32u) {
            acc += dot(float4(w4[j]), x4[j]);
        }
    } else {
        for (uint j = lane; j < p.cols; j += 32u) {
            acc = fma(float(wrow[j]), x[j], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        if (p.has_bias != 0u) sum += bias[row];
        uint dst = p.out_offset_elems + row;
        y[dst] = (p.add_residual != 0u) ? (y[dst] + sum) : sum;
    }
}

kernel void gemv_i8_fused(
    device const float* x [[buffer(0)]],
    device const char* q [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant FusedGemvParams& p [[buffer(5)]],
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
            acc = fma(dot(float4(q4[j4]), x4[j4]), s, acc);
        }
    } else {
        for (uint j = lane; j < p.cols; j += 32u) {
            float s = srow[j / p.group_size];
            acc = fma(float(qrow[j]) * x[j], s, acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        if (p.has_bias != 0u) sum += bias[row];
        uint dst = p.out_offset_elems + row;
        y[dst] = (p.add_residual != 0u) ? (y[dst] + sum) : sum;
    }
}

kernel void gemv_i4_fused(
    device const float* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant FusedGemvParams& p [[buffer(5)]],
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
    if ((p.cols & 7u) == 0u && (p.group_size & 7u) == 0u) {
        uint packed4 = packed_cols / 4u;
        device const uchar4* p4 = reinterpret_cast<device const uchar4*>(prow);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        for (uint b4 = lane; b4 < packed4; b4 += 32u) {
            uchar4 raw = p4[b4];
            uint col0 = b4 * 8u;
            float s = srow[col0 / p.group_size];
            float4 q01 = float4(
                float(int(raw.x & 0x0Fu) - 8),
                float(int((raw.x >> 4u) & 0x0Fu) - 8),
                float(int(raw.y & 0x0Fu) - 8),
                float(int((raw.y >> 4u) & 0x0Fu) - 8));
            float4 q23 = float4(
                float(int(raw.z & 0x0Fu) - 8),
                float(int((raw.z >> 4u) & 0x0Fu) - 8),
                float(int(raw.w & 0x0Fu) - 8),
                float(int((raw.w >> 4u) & 0x0Fu) - 8));
            acc = fma(dot(q01, x4[b4 * 2u]) + dot(q23, x4[b4 * 2u + 1u]), s, acc);
        }
    } else {
        for (uint bi = lane; bi < packed_cols; bi += 32u) {
            uchar b = prow[bi];
            uint col0 = bi * 2u;
            float s = srow[col0 / p.group_size];
            float q0 = float(int(b & 0x0Fu) - 8);
            float q1 = float(int((b >> 4u) & 0x0Fu) - 8);
            acc = fma(q0 * x[col0] + q1 * x[col0 + 1u], s, acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        if (p.has_bias != 0u) sum += bias[row];
        uint dst = p.out_offset_elems + row;
        y[dst] = (p.add_residual != 0u) ? (y[dst] + sum) : sum;
    }
}

// -----------------------------------------------------------------------------
// 4. GPU-Resident Elementwise Kernels: Copy, NeoX Half-Split RoPE, SwiGLU
// -----------------------------------------------------------------------------
struct CopyParams {
    uint src_offset_elems;
    uint count;
};

kernel void copy_slice_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.count) {
        dst[gid] = src[p.src_offset_elems + gid];
    }
}

struct RopeParams {
    uint num_heads;
    uint head_dim;
    uint base_offset_elems;
    int position;
};

kernel void rope_inplace_f32(
    device float* x [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    constant RopeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint h = gid.y;
    uint half_d = p.head_dim / 2u;
    if (i >= half_d || h >= p.num_heads) return;

    float angle = float(p.position) * inv_freq[i];
    float cos_a = cos(angle);
    float sin_a = sin(angle);
    device float* head = x + p.base_offset_elems + h * p.head_dim;
    float x1 = head[i];
    float x2 = head[i + half_d];
    head[i] = x1 * cos_a - x2 * sin_a;
    head[i + half_d] = x2 * cos_a + x1 * sin_a;
}

kernel void swiglu_inplace_f32(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= dim) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    gate[gid] = silu * up[gid];
}

// -----------------------------------------------------------------------------
// 5. GPU-Resident Single-Token Decode GQA Attention (reads KV cache directly)
//    Grid: (num_q_heads, 1, 1), Threadgroup: (32, 1, 1).
// -----------------------------------------------------------------------------
struct DecodeAttnParams {
    int seq_kv;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint layer_kv_offset_elems;
    float scale;
};

kernel void decode_gqa_attention_f32(
    device const float* Q [[buffer(0)]],
    device const float* K_cache [[buffer(1)]],
    device const float* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant DecodeAttnParams& p [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (qh >= p.num_q_heads || p.seq_kv <= 0) return;

    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    uint kv_stride = p.num_kv_heads * p.head_dim;
    device const float* q_ptr = Q + qh * p.head_dim;
    device const float* K_layer = K_cache + p.layer_kv_offset_elems;
    device const float* V_layer = V_cache + p.layer_kv_offset_elems;
    device float* o_ptr = O + qh * p.head_dim;

    float q_reg[8];
    float o_reg[8];
    uint chunks = (p.head_dim + 31u) / 32u;
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    constexpr int kTile = 32;
    threadgroup float tile_scores[32];

    for (int kv_start = 0; kv_start < p.seq_kv; kv_start += kTile) {
        int kv_end = min(p.seq_kv, kv_start + kTile);
        uint tile_len = uint(kv_end - kv_start);

        for (uint t = 0; t < tile_len; ++t) {
            device const float* k_ptr = K_layer + uint(kv_start + int(t)) * kv_stride + kvh * p.head_dim;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) partial = fma(q_reg[c], k_ptr[d], partial);
            }
            float dot_qk = simd_sum(partial) * p.scale;
            if (lane == 0) tile_scores[t] = dot_qk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lane = (lane < tile_len) ? tile_scores[lane] : -INFINITY;
        float tile_max = simd_max(s_lane);
        float m_new = max(m_i, tile_max);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;

        if (l_i > 0.0f && alpha != 1.0f) {
            for (uint c = 0; c < chunks; ++c) o_reg[c] *= alpha;
        }

        float p_lane = (lane < tile_len) ? exp(s_lane - m_new) : 0.0f;
        float tile_sum = simd_sum(p_lane);
        if (lane < tile_len) tile_scores[lane] = p_lane;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < tile_len; ++t) {
            float p_val = tile_scores[t];
            device const float* v_ptr = V_layer + uint(kv_start + int(t)) * kv_stride + kvh * p.head_dim;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) o_reg[c] = fma(p_val, v_ptr[d], o_reg[c]);
            }
        }
        l_i = fma(alpha, l_i, tile_sum);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) o_ptr[d] = o_reg[c] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 6. Tiled Online-Softmax FlashAttention-2 with GQA and Causal Mask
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

    float q_reg[8];
    float o_reg[8];
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    constexpr int kTile = 32;
    threadgroup float tile_scores[32];

    for (int kv_start = 0; kv_start <= max_kv; kv_start += kTile) {
        int kv_end = min(max_kv + 1, kv_start + kTile);
        uint tile_len = uint(kv_end - kv_start);

        for (uint t = 0; t < tile_len; ++t) {
            device const float* k_ptr = K + uint(kv_start + int(t)) * kv_stride + kvh * p.head_dim;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) partial = fma(q_reg[c], k_ptr[d], partial);
            }
            float dot_qk = simd_sum(partial) * p.scale;
            if (lane == 0) tile_scores[t] = dot_qk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lane = (lane < tile_len) ? tile_scores[lane] : -INFINITY;
        float tile_max = simd_max(s_lane);
        float m_new = max(m_i, tile_max);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;

        if (l_i > 0.0f && alpha != 1.0f) {
            for (uint c = 0; c < chunks; ++c) o_reg[c] *= alpha;
        }

        float p_lane = (lane < tile_len) ? exp(s_lane - m_new) : 0.0f;
        float tile_sum = simd_sum(p_lane);
        if (lane < tile_len) tile_scores[lane] = p_lane;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < tile_len; ++t) {
            float p_val = tile_scores[t];
            device const float* v_ptr = V + uint(kv_start + int(t)) * kv_stride + kvh * p.head_dim;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) o_reg[c] = fma(p_val, v_ptr[d], o_reg[c]);
            }
        }
        l_i = fma(alpha, l_i, tile_sum);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) o_ptr[d] = o_reg[c] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 7. Tiled simdgroup_matrix_multiply_accumulate FP16 Batched Prefill GEMM
//    Computes C[M, N] = A[M, K] @ W_f16[N, K]^T (+ bias) (+ residual)
//    Threadgroup: 128 threads (4 simdgroups in 2x2 layout), 32x32 output tile, BK=32.
// -----------------------------------------------------------------------------
struct GemmF16Params {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint add_residual;
    uint c_row_offset_elems;
};

kernel void gemm_f16_simdgroup(
    device const float* A [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant GemmF16Params& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    constexpr uint kTile = 32u;
    const uint tile_n = tg_pos.x * kTile;
    const uint tile_m = tg_pos.y * kTile;
    if (tile_m >= p.M || tile_n >= p.N) return;

    threadgroup half A_s[kTile][kTile];
    threadgroup half B_s[kTile][kTile];
    threadgroup float C_s[kTile][kTile];

    const uint sg_m = (simd_id >> 1u) * 16u;
    const uint sg_n = (simd_id & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint ni = 0u; ni < 2u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += kTile) {
        // Cooperatively load 32x32 A tile (convert float -> half) and 32x32 W^T tile (half)
        for (uint idx = tid; idx < kTile * kTile; idx += 128u) {
            const uint r = idx >> 5u;    // 0..31
            const uint c = idx & 31u;    // 0..31
            const uint gm = tile_m + r;
            const uint gk = k0 + c;
            A_s[r][c] = (gm < p.M && gk < p.K) ? half(A[gm * p.K + gk]) : half(0.0h);

            // B_s[k_local][n_local] = W[tile_n + n_local, k0 + k_local]
            const uint gn = tile_n + c;
            const uint gk_b = k0 + r;
            B_s[r][c] = (gn < p.N && gk_b < p.K) ? W[gn * p.K + gk_b] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < kTile; kk += 8u) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            simdgroup_load(a_frag[0], &A_s[sg_m + 0u][kk], kTile);
            simdgroup_load(a_frag[1], &A_s[sg_m + 8u][kk], kTile);
            simdgroup_load(b_frag[0], &B_s[kk][sg_n + 0u], kTile);
            simdgroup_load(b_frag[1], &B_s[kk][sg_n + 8u], kTile);

            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators into staging tile for safe bounds-checked epilogue (handles arbitrary M, N)
    simdgroup_store(acc[0][0], &C_s[sg_m + 0u][sg_n + 0u], kTile);
    simdgroup_store(acc[0][1], &C_s[sg_m + 0u][sg_n + 8u], kTile);
    simdgroup_store(acc[1][0], &C_s[sg_m + 8u][sg_n + 0u], kTile);
    simdgroup_store(acc[1][1], &C_s[sg_m + 8u][sg_n + 8u], kTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < kTile * kTile; idx += 128u) {
        const uint r = idx >> 5u;
        const uint c = idx & 31u;
        const uint gm = tile_m + r;
        const uint gn = tile_n + c;
        if (gm < p.M && gn < p.N) {
            float val = C_s[r][c];
            if (p.has_bias != 0u) val += bias[gn];
            const uint dst = p.c_row_offset_elems + gm * p.N + gn;
            C[dst] = (p.add_residual != 0u) ? (C[dst] + val) : val;
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Batched NeoX Half-Split RoPE over S tokens starting at `start_pos`
// -----------------------------------------------------------------------------
struct RopeBatchParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint base_offset_elems;
    int start_pos;
};

kernel void rope_batch_inplace_f32(
    device float* x [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    constant RopeBatchParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_d = p.head_dim / 2u;
    if (i >= half_d || h >= p.num_heads || t >= p.seq_len) return;

    const float angle = float(p.start_pos + int(t)) * inv_freq[i];
    const float cos_a = cos(angle);
    const float sin_a = sin(angle);
    const uint tok_stride = p.num_heads * p.head_dim;
    device float* head = x + p.base_offset_elems + t * tok_stride + h * p.head_dim;
    const float x1 = head[i];
    const float x2 = head[i + half_d];
    head[i] = x1 * cos_a - x2 * sin_a;
    head[i + half_d] = x2 * cos_a + x1 * sin_a;
}

// -----------------------------------------------------------------------------
// 9. PagedKVCache Online-Softmax Causal GQA Attention (zero gather copy)
//    Physical KV pool layout:
//      offset(phys_blk, layer_idx, slot) = ((phys_blk * num_layers + layer_idx) * block_size + slot) * kv_dim
// -----------------------------------------------------------------------------
struct PagedAttnParams {
    int seq_q;
    int context_len;
    uint num_layers;
    uint layer_idx;
    uint block_size;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    int query_pos_offset;
    float scale;
};

kernel void paged_gqa_attention_causal_f32(
    device const float* Q [[buffer(0)]],
    device const float* K_pool [[buffer(1)]],
    device const float* V_pool [[buffer(2)]],
    device const int* block_table [[buffer(3)]],
    device float* O [[buffer(4)]],
    constant PagedAttnParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint qh = gid.x;
    int qi = int(gid.y);
    if (qh >= p.num_q_heads || qi >= p.seq_q) return;

    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    int max_kv = min(p.context_len - 1, p.query_pos_offset + qi);

    uint q_stride = p.num_q_heads * p.head_dim;
    uint kv_dim = p.num_kv_heads * p.head_dim;
    uint block_floats = p.num_layers * p.block_size * kv_dim;
    uint layer_offset = p.layer_idx * p.block_size * kv_dim;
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

    float q_reg[8];
    float o_reg[8];
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    constexpr int kTile = 32;
    threadgroup float tile_scores[32];

    for (int kv_start = 0; kv_start <= max_kv; kv_start += kTile) {
        int kv_end = min(max_kv + 1, kv_start + kTile);
        uint tile_len = uint(kv_end - kv_start);

        for (uint t = 0; t < tile_len; ++t) {
            uint kv_pos = uint(kv_start + int(t));
            uint phys_blk = uint(block_table[kv_pos / p.block_size]);
            uint slot = kv_pos % p.block_size;
            uint base = phys_blk * block_floats + layer_offset + slot * kv_dim + kvh * p.head_dim;
            device const float* k_ptr = K_pool + base;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) partial = fma(q_reg[c], k_ptr[d], partial);
            }
            float dot_qk = simd_sum(partial) * p.scale;
            if (lane == 0) tile_scores[t] = dot_qk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lane = (lane < tile_len) ? tile_scores[lane] : -INFINITY;
        float tile_max = simd_max(s_lane);
        float m_new = max(m_i, tile_max);
        float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;

        if (l_i > 0.0f && alpha != 1.0f) {
            for (uint c = 0; c < chunks; ++c) o_reg[c] *= alpha;
        }

        float p_lane = (lane < tile_len) ? exp(s_lane - m_new) : 0.0f;
        float tile_sum = simd_sum(p_lane);
        if (lane < tile_len) tile_scores[lane] = p_lane;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < tile_len; ++t) {
            float p_val = tile_scores[t];
            uint kv_pos = uint(kv_start + int(t));
            uint phys_blk = uint(block_table[kv_pos / p.block_size]);
            uint slot = kv_pos % p.block_size;
            uint base = phys_blk * block_floats + layer_offset + slot * kv_dim + kvh * p.head_dim;
            device const float* v_ptr = V_pool + base;
            for (uint c = 0; c < chunks; ++c) {
                uint d = c * 32u + lane;
                if (d < p.head_dim) o_reg[c] = fma(p_val, v_ptr[d], o_reg[c]);
            }
        }
        l_i = fma(alpha, l_i, tile_sum);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) o_ptr[d] = o_reg[c] * inv_l;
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

struct FusedGemvParamsCPU {
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t groups_per_row;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t out_offset_elems;
};

struct CopyParamsCPU {
    uint32_t src_offset_elems;
    uint32_t count;
};

struct RopeParamsCPU {
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t base_offset_elems;
    int32_t position;
};

struct RopeBatchParamsCPU {
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t base_offset_elems;
    int32_t start_pos;
};

struct GemmF16ParamsCPU {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t c_row_offset_elems;
};

struct DecodeAttnParamsCPU {
    int32_t seq_kv;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t layer_kv_offset_elems;
    float scale;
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

struct PagedAttnParamsCPU {
    int32_t seq_q;
    int32_t context_len;
    uint32_t num_layers;
    uint32_t layer_idx;
    uint32_t block_size;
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

id<MTLLibrary> compile_msl_library(id<MTLDevice> device) {
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kInfercoreMslSource];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib || err) {
        return nil;
    }
    return lib;
}

// -----------------------------------------------------------------------------
// ComputeBackend implementation (per-op synchronous GPU dispatch)
// -----------------------------------------------------------------------------

class MetalBackend final : public ComputeBackend {
public:
    MetalBackend(id<MTLDevice> device,
                 id<MTLCommandQueue> queue,
                 id<MTLComputePipelineState> pso_rmsnorm,
                 id<MTLComputePipelineState> pso_gemv_f16,
                 id<MTLComputePipelineState> pso_gemm_f16,
                 id<MTLComputePipelineState> pso_gemv_i8,
                 id<MTLComputePipelineState> pso_gemv_i4,
                 id<MTLComputePipelineState> pso_flash_attn,
                 id<MTLComputePipelineState> pso_paged_attn)
        : device_(device),
          queue_(queue),
          pso_rmsnorm_(pso_rmsnorm),
          pso_gemv_f16_(pso_gemv_f16),
          pso_gemm_f16_(pso_gemm_f16),
          pso_gemv_i8_(pso_gemv_i8),
          pso_gemv_i4_(pso_gemv_i4),
          pso_flash_attn_(pso_flash_attn),
          pso_paged_attn_(pso_paged_attn),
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
            pso_gemm_f16_ = nil;
            pso_gemv_i8_ = nil;
            pso_gemv_i4_ = nil;
            pso_flash_attn_ = nil;
            pso_paged_attn_ = nil;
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

    void gemm_f16(const float* a, const MatrixF16& w, float* c, int64_t m) override {
        if (m <= 0 || w.rows <= 0 || w.cols <= 0) return;
        if (m == 1) {
            gemv_f16(a, w, c);
            return;
        }
        @autoreleasepool {
            const size_t a_bytes = static_cast<size_t>(m * w.cols) * sizeof(float);
            const size_t c_bytes = static_cast<size_t>(m * w.rows) * sizeof(float);
            const float zero_f = 0.0f;
            id<MTLBuffer> ba = [device_ newBufferWithBytes:a length:a_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bw = get_or_upload_cached(w.cache_id, 0, w.data.data(), w.nbytes());
            id<MTLBuffer> bd = [device_ newBufferWithBytes:&zero_f length:sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bc = [device_ newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];

            GemmF16ParamsCPU params{
                static_cast<uint32_t>(m),
                static_cast<uint32_t>(w.rows),
                static_cast<uint32_t>(w.cols),
                0u,
                0u,
                0u,
            };
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_gemm_f16_];
            [enc setBuffer:ba offset:0 atIndex:0];
            [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bd offset:0 atIndex:2];
            [enc setBuffer:bc offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            const NSUInteger tg_x = static_cast<NSUInteger>((w.rows + 31) / 32);
            const NSUInteger tg_y = static_cast<NSUInteger>((m + 31) / 32);
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::memcpy(c, [bc contents], c_bytes);
        }
    }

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
        if (head_dim > 256) {
            cpu_fallback_->paged_attention_causal(
                q, k_pool, v_pool, block_table, out, seq_q, context_len,
                num_layers, layer_idx, block_size, num_q_heads, num_kv_heads,
                head_dim, query_pos_offset);
            return;
        }
        @autoreleasepool {
            const size_t q_bytes = static_cast<size_t>(seq_q * num_q_heads * head_dim) * sizeof(float);
            const int64_t num_blks = (context_len + block_size - 1) / block_size;
            int32_t max_blk = 0;
            for (int64_t i = 0; i < num_blks; ++i) {
                if (block_table[i] > max_blk) max_blk = block_table[i];
            }
            const size_t kv_dim = static_cast<size_t>(num_kv_heads * head_dim);
            const size_t block_floats = static_cast<size_t>(num_layers * block_size) * kv_dim;
            const size_t pool_bytes = static_cast<size_t>(max_blk + 1) * block_floats * sizeof(float);
            const size_t bt_bytes = static_cast<size_t>(num_blks) * sizeof(int32_t);

            id<MTLBuffer> bq = [device_ newBufferWithBytes:q length:q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bk = [device_ newBufferWithBytes:k_pool length:pool_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bv = [device_ newBufferWithBytes:v_pool length:pool_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bbt = [device_ newBufferWithBytes:block_table length:bt_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [device_ newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];

            PagedAttnParamsCPU params{
                static_cast<int32_t>(seq_q),
                static_cast<int32_t>(context_len),
                static_cast<uint32_t>(num_layers),
                static_cast<uint32_t>(layer_idx),
                static_cast<uint32_t>(block_size),
                static_cast<uint32_t>(num_q_heads),
                static_cast<uint32_t>(num_kv_heads),
                static_cast<uint32_t>(head_dim),
                static_cast<int32_t>(query_pos_offset),
                1.0f / std::sqrt(static_cast<float>(head_dim)),
            };

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_paged_attn_];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bbt offset:0 atIndex:3];
            [enc setBuffer:bo offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];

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
    id<MTLComputePipelineState> pso_gemm_f16_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_ = nil;
    id<MTLComputePipelineState> pso_gemv_i4_ = nil;
    id<MTLComputePipelineState> pso_flash_attn_ = nil;
    id<MTLComputePipelineState> pso_paged_attn_ = nil;
    std::unique_ptr<ComputeBackend> cpu_fallback_;
    DeviceCapabilities caps_;

    std::mutex cache_mu_;
    std::unordered_map<CacheKey, CachedBuffer, CacheKeyHash> weight_cache_;
    std::deque<CacheKey> cache_fifo_;
};

// -----------------------------------------------------------------------------
// GPU-Resident Single-Command-Buffer Metal Engine (1 sync per token!)
// -----------------------------------------------------------------------------

struct GpuWeight {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t group_size = 32;
    id<MTLBuffer> data = nil;    // F32 / F16 / I8 / packed I4
    id<MTLBuffer> scales = nil;  // FP32 group scales (I8 / I4 only)
    size_t nbytes = 0;
};

struct GpuLayer {
    id<MTLBuffer> input_norm = nil;
    id<MTLBuffer> post_attn_norm = nil;
    GpuWeight q_w, k_w, v_w, o_w;
    id<MTLBuffer> q_b = nil;
    id<MTLBuffer> k_b = nil;
    id<MTLBuffer> v_b = nil;
    bool has_q_b = false;
    bool has_k_b = false;
    bool has_v_b = false;
    GpuWeight gate_w, up_w, down_w;
};

id<MTLBuffer> upload_f32_vec(id<MTLDevice> device, const std::vector<float>& v) {
    if (v.empty()) return nil;
    return [device newBufferWithBytes:v.data()
                               length:v.size() * sizeof(float)
                              options:MTLResourceStorageModeShared];
}

// Pack directly into MTLResourceStorageModeShared buffers — zero duplicate host weight allocation!
GpuWeight pack_gpu_weight(id<MTLDevice> device, const TensorView& tv, WeightPrecision prec) {
    GpuWeight gw;
    gw.rows = static_cast<uint32_t>(tv.dim(0));
    gw.cols = static_cast<uint32_t>(tv.dim(1));
    gw.group_size = 32;
    const size_t numel = static_cast<size_t>(gw.rows) * gw.cols;

    if (prec == WeightPrecision::F32_AMX) {
        gw.nbytes = numel * sizeof(float);
        gw.data = [device newBufferWithLength:gw.nbytes options:MTLResourceStorageModeShared];
        convert_to_f32(tv.raw_data(), tv.dtype(), static_cast<float*>([gw.data contents]), numel);
        return gw;
    }
    if (prec == WeightPrecision::F16) {
        MatrixF16 m = convert_to_f16_matrix(tv);
        gw.nbytes = m.nbytes();
        gw.data = [device newBufferWithBytes:m.data.data() length:gw.nbytes options:MTLResourceStorageModeShared];
        return gw;
    }
    if (prec == WeightPrecision::I8_G32) {
        QuantizedMatrixI8 q = quantize_matrix_i8(tv, 32);
        const size_t dbytes = q.data.size() * sizeof(int8_t);
        const size_t sbytes = q.scales.size() * sizeof(float);
        gw.data = [device newBufferWithBytes:q.data.data() length:dbytes options:MTLResourceStorageModeShared];
        gw.scales = [device newBufferWithBytes:q.scales.data() length:sbytes options:MTLResourceStorageModeShared];
        gw.nbytes = dbytes + sbytes;
        return gw;
    }
    // WeightPrecision::I4_G32
    QuantizedMatrixI4 q = quantize_matrix_i4(tv, 32);
    const size_t pbytes = q.packed.size() * sizeof(uint8_t);
    const size_t sbytes = q.scales.size() * sizeof(float);
    gw.data = [device newBufferWithBytes:q.packed.data() length:pbytes options:MTLResourceStorageModeShared];
    gw.scales = [device newBufferWithBytes:q.scales.data() length:sbytes options:MTLResourceStorageModeShared];
    gw.nbytes = pbytes + sbytes;
    return gw;
}

}  // namespace

struct MetalResidentEngine::Impl {
    const TransformerModel& model;
    WeightPrecision precision;
    int64_t max_seq_len = 2048;
    double pack_time_ms = 0.0;
    size_t packed_weight_bytes = 0;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_gemv = nil;
    id<MTLComputePipelineState> pso_gemm_f16 = nil;
    id<MTLComputePipelineState> pso_copy = nil;
    id<MTLComputePipelineState> pso_rope = nil;
    id<MTLComputePipelineState> pso_rope_batch = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_decode_attn = nil;
    id<MTLComputePipelineState> pso_flash_attn = nil;
    id<MTLComputePipelineState> pso_paged_attn = nil;

    std::vector<GpuLayer> layers;
    id<MTLBuffer> final_norm = nil;
    GpuWeight lm_head;
    id<MTLBuffer> dummy_bias = nil;
    id<MTLBuffer> rope_inv_freq = nil;

    // Persistent GPU-resident activations & KV cache
    id<MTLBuffer> h_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> q_buf = nil;
    id<MTLBuffer> attn_out_buf = nil;
    id<MTLBuffer> gate_buf = nil;
    id<MTLBuffer> up_buf = nil;
    id<MTLBuffer> logits_buf = nil;
    id<MTLBuffer> k_cache_buf = nil;
    id<MTLBuffer> v_cache_buf = nil;

    Impl(const TransformerModel& m, WeightPrecision prec, int64_t max_seq)
        : model(m), precision(prec), max_seq_len(max_seq) {
        if (max_seq_len <= 0) {
            throw std::invalid_argument("MetalResidentEngine max_seq_len must be > 0");
        }
        const ModelConfig& cfg = model.config();
        if (cfg.head_dim > 256) {
            throw std::runtime_error("MetalResidentEngine supports head_dim <= 256");
        }

        const auto t0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) throw std::runtime_error("No Apple Metal GPU device available");
            queue = [device newCommandQueue];
            id<MTLLibrary> lib = compile_msl_library(device);
            if (!queue || !lib) throw std::runtime_error("Failed to compile infercore MSL library");

            pso_rmsnorm = make_pipeline(device, lib, @"rmsnorm_f32");
            pso_gemm_f16 = make_pipeline(device, lib, @"gemm_f16_simdgroup");
            pso_copy = make_pipeline(device, lib, @"copy_slice_f32");
            pso_rope = make_pipeline(device, lib, @"rope_inplace_f32");
            pso_rope_batch = make_pipeline(device, lib, @"rope_batch_inplace_f32");
            pso_swiglu = make_pipeline(device, lib, @"swiglu_inplace_f32");
            pso_decode_attn = make_pipeline(device, lib, @"decode_gqa_attention_f32");
            pso_flash_attn = make_pipeline(device, lib, @"flash_attention_causal_f32");
            pso_paged_attn = make_pipeline(device, lib, @"paged_gqa_attention_causal_f32");
            switch (precision) {
                case WeightPrecision::F32_AMX: pso_gemv = make_pipeline(device, lib, @"gemv_f32_fused"); break;
                case WeightPrecision::F16:     pso_gemv = make_pipeline(device, lib, @"gemv_f16_fused"); break;
                case WeightPrecision::I8_G32:  pso_gemv = make_pipeline(device, lib, @"gemv_i8_fused");  break;
                case WeightPrecision::I4_G32:  pso_gemv = make_pipeline(device, lib, @"gemv_i4_fused");  break;
            }
            if (!pso_rmsnorm || !pso_gemv || !pso_gemm_f16 || !pso_copy || !pso_rope ||
                !pso_rope_batch || !pso_swiglu || !pso_decode_attn || !pso_flash_attn || !pso_paged_attn) {
                throw std::runtime_error("Failed to create MetalResidentEngine compute pipelines");
            }

            // Pack all layers + lm_head in parallel directly into unified-memory MTLBuffers!
            const size_t num_layers = static_cast<size_t>(cfg.num_hidden_layers);
            layers.resize(num_layers);

            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            const size_t num_workers = std::min<size_t>(hw, num_layers + 1);
            std::vector<std::thread> workers;
            workers.reserve(num_workers);
            std::mutex err_mu;
            std::exception_ptr first_err = nullptr;
            auto record_err = [&](std::exception_ptr ep) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (!first_err) first_err = ep;
            };

            auto pack_range = [&](size_t l0, size_t l1) {
                @autoreleasepool {
                    try {
                        for (size_t l = l0; l < l1; ++l) {
                            const LayerWeights& src = model.layer(static_cast<int64_t>(l));
                            GpuLayer& dst = layers[l];
                            dst.input_norm = upload_f32_vec(device, src.input_layernorm.to_f32_vector());
                            dst.post_attn_norm = upload_f32_vec(device, src.post_attention_layernorm.to_f32_vector());
                            dst.q_w = pack_gpu_weight(device, src.q_weight, precision);
                            dst.k_w = pack_gpu_weight(device, src.k_weight, precision);
                            dst.v_w = pack_gpu_weight(device, src.v_weight, precision);
                            dst.o_w = pack_gpu_weight(device, src.o_weight, precision);
                            dst.gate_w = pack_gpu_weight(device, src.gate_weight, precision);
                            dst.up_w = pack_gpu_weight(device, src.up_weight, precision);
                            dst.down_w = pack_gpu_weight(device, src.down_weight, precision);
                            if (src.q_bias) { dst.q_b = upload_f32_vec(device, src.q_bias->to_f32_vector()); dst.has_q_b = true; }
                            if (src.k_bias) { dst.k_b = upload_f32_vec(device, src.k_bias->to_f32_vector()); dst.has_k_b = true; }
                            if (src.v_bias) { dst.v_b = upload_f32_vec(device, src.v_bias->to_f32_vector()); dst.has_v_b = true; }
                        }
                    } catch (...) {
                        record_err(std::current_exception());
                    }
                }
            };

            std::thread lm_thread([&]() {
                @autoreleasepool {
                    try {
                        final_norm = upload_f32_vec(device, model.final_norm().to_f32_vector());
                        lm_head = pack_gpu_weight(device, model.lm_head(), precision);
                    } catch (...) {
                        record_err(std::current_exception());
                    }
                }
            });

            const size_t layer_workers = std::max<size_t>(1, num_workers - 1);
            const size_t chunk = (num_layers + layer_workers - 1) / layer_workers;
            for (size_t w = 0; w < layer_workers; ++w) {
                const size_t l0 = w * chunk;
                const size_t l1 = std::min(num_layers, l0 + chunk);
                if (l0 < l1) workers.emplace_back(pack_range, l0, l1);
            }
            for (auto& th : workers) th.join();
            lm_thread.join();
            if (first_err) std::rethrow_exception(first_err);

            size_t total = lm_head.nbytes + static_cast<size_t>(cfg.hidden_size) * sizeof(float);
            for (const auto& l : layers) {
                total += l.q_w.nbytes + l.k_w.nbytes + l.v_w.nbytes + l.o_w.nbytes +
                         l.gate_w.nbytes + l.up_w.nbytes + l.down_w.nbytes +
                         static_cast<size_t>(cfg.hidden_size * 2) * sizeof(float);
            }
            packed_weight_bytes = total;

            // Precompute FP64 RoPE inverse frequencies once so MSL matches PyTorch FP32 bit-accurately.
            const int64_t half_d = cfg.head_dim / 2;
            std::vector<float> inv_freq(static_cast<size_t>(half_d));
            for (int64_t i = 0; i < half_d; ++i) {
                inv_freq[static_cast<size_t>(i)] = static_cast<float>(
                    1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                                   (2.0 * static_cast<double>(i)) / static_cast<double>(cfg.head_dim)));
            }
            rope_inv_freq = upload_f32_vec(device, inv_freq);
            const float zero_f = 0.0f;
            dummy_bias = [device newBufferWithBytes:&zero_f length:sizeof(float) options:MTLResourceStorageModeShared];

            // Allocate persistent GPU-resident activations and KV cache.
            const size_t H = static_cast<size_t>(cfg.hidden_size);
            const size_t Q = static_cast<size_t>(cfg.q_dim());
            const size_t I = static_cast<size_t>(cfg.intermediate_size);
            const size_t V = static_cast<size_t>(cfg.vocab_size);
            const size_t kv_total =
                static_cast<size_t>(cfg.num_hidden_layers) * static_cast<size_t>(max_seq_len) *
                static_cast<size_t>(cfg.kv_dim());

            h_buf = [device newBufferWithLength:H * sizeof(float) options:MTLResourceStorageModeShared];
            norm_buf = [device newBufferWithLength:H * sizeof(float) options:MTLResourceStorageModeShared];
            q_buf = [device newBufferWithLength:Q * sizeof(float) options:MTLResourceStorageModeShared];
            attn_out_buf = [device newBufferWithLength:Q * sizeof(float) options:MTLResourceStorageModeShared];
            gate_buf = [device newBufferWithLength:I * sizeof(float) options:MTLResourceStorageModeShared];
            up_buf = [device newBufferWithLength:I * sizeof(float) options:MTLResourceStorageModeShared];
            logits_buf = [device newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
            k_cache_buf = [device newBufferWithLength:kv_total * sizeof(float) options:MTLResourceStorageModeShared];
            v_cache_buf = [device newBufferWithLength:kv_total * sizeof(float) options:MTLResourceStorageModeShared];
            std::memset([k_cache_buf contents], 0, kv_total * sizeof(float));
            std::memset([v_cache_buf contents], 0, kv_total * sizeof(float));
        }

        const auto t1 = std::chrono::steady_clock::now();
        pack_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x,
                        id<MTLBuffer> w,
                        id<MTLBuffer> out) const {
        const ModelConfig& cfg = model.config();
        RmsNormParamsCPU p{static_cast<uint32_t>(cfg.hidden_size), cfg.rms_norm_eps};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tg = std::min<NSUInteger>(256, pso_rmsnorm.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    void encode_gemv(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> x,
                     const GpuWeight& w,
                     id<MTLBuffer> bias,
                     bool has_bias,
                     bool add_residual,
                     id<MTLBuffer> y,
                     uint32_t out_offset_elems = 0) const {
        FusedGemvParamsCPU p{
            w.rows,
            w.cols,
            w.group_size,
            w.cols / w.group_size,
            has_bias ? 1u : 0u,
            add_residual ? 1u : 0u,
            out_offset_elems,
        };
        [enc setComputePipelineState:pso_gemv];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w.data offset:0 atIndex:1];
        if (precision == WeightPrecision::I8_G32 || precision == WeightPrecision::I4_G32) {
            [enc setBuffer:w.scales offset:0 atIndex:2];
            [enc setBuffer:(has_bias && bias ? bias : dummy_bias) offset:0 atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
        } else {
            [enc setBuffer:(has_bias && bias ? bias : dummy_bias) offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
        }
        const NSUInteger num_tg = static_cast<NSUInteger>((w.rows + 3u) / 4u);
        [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Encode ALL decoder layers + optional lm_head for position `pos` into an active command encoder!
    void encode_token_step(id<MTLComputeCommandEncoder> enc, int64_t pos, bool compute_logits) const {
        const ModelConfig& cfg = model.config();
        const uint32_t kv_dim = static_cast<uint32_t>(cfg.kv_dim());
        const uint32_t layer_stride = static_cast<uint32_t>(max_seq_len) * kv_dim;
        const uint32_t half_d = static_cast<uint32_t>(cfg.head_dim / 2);
        const uint32_t I = static_cast<uint32_t>(cfg.intermediate_size);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        for (size_t l = 0; l < layers.size(); ++l) {
            const GpuLayer& gl = layers[l];
            const uint32_t layer_kv_base = static_cast<uint32_t>(l) * layer_stride;
            const uint32_t pos_kv_offset = layer_kv_base + static_cast<uint32_t>(pos) * kv_dim;

            // 1. Pre-attention RMSNorm
            encode_rmsnorm(enc, h_buf, gl.input_norm, norm_buf);

            // 2. Q, K, V projections (K and V write directly into GPU KV cache at pos!)
            encode_gemv(enc, norm_buf, gl.q_w, gl.q_b, gl.has_q_b, false, q_buf, 0);
            encode_gemv(enc, norm_buf, gl.k_w, gl.k_b, gl.has_k_b, false, k_cache_buf, pos_kv_offset);
            encode_gemv(enc, norm_buf, gl.v_w, gl.v_b, gl.has_v_b, false, v_cache_buf, pos_kv_offset);

            // 3. In-place NeoX RoPE on Q and K[l, pos]
            {
                RopeParamsCPU rq{static_cast<uint32_t>(cfg.num_attention_heads),
                                 static_cast<uint32_t>(cfg.head_dim), 0u, static_cast<int32_t>(pos)};
                [enc setComputePipelineState:pso_rope];
                [enc setBuffer:q_buf offset:0 atIndex:0];
                [enc setBuffer:rope_inv_freq offset:0 atIndex:1];
                [enc setBytes:&rq length:sizeof(rq) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(half_d, static_cast<NSUInteger>(cfg.num_attention_heads), 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(half_d, 64), 1, 1)];

                RopeParamsCPU rk{static_cast<uint32_t>(cfg.num_key_value_heads),
                                 static_cast<uint32_t>(cfg.head_dim), pos_kv_offset, static_cast<int32_t>(pos)};
                [enc setBuffer:k_cache_buf offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(half_d, static_cast<NSUInteger>(cfg.num_key_value_heads), 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(half_d, 64), 1, 1)];
            }

            // 4. Online-softmax GQA attention directly over GPU KV cache [0..pos]
            {
                DecodeAttnParamsCPU ap{
                    static_cast<int32_t>(pos + 1),
                    static_cast<uint32_t>(cfg.num_attention_heads),
                    static_cast<uint32_t>(cfg.num_key_value_heads),
                    static_cast<uint32_t>(cfg.head_dim),
                    layer_kv_base,
                    attn_scale,
                };
                [enc setComputePipelineState:pso_decode_attn];
                [enc setBuffer:q_buf offset:0 atIndex:0];
                [enc setBuffer:k_cache_buf offset:0 atIndex:1];
                [enc setBuffer:v_cache_buf offset:0 atIndex:2];
                [enc setBuffer:attn_out_buf offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cfg.num_attention_heads), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // 5. O projection with FUSED residual add into h_buf!
            encode_gemv(enc, attn_out_buf, gl.o_w, nil, false, /*add_residual=*/true, h_buf, 0);

            // 6. Pre-MLP RMSNorm + SwiGLU MLP with FUSED residual add into h_buf!
            encode_rmsnorm(enc, h_buf, gl.post_attn_norm, norm_buf);
            encode_gemv(enc, norm_buf, gl.gate_w, nil, false, false, gate_buf, 0);
            encode_gemv(enc, norm_buf, gl.up_w, nil, false, false, up_buf, 0);

            [enc setComputePipelineState:pso_swiglu];
            [enc setBuffer:gate_buf offset:0 atIndex:0];
            [enc setBuffer:up_buf offset:0 atIndex:1];
            [enc setBytes:&I length:sizeof(I) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(I, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemv(enc, gate_buf, gl.down_w, nil, false, /*add_residual=*/true, h_buf, 0);
        }

        if (compute_logits) {
            encode_rmsnorm(enc, h_buf, final_norm, norm_buf);
            encode_gemv(enc, norm_buf, lm_head, nil, false, false, logits_buf, 0);
        }
    }
};

MetalResidentEngine::MetalResidentEngine(const TransformerModel& model,
                                         WeightPrecision precision,
                                         int64_t max_seq_len)
    : impl_(std::make_unique<Impl>(model, precision, max_seq_len)) {}

MetalResidentEngine::~MetalResidentEngine() = default;
MetalResidentEngine::MetalResidentEngine(MetalResidentEngine&&) noexcept = default;
MetalResidentEngine& MetalResidentEngine::operator=(MetalResidentEngine&&) noexcept = default;

bool MetalResidentEngine::is_available() noexcept {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil;
    }
}

const ModelConfig& MetalResidentEngine::config() const noexcept { return impl_->model.config(); }
WeightPrecision MetalResidentEngine::precision() const noexcept { return impl_->precision; }
std::string MetalResidentEngine::device_name() const {
    return impl_->device.name ? std::string([impl_->device.name UTF8String]) : "Apple Metal GPU";
}
double MetalResidentEngine::pack_time_ms() const noexcept { return impl_->pack_time_ms; }
size_t MetalResidentEngine::packed_weight_bytes() const noexcept { return impl_->packed_weight_bytes; }
int64_t MetalResidentEngine::max_seq_len() const noexcept { return impl_->max_seq_len; }

void MetalResidentEngine::reset_kv_cache() noexcept {
    const ModelConfig& cfg = impl_->model.config();
    const size_t kv_bytes = static_cast<size_t>(cfg.num_hidden_layers) *
                            static_cast<size_t>(impl_->max_seq_len) *
                            static_cast<size_t>(cfg.kv_dim()) * sizeof(float);
    std::memset([impl_->k_cache_buf contents], 0, kv_bytes);
    std::memset([impl_->v_cache_buf contents], 0, kv_bytes);
}

void MetalResidentEngine::forward_token(int32_t token_id,
                                        int64_t pos,
                                        std::vector<float>& logits_out,
                                        bool compute_logits) {
    const ModelConfig& cfg = impl_->model.config();
    if (token_id < 0 || token_id >= cfg.vocab_size) {
        throw std::out_of_range("MetalResidentEngine::forward_token token_id out of vocab range");
    }
    if (pos < 0 || pos >= impl_->max_seq_len) {
        throw std::out_of_range("MetalResidentEngine::forward_token pos exceeds max_seq_len");
    }

    @autoreleasepool {
        // 1. Write token embedding directly into GPU-shared h_buf (zero copy!)
        impl_->model.embed_tokens().decode_row_to_f32(token_id, static_cast<float*>([impl_->h_buf contents]));

        // 2. Encode ALL decoder layers + final norm + lm_head into ONE MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        impl_->encode_token_step(enc, pos, compute_logits);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];  // ONE single sync per generated token!

        if (compute_logits) {
            logits_out.resize(static_cast<size_t>(cfg.vocab_size));
            std::memcpy(logits_out.data(), [impl_->logits_buf contents],
                        static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
    }
}

void MetalResidentEngine::forward_prefill(std::span<const int32_t> tokens,
                                          int64_t start_pos,
                                          std::vector<float>& last_logits_out) {
    if (tokens.empty()) {
        throw std::invalid_argument("MetalResidentEngine::forward_prefill requires non-empty tokens");
    }
    const ModelConfig& cfg = impl_->model.config();
    const int64_t S = static_cast<int64_t>(tokens.size());
    if (start_pos < 0 || start_pos > impl_->max_seq_len - S) {
        throw std::out_of_range("MetalResidentEngine::forward_prefill range exceeds max_seq_len");
    }
    for (int32_t tok : tokens) {
        if (tok < 0 || tok >= cfg.vocab_size) {
            throw std::out_of_range("MetalResidentEngine::forward_prefill token_id out of vocab range");
        }
    }

    @autoreleasepool {
        // Upload all S prompt embeddings into one shared buffer and execute the entire prompt
        // in ONE command buffer per chunk (up to 64 tokens/chunk) with ZERO per-op CPU waits!
        const size_t H = static_cast<size_t>(cfg.hidden_size);
        id<MTLBuffer> prompt_emb = [impl_->device newBufferWithLength:static_cast<size_t>(S) * H * sizeof(float)
                                                              options:MTLResourceStorageModeShared];
        float* emb_dst = static_cast<float*>([prompt_emb contents]);
        for (int64_t t = 0; t < S; ++t) {
            impl_->model.embed_tokens().decode_row_to_f32(tokens[static_cast<size_t>(t)], emb_dst + t * H);
        }

        constexpr int64_t kChunk = 64;
        if (S > 1 && impl_->precision == WeightPrecision::F16) {
            // Tiled simdgroup_matrix_multiply_accumulate FP16 batched prefill!
            const size_t Q = static_cast<size_t>(cfg.q_dim());
            const size_t KV = static_cast<size_t>(cfg.kv_dim());
            const size_t I = static_cast<size_t>(cfg.intermediate_size);
            const uint32_t layer_stride = static_cast<uint32_t>(impl_->max_seq_len) * static_cast<uint32_t>(KV);
            const uint32_t half_d = static_cast<uint32_t>(cfg.head_dim / 2);
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            const size_t max_c = static_cast<size_t>(std::min<int64_t>(S, kChunk));

            id<MTLBuffer> h_b = [impl_->device newBufferWithLength:max_c * H * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> norm_b = [impl_->device newBufferWithLength:max_c * H * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> q_b = [impl_->device newBufferWithLength:max_c * Q * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> attn_b = [impl_->device newBufferWithLength:max_c * Q * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> gate_b = [impl_->device newBufferWithLength:max_c * I * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> up_b = [impl_->device newBufferWithLength:max_c * I * sizeof(float) options:MTLResourceStorageModeShared];

            auto encode_gemm = [&](id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> a_buf,
                                   const GpuWeight& w,
                                   id<MTLBuffer> bias,
                                   bool has_bias,
                                   bool add_res,
                                   id<MTLBuffer> c_buf,
                                   uint32_t m_rows,
                                   uint32_t c_offset_elems = 0u) {
                GemmF16ParamsCPU gp{m_rows, w.rows, w.cols, has_bias ? 1u : 0u, add_res ? 1u : 0u, c_offset_elems};
                [enc setComputePipelineState:impl_->pso_gemm_f16];
                [enc setBuffer:a_buf offset:0 atIndex:0];
                [enc setBuffer:w.data offset:0 atIndex:1];
                [enc setBuffer:(has_bias && bias ? bias : impl_->dummy_bias) offset:0 atIndex:2];
                [enc setBuffer:c_buf offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                const NSUInteger tg_x = static_cast<NSUInteger>((w.rows + 31u) / 32u);
                const NSUInteger tg_y = static_cast<NSUInteger>((m_rows + 31u) / 32u);
                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            for (int64_t c0 = 0; c0 < S; c0 += kChunk) {
                const int64_t c1 = std::min<int64_t>(S, c0 + kChunk);
                const uint32_t C = static_cast<uint32_t>(c1 - c0);
                std::memcpy([h_b contents], emb_dst + c0 * static_cast<int64_t>(H),
                            static_cast<size_t>(C) * H * sizeof(float));

                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                const NSUInteger rms_tg = std::min<NSUInteger>(256, impl_->pso_rmsnorm.maxTotalThreadsPerThreadgroup);
                for (size_t l = 0; l < impl_->layers.size(); ++l) {
                    const GpuLayer& gl = impl_->layers[l];
                    const uint32_t layer_kv_base = static_cast<uint32_t>(l) * layer_stride;
                    const uint32_t chunk_kv_offset =
                        layer_kv_base + static_cast<uint32_t>(start_pos + c0) * static_cast<uint32_t>(KV);

                    // 1. Batched pre-attention RMSNorm
                    {
                        RmsNormParamsCPU rp{static_cast<uint32_t>(H), cfg.rms_norm_eps};
                        [enc setComputePipelineState:impl_->pso_rmsnorm];
                        [enc setBuffer:h_b offset:0 atIndex:0];
                        [enc setBuffer:gl.input_norm offset:0 atIndex:1];
                        [enc setBuffer:norm_b offset:0 atIndex:2];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
                    }

                    // 2. Batched simdgroup_matrix FP16 Q, K, V GEMMs (K/V write directly into KV cache!)
                    encode_gemm(enc, norm_b, gl.q_w, gl.q_b, gl.has_q_b, false, q_b, C, 0u);
                    encode_gemm(enc, norm_b, gl.k_w, gl.k_b, gl.has_k_b, false, impl_->k_cache_buf, C, chunk_kv_offset);
                    encode_gemm(enc, norm_b, gl.v_w, gl.v_b, gl.has_v_b, false, impl_->v_cache_buf, C, chunk_kv_offset);

                    // 3. Batched NeoX RoPE on Q and K[start_pos + c0 .. start_pos + c1)
                    {
                        RopeBatchParamsCPU rq{C, static_cast<uint32_t>(cfg.num_attention_heads),
                                              static_cast<uint32_t>(cfg.head_dim), 0u, static_cast<int32_t>(start_pos + c0)};
                        [enc setComputePipelineState:impl_->pso_rope_batch];
                        [enc setBuffer:q_b offset:0 atIndex:0];
                        [enc setBuffer:impl_->rope_inv_freq offset:0 atIndex:1];
                        [enc setBytes:&rq length:sizeof(rq) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(half_d, static_cast<NSUInteger>(cfg.num_attention_heads), C)
                            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(half_d, 32), 1, 1)];

                        RopeBatchParamsCPU rk{C, static_cast<uint32_t>(cfg.num_key_value_heads),
                                              static_cast<uint32_t>(cfg.head_dim), chunk_kv_offset,
                                              static_cast<int32_t>(start_pos + c0)};
                        [enc setBuffer:impl_->k_cache_buf offset:0 atIndex:0];
                        [enc setBytes:&rk length:sizeof(rk) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(half_d, static_cast<NSUInteger>(cfg.num_key_value_heads), C)
                            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(half_d, 32), 1, 1)];
                    }

                    // 4. Batched FlashAttention-2 causal over [0 .. start_pos + c1)
                    {
                        FlashAttnParamsCPU fp{
                            static_cast<int32_t>(C),
                            static_cast<int32_t>(start_pos + c1),
                            static_cast<uint32_t>(cfg.num_attention_heads),
                            static_cast<uint32_t>(cfg.num_key_value_heads),
                            static_cast<uint32_t>(cfg.head_dim),
                            static_cast<int32_t>(start_pos + c0),
                            attn_scale,
                        };
                        [enc setComputePipelineState:impl_->pso_flash_attn];
                        [enc setBuffer:q_b offset:0 atIndex:0];
                        [enc setBuffer:impl_->k_cache_buf offset:static_cast<NSUInteger>(layer_kv_base) * sizeof(float) atIndex:1];
                        [enc setBuffer:impl_->v_cache_buf offset:static_cast<NSUInteger>(layer_kv_base) * sizeof(float) atIndex:2];
                        [enc setBuffer:attn_b offset:0 atIndex:3];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cfg.num_attention_heads), C, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    // 5. Batched O GEMM with fused residual add into h_b
                    encode_gemm(enc, attn_b, gl.o_w, nil, false, /*add_res=*/true, h_b, C, 0u);

                    // 6. Batched post-attn RMSNorm + SwiGLU MLP GEMMs with fused residual add
                    {
                        RmsNormParamsCPU rp{static_cast<uint32_t>(H), cfg.rms_norm_eps};
                        [enc setComputePipelineState:impl_->pso_rmsnorm];
                        [enc setBuffer:h_b offset:0 atIndex:0];
                        [enc setBuffer:gl.post_attn_norm offset:0 atIndex:1];
                        [enc setBuffer:norm_b offset:0 atIndex:2];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
                    }
                    encode_gemm(enc, norm_b, gl.gate_w, nil, false, false, gate_b, C, 0u);
                    encode_gemm(enc, norm_b, gl.up_w, nil, false, false, up_b, C, 0u);
                    {
                        const uint32_t sw_elems = C * static_cast<uint32_t>(I);
                        [enc setComputePipelineState:impl_->pso_swiglu];
                        [enc setBuffer:gate_b offset:0 atIndex:0];
                        [enc setBuffer:up_b offset:0 atIndex:1];
                        [enc setBytes:&sw_elems length:sizeof(sw_elems) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(sw_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encode_gemm(enc, gate_b, gl.down_w, nil, false, /*add_res=*/true, h_b, C, 0u);
                }

                if (c1 == S) {
                    CopyParamsCPU cp{static_cast<uint32_t>((C - 1u) * static_cast<uint32_t>(H)), static_cast<uint32_t>(H)};
                    [enc setComputePipelineState:impl_->pso_copy];
                    [enc setBuffer:h_b offset:0 atIndex:0];
                    [enc setBuffer:impl_->h_buf offset:0 atIndex:1];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(H, 256), 1, 1)];

                    impl_->encode_rmsnorm(enc, impl_->h_buf, impl_->final_norm, impl_->norm_buf);
                    impl_->encode_gemv(enc, impl_->norm_buf, impl_->lm_head, nil, false, false, impl_->logits_buf, 0u);
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        } else {
            for (int64_t c0 = 0; c0 < S; c0 += kChunk) {
                const int64_t c1 = std::min<int64_t>(S, c0 + kChunk);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int64_t t = c0; t < c1; ++t) {
                    CopyParamsCPU cp{static_cast<uint32_t>(t * static_cast<int64_t>(H)), static_cast<uint32_t>(H)};
                    [enc setComputePipelineState:impl_->pso_copy];
                    [enc setBuffer:prompt_emb offset:0 atIndex:0];
                    [enc setBuffer:impl_->h_buf offset:0 atIndex:1];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(H, 256), 1, 1)];

                    impl_->encode_token_step(enc, start_pos + t, /*compute_logits=*/(t == S - 1));
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }

        last_logits_out.resize(static_cast<size_t>(cfg.vocab_size));
        std::memcpy(last_logits_out.data(), [impl_->logits_buf contents],
                    static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
}

GenerationResult MetalResidentEngine::generate(std::span<const int32_t> prompt_tokens,
                                               int32_t max_new_tokens,
                                               const SamplingParams& params) {
    GenerationResult res;
    res.weight_pack_ms = impl_->pack_time_ms;
    if (prompt_tokens.empty() || max_new_tokens <= 0) return res;

    const ModelConfig& cfg = impl_->model.config();
    Sampler sampler(params.seed);

    const auto tp0 = std::chrono::steady_clock::now();
    forward_prefill(prompt_tokens, 0, res.last_logits);
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    res.prefill_tok_per_sec =
        (res.prefill_ms > 0.0) ? (static_cast<double>(prompt_tokens.size()) * 1000.0 / res.prefill_ms) : 0.0;

    int32_t next_tok = sampler.sample(res.last_logits, params);
    res.tokens.push_back(next_tok);

    const auto td0 = std::chrono::steady_clock::now();
    int64_t pos = static_cast<int64_t>(prompt_tokens.size());
    int32_t decode_steps = 0;
    for (int32_t step = 1; step < max_new_tokens; ++step) {
        if (next_tok == cfg.eos_token_id) break;
        forward_token(next_tok, pos, res.last_logits, /*compute_logits=*/true);
        ++pos;
        ++decode_steps;
        next_tok = sampler.sample(res.last_logits, params);
        res.tokens.push_back(next_tok);
    }
    const auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.decode_tok_per_sec =
        (res.decode_ms > 0.0 && decode_steps > 0)
            ? (static_cast<double>(decode_steps) * 1000.0 / res.decode_ms)
            : 0.0;
    return res;
}

std::unique_ptr<ComputeBackend> create_metal_backend() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return nullptr;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) return nullptr;
        id<MTLLibrary> lib = compile_msl_library(device);
        if (!lib) return nullptr;

        auto pso_rms = make_pipeline(device, lib, @"rmsnorm_f32");
        auto pso_f16 = make_pipeline(device, lib, @"gemv_f16");
        auto pso_gemm_f16 = make_pipeline(device, lib, @"gemm_f16_simdgroup");
        auto pso_i8 = make_pipeline(device, lib, @"gemv_i8_group");
        auto pso_i4 = make_pipeline(device, lib, @"gemv_i4_group");
        auto pso_fa = make_pipeline(device, lib, @"flash_attention_causal_f32");
        auto pso_paged = make_pipeline(device, lib, @"paged_gqa_attention_causal_f32");
        if (!pso_rms || !pso_f16 || !pso_gemm_f16 || !pso_i8 || !pso_i4 || !pso_fa || !pso_paged) {
            return nullptr;
        }
        return std::make_unique<MetalBackend>(
            device, queue, pso_rms, pso_f16, pso_gemm_f16, pso_i8, pso_i4, pso_fa, pso_paged);
    }
}

}  // namespace infercore
