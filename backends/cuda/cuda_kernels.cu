// Portable NVIDIA CUDA kernels for infercore (sm_80+: A100, L4, H100, RTX 4090).
// Build standalone shared library for validation:
//   nvcc -O3 -arch=sm_80 --shared -Xcompiler -fPIC backends/cuda/cuda_kernels.cu -o libinfercore_cuda.so

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// -----------------------------------------------------------------------------
// 1. Batched RMSNorm kernel (1 block = 256 threads per row)
// -----------------------------------------------------------------------------
__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ weight,
                                   float* __restrict__ out,
                                   int dim,
                                   float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    float local_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        local_sq = fmaf(v, v, local_sq);
    }
    local_sq = warp_reduce_sum(local_sq);

    __shared__ float smem[32];
    if (lane == 0) smem[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float sum = (lane < num_warps) ? smem[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            smem[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * weight[i];
    }
}

// -----------------------------------------------------------------------------
// 2. FP16-weight / FP32-activation GEMV (4 warps/block, 1 warp/row, __half2 loads)
// -----------------------------------------------------------------------------
__global__ void gemv_f16_kernel(const float* __restrict__ x,
                                const __half* __restrict__ w,
                                float* __restrict__ y,
                                int rows,
                                int cols) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const __half* wrow = w + static_cast<size_t>(row) * cols;
    float acc = 0.0f;

    if ((cols & 1) == 0) {
        const int cols2 = cols >> 1;
        const __half2* w2 = reinterpret_cast<const __half2*>(wrow);
        const float2* x2 = reinterpret_cast<const float2*>(x);
        for (int j = lane; j < cols2; j += 32) {
            const float2 wf = __half22float2(w2[j]);
            const float2 xf = x2[j];
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    } else {
        for (int j = lane; j < cols; j += 32) {
            acc = fmaf(__half2float(wrow[j]), x[j], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// -----------------------------------------------------------------------------
// 3. Group-wise packed INT4 GEMV (4 warps/block, 1 warp/row)
// -----------------------------------------------------------------------------
__global__ void gemv_i4_group_kernel(const float* __restrict__ x,
                                     const uint8_t* __restrict__ packed,
                                     const float* __restrict__ scales,
                                     float* __restrict__ y,
                                     int rows,
                                     int cols,
                                     int group_size) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const int packed_cols = cols >> 1;
    const int groups_per_row = cols / group_size;
    const uint8_t* prow = packed + static_cast<size_t>(row) * packed_cols;
    const float* srow = scales + static_cast<size_t>(row) * groups_per_row;

    float acc = 0.0f;
    for (int bi = lane; bi < packed_cols; bi += 32) {
        const uint8_t b = prow[bi];
        const int col0 = bi << 1;
        const float s = srow[col0 / group_size];
        const float q0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
        const float q1 = static_cast<float>(static_cast<int>((b >> 4u) & 0x0Fu) - 8);
        acc = fmaf(q0 * x[col0] + q1 * x[col0 + 1], s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// -----------------------------------------------------------------------------
// 4. Online-Softmax FlashAttention-2 with GQA + Causal Mask (1 warp per (q_pos, q_head))
// -----------------------------------------------------------------------------
__global__ void flash_attention_causal_f32_kernel(const float* __restrict__ Q,
                                                  const float* __restrict__ K,
                                                  const float* __restrict__ V,
                                                  float* __restrict__ O,
                                                  int seq_q,
                                                  int seq_kv,
                                                  int num_q_heads,
                                                  int num_kv_heads,
                                                  int head_dim,
                                                  int query_pos_offset,
                                                  float scale) {
    const int qi = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    if (qh >= num_q_heads || qi >= seq_q) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;
    const int max_kv = min(seq_kv - 1, query_pos_offset + qi);

    const size_t q_stride = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * head_dim;
    const float* q_ptr = Q + qi * q_stride + static_cast<size_t>(qh) * head_dim;
    float* o_ptr = O + qi * q_stride + static_cast<size_t>(qh) * head_dim;

    const int chunks = (head_dim + 31) >> 5;
    if (max_kv < 0) {
        for (int c = 0; c < chunks; ++c) {
            const int d = c * 32 + lane;
            if (d < head_dim) o_ptr[d] = 0.0f;
        }
        return;
    }

    float q_reg[8];
    float o_reg[8];
    for (int c = 0; c < chunks; ++c) {
        const int d = c * 32 + lane;
        q_reg[c] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    __shared__ float tile_scores[32];

    for (int kv_start = 0; kv_start <= max_kv; kv_start += 32) {
        const int kv_end = min(max_kv + 1, kv_start + 32);
        const int tile_len = kv_end - kv_start;

        for (int t = 0; t < tile_len; ++t) {
            const float* k_ptr = K + (kv_start + t) * kv_stride + static_cast<size_t>(kvh) * head_dim;
            float partial = 0.0f;
            for (int c = 0; c < chunks; ++c) {
                const int d = c * 32 + lane;
                if (d < head_dim) partial = fmaf(q_reg[c], k_ptr[d], partial);
            }
            const float dot_qk = warp_reduce_sum(partial) * scale;
            if (lane == 0) tile_scores[t] = dot_qk;
        }
        __syncwarp();

        const float s_lane = (lane < tile_len) ? tile_scores[lane] : -INFINITY;
        const float tile_max = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(s_lane), 0);
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;

        if (l_i > 0.0f && alpha != 1.0f) {
            for (int c = 0; c < chunks; ++c) o_reg[c] *= alpha;
        }

        const float p_lane = (lane < tile_len) ? expf(s_lane - m_new) : 0.0f;
        const float tile_sum = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(p_lane), 0);
        if (lane < tile_len) tile_scores[lane] = p_lane;
        __syncwarp();

        for (int t = 0; t < tile_len; ++t) {
            const float p_val = tile_scores[t];
            const float* v_ptr = V + (kv_start + t) * kv_stride + static_cast<size_t>(kvh) * head_dim;
            for (int c = 0; c < chunks; ++c) {
                const int d = c * 32 + lane;
                if (d < head_dim) o_reg[c] = fmaf(p_val, v_ptr[d], o_reg[c]);
            }
        }
        l_i = fmaf(alpha, l_i, tile_sum);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const int d = c * 32 + lane;
        if (d < head_dim) o_ptr[d] = o_reg[c] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 5. Fused Epilogue FP16 GEMV (optional bias, residual add, output offset)
// -----------------------------------------------------------------------------
__global__ void gemv_f16_fused_kernel(const float* __restrict__ x,
                                      const __half* __restrict__ w,
                                      const float* __restrict__ bias,
                                      float* __restrict__ y,
                                      int rows,
                                      int cols,
                                      int has_bias,
                                      int add_residual,
                                      int out_offset_elems) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const __half* wrow = w + static_cast<size_t>(row) * cols;
    float acc = 0.0f;

    if ((cols & 1) == 0) {
        const int cols2 = cols >> 1;
        const __half2* w2 = reinterpret_cast<const __half2*>(wrow);
        const float2* x2 = reinterpret_cast<const float2*>(x);
        for (int j = lane; j < cols2; j += 32) {
            const float2 wf = __half22float2(w2[j]);
            const float2 xf = x2[j];
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    } else {
        for (int j = lane; j < cols; j += 32) {
            acc = fmaf(__half2float(wrow[j]), x[j], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (has_bias && bias != nullptr) acc += bias[row];
        const size_t dst = static_cast<size_t>(out_offset_elems) + static_cast<size_t>(row);
        y[dst] = add_residual ? (y[dst] + acc) : acc;
    }
}

// -----------------------------------------------------------------------------
// 6. Tiled FP16-Weight Batched Prefill GEMM: C[M, N] = A[M, K] @ W_f16[N, K]^T + bias
//    Shared-memory 16x16 tiling with FP32 accumulation and exact bounds guards.
// -----------------------------------------------------------------------------
__global__ void gemm_f16_tiled_kernel(const float* __restrict__ A,
                                      const __half* __restrict__ W,
                                      const float* __restrict__ bias,
                                      float* __restrict__ C,
                                      int M,
                                      int N,
                                      int K) {
    constexpr int kTile = 16;
    __shared__ float As[kTile][kTile];
    __shared__ float Ws[kTile][kTile];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int a_col = k0 + threadIdx.x;
        const int w_col = k0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[static_cast<size_t>(row) * K + a_col] : 0.0f;
        Ws[threadIdx.y][threadIdx.x] =
            (col < N && w_col < K) ? __half2float(W[static_cast<size_t>(col) * K + w_col]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < kTile; ++t) {
            acc = fmaf(As[threadIdx.y][t], Ws[t][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias != nullptr) acc += bias[col];
        C[static_cast<size_t>(row) * N + col] = acc;
    }
}

// -----------------------------------------------------------------------------
// 7. PagedKVCache Online-Softmax Causal GQA Attention (zero gather copy)
//    Physical KV pool layout:
//      offset(block, layer, slot) = ((block * num_layers + layer) * block_size + slot) * kv_dim
// -----------------------------------------------------------------------------
__global__ void paged_gqa_attention_causal_f32_kernel(const float* __restrict__ Q,
                                                      const float* __restrict__ K_pool,
                                                      const float* __restrict__ V_pool,
                                                      const int32_t* __restrict__ block_table,
                                                      float* __restrict__ O,
                                                      int seq_q,
                                                      int context_len,
                                                      int num_layers,
                                                      int layer_idx,
                                                      int block_size,
                                                      int num_q_heads,
                                                      int num_kv_heads,
                                                      int head_dim,
                                                      int query_pos_offset,
                                                      float scale) {
    const int qi = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    if (qh >= num_q_heads || qi >= seq_q) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;
    const int max_kv = min(context_len - 1, query_pos_offset + qi);

    const size_t q_stride = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t block_floats = static_cast<size_t>(num_layers) * block_size * kv_dim;
    const size_t layer_offset = static_cast<size_t>(layer_idx) * block_size * kv_dim;

    const float* q_ptr = Q + static_cast<size_t>(qi) * q_stride + static_cast<size_t>(qh) * head_dim;
    float* o_ptr = O + static_cast<size_t>(qi) * q_stride + static_cast<size_t>(qh) * head_dim;

    const int chunks = (head_dim + 31) >> 5;
    if (max_kv < 0) {
        for (int c = 0; c < chunks; ++c) {
            const int d = c * 32 + lane;
            if (d < head_dim) o_ptr[d] = 0.0f;
        }
        return;
    }

    float q_reg[8];
    float o_reg[8];
    for (int c = 0; c < chunks; ++c) {
        const int d = c * 32 + lane;
        q_reg[c] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    __shared__ float tile_scores[32];

    for (int kv_start = 0; kv_start <= max_kv; kv_start += 32) {
        const int kv_end = min(max_kv + 1, kv_start + 32);
        const int tile_len = kv_end - kv_start;

        for (int t = 0; t < tile_len; ++t) {
            const int kv_pos = kv_start + t;
            const int phys_blk = block_table[kv_pos / block_size];
            const int slot = kv_pos % block_size;
            const size_t base = static_cast<size_t>(phys_blk) * block_floats +
                                layer_offset + static_cast<size_t>(slot) * kv_dim +
                                static_cast<size_t>(kvh) * head_dim;
            const float* k_ptr = K_pool + base;
            float partial = 0.0f;
            for (int c = 0; c < chunks; ++c) {
                const int d = c * 32 + lane;
                if (d < head_dim) partial = fmaf(q_reg[c], k_ptr[d], partial);
            }
            const float dot_qk = warp_reduce_sum(partial) * scale;
            if (lane == 0) tile_scores[t] = dot_qk;
        }
        __syncwarp();

        const float s_lane = (lane < tile_len) ? tile_scores[lane] : -INFINITY;
        const float tile_max = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(s_lane), 0);
        const float m_new = fmaxf(m_i, tile_max);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;

        if (l_i > 0.0f && alpha != 1.0f) {
            for (int c = 0; c < chunks; ++c) o_reg[c] *= alpha;
        }

        const float p_lane = (lane < tile_len) ? expf(s_lane - m_new) : 0.0f;
        const float tile_sum = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(p_lane), 0);
        if (lane < tile_len) tile_scores[lane] = p_lane;
        __syncwarp();

        for (int t = 0; t < tile_len; ++t) {
            const float p_val = tile_scores[t];
            const int kv_pos = kv_start + t;
            const int phys_blk = block_table[kv_pos / block_size];
            const int slot = kv_pos % block_size;
            const size_t base = static_cast<size_t>(phys_blk) * block_floats +
                                layer_offset + static_cast<size_t>(slot) * kv_dim +
                                static_cast<size_t>(kvh) * head_dim;
            const float* v_ptr = V_pool + base;
            for (int c = 0; c < chunks; ++c) {
                const int d = c * 32 + lane;
                if (d < head_dim) o_reg[c] = fmaf(p_val, v_ptr[d], o_reg[c]);
            }
        }
        l_i = fmaf(alpha, l_i, tile_sum);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const int d = c * 32 + lane;
        if (d < head_dim) o_ptr[d] = o_reg[c] * inv_l;
    }
}

}  // namespace

extern "C" {

int infercore_cuda_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                           int num_rows, int dim, float eps) {
    if (num_rows <= 0 || dim <= 0) return static_cast<int>(cudaErrorInvalidValue);
    rmsnorm_f32_kernel<<<num_rows, 256>>>(d_x, d_w, d_out, dim, eps);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

int infercore_cuda_gemv_f16(const float* d_x, const uint16_t* d_w, float* d_y,
                            int rows, int cols) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (rows + 3) / 4;
    gemv_f16_kernel<<<blocks, 128>>>(d_x, reinterpret_cast<const __half*>(d_w), d_y, rows, cols);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

int infercore_cuda_gemv_f16_fused(const float* d_x, const uint16_t* d_w, const float* d_bias,
                                  float* d_y, int rows, int cols,
                                  int has_bias, int add_residual, int out_offset_elems) {
    if (rows <= 0 || cols <= 0 || out_offset_elems < 0) return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (rows + 3) / 4;
    gemv_f16_fused_kernel<<<blocks, 128>>>(
        d_x, reinterpret_cast<const __half*>(d_w), d_bias, d_y,
        rows, cols, has_bias, add_residual, out_offset_elems);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

int infercore_cuda_gemm_f16(const float* d_a, const uint16_t* d_w, const float* d_bias,
                            float* d_c, int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 block(16, 16, 1);
    dim3 grid(static_cast<unsigned>((n + 15) / 16), static_cast<unsigned>((m + 15) / 16), 1);
    gemm_f16_tiled_kernel<<<grid, block>>>(
        d_a, reinterpret_cast<const __half*>(d_w), d_bias, d_c, m, n, k);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

int infercore_cuda_gemv_i4(const float* d_x, const uint8_t* d_packed, const float* d_scales,
                           float* d_y, int rows, int cols, int group_size) {
    if (rows <= 0 || cols <= 0 || group_size <= 0 || (cols % group_size) != 0 || (group_size & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int blocks = (rows + 3) / 4;
    gemv_i4_group_kernel<<<blocks, 128>>>(d_x, d_packed, d_scales, d_y, rows, cols, group_size);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

int infercore_cuda_flash_attention_causal(const float* d_q, const float* d_k, const float* d_v,
                                          float* d_o, int seq_q, int seq_kv,
                                          int num_q_heads, int num_kv_heads,
                                          int head_dim, int query_pos_offset) {
    if (seq_q <= 0 || seq_kv <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > 256 || (num_q_heads % num_kv_heads) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // Put seq_q on gridDim.x (2^31-1 limit) and num_q_heads on gridDim.y (65535 limit).
    dim3 grid(static_cast<unsigned>(seq_q), static_cast<unsigned>(num_q_heads), 1);
    dim3 block(32, 1, 1);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    flash_attention_causal_f32_kernel<<<grid, block>>>(
        d_q, d_k, d_v, d_o, seq_q, seq_kv, num_q_heads, num_kv_heads,
        head_dim, query_pos_offset, scale);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

int infercore_cuda_paged_attention_causal(const float* d_q, const float* d_k_pool,
                                          const float* d_v_pool, const int32_t* d_block_table,
                                          float* d_o, int seq_q, int context_len,
                                          int num_layers, int layer_idx, int block_size,
                                          int num_q_heads, int num_kv_heads,
                                          int head_dim, int query_pos_offset) {
    if (seq_q <= 0 || context_len <= 0 || num_layers <= 0 || layer_idx < 0 ||
        layer_idx >= num_layers || block_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > 256 || (num_q_heads % num_kv_heads) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<unsigned>(seq_q), static_cast<unsigned>(num_q_heads), 1);
    dim3 block(32, 1, 1);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    paged_gqa_attention_causal_f32_kernel<<<grid, block>>>(
        d_q, d_k_pool, d_v_pool, d_block_table, d_o,
        seq_q, context_len, num_layers, layer_idx, block_size,
        num_q_heads, num_kv_heads, head_dim, query_pos_offset, scale);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}

}  // extern "C"
