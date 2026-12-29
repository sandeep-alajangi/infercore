#include "test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "infercore/backend.hpp"
#include "infercore/tensor.hpp"
#include "infercore/transformer.hpp"

using namespace infercore;

namespace {

std::vector<float> make_random_vec(size_t n, uint64_t seed, float scale = 0.5f) {
    std::vector<float> v(n);
    uint64_t st = seed ? seed : 0x123456789ABCDEFULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        v[i] = (u * 2.0f - 1.0f) * scale;
    }
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(a[i] - b[i]));
    }
    return mx;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

}  // namespace

INFERCORE_TEST(cpu_accelerate_amx_gemm_and_neon_rmsnorm) {
    auto cpu = create_cpu_backend();

    // 1. Accelerate AMX GEMM: C[M, N] = A[M, K] @ B[N, K]^T
    const int64_t M = 19, N = 37, K = 128;
    auto A = make_random_vec(static_cast<size_t>(M * K), 101);
    auto B = make_random_vec(static_cast<size_t>(N * K), 202);
    std::vector<float> C_amx(static_cast<size_t>(M * N), 0.0f);
    std::vector<float> C_ref(static_cast<size_t>(M * N), 0.0f);

    cpu->gemm_f32(A.data(), B.data(), C_amx.data(), M, N, K);
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (int64_t j = 0; j < K; ++j) {
                acc += A[static_cast<size_t>(r * K + j)] * B[static_cast<size_t>(c * K + j)];
            }
            C_ref[static_cast<size_t>(r * N + c)] = acc;
        }
    }
    EXPECT_TRUE(max_abs_diff(C_amx, C_ref) < 1e-4f);

    // 2. NEON Batched RMSNorm
    const int64_t rows = 13, dim = 256;
    auto X = make_random_vec(static_cast<size_t>(rows * dim), 303);
    auto W = make_random_vec(static_cast<size_t>(dim), 404, 1.5f);
    std::vector<float> Y_neon(static_cast<size_t>(rows * dim));
    std::vector<float> Y_ref(static_cast<size_t>(rows * dim));
    cpu->rms_norm(X.data(), W.data(), Y_neon.data(), rows, dim, 1e-6f);
    for (int64_t r = 0; r < rows; ++r) {
        ops::rms_norm(X.data() + r * dim, W.data(), Y_ref.data() + r * dim, dim, 1e-6f);
    }
    EXPECT_TRUE(max_abs_diff(Y_neon, Y_ref) < 1e-5f);
}

INFERCORE_TEST(flash_attention_causal_prefill_chunked_and_decode) {
    auto cpu = create_cpu_backend();

    struct Case {
        int64_t seq_q;
        int64_t seq_kv;
        int64_t hq;
        int64_t hkv;
        int64_t d;
        int64_t offset;
    };
    const std::vector<Case> cases = {
        {37, 37, 12, 2, 128, 0},    // Full causal prefill (Qwen2.5 GQA geometry)
        {16, 80, 12, 2, 128, 64},   // Chunked prefill (Sarathi chunk attending to 64 cached + 16 new)
        {1, 129, 12, 2, 128, 128},  // Single-token decode step
        {65, 65, 4, 4, 64, 0},      // MHA crossing 64-token tile boundary
    };

    for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto& c = cases[idx];
        auto Q = make_random_vec(static_cast<size_t>(c.seq_q * c.hq * c.d), 1000 + idx, 0.3f);
        auto K = make_random_vec(static_cast<size_t>(c.seq_kv * c.hkv * c.d), 2000 + idx, 0.3f);
        auto V = make_random_vec(static_cast<size_t>(c.seq_kv * c.hkv * c.d), 3000 + idx, 0.3f);
        std::vector<float> O_flash(Q.size(), 0.0f);
        std::vector<float> O_ref(Q.size(), 0.0f);

        cpu->flash_attention_causal(Q.data(), K.data(), V.data(), O_flash.data(),
                                    c.seq_q, c.seq_kv, c.hq, c.hkv, c.d, c.offset);
        naive_attention_causal_ref(Q.data(), K.data(), V.data(), O_ref.data(),
                                   c.seq_q, c.seq_kv, c.hq, c.hkv, c.d, c.offset);
        const float err = max_abs_diff(O_flash, O_ref);
        EXPECT_TRUE(err < 1e-4f);
    }
}

INFERCORE_TEST(quantized_gemv_f16_i8_i4_accuracy_and_compression) {
    auto cpu = create_cpu_backend();
    const int64_t N = 256, K = 512;
    auto w_vals = make_random_vec(static_cast<size_t>(N * K), 555, 0.1f);
    auto x_vals = make_random_vec(static_cast<size_t>(K), 666, 1.0f);

    OwnedTensor w_tensor = OwnedTensor::from_f32(w_vals, {N, K});
    std::vector<float> y_ref(static_cast<size_t>(N), 0.0f);
    cpu->gemm_f32(x_vals.data(), w_vals.data(), y_ref.data(), 1, N, K);

    // FP16 GEMV
    MatrixF16 w_f16 = convert_to_f16_matrix(w_tensor.view());
    std::vector<float> y_f16(static_cast<size_t>(N), 0.0f);
    cpu->gemv_f16(x_vals.data(), w_f16, y_f16.data());
    EXPECT_TRUE(cosine_similarity(y_f16, y_ref) > 0.99999);
    EXPECT_TRUE(max_abs_diff(y_f16, y_ref) < 2e-3f);

    // Group-wise INT8 (g=32 -> 1.125 B/param)
    QuantizedMatrixI8 w_i8 = quantize_matrix_i8(w_tensor.view(), 32);
    EXPECT_NEAR(w_i8.bytes_per_param(), 1.125, 1e-6);
    std::vector<float> y_i8(static_cast<size_t>(N), 0.0f);
    cpu->gemv_i8(x_vals.data(), w_i8, y_i8.data());
    EXPECT_TRUE(cosine_similarity(y_i8, y_ref) > 0.9995);

    // Group-wise INT4 (g=32 -> 0.625 B/param, 3.2x smaller than FP16)
    QuantizedMatrixI4 w_i4 = quantize_matrix_i4(w_tensor.view(), 32);
    EXPECT_NEAR(w_i4.bytes_per_param(), 0.625, 1e-6);
    std::vector<float> y_i4(static_cast<size_t>(N), 0.0f);
    cpu->gemv_i4(x_vals.data(), w_i4, y_i4.data());
    EXPECT_TRUE(cosine_similarity(y_i4, y_ref) > 0.985);

    // Exact dequantization equivalence against gemv_i4
    auto w_i4_deq = dequantize_matrix_i4(w_i4);
    std::vector<float> y_i4_ref(static_cast<size_t>(N), 0.0f);
    cpu->gemm_f32(x_vals.data(), w_i4_deq.data(), y_i4_ref.data(), 1, N, K);
    EXPECT_TRUE(max_abs_diff(y_i4, y_i4_ref) < 1e-4f);
}

INFERCORE_TEST(metal_msl_gpu_kernels_match_cpu_reference) {
    auto cpu = create_cpu_backend();
    auto metal = create_metal_backend();
    if (!metal) {
        std::cout << "  (Metal GPU unavailable on this host — skipping GPU shader check)\n";
        return;
    }
    const auto caps = metal->capabilities();
    std::cout << "  Metal GPU detected: " << caps.device_name
              << " (unified=" << (caps.unified_memory ? "yes" : "no") << ")\n";
    EXPECT_TRUE(caps.is_gpu);

    // 1. Metal RMSNorm vs CPU
    const int64_t rows = 16, dim = 1536;
    auto X = make_random_vec(static_cast<size_t>(rows * dim), 777);
    auto W = make_random_vec(static_cast<size_t>(dim), 888, 1.0f);
    std::vector<float> y_cpu(X.size()), y_gpu(X.size());
    cpu->rms_norm(X.data(), W.data(), y_cpu.data(), rows, dim, 1e-6f);
    metal->rms_norm(X.data(), W.data(), y_gpu.data(), rows, dim, 1e-6f);
    EXPECT_TRUE(max_abs_diff(y_cpu, y_gpu) < 1e-4f);

    // 2. Metal FlashAttention-2 (prefill + chunked + decode) vs Naive & CPU FlashAttention
    for (int mode = 0; mode < 3; ++mode) {
        const int64_t seq_q = (mode == 0) ? 48 : (mode == 1 ? 16 : 1);
        const int64_t seq_kv = (mode == 0) ? 48 : (mode == 1 ? 80 : 128);
        const int64_t offset = (mode == 0) ? 0 : (mode == 1 ? 64 : 127);
        const int64_t hq = 12, hkv = 2, d = 128;

        auto Q = make_random_vec(static_cast<size_t>(seq_q * hq * d), 900 + mode, 0.25f);
        auto K = make_random_vec(static_cast<size_t>(seq_kv * hkv * d), 910 + mode, 0.25f);
        auto V = make_random_vec(static_cast<size_t>(seq_kv * hkv * d), 920 + mode, 0.25f);
        std::vector<float> o_ref(Q.size()), o_gpu(Q.size());
        naive_attention_causal_ref(Q.data(), K.data(), V.data(), o_ref.data(),
                                   seq_q, seq_kv, hq, hkv, d, offset);
        metal->flash_attention_causal(Q.data(), K.data(), V.data(), o_gpu.data(),
                                      seq_q, seq_kv, hq, hkv, d, offset);
        EXPECT_TRUE(max_abs_diff(o_ref, o_gpu) < 1e-4f);
    }

    // 3. Metal FP16, INT8, INT4 GEMV vs CPU
    const int64_t N = 512, K = 1536;
    auto w_vals = make_random_vec(static_cast<size_t>(N * K), 1111, 0.08f);
    auto x_vals = make_random_vec(static_cast<size_t>(K), 2222, 0.8f);
    OwnedTensor w_tensor = OwnedTensor::from_f32(w_vals, {N, K});

    MatrixF16 w_f16 = convert_to_f16_matrix(w_tensor.view());
    QuantizedMatrixI8 w_i8 = quantize_matrix_i8(w_tensor.view(), 32);
    QuantizedMatrixI4 w_i4 = quantize_matrix_i4(w_tensor.view(), 32);

    std::vector<float> yc(static_cast<size_t>(N)), yg(static_cast<size_t>(N));

    cpu->gemv_f16(x_vals.data(), w_f16, yc.data());
    metal->gemv_f16(x_vals.data(), w_f16, yg.data());
    EXPECT_TRUE(max_abs_diff(yc, yg) < 1e-4f);

    cpu->gemv_i8(x_vals.data(), w_i8, yc.data());
    metal->gemv_i8(x_vals.data(), w_i8, yg.data());
    EXPECT_TRUE(max_abs_diff(yc, yg) < 1e-4f);

    cpu->gemv_i4(x_vals.data(), w_i4, yc.data());
    metal->gemv_i4(x_vals.data(), w_i4, yg.data());
    EXPECT_TRUE(max_abs_diff(yc, yg) < 1e-4f);
}

INFERCORE_TEST_MAIN()
