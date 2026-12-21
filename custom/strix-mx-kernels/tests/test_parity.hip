#include "strix_mx.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_CHECK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); exit(1); } } while(0)

static const float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float cpu_e8m0(uint8_t e) {
    if (e == 255) return NAN;
    uint32_t bits = (e == 0) ? 0x00400000u : (uint32_t(e) << 23);
    float f; memcpy(&f, &bits, 4); return f;
}

static float cpu_e4m3fn(uint8_t x) {
    int sign = (x & 0x80) ? -1 : 1;
    int exp  = (x >> 3) & 0xF;
    int mant = x & 0x7;
    if (exp == 0) return sign * ldexpf((float)mant, -9);
    if (exp == 15 && mant == 7) return NAN;
    return sign * ldexpf(1.0f + mant / 8.0f, exp - 7);
}

static float cpu_softcap_relu_sqr(float x, float s) {
    if (x <= 0.0f) return 0.0f;
    float y = tanhf(x / s) * s;
    return y * y;
}

static void check_err(const char* name, const std::vector<float>& ref, const std::vector<float>& got, float max_rel_tol) {
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    float max_abs = 0.0f;
    float max_ref_mag = 0.0f;
    int worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            printf("[FAIL] %-42s non-finite output at index %zu (got=%f ref=%f)\n", name, i, got[i], ref[i]);
            exit(1);
        }
        float d = fabsf(ref[i] - got[i]);
        if (d > max_abs) { max_abs = d; worst = (int)i; }
        max_ref_mag = fmaxf(max_ref_mag, fabsf(ref[i]));
        sum_sq_err += (double)d * d;
        sum_sq_ref += (double)ref[i] * ref[i];
    }
    double rel_l2 = sqrt(sum_sq_err / (sum_sq_ref + 1e-30));
    float max_abs_tol = fmaxf(1e-2f, max_rel_tol * 4.0f * max_ref_mag);
    bool ok = (rel_l2 <= max_rel_tol) && (max_abs <= max_abs_tol) && !std::isnan(rel_l2);
    printf("[%s] %-42s max_abs=%.3e  rel_l2=%.3e (ref[%d]=%.4f got=%.4f)\n",
           ok ? "PASS" : "FAIL", name, max_abs, rel_l2, worst, ref[worst], got[worst]);
    if (!ok) exit(1);
}

static void test_mxfp4_dense(int M, int N, int K, strix_mxfp4_layout_t layout, const char* label) {
    std::mt19937 rng(42 + M + N + (int)layout);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> hA_f32(M * K);
    std::vector<_Float16> hA_f16(M * K);
    for (int i = 0; i < M * K; ++i) {
        hA_f16[i] = (_Float16)dist(rng);
        hA_f32[i] = (float)hA_f16[i];
    }

    // Build GGUF 17-byte blocks so we test strix_mxfp4_from_gguf end-to-end too!
    int nbk = K / 32;
    std::vector<uint8_t> hGGUF((size_t)N * nbk * 17);
    std::vector<float> hW_ref((size_t)N * K);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nbk; ++kb) {
            uint8_t* blk = &hGGUF[((size_t)n * nbk + kb) * 17];
            uint8_t e = (uint8_t)(120 + (rng() % 11)); // 2^-7 .. 2^+3
            blk[0] = e;
            float sc = cpu_e8m0(e);
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = (uint8_t)(rng() & 15);
                uint8_t hi = (uint8_t)(rng() & 15);
                blk[1 + j] = (uint8_t)(lo | (hi << 4));
                hW_ref[(size_t)n * K + kb * 32 + j]      = kE2M1[lo] * sc;
                hW_ref[(size_t)n * K + kb * 32 + j + 16] = kE2M1[hi] * sc;
            }
        }
    }

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)hA_f32[m * K + k] * (double)hW_ref[(size_t)n * K + k];
            ref[m * N + n] = (float)s;
        }

    uint8_t *dGGUF, *dWq, *dWe;
    _Float16 *dA;
    float *dC;
    HIP_CHECK(hipMalloc(&dGGUF, hGGUF.size()));
    HIP_CHECK(hipMalloc(&dWq, (size_t)N * (K / 2)));
    HIP_CHECK(hipMalloc(&dWe, (size_t)N * nbk));
    HIP_CHECK(hipMalloc(&dA, hA_f16.size() * sizeof(_Float16)));
    HIP_CHECK(hipMalloc(&dC, (size_t)M * N * sizeof(float)));

    HIP_CHECK(hipMemcpy(dGGUF, hGGUF.data(), hGGUF.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA, hA_f16.data(), hA_f16.size() * sizeof(_Float16), hipMemcpyHostToDevice));

    HIP_CHECK(strix_mxfp4_from_gguf(dGGUF, dWq, dWe, N, K, layout, 0));
    HIP_CHECK(strix_mxfp4_gemm(dA, STRIX_DTYPE_F16, dWq, dWe, layout, dC, STRIX_DTYPE_F32, M, N, K, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(M * N);
    HIP_CHECK(hipMemcpy(got.data(), dC, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    check_err(label, ref, got, 1e-3f);

    HIP_CHECK(hipFree(dGGUF)); HIP_CHECK(hipFree(dWq)); HIP_CHECK(hipFree(dWe));
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dC));
}

static void test_mxfp4_moe(int n_tokens, int top_k, int num_experts, int N, int K,
                           bool a_broadcast, float softcap_s, const char* label)
{
    std::mt19937 rng(1337 + n_tokens + (softcap_s > 0 ? 99 : 0));
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    int total_pairs = n_tokens * top_k;
    int num_a_rows  = a_broadcast ? n_tokens : total_pairs;

    std::vector<float> hA(num_a_rows * K);
    for (auto& v : hA) v = dist(rng);

    std::vector<int32_t> hIds(total_pairs);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            hIds[t * top_k + k] = (int32_t)((t * 7 + k * 5 + (rng() % 3)) % num_experts);
        }
    }

    int nbk = K / 32;
    int64_t total_rows = (int64_t)num_experts * N;
    std::vector<uint8_t> hGGUF((size_t)total_rows * nbk * 17);
    std::vector<float> hW_ref((size_t)total_rows * K);
    for (int64_t r = 0; r < total_rows; ++r) {
        for (int kb = 0; kb < nbk; ++kb) {
            uint8_t* blk = &hGGUF[(r * nbk + kb) * 17];
            uint8_t e = (uint8_t)(122 + (rng() % 8));
            blk[0] = e;
            float sc = cpu_e8m0(e);
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = (uint8_t)(rng() & 15);
                uint8_t hi = (uint8_t)(rng() & 15);
                blk[1 + j] = (uint8_t)(lo | (hi << 4));
                hW_ref[r * K + kb * 32 + j]      = kE2M1[lo] * sc;
                hW_ref[r * K + kb * 32 + j + 16] = kE2M1[hi] * sc;
            }
        }
    }

    std::vector<float> ref(total_pairs * N, 0.0f);
    for (int p = 0; p < total_pairs; ++p) {
        int tok = p / top_k;
        int e   = hIds[p];
        int a_r = a_broadcast ? tok : p;
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                float av = hA[a_r * K + k];
                if (softcap_s > 0.0f) av = cpu_softcap_relu_sqr(av, softcap_s);
                s += (double)av * (double)hW_ref[((int64_t)e * N + n) * K + k];
            }
            ref[p * N + n] = (float)s;
        }
    }

    uint8_t *dGGUF, *dWq, *dWe;
    float *dA, *dC;
    int32_t *dIds, *dOff, *dSortA, *dSortC;
    HIP_CHECK(hipMalloc(&dGGUF, hGGUF.size()));
    HIP_CHECK(hipMalloc(&dWq, (size_t)total_rows * (K / 2)));
    HIP_CHECK(hipMalloc(&dWe, (size_t)total_rows * nbk));
    HIP_CHECK(hipMalloc(&dA, hA.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dC, (size_t)total_pairs * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&dIds, hIds.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&dOff, (num_experts + 1) * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&dSortA, total_pairs * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&dSortC, total_pairs * sizeof(int32_t)));

    HIP_CHECK(hipMemcpy(dGGUF, hGGUF.data(), hGGUF.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds.data(), hIds.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    HIP_CHECK(strix_mxfp4_from_gguf(dGGUF, dWq, dWe, total_rows, K, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, 0));
    HIP_CHECK(strix_moe_sort_tokens(dIds, n_tokens, top_k, top_k, num_experts, a_broadcast ? 1 : 0, dOff, dSortA, dSortC, 0));
    HIP_CHECK(strix_mxfp4_moe_gemm(dA, STRIX_DTYPE_F32, dWq, dWe, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
                                   dC, STRIX_DTYPE_F32, dOff, dSortA, dSortC, num_experts, total_pairs, N, K, softcap_s, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(total_pairs * N);
    HIP_CHECK(hipMemcpy(got.data(), dC, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    check_err(label, ref, got, 2e-3f);

    HIP_CHECK(hipFree(dGGUF)); HIP_CHECK(hipFree(dWq)); HIP_CHECK(hipFree(dWe));
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dC));
    HIP_CHECK(hipFree(dIds)); HIP_CHECK(hipFree(dOff)); HIP_CHECK(hipFree(dSortA)); HIP_CHECK(hipFree(dSortC));
}

static void test_q8_0(int M, int N, int K, const char* label) {
    std::mt19937 rng(777 + M);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<_Float16> hA(M * K);
    for (auto& v : hA) v = (_Float16)dist(rng);

    int nbk = K / 32;
    std::vector<uint8_t> hGGUF((size_t)N * nbk * 34);
    std::vector<float> hW_ref((size_t)N * K);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nbk; ++kb) {
            uint8_t* blk = &hGGUF[((size_t)n * nbk + kb) * 34];
            _Float16 d = (_Float16)(0.005f + 0.02f * (float)(rng() % 10) / 10.0f);
            memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) {
                int8_t q = (int8_t)((int)(rng() % 255) - 127);
                blk[2 + j] = (uint8_t)q;
                hW_ref[(size_t)n * K + kb * 32 + j] = (float)q * (float)d;
            }
        }
    }

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)(float)hA[m * K + k] * (double)hW_ref[(size_t)n * K + k];
            ref[m * N + n] = (float)s;
        }

    uint8_t* dGGUF; int8_t* dWq; uint16_t* dWd; _Float16* dA; float* dC;
    HIP_CHECK(hipMalloc(&dGGUF, hGGUF.size()));
    HIP_CHECK(hipMalloc(&dWq, (size_t)N * K));
    HIP_CHECK(hipMalloc(&dWd, (size_t)N * nbk * 2));
    HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
    HIP_CHECK(hipMalloc(&dC, (size_t)M * N * 4));
    HIP_CHECK(hipMemcpy(dGGUF, hGGUF.data(), hGGUF.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));

    HIP_CHECK(strix_q8_0_from_gguf(dGGUF, dWq, dWd, N, K, 0));
    HIP_CHECK(strix_q8_0_gemm(dA, STRIX_DTYPE_F16, dWq, dWd, dC, STRIX_DTYPE_F32, M, N, K, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(M * N);
    HIP_CHECK(hipMemcpy(got.data(), dC, got.size() * 4, hipMemcpyDeviceToHost));
    check_err(label, ref, got, 1.5e-3f);

    HIP_CHECK(hipFree(dGGUF)); HIP_CHECK(hipFree(dWq)); HIP_CHECK(hipFree(dWd));
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dC));
}

static void test_mxfp8(int M, int N, int K, const char* label) {
    std::mt19937 rng(999 + M);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<_Float16> hA(M * K);
    for (auto& v : hA) v = (_Float16)dist(rng);

    int nbk = K / 32;
    std::vector<uint8_t> hWq((size_t)N * K);
    std::vector<uint8_t> hWe((size_t)N * nbk);
    std::vector<float> hW_ref((size_t)N * K);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nbk; ++kb) {
            uint8_t e = (uint8_t)(120 + (rng() % 10));
            hWe[(size_t)n * nbk + kb] = e;
            float sc = cpu_e8m0(e);
            for (int j = 0; j < 32; ++j) {
                uint8_t q = (uint8_t)(rng() & 0xFF);
                if ((q & 0x7F) == 0x7F) q = 0x7E; // avoid NaN
                hWq[(size_t)n * K + kb * 32 + j] = q;
                hW_ref[(size_t)n * K + kb * 32 + j] = cpu_e4m3fn(q) * sc;
            }
        }
    }

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)(float)hA[m * K + k] * (double)hW_ref[(size_t)n * K + k];
            ref[m * N + n] = (float)s;
        }

    uint8_t *dWq, *dWe; _Float16 *dA; float *dC;
    HIP_CHECK(hipMalloc(&dWq, hWq.size()));
    HIP_CHECK(hipMalloc(&dWe, hWe.size()));
    HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
    HIP_CHECK(hipMalloc(&dC, (size_t)M * N * 4));
    HIP_CHECK(hipMemcpy(dWq, hWq.data(), hWq.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dWe, hWe.data(), hWe.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));

    HIP_CHECK(strix_mxfp8_gemm(dA, STRIX_DTYPE_F16, dWq, dWe, dC, STRIX_DTYPE_F32, M, N, K, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(M * N);
    HIP_CHECK(hipMemcpy(got.data(), dC, got.size() * 4, hipMemcpyDeviceToHost));
    check_err(label, ref, got, 1.5e-3f);

    HIP_CHECK(hipFree(dWq)); HIP_CHECK(hipFree(dWe));
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dC));
}

static void test_mxfp4_moe_ffn_relu2(int n_tokens, int top_k, int num_experts, int K, int N_up, float softcap_s, const char* label) {
    std::mt19937 rng(2026 + n_tokens);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    int total_pairs = n_tokens * top_k;

    std::vector<float> hX(n_tokens * K);
    for (auto& v : hX) v = dist(rng);

    std::vector<int32_t> hIds(total_pairs);
    for (int t = 0; t < n_tokens; ++t)
        for (int k = 0; k < top_k; ++k)
            hIds[t * top_k + k] = (int32_t)((t * 7 + k * 5 + (rng() % 3)) % num_experts);

    auto make_w = [&](int64_t rows, int cols, std::vector<uint8_t>& gguf, std::vector<float>& ref_w) {
        int nbk = cols / 32;
        gguf.resize((size_t)rows * nbk * 17);
        ref_w.resize((size_t)rows * cols);
        for (int64_t r = 0; r < rows; ++r) {
            for (int kb = 0; kb < nbk; ++kb) {
                uint8_t* blk = &gguf[(r * nbk + kb) * 17];
                uint8_t e = (uint8_t)(122 + (rng() % 5));
                blk[0] = e;
                float sc = cpu_e8m0(e);
                for (int j = 0; j < 16; ++j) {
                    uint8_t lo = (uint8_t)(rng() & 15), hi = (uint8_t)(rng() & 15);
                    blk[1 + j] = (uint8_t)(lo | (hi << 4));
                    ref_w[r * cols + kb * 32 + j]      = kE2M1[lo] * sc;
                    ref_w[r * cols + kb * 32 + j + 16] = kE2M1[hi] * sc;
                }
            }
        }
    };

    std::vector<uint8_t> hGGUF_up, hGGUF_dn;
    std::vector<float> hW_up, hW_dn;
    make_w((int64_t)num_experts * N_up, K, hGGUF_up, hW_up);
    make_w((int64_t)num_experts * K, N_up, hGGUF_dn, hW_dn);

    // CPU reference: Out[p, :] = softcap_relu_sqr(X[tok] * W_up[e]^T) * W_down[e]^T
    std::vector<float> ref(total_pairs * K, 0.0f);
    std::vector<float> h_mid(N_up);
    for (int p = 0; p < total_pairs; ++p) {
        int tok = p / top_k;
        int e = hIds[p];
        for (int n = 0; n < N_up; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)hX[tok * K + k] * (double)hW_up[((int64_t)e * N_up + n) * K + k];
            h_mid[n] = cpu_softcap_relu_sqr((float)s, softcap_s);
        }
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int n = 0; n < N_up; ++n) s += (double)h_mid[n] * (double)hW_dn[((int64_t)e * K + k) * N_up + n];
            ref[p * K + k] = (float)s;
        }
    }

    uint8_t *dGu, *dGd, *dWuq, *dWue, *dWdq, *dWde;
    float *dX, *dOut; _Float16 *dHws, *dXws;
    int32_t *dIds, *dOff, *dSA, *dSC;
    HIP_CHECK(hipMalloc(&dGu, hGGUF_up.size())); HIP_CHECK(hipMalloc(&dGd, hGGUF_dn.size()));
    HIP_CHECK(hipMalloc(&dWuq, (size_t)num_experts * N_up * (K / 2)));
    HIP_CHECK(hipMalloc(&dWue, (size_t)num_experts * N_up * (K / 32)));
    HIP_CHECK(hipMalloc(&dWdq, (size_t)num_experts * K * (N_up / 2)));
    HIP_CHECK(hipMalloc(&dWde, (size_t)num_experts * K * (N_up / 32)));
    HIP_CHECK(hipMalloc(&dX, hX.size() * 4));
    HIP_CHECK(hipMalloc(&dOut, (size_t)total_pairs * K * 4));
    HIP_CHECK(hipMalloc(&dHws, (size_t)total_pairs * N_up * 2));
    HIP_CHECK(hipMalloc(&dXws, (size_t)n_tokens * K * 2));
    HIP_CHECK(hipMalloc(&dIds, total_pairs * 4));
    HIP_CHECK(hipMalloc(&dOff, (num_experts + 1) * 4));
    HIP_CHECK(hipMalloc(&dSA, total_pairs * 4));
    HIP_CHECK(hipMalloc(&dSC, total_pairs * 4));

    HIP_CHECK(hipMemcpy(dGu, hGGUF_up.data(), hGGUF_up.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGd, hGGUF_dn.data(), hGGUF_dn.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds.data(), total_pairs * 4, hipMemcpyHostToDevice));

    HIP_CHECK(strix_mxfp4_from_gguf(dGu, dWuq, dWue, (int64_t)num_experts * N_up, K, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, 0));
    HIP_CHECK(strix_mxfp4_from_gguf(dGd, dWdq, dWde, (int64_t)num_experts * K, N_up, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, 0));
    HIP_CHECK(strix_moe_sort_tokens(dIds, n_tokens, top_k, top_k, num_experts, 1, dOff, dSA, dSC, 0));
    HIP_CHECK(strix_mxfp4_moe_ffn_relu2(
        dX, STRIX_DTYPE_F32, dWuq, dWue, dWdq, dWde, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
        dHws, dXws, dOut, STRIX_DTYPE_F32, dOff, dSA, dSC,
        num_experts, n_tokens, total_pairs, K, N_up, softcap_s, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(total_pairs * K);
    HIP_CHECK(hipMemcpy(got.data(), dOut, got.size() * 4, hipMemcpyDeviceToHost));
    check_err(label, ref, got, 3e-3f);

    HIP_CHECK(hipFree(dGu)); HIP_CHECK(hipFree(dGd)); HIP_CHECK(hipFree(dWuq)); HIP_CHECK(hipFree(dWue));
    HIP_CHECK(hipFree(dWdq)); HIP_CHECK(hipFree(dWde)); HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dOut));
    HIP_CHECK(hipFree(dHws)); HIP_CHECK(hipFree(dXws)); HIP_CHECK(hipFree(dIds)); HIP_CHECK(hipFree(dOff));
    HIP_CHECK(hipFree(dSA)); HIP_CHECK(hipFree(dSC));
}

static void test_mxfp4_moe_ffn_relu2_v5(int n_tokens, int top_k, int num_experts, int K, int N_up, float softcap_s, const char* label) {
    std::mt19937 rng(4042 + n_tokens);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> wdist(0.1f, 0.8f);
    int total_pairs = n_tokens * top_k;

    std::vector<float> hX(n_tokens * K);
    for (auto& v : hX) v = dist(rng);

    // Skewed routing so some experts get <=32 (BM=32), some 33..64, and hot experts >64 (multi-stripe LPT!)
    std::vector<int32_t> hIds(total_pairs);
    std::vector<float> hRW(total_pairs);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int e = (k == 0) ? (t % 2) : (2 + (int)((t * 7 + k * 5 + (rng() % 3)) % (num_experts - 2)));
            hIds[t * top_k + k] = e;
            hRW[t * top_k + k]  = wdist(rng);
        }
    }

    auto make_w = [&](int64_t rows, int cols, std::vector<uint8_t>& gguf, std::vector<float>& ref_w) {
        int nbk = cols / 32;
        gguf.resize((size_t)rows * nbk * 17);
        ref_w.resize((size_t)rows * cols);
        for (int64_t r = 0; r < rows; ++r) {
            for (int kb = 0; kb < nbk; ++kb) {
                uint8_t* blk = &gguf[(r * nbk + kb) * 17];
                uint8_t e = (uint8_t)(122 + (rng() % 5));
                blk[0] = e;
                float sc = cpu_e8m0(e);
                for (int j = 0; j < 16; ++j) {
                    uint8_t lo = (uint8_t)(rng() & 15), hi = (uint8_t)(rng() & 15);
                    blk[1 + j] = (uint8_t)(lo | (hi << 4));
                    ref_w[r * cols + kb * 32 + j]      = kE2M1[lo] * sc;
                    ref_w[r * cols + kb * 32 + j + 16] = kE2M1[hi] * sc;
                }
            }
        }
    };

    std::vector<uint8_t> hGGUF_up, hGGUF_dn;
    std::vector<float> hW_up, hW_dn;
    make_w((int64_t)num_experts * N_up, K, hGGUF_up, hW_up);
    make_w((int64_t)num_experts * K, N_up, hGGUF_dn, hW_dn);

    std::vector<float> ref(n_tokens * K, 0.0f);
    std::vector<float> h_mid(N_up);
    for (int p = 0; p < total_pairs; ++p) {
        int tok = p / top_k;
        int e   = hIds[p];
        float rw = hRW[p];
        for (int n = 0; n < N_up; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)hX[tok * K + k] * (double)hW_up[((int64_t)e * N_up + n) * K + k];
            h_mid[n] = cpu_softcap_relu_sqr((float)s, softcap_s);
        }
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int n = 0; n < N_up; ++n) s += (double)h_mid[n] * (double)hW_dn[((int64_t)e * K + k) * N_up + n];
            ref[tok * K + k] += (float)s * rw;
        }
    }

    uint8_t *dGu, *dGd, *dWuq, *dWue, *dWdq, *dWde, *dTileWs;
    float *dX, *dRW, *dOut; _Float16 *dHws, *dXws;
    int32_t *dIds, *dOff, *dSA, *dSC;
    size_t tile_ws_bytes = 16 + (size_t)(2 * num_experts + total_pairs / 64 + 16) * 8;
    HIP_CHECK(hipMalloc(&dGu, hGGUF_up.size())); HIP_CHECK(hipMalloc(&dGd, hGGUF_dn.size()));
    HIP_CHECK(hipMalloc(&dWuq, (size_t)num_experts * N_up * (K / 2)));
    HIP_CHECK(hipMalloc(&dWue, (size_t)num_experts * N_up * (K / 32)));
    HIP_CHECK(hipMalloc(&dWdq, (size_t)num_experts * K * (N_up / 2)));
    HIP_CHECK(hipMalloc(&dWde, (size_t)num_experts * K * (N_up / 32)));
    HIP_CHECK(hipMalloc(&dX, hX.size() * 4));
    HIP_CHECK(hipMalloc(&dRW, hRW.size() * 4));
    HIP_CHECK(hipMalloc(&dOut, (size_t)n_tokens * K * 4));
    HIP_CHECK(hipMalloc(&dHws, (size_t)total_pairs * N_up * 2));
    HIP_CHECK(hipMalloc(&dXws, (size_t)n_tokens * K * 2));
    HIP_CHECK(hipMalloc(&dTileWs, tile_ws_bytes));
    HIP_CHECK(hipMalloc(&dIds, total_pairs * 4));
    HIP_CHECK(hipMalloc(&dOff, (num_experts + 1) * 4));
    HIP_CHECK(hipMalloc(&dSA, total_pairs * 4));
    HIP_CHECK(hipMalloc(&dSC, total_pairs * 4));

    HIP_CHECK(hipMemcpy(dGu, hGGUF_up.data(), hGGUF_up.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGd, hGGUF_dn.data(), hGGUF_dn.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dRW, hRW.data(), hRW.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds.data(), total_pairs * 4, hipMemcpyHostToDevice));

    HIP_CHECK(strix_mxfp4_from_gguf(dGu, dWuq, dWue, (int64_t)num_experts * N_up, K, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, 0));
    HIP_CHECK(strix_mxfp4_from_gguf(dGd, dWdq, dWde, (int64_t)num_experts * K, N_up, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, 0));
    HIP_CHECK(strix_moe_sort_tokens(dIds, n_tokens, top_k, top_k, num_experts, 1, dOff, dSA, dSC, 0));
    HIP_CHECK(strix_mxfp4_moe_ffn_relu2_v5(
        dX, STRIX_DTYPE_F32, dWuq, dWue, dWdq, dWde, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
        dHws, dXws, dTileWs, dRW, top_k, dOut, STRIX_DTYPE_F32, dOff, dSA, dSC,
        num_experts, n_tokens, total_pairs, K, N_up, softcap_s, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(n_tokens * K);
    HIP_CHECK(hipMemcpy(got.data(), dOut, got.size() * 4, hipMemcpyDeviceToHost));
    check_err(label, ref, got, 3e-3f);

    HIP_CHECK(hipFree(dGu)); HIP_CHECK(hipFree(dGd)); HIP_CHECK(hipFree(dWuq)); HIP_CHECK(hipFree(dWue));
    HIP_CHECK(hipFree(dWdq)); HIP_CHECK(hipFree(dWde)); HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dRW));
    HIP_CHECK(hipFree(dOut)); HIP_CHECK(hipFree(dHws)); HIP_CHECK(hipFree(dXws)); HIP_CHECK(hipFree(dTileWs));
    HIP_CHECK(hipFree(dIds)); HIP_CHECK(hipFree(dOff)); HIP_CHECK(hipFree(dSA)); HIP_CHECK(hipFree(dSC));
}

static void test_q8_0_preshuf(int M, int N, int K, const char* label) {
    std::mt19937 rng(707 + M * 13);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> qdist(-127, 127);
    int nbk = K / 32;

    std::vector<float> hA(M * K);
    for (auto& v : hA) v = fdist(rng);

    std::vector<uint8_t> hGGUF((size_t)N * nbk * 34);
    std::vector<float> hW(N * K);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nbk; ++kb) {
            uint8_t* blk = &hGGUF[((size_t)n * nbk + kb) * 34];
            _Float16 d = (_Float16)(0.01f * (1 + (rng() % 15)));
            uint16_t raw_d; __builtin_memcpy(&raw_d, &d, 2);
            blk[0] = (uint8_t)(raw_d & 0xFF);
            blk[1] = (uint8_t)(raw_d >> 8);
            for (int j = 0; j < 32; ++j) {
                int8_t q = (int8_t)qdist(rng);
                blk[2 + j] = (uint8_t)q;
                hW[n * K + kb * 32 + j] = (float)q * (float)d;
            }
        }
    }

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)hA[m * K + k] * (double)hW[n * K + k];
            ref[m * N + n] = (float)s;
        }

    uint8_t *dG; int8_t *dWq; uint16_t *dWd; float *dA, *dC;
    HIP_CHECK(hipMalloc(&dG, hGGUF.size()));
    HIP_CHECK(hipMalloc(&dWq, (size_t)N * K));
    HIP_CHECK(hipMalloc(&dWd, (size_t)N * nbk * 2));
    HIP_CHECK(hipMalloc(&dA, hA.size() * 4));
    HIP_CHECK(hipMalloc(&dC, (size_t)M * N * 4));
    HIP_CHECK(hipMemcpy(dG, hGGUF.data(), hGGUF.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 4, hipMemcpyHostToDevice));

    HIP_CHECK(strix_q8_0_from_gguf_preshuf(dG, dWq, dWd, N, K, 0));
    HIP_CHECK(strix_q8_0_gemm_preshuf(dA, STRIX_DTYPE_F32, dWq, dWd, dC, STRIX_DTYPE_F32, M, N, K, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(M * N);
    HIP_CHECK(hipMemcpy(got.data(), dC, got.size() * 4, hipMemcpyDeviceToHost));
    check_err(label, ref, got, 2e-3f);

    HIP_CHECK(hipFree(dG)); HIP_CHECK(hipFree(dWq)); HIP_CHECK(hipFree(dWd));
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dC));
}

static void test_q8_0_ffn_relu2_preshuf(int M, int K, int N_up, float softcap_s, const char* label) {
    std::mt19937 rng(909 + M * 17);
    std::uniform_real_distribution<float> fdist(-0.25f, 0.25f);
    std::uniform_int_distribution<int> qdist(-127, 127);

    auto make_q8 = [&](int rows, int cols, std::vector<uint8_t>& gguf, std::vector<float>& wf) {
        int nbk = cols / 32;
        gguf.resize((size_t)rows * nbk * 34);
        wf.resize((size_t)rows * cols);
        for (int r = 0; r < rows; ++r) {
            for (int kb = 0; kb < nbk; ++kb) {
                uint8_t* blk = &gguf[((size_t)r * nbk + kb) * 34];
                _Float16 d = (_Float16)(0.008f * (1 + (rng() % 12)));
                uint16_t raw_d; __builtin_memcpy(&raw_d, &d, 2);
                blk[0] = (uint8_t)(raw_d & 0xFF);
                blk[1] = (uint8_t)(raw_d >> 8);
                for (int j = 0; j < 32; ++j) {
                    int8_t q = (int8_t)qdist(rng);
                    blk[2 + j] = (uint8_t)q;
                    wf[(size_t)r * cols + kb * 32 + j] = (float)q * (float)d;
                }
            }
        }
    };

    std::vector<float> hA(M * K);
    for (auto& v : hA) v = fdist(rng);
    std::vector<uint8_t> gUp, gDn;
    std::vector<float> wUp, wDn;
    make_q8(N_up, K, gUp, wUp);
    make_q8(K, N_up, gDn, wDn);

    std::vector<float> ref(M * K, 0.0f), mid(N_up);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N_up; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)hA[m * K + k] * (double)wUp[n * K + k];
            mid[n] = cpu_softcap_relu_sqr((float)s, softcap_s);
        }
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int n = 0; n < N_up; ++n) s += (double)mid[n] * (double)wDn[k * N_up + n];
            ref[m * K + k] = (float)s;
        }
    }

    uint8_t *dGu, *dGd; int8_t *dWuq, *dWdq; uint16_t *dWud, *dWdd;
    float *dA, *dOut; _Float16 *dH;
    HIP_CHECK(hipMalloc(&dGu, gUp.size())); HIP_CHECK(hipMalloc(&dGd, gDn.size()));
    HIP_CHECK(hipMalloc(&dWuq, (size_t)N_up * K)); HIP_CHECK(hipMalloc(&dWud, (size_t)N_up * (K / 32) * 2));
    HIP_CHECK(hipMalloc(&dWdq, (size_t)K * N_up)); HIP_CHECK(hipMalloc(&dWdd, (size_t)K * (N_up / 32) * 2));
    HIP_CHECK(hipMalloc(&dA, hA.size() * 4)); HIP_CHECK(hipMalloc(&dOut, (size_t)M * K * 4));
    HIP_CHECK(hipMalloc(&dH, (size_t)M * N_up * 2));
    HIP_CHECK(hipMemcpy(dGu, gUp.data(), gUp.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGd, gDn.data(), gDn.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 4, hipMemcpyHostToDevice));

    HIP_CHECK(strix_q8_0_from_gguf_preshuf(dGu, dWuq, dWud, N_up, K, 0));
    HIP_CHECK(strix_q8_0_from_gguf_preshuf(dGd, dWdq, dWdd, K, N_up, 0));
    HIP_CHECK(strix_q8_0_ffn_relu2_preshuf(dA, STRIX_DTYPE_F32, dWuq, dWud, dWdq, dWdd, dH, dOut, STRIX_DTYPE_F32, M, K, N_up, K, softcap_s, 0));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(M * K);
    HIP_CHECK(hipMemcpy(got.data(), dOut, got.size() * 4, hipMemcpyDeviceToHost));
    check_err(label, ref, got, 3e-3f);

    HIP_CHECK(hipFree(dGu)); HIP_CHECK(hipFree(dGd)); HIP_CHECK(hipFree(dWuq)); HIP_CHECK(hipFree(dWud));
    HIP_CHECK(hipFree(dWdq)); HIP_CHECK(hipFree(dWdd)); HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dOut)); HIP_CHECK(hipFree(dH));
}

int main() {
    printf("=== strix-mx-kernels parity suite (gfx1151) ===\n");
    test_mxfp4_dense(1,   256, 512, STRIX_MXFP4_LAYOUT_OCP_LINEAR,      "MXFP4 GEMV M=1 OCP_LINEAR");
    test_mxfp4_dense(4,   256, 512, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, "MXFP4 GEMV M=4 PRESHUFFLED");
    test_mxfp4_dense(37,  256, 512, STRIX_MXFP4_LAYOUT_OCP_LINEAR,      "MXFP4 WMMA M=37 OCP_LINEAR");
    test_mxfp4_dense(37,  256, 512, STRIX_MXFP4_LAYOUT_GGUF_SPLIT16,    "MXFP4 WMMA M=37 GGUF_SPLIT16");
    test_mxfp4_dense(141, 384, 512, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, "MXFP4 WMMA M=141 PRESHUFFLED");

    test_mxfp4_moe(2,   4, 16, 256, 256, true,  0.0f,  "MXFP4 MoE decode (2 tok, up)");
    test_mxfp4_moe(2,   4, 16, 256, 256, false, 16.0f, "MXFP4 MoE decode (2 tok, down+softcap)");
    test_mxfp4_moe(96,  4, 16, 256, 256, true,  0.0f,  "MXFP4 MoE prefill (96 tok, up)");
    test_mxfp4_moe(150, 4, 12, 256, 256, false, 16.0f, "MXFP4 MoE prefill (150 tok, down+softcap)");
    test_mxfp4_moe_ffn_relu2(2,   4, 16, 256, 384, 16.0f, "MXFP4 MoE FUSED FFN decode (2 tok)");
    test_mxfp4_moe_ffn_relu2(120, 4, 12, 256, 384, 16.0f, "MXFP4 MoE FUSED FFN prefill (120 tok)");
    test_mxfp4_moe_ffn_relu2_v5(2,   4, 16, 256, 384, 16.0f, "MXFP4 MoE v5 FUSED+REDUCE decode (2 tok)");
    test_mxfp4_moe_ffn_relu2_v5(180, 4, 16, 256, 384, 16.0f, "MXFP4 MoE v5 FUSED+REDUCE skewed (180 tok)");

    test_q8_0(1,   256, 512, "Q8_0 GEMV M=1");
    test_q8_0(4,   256, 512, "Q8_0 GEMV M=4");
    test_q8_0(141, 384, 512, "Q8_0 WMMA M=141");
    test_q8_0_preshuf(1,   256, 512, "Q8_0 PRESHUF GEMV M=1");
    test_q8_0_preshuf(4,   256, 512, "Q8_0 PRESHUF GEMV M=4");
    test_q8_0_preshuf(141, 384, 512, "Q8_0 PRESHUF WMMA M=141");
    test_q8_0_ffn_relu2_preshuf(2,   256, 384, 16.0f, "Q8_0 PRESHUF FFN decode M=2");
    test_q8_0_ffn_relu2_preshuf(141, 256, 384, 16.0f, "Q8_0 PRESHUF FFN prefill M=141");

    test_mxfp8(1,   256, 512, "MXFP8 GEMV M=1");
    test_mxfp8(141, 384, 512, "MXFP8 WMMA M=141");

    // Regression tests from REVIEW.md: M > 8 with non-64-aligned K (K=32, M=17) across all 4 GEMM dispatchers
    test_mxfp4_dense(17, 64, 32, STRIX_MXFP4_LAYOUT_OCP_LINEAR,      "MXFP4 GEMV tiled M=17 K=32 OCP");
    test_mxfp4_dense(17, 64, 32, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, "MXFP4 GEMV tiled M=17 K=32 PRESHUF");
    test_q8_0(17, 64, 32, "Q8_0 GEMV tiled M=17 K=32");
    test_q8_0_preshuf(17, 64, 32, "Q8_0 PRESHUF GEMV tiled M=17 K=32");
    test_mxfp8(17, 64, 32, "MXFP8 GEMV tiled M=17 K=32");

    // C ABI validation + OCP E8M0(255)=NaN checks
    {
        auto expect_invalid = [](const char* desc, hipError_t e) {
            if (e != hipErrorInvalidValue) {
                printf("[FAIL] ABI check %-32s expected hipErrorInvalidValue, got %d (%s)\n",
                       desc, (int)e, hipGetErrorString(e));
                exit(1);
            }
            printf("[PASS] ABI check %-42s rejected cleanly\n", desc);
        };
        uint8_t dummy_u8[64] = {};
        int8_t  dummy_i8[64] = {};
        uint16_t dummy_u16[64] = {};
        int32_t dummy_i32[64] = {};
        float   dummy_f32[64] = {};
        expect_invalid("mxfp4_from_gguf preshuf num_rows=17",
            strix_mxfp4_from_gguf(dummy_u8, dummy_u8, dummy_u8, 17, 64, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, 0));
        expect_invalid("mxfp4_from_gguf bad enum=99",
            strix_mxfp4_from_gguf(dummy_u8, dummy_u8, dummy_u8, 16, 64, (strix_mxfp4_layout_t)99, 0));
        expect_invalid("mxfp4_gemm K=0",
            strix_mxfp4_gemm(dummy_f32, STRIX_DTYPE_F32, dummy_u8, dummy_u8, STRIX_MXFP4_LAYOUT_OCP_LINEAR, dummy_f32, STRIX_DTYPE_F32, 16, 64, 0, 0));
        expect_invalid("mxfp8_gemm K=0",
            strix_mxfp8_gemm(dummy_f32, STRIX_DTYPE_F32, dummy_u8, dummy_u8, dummy_f32, STRIX_DTYPE_F32, 16, 64, 0, 0));
        expect_invalid("q8_0_gemm K=0",
            strix_q8_0_gemm(dummy_f32, STRIX_DTYPE_F32, dummy_i8, dummy_u16, dummy_f32, STRIX_DTYPE_F32, 16, 64, 0, 0));
        expect_invalid("q8_0_gemm_preshuf K=0",
            strix_q8_0_gemm_preshuf(dummy_f32, STRIX_DTYPE_F32, dummy_i8, dummy_u16, dummy_f32, STRIX_DTYPE_F32, 16, 64, 0, 0));
        expect_invalid("moe_sort_tokens num_experts=1025",
            strix_moe_sort_tokens(dummy_i32, 4, 2, 2, 1025, 1, dummy_i32, dummy_i32, dummy_i32, 0));
        expect_invalid("indexer_topk top_k > n_kv",
            strix_lightning_indexer_topk(dummy_f32, dummy_u16, dummy_f32, nullptr, dummy_u16, nullptr, 0, dummy_i32, 4, 1024, 2048, 0, nullptr, 128, 512, 128, 4, 0, 0));

        // Verify e8m0_to_fp32(255) decodes to NaN on GPU via a 1x1x32 MXFP4 GEMV with scale e=255
        float *dA_nan, *dC_nan;
        uint8_t *dWq_nan, *dWe_nan;
        std::vector<float> hA_nan(32, 1.0f);
        std::vector<uint8_t> hWq_nan(16, 0x22u); // non-zero E2M1 nibbles
        uint8_t hWe_nan = 255u;
        HIP_CHECK(hipMalloc(&dA_nan, 32 * sizeof(float)));
        HIP_CHECK(hipMalloc(&dC_nan, sizeof(float)));
        HIP_CHECK(hipMalloc(&dWq_nan, 16));
        HIP_CHECK(hipMalloc(&dWe_nan, 1));
        HIP_CHECK(hipMemcpy(dA_nan, hA_nan.data(), 32 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dWq_nan, hWq_nan.data(), 16, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dWe_nan, &hWe_nan, 1, hipMemcpyHostToDevice));
        HIP_CHECK(strix_mxfp4_gemm(dA_nan, STRIX_DTYPE_F32, dWq_nan, dWe_nan, STRIX_MXFP4_LAYOUT_OCP_LINEAR, dC_nan, STRIX_DTYPE_F32, 1, 1, 32, 0));
        HIP_CHECK(hipDeviceSynchronize());
        float got_nan = 0.0f;
        HIP_CHECK(hipMemcpy(&got_nan, dC_nan, sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(dA_nan)); HIP_CHECK(hipFree(dC_nan)); HIP_CHECK(hipFree(dWq_nan)); HIP_CHECK(hipFree(dWe_nan));
        if (!std::isnan(got_nan)) {
            printf("[FAIL] OCP UE8M0(255) NaN check: expected NaN, got %f\n", got_nan);
            exit(1);
        }
        printf("[PASS] OCP UE8M0(255) NaN check                 decoded to NaN on GPU\n");
    }

    printf("ALL PARITY TESTS PASSED!\n");
    return 0;
}
