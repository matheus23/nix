#include "strix_mx.h"
#include "common.cuh"
#include <cmath>
#include <cstring>

namespace strix_nano {

using strix::half16_t;
using strix::half2_t;
using strix::float8_t;

// ----------------------------------------------------------------------------
// Pure IEEE-754 BF16 <-> FP32 helpers (deterministic, no header quirks)
// ----------------------------------------------------------------------------
static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // preserve qNaN
    uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + round_bias) >> 16);
}

static __device__ __forceinline__ float4 load_bf16x4(const uint16_t* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)),
        bf16_bits_to_f32((uint16_t)(raw.x >> 16)),
        bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)),
        bf16_bits_to_f32((uint16_t)(raw.y >> 16)));
}

static __device__ __forceinline__ void store_bf16x4(uint16_t* p, float4 v) {
    uint2 raw;
    raw.x = (uint32_t)f32_to_bf16_bits(v.x) | ((uint32_t)f32_to_bf16_bits(v.y) << 16);
    raw.y = (uint32_t)f32_to_bf16_bits(v.z) | ((uint32_t)f32_to_bf16_bits(v.w) << 16);
    *reinterpret_cast<uint2*>(p) = raw;
}

static __device__ __forceinline__ void store_f16x4(uint16_t* p, float4 v) {
    __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 raw;
    __builtin_memcpy(&raw.x, &h0, 4);
    __builtin_memcpy(&raw.y, &h1, 4);
    *reinterpret_cast<uint2*>(p) = raw;
}

static __device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

// ============================================================================
// 1. Token embedding / F32 embedding -> 3-stream HC tensor [n, 3, dim]
//    and plain Q8_0 row gather [n, dim]
// ============================================================================

template <bool OUT_BF16>
__global__ void k_embed_q8_hc3(
    const int8_t*   __restrict__ embd_q,   // [vocab, dim] linear split Q8_0
    const uint16_t* __restrict__ embd_d,   // [vocab, dim/32] fp16
    const int32_t*  __restrict__ ids,      // [n_tokens]
    void*           __restrict__ out_h,    // [n_tokens, 3, dim] F32 or BF16
    int n_tokens,
    int dim)
{
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    const int dim4 = dim >> 2;
    if (i4 >= dim4 || it >= n_tokens) return;

    const int64_t tok = ids[it];
    const int kb = i4 >> 3;
    const int n_blocks = dim >> 5;
    const float d = __half2float(__ushort_as_half(embd_d[tok * n_blocks + kb]));
    const int8_t* qp = embd_q + tok * dim + (i4 << 2);
    const float4 v = make_float4(qp[0] * d, qp[1] * d, qp[2] * d, qp[3] * d);

    if constexpr (OUT_BF16) {
        uint16_t* dst = (uint16_t*)out_h + ((int64_t)it * 3 * dim) + (i4 << 2);
        store_bf16x4(dst,           v);
        store_bf16x4(dst + dim,     v);
        store_bf16x4(dst + 2 * dim, v);
    } else {
        float4* dst = (float4*)out_h + ((int64_t)it * 3 * dim4) + i4;
        dst[0]        = v;
        dst[dim4]     = v;
        dst[2 * dim4] = v;
    }
}

template <bool OUT_BF16>
__global__ void k_embed_f32_hc3(
    const float* __restrict__ embd_f32, // [n_tokens, dim]
    void*        __restrict__ out_h,    // [n_tokens, 3, dim]
    int n_tokens,
    int dim)
{
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    const int dim4 = dim >> 2;
    if (i4 >= dim4 || it >= n_tokens) return;

    const float4 v = reinterpret_cast<const float4*>(embd_f32)[(int64_t)it * dim4 + i4];
    if constexpr (OUT_BF16) {
        uint16_t* dst = (uint16_t*)out_h + ((int64_t)it * 3 * dim) + (i4 << 2);
        store_bf16x4(dst,           v);
        store_bf16x4(dst + dim,     v);
        store_bf16x4(dst + 2 * dim, v);
    } else {
        float4* dst = (float4*)out_h + ((int64_t)it * 3 * dim4) + i4;
        dst[0]        = v;
        dst[dim4]     = v;
        dst[2 * dim4] = v;
    }
}

__global__ void k_q8_0_get_rows(
    const int8_t*   __restrict__ embd_q,
    const uint16_t* __restrict__ embd_d,
    const int32_t*  __restrict__ ids,
    float*          __restrict__ out_f32,
    int n_tokens,
    int dim)
{
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    const int dim4 = dim >> 2;
    if (i4 >= dim4 || it >= n_tokens) return;

    const int64_t tok = ids[it];
    const int kb = i4 >> 3;
    const int n_blocks = dim >> 5;
    const float d = __half2float(__ushort_as_half(embd_d[tok * n_blocks + kb]));
    const int8_t* qp = embd_q + tok * dim + (i4 << 2);
    reinterpret_cast<float4*>(out_f32)[(int64_t)it * dim4 + i4] =
        make_float4(qp[0] * d, qp[1] * d, qp[2] * d, qp[3] * d);
}

// ============================================================================
// 2. Fused HC3-read (optional) + RMSNorm + scale by norm_w
// ============================================================================

template <int MAX_ITERS, bool HAS_HC, bool IN_BF16, bool WRITE_F32, bool WRITE_F16>
__global__ __launch_bounds__(256) void k_hc_pre_rms_norm(
    const void*  __restrict__ x,       // [n, 3, dim] if HAS_HC else [n, dim]
    const float* __restrict__ hc_rw,   // [3] if HAS_HC else nullptr
    const float* __restrict__ norm_w,  // [dim]
    float*       __restrict__ out_f32, // [n, dim] or nullptr
    uint16_t*    __restrict__ out_f16, // [n, dim] or nullptr
    int dim,
    float eps)
{
    const int it   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int dim4 = dim >> 2;

    float w0 = 1.0f, w1 = 0.0f, w2 = 0.0f;
    if constexpr (HAS_HC) {
        w0 = hc_rw[0];
        w1 = hc_rw[1];
        w2 = hc_rw[2];
    }

    float4 vals[MAX_ITERS];
    float ss = 0.0f;

    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            float4 y;
            if constexpr (HAS_HC) {
                if constexpr (IN_BF16) {
                    const uint16_t* xb = (const uint16_t*)x + ((int64_t)it * 3 * dim) + (i4 << 2);
                    const float4 v0 = load_bf16x4(xb);
                    const float4 v1 = load_bf16x4(xb + dim);
                    const float4 v2 = load_bf16x4(xb + 2 * dim);
                    y = make_float4(
                        v0.x * w0 + v1.x * w1 + v2.x * w2,
                        v0.y * w0 + v1.y * w1 + v2.y * w2,
                        v0.z * w0 + v1.z * w1 + v2.z * w2,
                        v0.w * w0 + v1.w * w1 + v2.w * w2);
                } else {
                    const float4* x4 = (const float4*)x + ((int64_t)it * 3 * dim4) + i4;
                    const float4 v0 = x4[0];
                    const float4 v1 = x4[dim4];
                    const float4 v2 = x4[2 * dim4];
                    y = make_float4(
                        v0.x * w0 + v1.x * w1 + v2.x * w2,
                        v0.y * w0 + v1.y * w1 + v2.y * w2,
                        v0.z * w0 + v1.z * w1 + v2.z * w2,
                        v0.w * w0 + v1.w * w1 + v2.w * w2);
                }
            } else {
                y = reinterpret_cast<const float4*>(x)[(int64_t)it * dim4 + i4];
            }
            vals[k] = y;
            ss = fmaf(y.x, y.x, ss);
            ss = fmaf(y.y, y.y, ss);
            ss = fmaf(y.z, y.z, ss);
            ss = fmaf(y.w, y.w, ss);
        }
    }

    ss += __shfl_xor(ss, 16, 32);
    ss += __shfl_xor(ss,  8, 32);
    ss += __shfl_xor(ss,  4, 32);
    ss += __shfl_xor(ss,  2, 32);
    ss += __shfl_xor(ss,  1, 32);

    __shared__ float smem[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) smem[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4*       d4  = WRITE_F32 ? (reinterpret_cast<float4*>(out_f32) + (int64_t)it * dim4) : nullptr;
    uint16_t*     dh  = WRITE_F16 ? (out_f16 + (int64_t)it * dim) : nullptr;

    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            const float4 nw  = nw4[i4];
            const float4 y   = vals[k];
            const float4 out = make_float4(
                y.x * inv_rms * nw.x,
                y.y * inv_rms * nw.y,
                y.z * inv_rms * nw.z,
                y.w * inv_rms * nw.w);
            if constexpr (WRITE_F32) d4[i4] = out;
            if constexpr (WRITE_F16) store_f16x4(dh + (i4 << 2), out);
        }
    }
}

// ============================================================================
// 3. HC3 post-update with optional fused second delta (upd + upd2):
//    u = upd + (HAS_UPD2 ? upd2 : 0)
//    dst[t, s, d] = u[t, d] * ww[s] + sum_{j=0..2} res[t, j, d] * mw[s + 3*j]
//    No __restrict__ on res/dst so in-place dst == res is strictly legal C++!
// ============================================================================

template <bool IS_BF16, bool HAS_UPD2>
__global__ void k_hc_post(
    const float* __restrict__ upd,  // [n, dim] F32
    const float* __restrict__ upd2, // [n, dim] F32 or nullptr
    const void*               res,  // [n, 3, dim] F32 or BF16 (may alias dst)
    const float* __restrict__ ww,   // [3]
    const float* __restrict__ mw,   // [3, 3] column-major: mw[idst + 3*isrc]
    void*                     dst,  // [n, 3, dim] F32 or BF16
    int n_tokens,
    int dim)
{
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    const int dim4 = dim >> 2;
    if (i4 >= dim4 || it >= n_tokens) return;

    const float p0 = ww[0], p1 = ww[1], p2 = ww[2];
    const float c00 = mw[0], c01 = mw[3], c02 = mw[6];
    const float c10 = mw[1], c11 = mw[4], c12 = mw[7];
    const float c20 = mw[2], c21 = mw[5], c22 = mw[8];

    float4 xv = reinterpret_cast<const float4*>(upd)[(int64_t)it * dim4 + i4];
    if constexpr (HAS_UPD2) {
        const float4 x2 = reinterpret_cast<const float4*>(upd2)[(int64_t)it * dim4 + i4];
        xv.x += x2.x; xv.y += x2.y; xv.z += x2.z; xv.w += x2.w;
    }

    float4 r0, r1, r2;
    if constexpr (IS_BF16) {
        const uint16_t* rb = (const uint16_t*)res + ((int64_t)it * 3 * dim) + (i4 << 2);
        r0 = load_bf16x4(rb);
        r1 = load_bf16x4(rb + dim);
        r2 = load_bf16x4(rb + 2 * dim);
    } else {
        const float4* r4 = (const float4*)res + ((int64_t)it * 3 * dim4) + i4;
        r0 = r4[0];
        r1 = r4[dim4];
        r2 = r4[2 * dim4];
    }

    const float4 d0 = make_float4(
        xv.x * p0 + r0.x * c00 + r1.x * c01 + r2.x * c02,
        xv.y * p0 + r0.y * c00 + r1.y * c01 + r2.y * c02,
        xv.z * p0 + r0.z * c00 + r1.z * c01 + r2.z * c02,
        xv.w * p0 + r0.w * c00 + r1.w * c01 + r2.w * c02);
    const float4 d1 = make_float4(
        xv.x * p1 + r0.x * c10 + r1.x * c11 + r2.x * c12,
        xv.y * p1 + r0.y * c10 + r1.y * c11 + r2.y * c12,
        xv.z * p1 + r0.z * c10 + r1.z * c11 + r2.z * c12,
        xv.w * p1 + r0.w * c10 + r1.w * c11 + r2.w * c12);
    const float4 d2 = make_float4(
        xv.x * p2 + r0.x * c20 + r1.x * c21 + r2.x * c22,
        xv.y * p2 + r0.y * c20 + r1.y * c21 + r2.y * c22,
        xv.z * p2 + r0.z * c20 + r1.z * c21 + r2.z * c22,
        xv.w * p2 + r0.w * c20 + r1.w * c21 + r2.w * c22);

    if constexpr (IS_BF16) {
        uint16_t* db = (uint16_t*)dst + ((int64_t)it * 3 * dim) + (i4 << 2);
        store_bf16x4(db,           d0);
        store_bf16x4(db + dim,     d1);
        store_bf16x4(db + 2 * dim, d2);
    } else {
        float4* db = (float4*)dst + ((int64_t)it * 3 * dim4) + i4;
        db[0]        = d0;
        db[dim4]     = d1;
        db[2 * dim4] = d2;
    }
}

static __device__ __forceinline__ float4 round_bf16x4(float4 v) {
    return make_float4(
        __uint_as_float((uint32_t)f32_to_bf16_bits(v.x) << 16),
        __uint_as_float((uint32_t)f32_to_bf16_bits(v.y) << 16),
        __uint_as_float((uint32_t)f32_to_bf16_bits(v.z) << 16),
        __uint_as_float((uint32_t)f32_to_bf16_bits(v.w) << 16));
}

// ============================================================================
// 3b. Fused HC3 Post-Update + Next HC3 Pre-RMSNorm (+ optional MoE Shortcut Pre-RMSNorm)
//     1 block (256 threads) per token, dim <= 3072 (MAX_ITERS = 3 float4/thread).
//     - Writes updated HC3 state `dst` (= post(res, upd + upd2)).
//     - Computes next_out (F16 and/or F32) from `dst` in registers (preserves exact BF16 rounding!).
//     - Optionally computes shortcut_out (F16) from original `res` in registers (zero extra DRAM read!).
//     Separate sm_n[8] and sm_s[8] LDS arrays -> zero reuse race!
// ============================================================================

template <bool IS_BF16, bool HAS_UPD2, bool WRITE_N32, bool HAS_SHORTCUT>
__global__ __launch_bounds__(256) void k_hc_post_pre_rms(
    const float* __restrict__ upd,          // [n, dim] F32
    const float* __restrict__ upd2,         // [n, dim] F32 or nullptr
    const void*  __restrict__ res,          // [n, 3, dim] F32 or BF16 (disjoint from dst!)
    const float* __restrict__ ww,           // [3]
    const float* __restrict__ mw,           // [3, 3] col-major
    void*        __restrict__ dst,          // [n, 3, dim] F32 or BF16
    const float* __restrict__ next_rw,      // [3]
    const float* __restrict__ next_nw,      // [dim]
    float*       __restrict__ next_f32,     // [n, dim] or nullptr
    uint16_t*    __restrict__ next_f16,     // [n, dim]
    const float* __restrict__ short_rw,     // [3] or nullptr
    const float* __restrict__ short_nw,     // [dim] or nullptr
    uint16_t*    __restrict__ short_f16,    // [n, dim] or nullptr
    int dim,
    float eps)
{
    constexpr int MAX_ITERS = 3; // covers dim <= 3072 (768 float4 / 256 threads)
    const int it   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int dim4 = dim >> 2;

    const float p0 = ww[0], p1 = ww[1], p2 = ww[2];
    const float c00 = mw[0], c01 = mw[3], c02 = mw[6];
    const float c10 = mw[1], c11 = mw[4], c12 = mw[7];
    const float c20 = mw[2], c21 = mw[5], c22 = mw[8];
    const float nr0 = next_rw[0], nr1 = next_rw[1], nr2 = next_rw[2];
    float sr0 = 0.0f, sr1 = 0.0f, sr2 = 0.0f;
    if constexpr (HAS_SHORTCUT) {
        sr0 = short_rw[0]; sr1 = short_rw[1]; sr2 = short_rw[2];
    }

    const float4* u1_row = reinterpret_cast<const float4*>(upd) + (int64_t)it * dim4;
    const float4* u2_row = HAS_UPD2 ? (reinterpret_cast<const float4*>(upd2) + (int64_t)it * dim4) : nullptr;

    float4 n_vals[MAX_ITERS];
    float4 s_vals[MAX_ITERS];
    float ss_n = 0.0f;
    float ss_s = 0.0f;

    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            float4 xv = u1_row[i4];
            if constexpr (HAS_UPD2) {
                const float4 x2 = u2_row[i4];
                xv.x += x2.x; xv.y += x2.y; xv.z += x2.z; xv.w += x2.w;
            }
            float4 r0, r1, r2;
            if constexpr (IS_BF16) {
                const uint16_t* rb = (const uint16_t*)res + ((int64_t)it * 3 * dim) + (i4 << 2);
                r0 = load_bf16x4(rb);
                r1 = load_bf16x4(rb + dim);
                r2 = load_bf16x4(rb + 2 * dim);
            } else {
                const float4* r4 = (const float4*)res + ((int64_t)it * 3 * dim4) + i4;
                r0 = r4[0];
                r1 = r4[dim4];
                r2 = r4[2 * dim4];
            }

            if constexpr (HAS_SHORTCUT) {
                float4 sv = make_float4(
                    r0.x * sr0 + r1.x * sr1 + r2.x * sr2,
                    r0.y * sr0 + r1.y * sr1 + r2.y * sr2,
                    r0.z * sr0 + r1.z * sr1 + r2.z * sr2,
                    r0.w * sr0 + r1.w * sr1 + r2.w * sr2);
                s_vals[k] = sv;
                ss_s = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, ss_s))));
            }

            float4 d0 = make_float4(
                xv.x * p0 + r0.x * c00 + r1.x * c01 + r2.x * c02,
                xv.y * p0 + r0.y * c00 + r1.y * c01 + r2.y * c02,
                xv.z * p0 + r0.z * c00 + r1.z * c01 + r2.z * c02,
                xv.w * p0 + r0.w * c00 + r1.w * c01 + r2.w * c02);
            float4 d1 = make_float4(
                xv.x * p1 + r0.x * c10 + r1.x * c11 + r2.x * c12,
                xv.y * p1 + r0.y * c10 + r1.y * c11 + r2.y * c12,
                xv.z * p1 + r0.z * c10 + r1.z * c11 + r2.z * c12,
                xv.w * p1 + r0.w * c10 + r1.w * c11 + r2.w * c12);
            float4 d2 = make_float4(
                xv.x * p2 + r0.x * c20 + r1.x * c21 + r2.x * c22,
                xv.y * p2 + r0.y * c20 + r1.y * c21 + r2.y * c22,
                xv.z * p2 + r0.z * c20 + r1.z * c21 + r2.z * c22,
                xv.w * p2 + r0.w * c20 + r1.w * c21 + r2.w * c22);

            if constexpr (IS_BF16) {
                uint16_t* db = (uint16_t*)dst + ((int64_t)it * 3 * dim) + (i4 << 2);
                store_bf16x4(db,           d0);
                store_bf16x4(db + dim,     d1);
                store_bf16x4(db + 2 * dim, d2);
                d0 = round_bf16x4(d0);
                d1 = round_bf16x4(d1);
                d2 = round_bf16x4(d2);
            } else {
                float4* db = (float4*)dst + ((int64_t)it * 3 * dim4) + i4;
                db[0]        = d0;
                db[dim4]     = d1;
                db[2 * dim4] = d2;
            }

            float4 nv = make_float4(
                d0.x * nr0 + d1.x * nr1 + d2.x * nr2,
                d0.y * nr0 + d1.y * nr1 + d2.y * nr2,
                d0.z * nr0 + d1.z * nr1 + d2.z * nr2,
                d0.w * nr0 + d1.w * nr1 + d2.w * nr2);
            n_vals[k] = nv;
            ss_n = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, ss_n))));
        }
    }

    __shared__ float sm_n[8];
    __shared__ float sm_s[8];

    ss_n += __shfl_xor(ss_n, 16, 32);
    ss_n += __shfl_xor(ss_n,  8, 32);
    ss_n += __shfl_xor(ss_n,  4, 32);
    ss_n += __shfl_xor(ss_n,  2, 32);
    ss_n += __shfl_xor(ss_n,  1, 32);
    if (lane == 0) sm_n[wave] = ss_n;

    if constexpr (HAS_SHORTCUT) {
        ss_s += __shfl_xor(ss_s, 16, 32);
        ss_s += __shfl_xor(ss_s,  8, 32);
        ss_s += __shfl_xor(ss_s,  4, 32);
        ss_s += __shfl_xor(ss_s,  2, 32);
        ss_s += __shfl_xor(ss_s,  1, 32);
        if (lane == 0) sm_s[wave] = ss_s;
    }
    __syncthreads();

    if (wave == 0) {
        float tn = (lane < 8) ? sm_n[lane] : 0.0f;
        tn += __shfl_xor(tn, 4, 32);
        tn += __shfl_xor(tn, 2, 32);
        tn += __shfl_xor(tn, 1, 32);
        if (lane == 0) sm_n[0] = rsqrtf(tn / (float)dim + eps);
        if constexpr (HAS_SHORTCUT) {
            float ts = (lane < 8) ? sm_s[lane] : 0.0f;
            ts += __shfl_xor(ts, 4, 32);
            ts += __shfl_xor(ts, 2, 32);
            ts += __shfl_xor(ts, 1, 32);
            if (lane == 0) sm_s[0] = rsqrtf(ts / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_n = sm_n[0];
    const float inv_s = HAS_SHORTCUT ? sm_s[0] : 0.0f;

    const float4* nw1 = reinterpret_cast<const float4*>(next_nw);
    const float4* nw2 = HAS_SHORTCUT ? reinterpret_cast<const float4*>(short_nw) : nullptr;
    float4*       dn32 = WRITE_N32 ? (reinterpret_cast<float4*>(next_f32) + (int64_t)it * dim4) : nullptr;
    uint16_t*     dn16 = next_f16 + (int64_t)it * dim;
    uint16_t*     ds16 = HAS_SHORTCUT ? (short_f16 + (int64_t)it * dim) : nullptr;

    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            const float4 w1 = nw1[i4];
            const float4 v1 = n_vals[k];
            const float4 o1 = make_float4(
                v1.x * inv_n * w1.x, v1.y * inv_n * w1.y,
                v1.z * inv_n * w1.z, v1.w * inv_n * w1.w);
            if constexpr (WRITE_N32) dn32[i4] = o1;
            store_f16x4(dn16 + (i4 << 2), o1);

            if constexpr (HAS_SHORTCUT) {
                const float4 w2 = nw2[i4];
                const float4 v2 = s_vals[k];
                const float4 o2 = make_float4(
                    v2.x * inv_s * w2.x, v2.y * inv_s * w2.y,
                    v2.z * inv_s * w2.z, v2.w * inv_s * w2.w);
                store_f16x4(ds16 + (i4 << 2), o2);
            }
        }
    }
}

// ============================================================================
// 4. Fused SSM Conv1D (k=4, 16896 ch) + SiLU + Q/K L2-norm + V split
//    Uses pure indexed addressing (never constructs past-the-end pointers).
// ============================================================================

template <bool QK_F16>
__global__ __launch_bounds__(64) void k_ssm_conv_silu_qkv(
    const float* __restrict__ qkv,        // [n, 16896]
    const float* __restrict__ conv_state, // [16896, 3]
    const float* __restrict__ conv_w,     // [16896, 4]
    void*        __restrict__ q0_out,     // [n, 3072] F32 or pre-scaled F16
    void*        __restrict__ k_out,      // [3*n, 3072] F32 or F16
    float*       __restrict__ v_out,      // [3*n, 1536] F32
    int n_tokens)
{
    constexpr int CHANNELS   = 16896;
    constexpr int CH4        = CHANNELS / 4; // 4224
    constexpr int Q_CH       = 3072;
    constexpr int QK_END     = 12288;
    constexpr int SPLIT_T    = 32;

    const int c4 = blockIdx.x * 64 + threadIdx.x;
    if (c4 >= CH4) return;
    const int c  = c4 << 2;

    const int i_start = blockIdx.y * SPLIT_T;
    const int i_end   = min(i_start + SPLIT_T, n_tokens);
    if (i_start >= n_tokens) return;

    const float4 cw0 = reinterpret_cast<const float4*>(conv_w)[c + 0];
    const float4 cw1 = reinterpret_cast<const float4*>(conv_w)[c + 1];
    const float4 cw2 = reinterpret_cast<const float4*>(conv_w)[c + 2];
    const float4 cw3 = reinterpret_cast<const float4*>(conv_w)[c + 3];
    const float4 w0 = make_float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 w1 = make_float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 w2 = make_float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 w3 = make_float4(cw0.w, cw1.w, cw2.w, cw3.w);

    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    auto load_seq4 = [&](int idx) -> float4 {
        if (idx < 3) {
            return make_float4(
                conv_state[(c + 0) * 3 + idx],
                conv_state[(c + 1) * 3 + idx],
                conv_state[(c + 2) * 3 + idx],
                conv_state[(c + 3) * 3 + idx]);
        }
        return qkv4[(int64_t)(idx - 3) * CH4 + c4];
    };

    float4 x0 = load_seq4(i_start + 0);
    float4 x1 = load_seq4(i_start + 1);
    float4 x2 = load_seq4(i_start + 2);

    if (c < QK_END) {
        const bool is_q = (c < Q_CH);
        int64_t out_off4;
        int64_t out_step4;
        if (is_q) {
            out_off4  = c4;
            out_step4 = Q_CH >> 2;
        } else {
            const int ck   = c - Q_CH;
            const int step = ck / Q_CH;
            const int rem4 = (ck % Q_CH) >> 2;
            out_off4  = (int64_t)step * (Q_CH >> 2) + rem4;
            out_step4 = 3 * (Q_CH >> 2);
        }

        constexpr float eps_l2      = 1e-6f / 128.0f;
        constexpr float inv_sqrt128 = 0.08838834764831844f;

        for (int i = i_start; i < i_end; ++i) {
            const float4 x3 = qkv4[(int64_t)i * CH4 + c4];
            float4 y;
            y.x = fast_silu(fmaf(x0.x, w0.x, fmaf(x1.x, w1.x, fmaf(x2.x, w2.x, x3.x * w3.x))));
            y.y = fast_silu(fmaf(x0.y, w0.y, fmaf(x1.y, w1.y, fmaf(x2.y, w2.y, x3.y * w3.y))));
            y.z = fast_silu(fmaf(x0.z, w0.z, fmaf(x1.z, w1.z, fmaf(x2.z, w2.z, x3.z * w3.z))));
            y.w = fast_silu(fmaf(x0.w, w0.w, fmaf(x1.w, w1.w, fmaf(x2.w, w2.w, x3.w * w3.w))));

            float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
            ss += __shfl_xor(ss, 16, 32);
            ss += __shfl_xor(ss,  8, 32);
            ss += __shfl_xor(ss,  4, 32);
            ss += __shfl_xor(ss,  2, 32);
            ss += __shfl_xor(ss,  1, 32);
            const float s = rsqrtf(ss * (1.0f / 128.0f) + eps_l2) * inv_sqrt128;

            y.x *= s; y.y *= s; y.z *= s; y.w *= s;
            const int64_t idx4 = (int64_t)i * out_step4 + out_off4;
            if constexpr (QK_F16) {
                if (is_q) {
                    y.x *= inv_sqrt128; y.y *= inv_sqrt128; y.z *= inv_sqrt128; y.w *= inv_sqrt128;
                    store_f16x4(reinterpret_cast<uint16_t*>(q0_out) + (idx4 << 2), y);
                } else {
                    store_f16x4(reinterpret_cast<uint16_t*>(k_out) + (idx4 << 2), y);
                }
            } else {
                float4* out_base = reinterpret_cast<float4*>(is_q ? q0_out : k_out);
                out_base[idx4] = y;
            }

            x0 = x1; x1 = x2; x2 = x3;
        }
    } else {
        const int cv   = c - QK_END;
        const int step = cv / 1536;
        const int rem4 = (cv % 1536) >> 2;
        float4* out_base = reinterpret_cast<float4*>(v_out);
        const int64_t out_off0  = (int64_t)step * (1536 >> 2) + rem4;
        const int64_t out_step4 = 3 * (1536 >> 2);

        for (int i = i_start; i < i_end; ++i) {
            const float4 x3 = qkv4[(int64_t)i * CH4 + c4];
            float4 y;
            y.x = fast_silu(fmaf(x0.x, w0.x, fmaf(x1.x, w1.x, fmaf(x2.x, w2.x, x3.x * w3.x))));
            y.y = fast_silu(fmaf(x0.y, w0.y, fmaf(x1.y, w1.y, fmaf(x2.y, w2.y, x3.y * w3.y))));
            y.z = fast_silu(fmaf(x0.z, w0.z, fmaf(x1.z, w1.z, fmaf(x2.z, w2.z, x3.z * w3.z))));
            y.w = fast_silu(fmaf(x0.w, w0.w, fmaf(x1.w, w1.w, fmaf(x2.w, w2.w, x3.w * w3.w))));
            out_base[(int64_t)i * out_step4 + out_off0] = y;

            x0 = x1; x1 = x2; x2 = x3;
        }
    }
}

// Zero-scratch conv state updater (explicit n==1/2/>=3 branches eliminate private stack array!)
__global__ void k_ssm_conv_store_state(
    const float* __restrict__ qkv,
    float*       __restrict__ conv_state,       // [16896, 3]
    float*       __restrict__ conv_hist,        // [16896, conv_hist_stride] or nullptr
    int n_tokens,
    int conv_hist_stride,
    int verify_mode)
{
    constexpr int CHANNELS = 16896;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CHANNELS) return;

    float* cs = conv_state + c * 3;
    if (verify_mode) {
        float* dst = conv_hist + (int64_t)c * conv_hist_stride;
        dst[0] = cs[0];
        dst[1] = cs[1];
        dst[2] = cs[2];
        for (int i = 0; i < n_tokens; ++i) {
            dst[3 + i] = qkv[(int64_t)i * CHANNELS + c];
        }
    } else if (n_tokens == 1) {
        const float s1 = cs[1];
        const float s2 = cs[2];
        cs[0] = s1;
        cs[1] = s2;
        cs[2] = qkv[c];
    } else if (n_tokens == 2) {
        const float s2 = cs[2];
        cs[0] = s2;
        cs[1] = qkv[c];
        cs[2] = qkv[(int64_t)CHANNELS + c];
    } else {
        cs[0] = qkv[(int64_t)(n_tokens - 3) * CHANNELS + c];
        cs[1] = qkv[(int64_t)(n_tokens - 2) * CHANNELS + c];
        cs[2] = qkv[(int64_t)(n_tokens - 1) * CHANNELS + c];
    }
}

// ============================================================================
// 5. GDN gate/beta preparation from gab[n, 1632]
// ============================================================================

__global__ void k_gdn_prep_gb(
    const float* __restrict__ gab,     // [n, 1632]
    const float* __restrict__ dt_bias, // [24]
    const float* __restrict__ ssm_a,   // [24]
    float*       __restrict__ g_out,   // [3*n, 24]
    float*       __restrict__ b_out,   // [3*n, 24]
    int n_tokens)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * 24) return;
    const int t = idx / 24;
    const int h = idx % 24;

    const float* row = gab + (int64_t)t * 1632;
    const float a_in = row[1536 + h] + dt_bias[h];
    const float sp   = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    g_out[(int64_t)(3 * t + 0) * 24 + h] = sp * ssm_a[h];
    g_out[(int64_t)(3 * t + 1) * 24 + h] = 0.0f;
    g_out[(int64_t)(3 * t + 2) * 24 + h] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float bv = row[1560 + s * 24 + h];
        b_out[(int64_t)(3 * t + s) * 24 + h] = 1.0f / (1.0f + expf(-bv));
    }
}

// ============================================================================
// 6. Gated Delta Net (H=24, D=128, V_valid=64, 3 steps per token, output step 2)
//    Path A: Warp-parallel FP32 recurrent (decode, verify, n < 43)
//    Path B: Chunked WY Wave32 FP16-WMMA (prefill n >= 43, !verify)
// ============================================================================

template <bool VERIFY_MODE>
__global__ __launch_bounds__(128, 2) void k_gdn_recurrent(
    const float* __restrict__ q0,        // [n, 24, 128]
    const float* __restrict__ k,         // [3*n, 24, 128]
    const float* __restrict__ v,         // [3*n, 24, 64]
    const float* __restrict__ g,         // [3*n, 24]
    const float* __restrict__ b,         // [3*n, 24]
    float*       __restrict__ rec_state, // [24, 128, 128] (cols 0..63 active)
    float*       __restrict__ rec_hist,  // [max_verify, 24, 64, 128] if VERIFY_MODE
    float*       __restrict__ y_out,     // [n, 24, 64]
    int n_tokens)
{
    constexpr int H = 24;
    constexpr int D = 128;
    constexpr int V_VALID = 64;
    constexpr float scale = 0.08838834764831844f;

    const int h           = blockIdx.x;
    const int col_block   = blockIdx.y;
    const int lane        = threadIdx.x;
    const int warp        = threadIdx.y;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col         = (col_block * 4 + warp) * 4 + col_in_warp;

    float* s_ptr = rec_state + ((int64_t)h * D + col) * D;
    float s_shard[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_shard[r] = s_ptr[r * 8 + lane_in_col];
    }

    auto reduce8 = [](float x) -> float {
        x += __shfl_xor(x, 4, 32);
        x += __shfl_xor(x, 2, 32);
        x += __shfl_xor(x, 1, 32);
        return x;
    };

    for (int tok = 0; tok < n_tokens; ++tok) {
        #pragma unroll
        for (int stp = 0; stp < 3; ++stp) {
            const int t = tok * 3 + stp;
            const float* k_t = k + ((int64_t)t * H + h) * D;
            const float  v_c = v[((int64_t)t * H + h) * V_VALID + col];
            // Consume g on all 3 steps consistently with WMMA path (fast branch when g == 0)
            const float  g_log = g[(int64_t)t * H + h];
            const float  gv    = (g_log == 0.0f) ? 1.0f : expf(g_log);
            const float  bv    = b[(int64_t)t * H + h];

            float k_reg[16];
            float kv_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                k_reg[r] = k_t[r * 8 + lane_in_col];
                kv_part  = fmaf(s_shard[r], k_reg[r], kv_part);
            }
            const float kv_col = reduce8(kv_part);
            const float delta  = (v_c - gv * kv_col) * bv;

            if (stp == 2) {
                const float* q_t = q0 + ((int64_t)tok * H + h) * D;
                float attn_part = 0.0f;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_shard[r] = fmaf(gv, s_shard[r], k_reg[r] * delta);
                    attn_part  = fmaf(s_shard[r], q_t[r * 8 + lane_in_col], attn_part);
                }
                const float attn_col = reduce8(attn_part);
                if (lane_in_col == 0) {
                    y_out[((int64_t)tok * H + h) * V_VALID + col] = attn_col * scale;
                }
                if constexpr (VERIFY_MODE) {
                    float* h_ptr = rec_hist + ((((int64_t)tok * H + h) * V_VALID) + col) * D;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        h_ptr[r * 8 + lane_in_col] = s_shard[r];
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_shard[r] = fmaf(gv, s_shard[r], k_reg[r] * delta);
                }
            }
        }
    }

    if constexpr (!VERIFY_MODE) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_ptr[r * 8 + lane_in_col] = s_shard[r];
        }
    }
}

// Compact-Q Chunked WY Wave32 FP16-WMMA prefill kernel (C=32, Q_ROWS=16, V=32, D=128).
// Only the <=11 steps per 32-step chunk with (t0+t)%3==2 produce outputs -> cuts QK/QS/output
// WMMA tiles in half, saves 5,632 B LDS (30,400 B total), and with unroll(4) drops VGPRs
// from 222 -> ~179 (8 waves/SIMD occupancy, 0 scratch). Supports FP32 or pre-scaled FP16 Q/K!
template <bool QK_IS_F16>
__global__ __launch_bounds__(256, 1) void k_gdn_wmma_c32_v32(
    const void*  __restrict__ q0,        // [n, 24, 128] F32 or pre-scaled F16
    const void*  __restrict__ k,         // [3*n, 24, 128] F32 or F16
    const float* __restrict__ v,         // [3*n, 24, 64]
    const float* __restrict__ g,         // [3*n, 24]
    const float* __restrict__ b,         // [3*n, 24]
    float*       __restrict__ rec_state, // [24, 128, 128]
    float*       __restrict__ y_out,     // [n, 24, 64]
    int n_tokens)
{
    constexpr int H       = 24;
    constexpr int D       = 128;
    constexpr int V_VALID = 64;
    constexpr int C       = 32;
    constexpr int Q_ROWS  = 16;
    constexpr int V       = 32;
    constexpr int WARPS   = 8;
    constexpr float scale = 0.08838834764831844f;

    __shared__ alignas(16) _Float16 s_q[Q_ROWS][D + 8];
    __shared__ alignas(16) _Float16 s_k[C][D + 8];
    __shared__ alignas(16) union {
        _Float16 state_t[V][D + 8];
        struct {
            float    solved_f32[C][V + 4];
            _Float16 solved_t[V][C + 8];
        } sol;
    } su;
    __shared__ alignas(16) _Float16 s_delta_t[V][C + 8];
    __shared__ alignas(16) _Float16 s_inv[C][C + 8];
    __shared__ alignas(16) _Float16 s_p[Q_ROWS][C + 8];
    __shared__ float s_lower[C * (C - 1) / 2];
    __shared__ float s_prefix[C];
    __shared__ float s_beta[C];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid    = warp * 32 + lane;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;

    const int slice = blockIdx.x & 1;
    const int h     = blockIdx.x >> 1;
    const int v0    = slice * V;
    const int n_steps = n_tokens * 3;

    float* s_base = rec_state + (int64_t)h * D * D;
    float8_t state[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * WARPS;
        const int r  = (ti >> 1) * 16;
        const int c  = (ti & 1)  * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            state[j][i] = s_base[(v0 + c + lane16) * D + (r + i * 2 + half_w)];
        }
    }

    for (int t0 = 0; t0 < n_steps; t0 += C) {
        const int valid   = min(C, n_steps - t0);
        const int first_q = 2 - (t0 % 3);
        const int tok0    = (t0 + first_q) / 3;

        // Load only the <=11 output-producing Q rows into s_q[16][D+8]
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int qr  = warp + j * WARPS;
            const int t_q = first_q + 3 * qr;
            const int d   = lane * 4;
            if constexpr (QK_IS_F16) {
                uint2 qh = make_uint2(0u, 0u);
                if (t_q < valid) {
                    const int tok = tok0 + qr;
                    qh = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint16_t*>(q0) + ((int64_t)tok * H + h) * D + d);
                }
                *reinterpret_cast<uint2*>(&s_q[qr][d]) = qh;
            } else {
                float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t_q < valid) {
                    const int tok = tok0 + qr;
                    qv = *reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(q0) + ((int64_t)tok * H + h) * D + d);
                }
                s_q[qr][d + 0] = (_Float16)(qv.x * scale);
                s_q[qr][d + 1] = (_Float16)(qv.y * scale);
                s_q[qr][d + 2] = (_Float16)(qv.z * scale);
                s_q[qr][d + 3] = (_Float16)(qv.w * scale);
            }
        }

        // Load all 32 K rows into s_k[32][D+8]
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = warp + j * WARPS;
            const int d = lane * 4;
            if constexpr (QK_IS_F16) {
                uint2 kh = make_uint2(0u, 0u);
                if (t < valid) {
                    kh = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint16_t*>(k) + ((int64_t)(t0 + t) * H + h) * D + d);
                }
                *reinterpret_cast<uint2*>(&s_k[t][d]) = kh;
            } else {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < valid) {
                    kv = *reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(k) + ((int64_t)(t0 + t) * H + h) * D + d);
                }
                s_k[t][d + 0] = (_Float16)kv.x;
                s_k[t][d + 1] = (_Float16)kv.y;
                s_k[t][d + 2] = (_Float16)kv.z;
                s_k[t][d + 3] = (_Float16)kv.w;
            }
        }

        // Exact sequential prefix scan on 32 non-positive gates guarantees monotonic prefix.
        // Clamp per-step g_in to [-104.0f, 0.0f]: expf(-104.0f) == 0.0f in IEEE FP32, so any
        // step gate <= -104 zeroes all prior state identically, while capping the 32-step
        // prefix sum to [-3328.0f, 0.0f] reduces FP32 absorption on subsequent gates.
        if (warp == 0) {
            const float g_raw = (lane < valid) ? g[(int64_t)(t0 + lane) * H + h] : 0.0f;
            const float g_in  = fminf(0.0f, fmaxf(g_raw, -104.0f));
            const float b_in  = (lane < valid) ? b[(int64_t)(t0 + lane) * H + h] : 0.0f;
            s_prefix[lane] = g_in;
            s_beta[lane]   = b_in;
            __builtin_amdgcn_wave_barrier();
            if (lane == 0) {
                float acc = 0.0f;
                #pragma unroll
                for (int t = 0; t < C; ++t) {
                    acc += s_prefix[t];
                    s_prefix[t] = acc;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * WARPS;
            const int r  = (ti >> 1) * 16;
            const int c  = (ti & 1)  * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                su.state_t[c + lane16][r + i * 2 + half_w] = (_Float16)state[j][i];
            }
        }
        __syncthreads();

        float8_t base_out = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp < 4) {
            // Pass 0: K * K^T (all 4 warps -> s_lower)
            {
                const int r = (warp >> 1) * 16;
                const int c = (warp & 1)  * 16;
                float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll 4
                for (int kk = 0; kk < D; kk += 16) {
                    half16_t a_f = strix::load_half16(&s_k[r + lane16][kk]);
                    half16_t b_f = strix::load_half16(&s_k[c + lane16][kk]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_f, b_f, acc);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = r + i * 2 + half_w;
                    const int cc = c + lane16;
                    if (cc < rr) {
                        float val = 0.0f;
                        if (rr < valid) {
                            const float diff = fminf(0.0f, s_prefix[rr] - s_prefix[cc]);
                            val = acc[i] * expf(diff) * s_beta[rr];
                        }
                        s_lower[(rr * (rr - 1)) / 2 + cc] = val;
                    }
                }
            }
            // Pass 1: Compact Q * K^T (only 2 tiles: warp 0 -> c=0, warp 1 -> c=16)
            if (warp < 2) {
                const int c = warp * 16;
                float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll 4
                for (int kk = 0; kk < D; kk += 16) {
                    half16_t a_f = strix::load_half16(&s_q[lane16][kk]);
                    half16_t b_f = strix::load_half16(&s_k[c + lane16][kk]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_f, b_f, acc);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int qr  = i * 2 + half_w;
                    const int t_q = first_q + 3 * qr;
                    const int cc  = c + lane16;
                    float val = 0.0f;
                    if (t_q < valid && cc <= t_q) {
                        const float diff = fminf(0.0f, s_prefix[t_q] - s_prefix[cc]);
                        val = acc[i] * expf(diff);
                    }
                    s_p[qr][cc] = (_Float16)val;
                }
            }
        } else {
            const int pw = warp - 4;
            const int r  = (pw >> 1) * 16;
            const int c  = (pw & 1)  * 16;
            float8_t ks = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (pw < 2) {
                // Warps 4,5 (r=0, c=0/16): compute both K*S and compact Q*S reusing state_t!
                float8_t qs = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll 4
                for (int kk = 0; kk < D; kk += 16) {
                    half16_t b_f = strix::load_half16(&su.state_t[c + lane16][kk]);
                    half16_t q_f = strix::load_half16(&s_q[lane16][kk]);
                    half16_t k_f = strix::load_half16(&s_k[lane16][kk]);
                    qs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_f, b_f, qs);
                    ks = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_f, b_f, ks);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int qr  = i * 2 + half_w;
                    const int t_q = first_q + 3 * qr;
                    base_out[i]   = (t_q < valid) ? (expf(fminf(0.0f, s_prefix[t_q])) * qs[i]) : 0.0f;
                }
            } else {
                // Warps 6,7 (r=16, c=0/16): K*S only (no redundant Q*S!)
                #pragma unroll 4
                for (int kk = 0; kk < D; kk += 16) {
                    half16_t b_f = strix::load_half16(&su.state_t[c + lane16][kk]);
                    half16_t k_f = strix::load_half16(&s_k[r + lane16][kk]);
                    ks = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_f, b_f, ks);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t   = r + i * 2 + half_w;
                const int vc  = c + lane16;
                const float decay = expf(fminf(0.0f, s_prefix[t]));
                const float vv = (t < valid) ? v[((int64_t)(t0 + t) * H + h) * V_VALID + v0 + vc] : 0.0f;
                s_delta_t[vc][t] = (_Float16)(s_beta[t] * (vv - decay * ks[i]));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = warp + j * WARPS;
            float x = (lane == row) ? 1.0f : ((lane < row) ? -s_lower[(row * (row - 1)) / 2 + lane] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl(x, pivot, 32);
                if (lane < pivot) {
                    x -= xp * s_lower[(pivot * (pivot - 1)) / 2 + lane];
                }
            }
            s_inv[row][lane] = (_Float16)x;
        }
        __syncthreads();

        if (warp < 4) {
            const int r = (warp >> 1) * 16;
            const int c = (warp & 1)  * 16;
            float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                half16_t a_f = strix::load_half16(&s_inv[r + lane16][kk]);
                half16_t b_f = strix::load_half16(&s_delta_t[c + lane16][kk]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_f, b_f, acc);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t  = r + i * 2 + half_w;
                const int vc = c + lane16;
                su.sol.solved_f32[t][vc] = acc[i];
                su.sol.solved_t[vc][t]   = (_Float16)acc[i];
            }
        }
        __syncthreads();

        // Compact output GEMM: only 2 warps (warp 4 -> c=0, warp 5 -> c=16) for the <=11 valid output rows!
        if (warp == 4 || warp == 5) {
            const int c = (warp - 4) * 16;
            float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                half16_t a_f = strix::load_half16(&s_p[lane16][kk]);
                half16_t b_f = strix::load_half16(&su.sol.solved_t[c + lane16][kk]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_f, b_f, acc);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qr  = i * 2 + half_w;
                const int t_q = first_q + 3 * qr;
                const int vc  = c + lane16;
                if (t_q < valid) {
                    const int tok = tok0 + qr;
                    y_out[((int64_t)tok * H + h) * V_VALID + v0 + vc] = base_out[i] + acc[i];
                }
            }
        }

        const float end_pref = s_prefix[valid - 1];
        for (int idx = tid; idx < C * V; idx += 256) {
            const int t  = idx / V;
            const int vc = idx % V;
            const float diff = (t < valid) ? fminf(0.0f, end_pref - s_prefix[t]) : 0.0f;
            const float val  = (t < valid) ? (su.sol.solved_f32[t][vc] * expf(diff)) : 0.0f;
            s_delta_t[vc][t] = (_Float16)val;
        }
        __syncthreads();

        const float decay_chunk = expf(fminf(0.0f, end_pref));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * WARPS;
            const int r  = (ti >> 1) * 16;
            const int c  = (ti & 1)  * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) state[j][i] *= decay_chunk;

            #pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                half16_t a_f;
                #pragma unroll
                for (int m = 0; m < 16; ++m) a_f[m] = s_k[kk + m][r + lane16];
                half16_t b_f = strix::load_half16(&s_delta_t[c + lane16][kk]);
                state[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_f, b_f, state[j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * WARPS;
        const int r  = (ti >> 1) * 16;
        const int c  = (ti & 1)  * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_base[(v0 + c + lane16) * D + (r + i * 2 + half_w)] = state[j][i];
        }
    }
}

// ============================================================================
// 7. Fused SiLU(gate) * y -> per-head-64 RMSNorm -> * ssm_norm_w
// ============================================================================

template <bool WRITE_F32, bool WRITE_F16>
__global__ __launch_bounds__(128) void k_silu_mul_rms_norm_hd64(
    const float* __restrict__ gab,
    const float* __restrict__ y,
    const float* __restrict__ norm_w,
    float*       __restrict__ out_f32,
    uint16_t*    __restrict__ out_f16,
    int n_tokens,
    float eps)
{
    constexpr int H = 24;
    const int lane = threadIdx.x & 31;
    const int ht   = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (ht >= H * n_tokens) return;

    const int h  = ht % H;
    const int it = ht / H;

    const float2 g  = reinterpret_cast<const float2*>(gab + (int64_t)it * 1632 + h * 64)[lane];
    const float2 yv = reinterpret_cast<const float2*>(y   + ((int64_t)it * H + h) * 64)[lane];
    const float2 v  = make_float2(yv.x * fast_silu(g.x), yv.y * fast_silu(g.y));

    float ss = fmaf(v.x, v.x, v.y * v.y);
    ss += __shfl_xor(ss, 16, 32);
    ss += __shfl_xor(ss,  8, 32);
    ss += __shfl_xor(ss,  4, 32);
    ss += __shfl_xor(ss,  2, 32);
    ss += __shfl_xor(ss,  1, 32);
    const float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + eps);

    const float2 nw  = reinterpret_cast<const float2*>(norm_w + h * 64)[lane];
    const float2 out = make_float2(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y);

    const int64_t oidx = ((int64_t)it * H + h) * 32 + lane;
    if constexpr (WRITE_F32) reinterpret_cast<float2*>(out_f32)[oidx] = out;
    if constexpr (WRITE_F16) {
        __half2 h2 = __float22half2_rn(out);
        uint32_t raw;
        __builtin_memcpy(&raw, &h2, 4);
        reinterpret_cast<uint32_t*>(out_f16)[oidx] = raw;
    }
}

// ============================================================================
// 8. LayerNorm with weight + bias:
//    - Dedicated zero-LDS 1-wave-per-token kernel for dim == 128 (indexer.k_norm)
//    - Race-free 256-thread block kernel for dim > 128 (separate sm_mean / sm_var!)
// ============================================================================

template <bool WRITE_F32, bool WRITE_F16>
__global__ __launch_bounds__(128) void k_layer_norm_affine_128(
    const float* __restrict__ x,       // [n, 128]
    const float* __restrict__ w,       // [128]
    const float* __restrict__ b,       // [128]
    float*       __restrict__ out_f32, // [n, 128] or nullptr
    uint16_t*    __restrict__ out_f16, // [n, 128] or nullptr
    int n_tokens,
    float eps)
{
    // 4 waves (128 threads) per block, each 32-lane wave handles 1 token (float4/lane = 128 floats)
    const int lane = threadIdx.x & 31;
    const int it   = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (it >= n_tokens) return;

    const float4 v = reinterpret_cast<const float4*>(x + (int64_t)it * 128)[lane];
    float sum = v.x + v.y + v.z + v.w;
    sum += __shfl_xor(sum, 16, 32);
    sum += __shfl_xor(sum,  8, 32);
    sum += __shfl_xor(sum,  4, 32);
    sum += __shfl_xor(sum,  2, 32);
    sum += __shfl_xor(sum,  1, 32);
    const float mean = sum * (1.0f / 128.0f);

    const float4 d = make_float4(v.x - mean, v.y - mean, v.z - mean, v.w - mean);
    float vs = fmaf(d.x, d.x, fmaf(d.y, d.y, fmaf(d.z, d.z, d.w * d.w)));
    vs += __shfl_xor(vs, 16, 32);
    vs += __shfl_xor(vs,  8, 32);
    vs += __shfl_xor(vs,  4, 32);
    vs += __shfl_xor(vs,  2, 32);
    vs += __shfl_xor(vs,  1, 32);
    const float inv_std = rsqrtf(vs * (1.0f / 128.0f) + eps);

    const float4 wv  = reinterpret_cast<const float4*>(w)[lane];
    const float4 bv  = reinterpret_cast<const float4*>(b)[lane];
    const float4 out = make_float4(
        fmaf(d.x * inv_std, wv.x, bv.x),
        fmaf(d.y * inv_std, wv.y, bv.y),
        fmaf(d.z * inv_std, wv.z, bv.z),
        fmaf(d.w * inv_std, wv.w, bv.w));

    if constexpr (WRITE_F32) reinterpret_cast<float4*>(out_f32 + (int64_t)it * 128)[lane] = out;
    if constexpr (WRITE_F16) store_f16x4(out_f16 + (int64_t)it * 128 + (lane << 2), out);
}

template <int MAX_ITERS, bool WRITE_F32, bool WRITE_F16>
__global__ __launch_bounds__(256) void k_layer_norm_affine(
    const float* __restrict__ x,       // [n, dim]
    const float* __restrict__ w,       // [dim]
    const float* __restrict__ b,       // [dim]
    float*       __restrict__ out_f32, // [n, dim] or nullptr
    uint16_t*    __restrict__ out_f16, // [n, dim] or nullptr
    int dim,
    float eps)
{
    const int it   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int dim4 = dim >> 2;

    const float4* x4 = reinterpret_cast<const float4*>(x) + (int64_t)it * dim4;
    float4 vals[MAX_ITERS];
    float sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            float4 v = x4[i4];
            vals[k] = v;
            sum += v.x + v.y + v.z + v.w;
        }
    }

    // Separate LDS buffers for mean and variance -> ZERO reuse race!
    __shared__ float sm_mean[8];
    __shared__ float sm_var[8];

    sum += __shfl_xor(sum, 16, 32);
    sum += __shfl_xor(sum,  8, 32);
    sum += __shfl_xor(sum,  4, 32);
    sum += __shfl_xor(sum,  2, 32);
    sum += __shfl_xor(sum,  1, 32);
    if (lane == 0) sm_mean[wave] = sum;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? sm_mean[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) sm_mean[0] = t / (float)dim;
    }
    __syncthreads();
    const float mean = sm_mean[0];

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            float4 d = make_float4(vals[k].x - mean, vals[k].y - mean, vals[k].z - mean, vals[k].w - mean);
            vals[k] = d;
            var_sum = fmaf(d.x, d.x, fmaf(d.y, d.y, fmaf(d.z, d.z, fmaf(d.w, d.w, var_sum))));
        }
    }

    var_sum += __shfl_xor(var_sum, 16, 32);
    var_sum += __shfl_xor(var_sum,  8, 32);
    var_sum += __shfl_xor(var_sum,  4, 32);
    var_sum += __shfl_xor(var_sum,  2, 32);
    var_sum += __shfl_xor(var_sum,  1, 32);
    if (lane == 0) sm_var[wave] = var_sum;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? sm_var[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) sm_var[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_std = sm_var[0];

    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4*   d4 = WRITE_F32 ? (reinterpret_cast<float4*>(out_f32) + (int64_t)it * dim4) : nullptr;
    uint16_t* dh = WRITE_F16 ? (out_f16 + (int64_t)it * dim) : nullptr;

    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < dim4) {
            const float4 wv  = w4[i4];
            const float4 bv  = b4[i4];
            const float4 d   = vals[k];
            const float4 out = make_float4(
                fmaf(d.x * inv_std, wv.x, bv.x),
                fmaf(d.y * inv_std, wv.y, bv.y),
                fmaf(d.z * inv_std, wv.z, bv.z),
                fmaf(d.w * inv_std, wv.w, bv.w));
            if constexpr (WRITE_F32) d4[i4] = out;
            if constexpr (WRITE_F16) store_f16x4(dh + (i4 << 2), out);
        }
    }
}

// ============================================================================
// 9. Deterministic MoE weighted reduction + RMSNorm -> FP16
//    Sums route_out[t, 0..top_k-1, d] * weights[t, r] in FIXED route order,
//    then applies RMSNorm(norm_w, eps) and writes out_f16[t, d] directly!
//    100% bit-for-bit deterministic, zero atomicAdd, zero memset!
// ============================================================================

template <int MAX_TOPK, bool WRITE_F32, bool WRITE_F16>
__global__ __launch_bounds__(256) void k_moe_reduce_rms_norm(
    const float* __restrict__ route_out, // [n, top_k, dim] F32
    const float* __restrict__ weights,   // [n, top_k] F32
    const float* __restrict__ norm_w,    // [dim] F32
    float*       __restrict__ out_f32,   // [n, dim] F32 or nullptr
    uint16_t*    __restrict__ out_f16,   // [n, dim] FP16 or nullptr
    int dim,
    int top_k,
    float eps)
{
    // Works for any dim % 4 == 0 up to 1024 (NemoChonk latent == 768 -> dim4 == 192 <= 256!)
    const int it   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int dim4 = dim >> 2;

    float rw[MAX_TOPK];
    const float* wrow = weights + (int64_t)it * top_k;
    #pragma unroll
    for (int r = 0; r < MAX_TOPK; ++r) {
        rw[r] = (r < top_k) ? wrow[r] : 0.0f;
    }

    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float  ss  = 0.0f;
    if (tid < dim4) {
        const float4* base = reinterpret_cast<const float4*>(route_out) + (int64_t)it * top_k * dim4 + tid;
        #pragma unroll
        for (int r = 0; r < MAX_TOPK; ++r) {
            if (r >= top_k) break;
            const float4 v = base[(int64_t)r * dim4];
            const float  w = rw[r];
            sum.x = fmaf(v.x, w, sum.x);
            sum.y = fmaf(v.y, w, sum.y);
            sum.z = fmaf(v.z, w, sum.z);
            sum.w = fmaf(v.w, w, sum.w);
        }
        ss = fmaf(sum.x, sum.x, fmaf(sum.y, sum.y, fmaf(sum.z, sum.z, sum.w * sum.w)));
    }

    ss += __shfl_xor(ss, 16, 32);
    ss += __shfl_xor(ss,  8, 32);
    ss += __shfl_xor(ss,  4, 32);
    ss += __shfl_xor(ss,  2, 32);
    ss += __shfl_xor(ss,  1, 32);

    __shared__ float sm[8];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    if (tid < dim4) {
        const float4 nw  = reinterpret_cast<const float4*>(norm_w)[tid];
        const float4 out = make_float4(
            sum.x * inv_rms * nw.x,
            sum.y * inv_rms * nw.y,
            sum.z * inv_rms * nw.z,
            sum.w * inv_rms * nw.w);
        if constexpr (WRITE_F32) reinterpret_cast<float4*>(out_f32)[(int64_t)it * dim4 + tid] = out;
        if constexpr (WRITE_F16) store_f16x4(out_f16 + (int64_t)it * dim + (tid << 2), out);
    }
}

// ============================================================================
// 10. Fused KV append (F32 -> FP16) into s.key[at..] and s.val[at..]
// ============================================================================

__global__ void k_kv_append_f16(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    uint16_t*    __restrict__ key_cache,
    uint16_t*    __restrict__ val_cache,
    int n_tokens)
{
    const int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total4 = (int64_t)n_tokens * 64;
    if (i4 >= total4) return;
    store_f16x4(key_cache + (i4 << 2), reinterpret_cast<const float4*>(k_f32)[i4]);
    store_f16x4(val_cache + (i4 << 2), reinterpret_cast<const float4*>(v_f32)[i4]);
}

// ============================================================================
// 11. MoE Router: Multi-token fdot2 GEMV (reads W ONCE for M=1..6!) + WMMA + Top-K
// ============================================================================

template <int M_STATIC>
__global__ __launch_bounds__(256) void k_router_gemv_f16_multi(
    const uint16_t* __restrict__ X_f16,  // [M, K]
    const uint16_t* __restrict__ W_f16,  // [E, K]
    float*          __restrict__ logits, // [M, E]
    int M, int E, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.x * 8 + warp;
    if (e >= E) return;

    const uint4* wp = reinterpret_cast<const uint4*>(W_f16 + (int64_t)e * K);
    const int K8 = K >> 3;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int k8 = lane; k8 < K8; k8 += 32) {
        const uint4 wv = wp[k8];
        half2_t wh[4];
        __builtin_memcpy(wh, &wv, 16);

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m >= M) break;
            const uint4 xv = reinterpret_cast<const uint4*>(X_f16 + (int64_t)m * K)[k8];
            half2_t xh[4];
            __builtin_memcpy(xh, &xv, 16);
            float a = acc[m];
            a = __builtin_amdgcn_fdot2(xh[0], wh[0], a, false);
            a = __builtin_amdgcn_fdot2(xh[1], wh[1], a, false);
            a = __builtin_amdgcn_fdot2(xh[2], wh[2], a, false);
            a = __builtin_amdgcn_fdot2(xh[3], wh[3], a, false);
            acc[m] = a;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m >= M) break;
        float a = acc[m];
        a += __shfl_xor(a, 16, 32);
        a += __shfl_xor(a,  8, 32);
        a += __shfl_xor(a,  4, 32);
        a += __shfl_xor(a,  2, 32);
        a += __shfl_xor(a,  1, 32);
        if (lane == 0) logits[(int64_t)m * E + e] = a;
    }
}

__global__ __launch_bounds__(128) void k_router_wmma_f16(
    const uint16_t* __restrict__ A, // [M, K]
    const uint16_t* __restrict__ B, // [N, K]
    float*          __restrict__ C, // [M, N]
    int M, int N, int K)
{
    constexpr int BM = 32, BN = 64, BK = 32;
    __shared__ alignas(16) _Float16 sA[BM][BK + 8];
    __shared__ alignas(16) _Float16 sB[BN][BK + 8];

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1)  * 32;

    float8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            uint4 v = (m0 + r < M)
                ? *reinterpret_cast<const uint4*>(A + (int64_t)(m0 + r) * K + k0 + c)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sA[r][c]) = v;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + (tid >> 2);
            const int c = (tid & 3) << 3;
            uint4 v = (n0 + r < N)
                ? *reinterpret_cast<const uint4*>(B + (int64_t)(n0 + r) * K + k0 + c)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[r][c]) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            half16_t af  = strix::load_half16(&sA[wm + lane16][kk]);
            half16_t bf0 = strix::load_half16(&sB[wn + lane16][kk]);
            half16_t bf1 = strix::load_half16(&sB[wn + 16 + lane16][kk]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = m0 + wm + i * 2 + half_w;
        if (gm < M) {
            const int gn0 = n0 + wn + lane16;
            const int gn1 = gn0 + 16;
            if (gn0 < N) C[(int64_t)gm * N + gn0] = acc0[i];
            if (gn1 < N) C[(int64_t)gm * N + gn1] = acc1[i];
        }
    }
}

static __device__ __forceinline__ bool better_expert(float s_a, int32_t i_a, float s_b, int32_t i_b) {
    // NaN never beats a finite score; finite beats -INF; ties broken deterministically by smaller index.
    const bool a_nan = isnan(s_a);
    const bool b_nan = isnan(s_b);
    if (a_nan != b_nan) return !a_nan;
    if (s_a != s_b) return s_a > s_b;
    return i_a < i_b;
}

__global__ __launch_bounds__(256) void k_router_topk10(
    const float* __restrict__ logits,      // [n, E]
    const float* __restrict__ exp_probs_b, // [E]
    int32_t*     __restrict__ out_ids,     // [n, top_k]
    float*       __restrict__ out_weights, // [n, top_k]
    int num_experts,
    int top_k,
    float weight_scale)
{
    const int it   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const float* lrow = logits + (int64_t)it * num_experts;
    float p0 = 0.0f, s0 = -INFINITY;
    float p1 = 0.0f, s1 = -INFINITY;
    int32_t id0 = (tid < num_experts) ? tid : 0x7FFFFFFF;
    int32_t id1 = (tid + 256 < num_experts) ? (tid + 256) : 0x7FFFFFFF;
    if (id0 < num_experts) {
        p0 = 1.0f / (1.0f + expf(-lrow[id0]));
        s0 = p0 + exp_probs_b[id0];
        if (!isfinite(s0)) s0 = -INFINITY;
    }
    if (id1 < num_experts) {
        p1 = 1.0f / (1.0f + expf(-lrow[id1]));
        s1 = p1 + exp_probs_b[id1];
        if (!isfinite(s1)) s1 = -INFINITY;
    }

    __shared__ float   sm_score[8];
    __shared__ float   sm_prob[8];
    __shared__ int32_t sm_idx[8];
    __shared__ int32_t chosen_ids[16];
    __shared__ float   chosen_probs[16];

    for (int k = 0; k < top_k; ++k) {
        float   bs = s0;
        float   bp = p0;
        int32_t bi = id0;
        if (id1 < num_experts && better_expert(s1, id1, bs, bi)) {
            bs = s1; bp = p1; bi = id1;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   os = __shfl_xor(bs, off, 32);
            float   op = __shfl_xor(bp, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (better_expert(os, oi, bs, bi)) {
                bs = os; bp = op; bi = oi;
            }
        }
        if (lane == 0) {
            sm_score[wave] = bs;
            sm_prob[wave]  = bp;
            sm_idx[wave]   = bi;
        }
        __syncthreads();

        if (wave == 0) {
            float   ws = (lane < 8) ? sm_score[lane] : -INFINITY;
            float   wp = (lane < 8) ? sm_prob[lane]  : 0.0f;
            int32_t wi = (lane < 8) ? sm_idx[lane]   : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   os = __shfl_xor(ws, off, 32);
                float   op = __shfl_xor(wp, off, 32);
                int32_t oi = __shfl_xor(wi, off, 32);
                if (better_expert(os, oi, ws, wi)) {
                    ws = os; wp = op; wi = oi;
                }
            }
            if (lane == 0) {
                chosen_ids[k]   = wi;
                chosen_probs[k] = wp;
            }
        }
        __syncthreads();

        const int32_t winner = chosen_ids[k];
        if (id0 == winner) { s0 = -INFINITY; id0 = 0x7FFFFFFF; }
        if (id1 == winner) { s1 = -INFINITY; id1 = 0x7FFFFFFF; }
    }

    if (tid < top_k) {
        float sum = 0.0f;
        for (int j = 0; j < top_k; ++j) sum += chosen_probs[j];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        out_ids[(int64_t)it * top_k + tid]     = chosen_ids[tid];
        out_weights[(int64_t)it * top_k + tid] = (chosen_probs[tid] / denom) * weight_scale;
    }
}

// ============================================================================
// 12. Small-N F32 GEMM with output scale (e.g. indexer.proj: N=4, K=3072)
// ============================================================================

__global__ __launch_bounds__(128) void k_f32_gemm_small_scale(
    const float* __restrict__ A,
    const float* __restrict__ W,
    float*       __restrict__ C,
    int M, int N, int K, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (n >= N || m >= M) return;

    const float4* ap = reinterpret_cast<const float4*>(A + (int64_t)m * K);
    const float4* wp = reinterpret_cast<const float4*>(W + (int64_t)n * K);
    const int K4 = K >> 2;

    float acc = 0.0f;
    for (int k4 = lane; k4 < K4; k4 += 32) {
        float4 a = ap[k4];
        float4 w = wp[k4];
        acc = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(a.z, w.z, fmaf(a.w, w.w, acc))));
    }
    acc += __shfl_xor(acc, 16, 32);
    acc += __shfl_xor(acc,  8, 32);
    acc += __shfl_xor(acc,  4, 32);
    acc += __shfl_xor(acc,  2, 32);
    acc += __shfl_xor(acc,  1, 32);
    if (lane == 0) C[(int64_t)m * N + n] = acc * scale;
}

// ============================================================================
// 13. Elementwise Add (in-place safe!) and 2-way Concat (F32 -> F16)
// ============================================================================

__global__ void k_add_f32(
    const float* a,
    const float* b,
    float*       dst,
    int64_t n4)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 av = reinterpret_cast<const float4*>(a)[i];
    const float4 bv = reinterpret_cast<const float4*>(b)[i];
    reinterpret_cast<float4*>(dst)[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
}

__global__ void k_concat_f32_to_f16(
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint16_t*    __restrict__ out_f16,
    int n_tokens,
    int dim)
{
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    const int dim4 = dim >> 2;
    if (i4 >= dim4 || it >= n_tokens) return;

    const float4 av = reinterpret_cast<const float4*>(a)[(int64_t)it * dim4 + i4];
    const float4 bv = reinterpret_cast<const float4*>(b)[(int64_t)it * dim4 + i4];
    uint16_t* dst = out_f16 + (int64_t)it * (2 * dim);
    store_f16x4(dst + (i4 << 2),       av);
    store_f16x4(dst + dim + (i4 << 2), bv);
}

// ============================================================================
// 14. Batched GDP verify commit (1 launch for all 32 GDP layers!)
// ============================================================================

__global__ void k_commit_gdp_all(
    float* const*       __restrict__ rec_dsts,
    const float* const* __restrict__ rec_hists,
    float* const*       __restrict__ conv_dsts,
    const float* const* __restrict__ conv_hists,
    int accept_idx,
    int conv_hist_stride)
{
    constexpr int REC_ELEMS = 24 * 64 * 128;
    constexpr int CHANNELS  = 16896;

    const int layer = blockIdx.y;
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;

    const int rec4 = REC_ELEMS >> 2;
    if (tid < rec4) {
        const int h   = tid / (64 * 32);
        const int rem = tid % (64 * 32);
        const float4* src = reinterpret_cast<const float4*>(rec_hists[layer] + (int64_t)accept_idx * REC_ELEMS);
        float4*       dst = reinterpret_cast<float4*>(rec_dsts[layer]);
        dst[(int64_t)h * (128 * 32) + rem] = src[(int64_t)h * (64 * 32) + rem];
    }

    if (tid < CHANNELS) {
        const float* csrc = conv_hists[layer] + (int64_t)tid * conv_hist_stride + (accept_idx + 1);
        float*       cdst = conv_dsts[layer]  + (int64_t)tid * 3;
        cdst[0] = csrc[0];
        cdst[1] = csrc[1];
        cdst[2] = csrc[2];
    }
}

// ============================================================================
// 15. Minimum-MSE Q8_0 (preshuf) -> MXFP4 (preshuf) quantizer for MTP head
//     Evaluates e-1, e, e+1 per 32-element block and selects min squared error!
// ============================================================================

static __device__ __forceinline__ uint8_t f32_to_e2m1(float v, float& qval) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    float qm;
    if      (a < 0.25f) { mag = 0u; qm = 0.0f; }
    else if (a < 0.75f) { mag = 1u; qm = 0.5f; }
    else if (a < 1.25f) { mag = 2u; qm = 1.0f; }
    else if (a < 1.75f) { mag = 3u; qm = 1.5f; }
    else if (a < 2.50f) { mag = 4u; qm = 2.0f; }
    else if (a < 3.50f) { mag = 5u; qm = 3.0f; }
    else if (a < 5.00f) { mag = 6u; qm = 4.0f; }
    else                { mag = 7u; qm = 6.0f; }
    qval = (v < 0.0f) ? -qm : qm;
    return (uint8_t)(sign | mag);
}

__global__ void k_q8_preshuf_to_mxfp4_preshuf(
    const int8_t*   __restrict__ in_q,
    const uint16_t* __restrict__ in_d,
    uint8_t*        __restrict__ out_q,
    uint8_t*        __restrict__ out_e,
    int64_t total_blocks)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const float d = __half2float(__ushort_as_half(in_d[idx]));
    const int8_t* qs = in_q + idx * 32;

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = (float)qs[j] * d;
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    uint8_t best_e = 0;
    float   best_inv = 0.0f;
    if (amax > 0.0f) {
        const float target = amax * (1.0f / 6.0f);
        const int base_e = (int)(__float_as_uint(target) >> 23);
        float best_err = INFINITY;
        for (int de = -1; de <= 1; ++de) {
            int ce = base_e + de;
            if (ce < 1)   ce = 1;
            if (ce > 254) ce = 254;
            const float sc  = __uint_as_float((uint32_t)ce << 23);
            const float inv = 1.0f / sc;
            float err = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float qm;
                (void)f32_to_e2m1(vals[j] * inv, qm);
                const float diff = vals[j] - qm * sc;
                err = fmaf(diff, diff, err);
            }
            if (err < best_err) {
                best_err = err;
                best_e   = (uint8_t)ce;
                best_inv = inv;
            }
        }
    }

    uint8_t* dst = out_q + idx * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float dummy;
        uint8_t n0 = f32_to_e2m1(vals[2 * j]     * best_inv, dummy);
        uint8_t n1 = f32_to_e2m1(vals[2 * j + 1] * best_inv, dummy);
        dst[j] = (uint8_t)(n0 | (n1 << 4));
    }
    out_e[idx] = best_e;
}

} // namespace strix_nano

// ============================================================================
// C ABI Entry Points
// ============================================================================

extern "C" {

hipError_t strix_nano_embed_q8_hc3(
    const int8_t* embd_q, const uint16_t* embd_d, const int32_t* ids,
    void* out_h, int n_tokens, int dim, int out_bf16, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!embd_q || !embd_d || !ids || !out_h || dim <= 0 || (dim & 31) != 0) return hipErrorInvalidValue;
    dim3 blk(256, 1, 1);
    dim3 grd(((dim >> 2) + 255) / 256, n_tokens, 1);
    if (out_bf16) {
        hipLaunchKernelGGL((strix_nano::k_embed_q8_hc3<true>), grd, blk, 0, stream,
                           embd_q, embd_d, ids, out_h, n_tokens, dim);
    } else {
        hipLaunchKernelGGL((strix_nano::k_embed_q8_hc3<false>), grd, blk, 0, stream,
                           embd_q, embd_d, ids, out_h, n_tokens, dim);
    }
    return hipGetLastError();
}

hipError_t strix_nano_embed_f32_hc3(
    const float* embd_f32, void* out_h, int n_tokens, int dim, int out_bf16, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!embd_f32 || !out_h || dim <= 0 || (dim & 3) != 0) return hipErrorInvalidValue;
    dim3 blk(256, 1, 1);
    dim3 grd(((dim >> 2) + 255) / 256, n_tokens, 1);
    if (out_bf16) {
        hipLaunchKernelGGL((strix_nano::k_embed_f32_hc3<true>), grd, blk, 0, stream,
                           embd_f32, out_h, n_tokens, dim);
    } else {
        hipLaunchKernelGGL((strix_nano::k_embed_f32_hc3<false>), grd, blk, 0, stream,
                           embd_f32, out_h, n_tokens, dim);
    }
    return hipGetLastError();
}

hipError_t strix_nano_q8_0_get_rows(
    const int8_t* embd_q, const uint16_t* embd_d, const int32_t* ids,
    float* out_f32, int n_tokens, int dim, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!embd_q || !embd_d || !ids || !out_f32 || dim <= 0 || (dim & 31) != 0) return hipErrorInvalidValue;
    dim3 blk(256, 1, 1);
    dim3 grd(((dim >> 2) + 255) / 256, n_tokens, 1);
    hipLaunchKernelGGL(strix_nano::k_q8_0_get_rows, grd, blk, 0, stream,
                       embd_q, embd_d, ids, out_f32, n_tokens, dim);
    return hipGetLastError();
}

hipError_t strix_nano_hc_pre_rms_norm(
    const void* x, const float* hc_rw, const float* norm_w,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, int dim, float eps, int in_is_bf16, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!x || !norm_w || (!out_f32 && !out_f16) || dim <= 0 || (dim & 3) != 0 || dim > 8192) return hipErrorInvalidValue;
    if (!hc_rw && in_is_bf16) return hipErrorInvalidValue;

    dim3 grd(n_tokens, 1, 1);
    dim3 blk(256, 1, 1);
    const bool has_hc = (hc_rw != nullptr);
    const bool wf32   = (out_f32 != nullptr);
    const bool wf16   = (out_f16 != nullptr);
    const int  dim4   = dim >> 2;

    #define LAUNCH_HC_RMS(MI, HC, BF, F32, F16) \
        hipLaunchKernelGGL((strix_nano::k_hc_pre_rms_norm<MI, HC, BF, F32, F16>), \
                           grd, blk, 0, stream, x, hc_rw, norm_w, out_f32, out_f16, dim, eps)

    #define DISPATCH_OUTS(MI, HC, BF) do { \
        if (wf32 && wf16)      LAUNCH_HC_RMS(MI, HC, BF, true,  true); \
        else if (wf32)         LAUNCH_HC_RMS(MI, HC, BF, true,  false); \
        else                   LAUNCH_HC_RMS(MI, HC, BF, false, true); \
    } while (0)

    if (dim4 <= 768) {
        if (has_hc && in_is_bf16)      DISPATCH_OUTS(3, true,  true);
        else if (has_hc)               DISPATCH_OUTS(3, true,  false);
        else                           DISPATCH_OUTS(3, false, false);
    } else {
        if (has_hc && in_is_bf16)      DISPATCH_OUTS(8, true,  true);
        else if (has_hc)               DISPATCH_OUTS(8, true,  false);
        else                           DISPATCH_OUTS(8, false, false);
    }
    #undef DISPATCH_OUTS
    #undef LAUNCH_HC_RMS
    return hipGetLastError();
}

hipError_t strix_nano_hc_post(
    const float* upd, const float* upd2, const void* res, const float* ww, const float* mw,
    void* dst, int n_tokens, int dim, int is_bf16, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!upd || !res || !ww || !mw || !dst || dim <= 0 || (dim & 3) != 0) return hipErrorInvalidValue;
    dim3 blk(256, 1, 1);
    dim3 grd(((dim >> 2) + 255) / 256, n_tokens, 1);
    if (is_bf16 && upd2) {
        hipLaunchKernelGGL((strix_nano::k_hc_post<true, true>), grd, blk, 0, stream, upd, upd2, res, ww, mw, dst, n_tokens, dim);
    } else if (is_bf16) {
        hipLaunchKernelGGL((strix_nano::k_hc_post<true, false>), grd, blk, 0, stream, upd, nullptr, res, ww, mw, dst, n_tokens, dim);
    } else if (upd2) {
        hipLaunchKernelGGL((strix_nano::k_hc_post<false, true>), grd, blk, 0, stream, upd, upd2, res, ww, mw, dst, n_tokens, dim);
    } else {
        hipLaunchKernelGGL((strix_nano::k_hc_post<false, false>), grd, blk, 0, stream, upd, nullptr, res, ww, mw, dst, n_tokens, dim);
    }
    return hipGetLastError();
}

hipError_t strix_nano_hc_post_pre_rms(
    const float* upd, const float* upd2, const void* res, const float* ww, const float* mw,
    void* dst,
    const float* next_rw, const float* next_nw, float* next_f32, uint16_t* next_f16,
    const float* short_rw, const float* short_nw, uint16_t* short_f16,
    int n_tokens, int dim, float eps, int is_bf16, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!upd || !res || !ww || !mw || !dst || !next_rw || !next_nw || !next_f16 ||
        res == dst || dim <= 0 || (dim & 3) != 0 || dim > 3072) {
        return hipErrorInvalidValue;
    }
    const bool has_s = (short_rw != nullptr || short_nw != nullptr || short_f16 != nullptr);
    if (has_s && (!short_rw || !short_nw || !short_f16)) return hipErrorInvalidValue;

    dim3 grd(n_tokens, 1, 1);
    dim3 blk(256, 1, 1);
    const bool u2  = (upd2 != nullptr);
    const bool n32 = (next_f32 != nullptr);

    #define LAUNCH_HCPPR(BF, U2, N32, SH) \
        hipLaunchKernelGGL((strix_nano::k_hc_post_pre_rms<BF, U2, N32, SH>), grd, blk, 0, stream, \
                           upd, upd2, res, ww, mw, dst, next_rw, next_nw, next_f32, next_f16, \
                           short_rw, short_nw, short_f16, dim, eps)
    #define DISP_SH(BF, U2, N32) do { \
        if (has_s) LAUNCH_HCPPR(BF, U2, N32, true); \
        else       LAUNCH_HCPPR(BF, U2, N32, false); \
    } while (0)
    #define DISP_N32(BF, U2) do { \
        if (n32) DISP_SH(BF, U2, true); \
        else     DISP_SH(BF, U2, false); \
    } while (0)
    #define DISP_U2(BF) do { \
        if (u2) DISP_N32(BF, true); \
        else    DISP_N32(BF, false); \
    } while (0)

    if (is_bf16) DISP_U2(true);
    else         DISP_U2(false);

    #undef DISP_U2
    #undef DISP_N32
    #undef DISP_SH
    #undef LAUNCH_HCPPR
    return hipGetLastError();
}

hipError_t strix_nano_ssm_conv_silu_qkv(
    const float* qkv, float* conv_state, float* conv_hist, const float* conv_w,
    float* q0_out, float* k_out, float* v_out,
    int n_tokens, int conv_hist_stride, int verify_mode, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!qkv || !conv_state || !conv_w || !q0_out || !k_out || !v_out) return hipErrorInvalidValue;
    if (verify_mode && (!conv_hist || conv_hist_stride < 3 + n_tokens)) return hipErrorInvalidValue;

    dim3 grd1(16896 / 256, (n_tokens + 31) / 32, 1);
    dim3 blk1(64, 1, 1);
    hipLaunchKernelGGL((strix_nano::k_ssm_conv_silu_qkv<false>), grd1, blk1, 0, stream,
                       qkv, conv_state, conv_w, q0_out, k_out, v_out, n_tokens);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    dim3 grd2(16896 / 128, 1, 1);
    dim3 blk2(128, 1, 1);
    hipLaunchKernelGGL(strix_nano::k_ssm_conv_store_state, grd2, blk2, 0, stream,
                       qkv, conv_state, conv_hist, n_tokens, conv_hist_stride, verify_mode);
    return hipGetLastError();
}

hipError_t strix_nano_ssm_conv_silu_qkv_f16(
    const float* qkv, float* conv_state, const float* conv_w,
    uint16_t* q0_out_f16, uint16_t* k_out_f16, float* v_out_f32,
    int n_tokens, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!qkv || !conv_state || !conv_w || !q0_out_f16 || !k_out_f16 || !v_out_f32) return hipErrorInvalidValue;

    dim3 grd1(16896 / 256, (n_tokens + 31) / 32, 1);
    dim3 blk1(64, 1, 1);
    hipLaunchKernelGGL((strix_nano::k_ssm_conv_silu_qkv<true>), grd1, blk1, 0, stream,
                       qkv, conv_state, conv_w, q0_out_f16, k_out_f16, v_out_f32, n_tokens);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    dim3 grd2(16896 / 128, 1, 1);
    dim3 blk2(128, 1, 1);
    hipLaunchKernelGGL(strix_nano::k_ssm_conv_store_state, grd2, blk2, 0, stream,
                       qkv, conv_state, nullptr, n_tokens, 0, 0);
    return hipGetLastError();
}

hipError_t strix_nano_gdn_prep_gb(
    const float* gab, const float* dt_bias, const float* ssm_a,
    float* g_out, float* b_out, int n_tokens, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!gab || !dt_bias || !ssm_a || !g_out || !b_out) return hipErrorInvalidValue;
    int total = n_tokens * 24;
    hipLaunchKernelGGL(strix_nano::k_gdn_prep_gb,
                       dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream,
                       gab, dt_bias, ssm_a, g_out, b_out, n_tokens);
    return hipGetLastError();
}

hipError_t strix_nano_gdn(
    const float* q0, const float* k, const float* v, const float* g, const float* b,
    float* rec_state, float* rec_hist, float* y_out,
    int n_tokens, int verify_mode, int force_path, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!q0 || !k || !v || !g || !b || !rec_state || !y_out) return hipErrorInvalidValue;
    if (verify_mode && !rec_hist) return hipErrorInvalidValue;
    if (force_path < 0 || force_path > 2) return hipErrorInvalidValue;

    const bool use_wmma = !verify_mode && (force_path == 2 || (force_path == 0 && n_tokens * 3 >= 128));
    if (use_wmma) {
        hipLaunchKernelGGL((strix_nano::k_gdn_wmma_c32_v32<false>),
                           dim3(48, 1, 1), dim3(32, 8, 1), 0, stream,
                           q0, k, v, g, b, rec_state, y_out, n_tokens);
    } else if (verify_mode) {
        hipLaunchKernelGGL((strix_nano::k_gdn_recurrent<true>),
                           dim3(24, 4, 1), dim3(32, 4, 1), 0, stream,
                           q0, k, v, g, b, rec_state, rec_hist, y_out, n_tokens);
    } else {
        hipLaunchKernelGGL((strix_nano::k_gdn_recurrent<false>),
                           dim3(24, 4, 1), dim3(32, 4, 1), 0, stream,
                           q0, k, v, g, b, rec_state, nullptr, y_out, n_tokens);
    }
    return hipGetLastError();
}

hipError_t strix_nano_gdn_f16(
    const uint16_t* q0_f16, const uint16_t* k_f16, const float* v, const float* g, const float* b,
    float* rec_state, float* y_out, int n_tokens, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!q0_f16 || !k_f16 || !v || !g || !b || !rec_state || !y_out) return hipErrorInvalidValue;
    hipLaunchKernelGGL((strix_nano::k_gdn_wmma_c32_v32<true>),
                       dim3(48, 1, 1), dim3(32, 8, 1), 0, stream,
                       q0_f16, k_f16, v, g, b, rec_state, y_out, n_tokens);
    return hipGetLastError();
}

hipError_t strix_nano_silu_mul_rms_norm(
    const float* gab, const float* y, const float* norm_w,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, float eps, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!gab || !y || !norm_w || (!out_f32 && !out_f16)) return hipErrorInvalidValue;
    dim3 grd((24 * n_tokens + 3) / 4, 1, 1);
    dim3 blk(128, 1, 1);
    if (out_f32 && out_f16) {
        hipLaunchKernelGGL((strix_nano::k_silu_mul_rms_norm_hd64<true, true>), grd, blk, 0, stream,
                           gab, y, norm_w, out_f32, out_f16, n_tokens, eps);
    } else if (out_f32) {
        hipLaunchKernelGGL((strix_nano::k_silu_mul_rms_norm_hd64<true, false>), grd, blk, 0, stream,
                           gab, y, norm_w, out_f32, nullptr, n_tokens, eps);
    } else {
        hipLaunchKernelGGL((strix_nano::k_silu_mul_rms_norm_hd64<false, true>), grd, blk, 0, stream,
                           gab, y, norm_w, nullptr, out_f16, n_tokens, eps);
    }
    return hipGetLastError();
}

hipError_t strix_nano_layer_norm_affine(
    const float* x, const float* w, const float* b,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, int dim, float eps, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!x || !w || !b || (!out_f32 && !out_f16) || dim <= 0 || (dim & 3) != 0 || dim > 8192) return hipErrorInvalidValue;

    if (dim == 128) {
        dim3 grd((n_tokens + 3) / 4, 1, 1);
        dim3 blk(128, 1, 1);
        if (out_f32 && out_f16)
            hipLaunchKernelGGL((strix_nano::k_layer_norm_affine_128<true, true>), grd, blk, 0, stream, x, w, b, out_f32, out_f16, n_tokens, eps);
        else if (out_f32)
            hipLaunchKernelGGL((strix_nano::k_layer_norm_affine_128<true, false>), grd, blk, 0, stream, x, w, b, out_f32, nullptr, n_tokens, eps);
        else
            hipLaunchKernelGGL((strix_nano::k_layer_norm_affine_128<false, true>), grd, blk, 0, stream, x, w, b, nullptr, out_f16, n_tokens, eps);
        return hipGetLastError();
    }

    dim3 grd(n_tokens, 1, 1);
    dim3 blk(256, 1, 1);
    const int dim4 = dim >> 2;
    #define DISPATCH_LN(MI) do { \
        if (out_f32 && out_f16) \
            hipLaunchKernelGGL((strix_nano::k_layer_norm_affine<MI, true, true>), grd, blk, 0, stream, x, w, b, out_f32, out_f16, dim, eps); \
        else if (out_f32) \
            hipLaunchKernelGGL((strix_nano::k_layer_norm_affine<MI, true, false>), grd, blk, 0, stream, x, w, b, out_f32, nullptr, dim, eps); \
        else \
            hipLaunchKernelGGL((strix_nano::k_layer_norm_affine<MI, false, true>), grd, blk, 0, stream, x, w, b, nullptr, out_f16, dim, eps); \
    } while (0)

    if (dim4 <= 256)      DISPATCH_LN(1);
    else if (dim4 <= 768) DISPATCH_LN(3);
    else                  DISPATCH_LN(8);
    #undef DISPATCH_LN
    return hipGetLastError();
}

hipError_t strix_nano_moe_reduce_rms_norm(
    const float* route_out, const float* weights, const float* norm_w,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, int dim, int top_k, float eps, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!route_out || !weights || !norm_w || (!out_f32 && !out_f16)) return hipErrorInvalidValue;
    if (dim <= 0 || (dim & 3) != 0 || dim > 1024 || top_k <= 0 || top_k > 16) return hipErrorInvalidValue;

    dim3 grd(n_tokens, 1, 1);
    dim3 blk(256, 1, 1);
    #define DISPATCH_MR(MTK) do { \
        if (out_f32 && out_f16) \
            hipLaunchKernelGGL((strix_nano::k_moe_reduce_rms_norm<MTK, true, true>), grd, blk, 0, stream, route_out, weights, norm_w, out_f32, out_f16, dim, top_k, eps); \
        else if (out_f32) \
            hipLaunchKernelGGL((strix_nano::k_moe_reduce_rms_norm<MTK, true, false>), grd, blk, 0, stream, route_out, weights, norm_w, out_f32, nullptr, dim, top_k, eps); \
        else \
            hipLaunchKernelGGL((strix_nano::k_moe_reduce_rms_norm<MTK, false, true>), grd, blk, 0, stream, route_out, weights, norm_w, nullptr, out_f16, dim, top_k, eps); \
    } while (0)

    if (top_k <= 10) DISPATCH_MR(10);
    else             DISPATCH_MR(16);
    #undef DISPATCH_MR
    return hipGetLastError();
}

hipError_t strix_nano_kv_append_f16(
    const float* k_f32, const float* v_f32,
    uint16_t* key_cache, uint16_t* val_cache,
    int n_tokens, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!k_f32 || !v_f32 || !key_cache || !val_cache) return hipErrorInvalidValue;
    int64_t total4 = (int64_t)n_tokens * 64;
    hipLaunchKernelGGL(strix_nano::k_kv_append_f16,
                       dim3((unsigned)((total4 + 255) / 256), 1, 1), dim3(256, 1, 1), 0, stream,
                       k_f32, v_f32, key_cache, val_cache, n_tokens);
    return hipGetLastError();
}

hipError_t strix_nano_router_f16_topk(
    const uint16_t* X_f16, const uint16_t* W_f16, const float* exp_probs_b,
    float* logits_ws, int32_t* out_ids, float* out_weights,
    int n_tokens, int num_experts, int K, int top_k, float weight_scale,
    hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!X_f16 || !W_f16 || !exp_probs_b || !logits_ws || !out_ids || !out_weights) return hipErrorInvalidValue;
    if (num_experts <= 0 || num_experts > 512 || K <= 0 || (K & 31) != 0 ||
        top_k <= 0 || top_k > 16 || top_k > num_experts) return hipErrorInvalidValue;

    if (n_tokens <= 6) {
        dim3 grd((num_experts + 7) / 8, 1, 1);
        dim3 blk(256, 1, 1);
        switch (n_tokens) {
            case 1: hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<1>), grd, blk, 0, stream, X_f16, W_f16, logits_ws, 1, num_experts, K); break;
            case 2: hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<2>), grd, blk, 0, stream, X_f16, W_f16, logits_ws, 2, num_experts, K); break;
            case 3: hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<3>), grd, blk, 0, stream, X_f16, W_f16, logits_ws, 3, num_experts, K); break;
            case 4: hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<4>), grd, blk, 0, stream, X_f16, W_f16, logits_ws, 4, num_experts, K); break;
            case 5: hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<5>), grd, blk, 0, stream, X_f16, W_f16, logits_ws, 5, num_experts, K); break;
            default: hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<6>), grd, blk, 0, stream, X_f16, W_f16, logits_ws, 6, num_experts, K); break;
        }
    } else if (n_tokens <= 16) {
        for (int m0 = 0; m0 < n_tokens; m0 += 6) {
            const int mc = min(6, n_tokens - m0);
            dim3 grd((num_experts + 7) / 8, 1, 1);
            hipLaunchKernelGGL((strix_nano::k_router_gemv_f16_multi<6>), grd, dim3(256), 0, stream,
                               X_f16 + (int64_t)m0 * K, W_f16, logits_ws + (int64_t)m0 * num_experts, mc, num_experts, K);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
    } else {
        dim3 grd((num_experts + 63) / 64, (n_tokens + 31) / 32, 1);
        dim3 blk(128, 1, 1);
        hipLaunchKernelGGL(strix_nano::k_router_wmma_f16, grd, blk, 0, stream,
                           X_f16, W_f16, logits_ws, n_tokens, num_experts, K);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(strix_nano::k_router_topk10,
                       dim3(n_tokens, 1, 1), dim3(256, 1, 1), 0, stream,
                       logits_ws, exp_probs_b, out_ids, out_weights, num_experts, top_k, weight_scale);
    return hipGetLastError();
}

hipError_t strix_nano_f32_gemm_small_scale(
    const float* A, const float* W, float* C,
    int M, int N, int K, float scale, hipStream_t stream)
{
    if (M <= 0 || N <= 0) return hipSuccess;
    if (!A || !W || !C || K <= 0 || (K & 3) != 0) return hipErrorInvalidValue;
    dim3 grd((N + 3) / 4, M, 1);
    dim3 blk(128, 1, 1);
    hipLaunchKernelGGL(strix_nano::k_f32_gemm_small_scale, grd, blk, 0, stream,
                       A, W, C, M, N, K, scale);
    return hipGetLastError();
}

hipError_t strix_nano_add_f32(
    const float* a, const float* b, float* dst, int64_t n_elems, hipStream_t stream)
{
    if (n_elems <= 0) return hipSuccess;
    if (!a || !b || !dst || (n_elems & 3) != 0) return hipErrorInvalidValue;
    int64_t n4 = n_elems >> 2;
    hipLaunchKernelGGL(strix_nano::k_add_f32,
                       dim3((unsigned)((n4 + 255) / 256), 1, 1), dim3(256, 1, 1), 0, stream,
                       a, b, dst, n4);
    return hipGetLastError();
}

hipError_t strix_nano_concat_f32_to_f16(
    const float* a, const float* b, uint16_t* out_f16,
    int n_tokens, int dim, hipStream_t stream)
{
    if (n_tokens <= 0) return hipSuccess;
    if (!a || !b || !out_f16 || dim <= 0 || (dim & 3) != 0) return hipErrorInvalidValue;
    dim3 blk(256, 1, 1);
    dim3 grd(((dim >> 2) + 255) / 256, n_tokens, 1);
    hipLaunchKernelGGL(strix_nano::k_concat_f32_to_f16, grd, blk, 0, stream,
                       a, b, out_f16, n_tokens, dim);
    return hipGetLastError();
}

hipError_t strix_nano_commit_gdp_all(
    float* const* rec_dsts, const float* const* rec_hists,
    float* const* conv_dsts, const float* const* conv_hists,
    int n_gdp_layers, int accept_idx, int conv_hist_stride, hipStream_t stream)
{
    if (n_gdp_layers <= 0) return hipSuccess;
    if (!rec_dsts || !rec_hists || !conv_dsts || !conv_hists ||
        accept_idx < 0 || conv_hist_stride < accept_idx + 4) return hipErrorInvalidValue;
    constexpr int rec4 = (24 * 64 * 128) >> 2;
    dim3 grd((rec4 + 255) / 256, n_gdp_layers, 1);
    dim3 blk(256, 1, 1);
    hipLaunchKernelGGL(strix_nano::k_commit_gdp_all, grd, blk, 0, stream,
                       rec_dsts, rec_hists, conv_dsts, conv_hists, accept_idx, conv_hist_stride);
    return hipGetLastError();
}

hipError_t strix_nano_q8_preshuf_to_mxfp4_preshuf(
    const int8_t* in_q, const uint16_t* in_d,
    uint8_t* out_q, uint8_t* out_e,
    int64_t num_rows, int K, hipStream_t stream)
{
    if (num_rows <= 0) return hipSuccess;
    if (!in_q || !in_d || !out_q || !out_e || (num_rows & 15) != 0 || K <= 0 || (K & 31) != 0) return hipErrorInvalidValue;
    int64_t total_blocks = num_rows * (K >> 5);
    hipLaunchKernelGGL(strix_nano::k_q8_preshuf_to_mxfp4_preshuf,
                       dim3((unsigned)((total_blocks + 255) / 256), 1, 1), dim3(256, 1, 1), 0, stream,
                       in_q, in_d, out_q, out_e, total_blocks);
    return hipGetLastError();
}

} // extern "C"
