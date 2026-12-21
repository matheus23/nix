#include "strix_mx.h"
#include "common.cuh"

namespace {

template <typename TA, typename TC, int M_STATIC>
__global__ __launch_bounds__(128) void k_mxfp8_gemv(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    int M, int N, int K)
{
    __shared__ _Float16 lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        lut[i] = strix::decode_fp8_e4m3fn_to_fp16((uint8_t)i);
    }
    __syncthreads();

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + wave_id;
    if (n >= N) return;

    const int n_blocks_k = K >> 5;
    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < n_blocks_k; kb += 32) {
        int64_t bidx = (int64_t)n * n_blocks_k + kb;
        const float scale = strix::e8m0_to_fp32(W_e[bidx]);

        const uint8_t* wptr = W_q + bidx * 32;
        strix::uint4_t qlo = *reinterpret_cast<const strix::uint4_t*>(wptr);
        strix::uint4_t qhi = *reinterpret_cast<const strix::uint4_t*>(wptr + 16);

        uint8_t wb[32];
        __builtin_memcpy(wb, &qlo, 16);
        __builtin_memcpy(wb + 16, &qhi, 16);

        _Float16 wf[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) wf[i] = lut[wb[i]];

        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m >= M) break;
            const TA* a_ptr = A + (int64_t)m * K + k0;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) sum = fmaf((float)wf[i], (float)a_ptr[i], sum);
            acc[m] = fmaf(sum, scale, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m >= M) break;
        float v = acc[m];
        v += __shfl_xor(v, 16, 32);
        v += __shfl_xor(v, 8, 32);
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (lane == 0) C[(int64_t)m * N + n] = (TC)v;
    }
}

// v4 BK=64 XOR-Swizzled Single-Buffer OCP MXFP8 WMMA GEMM with 512B LDS E4M3FN LUT!
template <typename TA, typename TC, int WAVES_M, int WAVES_N, int WMT, int WNT>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_mxfp8_wmma_bk64_xor(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    int M, int N, int K)
{
    constexpr int BM = WAVES_M * WMT * 16;
    constexpr int BN = WAVES_N * WNT * 16;
    constexpr int BK = 64;
    constexpr int NTHREADS = WAVES_M * WAVES_N * 32;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int half_w  = lane >> 4;
    const int wm      = wave_id / WAVES_N;
    const int wn      = wave_id % WAVES_N;

    constexpr int GROUP_M = 8;
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int linear_id = blockIdx.y * grid_n + blockIdx.x;
    const int blocks_per_group = GROUP_M * grid_n;
    const int group_id = linear_id / blocks_per_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_m, GROUP_M);
    const int in_group = linear_id % blocks_per_group;
    const int tile_m = first_m + (in_group % group_size_m);
    const int tile_n = in_group / group_size_m;
    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;

    __shared__ _Float16 smem_lut[256];
    __shared__ _Float16 smem_A[BM * BK];
    __shared__ _Float16 smem_W[BN * BK];

    for (int i = tid; i < 256; i += NTHREADS) {
        smem_lut[i] = strix::decode_fp8_e4m3fn_to_fp16((uint8_t)i);
    }

    strix::float8_t acc[WMT][WNT];
    #pragma unroll
    for (int i = 0; i < WMT; ++i)
        #pragma unroll
        for (int j = 0; j < WNT; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blocks_k = K >> 5;
    const int num_ktiles = K / BK;
    const int k_start = (tile_n * 3 + tile_m) % num_ktiles;

    constexpr int A_ITERS = (BM * 8) / NTHREADS;
    constexpr int W_ITERS = (BN * 4) / NTHREADS;
    strix::uint4_t reg_A[A_ITERS];
    strix::uint4_t reg_W[W_ITERS];
    uint8_t        reg_E[W_ITERS];

    auto load_regs = [&](int kt) __attribute__((always_inline)) {
        const int k0 = kt * BK;
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            int row = idx >> 3;
            int c8  = idx & 7;
            int gm  = block_m + row;
            if (gm < M) {
                const TA* src = A + (int64_t)gm * K + k0 + (c8 << 3);
                if constexpr (sizeof(TA) == 2) {
                    reg_A[it] = *reinterpret_cast<const strix::uint4_t*>(src);
                } else {
                    float4 v0 = *reinterpret_cast<const float4*>(src);
                    float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                    _Float16 tmp[8] = {
                        (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                        (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
                    };
                    __builtin_memcpy(&reg_A[it], tmp, 16);
                }
            } else {
                reg_A[it] = {0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            int row = idx >> 2;
            int col = idx & 3;
            int gn  = block_n + row;
            if (gn < N) {
                int kb = (k0 >> 5) + (col >> 1);
                reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + (int64_t)gn * K + k0 + (col << 4));
                reg_E[it] = W_e[(int64_t)gn * n_blocks_k + kb];
            } else {
                reg_W[it] = {0, 0, 0, 0};
                reg_E[it] = 0;
            }
        }
    };

    auto commit_smem = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            *reinterpret_cast<strix::uint4_t*>(&smem_A[strix::swz8_bk64(idx >> 3, idx & 7)]) = reg_A[it];
        }
        #pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            int row = idx >> 2;
            int col = idx & 3;
            uint8_t wb[16];
            __builtin_memcpy(wb, &reg_W[it], 16);
            _Float16 ef = strix::e8m0_to_fp16(reg_E[it]);
            strix::half2_t e2 = {ef, ef};
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                strix::half2_t h[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    strix::half2_t p = {smem_lut[wb[part*8 + 2*k]], smem_lut[wb[part*8 + 2*k + 1]]};
                    h[k] = p * e2;
                }
                *reinterpret_cast<strix::uint4_t*>(&smem_W[strix::swz8_bk64(row, col * 2 + part)]) =
                    *reinterpret_cast<strix::uint4_t*>(h);
            }
        }
    };

    load_regs(k_start);
    __syncthreads(); // smem_lut ready
    commit_smem();
    __syncthreads();

    for (int step = 0; step < num_ktiles; ++step) {
        int kt = k_start + step; if (kt >= num_ktiles) kt -= num_ktiles;
        int next_kt = kt + 1;    if (next_kt >= num_ktiles) next_kt = 0;

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            strix::half16_t b_frag[WNT];
            #pragma unroll
            for (int nj = 0; nj < WNT; ++nj) {
                int row_w = (wn * WNT + nj) * 16 + lane16;
                strix::uint4_t lo = *reinterpret_cast<const strix::uint4_t*>(&smem_W[strix::swz8_bk64(row_w, kh * 2 + 0)]);
                strix::uint4_t hi = *reinterpret_cast<const strix::uint4_t*>(&smem_W[strix::swz8_bk64(row_w, kh * 2 + 1)]);
                __builtin_memcpy(&b_frag[nj], &lo, 16);
                __builtin_memcpy(reinterpret_cast<char*>(&b_frag[nj]) + 16, &hi, 16);
            }
            if (kh == 0 && step + 1 < num_ktiles) load_regs(next_kt);
            #pragma unroll
            for (int mi = 0; mi < WMT; ++mi) {
                int row_a = (wm * WMT + mi) * 16 + lane16;
                strix::uint4_t lo = *reinterpret_cast<const strix::uint4_t*>(&smem_A[strix::swz8_bk64(row_a, kh * 2 + 0)]);
                strix::uint4_t hi = *reinterpret_cast<const strix::uint4_t*>(&smem_A[strix::swz8_bk64(row_a, kh * 2 + 1)]);
                strix::half16_t a_frag;
                __builtin_memcpy(&a_frag, &lo, 16);
                __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &hi, 16);
                #pragma unroll
                for (int nj = 0; nj < WNT; ++nj)
                    acc[mi][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag[nj], acc[mi][nj]);
            }
        }

        if (step + 1 < num_ktiles) {
            __syncthreads();
            commit_smem();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < WMT; ++mi) {
        const int m_base = block_m + (wm * WMT + mi) * 16 + half_w;
        #pragma unroll
        for (int nj = 0; nj < WNT; ++nj) {
            const int gn = block_n + (wn * WNT + nj) * 16 + lane16;
            if (gn < N) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_base + 2 * r;
                    if (gm < M) C[(int64_t)gm * N + gn] = (TC)acc[mi][nj][r];
                }
            }
        }
    }
}

template <typename TA, typename TC>
hipError_t dispatch_mxfp8(
    const TA* A, const uint8_t* W_q, const uint8_t* W_e, TC* C,
    int M, int N, int K, hipStream_t stream)
{
    if (M <= 8 || (K % 64 != 0)) {
        dim3 grid((N + 3) / 4);
        dim3 block(128);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            const TA* a_sub = A + (int64_t)m0 * K;
            TC*       c_sub = C + (int64_t)m0 * N;
            if (mc == 1)      hipLaunchKernelGGL((k_mxfp8_gemv<TA, TC, 1>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
            else if (mc <= 4) hipLaunchKernelGGL((k_mxfp8_gemv<TA, TC, 4>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
            else              hipLaunchKernelGGL((k_mxfp8_gemv<TA, TC, 8>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
        return hipSuccess;
    }
    if (M <= 64) {
        constexpr int WM = 1, WN = 4, WMT = 4, WNT = 2;
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        hipLaunchKernelGGL((k_mxfp8_wmma_bk64_xor<TA, TC, WM, WN, WMT, WNT>),
                           grid, dim3(128), 0, stream, A, W_q, W_e, C, M, N, K);
    } else {
        constexpr int WM = 2, WN = 4, WMT = 4, WNT = 2;
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        hipLaunchKernelGGL((k_mxfp8_wmma_bk64_xor<TA, TC, WM, WN, WMT, WNT>),
                           grid, dim3(256), 0, stream, A, W_q, W_e, C, M, N, K);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t strix_mxfp8_gemm(
    const void*    A,
    strix_dtype_t  A_dtype,
    const uint8_t* W_q,
    const uint8_t* W_scale_e,
    void*          C,
    strix_dtype_t  C_dtype,
    int            M,
    int            N,
    int            K,
    hipStream_t    stream)
{
    if (M < 0 || N < 0 || K <= 0 || K % 32 != 0) return hipErrorInvalidValue;
    if (M == 0 || N == 0) return hipSuccess;
    if (!A || !W_q || !W_scale_e || !C) return hipErrorInvalidValue;
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F32) return dispatch_mxfp8((const _Float16*)A, W_q, W_scale_e, (float*)C, M, N, K, stream);
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F32) return dispatch_mxfp8((const float*)A, W_q, W_scale_e, (float*)C, M, N, K, stream);
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F16) return dispatch_mxfp8((const _Float16*)A, W_q, W_scale_e, (_Float16*)C, M, N, K, stream);
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F16) return dispatch_mxfp8((const float*)A, W_q, W_scale_e, (_Float16*)C, M, N, K, stream);
    return hipErrorInvalidValue;
}
