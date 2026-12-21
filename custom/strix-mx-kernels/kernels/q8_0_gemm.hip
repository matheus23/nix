#include "strix_mx.h"
#include "common.cuh"

namespace {

template <typename TA, typename TC, int M_STATIC>
__global__ __launch_bounds__(128) void k_q8_0_gemv(
    const TA*       __restrict__ A,
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    TC*             __restrict__ C,
    int M, int N, int K)
{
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
        _Float16 dh;
        __builtin_memcpy(&dh, &W_d[bidx], 2);
        const float scale = (float)dh;

        const int8_t* wptr = W_q + bidx * 32;
        strix::uint4_t qlo = *reinterpret_cast<const strix::uint4_t*>(wptr);
        strix::uint4_t qhi = *reinterpret_cast<const strix::uint4_t*>(wptr + 16);

        int8_t wv[32];
        __builtin_memcpy(wv, &qlo, 16);
        __builtin_memcpy(wv + 16, &qhi, 16);

        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m >= M) break;
            const TA* a_ptr = A + (int64_t)m * K + k0;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) sum = fmaf((float)wv[i], (float)a_ptr[i], sum);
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

// v4 BK=64 XOR-Swizzled 32KiB Single-Buffer Q8_0 WMMA GEMM (~33 TFLOP/s, zero F16 shadow weights!)
template <typename TA, typename TC, int WAVES_M, int WAVES_N, int WMT, int WNT>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_q8_0_wmma_bk64_xor(
    const TA*       __restrict__ A,
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    TC*             __restrict__ C,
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

    __shared__ _Float16 smem_A[BM * BK];
    __shared__ _Float16 smem_W[BN * BK];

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
    constexpr int W_ITERS = (BN * 4) / NTHREADS; // 4 x 16B per row = 64 int8
    strix::uint4_t reg_A[A_ITERS];
    strix::uint4_t reg_W[W_ITERS];
    _Float16       reg_D[W_ITERS];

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
                uint16_t raw = W_d[(int64_t)gn * n_blocks_k + kb];
                __builtin_memcpy(&reg_D[it], &raw, 2);
            } else {
                reg_W[it] = {0, 0, 0, 0};
                reg_D[it] = (_Float16)0.0f;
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
            strix::half2_t h0[4], h1[4];
            strix::decode_i8x16_to_half2x8(reg_W[it], reg_D[it], h0, h1);
            strix::store_half2x4(&smem_W[strix::swz8_bk64(row, col * 2 + 0)], h0);
            strix::store_half2x4(&smem_W[strix::swz8_bk64(row, col * 2 + 1)], h1);
        }
    };

    load_regs(k_start);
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
hipError_t dispatch_q8_0(
    const TA* A, const int8_t* W_q, const uint16_t* W_d, TC* C,
    int M, int N, int K, hipStream_t stream)
{
    if (M <= 8 || (K % 64 != 0)) {
        dim3 grid((N + 3) / 4);
        dim3 block(128);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            const TA* a_sub = A + (int64_t)m0 * K;
            TC*       c_sub = C + (int64_t)m0 * N;
            if (mc == 1)      hipLaunchKernelGGL((k_q8_0_gemv<TA, TC, 1>), grid, block, 0, stream, a_sub, W_q, W_d, c_sub, mc, N, K);
            else if (mc <= 4) hipLaunchKernelGGL((k_q8_0_gemv<TA, TC, 4>), grid, block, 0, stream, a_sub, W_q, W_d, c_sub, mc, N, K);
            else              hipLaunchKernelGGL((k_q8_0_gemv<TA, TC, 8>), grid, block, 0, stream, a_sub, W_q, W_d, c_sub, mc, N, K);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
        return hipSuccess;
    }
    if (M <= 64) {
        constexpr int WM = 1, WN = 4, WMT = 4, WNT = 2;
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        hipLaunchKernelGGL((k_q8_0_wmma_bk64_xor<TA, TC, WM, WN, WMT, WNT>),
                           grid, dim3(128), 0, stream, A, W_q, W_d, C, M, N, K);
    } else {
        constexpr int WM = 2, WN = 4, WMT = 4, WNT = 2;
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        hipLaunchKernelGGL((k_q8_0_wmma_bk64_xor<TA, TC, WM, WN, WMT, WNT>),
                           grid, dim3(256), 0, stream, A, W_q, W_d, C, M, N, K);
    }
    return hipGetLastError();
}

// ============================================================================
// Preshuffled 16x32 Q8_0 GEMV (decode M=1..8) + WMMA GEMM (~42.2 TFLOP/s!)
//   - Tile-aligned 16-row coalesced loads kill K=4096/12288 cache-set aliasing
//   - 0x6400 magic-FP16 v_perm_b32 unpack (bit-exact, 0 bit diffs vs (_Float16)i8)
//   - Optional fused softcap_relu_sqr epilogue for dense/shared-expert FFN Stage 1
// ============================================================================

template <typename TA, typename TC, int M_STATIC, bool OUT_SOFTCAP>
__global__ __launch_bounds__(128) void k_q8_0_gemv_preshuf(
    const TA*       __restrict__ A,
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    TC*             __restrict__ C,
    int M, int N, int K, float softcap_s)
{
    // 128 threads = 16 rows (r = tid & 15) x 8 K-slices (ks = tid >> 4)
    // All 16 lanes r=0..15 for a given ks live in the same wave32 half -> lockstep!
    const int r    = threadIdx.x & 15;
    const int ks   = threadIdx.x >> 4; // 0..7
    const int row  = blockIdx.x * 16 + r;
    const int nbk  = K >> 5;
    const int64_t row_tile = blockIdx.x;

    constexpr bool USE_SA = (sizeof(TA) == 4 && M_STATIC > 1);
    __shared__ strix::half2_t s_A[USE_SA ? 8 : 1][USE_SA ? M_STATIC : 1][USE_SA ? 16 : 1];

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    if (row < N) {
        for (int kb = ks; kb < nbk; kb += 8) {
            const int k0 = kb << 5;
            if constexpr (USE_SA) {
                // Cooperative 16-lane coalesced float2 load + pack into half2_t (16x fewer casts!)
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m >= M) break;
                    float2 av = *reinterpret_cast<const float2*>(A + (int64_t)m * K + k0 + 2 * r);
                    s_A[ks][m][r] = {(_Float16)av.x, (_Float16)av.y};
                }
                __builtin_amdgcn_wave_barrier();
            }

            int64_t tidx = (row_tile * nbk + kb) * 16 + r;
            _Float16 dh;
            uint16_t raw_d = W_d[tidx];
            __builtin_memcpy(&dh, &raw_d, 2);

            const int8_t* wptr = W_q + tidx * 32;
            strix::uint4_t qlo = *reinterpret_cast<const strix::uint4_t*>(wptr);
            strix::uint4_t qhi = *reinterpret_cast<const strix::uint4_t*>(wptr + 16);

            strix::half2_t w0[4], w1[4], w2[4], w3[4];
            strix::decode_i8x16_to_half2x8(qlo, dh, w0, w1);
            strix::decode_i8x16_to_half2x8(qhi, dh, w2, w3);

            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m >= M) break;
                strix::half2_t a_h[16];
                if constexpr (sizeof(TA) == 2) {
                    const TA* a_ptr = A + (int64_t)m * K + k0;
                    strix::uint4_t a0 = *reinterpret_cast<const strix::uint4_t*>(a_ptr);
                    strix::uint4_t a1 = *reinterpret_cast<const strix::uint4_t*>(a_ptr + 8);
                    strix::uint4_t a2 = *reinterpret_cast<const strix::uint4_t*>(a_ptr + 16);
                    strix::uint4_t a3 = *reinterpret_cast<const strix::uint4_t*>(a_ptr + 24);
                    __builtin_memcpy(&a_h[0],  &a0, 16);
                    __builtin_memcpy(&a_h[4],  &a1, 16);
                    __builtin_memcpy(&a_h[8],  &a2, 16);
                    __builtin_memcpy(&a_h[12], &a3, 16);
                } else if constexpr (USE_SA) {
                    const strix::uint4_t* sa = reinterpret_cast<const strix::uint4_t*>(&s_A[ks][m][0]);
                    strix::uint4_t a0 = sa[0];
                    strix::uint4_t a1 = sa[1];
                    strix::uint4_t a2 = sa[2];
                    strix::uint4_t a3 = sa[3];
                    __builtin_memcpy(&a_h[0],  &a0, 16);
                    __builtin_memcpy(&a_h[4],  &a1, 16);
                    __builtin_memcpy(&a_h[8],  &a2, 16);
                    __builtin_memcpy(&a_h[12], &a3, 16);
                } else {
                    const float4* a4 = reinterpret_cast<const float4*>(A + (int64_t)m * K + k0);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float4 av = a4[j];
                        a_h[2 * j + 0] = {(_Float16)av.x, (_Float16)av.y};
                        a_h[2 * j + 1] = {(_Float16)av.z, (_Float16)av.w};
                    }
                }
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum = __builtin_amdgcn_fdot2(w0[j], a_h[j],      sum, false);
                    sum = __builtin_amdgcn_fdot2(w1[j], a_h[4 + j],  sum, false);
                    sum = __builtin_amdgcn_fdot2(w2[j], a_h[8 + j],  sum, false);
                    sum = __builtin_amdgcn_fdot2(w3[j], a_h[12 + j], sum, false);
                }
                acc[m] += sum;
            }
            if constexpr (USE_SA) {
                __builtin_amdgcn_wave_barrier();
            }
        }
    }

    // Reduce 8 K-slices per row with ONE single __syncthreads() across all M_STATIC rows
    __shared__ float smem_red[M_STATIC][4][16];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m >= M) break;
        float v = acc[m] + __shfl_xor(acc[m], 16, 32);
        if ((ks & 1) == 0) smem_red[m][ks >> 1][r] = v;
    }
    __syncthreads();
    if (ks == 0 && row < N) {
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m >= M) break;
            float tot = smem_red[m][0][r] + smem_red[m][1][r] + smem_red[m][2][r] + smem_red[m][3][r];
            if constexpr (OUT_SOFTCAP) tot = strix::apply_softcap_relu_sqr(tot, softcap_s);
            C[(int64_t)m * N + row] = (TC)tot;
        }
    }
}

template <typename TA, typename TC, bool OUT_SOFTCAP, int WAVES_M, int WAVES_N, int WMT, int WNT>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_q8_0_wmma_preshuf_bk64(
    const TA*       __restrict__ A,
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    TC*             __restrict__ C,
    int M, int N, int K, float softcap_s)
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

    __shared__ _Float16 smem_A[BM * BK];
    __shared__ _Float16 smem_W[BN * BK];

    strix::float8_t acc[WMT][WNT];
    #pragma unroll
    for (int i = 0; i < WMT; ++i)
        #pragma unroll
        for (int j = 0; j < WNT; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int nbk = K >> 5;
    const int num_ktiles = K / BK;
    const int k_start = (tile_n * 3 + tile_m) % num_ktiles;

    constexpr int A_ITERS = (BM * 8) / NTHREADS;
    constexpr int W_ITERS = (BN * 4) / NTHREADS;
    strix::uint4_t reg_A[A_ITERS];
    strix::uint4_t reg_W[W_ITERS];
    _Float16       reg_D[W_ITERS];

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
            int idx    = tid + it * NTHREADS; // 0..511
            int r_in16 = idx & 15;
            int half16 = (idx >> 4) & 1;
            int kbs    = (idx >> 5) & 1;
            int r16    = idx >> 6;
            int gn     = block_n + r16 * 16 + r_in16;
            if (gn < N) {
                int kb = (k0 >> 5) + kbs;
                int64_t tidx = ((int64_t)(gn >> 4) * nbk + kb) * 16 + r_in16;
                reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 32 + half16 * 16);
                uint16_t raw = W_d[tidx];
                __builtin_memcpy(&reg_D[it], &raw, 2);
            } else {
                reg_W[it] = {0, 0, 0, 0};
                reg_D[it] = (_Float16)0.0f;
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
            int idx    = tid + it * NTHREADS;
            int r_in16 = idx & 15;
            int half16 = (idx >> 4) & 1;
            int kbs    = (idx >> 5) & 1;
            int r16    = idx >> 6;
            int row    = r16 * 16 + r_in16;
            int col    = kbs * 2 + half16;
            strix::half2_t h0[4], h1[4];
            strix::decode_i8x16_to_half2x8(reg_W[it], reg_D[it], h0, h1);
            strix::store_half2x4(&smem_W[strix::swz8_bk64(row, col * 2 + 0)], h0);
            strix::store_half2x4(&smem_W[strix::swz8_bk64(row, col * 2 + 1)], h1);
        }
    };

    load_regs(k_start);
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
                    if (gm < M) {
                        float v = acc[mi][nj][r];
                        if constexpr (OUT_SOFTCAP) v = strix::apply_softcap_relu_sqr(v, softcap_s);
                        C[(int64_t)gm * N + gn] = (TC)v;
                    }
                }
            }
        }
    }
}

template <typename TA, typename TC, bool OUT_SOFTCAP>
hipError_t dispatch_q8_0_preshuf(
    const TA* A, const int8_t* W_q, const uint16_t* W_d, TC* C,
    int M, int N, int K, float softcap_s, hipStream_t stream)
{
    if (M <= 8 || (K % 64 != 0)) {
        dim3 grid((N + 15) / 16);
        dim3 block(128);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            const TA* a_sub = A + (int64_t)m0 * K;
            TC*       c_sub = C + (int64_t)m0 * N;
            if (mc == 1)      hipLaunchKernelGGL((k_q8_0_gemv_preshuf<TA, TC, 1, OUT_SOFTCAP>), grid, block, 0, stream, a_sub, W_q, W_d, c_sub, mc, N, K, softcap_s);
            else if (mc <= 4) hipLaunchKernelGGL((k_q8_0_gemv_preshuf<TA, TC, 4, OUT_SOFTCAP>), grid, block, 0, stream, a_sub, W_q, W_d, c_sub, mc, N, K, softcap_s);
            else              hipLaunchKernelGGL((k_q8_0_gemv_preshuf<TA, TC, 8, OUT_SOFTCAP>), grid, block, 0, stream, a_sub, W_q, W_d, c_sub, mc, N, K, softcap_s);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
        return hipSuccess;
    }
    if (M <= 64) {
        constexpr int WM = 1, WN = 4, WMT = 4, WNT = 2;
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        hipLaunchKernelGGL((k_q8_0_wmma_preshuf_bk64<TA, TC, OUT_SOFTCAP, WM, WN, WMT, WNT>),
                           grid, dim3(128), 0, stream, A, W_q, W_d, C, M, N, K, softcap_s);
    } else {
        constexpr int WM = 2, WN = 4, WMT = 4, WNT = 2;
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        hipLaunchKernelGGL((k_q8_0_wmma_preshuf_bk64<TA, TC, OUT_SOFTCAP, WM, WN, WMT, WNT>),
                           grid, dim3(256), 0, stream, A, W_q, W_d, C, M, N, K, softcap_s);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t strix_q8_0_gemm(
    const void*     A,
    strix_dtype_t   A_dtype,
    const int8_t*   W_q,
    const uint16_t* W_scale_f16,
    void*           C,
    strix_dtype_t   C_dtype,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream)
{
    if (M < 0 || N < 0 || K <= 0 || K % 32 != 0) return hipErrorInvalidValue;
    if (M == 0 || N == 0) return hipSuccess;
    if (!A || !W_q || !W_scale_f16 || !C) return hipErrorInvalidValue;
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F32) return dispatch_q8_0((const _Float16*)A, W_q, W_scale_f16, (float*)C, M, N, K, stream);
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F32) return dispatch_q8_0((const float*)A, W_q, W_scale_f16, (float*)C, M, N, K, stream);
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F16) return dispatch_q8_0((const _Float16*)A, W_q, W_scale_f16, (_Float16*)C, M, N, K, stream);
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F16) return dispatch_q8_0((const float*)A, W_q, W_scale_f16, (_Float16*)C, M, N, K, stream);
    return hipErrorInvalidValue;
}

extern "C" hipError_t strix_q8_0_gemm_preshuf(
    const void*     A,
    strix_dtype_t   A_dtype,
    const int8_t*   W_q,
    const uint16_t* W_scale_f16,
    void*           C,
    strix_dtype_t   C_dtype,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream)
{
    if (M < 0 || N < 0 || K <= 0 || K % 32 != 0 || N % 16 != 0) return hipErrorInvalidValue;
    if (M == 0 || N == 0) return hipSuccess;
    if (!A || !W_q || !W_scale_f16 || !C) return hipErrorInvalidValue;
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F32) return dispatch_q8_0_preshuf<_Float16, float, false>((const _Float16*)A, W_q, W_scale_f16, (float*)C, M, N, K, 0.0f, stream);
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F32) return dispatch_q8_0_preshuf<float, float, false>((const float*)A, W_q, W_scale_f16, (float*)C, M, N, K, 0.0f, stream);
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F16) return dispatch_q8_0_preshuf<_Float16, _Float16, false>((const _Float16*)A, W_q, W_scale_f16, (_Float16*)C, M, N, K, 0.0f, stream);
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F16) return dispatch_q8_0_preshuf<float, _Float16, false>((const float*)A, W_q, W_scale_f16, (_Float16*)C, M, N, K, 0.0f, stream);
    return hipErrorInvalidValue;
}

extern "C" hipError_t strix_q8_0_ffn_relu2_preshuf(
    const void*     A,
    strix_dtype_t   A_dtype,
    const int8_t*   W_up_q,
    const uint16_t* W_up_d,
    const int8_t*   W_down_q,
    const uint16_t* W_down_d,
    void*           H_f16_ws,
    void*           Out,
    strix_dtype_t   Out_dtype,
    int             M,
    int             K,
    int             N_up,
    int             K_out,
    float           softcap_s,
    hipStream_t     stream)
{
    if (M < 0 || K <= 0 || N_up <= 0 || K_out < 0 ||
        K % 32 != 0 || N_up % 32 != 0 || K_out % 16 != 0) return hipErrorInvalidValue;
    if (M == 0 || K_out == 0) return hipSuccess;
    if (!A || !W_up_q || !W_up_d || !W_down_q || !W_down_d || !H_f16_ws || !Out) return hipErrorInvalidValue;
    hipError_t err;
    if (A_dtype == STRIX_DTYPE_F16) {
        err = dispatch_q8_0_preshuf<_Float16, _Float16, true>((const _Float16*)A, W_up_q, W_up_d, (_Float16*)H_f16_ws, M, N_up, K, softcap_s, stream);
    } else if (A_dtype == STRIX_DTYPE_F32) {
        err = dispatch_q8_0_preshuf<float, _Float16, true>((const float*)A, W_up_q, W_up_d, (_Float16*)H_f16_ws, M, N_up, K, softcap_s, stream);
    } else {
        return hipErrorInvalidValue;
    }
    if (err != hipSuccess) return err;

    if (Out_dtype == STRIX_DTYPE_F32) {
        return dispatch_q8_0_preshuf<_Float16, float, false>((const _Float16*)H_f16_ws, W_down_q, W_down_d, (float*)Out, M, K_out, N_up, 0.0f, stream);
    } else if (Out_dtype == STRIX_DTYPE_F16) {
        return dispatch_q8_0_preshuf<_Float16, _Float16, false>((const _Float16*)H_f16_ws, W_down_q, W_down_d, (_Float16*)Out, M, K_out, N_up, 0.0f, stream);
    }
    return hipErrorInvalidValue;
}
