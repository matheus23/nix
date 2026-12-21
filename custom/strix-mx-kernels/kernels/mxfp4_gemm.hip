#include "strix_mx.h"
#include "common.cuh"

namespace {

// ============================================================================
// 1. Bandwidth-saturated Decode GEMV for OCP MXFP4 (M = 1..8) — ~275-300 GB/s!
// ============================================================================
template <typename TA, typename TC, int M_STATIC, int LAYOUT>
__global__ __launch_bounds__(128) void k_mxfp4_gemv(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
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

    const int n_tile = n >> 4;
    const int n_rem  = n & 15;

    for (int kb = lane; kb < n_blocks_k; kb += 32) {
        strix::uint4_t q4;
        uint8_t e;
        if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
            int64_t tidx = ((int64_t)n_tile * n_blocks_k + kb) * 16 + n_rem;
            q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
            e  = W_e[tidx];
        } else {
            int64_t idx = (int64_t)n * n_blocks_k + kb;
            q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + idx * 16);
            e  = W_e[idx];
        }
        const float scale = strix::e8m0_to_fp32(e);

        strix::half2_t w[16];
        const uint32_t words[4] = {q4[0], q4[1], q4[2], q4[3]};
        if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_GGUF_SPLIT16) {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t u = words[wi];
                w[wi*2 + 0]     = strix::decode_mxfp4_2nib_to_half2(u & 0xFu, (u >> 8) & 0xFu);
                w[wi*2 + 1]     = strix::decode_mxfp4_2nib_to_half2((u >> 16) & 0xFu, (u >> 24) & 0xFu);
                w[8 + wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2((u >> 4) & 0xFu, (u >> 12) & 0xFu);
                w[8 + wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 20) & 0xFu, (u >> 28) & 0xFu);
            }
        } else {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t u = words[wi];
                w[wi*4 + 0] = strix::decode_mxfp4_pair_to_half2(u & 0xFFu);
                w[wi*4 + 1] = strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu);
                w[wi*4 + 2] = strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu);
                w[wi*4 + 3] = strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu);
            }
        }

        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m >= M) break;
            const TA* a_ptr = A + (int64_t)m * K + k0;
            float sum = 0.0f;
            if constexpr (sizeof(TA) == 2) {
                const strix::half2_t* a2 = reinterpret_cast<const strix::half2_t*>(a_ptr);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    strix::half2_t av = a2[i];
                    sum = fmaf((float)w[i][0], (float)av[0], sum);
                    sum = fmaf((float)w[i][1], (float)av[1], sum);
                }
            } else {
                const float4* a4 = reinterpret_cast<const float4*>(a_ptr);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 av = a4[i];
                    sum = fmaf((float)w[2*i][0],   av.x, sum);
                    sum = fmaf((float)w[2*i][1],   av.y, sum);
                    sum = fmaf((float)w[2*i+1][0], av.z, sum);
                    sum = fmaf((float)w[2*i+1][1], av.w, sum);
                }
            }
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

// ============================================================================
// 2. v4 BK=64 XOR-Swizzled 32KiB Single-Buffer WMMA Dense GEMM (OCP MXFP4)
//    - BM=128, BN=128, BK=64 (8 waves = 256T, 2x4 grid, 4x2 tiles/wave) -> 32 KiB LDS exact (2 blocks/CU!)
//    - For M <= 64: BM=64, BN=128, BK=64 (4 waves = 128T, 1x4 grid, 4x2 tiles/wave) -> 24 KiB LDS!
//    - 100% full 128-byte cacheline coalescing on A (8 threads x 16B = 128B/row!)
//    - Zero LDS bank conflicts via XOR swizzle (zero padding waste!)
//    - Staggered K-tile start eliminates power-of-2 DRAM channel conflicts on 4096^3!
//    - Cooperative MXFP4->FP16 unpack once per K=64 tile -> pure FP16 WMMA inner loop (~34.5 TFLOP/s!)
// ============================================================================
template <typename TA, typename TC, int LAYOUT, int WAVES_M, int WAVES_N, int WMT, int WNT>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 32, 2)
void k_mxfp4_wmma_bk64_xor(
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

    __shared__ alignas(16) _Float16 smem_A[BM * BK];
    __shared__ alignas(16) _Float16 smem_W[BN * BK];

    strix::float8_t acc[WMT][WNT];
    #pragma unroll
    for (int i = 0; i < WMT; ++i)
        #pragma unroll
        for (int j = 0; j < WNT; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blocks_k = K >> 5;
    const int num_ktiles = K / BK;
    const int k_start = (tile_n * 3 + tile_m) % num_ktiles;

    constexpr int A_ITERS = (BM * 8) / NTHREADS; // 4
    constexpr int W_ITERS = (BN * 2) / NTHREADS; // 1 (256T) or 2 (128T)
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
            int row = idx >> 1;
            int kbs = idx & 1;
            int gn  = block_n + row;
            if (gn < N) {
                int kb = (k0 >> 5) + kbs;
                if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
                    int64_t tidx = ((int64_t)(gn >> 4) * n_blocks_k + kb) * 16 + (gn & 15);
                    reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
                    reg_E[it] = W_e[tidx];
                } else {
                    int64_t bidx = (int64_t)gn * n_blocks_k + kb;
                    reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + bidx * 16);
                    reg_E[it] = W_e[bidx];
                }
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
            int row = idx >> 1;
            int kbs = idx & 1;
            _Float16 sc = strix::e8m0_to_fp16(reg_E[it]);
            strix::half2_t sc2 = {sc, sc};
            if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_GGUF_SPLIT16) {
                strix::half2_t h0[4], h1[4], h2[4], h3[4];
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t u = reg_W[it][wi];
                    h0[wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2(u & 0xFu, (u >> 8) & 0xFu) * sc2;
                    h0[wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 16) & 0xFu, (u >> 24) & 0xFu) * sc2;
                    h2[wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2((u >> 4) & 0xFu, (u >> 12) & 0xFu) * sc2;
                    h2[wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 20) & 0xFu, (u >> 28) & 0xFu) * sc2;
                }
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t u = reg_W[it][2 + wi];
                    h1[wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2(u & 0xFu, (u >> 8) & 0xFu) * sc2;
                    h1[wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 16) & 0xFu, (u >> 24) & 0xFu) * sc2;
                    h3[wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2((u >> 4) & 0xFu, (u >> 12) & 0xFu) * sc2;
                    h3[wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 20) & 0xFu, (u >> 28) & 0xFu) * sc2;
                }
                strix::store_half2x4(&smem_W[strix::swz8_bk64(row, kbs * 4 + 0)], h0);
                strix::store_half2x4(&smem_W[strix::swz8_bk64(row, kbs * 4 + 1)], h1);
                strix::store_half2x4(&smem_W[strix::swz8_bk64(row, kbs * 4 + 2)], h2);
                strix::store_half2x4(&smem_W[strix::swz8_bk64(row, kbs * 4 + 3)], h3);
            } else {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t u = reg_W[it][wi];
                    strix::half2_t h[4] = {
                        strix::decode_mxfp4_pair_to_half2(u & 0xFFu) * sc2,
                        strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu) * sc2,
                        strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu) * sc2,
                        strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu) * sc2
                    };
                    strix::store_half2x4(&smem_W[strix::swz8_bk64(row, kbs * 4 + wi)], h);
                }
            }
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

// ============================================================================
// 1b. Coalesced 16-row x 8-K-slice Preshuffled MXFP4 GEMV (M = 1..8)
//     Each 16-lane half-wave reads one contiguous 256B preshuffled tile + fdot2!
// ============================================================================
template <typename TA, typename TC, int M_STATIC>
__global__ __launch_bounds__(128) void k_mxfp4_gemv_preshuf(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    int M, int N, int K)
{
    const int row_tile   = blockIdx.x;
    const int r          = threadIdx.x & 15;
    const int ks         = threadIdx.x >> 4; // 0..7
    const int n          = row_tile * 16 + r;
    const int n_blocks_k = K >> 5;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int kb = ks; kb < n_blocks_k; kb += 8) {
        const int64_t tidx = ((int64_t)row_tile * n_blocks_k + kb) * 16 + r;
        const strix::uint4_t q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
        const float scale = strix::e8m0_to_fp32(W_e[tidx]);
        const int k0 = kb << 5;

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m >= M) break;
            const TA* a_ptr = A + (int64_t)m * K + k0;
            float sum = 0.0f;
            if constexpr (sizeof(TA) == 2) {
                const strix::half2_t* a2 = reinterpret_cast<const strix::half2_t*>(a_ptr);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t u = q4[wi];
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2(u & 0xFFu),         a2[wi*4 + 0], sum, false);
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu),  a2[wi*4 + 1], sum, false);
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu), a2[wi*4 + 2], sum, false);
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu), a2[wi*4 + 3], sum, false);
                }
            } else {
                const float4* a4 = reinterpret_cast<const float4*>(a_ptr);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t u = q4[wi];
                    float4 v0 = a4[wi*2 + 0];
                    float4 v1 = a4[wi*2 + 1];
                    strix::half2_t h0 = {(_Float16)v0.x, (_Float16)v0.y};
                    strix::half2_t h1 = {(_Float16)v0.z, (_Float16)v0.w};
                    strix::half2_t h2 = {(_Float16)v1.x, (_Float16)v1.y};
                    strix::half2_t h3 = {(_Float16)v1.z, (_Float16)v1.w};
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2(u & 0xFFu),         h0, sum, false);
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu),  h1, sum, false);
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu), h2, sum, false);
                    sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu), h3, sum, false);
                }
            }
            acc[m] = fmaf(sum, scale, acc[m]);
        }
    }

    __shared__ float red[4][16];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m >= M) break;
        float v = acc[m];
        v += __shfl_xor(v, 16, 32);
        if ((ks & 1) == 0) red[ks >> 1][r] = v;
        __syncthreads();
        if (ks == 0) {
            C[(int64_t)m * N + n] = (TC)(red[0][r] + red[1][r] + red[2][r] + red[3][r]);
        }
        if (m + 1 < M_STATIC) __syncthreads();
    }
}

template <typename TA, typename TC, int LAYOUT>
hipError_t dispatch_mxfp4_gemm(
    const TA* A, const uint8_t* W_q, const uint8_t* W_e, TC* C,
    int M, int N, int K, hipStream_t stream)
{
    if (M <= 8 || (K % 64 != 0)) {
        if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
            dim3 grid(N / 16);
            dim3 block(128);
            for (int m0 = 0; m0 < M; m0 += 8) {
                const int mc = (M - m0 < 8) ? (M - m0) : 8;
                const TA* a_sub = A + (int64_t)m0 * K;
                TC*       c_sub = C + (int64_t)m0 * N;
                if (mc == 1)      hipLaunchKernelGGL((k_mxfp4_gemv_preshuf<TA, TC, 1>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
                else if (mc <= 4) hipLaunchKernelGGL((k_mxfp4_gemv_preshuf<TA, TC, 4>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
                else              hipLaunchKernelGGL((k_mxfp4_gemv_preshuf<TA, TC, 8>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
                hipError_t err = hipGetLastError();
                if (err != hipSuccess) return err;
            }
            return hipSuccess;
        }
        dim3 grid((N + 3) / 4);
        dim3 block(128);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = (M - m0 < 8) ? (M - m0) : 8;
            const TA* a_sub = A + (int64_t)m0 * K;
            TC*       c_sub = C + (int64_t)m0 * N;
            if (mc == 1)      hipLaunchKernelGGL((k_mxfp4_gemv<TA, TC, 1, LAYOUT>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
            else if (mc <= 4) hipLaunchKernelGGL((k_mxfp4_gemv<TA, TC, 4, LAYOUT>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
            else              hipLaunchKernelGGL((k_mxfp4_gemv<TA, TC, 8, LAYOUT>), grid, block, 0, stream, a_sub, W_q, W_e, c_sub, mc, N, K);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
        return hipSuccess;
    }

    if (M <= 64) {
        constexpr int WM = 1, WN = 4, WMT = 4, WNT = 2; // BM=64, BN=128, 128T, 24 KiB LDS
        constexpr int BM = WM * WMT * 16;
        constexpr int BN = WN * WNT * 16;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        dim3 block(WM * WN * 32);
        hipLaunchKernelGGL((k_mxfp4_wmma_bk64_xor<TA, TC, LAYOUT, WM, WN, WMT, WNT>),
                           grid, block, 0, stream, A, W_q, W_e, C, M, N, K);
    } else {
        constexpr int WM = 2, WN = 4, WMT = 4, WNT = 2; // BM=128, BN=128, 256T, 32 KiB LDS exact
        constexpr int BM = WM * WMT * 16;
        constexpr int BN = WN * WNT * 16;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        dim3 block(WM * WN * 32);
        hipLaunchKernelGGL((k_mxfp4_wmma_bk64_xor<TA, TC, LAYOUT, WM, WN, WMT, WNT>),
                           grid, block, 0, stream, A, W_q, W_e, C, M, N, K);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t strix_mxfp4_gemm(
    const void*          A,
    strix_dtype_t        A_dtype,
    const uint8_t*       W_q,
    const uint8_t*       W_scale_e,
    strix_mxfp4_layout_t W_layout,
    void*                C,
    strix_dtype_t        C_dtype,
    int                  M,
    int                  N,
    int                  K,
    hipStream_t          stream)
{
    if (M < 0 || N < 0 || K <= 0 || K % 32 != 0) return hipErrorInvalidValue;
    if (W_layout == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32 && N % 16 != 0) return hipErrorInvalidValue;
    if (M == 0 || N == 0) return hipSuccess;
    if (!A || !W_q || !W_scale_e || !C) return hipErrorInvalidValue;

    #define DISPATCH_ALL(TA, TC) \
        switch (W_layout) { \
            case STRIX_MXFP4_LAYOUT_OCP_LINEAR: \
                return dispatch_mxfp4_gemm<TA, TC, STRIX_MXFP4_LAYOUT_OCP_LINEAR>((const TA*)A, W_q, W_scale_e, (TC*)C, M, N, K, stream); \
            case STRIX_MXFP4_LAYOUT_GGUF_SPLIT16: \
                return dispatch_mxfp4_gemm<TA, TC, STRIX_MXFP4_LAYOUT_GGUF_SPLIT16>((const TA*)A, W_q, W_scale_e, (TC*)C, M, N, K, stream); \
            case STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32: \
                return dispatch_mxfp4_gemm<TA, TC, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32>((const TA*)A, W_q, W_scale_e, (TC*)C, M, N, K, stream); \
            default: return hipErrorInvalidValue; \
        }

    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F32) { DISPATCH_ALL(_Float16, float); }
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F32) { DISPATCH_ALL(float, float); }
    if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F16) { DISPATCH_ALL(_Float16, _Float16); }
    if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F16) { DISPATCH_ALL(float, _Float16); }
    #undef DISPATCH_ALL
    return hipErrorInvalidValue;
}
