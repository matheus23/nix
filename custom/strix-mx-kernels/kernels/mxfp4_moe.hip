#include "strix_mx.h"
#include "common.cuh"
#include <cstdlib>

namespace {

// ============================================================================
// 1. Decode MoE GEMV (total_pairs <= num_experts * 2)
// ============================================================================
template <typename TA, typename TC, int LAYOUT, bool IN_SOFTCAP, bool OUT_SOFTCAP, bool CONTIG_A, bool CONTIG_C, bool FUSE_REDUCE = false>
__global__ __launch_bounds__(128) void k_mxfp4_moe_gemv(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_a_idx,
    const int32_t* __restrict__ sorted_c_idx,
    int N, int K, float softcap_s,
    const float*   __restrict__ routing_weights = nullptr,
    int                         top_k           = 1)
{
    const int expert  = blockIdx.y;
    const int m_start = expert_offsets[expert];
    const int m_end   = expert_offsets[expert + 1];
    const int m_count = m_end - m_start;
    if (m_count <= 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + wave_id;
    if (n >= N) return;

    const int n_blocks_k = K >> 5;
    const int64_t g_row = (int64_t)expert * N + n;

    for (int m0 = 0; m0 < m_count; m0 += 4) {
        const int batch = (m_count - m0 < 4) ? (m_count - m0) : 4;
        int a_rows[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < batch) a_rows[b] = CONTIG_A ? (m_start + m0 + b) : sorted_a_idx[m_start + m0 + b];
            else           a_rows[b] = 0;
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int kb = lane; kb < n_blocks_k; kb += 32) {
            strix::uint4_t q4;
            uint8_t e;
            if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
                int64_t tidx = ((g_row >> 4) * n_blocks_k + kb) * 16 + (g_row & 15);
                q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
                e  = W_e[tidx];
            } else {
                int64_t idx = g_row * n_blocks_k + kb;
                q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + idx * 16);
                e  = W_e[idx];
            }
            const float scale = strix::e8m0_to_fp32(e);

            strix::half2_t w[16];
            if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_GGUF_SPLIT16) {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t u = q4[wi];
                    w[wi*2 + 0]     = strix::decode_mxfp4_2nib_to_half2(u & 0xFu, (u >> 8) & 0xFu);
                    w[wi*2 + 1]     = strix::decode_mxfp4_2nib_to_half2((u >> 16) & 0xFu, (u >> 24) & 0xFu);
                    w[8 + wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2((u >> 4) & 0xFu, (u >> 12) & 0xFu);
                    w[8 + wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 20) & 0xFu, (u >> 28) & 0xFu);
                }
            } else {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t u = q4[wi];
                    w[wi*4 + 0] = strix::decode_mxfp4_pair_to_half2(u & 0xFFu);
                    w[wi*4 + 1] = strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu);
                    w[wi*4 + 2] = strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu);
                    w[wi*4 + 3] = strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu);
                }
            }

            const int k0 = kb << 5;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b >= batch) break;
                const TA* a_ptr = A + (int64_t)a_rows[b] * K + k0;
                float sum = 0.0f;
                if constexpr (sizeof(TA) == 2 && !IN_SOFTCAP) {
                    const strix::half2_t* a2 = reinterpret_cast<const strix::half2_t*>(a_ptr);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        strix::half2_t av = a2[i];
                        sum = fmaf((float)w[i][0], (float)av[0], sum);
                        sum = fmaf((float)w[i][1], (float)av[1], sum);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float a0 = (float)a_ptr[2*i];
                        float a1 = (float)a_ptr[2*i + 1];
                        if constexpr (IN_SOFTCAP) {
                            a0 = strix::apply_softcap_relu_sqr(a0, softcap_s);
                            a1 = strix::apply_softcap_relu_sqr(a1, softcap_s);
                        }
                        sum = fmaf((float)w[i][0], a0, sum);
                        sum = fmaf((float)w[i][1], a1, sum);
                    }
                }
                acc[b] = fmaf(sum, scale, acc[b]);
            }
        }

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b >= batch) break;
            float v = acc[b];
            v += __shfl_xor(v, 16, 32);
            v += __shfl_xor(v, 8, 32);
            v += __shfl_xor(v, 4, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 1, 32);
            if (lane == 0) {
                if constexpr (OUT_SOFTCAP) v = strix::apply_softcap_relu_sqr(v, softcap_s);
                int c_row = CONTIG_C ? (m_start + m0 + b) : sorted_c_idx[m_start + m0 + b];
                if constexpr (FUSE_REDUCE) {
                    int tok = c_row / top_k;
                    atomicAdd(reinterpret_cast<float*>(&C[(int64_t)tok * N + n]), v * routing_weights[c_row]);
                } else {
                    C[(int64_t)c_row * N + n] = (TC)v;
                }
            }
        }
    }
}

// ============================================================================
// 1b. Ultra-Low-Latency Decode MoE GEMV over active pairs (total_pairs <= 64)
//     Launches ONLY `total_pairs` blocks in Y (e.g. 10 for bs=1, 60 for bs=6 MTP)
//     instead of `num_experts` (512) -> 51x fewer blocks, ~5 ms across 28 layers!
// ============================================================================
template <typename TA, typename TC, int LAYOUT, bool IN_SOFTCAP, bool OUT_SOFTCAP, bool CONTIG_A, bool CONTIG_C>
__global__ __launch_bounds__(128) void k_mxfp4_moe_gemv_pairs(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_a_idx,
    const int32_t* __restrict__ sorted_c_idx,
    int num_experts, int N, int K, float softcap_s)
{
    const int pair = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + wave_id;
    if (n >= N || pair >= expert_offsets[num_experts]) return;

    // 9-step binary search in SGPRs to find expert owning `pair` (expert_offsets[e] <= pair < expert_offsets[e+1])
    int lo = 0, hi = num_experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (expert_offsets[mid] <= pair) lo = mid;
        else                             hi = mid;
    }
    const int expert = lo;
    const int a_row  = CONTIG_A ? pair : sorted_a_idx[pair];

    const int n_blocks_k = K >> 5;
    const int64_t g_row = (int64_t)expert * N + n;
    float acc = 0.0f;

    for (int kb = lane; kb < n_blocks_k; kb += 32) {
        strix::uint4_t q4;
        uint8_t e;
        if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
            int64_t tidx = ((g_row >> 4) * n_blocks_k + kb) * 16 + (g_row & 15);
            q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
            e  = W_e[tidx];
        } else {
            int64_t idx = g_row * n_blocks_k + kb;
            q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + idx * 16);
            e  = W_e[idx];
        }
        const float scale = strix::e8m0_to_fp32(e);

        strix::half2_t w[16];
        if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_GGUF_SPLIT16) {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t u = q4[wi];
                w[wi*2 + 0]     = strix::decode_mxfp4_2nib_to_half2(u & 0xFu, (u >> 8) & 0xFu);
                w[wi*2 + 1]     = strix::decode_mxfp4_2nib_to_half2((u >> 16) & 0xFu, (u >> 24) & 0xFu);
                w[8 + wi*2 + 0] = strix::decode_mxfp4_2nib_to_half2((u >> 4) & 0xFu, (u >> 12) & 0xFu);
                w[8 + wi*2 + 1] = strix::decode_mxfp4_2nib_to_half2((u >> 20) & 0xFu, (u >> 28) & 0xFu);
            }
        } else {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t u = q4[wi];
                w[wi*4 + 0] = strix::decode_mxfp4_pair_to_half2(u & 0xFFu);
                w[wi*4 + 1] = strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu);
                w[wi*4 + 2] = strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu);
                w[wi*4 + 3] = strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu);
            }
        }

        const TA* a_ptr = A + (int64_t)a_row * K + (kb << 5);
        float sum = 0.0f;
        if constexpr (sizeof(TA) == 2 && !IN_SOFTCAP) {
            const strix::half2_t* a2 = reinterpret_cast<const strix::half2_t*>(a_ptr);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                strix::half2_t av = a2[i];
                sum = fmaf((float)w[i][0], (float)av[0], sum);
                sum = fmaf((float)w[i][1], (float)av[1], sum);
            }
        } else if constexpr (sizeof(TA) == 4 && !IN_SOFTCAP) {
            const float4* a4 = reinterpret_cast<const float4*>(a_ptr);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 av = a4[i];
                sum = fmaf((float)w[2*i][0],   av.x, sum);
                sum = fmaf((float)w[2*i][1],   av.y, sum);
                sum = fmaf((float)w[2*i+1][0], av.z, sum);
                sum = fmaf((float)w[2*i+1][1], av.w, sum);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a0 = (float)a_ptr[2*i];
                float a1 = (float)a_ptr[2*i + 1];
                if constexpr (IN_SOFTCAP) {
                    a0 = strix::apply_softcap_relu_sqr(a0, softcap_s);
                    a1 = strix::apply_softcap_relu_sqr(a1, softcap_s);
                }
                sum = fmaf((float)w[i][0], a0, sum);
                sum = fmaf((float)w[i][1], a1, sum);
            }
        }
        acc = fmaf(sum, scale, acc);
    }

    acc += __shfl_xor(acc, 16, 32);
    acc += __shfl_xor(acc, 8, 32);
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    if (lane == 0) {
        if constexpr (OUT_SOFTCAP) acc = strix::apply_softcap_relu_sqr(acc, softcap_s);
        int c_row = CONTIG_C ? pair : sorted_c_idx[pair];
        C[(int64_t)c_row * N + n] = (TC)acc;
    }
}

// ============================================================================
// 1c. L2-Coalesced 128T Tile-Aligned Preshuffled Decode/Verify MoE GEMV
//     (total_pairs <= 64, e.g. bs=1..6 decode & MTP verify)
//     - Grid = (total_pairs, N/16): pair = blockIdx.x varies FASTEST!
//       All draft tokens hitting the SAME expert run simultaneously on the
//       exact same 8.7 KB 16-row tile -> 100% L2 cache hit, ZERO DRAM re-read,
//       ZERO tail stragglers, ~40 VGPRs (16 waves/SIMD)!
//     - 128 threads = 16 rows (r=0..15) x 8 K-slices (ks=0..7) for full MLP
//     - Streaming q4[wi] directly into hardware v_dot2_f32_f16 (zero w[16] bloat)
// ============================================================================
template <typename TA, typename TC, bool OUT_SOFTCAP, bool CONTIG_A, bool CONTIG_C, bool FUSE_REDUCE = false>
__global__ __launch_bounds__(128) void k_mxfp4_moe_gemv_pairs_preshuf(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_a_idx,
    const int32_t* __restrict__ sorted_c_idx,
    int num_experts, int N, int K, float softcap_s,
    const float*   __restrict__ routing_weights = nullptr,
    int                         top_k           = 1)
{
    const int pair     = blockIdx.x;
    const int row_tile = blockIdx.y;
    const int r        = threadIdx.x & 15;
    const int ks       = threadIdx.x >> 4; // 0..7
    const int n        = row_tile * 16 + r;

    if (pair >= expert_offsets[num_experts]) return;

    // 9-step binary search in SGPRs to find expert owning `pair`
    int lo = 0, hi = num_experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (expert_offsets[mid] <= pair) lo = mid;
        else                             hi = mid;
    }
    const int expert = lo;
    const int a_row  = CONTIG_A ? pair : sorted_a_idx[pair];

    const int n_blocks_k = K >> 5;
    const int64_t row_tile_e = (int64_t)expert * (N >> 4) + row_tile;
    float acc = 0.0f;

    for (int kb = ks; kb < n_blocks_k; kb += 8) {
        const int64_t tidx = (row_tile_e * n_blocks_k + kb) * 16 + r;
        const strix::uint4_t q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
        const float scale = strix::e8m0_to_fp32(W_e[tidx]);
        const TA* a_ptr = A + (int64_t)a_row * K + (kb << 5);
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
        acc = fmaf(sum, scale, acc);
    }

    // Intra-wave reduction of (ks=0,1), (2,3), (4,5), (6,7) -> 4 wave values -> 1 LDS add!
    acc += __shfl_xor(acc, 16, 32);
    __shared__ float red[4][16];
    if ((ks & 1) == 0) red[ks >> 1][r] = acc;
    __syncthreads();
    if (ks == 0) {
        float v = red[0][r] + red[1][r] + red[2][r] + red[3][r];
        if constexpr (OUT_SOFTCAP) v = strix::apply_softcap_relu_sqr(v, softcap_s);
        const int c_row = CONTIG_C ? pair : sorted_c_idx[pair];
        if constexpr (FUSE_REDUCE) {
            const int tok = c_row / top_k;
            atomicAdd(reinterpret_cast<float*>(&C[(int64_t)tok * N + n]), v * routing_weights[c_row]);
        } else {
            C[(int64_t)c_row * N + n] = (TC)v;
        }
    }
}

// ============================================================================
// 1d. Direct n=1 Decode MoE (n=1, top_k <= 64)
//     - Eliminates 512-expert CSR sort & 9-step binary search completely!
//     - Keeps exact 16-row x 8-K-slice coalesced preshuffled GEMV mapping.
// ============================================================================
template <bool OUT_SOFTCAP, bool PAIR_IS_A_ROW>
__global__ __launch_bounds__(128) void k_mxfp4_moe_gemv_direct_n1_preshuf(
    const _Float16* __restrict__ A,          // [1, K] if !PAIR_IS_A_ROW else [top_k, K]
    const uint8_t*  __restrict__ W_q,
    const uint8_t*  __restrict__ W_e,
    void*           __restrict__ C_raw,      // [top_k, N] _Float16 (if OUT_SOFTCAP) or float
    const int32_t*  __restrict__ expert_ids, // [top_k]
    int num_experts, int N, int K, float softcap_s)
{
    const int pair     = blockIdx.x;
    const int row_tile = blockIdx.y;
    const int r        = threadIdx.x & 15;
    const int ks       = threadIdx.x >> 4; // 0..7
    const int n        = row_tile * 16 + r;

    const int expert = expert_ids[pair];
    if ((unsigned)expert >= (unsigned)num_experts) {
        if (ks == 0) {
            if constexpr (OUT_SOFTCAP) reinterpret_cast<_Float16*>(C_raw)[(int64_t)pair * N + n] = (_Float16)0.0f;
            else                       reinterpret_cast<float*>(C_raw)[(int64_t)pair * N + n] = 0.0f;
        }
        return;
    }
    const int a_row  = PAIR_IS_A_ROW ? pair : 0;
    const int n_blocks_k = K >> 5;
    const int64_t row_tile_e = (int64_t)expert * (N >> 4) + row_tile;
    const strix::half2_t* a2_base = reinterpret_cast<const strix::half2_t*>(A + (int64_t)a_row * K);

    float acc = 0.0f;
    for (int kb = ks; kb < n_blocks_k; kb += 8) {
        const int64_t tidx = (row_tile_e * n_blocks_k + kb) * 16 + r;
        const strix::uint4_t q4 = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
        const float scale = strix::e8m0_to_fp32(W_e[tidx]);
        const strix::half2_t* a2 = a2_base + (kb << 4);
        float sum = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t u = q4[wi];
            sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2(u & 0xFFu),         a2[wi*4 + 0], sum, false);
            sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 8) & 0xFFu),  a2[wi*4 + 1], sum, false);
            sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 16) & 0xFFu), a2[wi*4 + 2], sum, false);
            sum = __builtin_amdgcn_fdot2(strix::decode_mxfp4_pair_to_half2((u >> 24) & 0xFFu), a2[wi*4 + 3], sum, false);
        }
        acc = fmaf(sum, scale, acc);
    }

    acc += __shfl_xor(acc, 16, 32);
    __shared__ float red[4][16];
    if ((ks & 1) == 0) red[ks >> 1][r] = acc;
    __syncthreads();
    if (ks == 0) {
        float v = red[0][r] + red[1][r] + red[2][r] + red[3][r];
        if constexpr (OUT_SOFTCAP) {
            v = strix::apply_softcap_relu_sqr(v, softcap_s);
            reinterpret_cast<_Float16*>(C_raw)[(int64_t)pair * N + n] = (_Float16)v;
        } else {
            reinterpret_cast<float*>(C_raw)[(int64_t)pair * N + n] = v;
        }
    }
}

// ============================================================================
// 2. v4 BK=64 XOR-Swizzled Single-Buffer Grouped MoE WMMA Kernel (gfx1151)
//    - BM=64, BN=128, BK=64, 4 waves (128T), 4x2 tiles/wave -> 24 KiB LDS (2 blocks/CU!)
//    - Dynamic `active_mtiles` skips empty 16-row tiles for experts with <48 tokens!
//    - Supports BOTH standalone mode (IN_SOFTCAP) AND fused 2-stage FFN mode
//      (Stage 1: OUT_SOFTCAP + CONTIG_C FP16; Stage 2: CONTIG_A FP16 -> F32)!
//    - Measured ~7.3-7.9 ms/layer (~425 ms total 28L UP+DOWN vs ggml's ~600 ms!)
// ============================================================================
template <typename TA, typename TC, int LAYOUT, bool IN_SOFTCAP, bool OUT_SOFTCAP, bool CONTIG_A, bool CONTIG_C>
__global__ __launch_bounds__(128, 2)
void k_mxfp4_moe_wmma_bk64_xor(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_a_idx,
    const int32_t* __restrict__ sorted_c_idx,
    int N, int K, float softcap_s)
{
    constexpr int WAVES_N = 4, WMT = 4, WNT = 2;
    constexpr int BM = 64, BN = 128, BK = 64, NTHREADS = 128;

    const int m_stripe = blockIdx.x;
    const int n_tile   = blockIdx.y;
    const int expert   = blockIdx.z;
    const int m_start  = expert_offsets[expert];
    const int m_end    = expert_offsets[expert + 1];
    const int m_count  = m_end - m_start;
    const int first_m  = m_stripe * BM;
    if (first_m >= m_count) return;

    const int tid    = threadIdx.x;
    const int wn     = tid >> 5;
    const int lane   = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int block_n = n_tile * BN;
    const int n_blocks_k = K >> 5;
    const int num_ktiles = K / BK;
    const int64_t expert_row_base = (int64_t)expert * N;

    __shared__ alignas(16) _Float16 smem_A[BM * BK]; // 8 KB
    __shared__ alignas(16) _Float16 smem_W[BN * BK]; // 16 KB -> 24 KB total!
    __shared__ int32_t  smem_a_idx[BM];

    const int m_step = BM * (int)gridDim.x;
    for (int m_off = first_m; m_off < m_count; m_off += m_step) {
        const int m_rem = (m_count - m_off < BM) ? (m_count - m_off) : BM;
        const int active_mtiles = (m_rem + 15) >> 4;

        if constexpr (!CONTIG_A) {
            if (tid < BM) smem_a_idx[tid] = (tid < m_rem) ? sorted_a_idx[m_start + m_off + tid] : -1;
            __syncthreads();
        }

        strix::float8_t acc[WMT][WNT];
        #pragma unroll
        for (int i = 0; i < WMT; ++i)
            #pragma unroll
            for (int j = 0; j < WNT; ++j)
                acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        strix::uint4_t reg_A[4];
        strix::uint4_t reg_W[2];
        uint8_t        reg_E[2];

        auto load_regs = [&](int kt) __attribute__((always_inline)) {
            const int k0 = kt * BK;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = tid + it * NTHREADS;
                int row = idx >> 1;
                int kbs = idx & 1;
                int gn = block_n + row;
                if (gn < N) {
                    int64_t g_row = expert_row_base + gn;
                    int kb = (k0 >> 5) + kbs;
                    if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
                        int64_t tidx = ((g_row >> 4) * n_blocks_k + kb) * 16 + (g_row & 15);
                        reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
                        reg_E[it] = W_e[tidx];
                    } else {
                        int64_t bidx = g_row * n_blocks_k + kb;
                        reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + bidx * 16);
                        reg_E[it] = W_e[bidx];
                    }
                } else {
                    reg_W[it] = {0, 0, 0, 0};
                    reg_E[it] = 0;
                }
            }
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = tid + it * NTHREADS;
                int row = idx >> 3;
                int c8  = idx & 7;
                int a_row = CONTIG_A ? (row < m_rem ? (m_start + m_off + row) : -1) : smem_a_idx[row];
                if (a_row >= 0) {
                    const TA* src = A + (int64_t)a_row * K + k0 + (c8 << 3);
                    if constexpr (sizeof(TA) == 2 && !IN_SOFTCAP) {
                        reg_A[it] = *reinterpret_cast<const strix::uint4_t*>(src);
                    } else if constexpr (sizeof(TA) == 4) {
                        float4 v0 = *reinterpret_cast<const float4*>(src);
                        float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                        if constexpr (IN_SOFTCAP) {
                            v0.x = strix::apply_softcap_relu_sqr(v0.x, softcap_s);
                            v0.y = strix::apply_softcap_relu_sqr(v0.y, softcap_s);
                            v0.z = strix::apply_softcap_relu_sqr(v0.z, softcap_s);
                            v0.w = strix::apply_softcap_relu_sqr(v0.w, softcap_s);
                            v1.x = strix::apply_softcap_relu_sqr(v1.x, softcap_s);
                            v1.y = strix::apply_softcap_relu_sqr(v1.y, softcap_s);
                            v1.z = strix::apply_softcap_relu_sqr(v1.z, softcap_s);
                            v1.w = strix::apply_softcap_relu_sqr(v1.w, softcap_s);
                        }
                        _Float16 tmp[8] = {
                            (_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                            (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w
                        };
                        __builtin_memcpy(&reg_A[it], tmp, 16);
                    } else {
                        strix::uint4_t raw = *reinterpret_cast<const strix::uint4_t*>(src);
                        _Float16 tmp[8];
                        __builtin_memcpy(tmp, &raw, 16);
                        #pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            tmp[v] = (_Float16)strix::apply_softcap_relu_sqr((float)tmp[v], softcap_s);
                        }
                        __builtin_memcpy(&reg_A[it], tmp, 16);
                    }
                } else {
                    reg_A[it] = {0, 0, 0, 0};
                }
            }
        };

        auto commit_smem = [&]() __attribute__((always_inline)) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = tid + it * NTHREADS;
                *reinterpret_cast<strix::uint4_t*>(&smem_A[strix::swz8_bk64(idx >> 3, idx & 7)]) = reg_A[it];
            }
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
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

        load_regs(0);
        commit_smem();
        __syncthreads();

        for (int kt = 0; kt < num_ktiles; ++kt) {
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
                if (kh == 0 && kt + 1 < num_ktiles) load_regs(kt + 1);
                // Stream a_frag one mi at a time -> saves 24 VGPRs and eliminates register spilling completely!
                #pragma unroll
                for (int mi = 0; mi < WMT; ++mi) {
                    if (mi < active_mtiles) {
                        int row_a = mi * 16 + lane16;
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
            }
            if (kt + 1 < num_ktiles) {
                __syncthreads();
                commit_smem();
                __syncthreads();
            }
        }

        #pragma unroll
        for (int mi = 0; mi < WMT; ++mi) {
            if (mi >= active_mtiles) break;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m_in_blk = mi * 16 + 2 * r + half_w;
                if (m_in_blk < m_rem) {
                    const int c_row = CONTIG_C ? (m_start + m_off + m_in_blk) : sorted_c_idx[m_start + m_off + m_in_blk];
                    #pragma unroll
                    for (int nj = 0; nj < WNT; ++nj) {
                        const int gn = block_n + (wn * WNT + nj) * 16 + lane16;
                        if (gn < N) {
                            float v = acc[mi][nj][r];
                            if constexpr (OUT_SOFTCAP) v = strix::apply_softcap_relu_sqr(v, softcap_s);
                            C[(int64_t)c_row * N + gn] = (TC)v;
                        }
                    }
                }
            }
        }
        if (m_off + m_step < m_count) __syncthreads();
    }
}

template <typename TA, typename TC, int LAYOUT, bool IN_SOFTCAP>
hipError_t dispatch_moe_single(
    const TA* A, const uint8_t* W_q, const uint8_t* W_e, TC* C,
    const int32_t* expert_offsets, const int32_t* sorted_a_idx, const int32_t* sorted_c_idx,
    int num_experts, int total_pairs, int N, int K, float softcap_s, hipStream_t stream)
{
    if (total_pairs <= num_experts * 2 || (K % 64 != 0)) {
        dim3 grid((N + 3) / 4, num_experts);
        dim3 block(128);
        hipLaunchKernelGGL((k_mxfp4_moe_gemv<TA, TC, LAYOUT, IN_SOFTCAP, false, false, false>),
                           grid, block, 0, stream,
                           A, W_q, W_e, C, expert_offsets, sorted_a_idx, sorted_c_idx, N, K, softcap_s);
    } else {
        dim3 grid(4, (N + 127) / 128, num_experts);
        dim3 block(128);
        hipLaunchKernelGGL((k_mxfp4_moe_wmma_bk64_xor<TA, TC, LAYOUT, IN_SOFTCAP, false, false, false>),
                           grid, block, 0, stream,
                           A, W_q, W_e, C, expert_offsets, sorted_a_idx, sorted_c_idx, N, K, softcap_s);
    }
    return hipGetLastError();
}

template <typename TOut, int LAYOUT>
hipError_t dispatch_moe_ffn_relu2_impl(
    const void* X, strix_dtype_t X_dtype,
    const uint8_t* W_up_q, const uint8_t* W_up_e,
    const uint8_t* W_down_q, const uint8_t* W_down_e,
    _Float16* H_ws, _Float16* X_f16_ws, TOut* Out,
    const int32_t* expert_offsets, const int32_t* sorted_a_idx, const int32_t* sorted_c_idx,
    int num_experts, int n_tokens, int total_pairs, int K, int N_up, float softcap_s, hipStream_t stream)
{
    const bool use_gemv = (total_pairs <= num_experts * 2 || K % 64 != 0 || N_up % 64 != 0);

    // Pre-cast X from F32 -> F16 for bs >= 2 (eliminates redundant float4->half2 casts across 256 N-tiles!)
    const _Float16* X_f16 = nullptr;
    if (X_dtype == STRIX_DTYPE_F16) {
        X_f16 = (const _Float16*)X;
    } else if (n_tokens >= 2 && X_f16_ws != nullptr) {
        hipError_t err = strix_cast_f32_to_f16((const float*)X, X_f16_ws, (int64_t)n_tokens * K, stream);
        if (err != hipSuccess) return err;
        X_f16 = X_f16_ws;
    }

    if (use_gemv) {
        if (total_pairs <= 64) {
            if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
                if ((N_up % 16 == 0) && (K % 16 == 0)) {
                    // Grid = (total_pairs, N/16): consecutive pairs sharing an expert hit L2 on the same 8.7 KB tile!
                    dim3 g1(total_pairs, N_up / 16);
                    if (X_f16 != nullptr) {
                        hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs_preshuf<_Float16, _Float16, true, false, true>),
                                           g1, dim3(128), 0, stream,
                                           X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, N_up, K, softcap_s);
                    } else {
                        hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs_preshuf<float, _Float16, true, false, true>),
                                           g1, dim3(128), 0, stream,
                                           (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, N_up, K, softcap_s);
                    }
                    dim3 g2(total_pairs, K / 16);
                    hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs_preshuf<_Float16, TOut, false, true, false>),
                                       g2, dim3(128), 0, stream,
                                       H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, K, N_up, 0.0f);
                    return hipGetLastError();
                }
            }
            dim3 g1((N_up + 3) / 4, total_pairs);
            if (X_f16 != nullptr) {
                hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs<_Float16, _Float16, LAYOUT, false, true, false, true>),
                                   g1, dim3(128), 0, stream,
                                   X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, N_up, K, softcap_s);
            } else {
                hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs<float, _Float16, LAYOUT, false, true, false, true>),
                                   g1, dim3(128), 0, stream,
                                   (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, N_up, K, softcap_s);
            }
            dim3 g2((K + 3) / 4, total_pairs);
            hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs<_Float16, TOut, LAYOUT, false, false, true, false>),
                               g2, dim3(128), 0, stream,
                               H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, K, N_up, 0.0f);
        } else {
            // Stage 1: UP + softcap_relu_sqr -> contiguous sorted FP16 H_ws
            dim3 g1((N_up + 3) / 4, num_experts);
            if (X_f16 != nullptr) {
                hipLaunchKernelGGL((k_mxfp4_moe_gemv<_Float16, _Float16, LAYOUT, false, true, false, true>),
                                   g1, dim3(128), 0, stream,
                                   X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, N_up, K, softcap_s);
            } else {
                hipLaunchKernelGGL((k_mxfp4_moe_gemv<float, _Float16, LAYOUT, false, true, false, true>),
                                   g1, dim3(128), 0, stream,
                                   (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, N_up, K, softcap_s);
            }
            // Stage 2: DOWN from contiguous sorted FP16 H_ws -> Out[sorted_c_idx]
            dim3 g2((K + 3) / 4, num_experts);
            hipLaunchKernelGGL((k_mxfp4_moe_gemv<_Float16, TOut, LAYOUT, false, false, true, false>),
                               g2, dim3(128), 0, stream,
                               H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx, K, N_up, 0.0f);
        }
    } else {
        // Stage 1: UP + fast_softcap_relu_sqr -> contiguous sorted FP16 H_ws
        // 4 parallel M-stripes per (n_tile, expert) eliminate Zipfian tail stragglers & share W[e] in L2!
        dim3 g1(4, (N_up + 127) / 128, num_experts);
        if (X_f16 != nullptr) {
            hipLaunchKernelGGL((k_mxfp4_moe_wmma_bk64_xor<_Float16, _Float16, LAYOUT, false, true, false, true>),
                               g1, dim3(128), 0, stream,
                               X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, N_up, K, softcap_s);
        } else {
            hipLaunchKernelGGL((k_mxfp4_moe_wmma_bk64_xor<float, _Float16, LAYOUT, false, true, false, true>),
                               g1, dim3(128), 0, stream,
                               (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, N_up, K, softcap_s);
        }
        // Stage 2: DOWN from contiguous sorted FP16 H_ws -> Out[sorted_c_idx]
        dim3 g2(4, (K + 127) / 128, num_experts);
        hipLaunchKernelGGL((k_mxfp4_moe_wmma_bk64_xor<_Float16, TOut, LAYOUT, false, false, true, false>),
                           g2, dim3(128), 0, stream,
                           H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx, K, N_up, 0.0f);
    }
    return hipGetLastError();
}

// ============================================================================
// 3. v5 Compact 2-Bucket LPT GPU Tile Builder + Unified BM=32 / BM=64 WMMA
//    - Small experts (1..32 tok): BM=32, 20 KiB LDS (3 blocks/CU!), WMT=2 (~110 VGPRs)
//    - Large experts (>32 tok):   BM=64, 24 KiB LDS (2 blocks/CU!), LPT-ordered
//      (>64-tok hot experts emitted FIRST so consecutive stripes share W[e] in L2!)
//    - Optional FUSE_REDUCE: fuses *routing_weights + top_k atomicAdd directly
//      into Out[n_tokens, K], eliminating 62.9 MB down write + reduction kernel!
// ============================================================================
__global__ void k_moe_build_tiles(
    const int32_t* __restrict__ expert_offsets,
    int                         num_experts,
    int32_t*       __restrict__ tile_counts, // [2]: {n_small, n_large}
    int2*          __restrict__ small_tiles, // {expert, 0}
    int2*          __restrict__ large_tiles) // {expert, m_off}
{
    __shared__ int32_t s_small;
    __shared__ int32_t s_large;
    const int tid = threadIdx.x;
    if (tid == 0) { s_small = 0; s_large = 0; }
    __syncthreads();

    // Pass 1: emit small experts (1..32) and multi-stripe hot experts (>64) FIRST (LPT order!)
    for (int e = tid; e < num_experts; e += blockDim.x) {
        int m_count = expert_offsets[e + 1] - expert_offsets[e];
        if (m_count <= 0) continue;
        if (m_count <= 32) {
            int pos = atomicAdd(&s_small, 1);
            small_tiles[pos] = make_int2(e, 0);
        } else if (m_count > 64) {
            int n_stripes = (m_count + 63) >> 6;
            int pos = atomicAdd(&s_large, n_stripes);
            for (int s = 0; s < n_stripes; ++s) {
                large_tiles[pos + s] = make_int2(e, s * 64);
            }
        }
    }
    __syncthreads();

    // Pass 2: emit medium experts (33..64) into large_tiles tail
    for (int e = tid; e < num_experts; e += blockDim.x) {
        int m_count = expert_offsets[e + 1] - expert_offsets[e];
        if (m_count > 32 && m_count <= 64) {
            int pos = atomicAdd(&s_large, 1);
            large_tiles[pos] = make_int2(e, 0);
        }
    }
    __syncthreads();

    if (tid == 0) {
        tile_counts[0] = s_small;
        tile_counts[1] = s_large;
    }
}

template <int BM, typename TA, typename TC, int LAYOUT, bool OUT_SOFTCAP, bool CONTIG_A, bool CONTIG_C, bool FUSE_REDUCE>
__global__ __launch_bounds__(128, (BM == 32) ? 3 : 2)
void k_mxfp4_moe_wmma_tiled(
    const TA*      __restrict__ A,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_e,
    TC*            __restrict__ C,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_a_idx,
    const int32_t* __restrict__ sorted_c_idx,
    const int32_t* __restrict__ tile_count_ptr,
    const int2*    __restrict__ tiles,
    int N, int K, float softcap_s,
    const float*   __restrict__ routing_weights,
    int                         top_k)
{
    constexpr int WAVES_N = 4, WMT = BM / 16, WNT = 2;
    constexpr int BN = 128, BK = 64, NTHREADS = 128;
    constexpr int A_ITERS = (BM * 8) / NTHREADS; // 2 for BM=32, 4 for BM=64

    const int tile_idx = blockIdx.y;
    if (tile_idx >= *tile_count_ptr) return;

    const int2 td      = tiles[tile_idx];
    const int  expert  = td.x;
    const int  m_off   = td.y;
    const int  m_start = expert_offsets[expert];
    const int  m_end   = expert_offsets[expert + 1];
    const int  m_count = m_end - m_start;
    const int  m_rem   = (m_count - m_off < BM) ? (m_count - m_off) : BM;
    const int  active_mtiles = (m_rem + 15) >> 4;

    const int tid    = threadIdx.x;
    const int wn     = tid >> 5;
    const int lane   = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int block_n = blockIdx.x * BN;
    const int n_blocks_k = K >> 5;
    const int num_ktiles = K / BK;
    const int64_t expert_row_base = (int64_t)expert * N;

    __shared__ alignas(16) _Float16 smem_A[BM * BK]; // 4 KB (BM=32) or 8 KB (BM=64)
    __shared__ alignas(16) _Float16 smem_W[BN * BK]; // 16 KB -> 20 KB or 24 KB total!
    __shared__ int32_t  smem_a_idx[BM];

    if constexpr (!CONTIG_A) {
        if (tid < BM) smem_a_idx[tid] = (tid < m_rem) ? sorted_a_idx[m_start + m_off + tid] : -1;
        __syncthreads();
    }

    strix::float8_t acc[WMT][WNT];
    #pragma unroll
    for (int i = 0; i < WMT; ++i)
        #pragma unroll
        for (int j = 0; j < WNT; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    strix::uint4_t reg_A[A_ITERS];
    strix::uint4_t reg_W[2];
    uint8_t        reg_E[2];

    auto load_regs = [&](int kt) __attribute__((always_inline)) {
        const int k0 = kt * BK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * NTHREADS;
            int row = idx >> 1;
            int kbs = idx & 1;
            int gn = block_n + row;
            if (gn < N) {
                int64_t g_row = expert_row_base + gn;
                int kb = (k0 >> 5) + kbs;
                if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
                    int64_t tidx = ((g_row >> 4) * n_blocks_k + kb) * 16 + (g_row & 15);
                    reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + tidx * 16);
                    reg_E[it] = W_e[tidx];
                } else {
                    int64_t bidx = g_row * n_blocks_k + kb;
                    reg_W[it] = *reinterpret_cast<const strix::uint4_t*>(W_q + bidx * 16);
                    reg_E[it] = W_e[bidx];
                }
            } else {
                reg_W[it] = {0, 0, 0, 0};
                reg_E[it] = 0;
            }
        }
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            int row = idx >> 3;
            int c8  = idx & 7;
            int a_row = CONTIG_A ? (row < m_rem ? (m_start + m_off + row) : -1) : smem_a_idx[row];
            if (a_row >= 0) {
                const TA* src = A + (int64_t)a_row * K + k0 + (c8 << 3);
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
    };

    auto commit_smem = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = tid + it * NTHREADS;
            *reinterpret_cast<strix::uint4_t*>(&smem_A[strix::swz8_bk64(idx >> 3, idx & 7)]) = reg_A[it];
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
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

    load_regs(0);
    commit_smem();
    __syncthreads();

    for (int kt = 0; kt < num_ktiles; ++kt) {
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
            if (kh == 0 && kt + 1 < num_ktiles) load_regs(kt + 1);
            #pragma unroll
            for (int mi = 0; mi < WMT; ++mi) {
                if (mi < active_mtiles) {
                    int row_a = mi * 16 + lane16;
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
        }
        if (kt + 1 < num_ktiles) {
            __syncthreads();
            commit_smem();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < WMT; ++mi) {
        if (mi >= active_mtiles) break;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m_in_blk = mi * 16 + 2 * r + half_w;
            if (m_in_blk < m_rem) {
                const int c_row = CONTIG_C ? (m_start + m_off + m_in_blk) : sorted_c_idx[m_start + m_off + m_in_blk];
                if constexpr (FUSE_REDUCE) {
                    const int   tok = c_row / top_k;
                    const float rw  = routing_weights[c_row];
                    #pragma unroll
                    for (int nj = 0; nj < WNT; ++nj) {
                        const int gn = block_n + (wn * WNT + nj) * 16 + lane16;
                        if (gn < N) {
                            atomicAdd(reinterpret_cast<float*>(&C[(int64_t)tok * N + gn]), acc[mi][nj][r] * rw);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int nj = 0; nj < WNT; ++nj) {
                        const int gn = block_n + (wn * WNT + nj) * 16 + lane16;
                        if (gn < N) {
                            float v = acc[mi][nj][r];
                            if constexpr (OUT_SOFTCAP) v = strix::apply_softcap_relu_sqr(v, softcap_s);
                            C[(int64_t)c_row * N + gn] = (TC)v;
                        }
                    }
                }
            }
        }
    }
}

template <typename TOut, int LAYOUT, bool FUSE_REDUCE>
hipError_t dispatch_moe_ffn_relu2_v5_impl(
    const void* X, strix_dtype_t X_dtype,
    const uint8_t* W_up_q, const uint8_t* W_up_e,
    const uint8_t* W_down_q, const uint8_t* W_down_e,
    _Float16* H_ws, _Float16* X_f16_ws, void* tile_ws,
    const float* routing_weights, int top_k,
    TOut* Out,
    const int32_t* expert_offsets, const int32_t* sorted_a_idx, const int32_t* sorted_c_idx,
    int num_experts, int n_tokens, int total_pairs, int K, int N_up, float softcap_s, hipStream_t stream)
{
    const bool use_gemv = (total_pairs <= num_experts * 2 || K % 64 != 0 || N_up % 64 != 0);

    if constexpr (FUSE_REDUCE) {
        hipError_t err = hipMemsetAsync(Out, 0, (size_t)n_tokens * (size_t)K * sizeof(float), stream);
        if (err != hipSuccess) return err;
    }

    const _Float16* X_f16 = nullptr;
    if (X_dtype == STRIX_DTYPE_F16) {
        X_f16 = (const _Float16*)X;
    } else if (n_tokens >= 2 && X_f16_ws != nullptr) {
        hipError_t err = strix_cast_f32_to_f16((const float*)X, X_f16_ws, (int64_t)n_tokens * K, stream);
        if (err != hipSuccess) return err;
        X_f16 = X_f16_ws;
    }

    if (use_gemv) {
        if (total_pairs <= 256) {
            if constexpr (LAYOUT == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
                if ((N_up % 16 == 0) && (K % 16 == 0)) {
                    dim3 g1(total_pairs, N_up / 16);
                    if (X_f16 != nullptr) {
                        hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs_preshuf<_Float16, _Float16, true, false, true, false>),
                                           g1, dim3(128), 0, stream,
                                           X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, N_up, K, softcap_s, nullptr, 1);
                    } else {
                        hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs_preshuf<float, _Float16, true, false, true, false>),
                                           g1, dim3(128), 0, stream,
                                           (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, N_up, K, softcap_s, nullptr, 1);
                    }
                    hipError_t err = hipGetLastError();
                    if (err != hipSuccess) return err;
                    dim3 g2(total_pairs, K / 16);
                    hipLaunchKernelGGL((k_mxfp4_moe_gemv_pairs_preshuf<_Float16, TOut, false, true, false, FUSE_REDUCE>),
                                       g2, dim3(128), 0, stream,
                                       H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, K, N_up, 0.0f, routing_weights, top_k);
                    return hipGetLastError();
                }
            }
        }
        // Medium batch GEMV fallback (256 < total_pairs <= 1024 or non-preshuffled)
        dim3 g1((N_up + 3) / 4, num_experts);
        if (X_f16 != nullptr) {
            hipLaunchKernelGGL((k_mxfp4_moe_gemv<_Float16, _Float16, LAYOUT, false, true, false, true, false>),
                               g1, dim3(128), 0, stream,
                               X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, N_up, K, softcap_s, nullptr, 1);
        } else {
            hipLaunchKernelGGL((k_mxfp4_moe_gemv<float, _Float16, LAYOUT, false, true, false, true, false>),
                               g1, dim3(128), 0, stream,
                               (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx, N_up, K, softcap_s, nullptr, 1);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
        dim3 g2((K + 3) / 4, num_experts);
        hipLaunchKernelGGL((k_mxfp4_moe_gemv<_Float16, TOut, LAYOUT, false, false, true, false, FUSE_REDUCE>),
                           g2, dim3(128), 0, stream,
                           H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx, K, N_up, 0.0f, routing_weights, top_k);
        return hipGetLastError();
    }

    // Prefill v5: build compact 2-bucket LPT tiles on GPU (~1.5 us, preserves L2 weight reuse across hot expert stripes!)
    int32_t* tile_counts = reinterpret_cast<int32_t*>(tile_ws);
    int2*    small_tiles = reinterpret_cast<int2*>(reinterpret_cast<uint8_t*>(tile_ws) + 16);
    int2*    large_tiles = small_tiles + num_experts;
    const int max_large  = num_experts + (total_pairs / 64) + 1;

    hipLaunchKernelGGL(k_moe_build_tiles, dim3(1), dim3(256), 0, stream,
                       expert_offsets, num_experts, tile_counts, small_tiles, large_tiles);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    // Stage 1: UP + softcap_relu_sqr -> H_ws (large LPT BM=64 + small BM=32)
    dim3 g1_large((N_up + 127) / 128, max_large);
    dim3 g1_small((N_up + 127) / 128, num_experts);
    if (X_f16 != nullptr) {
        hipLaunchKernelGGL((k_mxfp4_moe_wmma_tiled<64, _Float16, _Float16, LAYOUT, true, false, true, false>),
                           g1_large, dim3(128), 0, stream,
                           X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx,
                           tile_counts + 1, large_tiles, N_up, K, softcap_s, nullptr, 1);
        err = hipGetLastError(); if (err != hipSuccess) return err;
        hipLaunchKernelGGL((k_mxfp4_moe_wmma_tiled<32, _Float16, _Float16, LAYOUT, true, false, true, false>),
                           g1_small, dim3(128), 0, stream,
                           X_f16, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx,
                           tile_counts + 0, small_tiles, N_up, K, softcap_s, nullptr, 1);
    } else {
        hipLaunchKernelGGL((k_mxfp4_moe_wmma_tiled<64, float, _Float16, LAYOUT, true, false, true, false>),
                           g1_large, dim3(128), 0, stream,
                           (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx,
                           tile_counts + 1, large_tiles, N_up, K, softcap_s, nullptr, 1);
        err = hipGetLastError(); if (err != hipSuccess) return err;
        hipLaunchKernelGGL((k_mxfp4_moe_wmma_tiled<32, float, _Float16, LAYOUT, true, false, true, false>),
                           g1_small, dim3(128), 0, stream,
                           (const float*)X, W_up_q, W_up_e, H_ws, expert_offsets, sorted_a_idx, sorted_c_idx,
                           tile_counts + 0, small_tiles, N_up, K, softcap_s, nullptr, 1);
    }
    err = hipGetLastError(); if (err != hipSuccess) return err;

    // Stage 2: DOWN (+ optional fused *routing_weights + top_k reduction!)
    dim3 g2_large((K + 127) / 128, max_large);
    dim3 g2_small((K + 127) / 128, num_experts);
    hipLaunchKernelGGL((k_mxfp4_moe_wmma_tiled<64, _Float16, TOut, LAYOUT, false, true, false, FUSE_REDUCE>),
                       g2_large, dim3(128), 0, stream,
                       H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx,
                       tile_counts + 1, large_tiles, K, N_up, 0.0f, routing_weights, top_k);
    err = hipGetLastError(); if (err != hipSuccess) return err;
    hipLaunchKernelGGL((k_mxfp4_moe_wmma_tiled<32, _Float16, TOut, LAYOUT, false, true, false, FUSE_REDUCE>),
                       g2_small, dim3(128), 0, stream,
                       H_ws, W_down_q, W_down_e, Out, expert_offsets, sorted_a_idx, sorted_c_idx,
                       tile_counts + 0, small_tiles, K, N_up, 0.0f, routing_weights, top_k);
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t strix_mxfp4_moe_gemm(
    const void*          A,
    strix_dtype_t        A_dtype,
    const uint8_t*       W_q,
    const uint8_t*       W_scale_e,
    strix_mxfp4_layout_t W_layout,
    void*                C,
    strix_dtype_t        C_dtype,
    const int32_t*       expert_offsets,
    const int32_t*       sorted_a_idx,
    const int32_t*       sorted_c_idx,
    int                  num_experts,
    int                  total_pairs,
    int                  N,
    int                  K,
    float                softcap_relu_sqr_s,
    hipStream_t          stream)
{
    if (num_experts <= 0 || num_experts > 1024 || total_pairs < 0 || N < 0 || K <= 0 || K % 32 != 0) {
        return hipErrorInvalidValue;
    }
    if (W_layout == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32 && N % 16 != 0) return hipErrorInvalidValue;
    if (total_pairs == 0 || N == 0) return hipSuccess;
    if (!A || !W_q || !W_scale_e || !C || !expert_offsets || !sorted_a_idx || !sorted_c_idx) {
        return hipErrorInvalidValue;
    }
    bool fuse = (softcap_relu_sqr_s > 0.0f);

    #define DISPATCH_MOE(TA, TC, FUSE) \
        switch (W_layout) { \
            case STRIX_MXFP4_LAYOUT_OCP_LINEAR: \
                return dispatch_moe_single<TA, TC, STRIX_MXFP4_LAYOUT_OCP_LINEAR, FUSE>( \
                    (const TA*)A, W_q, W_scale_e, (TC*)C, expert_offsets, sorted_a_idx, sorted_c_idx, \
                    num_experts, total_pairs, N, K, softcap_relu_sqr_s, stream); \
            case STRIX_MXFP4_LAYOUT_GGUF_SPLIT16: \
                return dispatch_moe_single<TA, TC, STRIX_MXFP4_LAYOUT_GGUF_SPLIT16, FUSE>( \
                    (const TA*)A, W_q, W_scale_e, (TC*)C, expert_offsets, sorted_a_idx, sorted_c_idx, \
                    num_experts, total_pairs, N, K, softcap_relu_sqr_s, stream); \
            case STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32: \
                return dispatch_moe_single<TA, TC, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, FUSE>( \
                    (const TA*)A, W_q, W_scale_e, (TC*)C, expert_offsets, sorted_a_idx, sorted_c_idx, \
                    num_experts, total_pairs, N, K, softcap_relu_sqr_s, stream); \
            default: return hipErrorInvalidValue; \
        }

    if (fuse) {
        if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F32) { DISPATCH_MOE(float, float, true); }
        if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F32) { DISPATCH_MOE(_Float16, float, true); }
        if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F16) { DISPATCH_MOE(float, _Float16, true); }
        if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F16) { DISPATCH_MOE(_Float16, _Float16, true); }
    } else {
        if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F32) { DISPATCH_MOE(float, float, false); }
        if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F32) { DISPATCH_MOE(_Float16, float, false); }
        if (A_dtype == STRIX_DTYPE_F32 && C_dtype == STRIX_DTYPE_F16) { DISPATCH_MOE(float, _Float16, false); }
        if (A_dtype == STRIX_DTYPE_F16 && C_dtype == STRIX_DTYPE_F16) { DISPATCH_MOE(_Float16, _Float16, false); }
    }
    #undef DISPATCH_MOE
    return hipErrorInvalidValue;
}

extern "C" hipError_t strix_mxfp4_moe_ffn_relu2(
    const void*          X,
    strix_dtype_t        X_dtype,
    const uint8_t*       W_up_q,
    const uint8_t*       W_up_e,
    const uint8_t*       W_down_q,
    const uint8_t*       W_down_e,
    strix_mxfp4_layout_t W_layout,
    void*                H_sorted_f16_ws,
    void*                X_f16_ws,
    void*                Out,
    strix_dtype_t        Out_dtype,
    const int32_t*       expert_offsets,
    const int32_t*       sorted_a_idx,
    const int32_t*       sorted_c_idx,
    int                  num_experts,
    int                  n_tokens,
    int                  total_pairs,
    int                  K,
    int                  N_up,
    float                softcap_s,
    hipStream_t          stream)
{
    if (num_experts <= 0 || num_experts > 1024 || n_tokens < 0 || total_pairs < 0 ||
        K <= 0 || N_up <= 0 || K % 32 != 0 || N_up % 32 != 0) {
        return hipErrorInvalidValue;
    }
    if (total_pairs == 0) return hipSuccess;
    if (!X || !W_up_q || !W_up_e || !W_down_q || !W_down_e || !H_sorted_f16_ws || !Out ||
        !expert_offsets || !sorted_a_idx || !sorted_c_idx) {
        return hipErrorInvalidValue;
    }

    #define DISPATCH_FFN(TOut) \
        switch (W_layout) { \
            case STRIX_MXFP4_LAYOUT_OCP_LINEAR: \
                return dispatch_moe_ffn_relu2_impl<TOut, STRIX_MXFP4_LAYOUT_OCP_LINEAR>( \
                    X, X_dtype, W_up_q, W_up_e, W_down_q, W_down_e, (_Float16*)H_sorted_f16_ws, \
                    (_Float16*)X_f16_ws, (TOut*)Out, expert_offsets, sorted_a_idx, sorted_c_idx, \
                    num_experts, n_tokens, total_pairs, K, N_up, softcap_s, stream); \
            case STRIX_MXFP4_LAYOUT_GGUF_SPLIT16: \
                return dispatch_moe_ffn_relu2_impl<TOut, STRIX_MXFP4_LAYOUT_GGUF_SPLIT16>( \
                    X, X_dtype, W_up_q, W_up_e, W_down_q, W_down_e, (_Float16*)H_sorted_f16_ws, \
                    (_Float16*)X_f16_ws, (TOut*)Out, expert_offsets, sorted_a_idx, sorted_c_idx, \
                    num_experts, n_tokens, total_pairs, K, N_up, softcap_s, stream); \
            case STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32: \
                return dispatch_moe_ffn_relu2_impl<TOut, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32>( \
                    X, X_dtype, W_up_q, W_up_e, W_down_q, W_down_e, (_Float16*)H_sorted_f16_ws, \
                    (_Float16*)X_f16_ws, (TOut*)Out, expert_offsets, sorted_a_idx, sorted_c_idx, \
                    num_experts, n_tokens, total_pairs, K, N_up, softcap_s, stream); \
            default: return hipErrorInvalidValue; \
        }

    if (Out_dtype == STRIX_DTYPE_F32) { DISPATCH_FFN(float); }
    if (Out_dtype == STRIX_DTYPE_F16) { DISPATCH_FFN(_Float16); }
    #undef DISPATCH_FFN
    return hipErrorInvalidValue;
}

extern "C" hipError_t strix_mxfp4_moe_ffn_relu2_v5(
    const void*          X,
    strix_dtype_t        X_dtype,
    const uint8_t*       W_up_q,
    const uint8_t*       W_up_e,
    const uint8_t*       W_down_q,
    const uint8_t*       W_down_e,
    strix_mxfp4_layout_t W_layout,
    void*                H_sorted_f16_ws,
    void*                X_f16_ws,
    void*                tile_ws,
    const float*         routing_weights,
    int                  top_k,
    void*                Out,
    strix_dtype_t        Out_dtype,
    const int32_t*       expert_offsets,
    const int32_t*       sorted_a_idx,
    const int32_t*       sorted_c_idx,
    int                  num_experts,
    int                  n_tokens,
    int                  total_pairs,
    int                  K,
    int                  N_up,
    float                softcap_s,
    hipStream_t          stream)
{
    if (num_experts <= 0 || num_experts > 1024 || n_tokens < 0 || total_pairs < 0 ||
        K <= 0 || N_up <= 0 || K % 32 != 0 || N_up % 32 != 0 || !tile_ws) {
        return hipErrorInvalidValue;
    }
    if (X_dtype != STRIX_DTYPE_F32 && X_dtype != STRIX_DTYPE_F16) {
        return hipErrorInvalidValue;
    }
    if (routing_weights != nullptr &&
        (Out_dtype != STRIX_DTYPE_F32 || top_k <= 0 || top_k > num_experts ||
         (int64_t)n_tokens * (int64_t)top_k != (int64_t)total_pairs)) {
        return hipErrorInvalidValue;
    }
    if (total_pairs == 0) {
        if (routing_weights != nullptr && n_tokens > 0) {
            if (!Out) return hipErrorInvalidValue;
            return hipMemsetAsync(Out, 0, (size_t)n_tokens * (size_t)K * sizeof(float), stream);
        }
        return hipSuccess;
    }
    if (!X || !W_up_q || !W_up_e || !W_down_q || !W_down_e || !H_sorted_f16_ws || !Out ||
        !expert_offsets || !sorted_a_idx || !sorted_c_idx) {
        return hipErrorInvalidValue;
    }

    #define DISPATCH_V5(TOut, FUSE_R) \
        switch (W_layout) { \
            case STRIX_MXFP4_LAYOUT_OCP_LINEAR: \
                return dispatch_moe_ffn_relu2_v5_impl<TOut, STRIX_MXFP4_LAYOUT_OCP_LINEAR, FUSE_R>( \
                    X, X_dtype, W_up_q, W_up_e, W_down_q, W_down_e, (_Float16*)H_sorted_f16_ws, \
                    (_Float16*)X_f16_ws, tile_ws, routing_weights, top_k, (TOut*)Out, \
                    expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, n_tokens, total_pairs, K, N_up, softcap_s, stream); \
            case STRIX_MXFP4_LAYOUT_GGUF_SPLIT16: \
                return dispatch_moe_ffn_relu2_v5_impl<TOut, STRIX_MXFP4_LAYOUT_GGUF_SPLIT16, FUSE_R>( \
                    X, X_dtype, W_up_q, W_up_e, W_down_q, W_down_e, (_Float16*)H_sorted_f16_ws, \
                    (_Float16*)X_f16_ws, tile_ws, routing_weights, top_k, (TOut*)Out, \
                    expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, n_tokens, total_pairs, K, N_up, softcap_s, stream); \
            case STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32: \
                return dispatch_moe_ffn_relu2_v5_impl<TOut, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, FUSE_R>( \
                    X, X_dtype, W_up_q, W_up_e, W_down_q, W_down_e, (_Float16*)H_sorted_f16_ws, \
                    (_Float16*)X_f16_ws, tile_ws, routing_weights, top_k, (TOut*)Out, \
                    expert_offsets, sorted_a_idx, sorted_c_idx, num_experts, n_tokens, total_pairs, K, N_up, softcap_s, stream); \
            default: return hipErrorInvalidValue; \
        }

    if (routing_weights != nullptr) {
        DISPATCH_V5(float, true);
    } else {
        if (Out_dtype == STRIX_DTYPE_F32) { DISPATCH_V5(float, false); }
        if (Out_dtype == STRIX_DTYPE_F16) { DISPATCH_V5(_Float16, false); }
    }
    #undef DISPATCH_V5
    return hipErrorInvalidValue;
}

extern "C" hipError_t strix_mxfp4_moe_ffn_relu2_direct_n1(
    const uint16_t* X_f16,
    const uint8_t*  W_up_q,
    const uint8_t*  W_up_e,
    const uint8_t*  W_down_q,
    const uint8_t*  W_down_e,
    uint16_t*       H_ws_f16,
    float*          Out_f32,
    const int32_t*  expert_ids,
    int             num_experts,
    int             top_k,
    int             K,
    int             N_up,
    float           softcap_s,
    hipStream_t     stream)
{
    if (num_experts <= 0 || top_k <= 0 || top_k > 64 || K <= 0 || N_up <= 0 || (K & 31) != 0 || (N_up & 31) != 0) {
        return hipErrorInvalidValue;
    }
    if (!X_f16 || !W_up_q || !W_up_e || !W_down_q || !W_down_e || !H_ws_f16 || !Out_f32 || !expert_ids) {
        return hipErrorInvalidValue;
    }

    hipLaunchKernelGGL((k_mxfp4_moe_gemv_direct_n1_preshuf<true, false>),
                       dim3(top_k, N_up / 16), dim3(128), 0, stream,
                       reinterpret_cast<const _Float16*>(X_f16), W_up_q, W_up_e,
                       H_ws_f16, expert_ids, num_experts, N_up, K, softcap_s);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL((k_mxfp4_moe_gemv_direct_n1_preshuf<false, true>),
                       dim3(top_k, K / 16), dim3(128), 0, stream,
                       reinterpret_cast<const _Float16*>(H_ws_f16), W_down_q, W_down_e,
                       Out_f32, expert_ids, num_experts, K, N_up, 0.0f);
    return hipGetLastError();
}
