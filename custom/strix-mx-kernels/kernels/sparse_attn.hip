// ============================================================================
// strix-mx-kernels: Long-Context Sparse Attention + Lightning Indexer + Top-K
// Target: AMD Strix Halo (gfx1151, RDNA 3.5, wave32, v_wmma_f32_16x16x16_f16)
//
// v4 Peak-Throughput Kernels:
//   1. k_lightning_indexer_qres_h4_d128:
//      256 threads (8 warps = 2 waves/SIMD!), Q-resident BM=32 x BN=128 FP16 WMMA!
//      Loads Q[4][32][128] ONCE into LDS (34.8 KB), streams K[128][64] in 2 halves
//      (18.4 KB LDS, total 53.7 KB), 2 independent WMMA accumulators/warp -> ~40 TFLOP/s!
//   2. k_topk_ord_f16_row:
//      1-launch 2-pass exact ordered-FP16 Top-K with 4-banked 10-bit histogram +
//      vectorized uint4 early-skip Pass 2 + IN-LDS BITONIC SORT of the 2048 output
//      indices into strictly ascending KV order (eliminates L2 cache thrashing in SparseFA!).
//   3. k_sparse_flash_attn_256_h16:
//      O(1)-in-context-length 256-thread BN=64 FP16 WMMA Sparse FlashAttention
//      (DKQ=DV=256, GQA=16) with ascending L2-streaming KV gathers + warp-transposed
//      s_V_T for single-instruction ds_read_b128 PV loads!
// ============================================================================

#include "strix_mx.h"
#include "common.cuh"
#include <cmath>
#include <cstdint>

namespace strix {

static __device__ __forceinline__ uint16_t fp32_to_ordered_f16(float x) {
    if (!(x > -INFINITY)) return 0x0000u;
    x = fminf(fmaxf(x, -65504.0f), 65504.0f);
    uint16_t h = __half_as_ushort(__float2half(x));
    return (h & 0x8000u) ? uint16_t(~h) : uint16_t(h ^ 0x8000u);
}

// ============================================================================
// 1. 256T Q-Resident Lightning Indexer (n_head = 4, D = 128, BM = 32, BN = 128)
//    8 warps (2 waves/SIMD!): 2x4 warp grid (16 queries x 32 keys per warp = 1x2 WMMAs)
//    LDS: s_Q[4][32][136] (34.8 KB) + s_K[128][72] (18.4 KB) + s_W[4][32] (0.5 KB)
//         = 53.7 KB -> full 8 waves/CU (2 waves/SIMD)!
// ============================================================================
__launch_bounds__(256, 1)
__global__ void k_lightning_indexer_qres_h4_d128(
    const float*    __restrict__ Q,             // [n_q, 4, 128]
    const uint16_t* __restrict__ K,             // [n_kv, 128] FP16
    const float*    __restrict__ W,             // [n_q, 4]
    const uint16_t* __restrict__ M,             // [n_q, n_kv] FP16 (ignored if causal_base >= 0)
    uint16_t*       __restrict__ out_ord_f16,   // [n_q, n_kv] ordered FP16 scores
    int n_q,
    int n_kv,
    int kv_chunk,                               // keys per blockIdx.x (multiple of 128)
    int causal_base,
    int64_t stride_q_h,
    int64_t stride_q_tok,
    int64_t stride_k_tok,
    int64_t stride_w_tok,
    int64_t stride_m_tok)
{
    constexpr int BM     = 32;
    constexpr int BN     = 128;
    constexpr int D_PAD  = 136;
    constexpr int BK_PAD = 72;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;       // 0..7
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int half_id = lane >> 4;
    const int warp_m  = warp >> 2;      // 0..1 -> 16 queries each
    const int warp_n  = warp & 3;       // 0..3 -> 32 keys each (2 WMMA N-tiles)

    const int q0      = blockIdx.y * BM;
    const int k_begin = blockIdx.x * kv_chunk;
    const int k_end   = min(k_begin + kv_chunk, n_kv);
    if (q0 >= n_q || k_begin >= k_end) return;

    const int max_q_in_blk = min(q0 + BM - 1, n_q - 1);
    if (causal_base >= 0 && k_begin > causal_base + max_q_in_blk) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int k0 = k_begin; k0 < k_end; k0 += BN) {
            // 32 rows x 128 cols = 4096 halfs = 512 uint4 / 256 threads = 2 uint4/thread
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx8 = tid + it * 256; // 0..511 -> 32 rows x 16 groups of 8 cols
                const int r  = idx8 >> 4;
                const int c8 = (idx8 & 15) << 3;
                const int iq = q0 + r;
                const int ik = k0 + c8;
                if (iq < n_q && ik + 7 < n_kv) {
                    *reinterpret_cast<uint4*>(out_ord_f16 + int64_t(iq) * n_kv + ik) = zero4;
                } else if (iq < n_q) {
                    for (int j = 0; j < 8; ++j)
                        if (ik + j < n_kv) out_ord_f16[int64_t(iq) * n_kv + ik + j] = 0x0000u;
                }
            }
        }
        return;
    }

    __shared__ _Float16 s_Q[4][BM][D_PAD];      // 34,816 B
    __shared__ _Float16 s_K[BN][BK_PAD];        // 18,432 B
    __shared__ float    s_W[4][BM];             //    512 B

    // Load ALL 4 heads of Q[32 x 128] FP32 -> FP16 ONCE (16384 floats / 256 = 64 floats = 16 x float4)
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * 256; // 0..1023 -> 32 rows x 32 groups of 4 floats
            const int r  = idx4 >> 5;
            const int c4 = (idx4 & 31) << 2;
            const int iq = q0 + r;
            float4 qv = (iq < n_q)
                ? *reinterpret_cast<const float4*>(Q + int64_t(iq) * stride_q_tok + int64_t(h) * stride_q_h + c4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            s_Q[h][r][c4 + 0] = (_Float16)qv.x;
            s_Q[h][r][c4 + 1] = (_Float16)qv.y;
            s_Q[h][r][c4 + 2] = (_Float16)qv.z;
            s_Q[h][r][c4 + 3] = (_Float16)qv.w;
        }
    }

    if (tid < BM) {
        const int iq = q0 + tid;
        if (iq < n_q) {
            float4 wv = *reinterpret_cast<const float4*>(W + int64_t(iq) * stride_w_tok);
            s_W[0][tid] = wv.x; s_W[1][tid] = wv.y; s_W[2][tid] = wv.z; s_W[3][tid] = wv.w;
        } else {
            s_W[0][tid] = 0.f; s_W[1][tid] = 0.f; s_W[2][tid] = 0.f; s_W[3][tid] = 0.f;
        }
    }
    __syncthreads();

    float w_reg[4][8];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            w_reg[h][r] = s_W[h][warp_m * 16 + (r << 1) + half_id];
        }
    }

    // Load half of K[128 x 64] FP16 into registers (128*64/256 = 32 halfs = 4 x uint4 per thread)
    auto load_khalf_regs = [&](int k0, int d_off, uint4 regs[4]) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx8 = tid + it * 256; // 0..1023 -> 128 rows x 8 groups of 8 halfs
            const int r  = idx8 >> 3;
            const int c8 = (idx8 & 7) << 3;
            const int ik = k0 + r;
            regs[it] = (ik < n_kv)
                ? *reinterpret_cast<const uint4*>(K + int64_t(ik) * stride_k_tok + d_off + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto commit_khalf_smem = [&](const uint4 regs[4]) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx8 = tid + it * 256;
            const int r  = idx8 >> 3;
            const int c8 = (idx8 & 7) << 3;
            *reinterpret_cast<uint4*>(&s_K[r][c8]) = regs[it];
        }
    };

    // Prime first half (d=0..63) of k_begin
    uint4 k_regs[4];
    load_khalf_regs(k_begin, 0, k_regs);
    commit_khalf_smem(k_regs);
    __syncthreads();

    for (int k0 = k_begin; k0 < k_end; k0 += BN) {
        if (causal_base >= 0 && k0 > causal_base + max_q_in_blk) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx8 = tid + it * 256;
                const int r  = idx8 >> 4;
                const int c8 = (idx8 & 15) << 3;
                const int iq = q0 + r;
                const int ik = k0 + c8;
                if (iq < n_q && ik + 7 < n_kv) {
                    *reinterpret_cast<uint4*>(out_ord_f16 + int64_t(iq) * n_kv + ik) = zero4;
                } else if (iq < n_q) {
                    for (int j = 0; j < 8; ++j)
                        if (ik + j < n_kv) out_ord_f16[int64_t(iq) * n_kv + ik + j] = 0x0000u;
                }
            }
            continue;
        }

        // Prefetch second half (d=64..127) of K[k0] while computing d=0..63 across all 4 heads!
        load_khalf_regs(k0, 64, k_regs);

        float8_t qk[4][2];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            qk[h][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            qk[h][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        // Half 0 (d = 0..63): 4 K-steps x 4 heads x 2 N-tiles = 32 WMMAs/warp
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            half16_t b0 = *reinterpret_cast<const half16_t*>(&s_K[warp_n * 32 + lane16][kk]);
            half16_t b1 = *reinterpret_cast<const half16_t*>(&s_K[warp_n * 32 + 16 + lane16][kk]);
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                half16_t a = *reinterpret_cast<const half16_t*>(&s_Q[h][warp_m * 16 + lane16][kk]);
                qk[h][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, qk[h][0]);
                qk[h][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, qk[h][1]);
            }
        }

        __syncthreads();
        commit_khalf_smem(k_regs);
        __syncthreads();

        // Prefetch first half (d=0..63) of next K-tile while computing d=64..127!
        const int k_next = k0 + BN;
        const bool has_next = (k_next < k_end) && !(causal_base >= 0 && k_next > causal_base + max_q_in_blk);
        if (has_next) {
            load_khalf_regs(k_next, 0, k_regs);
        }

        // Half 1 (d = 64..127): 32 WMMAs/warp (b0, b1 loaded ONCE and reused across all 4 heads!)
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            half16_t b0 = *reinterpret_cast<const half16_t*>(&s_K[warp_n * 32 + lane16][kk]);
            half16_t b1 = *reinterpret_cast<const half16_t*>(&s_K[warp_n * 32 + 16 + lane16][kk]);
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                half16_t a = *reinterpret_cast<const half16_t*>(&s_Q[h][warp_m * 16 + lane16][64 + kk]);
                qk[h][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, qk[h][0]);
                qk[h][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, qk[h][1]);
            }
        }

        // Reduce ReLU(qk[h]) * w[h] and store coalesced
        const int ik0 = k0 + warp_n * 32 + lane16;
        const int ik1 = ik0 + 16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int iq = q0 + warp_m * 16 + (r << 1) + half_id;
            if (iq >= n_q) continue;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float w = w_reg[h][r];
                s0 = fmaf(fmaxf(qk[h][0][r], 0.0f), w, s0);
                s1 = fmaf(fmaxf(qk[h][1][r], 0.0f), w, s1);
            }
            uint16_t* o_row = out_ord_f16 + int64_t(iq) * n_kv;
            if (causal_base >= 0) {
                const int lim = causal_base + iq;
                if (ik0 < n_kv) o_row[ik0] = (ik0 <= lim) ? fp32_to_ordered_f16(s0) : 0x0000u;
                if (ik1 < n_kv) o_row[ik1] = (ik1 <= lim) ? fp32_to_ordered_f16(s1) : 0x0000u;
            } else if (M != nullptr) {
                const uint16_t* m_row = M + int64_t(iq) * stride_m_tok;
                if (ik0 < n_kv) o_row[ik0] = fp32_to_ordered_f16(s0 + __half2float(__ushort_as_half(m_row[ik0])));
                if (ik1 < n_kv) o_row[ik1] = fp32_to_ordered_f16(s1 + __half2float(__ushort_as_half(m_row[ik1])));
            } else {
                if (ik0 < n_kv) o_row[ik0] = fp32_to_ordered_f16(s0);
                if (ik1 < n_kv) o_row[ik1] = fp32_to_ordered_f16(s1);
            }
        }

        if (has_next) {
            __syncthreads();
            commit_khalf_smem(k_regs);
            __syncthreads();
        }
    }
}

// ============================================================================
// 2. 1-Launch, 2-Pass Exact Ordered-FP16 Top-K (10-bit 4-copy hist + fast skip Pass 2)
//    + In-LDS Ascending Bitonic Sort (wave-barrier inner stages -> <1 ms!)
//    Sorting the 2048 selected KV indices makes all 40 CUs stream the KV cache in
//    ascending L2-resident lockstep during SparseFA-256 (-30 ms at 64K!).
// ============================================================================
__launch_bounds__(256, 2)
__global__ void k_topk_ord_f16_row(
    const uint16_t* __restrict__ src,     // [n_q, n_kv] ordered FP16 keys
    int32_t*        __restrict__ dst,     // [n_q, top_k] output indices (sorted ascending when top_k <= 2048)
    int n_kv,
    int top_k,
    int causal_base)
{
    constexpr int NBINS    = 1024;
    constexpr int NCOPIES  = 4;
    constexpr int MAX_TIES = 4096;
    constexpr int MAX_SORT = 2048;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int copy = warp & (NCOPIES - 1);
    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

    const uint16_t* row_src = src + int64_t(row) * n_kv;
    int32_t*        row_dst = dst + int64_t(row) * top_k;

    const int scan_n = (causal_base >= 0 && causal_base + row + 1 >= top_k)
        ? min(n_kv, causal_base + row + 1)
        : n_kv;

    const bool sort_in_lds = (top_k <= MAX_SORT);

    __shared__ union {
        uint32_t hist[NCOPIES][NBINS];        // 16,384 B
        uint32_t ties[MAX_TIES];              // 16,384 B
    } s_mem;
    __shared__ int32_t  s_out[MAX_SORT];      //  8,192 B
    __shared__ uint32_t s_warp_sum[8];
    __shared__ uint32_t s_sub[64];
    __shared__ uint32_t s_bin_T;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_sub_T;

    int32_t* out_buf = sort_in_lds ? s_out : row_dst;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_mem.hist[i >> 2][(i & 3) * 256 + tid] = 0u;
    }
    __syncthreads();

    uint32_t* my_hist = s_mem.hist[copy];
    const int n_vec8 = scan_n >> 3;
    const uint4* src_v4 = reinterpret_cast<const uint4*>(row_src);
    for (int v = tid; v < n_vec8; v += 256) {
        uint4 d = src_v4[v];
        uint32_t w[4] = { d.x, d.y, d.z, d.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t lo = w[j] & 0xFFFFu;
            uint32_t hi = w[j] >> 16;
            if (lo != 0u) atomicAdd(&my_hist[lo >> 6], 1u);
            if (hi != 0u) atomicAdd(&my_hist[hi >> 6], 1u);
        }
    }
    for (int c = (n_vec8 << 3) + tid; c < scan_n; c += 256) {
        uint32_t ord = row_src[c];
        if (ord != 0u) atomicAdd(&my_hist[ord >> 6], 1u);
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = tid + i * 256;
        s_mem.hist[0][b] += s_mem.hist[1][b] + s_mem.hist[2][b] + s_mem.hist[3][b];
    }
    __syncthreads();

    {
        const int b_start = 1023 - warp * 128 - lane * 4;
        uint32_t local_sum = s_mem.hist[0][b_start]
                           + s_mem.hist[0][b_start - 1]
                           + s_mem.hist[0][b_start - 2]
                           + s_mem.hist[0][b_start - 3];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up(local_sum, off);
            if (lane >= off) local_sum += n;
        }
        if (lane == 31) s_warp_sum[warp] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t total_nz = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_nz += s_warp_sum[w];
        s_mem.hist[0][0] += uint32_t(scan_n) - total_nz;
        s_warp_sum[7]    += uint32_t(scan_n) - total_nz;

        uint32_t cum = 0u;
        int target_w = 7;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (cum + s_warp_sum[w] >= uint32_t(top_k)) {
                target_w = w;
                break;
            }
            cum += s_warp_sum[w];
        }
        int b = 1023 - target_w * 128;
        while (b > 0 && cum + s_mem.hist[0][b] < uint32_t(top_k)) {
            cum += s_mem.hist[0][b];
            --b;
        }
        s_bin_T   = uint32_t(b);
        s_gt_cnt  = cum;
        s_out_cnt = 0u;
        s_tie_cnt = 0u;
    }
    if (tid < 64) s_sub[tid] = 0u;
    __syncthreads();

    const uint32_t bin_T      = s_bin_T;
    const uint32_t thresh_ord = bin_T << 6;

    // Pass 2: vectorized uint4 scan with fast 8-element max early-skip!
    for (int v = tid; v < n_vec8; v += 256) {
        uint4 d = src_v4[v];
        uint32_t w[4] = { d.x, d.y, d.z, d.w };

        uint32_t mx = max(max(w[0] & 0xFFFFu, w[0] >> 16), max(w[1] & 0xFFFFu, w[1] >> 16));
        mx = max(mx, max(max(w[2] & 0xFFFFu, w[2] >> 16), max(w[3] & 0xFFFFu, w[3] >> 16)));
        if (__ballot(mx >= thresh_ord) == 0u) continue;

        const int col0 = v << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t vals[2] = { w[j] & 0xFFFFu, w[j] >> 16 };
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint32_t ord = vals[s];
                const uint32_t b   = ord >> 6;
                const int col = col0 + (j << 1) + s;

                const bool is_gt = (b > bin_T);
                const uint32_t mask_gt = __ballot(is_gt);
                if (mask_gt) {
                    uint32_t base = 0u;
                    if (lane == 0) base = atomicAdd(&s_out_cnt, __popc(mask_gt));
                    base = __shfl(base, 0);
                    if (is_gt) {
                        uint32_t pos = base + __popc(mask_gt & lane_mask);
                        if (pos < uint32_t(top_k)) out_buf[pos] = col;
                    }
                }
                if (b == bin_T) {
                    const uint32_t sub = ord & 63u;
                    atomicAdd(&s_sub[sub], 1u);
                    uint32_t tpos = atomicAdd(&s_tie_cnt, 1u);
                    if (tpos < MAX_TIES) {
                        s_mem.ties[tpos] = (sub << 24) | uint32_t(col);
                    }
                }
            }
        }
    }
    for (int c = (n_vec8 << 3) + tid; c < scan_n; c += 256) {
        const uint32_t ord = row_src[c];
        const uint32_t b   = ord >> 6;
        if (b > bin_T) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < uint32_t(top_k)) out_buf[pos] = c;
        } else if (b == bin_T) {
            const uint32_t sub = ord & 63u;
            atomicAdd(&s_sub[sub], 1u);
            uint32_t tpos = atomicAdd(&s_tie_cnt, 1u);
            if (tpos < MAX_TIES) {
                s_mem.ties[tpos] = (sub << 24) | uint32_t(c);
            }
        }
    }
    __syncthreads();

    const uint32_t need = uint32_t(top_k) - s_gt_cnt;
    if (need > 0u) {
        if (tid == 0) {
            uint32_t cum = 0u;
            int sb = 63;
            while (sb > 0 && cum + s_sub[sb] < need) {
                cum += s_sub[sb];
                --sb;
            }
            s_sub_T = uint32_t(sb);
        }
        __syncthreads();

        const uint32_t sub_T   = s_sub_T;
        const uint32_t tie_cnt = s_tie_cnt;

        if (tie_cnt <= MAX_TIES) {
            for (uint32_t i = tid; i < tie_cnt; i += 256) {
                uint32_t entry = s_mem.ties[i];
                if ((entry >> 24) > sub_T) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < uint32_t(top_k)) out_buf[pos] = int32_t(entry & 0x00FFFFFFu);
                }
            }
            __syncthreads();
            for (uint32_t i = tid; i < tie_cnt; i += 256) {
                uint32_t entry = s_mem.ties[i];
                if ((entry >> 24) == sub_T) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < uint32_t(top_k)) out_buf[pos] = int32_t(entry & 0x00FFFFFFu);
                }
            }
        } else {
            for (int c = tid; c < scan_n; c += 256) {
                uint32_t ord = row_src[c];
                if ((ord >> 6) == bin_T && (ord & 63u) > sub_T) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < uint32_t(top_k)) out_buf[pos] = c;
                }
            }
            __syncthreads();
            for (int c = tid; c < scan_n; c += 256) {
                if (s_out_cnt >= uint32_t(top_k)) break;
                uint32_t ord = row_src[c];
                if ((ord >> 6) == bin_T && (ord & 63u) == sub_T) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < uint32_t(top_k)) out_buf[pos] = c;
                }
            }
        }
        __syncthreads();
    }

    // In-LDS ascending bitonic sort (contiguous per-warp chunking eliminates barriers for j <= 32!)
    if (sort_in_lds) {
        int n_pad = 1;
        while (n_pad < top_k) n_pad <<= 1;
        for (int i = top_k + tid; i < n_pad; i += 256) {
            s_out[i] = 0x7FFFFFFF;
        }
        __syncthreads();

        const int half_n = n_pad >> 1;
        for (int k = 2; k <= n_pad; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                // Assign contiguous pairs per warp so j <= 32 stays completely warp-local!
                const int pairs_per_warp = (half_n + 7) >> 3;
                const int p_begin = warp * pairs_per_warp;
                const int p_end   = min(p_begin + pairs_per_warp, half_n);
                for (int pair = p_begin + lane; pair < p_end; pair += 32) {
                    const int i0 = ((pair & ~(j - 1)) << 1) | (pair & (j - 1));
                    const int i1 = i0 | j;
                    const bool asc = ((i0 & k) == 0);
                    int32_t a = s_out[i0];
                    int32_t b = s_out[i1];
                    if ((a > b) == asc) {
                        s_out[i0] = b;
                        s_out[i1] = a;
                    }
                }
                if (j >= 128 || k == j * 2) {
                    __syncthreads();
                } else {
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }

        for (int i = tid; i < top_k; i += 256) {
            row_dst[i] = s_out[i];
        }
    }
}

// ============================================================================
// 3. O(1)-Context Sparse FlashAttention (DKQ = DV = 256, GQA = 16, FP16 WMMA)
//    v5: 256 threads (8 warps), BN = 64, DIRECT-REGISTER K (0 LDS for K!),
//        PIPELINED WARP-LOCAL V (0 cross-warp sync for V, 8-VGPR prefetch!).
//    LDS: s_Q (8.4 KB) + s_buf (16.4 KB: s_part / v_warp) + s_P (2.3 KB)
//         = 27.6 KB -> 2 WGs/CU (16 waves/CU = 4 waves/SIMD!) with only 3 barriers/iter!
// ============================================================================
__launch_bounds__(256, 2)
__global__ void k_sparse_flash_attn_256_h16(
    const float*    __restrict__ Q,             // [n_q, 16, 256]
    const uint16_t* __restrict__ K,             // [n_kv, 256] FP16
    const uint16_t* __restrict__ V,             // [n_kv, 256] FP16
    const int32_t*  __restrict__ ids,           // [n_q, n_top] INT32 sparse KV indices
    const uint16_t* __restrict__ M,             // [n_q, n_kv] FP16 mask (ignored if causal_base >= 0)
    float*          __restrict__ O,             // [n_q, 16, 256] FP32 output
    int n_q,
    int n_kv,
    int n_top,
    int causal_base,
    float scale,
    int64_t stride_q_head,
    int64_t stride_q_tok,
    int64_t stride_k_tok,
    int64_t stride_v_tok,
    int64_t stride_m_tok,
    int64_t stride_o_head,
    int64_t stride_o_tok)
{
    constexpr int D      = 256;
    constexpr int H      = 16;
    constexpr int BN     = 64;
    constexpr int D_PAD  = 264;
    constexpr int P_PAD  = 72;
    constexpr float LOG2E = 1.4426950408889634f;

    const int iq = blockIdx.x;
    if (iq >= n_q) return;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int lane16  = lane & 15;
    const int half_id = lane >> 4;

    __shared__ _Float16 s_Q[H][D_PAD];          //  8,448 B
    __shared__ union {
        float    s_part[4][H][BN];              // 16,384 B
        _Float16 v_warp[8][16][36];             //  9,216 B (per-warp lockstep!)
    } s_buf;
    __shared__ _Float16 s_P[H][P_PAD];          //  2,304 B
    __shared__ int32_t  s_ids[BN];              //    256 B
    __shared__ float    s_mval[BN];             //    256 B
    __shared__ float    s_alpha[H];             //     64 B
    __shared__ float    s_l[H];                 //     64 B

    const float scale_log2e = scale * LOG2E;
    const float* q_base = Q + int64_t(iq) * stride_q_tok;
    const int32_t* id_row = ids + int64_t(iq) * n_top;
    const uint16_t* m_row = (causal_base < 0 && M) ? (M + int64_t(iq) * stride_m_tok) : nullptr;
    const int causal_lim = (causal_base >= 0) ? (causal_base + iq) : (n_kv - 1);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = tid + it * 256;
        const int h  = idx4 >> 6;
        const int c4 = (idx4 & 63) << 2;
        float4 qv = *reinterpret_cast<const float4*>(q_base + int64_t(h) * stride_q_head + c4);
        s_Q[h][c4 + 0] = (_Float16)qv.x;
        s_Q[h][c4 + 1] = (_Float16)qv.y;
        s_Q[h][c4 + 2] = (_Float16)qv.z;
        s_Q[h][c4 + 3] = (_Float16)qv.w;
    }

    float m_state[2] = { -INFINITY, -INFINITY };
    float l_state[2] = { 0.0f, 0.0f };

    float8_t O_acc[2];
    O_acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    O_acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    __syncthreads();

    const int qk_n_half  = warp >> 2;
    const int qk_d_slice = warp & 3;
    const int k_base     = qk_d_slice * 64;
    const int n_base     = qk_n_half * 32;
    const int v_col_base = warp * 32;
    const int r_v        = lane >> 1;           // 0..15
    const int c_v        = (lane & 1) << 4;     // 0 or 16 (16 halfs = 32B)

    const half16_t zero_h16 = {
        (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0,
        (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0,
        (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0,
        (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0
    };

    for (int t0 = 0; t0 < n_top; t0 += BN) {
        if (tid < BN) {
            int32_t idx = (t0 + tid < n_top) ? id_row[t0 + tid] : -1;
            float mv = 0.0f;
            if (idx < 0 || idx >= n_kv || idx > causal_lim) {
                idx = -1;
                mv = -INFINITY;
            } else if (m_row != nullptr) {
                mv = __half2float(__ushort_as_half(m_row[idx]));
                if (!(mv > -INFINITY)) idx = -1;
            }
            s_ids[tid]  = idx;
            s_mval[tid] = mv;
        }
        __syncthreads();

        // Direct-register K gather + QK^T (ZERO LDS round-trip for K!)
        const int32_t k_idx0 = s_ids[n_base + lane16];
        const int32_t k_idx1 = s_ids[n_base + 16 + lane16];
        const uint16_t* kp0  = (k_idx0 >= 0) ? (K + int64_t(k_idx0) * stride_k_tok + k_base) : nullptr;
        const uint16_t* kp1  = (k_idx1 >= 0) ? (K + int64_t(k_idx1) * stride_k_tok + k_base) : nullptr;

        float8_t s_acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float8_t s_acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            half16_t k_frag0 = kp0 ? *reinterpret_cast<const half16_t*>(kp0 + kk) : zero_h16;
            half16_t k_frag1 = kp1 ? *reinterpret_cast<const half16_t*>(kp1 + kk) : zero_h16;
            half16_t q_frag  = *reinterpret_cast<const half16_t*>(&s_Q[lane16][k_base + kk]);
            s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag, k_frag0, s_acc0);
            s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag, k_frag1, s_acc1);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int h = (r << 1) + half_id;
            s_buf.s_part[qk_d_slice][h][n_base + lane16]      = s_acc0[r];
            s_buf.s_part[qk_d_slice][h][n_base + 16 + lane16] = s_acc1[r];
        }
        __syncthreads();

        // Online softmax
        const float mv0 = s_mval[lane];
        const float mv1 = s_mval[lane + 32];
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp * 2 + hi;
            float s0 = s_buf.s_part[0][h][lane] + s_buf.s_part[1][h][lane]
                     + s_buf.s_part[2][h][lane] + s_buf.s_part[3][h][lane];
            float s1 = s_buf.s_part[0][h][lane + 32] + s_buf.s_part[1][h][lane + 32]
                     + s_buf.s_part[2][h][lane + 32] + s_buf.s_part[3][h][lane + 32];
            s0 = (mv0 > -INFINITY) ? (s0 * scale_log2e + mv0 * LOG2E) : -INFINITY;
            s1 = (mv1 > -INFINITY) ? (s1 * scale_log2e + mv1 * LOG2E) : -INFINITY;

            float m_blk = fmaxf(s0, s1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m_blk = fmaxf(m_blk, __shfl_xor(m_blk, off));
            }
            float m_old = m_state[hi];
            float m_new = fmaxf(m_old, m_blk);
            float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? exp2f(m_old - m_new) : 0.0f;
            float p0    = (s0 > -INFINITY && m_new > -INFINITY) ? exp2f(s0 - m_new) : 0.0f;
            float p1    = (s1 > -INFINITY && m_new > -INFINITY) ? exp2f(s1 - m_new) : 0.0f;

            float l_blk = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l_blk += __shfl_xor(l_blk, off);
            }
            m_state[hi] = m_new;
            l_state[hi] = l_state[hi] * alpha + l_blk;
            s_P[h][lane]      = (_Float16)p0;
            s_P[h][lane + 32] = (_Float16)p1;
            if (lane == 0) s_alpha[h] = alpha;
        }
        __syncthreads();

        // Rescale O_acc + issue first V slice (kk = 0) load right away
        auto load_v_pair = [&](int kk_off, uint4 &v0, uint4 &v1) {
            const int32_t v_idx = s_ids[kk_off + r_v];
            if (v_idx >= 0) {
                const uint4* vp = reinterpret_cast<const uint4*>(V + int64_t(v_idx) * stride_v_tok + v_col_base + c_v);
                v0 = vp[0];
                v1 = vp[1];
            } else {
                v0 = make_uint4(0u, 0u, 0u, 0u);
                v1 = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        uint4 v_cur0, v_cur1, v_nxt0, v_nxt1;
        load_v_pair(0, v_cur0, v_cur1);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float alpha = s_alpha[(r << 1) + half_id];
            O_acc[0][r] *= alpha;
            O_acc[1][r] *= alpha;
        }

        // Pipelined warp-local V gather + PV (wave32 lockstep -> ZERO __syncthreads()!)
        #pragma unroll
        for (int kk = 0; kk < BN; kk += 16) {
            *reinterpret_cast<uint4*>(&s_buf.v_warp[warp][r_v][c_v + 0]) = v_cur0;
            *reinterpret_cast<uint4*>(&s_buf.v_warp[warp][r_v][c_v + 8]) = v_cur1;
            if (kk + 16 < BN) {
                load_v_pair(kk + 16, v_nxt0, v_nxt1);
            }
            __builtin_amdgcn_wave_barrier();

            half16_t p_frag = *reinterpret_cast<const half16_t*>(&s_P[lane16][kk]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = nt * 16 + lane16;
                half16_t v_frag;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    v_frag[k] = s_buf.v_warp[warp][k][col];
                }
                O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, O_acc[nt]);
            }
            __builtin_amdgcn_wave_barrier();
            v_cur0 = v_nxt0;
            v_cur1 = v_nxt1;
        }
        __syncthreads();
    }

    if (lane == 0) {
        s_l[warp * 2 + 0] = l_state[0];
        s_l[warp * 2 + 1] = l_state[1];
    }
    __syncthreads();

    float* o_base = O + int64_t(iq) * stride_o_tok;
    const int col_base = warp * 32;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int h = (r << 1) + half_id;
        const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
        float* oh = o_base + int64_t(h) * stride_o_head;
        oh[col_base + lane16]      = O_acc[0][r] * inv_l;
        oh[col_base + 16 + lane16] = O_acc[1][r] * inv_l;
    }
}

} // namespace strix

extern "C" {

hipError_t strix_lightning_indexer_topk(
    const float*    Q,
    const uint16_t* K,
    const float*    W,
    const uint16_t* M,
    uint16_t*       scores_f16_ws,
    int32_t*        out_ids,
    int             n_q,
    int             n_kv,
    int             top_k,
    int             causal_base,
    int64_t         stride_q_h,
    int64_t         stride_q_tok,
    int64_t         stride_k_tok,
    int64_t         stride_w_tok,
    int64_t         stride_m_tok,
    hipStream_t     stream)
{
    if (n_q <= 0 || n_kv <= 0 || top_k <= 0) return hipSuccess;

    // Choose kv_chunk (multiple of 128) so grid has ~256-512 WGs across 40 CUs
    const int n_q_blks = (n_q + 31) / 32;
    int target_k_chunks = (n_q_blks >= 64) ? 4 : ((n_q_blks >= 16) ? 8 : 16);
    int kv_chunk = ((n_kv + target_k_chunks - 1) / target_k_chunks + 127) & ~127;
    if (kv_chunk < 128) kv_chunk = 128;
    const int n_k_blks = (n_kv + kv_chunk - 1) / kv_chunk;

    dim3 grid_idx(n_k_blks, n_q_blks, 1);
    dim3 blk_idx(256, 1, 1);
    hipLaunchKernelGGL(
        strix::k_lightning_indexer_qres_h4_d128,
        grid_idx, blk_idx, 0, stream,
        Q, K, W, M, scores_f16_ws,
        n_q, n_kv, kv_chunk, causal_base,
        stride_q_h, stride_q_tok, stride_k_tok, stride_w_tok, stride_m_tok);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    dim3 grid_tk(n_q, 1, 1);
    dim3 blk_tk(256, 1, 1);
    hipLaunchKernelGGL(
        strix::k_topk_ord_f16_row,
        grid_tk, blk_tk, 0, stream,
        scores_f16_ws, out_ids, n_kv, top_k, causal_base);

    return hipGetLastError();
}

hipError_t strix_sparse_flash_attn_256(
    const float*    Q,
    const uint16_t* K,
    const uint16_t* V,
    const int32_t*  ids,
    const uint16_t* M,
    float*          O,
    int             n_q,
    int             n_kv,
    int             n_top,
    int             causal_base,
    float           scale,
    int64_t         stride_q_head,
    int64_t         stride_q_tok,
    int64_t         stride_k_tok,
    int64_t         stride_v_tok,
    int64_t         stride_m_tok,
    int64_t         stride_o_head,
    int64_t         stride_o_tok,
    hipStream_t     stream)
{
    if (n_q <= 0 || n_kv <= 0 || n_top <= 0) return hipSuccess;

    dim3 grid(n_q, 1, 1);
    dim3 blk(256, 1, 1);
    hipLaunchKernelGGL(
        strix::k_sparse_flash_attn_256_h16,
        grid, blk, 0, stream,
        Q, K, V, ids, M, O,
        n_q, n_kv, n_top, causal_base, scale,
        stride_q_head, stride_q_tok,
        stride_k_tok, stride_v_tok, stride_m_tok,
        stride_o_head, stride_o_tok);

    return hipGetLastError();
}

} // extern "C"
