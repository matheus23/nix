#include "strix_mx.h"
#include "common.cuh"
#include <cstring>

namespace {

// GGUF block_mxfp4 is 17 bytes: uint8_t e; uint8_t qs[16];
// Nibble order in GGUF: qs[j] low nibble = k=j (0..15), high nibble = k=j+16 (16..31).
// OCP linear nibble order: out[j] low nibble = k=2*j, high nibble = k=2*j+1.
__global__ void k_mxfp4_from_gguf(
    const uint8_t* __restrict__ gguf_bytes,
    uint8_t*       __restrict__ out_q,
    uint8_t*       __restrict__ out_e,
    int64_t num_rows,
    int     n_blocks_k,
    int     out_layout)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blocks = num_rows * n_blocks_k;
    if (idx >= total_blocks) return;

    int64_t row = idx / n_blocks_k;
    int     kb  = (int)(idx % n_blocks_k);

    const uint8_t* blk = gguf_bytes + idx * 17;
    uint8_t e = blk[0];
    const uint8_t* qs = blk + 1;

    uint8_t packed[16];
    if (out_layout == STRIX_MXFP4_LAYOUT_GGUF_SPLIT16) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) packed[j] = qs[j];
    } else {
        // Reorder GGUF split-half (lo=0..15, hi=16..31) -> OCP interleaved (lo=2j, hi=2j+1)
        // First half (k = 0..15): from low nibbles of qs[0..15]
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t n0 = qs[2 * j]     & 0x0Fu;
            uint8_t n1 = qs[2 * j + 1] & 0x0Fu;
            packed[j] = (uint8_t)(n0 | (n1 << 4));
        }
        // Second half (k = 16..31): from high nibbles of qs[0..15]
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t n0 = (qs[2 * j]     >> 4) & 0x0Fu;
            uint8_t n1 = (qs[2 * j + 1] >> 4) & 0x0Fu;
            packed[8 + j] = (uint8_t)(n0 | (n1 << 4));
        }
    }

    if (out_layout == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
        // Preshuffled tile layout:
        // Group rows in tiles of 16: row_tile = row / 16, r = row % 16.
        // For each (row_tile, kb): 16 rows * 16 bytes = 256 bytes contiguous!
        // Specifically: out_q[((row_tile * n_blocks_k + kb) * 16 + r) * 16 + 0..15]
        // Scales:       out_e[(row_tile * n_blocks_k + kb) * 16 + r]
        // (Note: works cleanly for any num_rows multiple of 16, which holds for all LLM matrices!)
        int64_t row_tile = row >> 4;
        int     r        = (int)(row & 15);
        int64_t tile_idx = (row_tile * n_blocks_k + kb) * 16 + r;
        uint8_t* dst = out_q + tile_idx * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = packed[j];
        out_e[tile_idx] = e;
    } else {
        uint8_t* dst = out_q + idx * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) dst[j] = packed[j];
        out_e[idx] = e;
    }
}

__global__ void k_mxfp4_preshuffle(
    const uint8_t* __restrict__ in_q,
    const uint8_t* __restrict__ in_e,
    uint8_t*       __restrict__ out_q,
    uint8_t*       __restrict__ out_e,
    int64_t num_rows,
    int     n_blocks_k,
    int     gguf_nibble_order)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blocks = num_rows * n_blocks_k;
    if (idx >= total_blocks) return;

    int64_t row = idx / n_blocks_k;
    int     kb  = (int)(idx % n_blocks_k);

    const uint8_t* src = in_q + idx * 16;
    uint8_t packed[16];
    if (gguf_nibble_order) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            packed[j]     = (uint8_t)((src[2*j] & 0x0Fu) | ((src[2*j+1] & 0x0Fu) << 4));
            packed[8 + j] = (uint8_t)((src[2*j] >> 4)    | ((src[2*j+1] >> 4)    << 4));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) packed[j] = src[j];
    }

    int64_t row_tile = row >> 4;
    int     r        = (int)(row & 15);
    int64_t tile_idx = (row_tile * n_blocks_k + kb) * 16 + r;
    uint8_t* dst = out_q + tile_idx * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) dst[j] = packed[j];
    out_e[tile_idx] = in_e[idx];
}

// GGUF block_q8_0 is 34 bytes: uint16_t d (fp16); int8_t qs[32];
__global__ void k_q8_0_from_gguf(
    const uint8_t* __restrict__ gguf_bytes,
    int8_t*        __restrict__ out_q,
    uint16_t*      __restrict__ out_d,
    int64_t num_rows,
    int     n_blocks_k,
    int     preshuf)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blocks = num_rows * n_blocks_k;
    if (idx >= total_blocks) return;

    const uint8_t* blk = gguf_bytes + idx * 34;
    uint16_t d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);

    int64_t dst_blk = idx;
    if (preshuf) {
        int64_t row = idx / n_blocks_k;
        int     kb  = (int)(idx % n_blocks_k);
        dst_blk = ((row >> 4) * n_blocks_k + kb) * 16 + (row & 15);
    }

    out_d[dst_blk] = d;
    int8_t* dst = out_q + dst_blk * 32;
    const int8_t* src = (const int8_t*)(blk + 2);
    #pragma unroll
    for (int j = 0; j < 32; ++j) dst[j] = src[j];
}

// Fast single-block CSR sorter for MoE routing (supports up to 1024 experts, any n_tokens * top_k)
__global__ void k_moe_sort_tokens(
    const int32_t* __restrict__ ids,
    int n_tokens,
    int top_k,
    int ids_row_stride,
    int num_experts,
    int a_broadcast_topk,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_a_idx,
    int32_t* __restrict__ sorted_c_idx)
{
    extern __shared__ int32_t smem[]; // 2 * num_experts ints: counts + cursors
    int32_t* counts  = smem;
    int32_t* cursors = smem + num_experts;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    for (int e = tid; e < num_experts; e += nthreads) {
        counts[e] = 0;
    }
    __syncthreads();

    int total_pairs = n_tokens * top_k;
    for (int p = tid; p < total_pairs; p += nthreads) {
        int tok = p / top_k;
        int k   = p % top_k;
        int e   = ids[tok * ids_row_stride + k];
        if ((unsigned)e < (unsigned)num_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    // Parallel 256-thread exclusive prefix sum in LDS (supports up to 1024 experts in <1 us!)
    // Step 1: each thread computes local sum of up to 4 consecutive experts
    int base = tid * 4;
    int c0 = (base + 0 < num_experts) ? counts[base + 0] : 0;
    int c1 = (base + 1 < num_experts) ? counts[base + 1] : 0;
    int c2 = (base + 2 < num_experts) ? counts[base + 2] : 0;
    int c3 = (base + 3 < num_experts) ? counts[base + 3] : 0;
    int tsum = c0 + c1 + c2 + c3;

    // Step 2: intra-wave inclusive scan across 32 lanes
    int lane = tid & 31;
    int wave = tid >> 5;
    int wval = tsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up(wval, off, 32);
        if (lane >= off) wval += n;
    }
    __shared__ int32_t wave_sums[8];
    if (lane == 31) wave_sums[wave] = wval;
    __syncthreads();

    // Step 3: scan 8 wave totals in wave 0
    if (tid < 8) {
        int v = wave_sums[tid];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n = __shfl_up(v, off, 8);
            if (tid >= off) v += n;
        }
        wave_sums[tid] = v;
    }
    __syncthreads();

    int wave_off = (wave > 0) ? wave_sums[wave - 1] : 0;
    int exc_base = wave_off + wval - tsum;
    if (base + 0 < num_experts) { expert_offsets[base + 0] = exc_base;                cursors[base + 0] = exc_base; }
    if (base + 1 < num_experts) { expert_offsets[base + 1] = exc_base + c0;           cursors[base + 1] = exc_base + c0; }
    if (base + 2 < num_experts) { expert_offsets[base + 2] = exc_base + c0 + c1;      cursors[base + 2] = exc_base + c0 + c1; }
    if (base + 3 < num_experts) { expert_offsets[base + 3] = exc_base + c0 + c1 + c2; cursors[base + 3] = exc_base + c0 + c1 + c2; }
    if (tid == 0) {
        expert_offsets[num_experts] = wave_sums[7];
    }
    __syncthreads();

    // Scatter pairs into sorted CSR arrays
    for (int p = tid; p < total_pairs; p += nthreads) {
        int tok = p / top_k;
        int k   = p % top_k;
        int e   = ids[tok * ids_row_stride + k];
        if ((unsigned)e < (unsigned)num_experts) {
            int pos = atomicAdd(&cursors[e], 1);
            sorted_a_idx[pos] = a_broadcast_topk ? tok : p;
            sorted_c_idx[pos] = p;
        }
    }
}

// Fast vectorized F32 -> F16 cast
__global__ void k_cast_f32_to_f16(const float* __restrict__ src, _Float16* __restrict__ dst, int64_t n) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 v = *reinterpret_cast<const float4*>(src + idx);
        strix::half2_t h[2] = { {(_Float16)v.x, (_Float16)v.y}, {(_Float16)v.z, (_Float16)v.w} };
        strix::uint2_t u;
        __builtin_memcpy(&u, h, 8);
        *reinterpret_cast<strix::uint2_t*>(dst + idx) = u;
    } else {
        for (int64_t i = idx; i < n; ++i) dst[i] = (_Float16)src[i];
    }
}

} // namespace

extern "C" {

hipError_t strix_cast_f32_to_f16(
    const float* src,
    void*        dst_f16,
    int64_t      n_elems,
    hipStream_t  stream)
{
    if (n_elems < 0) return hipErrorInvalidValue;
    if (n_elems == 0) return hipSuccess;
    if (!src || !dst_f16) return hipErrorInvalidValue;
    int64_t n4 = (n_elems + 3) / 4;
    int threads = 256;
    int blocks = (int)((n4 + threads - 1) / threads);
    hipLaunchKernelGGL(k_cast_f32_to_f16, dim3(blocks), dim3(threads), 0, stream,
                       src, (_Float16*)dst_f16, n_elems);
    return hipGetLastError();
}

hipError_t strix_mxfp4_from_gguf(
    const void* gguf_blocks,
    uint8_t*    out_weight_q,
    uint8_t*    out_scale_e,
    int64_t     num_rows,
    int         K,
    strix_mxfp4_layout_t out_layout,
    hipStream_t stream)
{
    if (num_rows < 0 || K <= 0 || K % 32 != 0) return hipErrorInvalidValue;
    if (out_layout != STRIX_MXFP4_LAYOUT_OCP_LINEAR &&
        out_layout != STRIX_MXFP4_LAYOUT_GGUF_SPLIT16 &&
        out_layout != STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32) {
        return hipErrorInvalidValue;
    }
    if (out_layout == STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32 && num_rows % 16 != 0) {
        return hipErrorInvalidValue;
    }
    if (num_rows == 0) return hipSuccess;
    if (!gguf_blocks || !out_weight_q || !out_scale_e) return hipErrorInvalidValue;
    int n_blocks_k = K / 32;
    int64_t total = num_rows * n_blocks_k;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    hipLaunchKernelGGL(k_mxfp4_from_gguf, dim3(blocks), dim3(threads), 0, stream,
                       (const uint8_t*)gguf_blocks, out_weight_q, out_scale_e,
                       num_rows, n_blocks_k, (int)out_layout);
    return hipGetLastError();
}

hipError_t strix_mxfp4_preshuffle(
    const uint8_t* in_weight_q,
    const uint8_t* in_scale_e,
    uint8_t*       out_weight_q,
    uint8_t*       out_scale_e,
    int64_t        num_rows,
    int            K,
    int            gguf_nibble_order,
    hipStream_t    stream)
{
    if (num_rows < 0 || K <= 0 || K % 32 != 0 || num_rows % 16 != 0) return hipErrorInvalidValue;
    if (num_rows == 0) return hipSuccess;
    if (!in_weight_q || !in_scale_e || !out_weight_q || !out_scale_e) return hipErrorInvalidValue;
    int n_blocks_k = K / 32;
    int64_t total = num_rows * n_blocks_k;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    hipLaunchKernelGGL(k_mxfp4_preshuffle, dim3(blocks), dim3(threads), 0, stream,
                       in_weight_q, in_scale_e, out_weight_q, out_scale_e,
                       num_rows, n_blocks_k, gguf_nibble_order);
    return hipGetLastError();
}

hipError_t strix_q8_0_from_gguf(
    const void* gguf_blocks,
    int8_t*     out_weight_q,
    uint16_t*   out_scale_f16,
    int64_t     num_rows,
    int         K,
    hipStream_t stream)
{
    if (num_rows < 0 || K <= 0 || K % 32 != 0) return hipErrorInvalidValue;
    if (num_rows == 0) return hipSuccess;
    if (!gguf_blocks || !out_weight_q || !out_scale_f16) return hipErrorInvalidValue;
    int n_blocks_k = K / 32;
    int64_t total = num_rows * n_blocks_k;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    hipLaunchKernelGGL(k_q8_0_from_gguf, dim3(blocks), dim3(threads), 0, stream,
                       (const uint8_t*)gguf_blocks, out_weight_q, out_scale_f16,
                       num_rows, n_blocks_k, 0);
    return hipGetLastError();
}

hipError_t strix_q8_0_from_gguf_preshuf(
    const void* gguf_blocks,
    int8_t*     out_weight_q,
    uint16_t*   out_scale_f16,
    int64_t     num_rows,
    int         K,
    hipStream_t stream)
{
    if (num_rows < 0 || K <= 0 || K % 32 != 0 || num_rows % 16 != 0) return hipErrorInvalidValue;
    if (num_rows == 0) return hipSuccess;
    if (!gguf_blocks || !out_weight_q || !out_scale_f16) return hipErrorInvalidValue;
    int n_blocks_k = K / 32;
    int64_t total = num_rows * n_blocks_k;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    hipLaunchKernelGGL(k_q8_0_from_gguf, dim3(blocks), dim3(threads), 0, stream,
                       (const uint8_t*)gguf_blocks, out_weight_q, out_scale_f16,
                       num_rows, n_blocks_k, 1);
    return hipGetLastError();
}

hipError_t strix_moe_sort_tokens(
    const int32_t* ids,
    int            n_tokens,
    int            top_k,
    int            ids_row_stride,
    int            num_experts,
    int            a_broadcast_topk,
    int32_t*       expert_offsets,
    int32_t*       sorted_a_idx,
    int32_t*       sorted_c_idx,
    hipStream_t    stream)
{
    if (num_experts <= 0 || num_experts > 1024 || n_tokens < 0 || top_k <= 0 || ids_row_stride < top_k) {
        return hipErrorInvalidValue;
    }
    if (!expert_offsets || (n_tokens > 0 && (!ids || !sorted_a_idx || !sorted_c_idx))) {
        return hipErrorInvalidValue;
    }
    size_t smem = (size_t)num_experts * 2 * sizeof(int32_t);
    hipLaunchKernelGGL(k_moe_sort_tokens, dim3(1), dim3(256), smem, stream,
                       ids, n_tokens, top_k, ids_row_stride, num_experts,
                       a_broadcast_topk, expert_offsets, sorted_a_idx, sorted_c_idx);
    return hipGetLastError();
}

} // extern "C"
