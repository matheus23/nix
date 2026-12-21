#pragma once

// ============================================================================
// strix-mx-kernels -> ggml-cuda / ggml-hip adapter
// ============================================================================
// Fuses the 7-op ReLU^2 / softcap-ReLU^2 MoE FFN subgraph:
//   [i+0] MUL_MAT_ID(W_up[MXFP4], X, ids)
//   [i+1] SCALE(1/s)
//   [i+2] TANH
//   [i+3] SCALE(s)
//   [i+4] RELU
//   [i+5] SQR
//   [i+6] MUL_MAT_ID(W_down[MXFP4], act, ids)
// into strix_mxfp4_moe_ffn_relu2() with zero extra steady-state VRAM via
// lazy in-place GGUF -> PRESHUFFLED_W32 repacking (exact same 17B/32-block size).
//
// Controlled by env var STRIX_MX_MOE (default: enabled; set STRIX_MX_MOE=0 to disable).
// ============================================================================

#include "strix_mx.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>

static inline bool strix_ggml_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static inline bool strix_mx_moe_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("STRIX_MX_MOE");
        if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

struct strix_mxfp4_repacked_view {
    const uint8_t * W_q;
    const uint8_t * W_e;
};

// Lazily repacks a contiguous GGML_TYPE_MXFP4 weight tensor in-place from
// GGUF 17B interleaved blocks into split PRESHUFFLED_W32 layout:
//   [ W_q: num_rows * (K/2) bytes | W_e: num_rows * (K/32) bytes ]
// Exact same byte count (17 bytes per 32 weights) -> 0 bytes extra steady-state VRAM.
// Uses a dedicated non-blocking stream so it is safe even during relaxed HIP graph capture.
static inline strix_mxfp4_repacked_view strix_ggml_ensure_preshuffled_mxfp4(
    const ggml_tensor * W,
    hipStream_t         main_stream)
{
    const int     K        = (int) W->ne[0];
    const int64_t num_rows = W->ne[1] * W->ne[2];
    const size_t  q_bytes  = (size_t) num_rows * (size_t) (K / 2);
    const size_t  e_bytes  = (size_t) num_rows * (size_t) (K / 32);
    const size_t  total    = q_bytes + e_bytes;

    static std::mutex                       s_mtx;
    static std::unordered_set<const void *> s_repacked;
    static hipStream_t                      s_repack_stream = nullptr;

    {
        std::lock_guard<std::mutex> lk(s_mtx);
        if (s_repacked.find(W->data) == s_repacked.end()) {
            GGML_ASSERT(total == ggml_nbytes(W));

            if (s_repack_stream == nullptr) {
                CUDA_CHECK(hipStreamCreateWithFlags(&s_repack_stream, hipStreamNonBlocking));
            }

            hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(main_stream, &cap) == hipSuccess && cap == hipStreamCaptureStatusNone) {
                CUDA_CHECK(hipStreamSynchronize(main_stream));
            }

            uint8_t * tmp = nullptr;
            CUDA_CHECK(hipMalloc(&tmp, total));
            CUDA_CHECK(strix_mxfp4_from_gguf(
                W->data,
                tmp,
                tmp + q_bytes,
                num_rows,
                K,
                STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
                s_repack_stream));
            CUDA_CHECK(hipMemcpyAsync(W->data, tmp, total, hipMemcpyDeviceToDevice, s_repack_stream));
            CUDA_CHECK(hipStreamSynchronize(s_repack_stream));
            CUDA_CHECK(hipFree(tmp));

            s_repacked.insert(W->data);
        }
    }

    const uint8_t * base = (const uint8_t *) W->data;
    return { base, base + q_bytes };
}

struct strix_ggml_moe_ffn_match {
    ggml_tensor * up;
    ggml_tensor * dn;
    float         softcap_s;
};

static inline bool strix_ggml_match_moe_ffn_relu2(
    const ggml_cgraph *        cgraph,
    int                        i,
    strix_ggml_moe_ffn_match & out)
{
    if (!strix_mx_moe_enabled()) {
        return false;
    }
    if (i + 6 >= cgraph->n_nodes) {
        return false;
    }

    ggml_tensor * up = cgraph->nodes[i + 0];
    ggml_tensor * s1 = cgraph->nodes[i + 1];
    ggml_tensor * th = cgraph->nodes[i + 2];
    ggml_tensor * s2 = cgraph->nodes[i + 3];
    ggml_tensor * rl = cgraph->nodes[i + 4];
    ggml_tensor * sq = cgraph->nodes[i + 5];
    ggml_tensor * dn = cgraph->nodes[i + 6];

    if (up->op != GGML_OP_MUL_MAT_ID ||
        s1->op != GGML_OP_SCALE ||
        th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH ||
        s2->op != GGML_OP_SCALE ||
        rl->op != GGML_OP_UNARY || ggml_get_unary_op(rl) != GGML_UNARY_OP_RELU ||
        sq->op != GGML_OP_SQR ||
        dn->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    if (s1->src[0] != up || th->src[0] != s1 || s2->src[0] != th ||
        rl->src[0] != s2 || sq->src[0] != rl || dn->src[1] != sq) {
        return false;
    }

    const ggml_tensor * W_up = up->src[0];
    const ggml_tensor * X    = up->src[1];
    const ggml_tensor * ids  = up->src[2];
    const ggml_tensor * W_dn = dn->src[0];

    if (!W_up || !X || !ids || !W_dn || dn->src[2] != ids) {
        return false;
    }

    if (W_up->type != GGML_TYPE_MXFP4 || W_dn->type != GGML_TYPE_MXFP4) {
        return false;
    }

    if ((X->type != GGML_TYPE_F32 && X->type != GGML_TYPE_F16) ||
        (dn->type != GGML_TYPE_F32 && dn->type != GGML_TYPE_F16) ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }

    if (!ggml_is_contiguous(W_up) || !ggml_is_contiguous(W_dn) ||
        !ggml_is_contiguous(X)    || !ggml_is_contiguous(dn) ||
        ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    if (W_up->ne[3] != 1 || W_dn->ne[3] != 1 || X->ne[1] != 1 || X->ne[3] != 1 || dn->ne[3] != 1) {
        return false;
    }

    const int64_t K        = W_up->ne[0];
    const int64_t N_up     = W_up->ne[1];
    const int64_t E        = W_up->ne[2];
    const int64_t top_k    = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    if (W_dn->ne[0] != N_up || W_dn->ne[1] != K || W_dn->ne[2] != E) {
        return false;
    }
    if (X->ne[0] != K || X->ne[2] != n_tokens) {
        return false;
    }
    if (dn->ne[0] != K || dn->ne[1] != top_k || dn->ne[2] != n_tokens) {
        return false;
    }
    if ((K % 64) != 0 || (N_up % 64) != 0 || E <= 0 || E > 1024 || top_k <= 0 || n_tokens <= 0) {
        return false;
    }

    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(dn, 0) != nullptr) {
        return false;
    }

    float scale1 = 0.0f, bias1 = 0.0f;
    float scale2 = 0.0f, bias2 = 0.0f;
    std::memcpy(&scale1, (const float *) s1->op_params + 0, sizeof(float));
    std::memcpy(&bias1,  (const float *) s1->op_params + 1, sizeof(float));
    std::memcpy(&scale2, (const float *) s2->op_params + 0, sizeof(float));
    std::memcpy(&bias2,  (const float *) s2->op_params + 1, sizeof(float));
    if (bias1 != 0.0f || bias2 != 0.0f || scale2 <= 0.0f || std::fabs(scale1 * scale2 - 1.0f) > 1e-4f) {
        return false;
    }

    const int     idxs[7] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6 };
    const ggml_op fops[7] = {
        GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR, GGML_OP_MUL_MAT_ID
    };
    const int outs[1] = { i + 6 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 7, fops, outs, 1)) {
        return false;
    }

    out.up        = up;
    out.dn        = dn;
    out.softcap_s = scale2;
    return true;
}

static inline bool strix_ggml_run_moe_ffn_relu2_v5(
    ggml_backend_cuda_context *      cuda_ctx,
    const strix_ggml_moe_ffn_match & m,
    const ggml_tensor *              routing_weights, // optional [1, top_k, n_tokens] F32
    ggml_tensor *                    Out)             // either m.dn [K, top_k, n_tokens] or reduced [K, n_tokens] F32
{
    const ggml_tensor * W_up = m.up->src[0];
    const ggml_tensor * X    = m.up->src[1];
    const ggml_tensor * ids  = m.up->src[2];
    const ggml_tensor * W_dn = m.dn->src[0];

    if (ggml_cuda_tensors_overlap(Out, X) || ggml_cuda_tensors_overlap(Out, ids)) {
        return false;
    }
    if (routing_weights && ggml_cuda_tensors_overlap(Out, routing_weights)) {
        return false;
    }

    hipStream_t stream = cuda_ctx->stream();

    // Ensure weights are repacked in-place to PRESHUFFLED_W32 once
    strix_mxfp4_repacked_view w_up_v = strix_ggml_ensure_preshuffled_mxfp4(W_up, stream);
    strix_mxfp4_repacked_view w_dn_v = strix_ggml_ensure_preshuffled_mxfp4(W_dn, stream);

    const int K              = (int) W_up->ne[0];
    const int N_up           = (int) W_up->ne[1];
    const int num_experts    = (int) W_up->ne[2];
    const int top_k          = (int) ids->ne[0];
    const int n_tokens       = (int) ids->ne[1];
    const int ids_row_stride = (int) (ids->nb[1] / sizeof(int32_t));
    const int total_pairs    = n_tokens * top_k;

    GGML_ASSERT(!strix_ggml_tensors_overlap(X, Out) &&
                !strix_ggml_tensors_overlap(ids, Out) &&
                (!routing_weights || !strix_ggml_tensors_overlap(routing_weights, Out)));

    // Allocate workspaces from ggml-cuda pool (100% HIP-graph safe!)
    ggml_cuda_pool_alloc<int32_t>  expert_offsets(cuda_ctx->pool(), (size_t) num_experts + 1);
    ggml_cuda_pool_alloc<int32_t>  sorted_a_idx(cuda_ctx->pool(),   (size_t) total_pairs);
    ggml_cuda_pool_alloc<int32_t>  sorted_c_idx(cuda_ctx->pool(),   (size_t) total_pairs);
    ggml_cuda_pool_alloc<uint16_t> H_sorted_f16(cuda_ctx->pool(),   (size_t) total_pairs * (size_t) N_up);
    const size_t tile_ws_bytes = 16 + (size_t)(2 * num_experts + total_pairs / 64 + 16) * 8;
    ggml_cuda_pool_alloc<uint8_t>  tile_ws(cuda_ctx->pool(),        tile_ws_bytes);

    ggml_cuda_pool_alloc<uint16_t> X_f16_ws(cuda_ctx->pool());
    void * x_f16_ptr = nullptr;
    if (X->type == GGML_TYPE_F32 && n_tokens >= 2) {
        X_f16_ws.alloc((size_t) n_tokens * (size_t) K);
        x_f16_ptr = X_f16_ws.get();
    }

    CUDA_CHECK(strix_moe_sort_tokens(
        (const int32_t *) ids->data,
        n_tokens,
        top_k,
        ids_row_stride,
        num_experts,
        /*a_broadcast_topk=*/ 1,
        expert_offsets.get(),
        sorted_a_idx.get(),
        sorted_c_idx.get(),
        stream));

    const strix_dtype_t x_dtype   = (X->type   == GGML_TYPE_F16) ? STRIX_DTYPE_F16 : STRIX_DTYPE_F32;
    const strix_dtype_t out_dtype = (Out->type == GGML_TYPE_F16) ? STRIX_DTYPE_F16 : STRIX_DTYPE_F32;

    if (routing_weights != nullptr) {
        CUDA_CHECK(strix_mxfp4_moe_ffn_relu2_v5(
            X->data,
            x_dtype,
            w_up_v.W_q,
            w_up_v.W_e,
            w_dn_v.W_q,
            w_dn_v.W_e,
            STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
            H_sorted_f16.get(),
            x_f16_ptr,
            tile_ws.get(),
            (const float *) routing_weights->data,
            top_k,
            Out->data,
            out_dtype,
            expert_offsets.get(),
            sorted_a_idx.get(),
            sorted_c_idx.get(),
            num_experts,
            n_tokens,
            total_pairs,
            K,
            N_up,
            m.softcap_s,
            stream));
    } else {
        CUDA_CHECK(strix_mxfp4_moe_ffn_relu2(
            X->data,
            x_dtype,
            w_up_v.W_q,
            w_up_v.W_e,
            w_dn_v.W_q,
            w_dn_v.W_e,
            STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
            H_sorted_f16.get(),
            x_f16_ptr,
            Out->data,
            out_dtype,
            expert_offsets.get(),
            sorted_a_idx.get(),
            sorted_c_idx.get(),
            num_experts,
            n_tokens,
            total_pairs,
            K,
            N_up,
            m.softcap_s,
            stream));
    }

    return true;
}

static inline int strix_ggml_try_fuse_moe_ffn_relu2(
    ggml_backend_cuda_context * cuda_ctx,
    const ggml_cgraph *         cgraph,
    int                         i)
{
    strix_ggml_moe_ffn_match m{};
    if (!strix_ggml_match_moe_ffn_relu2(cgraph, i, m)) {
        return 0;
    }
    return strix_ggml_run_moe_ffn_relu2_v5(cuda_ctx, m, nullptr, m.dn) ? 6 : 0;
}

// ============================================================================
// Direct W8A16 Q8_0 Dense GEMM / GEMV (opt-in via STRIX_MX_Q8=1):
//   Replaces hipBLASLt FP16 shadow weights (reclaiming ~6.6 GB VRAM on Nano!)
//   with zero extra steady-state VRAM via lazy in-place 34B -> 34B repacking.
// ============================================================================

static inline bool strix_mx_q8_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("STRIX_MX_Q8");
        return env && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "on") == 0);
    }();
    return enabled;
}

struct strix_q8_0_repacked_view {
    const int8_t *   W_q;
    const uint16_t * W_d;
};

// Shared 1-slot per-graph F32->F16 activation cache for sibling Q8_0 matmuls reading the same tensor A
// (e.g. attn_qkv + ssm_gab, attn_q + attn_k + attn_v + indexer). Invalidated on any overlapping write.
struct strix_a_f16_cache_t {
    void *              buf          = nullptr;
    size_t              cap_elems    = 0;
    const void *        src_data     = nullptr;
    size_t              src_bytes    = 0;
    hipStream_t         stream       = nullptr;
    const ggml_tensor * producer_dst = nullptr;

    void invalidate_all() {
        src_data     = nullptr;
        src_bytes    = 0;
        stream       = nullptr;
        producer_dst = nullptr;
    }

    void invalidate_if_overlaps(const ggml_tensor * dst) {
        if (!src_data || !dst || !dst->data) return;
        if (dst == producer_dst) {
            producer_dst = nullptr;
            return;
        }
        const uintptr_t a0 = (uintptr_t) src_data;
        const uintptr_t a1 = a0 + src_bytes;
        const uintptr_t b0 = (uintptr_t) dst->data;
        const uintptr_t b1 = b0 + ggml_nbytes(dst);
        if (b0 < a1 && a0 < b1) {
            invalidate_all();
        }
    }

    // Reserve cache buffer so an upstream fused norm kernel can populate FP16 directly in registers!
    void * reserve_for_producer(const ggml_tensor * dst, int64_t n_elems, hipStream_t st) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return nullptr;
        }
        if ((size_t) n_elems > cap_elems) {
            if (buf) CUDA_CHECK(hipFree(buf));
            CUDA_CHECK(hipMalloc(&buf, (size_t) n_elems * sizeof(uint16_t)));
            cap_elems = (size_t) n_elems;
        }
        src_data     = dst->data;
        src_bytes    = (size_t) n_elems * sizeof(float);
        stream       = st;
        producer_dst = dst;
        return buf;
    }

    const void * get_or_cast(const float * src, int64_t n_elems, hipStream_t st, ggml_cuda_pool_alloc<uint16_t> & fallback_ws) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            fallback_ws.alloc((size_t) n_elems);
            CUDA_CHECK(strix_cast_f32_to_f16(src, fallback_ws.get(), n_elems, st));
            return fallback_ws.get();
        }
        const size_t nbytes = (size_t) n_elems * sizeof(float);
        if (src_data == (const void *) src && src_bytes == nbytes && stream == st && buf != nullptr) {
            return buf;
        }
        if ((size_t) n_elems > cap_elems) {
            if (buf) CUDA_CHECK(hipFree(buf));
            CUDA_CHECK(hipMalloc(&buf, (size_t) n_elems * sizeof(uint16_t)));
            cap_elems = (size_t) n_elems;
        }
        CUDA_CHECK(strix_cast_f32_to_f16(src, buf, n_elems, st));
        src_data     = (const void *) src;
        src_bytes    = nbytes;
        stream       = st;
        producer_dst = nullptr;
        return buf;
    }
};

inline strix_a_f16_cache_t & strix_ggml_a_f16_cache() {
    static strix_a_f16_cache_t s_cache;
    return s_cache;
}

// Note: inline accessors guarantee ggml-cuda.cu and fusion.cu share the EXACT same repacked set!
inline std::unordered_set<const void *> & strix_ggml_q8_repacked_set() {
    static std::unordered_set<const void *> s_set;
    return s_set;
}
inline std::mutex & strix_ggml_q8_repacked_mtx() {
    static std::mutex s_mtx;
    return s_mtx;
}
inline hipStream_t & strix_ggml_q8_repack_stream() {
    static hipStream_t s_stream = nullptr;
    return s_stream;
}

static inline strix_q8_0_repacked_view strix_ggml_ensure_preshuf_q8_0(
    const ggml_tensor * W,
    hipStream_t         main_stream)
{
    const int     K        = (int) W->ne[0];
    const int64_t num_rows = W->ne[1];
    const size_t  q_bytes  = (size_t) num_rows * (size_t) K;
    const size_t  d_bytes  = (size_t) num_rows * (size_t) (K / 32) * sizeof(uint16_t);
    const size_t  total    = q_bytes + d_bytes;

    {
        std::lock_guard<std::mutex> lk(strix_ggml_q8_repacked_mtx());
        auto & repacked = strix_ggml_q8_repacked_set();
        if (repacked.find(W->data) == repacked.end()) {
            GGML_ASSERT(total == ggml_nbytes(W));

            hipStream_t & rstream = strix_ggml_q8_repack_stream();
            if (rstream == nullptr) {
                CUDA_CHECK(hipStreamCreateWithFlags(&rstream, hipStreamNonBlocking));
            }

            hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(main_stream, &cap) == hipSuccess && cap == hipStreamCaptureStatusNone) {
                CUDA_CHECK(hipStreamSynchronize(main_stream));
            }

            uint8_t * tmp = nullptr;
            CUDA_CHECK(hipMalloc(&tmp, total));
            CUDA_CHECK(strix_q8_0_from_gguf_preshuf(
                W->data,
                (int8_t *) tmp,
                (uint16_t *) (tmp + q_bytes),
                num_rows,
                K,
                rstream));
            CUDA_CHECK(hipMemcpyAsync(W->data, tmp, total, hipMemcpyDeviceToDevice, rstream));
            CUDA_CHECK(hipStreamSynchronize(rstream));
            CUDA_CHECK(hipFree(tmp));

            repacked.insert(W->data);
        }
    }

    const uint8_t * base = (const uint8_t *) W->data;
    return { (const int8_t *) base, (const uint16_t *) (base + q_bytes) };
}

static inline bool strix_ggml_q8_weight_eligible(const ggml_tensor * W) {
    if (!W || W->type != GGML_TYPE_Q8_0) return false;
    if (W->ne[2] != 1 || W->ne[3] != 1 || !ggml_is_contiguous(W)) return false;
    const int K = (int) W->ne[0];
    const int N = (int) W->ne[1];
    // Include blk.*.attn_output.weight while leaving huge lm_head (output.weight, N=262144) on ggml mmvq/mmq
    // and token embeddings ("embd") untouched for GET_ROWS.
    if (N > 32768 || (K % 64) != 0 || (N % 16) != 0) return false;
    if (std::strstr(W->name, "embd") != nullptr) return false;
    return true;
}

static inline bool strix_ggml_try_q8_0_gemm(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst)
{
    if (!strix_mx_q8_enabled() || dst->op != GGML_OP_MUL_MAT) {
        return false;
    }

    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * A = dst->src[1];
    if (!strix_ggml_q8_weight_eligible(W) || !A) {
        return false;
    }
    if ((A->type != GGML_TYPE_F32 && A->type != GGML_TYPE_F16) ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16)) {
        return false;
    }
    if (A->ne[2] != 1 || A->ne[3] != 1 || !ggml_is_contiguous(A) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }

    const int K = (int) W->ne[0];
    const int N = (int) W->ne[1];
    const int M = (int) A->ne[1];
    if (M <= 0) {
        return false;
    }

    hipStream_t stream = ctx.stream();
    strix_q8_0_repacked_view wv = strix_ggml_ensure_preshuf_q8_0(W, stream);

    const void *  a_ptr   = A->data;
    strix_dtype_t a_dtype = (A->type == GGML_TYPE_F16) ? STRIX_DTYPE_F16 : STRIX_DTYPE_F32;
    ggml_cuda_pool_alloc<uint16_t> A_f16_ws(ctx.pool());
    if (A->type == GGML_TYPE_F32 && M >= 64 && N >= 64) {
        const int64_t n_elems = (int64_t) M * (int64_t) K;
        a_ptr   = strix_ggml_a_f16_cache().get_or_cast((const float *) A->data, n_elems, stream, A_f16_ws);
        a_dtype = STRIX_DTYPE_F16;
    }

    const strix_dtype_t c_dtype = (dst->type == GGML_TYPE_F16) ? STRIX_DTYPE_F16 : STRIX_DTYPE_F32;

    CUDA_CHECK(strix_q8_0_gemm_preshuf(
        a_ptr,
        a_dtype,
        wv.W_q,
        wv.W_d,
        dst->data,
        c_dtype,
        M,
        N,
        K,
        stream));

    return true;
}

// ============================================================================
// 7-op Dense Q8_0 FFN Fusion (shared-expert & dense FFN layers):
//   MUL_MAT[q8_0](W_up, x) -> SCALE(1/s) -> TANH -> SCALE(s) -> RELU -> SQR -> MUL_MAT[q8_0](W_dn, h)
// Eliminates FUSED:SCALE+4->SQR, halves intermediate H bandwidth (FP16), skips Stage 2 cast!
// ============================================================================
struct strix_ggml_q8_ffn_match {
    const ggml_tensor * up;
    ggml_tensor *       dn;
    float               softcap_s;
};

static inline bool strix_ggml_match_q8_0_ffn_relu2(
    const ggml_cgraph *       cgraph,
    int                       i,
    strix_ggml_q8_ffn_match & out)
{
    if (!strix_mx_q8_enabled() || i + 6 >= cgraph->n_nodes) return false;
    static constexpr ggml_op ops[7] = {
        GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR, GGML_OP_MUL_MAT,
    };
    const int out_idx = i + 6;
    if (!ggml_can_fuse_subgraph(cgraph, i, 7, ops, &out_idx, 1)) return false;

    ggml_tensor * up = cgraph->nodes[i + 0];
    ggml_tensor * s0 = cgraph->nodes[i + 1];
    ggml_tensor * th = cgraph->nodes[i + 2];
    ggml_tensor * s1 = cgraph->nodes[i + 3];
    ggml_tensor * rl = cgraph->nodes[i + 4];
    ggml_tensor * sq = cgraph->nodes[i + 5];
    ggml_tensor * dn = cgraph->nodes[i + 6];

    if (s0->src[0] != up || th->src[0] != s0 || s1->src[0] != th ||
        rl->src[0] != s1 || sq->src[0] != rl || dn->src[1] != sq) return false;
    if (ggml_get_unary_op(th) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(rl) != GGML_UNARY_OP_RELU) return false;
    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(dn, 0) != nullptr) return false;

    float f0 = 0.0f, b0 = 0.0f, f1 = 0.0f, b1 = 0.0f;
    std::memcpy(&f0, s0->op_params, 4);
    std::memcpy(&b0, (const char *) s0->op_params + 4, 4);
    std::memcpy(&f1, s1->op_params, 4);
    std::memcpy(&b1, (const char *) s1->op_params + 4, 4);
    if (b0 != 0.0f || b1 != 0.0f || f1 <= 0.0f || std::fabs(f0 * f1 - 1.0f) > 1e-4f) return false;

    const ggml_tensor * W_up = up->src[0];
    const ggml_tensor * A    = up->src[1];
    const ggml_tensor * W_dn = dn->src[0];
    if (!strix_ggml_q8_weight_eligible(W_up) || !strix_ggml_q8_weight_eligible(W_dn)) return false;
    if (!A || (A->type != GGML_TYPE_F32 && A->type != GGML_TYPE_F16) ||
        (dn->type != GGML_TYPE_F32 && dn->type != GGML_TYPE_F16)) return false;
    if (A->ne[2] != 1 || A->ne[3] != 1 || !ggml_is_contiguous(A) || !ggml_is_contiguous(dn)) return false;
    if (W_up->ne[1] != W_dn->ne[0] || (W_up->ne[1] % 64) != 0) return false;

    out.up        = up;
    out.dn        = dn;
    out.softcap_s = f1;
    return true;
}

static inline bool strix_ggml_run_q8_0_ffn_relu2(
    ggml_backend_cuda_context *     cuda_ctx,
    const strix_ggml_q8_ffn_match & m)
{
    const ggml_tensor * W_up = m.up->src[0];
    const ggml_tensor * A    = m.up->src[1];
    const ggml_tensor * W_dn = m.dn->src[0];
    ggml_tensor *       Out  = m.dn;

    const int K     = (int) W_up->ne[0];
    const int N_up  = (int) W_up->ne[1];
    const int K_out = (int) W_dn->ne[1];
    const int M     = (int) A->ne[1];
    if (M <= 0) return false;

    GGML_ASSERT(!strix_ggml_tensors_overlap(A, Out));

    hipStream_t stream = cuda_ctx->stream();
    strix_q8_0_repacked_view w_up_v = strix_ggml_ensure_preshuf_q8_0(W_up, stream);
    strix_q8_0_repacked_view w_dn_v = strix_ggml_ensure_preshuf_q8_0(W_dn, stream);

    const void *  a_ptr   = A->data;
    strix_dtype_t a_dtype = (A->type == GGML_TYPE_F16) ? STRIX_DTYPE_F16 : STRIX_DTYPE_F32;
    ggml_cuda_pool_alloc<uint16_t> A_f16_ws(cuda_ctx->pool());
    if (A->type == GGML_TYPE_F32 && M >= 64) {
        const int64_t n_elems = (int64_t) M * (int64_t) K;
        a_ptr   = strix_ggml_a_f16_cache().get_or_cast((const float *) A->data, n_elems, stream, A_f16_ws);
        a_dtype = STRIX_DTYPE_F16;
    }

    ggml_cuda_pool_alloc<uint16_t> H_f16_ws(cuda_ctx->pool(), (size_t) M * (size_t) N_up);
    const strix_dtype_t out_dtype = (Out->type == GGML_TYPE_F16) ? STRIX_DTYPE_F16 : STRIX_DTYPE_F32;

    CUDA_CHECK(strix_q8_0_ffn_relu2_preshuf(
        a_ptr,
        a_dtype,
        w_up_v.W_q,
        w_up_v.W_d,
        w_dn_v.W_q,
        w_dn_v.W_d,
        H_f16_ws.get(),
        Out->data,
        out_dtype,
        M,
        K,
        N_up,
        K_out,
        m.softcap_s,
        stream));

    return true;
}

// ============================================================================
// Long-Context Sparse Attention (Lightning Indexer + Top-K + Sparse FlashAttn)
// ============================================================================

static inline bool strix_mx_sparse_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("STRIX_MX_SPARSE");
        if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

static inline void strix_ggml_mask_causal_info(const ggml_tensor * mask, int & causal_base, const int64_t *& d_pos) {
    causal_base = -1;
    d_pos       = nullptr;
    if (!mask) return;
    int32_t magic = 0;
    std::memcpy(&magic, mask->op_params + 0, sizeof(int32_t));
    if (magic == 0x43415050) { // "CAPP" = GPU device pointer to pos[0] (100% HIP-graph replay safe!)
        uintptr_t ptr_val = 0;
        std::memcpy(&ptr_val, mask->op_params + 2, sizeof(uintptr_t));
        d_pos = reinterpret_cast<const int64_t *>(ptr_val);
    } else if (magic == 0x43415553) { // "CAUS" = scalar causal_base
        int32_t base = -1;
        std::memcpy(&base, mask->op_params + 1, sizeof(int32_t));
        causal_base = base;
    }
}

// Shared matcher for: LIGHTNING_INDEXER -> TOP_K [-> CONT]
// Used by both ggml_cuda_fusion_add_alloc_deps (before allocation) and
// strix_ggml_try_fuse_indexer_topk (at execution) so lifetime deps can never drift!
struct strix_ggml_indexer_topk_match {
    ggml_tensor * idx_node = nullptr;
    ggml_tensor * tk_node  = nullptr;
    ggml_tensor * out_ids  = nullptr;
    int           skip     = 0;
};

static inline bool strix_ggml_match_indexer_topk(
    const ggml_cgraph *             cgraph,
    int                             node_idx,
    strix_ggml_indexer_topk_match & out)
{
    if (!strix_mx_sparse_enabled()) return false;
    if (node_idx + 1 >= cgraph->n_nodes) return false;

    ggml_tensor * idx_node = cgraph->nodes[node_idx];
    ggml_tensor * tk_node  = cgraph->nodes[node_idx + 1];
    if (idx_node->op != GGML_OP_LIGHTNING_INDEXER || tk_node->op != GGML_OP_TOP_K) return false;
    if (tk_node->src[0] != idx_node) return false;

    const ggml_tensor * q = idx_node->src[0];
    const ggml_tensor * k = idx_node->src[1];
    const ggml_tensor * w = idx_node->src[2];
    const ggml_tensor * m = idx_node->src[3];
    if (!q || !k || !w) return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || w->type != GGML_TYPE_F32) return false;
    if (m && m->type != GGML_TYPE_F16) return false;
    if (q->ne[0] != 128 || q->ne[1] != 4 || q->ne[3] != 1) return false;
    if (k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != 1) return false;
    if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(uint16_t) || w->nb[0] != sizeof(float)) return false;
    if (m && m->nb[0] != sizeof(uint16_t)) return false;

    const int n_q   = (int) q->ne[2];
    const int n_kv  = (int) k->ne[2];
    const int top_k = (int) tk_node->ne[0];
    if (n_q <= 0 || top_k <= 0 || n_kv < top_k) return false;
    if (tk_node->type != GGML_TYPE_I32 || !ggml_is_contiguous(tk_node)) return false;

    // Ensure idx_node is not consumed by any other node in the graph
    if (idx_node->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    for (int j = node_idx + 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * u = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (u->src[s] == idx_node) return false;
        }
    }

    // Optionally absorb trailing CONT(tk_node) when tk_node has no other consumers
    int skip = 1;
    ggml_tensor * out_ids = tk_node;
    if (node_idx + 2 < cgraph->n_nodes) {
        ggml_tensor * cont_node = cgraph->nodes[node_idx + 2];
        if (cont_node->op == GGML_OP_CONT && cont_node->src[0] == tk_node &&
            cont_node->type == GGML_TYPE_I32 && ggml_is_contiguous(cont_node) &&
            !(tk_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            bool used_elsewhere = false;
            for (int j = node_idx + 3; j < cgraph->n_nodes; ++j) {
                const ggml_tensor * u = cgraph->nodes[j];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (u->src[s] == tk_node) { used_elsewhere = true; break; }
                }
                if (used_elsewhere) break;
            }
            if (!used_elsewhere) {
                out_ids = cont_node;
                skip = 2;
            }
        }
    }

    out.idx_node = idx_node;
    out.tk_node  = tk_node;
    out.out_ids  = out_ids;
    out.skip     = skip;
    return true;
}

// Matches: LIGHTNING_INDEXER -> TOP_K [-> CONT]
// Returns number of extra nodes skipped (1 for TOP_K, 2 for TOP_K+CONT), or 0 if not matched.
static inline int strix_ggml_try_fuse_indexer_topk(
    ggml_backend_cuda_context * cuda_ctx,
    const ggml_cgraph *         cgraph,
    int                         node_idx)
{
    strix_ggml_indexer_topk_match match{};
    if (!strix_ggml_match_indexer_topk(cgraph, node_idx, match)) return 0;

    ggml_tensor *       idx_node = match.idx_node;
    ggml_tensor *       tk_node  = match.tk_node;
    ggml_tensor *       out_ids  = match.out_ids;
    const int           skip     = match.skip;
    const ggml_tensor * q        = idx_node->src[0];
    const ggml_tensor * k        = idx_node->src[1];
    const ggml_tensor * w        = idx_node->src[2];
    const ggml_tensor * m        = idx_node->src[3];
    const int           n_q      = (int) q->ne[2];
    const int           n_kv     = (int) k->ne[2];
    const int           top_k    = (int) tk_node->ne[0];

    int causal_base = -1;
    const int64_t * d_pos = nullptr;
    strix_ggml_mask_causal_info(m, causal_base, d_pos);

    // First half of idx_node->data (F32 [n_kv, n_q]) holds scores_f16_ws (uint16 [n_kv, n_q]).
    // For Split-K decode (n_q < 16), use the second half if large enough, else pool-alloc scratch!
    GGML_ASSERT(!strix_ggml_tensors_overlap(idx_node, out_ids) &&
                !strix_ggml_tensors_overlap(q, out_ids) &&
                !strix_ggml_tensors_overlap(k, out_ids) &&
                !strix_ggml_tensors_overlap(w, out_ids) &&
                (!m || !strix_ggml_tensors_overlap(m, out_ids)));

    uint16_t * scores_ws = (uint16_t *) idx_node->data;
    void *     scratch_ws = nullptr;
    size_t     scratch_bytes = 0;
    ggml_cuda_pool_alloc<uint8_t> scratch_pool(cuda_ctx->pool());
    if (n_q < 16 && n_kv >= 16384) {
        const size_t need = strix_lightning_indexer_topk_scratch_bytes(n_q);
        const size_t second_half_bytes = (size_t) n_q * (size_t) n_kv * sizeof(uint16_t);
        if (second_half_bytes >= need) {
            scratch_ws    = (void *) (scores_ws + (size_t) n_q * (size_t) n_kv);
            scratch_bytes = second_half_bytes;
        } else {
            scratch_pool.alloc(need);
            scratch_ws    = scratch_pool.get();
            scratch_bytes = need;
        }
    }

    CUDA_CHECK(strix_lightning_indexer_topk(
        (const float *)    q->data,
        (const uint16_t *) k->data,
        (const float *)    w->data,
        m ? (const uint16_t *) m->data : nullptr,
        scores_ws,
        scratch_ws,
        scratch_bytes,
        (int32_t *)        out_ids->data,
        n_q,
        n_kv,
        top_k,
        causal_base,
        d_pos,
        (int64_t)(q->nb[1] / sizeof(float)),
        (int64_t)(q->nb[2] / sizeof(float)),
        (int64_t)(k->nb[2] / sizeof(uint16_t)),
        (int64_t)(w->nb[1] / sizeof(float)),
        m ? (int64_t)(m->nb[1] / sizeof(uint16_t)) : 0,
        cuda_ctx->stream()));

    return skip;
}

static inline bool strix_ggml_match_sparse_flash_attn(const ggml_tensor * dst) {
    if (!strix_mx_sparse_enabled()) return false;
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT) return false;
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!q || !k || !v || !mask) return false;
    if (dst->src[4] != nullptr || dst->src[5] != nullptr) return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) return false;
    if (q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256) return false;
    if (q->ne[2] != 16  || k->ne[2] != 1   || v->ne[2] != 1)   return false;
    if (q->ne[3] != 1   || k->ne[3] != 1   || v->ne[3] != 1)   return false;
    if (q->ne[1] <= 0) return false;
    if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(uint16_t) || v->nb[0] != sizeof(uint16_t)) return false;
    if (!ggml_is_contiguous(dst)) return false;

    float max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) return false;

    if (mask->op != GGML_OP_TOP_K_MASK) return false;
    if (mask->src[2] != nullptr || mask->src[3] != nullptr || mask->src[4] != nullptr) return false;
    const ggml_tensor * orig_mask = mask->src[0];
    const ggml_tensor * ids       = mask->src[1];
    if (!ids || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids)) return false;
    if (ids->ne[0] <= 0 || ids->ne[1] != q->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    if (orig_mask && (orig_mask->type != GGML_TYPE_F16 || orig_mask->nb[0] != sizeof(uint16_t))) return false;
    return true;
}

static inline bool strix_ggml_can_skip_top_k_mask(const ggml_cgraph * cgraph, int node_idx) {
    if (!strix_mx_sparse_enabled()) return false;
    const ggml_tensor * tkm = cgraph->nodes[node_idx];
    if (!tkm || tkm->op != GGML_OP_TOP_K_MASK) return false;
    if (tkm->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    int last_fa_idx = -1;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * u = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (u->src[s] == tkm) {
                if (s == 3 && strix_ggml_match_sparse_flash_attn(u)) {
                    last_fa_idx = j;
                } else {
                    return false;
                }
            }
        }
    }
    if (last_fa_idx < 0) return false;
    // Audit every intervening op and the consuming FLASH_ATTN_EXT itself: none may overwrite ids or orig_mask!
    const ggml_tensor * orig_mask = tkm->src[0];
    const ggml_tensor * ids       = tkm->src[1];
    for (int j = node_idx + 1; j <= last_fa_idx; ++j) {
        const ggml_tensor * u = cgraph->nodes[j];
        if (ggml_is_view(u) || ggml_op_is_empty(u->op) || u->op == GGML_OP_NONE) continue;
        GGML_ASSERT(!strix_ggml_tensors_overlap(ids, u));
        if (orig_mask) {
            GGML_ASSERT(!strix_ggml_tensors_overlap(orig_mask, u));
        }
    }
    return true;
}

static inline bool strix_ggml_run_sparse_flash_attn(
    ggml_backend_cuda_context * cuda_ctx,
    ggml_tensor *               dst)
{
    if (!strix_ggml_match_sparse_flash_attn(dst)) return false;
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * tkm       = dst->src[3];
    const ggml_tensor * orig_mask = tkm->src[0];
    const ggml_tensor * ids       = tkm->src[1];

    float scale = 1.0f;
    std::memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    int causal_base = -1;
    const int64_t * d_pos = nullptr;
    strix_ggml_mask_causal_info(orig_mask, causal_base, d_pos);

    const int n_q   = (int) q->ne[1];
    const int n_top = (int) ids->ne[0];
    GGML_ASSERT(!strix_ggml_tensors_overlap(ids, dst) &&
                !strix_ggml_tensors_overlap(ids, q) &&
                !strix_ggml_tensors_overlap(ids, k) &&
                !strix_ggml_tensors_overlap(ids, v));
    ggml_cuda_pool_alloc<float> splitk_pool(cuda_ctx->pool());
    const size_t ws_floats = strix_sparse_flash_attn_256_ws_floats(n_q, n_top);
    if (ws_floats > 0) {
        splitk_pool.alloc(ws_floats);
    }

    // Note: Q has shape [256, n_q, 16, 1] (nb[1]=tok stride, nb[2]=head stride)
    //       dst has shape [256, 16, n_q, 1] (nb[1]=head stride, nb[2]=tok stride)
    CUDA_CHECK(strix_sparse_flash_attn_256(
        (const float *)    q->data,
        (const uint16_t *) k->data,
        (const uint16_t *) v->data,
        (const int32_t *)  ids->data,
        orig_mask ? (const uint16_t *) orig_mask->data : nullptr,
        (float *)          dst->data,
        ws_floats > 0 ? splitk_pool.get() : nullptr,
        n_q,
        (int) k->ne[1],
        n_top,
        causal_base,
        d_pos,
        scale,
        (int64_t)(q->nb[2] / sizeof(float)),
        (int64_t)(q->nb[1] / sizeof(float)),
        (int64_t)(k->nb[1] / sizeof(uint16_t)),
        (int64_t)(v->nb[1] / sizeof(uint16_t)),
        orig_mask ? (int64_t)(orig_mask->nb[1] / sizeof(uint16_t)) : 0,
        (int64_t)(dst->nb[1] / sizeof(float)),
        (int64_t)(dst->nb[2] / sizeof(float)),
        cuda_ctx->stream()));

    return true;
}
