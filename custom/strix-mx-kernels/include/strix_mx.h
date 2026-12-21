#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// strix-mx-kernels: Fast OCP MXFP4 / MXFP8 / Q8_0 HIP kernels for AMD gfx1151
// (RDNA 3.5 / Strix Halo Radeon 8060S, Wave32 WMMA)
// ============================================================================
//
// Numeric contract:
//   Exact quantized-weight decoding for expected model scale ranges (MXFP4 E2M1
//   with UE8M0 scales in FP16 range, MXFP8 E4M3FN, Q8_0 int8+FP16), with FP16
//   WMMA inputs (FP32 activations are cast to FP16 on the WMMA path) and FP32
//   accumulation. UE8M0 exponent 255 decodes to NaN per the OCP MX spec.
//
// C ABI preconditions (violating dimension/limit checks returns hipErrorInvalidValue):
//   - Alignment: all device pointers (A, W_q, C, Q, K, V, workspaces) must be
//     at least 16-byte aligned for vectorized uint4/float4 memory operations.
//   - Dimensions: K > 0 and K % 32 == 0 on all GEMM/MoE/conversion calls;
//     N % 16 == 0 (or num_rows % 16 == 0) for all PRESHUFFLED layouts.
//     GEMM calls with K % 64 != 0 automatically tile M in 8-row GEMV chunks.
//   - MoE routing: 1 <= num_experts <= 1024; ids_row_stride >= top_k > 0.
//   - Sparse attention: top_k <= n_kv; use the *_ws_* helpers to size optional
//     Split-K decode workspaces.
//
// Standard OCP MXFP4 layout (block size = 32 along K):
//   weight_q: [N, K/2]  uint8_t — 2 E2M1 nibbles per byte (low nibble = even k, high = odd k,
//                       OR GGUF split-half nibble order when STRIX_MXFP4_GGUF_NIBBLES is set)
//   scale_e:  [N, K/32] uint8_t — UE8M0 unbiased exponent (value = 2^(e - 127), 255 = NaN)
//
// Preshuffled OCP MXFP4 layout (recommended for maximum WMMA throughput, zero extra bytes):
//   Reorders [N, K/2] nibbles into 16x32 WMMA-friendly tiles so every warp loads
//   contiguous 128-bit chunks with zero bank conflicts and minimal bit-unpacking.
//
// Standard OCP MXFP8 layout (block size = 32 along K):
//   weight_q: [N, K]    uint8_t — FP8 E4M3FN
//   scale_e:  [N, K/32] uint8_t — UE8M0 exponent
//
// Split Q8_0 layout (block size = 32 along K):
//   weight_q: [N, K]    int8_t  — signed 8-bit weights
//   scale_d:  [N, K/32] uint16_t (FP16) — per-32 block scales

typedef enum {
    STRIX_DTYPE_F32 = 0,
    STRIX_DTYPE_F16 = 1,
} strix_dtype_t;

typedef enum {
    STRIX_MXFP4_LAYOUT_OCP_LINEAR     = 0, // [N, K/2] linear (lo=2k, hi=2k+1)
    STRIX_MXFP4_LAYOUT_GGUF_SPLIT16   = 1, // [N, K/2] GGUF nibble order (lo=0..15, hi=16..31 per 32-block)
    STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32 = 2, // gfx1151 WMMA-preshuffled tiles (16x32 blocks)
} strix_mxfp4_layout_t;

// ----------------------------------------------------------------------------
// Conversion / preshuffle utilities (run once at model load time)
// ----------------------------------------------------------------------------

// Convert GGUF interleaved 17-byte block_mxfp4 [num_experts * N, K/32] into
// split aligned OCP MXFP4 (weight_q [num_experts*N, K/2] + scale_e [num_experts*N, K/32]).
// Output layout can be STRIX_MXFP4_LAYOUT_OCP_LINEAR or STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32.
hipError_t strix_mxfp4_from_gguf(
    const void* gguf_blocks,       // input: num_rows * (K/32) * 17 bytes
    uint8_t*    out_weight_q,      // output: num_rows * (K/2) bytes (16B aligned)
    uint8_t*    out_scale_e,       // output: num_rows * (K/32) bytes
    int64_t     num_rows,          // e.g. num_experts * N
    int         K,                 // must be multiple of 32
    strix_mxfp4_layout_t out_layout,
    hipStream_t stream);

// Convert OCP linear MXFP4 [num_rows, K/2] into gfx1151 WMMA-preshuffled layout.
hipError_t strix_mxfp4_preshuffle(
    const uint8_t* in_weight_q,
    const uint8_t* in_scale_e,
    uint8_t*       out_weight_q,
    uint8_t*       out_scale_e,
    int64_t        num_rows,
    int            K,
    int            gguf_nibble_order, // 0 = OCP (lo=2k,hi=2k+1), 1 = GGUF (lo=0..15,hi=16..31)
    hipStream_t    stream);

// Convert GGUF 34-byte block_q8_0 [num_rows, K/32] into split aligned Q8_0 (int8 + fp16 scales).
hipError_t strix_q8_0_from_gguf(
    const void* gguf_blocks,       // input: num_rows * (K/32) * 34 bytes
    int8_t*     out_weight_q,      // output: num_rows * K bytes
    uint16_t*   out_scale_f16,     // output: num_rows * (K/32) fp16
    int64_t     num_rows,
    int         K,
    hipStream_t stream);

// Convert GGUF 34-byte block_q8_0 [num_rows, K/32] directly into 16-row preshuffled split Q8_0
// (exact same total bytes: num_rows * K + num_rows * (K/32) * 2; requires num_rows % 16 == 0).
hipError_t strix_q8_0_from_gguf_preshuf(
    const void* gguf_blocks,       // input: num_rows * (K/32) * 34 bytes
    int8_t*     out_weight_q,      // output: num_rows * K bytes (16x32 preshuffled tiles)
    uint16_t*   out_scale_f16,     // output: num_rows * (K/32) fp16 (preshuffled scales)
    int64_t     num_rows,
    int         K,
    hipStream_t stream);

// ----------------------------------------------------------------------------
// Dense GEMM / GEMV: C[M, N] = A[M, K] * W[N, K]^T
//   A: row-major [M, K] (FP16 or FP32)
//   W: row-major [N, K] quantized
//   C: row-major [M, N] (FP32 or FP16)
// ----------------------------------------------------------------------------

hipError_t strix_mxfp4_gemm(
    const void*          A,          // [M, K] F16 or F32
    strix_dtype_t        A_dtype,
    const uint8_t*       W_q,        // [N, K/2]
    const uint8_t*       W_scale_e,  // [N, K/32]
    strix_mxfp4_layout_t W_layout,
    void*                C,          // [M, N] F32 or F16
    strix_dtype_t        C_dtype,
    int                  M,
    int                  N,
    int                  K,
    hipStream_t          stream);

hipError_t strix_q8_0_gemm(
    const void*   A,                 // [M, K] F16 or F32
    strix_dtype_t A_dtype,
    const int8_t* W_q,               // [N, K]
    const uint16_t* W_scale_f16,     // [N, K/32]
    void*         C,                 // [M, N] F32 or F16
    strix_dtype_t C_dtype,
    int           M,
    int           N,
    int           K,
    hipStream_t   stream);

// Preshuffled Q8_0 GEMM/GEMV (16x32 tiled W_q/W_scale_f16, ~42.2 TFLOP/s via 0x6400 magic-FP16 unpack).
hipError_t strix_q8_0_gemm_preshuf(
    const void*     A,               // [M, K] F16 or F32
    strix_dtype_t   A_dtype,
    const int8_t*   W_q,             // [N, K] preshuffled
    const uint16_t* W_scale_f16,     // [N, K/32] preshuffled
    void*           C,               // [M, N] F32 or F16
    strix_dtype_t   C_dtype,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

// Fused 2-stage Dense Q8_0 FFN (e.g. NemoChonk shared expert & dense FFN layers):
//   Stage 1: H_f16_ws[M, N_up] = softcap_relu_sqr(A[M, K] * W_up^T)
//   Stage 2: Out[M, K_out]     = H_f16_ws[M, N_up] * W_down^T
hipError_t strix_q8_0_ffn_relu2_preshuf(
    const void*     A,               // [M, K] F16 or F32
    strix_dtype_t   A_dtype,
    const int8_t*   W_up_q,          // [N_up, K] preshuffled
    const uint16_t* W_up_d,          // [N_up, K/32] preshuffled
    const int8_t*   W_down_q,        // [K_out, N_up] preshuffled
    const uint16_t* W_down_d,        // [K_out, N_up/32] preshuffled
    void*           H_f16_ws,        // workspace: [M, N_up] F16
    void*           Out,             // [M, K_out] F32 or F16
    strix_dtype_t   Out_dtype,
    int             M,
    int             K,
    int             N_up,
    int             K_out,
    float           softcap_s,       // >0: tanh(x/s)*s -> relu -> sqr; <=0: relu(x)^2
    hipStream_t     stream);

hipError_t strix_mxfp8_gemm(
    const void*    A,                // [M, K] F16 or F32
    strix_dtype_t  A_dtype,
    const uint8_t* W_q,              // [N, K] FP8 E4M3FN
    const uint8_t* W_scale_e,        // [N, K/32] UE8M0
    void*          C,                // [M, N] F32 or F16
    strix_dtype_t  C_dtype,
    int            M,
    int            N,
    int            K,
    hipStream_t    stream);

// ----------------------------------------------------------------------------
// Grouped MoE GEMM / GEMV (MUL_MAT_ID):
//   For each active token-slot p in [0, num_pairs):
//     expert = sorted_expert_ids[p] (grouped by expert via expert_offsets[E+1])
//     a_row  = sorted_token_a_idx[p]  (index into A: [num_a_rows, K])
//     c_row  = sorted_token_c_idx[p]  (index into C: [num_pairs, N])
//     C[c_row, :] = A[a_row, :] * W[expert, :, :]^T
//
// Also supports fused NemoChonk activation on A (softcap + ReLU^2: clamp(tanh(x/s)*s) -> max(0,y)^2)
// when softcap_scale > 0.0f!
// ----------------------------------------------------------------------------

hipError_t strix_mxfp4_moe_gemm(
    const void*          A,                   // [num_a_rows, K] F16 or F32
    strix_dtype_t        A_dtype,
    const uint8_t*       W_q,                 // [num_experts, N, K/2]
    const uint8_t*       W_scale_e,           // [num_experts, N, K/32]
    strix_mxfp4_layout_t W_layout,
    void*                C,                   // [num_c_rows, N] F32 or F16
    strix_dtype_t        C_dtype,
    const int32_t*       expert_offsets,      // [num_experts + 1] prefix sum of token counts per expert
    const int32_t*       sorted_a_idx,        // [total_pairs] source row in A
    const int32_t*       sorted_c_idx,        // [total_pairs] dest row in C
    int                  num_experts,
    int                  total_pairs,         // e.g. n_tokens * top_k
    int                  N,
    int                  K,
    float                softcap_relu_sqr_s,  // 0.0f = none; >0 = fused softcap(s)+relu^2 on A
    hipStream_t          stream);

// Helper: build CSR expert_offsets + sorted_a_idx/sorted_c_idx from ggml-style
// ids[n_tokens, top_k] (int32 expert IDs) on GPU!
hipError_t strix_moe_sort_tokens(
    const int32_t* ids,               // [n_tokens * ids_row_stride]
    int            n_tokens,
    int            top_k,
    int            ids_row_stride,    // >= top_k
    int            num_experts,
    int            a_broadcast_topk,  // 1 if A has shape [n_tokens, K] (up-proj), 0 if [n_tokens*top_k, K] (down-proj)
    int32_t*       expert_offsets,    // [num_experts + 1]
    int32_t*       sorted_a_idx,      // [n_tokens * top_k]
    int32_t*       sorted_c_idx,      // [n_tokens * top_k]
    hipStream_t    stream);

// Fast vectorized F32 -> F16 cast on GPU (used to pre-cast small MoE inputs before UP projection).
hipError_t strix_cast_f32_to_f16(
    const float* src,
    void*        dst_f16,
    int64_t      n_elems,
    hipStream_t  stream);

// Fused 2-stage MoE FFN for ReLU^2 / softcap-ReLU^2 architectures (Mistral 5 NemoChonk Nano & Flash):
//   Stage 1 (UP):   H_sorted_f16[sorted_pos, N_up] = softcap_relu_sqr(X[a_row, K] * W_up[e]^T)
//   Stage 2 (DOWN): Out[c_row, K]                  = H_sorted_f16[sorted_pos, N_up] * W_down[e]^T
// Eliminates scattered intermediate writes/reads and runs softcap_relu_sqr ONCE in Stage 1's epilogue!
// Workspace H_sorted_f16 must hold at least total_pairs * N_up * sizeof(uint16_t) bytes.
hipError_t strix_mxfp4_moe_ffn_relu2(
    const void*          X,                   // [n_tokens, K] F16 or F32
    strix_dtype_t        X_dtype,
    const uint8_t*       W_up_q,              // [num_experts, N_up, K/2]
    const uint8_t*       W_up_e,              // [num_experts, N_up, K/32]
    const uint8_t*       W_down_q,            // [num_experts, K, N_up/2]
    const uint8_t*       W_down_e,            // [num_experts, K, N_up/32]
    strix_mxfp4_layout_t W_layout,
    void*                H_sorted_f16_ws,     // workspace: [total_pairs, N_up] F16
    void*                X_f16_ws,            // optional workspace: [n_tokens, K] F16 (if X_dtype == F32)
    void*                Out,                 // [total_pairs, K] F32 or F16
    strix_dtype_t        Out_dtype,
    const int32_t*       expert_offsets,      // [num_experts + 1]
    const int32_t*       sorted_a_idx,        // [total_pairs] token index in [0, n_tokens)
    const int32_t*       sorted_c_idx,        // [total_pairs] output row index in [0, total_pairs)
    int                  num_experts,
    int                  n_tokens,
    int                  total_pairs,
    int                  K,                   // latent dim (e.g. 1024)
    int                  N_up,                // expert hidden dim (e.g. 3072)
    float                softcap_s,           // e.g. 16.0f (0.0f = pure ReLU^2)
    hipStream_t          stream);

// v5 Fused MoE FFN with 2-bucket LPT GPU tile queue (BM=32 for small experts <=32 tok,
// BM=64 LPT-ordered for large experts >32 tok) + optional fused routing-weighted reduction!
//   - If routing_weights != NULL: multiplies Stage 2 output by routing_weights[c_row] and
//     accumulates across top_k routes directly into Out[n_tokens, K] (must be STRIX_DTYPE_F32)!
//   - If routing_weights == NULL: writes Out[total_pairs, K] (F32 or F16) directly.
//   - tile_ws: device scratch of at least (2 * num_experts + total_pairs / 64 + 16) * 8 bytes (~16 KB).
hipError_t strix_mxfp4_moe_ffn_relu2_v5(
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
    const float*         routing_weights,     // optional [total_pairs] F32; NULL = no reduction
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
    hipStream_t          stream);

// Direct n=1 decode MoE FFN (top_k <= 64).
// Consumes PRESHUFFLED_W32 MXFP4 weights & FP16 input X[1, K], writes canonical Out[top_k, K] F32.
// Bypasses 512-expert CSR sort & binary search completely.
hipError_t strix_mxfp4_moe_ffn_relu2_direct_n1(
    const uint16_t*      X_f16,               // [1, K] FP16
    const uint8_t*       W_up_q,              // [num_experts, N_up, K/2] PRESHUFFLED_W32
    const uint8_t*       W_up_e,              // [num_experts, N_up, K/32]
    const uint8_t*       W_down_q,            // [num_experts, K, N_up/2] PRESHUFFLED_W32
    const uint8_t*       W_down_e,            // [num_experts, K, N_up/32]
    uint16_t*            H_ws_f16,            // [top_k, N_up] FP16
    float*               Out_f32,             // [top_k, K] F32 in canonical pair order
    const int32_t*       expert_ids,          // [top_k]
    int                  num_experts,         // bounds guard for expert_ids
    int                  top_k,               // e.g. 10 (<= 64)
    int                  K,                   // multiple of 32
    int                  N_up,                // multiple of 32
    float                softcap_s,
    hipStream_t          stream);

// ----------------------------------------------------------------------------
// Long-Context Sparse Attention (Lightning Indexer + Top-K + Sparse FlashAttn)
// ----------------------------------------------------------------------------

// Fused 4-head D=128 FP16-WMMA Lightning Indexer + exact ordered-FP16 Top-K.
// Supports both prefill (n_q >= 16) and Split-K decode (n_q = 1..15).
// scores_f16_ws must hold at least n_q * n_kv * sizeof(uint16_t) bytes.
// scratch_ws (optional, for Split-K decode Top-K when n_q < 16) should hold at least
// strix_lightning_indexer_topk_scratch_bytes(n_q) bytes (can alias the second half of ggml's F32 buffer).
// If d_pos != NULL, reads causal_base = (int)d_pos[0] on GPU (100% HIP-graph replay safe);
// else if causal_base >= 0, uses exact causal mask (k <= causal_base + q) with zero M DRAM reads;
// otherwise reads optional FP16 mask M[n_q, n_kv].
size_t strix_lightning_indexer_topk_scratch_bytes(int n_q);

hipError_t strix_lightning_indexer_topk(
    const float*    Q,                // [n_q, 4, 128] FP32
    const uint16_t* K,                // [n_kv, 128] FP16
    const float*    W,                // [n_q, 4] FP32
    const uint16_t* M,                // [n_q, n_kv] FP16 mask (optional, ignored if causal)
    uint16_t*       scores_f16_ws,    // workspace: [n_q, n_kv] uint16
    void*           scratch_ws,       // optional workspace for Split-K decode Top-K
    size_t          scratch_bytes,    // size of scratch_ws in bytes
    int32_t*        out_ids,          // [n_q, top_k] int32 output indices
    int             n_q,
    int             n_kv,
    int             top_k,
    int             causal_base,      // >= 0: causal mask k <= causal_base + q; < 0: use M
    const int64_t*  d_pos,            // optional GPU pointer to pos[0] (overrides causal_base)
    int64_t         stride_q_h,       // floats between heads (e.g. 128)
    int64_t         stride_q_tok,     // floats between query tokens (e.g. 512)
    int64_t         stride_k_tok,     // halfs between KV tokens (e.g. 128)
    int64_t         stride_w_tok,     // floats between query tokens (e.g. 4)
    int64_t         stride_m_tok,     // halfs between mask rows (e.g. n_kv)
    hipStream_t     stream);

// O(1)-in-context-length FP16-WMMA Sparse FlashAttention (DKQ=DV=256, GQA=16).
// Supports both prefill (n_q >= 16) and Split-K decode (n_q = 1..15) via splitk_ws.
// If ids == NULL, runs exact dense causal attention over k in [0, n_top) (n_top <= n_kv).
// If d_pos != NULL, reads causal_base = (int)d_pos[0] on GPU (100% HIP-graph replay safe).
size_t strix_sparse_flash_attn_256_ws_floats(int n_q, int n_top);

hipError_t strix_sparse_flash_attn_256(
    const float*    Q,                // [n_q, 16, 256] FP32
    const uint16_t* K,                // [n_kv, 256] FP16
    const uint16_t* V,                // [n_kv, 256] FP16
    const int32_t*  ids,              // [n_q, n_top] int32, or NULL for dense causal [0..n_top-1]
    const uint16_t* M,                // [n_q, n_kv] FP16 causal mask (optional, ignored if causal)
    float*          O,                // [n_q, 16, 256] FP32 output
    float*          splitk_ws,        // optional workspace (>= ws_floats floats) for Split-K decode
    int             n_q,
    int             n_kv,
    int             n_top,
    int             causal_base,      // >= 0: causal mask k <= causal_base + q; < 0: use M
    const int64_t*  d_pos,            // optional GPU pointer to pos[0] (overrides causal_base)
    float           scale,
    int64_t         stride_q_head,    // floats between heads (e.g. 256)
    int64_t         stride_q_tok,     // floats between query tokens (e.g. 4096)
    int64_t         stride_k_tok,     // halfs between KV tokens (e.g. 256)
    int64_t         stride_v_tok,     // halfs between KV tokens (e.g. 256)
    int64_t         stride_m_tok,     // halfs between mask rows (e.g. n_kv)
    int64_t         stride_o_head,    // floats between output heads (e.g. 256)
    int64_t         stride_o_tok,     // floats between output tokens (e.g. 4096)
    hipStream_t     stream);

// ----------------------------------------------------------------------------
// Standalone NemoChonk-Nano Ops (zero-ggml straight-line inference)
// ----------------------------------------------------------------------------

hipError_t strix_nano_embed_q8_hc3(
    const int8_t* embd_q, const uint16_t* embd_d, const int32_t* ids,
    void* out_h, int n_tokens, int dim, int out_bf16, hipStream_t stream);

hipError_t strix_nano_embed_f32_hc3(
    const float* embd_f32, void* out_h, int n_tokens, int dim, int out_bf16, hipStream_t stream);

hipError_t strix_nano_q8_0_get_rows(
    const int8_t* embd_q, const uint16_t* embd_d, const int32_t* ids,
    float* out_f32, int n_tokens, int dim, hipStream_t stream);

hipError_t strix_nano_hc_pre_rms_norm(
    const void* x, const float* hc_rw, const float* norm_w,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, int dim, float eps, int in_is_bf16, hipStream_t stream);

hipError_t strix_nano_hc_post(
    const float* upd, const float* upd2, const void* res, const float* ww, const float* mw,
    void* dst, int n_tokens, int dim, int is_bf16, hipStream_t stream);

// Fused HC3 post-update + next HC3 pre-RMSNorm (from dst) + optional shortcut pre-RMSNorm (from res).
// Requires dst != res and dim <= 3072 (divisible by 4). Preserves exact BF16 rounding when is_bf16 != 0.
hipError_t strix_nano_hc_post_pre_rms(
    const float* upd, const float* upd2, const void* res, const float* ww, const float* mw,
    void* dst,
    const float* next_rw, const float* next_nw, float* next_f32, uint16_t* next_f16,
    const float* short_rw, const float* short_nw, uint16_t* short_f16,
    int n_tokens, int dim, float eps, int is_bf16, hipStream_t stream);

hipError_t strix_nano_ssm_conv_silu_qkv(
    const float* qkv, float* conv_state, float* conv_hist, const float* conv_w,
    float* q0_out, float* k_out, float* v_out,
    int n_tokens, int conv_hist_stride, int verify_mode, hipStream_t stream);

hipError_t strix_nano_ssm_conv_silu_qkv_f16(
    const float* qkv, float* conv_state, const float* conv_w,
    uint16_t* q0_out_f16, uint16_t* k_out_f16, float* v_out_f32,
    int n_tokens, hipStream_t stream);

hipError_t strix_nano_gdn_prep_gb(
    const float* gab, const float* dt_bias, const float* ssm_a,
    float* g_out, float* b_out, int n_tokens, hipStream_t stream);

// force_path: 0=auto, 1=recurrent FP32, 2=chunked WY WMMA FP16
hipError_t strix_nano_gdn(
    const float* q0, const float* k, const float* v, const float* g, const float* b,
    float* rec_state, float* rec_hist, float* y_out,
    int n_tokens, int verify_mode, int force_path, hipStream_t stream);

// Prefill-only compact-Q WY WMMA GDN consuming pre-scaled FP16 Q and FP16 K directly!
hipError_t strix_nano_gdn_f16(
    const uint16_t* q0_f16, const uint16_t* k_f16, const float* v, const float* g, const float* b,
    float* rec_state, float* y_out, int n_tokens, hipStream_t stream);

hipError_t strix_nano_silu_mul_rms_norm(
    const float* gab, const float* y, const float* norm_w,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, float eps, hipStream_t stream);

hipError_t strix_nano_layer_norm_affine(
    const float* x, const float* w, const float* b,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, int dim, float eps, hipStream_t stream);

hipError_t strix_nano_moe_reduce_rms_norm(
    const float* route_out, const float* weights, const float* norm_w,
    float* out_f32, uint16_t* out_f16,
    int n_tokens, int dim, int top_k, float eps, hipStream_t stream);

hipError_t strix_nano_kv_append_f16(
    const float* k_f32, const float* v_f32,
    uint16_t* key_cache, uint16_t* val_cache,
    int n_tokens, hipStream_t stream);

hipError_t strix_nano_router_f16_topk(
    const uint16_t* X_f16, const uint16_t* W_f16, const float* exp_probs_b,
    float* logits_ws, int32_t* out_ids, float* out_weights,
    int n_tokens, int num_experts, int K, int top_k, float weight_scale,
    hipStream_t stream);

hipError_t strix_nano_f32_gemm_small_scale(
    const float* A, const float* W, float* C,
    int M, int N, int K, float scale, hipStream_t stream);

hipError_t strix_nano_add_f32(
    const float* a, const float* b, float* dst, int64_t n_elems, hipStream_t stream);

hipError_t strix_nano_concat_f32_to_f16(
    const float* a, const float* b, uint16_t* out_f16,
    int n_tokens, int dim, hipStream_t stream);

hipError_t strix_nano_commit_gdp_all(
    float* const* rec_dsts, const float* const* rec_hists,
    float* const* conv_dsts, const float* const* conv_hists,
    int n_gdp_layers, int accept_idx, int conv_hist_stride, hipStream_t stream);

hipError_t strix_nano_q8_preshuf_to_mxfp4_preshuf(
    const int8_t* in_q, const uint16_t* in_d,
    uint8_t* out_q, uint8_t* out_e,
    int64_t num_rows, int K, hipStream_t stream);

#ifdef __cplusplus
}
#endif
