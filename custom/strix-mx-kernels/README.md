# strix-mx-kernels

Standalone HIP C++ GEMM / GEMV / MoE / sparse-attention kernel library for **OCP MXFP4**, **OCP MXFP8**, and **Q8_0** on **AMD Strix Halo (`gfx1151`, Radeon 8060S, RDNA 3.5 Wave32 WMMA)** — exact quantized-weight decoding for model scale ranges with FP16 WMMA inputs and FP32 accumulation — plus a drop-in `ggml-hip` / `llama.cpp` fusion adapter.

## Hardware Ceilings on `gfx1151` (Measured Directly on Silicon)

Measured via `bench/bench_peak_wmma.hip` on Radeon 8060S (40 CUs / 80 SIMD32 @ ~2.9 GHz, LPDDR5X-8000 ~256 GB/s):

| Instruction | Precision | Measured Peak | Theoretical Peak | Latency |
|---|---|---:|---:|---:|
| `v_wmma_f32_16x16x16_f16` | FP16 → FP32 | **55.01 TFLOP/s** | 59.4 TFLOP/s | 32 cyc/SIMD |
| `v_wmma_f16_16x16x16_f16` | FP16 → FP16 | **54.99 TFLOP/s** | 59.4 TFLOP/s | 32 cyc/SIMD |
| `v_wmma_i32_16x16x16_iu8` | INT8 → INT32 | **55.35 TOPS** | 59.4 TOPS | 32 cyc/SIMD |
| `v_wmma_i32_16x16x16_iu4` | INT4 → INT32 | **107.20 TOPS** | 118.8 TOPS | 16 cyc/SIMD (lossy W4A4 only) |

Because `gfx1151` has no native FP4/FP8 WMMA and INT8 WMMA has the same 32-cycle throughput as FP16 WMMA, **FP16→FP32 WMMA with exact register/LDS quantized-weight decoding** (no lossy activation quantization down to INT4) is the optimal precision/throughput path on Strix Halo.

## Architecture Highlights

- **Cooperative Unpack into 32 KiB Single-Buffer XOR-Swizzled `BK=64` LDS:**
  All 256 threads cooperatively unpack quantized weights once into `smem_W` (`BK=64`, zero-padding XOR bank swizzle), keeping LDS `<= 32 KiB/block` (2 blocks/CU = 4 blocks/WGP) and making the inner WMMA loop pure `ds_load_b128` + `v_wmma_f32_16x16x16_f16`. Streaming `a_frag` one `mi` tile at a time eliminates all VGPR spilling (`ScratchSize = 0`).
- **1-Cycle RDNA 3.5 `v_perm_b32` E2M1 Decoder:**
  Decodes 2 MXFP4 E2M1 nibbles directly to `half2` with branchless bit-permute lookup.
- **Fused 2-Stage MoE FFN (`strix_mxfp4_moe_ffn_relu2`):**
  Stage 1 computes `UP` + 4-cycle hardware `exp2f`-based `softcap_relu_sqr` and writes contiguous expert-sorted FP16 (`H_sorted_f16`), eliminating scattered FP32 RMW intermediates and cutting Stage 2 (`DOWN`) activation bandwidth in half.
- **Zero Extra Steady-State VRAM (`adapters/ggml/strix_ggml_adapter.cuh`):**
  GGUF `block_mxfp4` is 17 bytes per 32 weights (`1B e + 16B qs`); `PRESHUFFLED_W32` (`[W_q (16/17) | W_e (1/17)]`) is the **exact same 17 bytes per 32 weights**. The `ggml-hip` adapter lazily repacks `W_up` / `W_down` in-place once on first use via a temporary single-tensor scratch buffer, leaving **0 bytes of extra steady-state VRAM**, and is 100% HIP-Graph safe.
- **Tile-Aligned Coalesced Decode/Verify MoE GEMV + Fused Reduction (`strix_mxfp4_moe_ffn_relu2_v5`):**
  128-thread (`16 rows × 8 K-slices`) kernel aligned to `PRESHUFFLED_W32` 16-row tiles with L2-coalesced `grid=(total_pairs, N/16)` ordering so duplicate draft tokens share weight tiles in L2 simultaneously, plus fused `*routing_weights` reduction for small decode/verify batches (`n_tokens <= 6`). For prefill (`n_tokens > 6`), the 4-stripe non-atomic `v4` kernel pairs with `ggml`'s coalesced reduction (measured ~35 ms faster than `gfx1151` FP32 global `atomicAdd`).
- **Pre-cast W8A16 `strix_q8_0_gemm` (Zero-Shadow VRAM Mode):**
  Pre-casts `A` (`F32→F16`) once per matmul and reads `Q8_0` weights in-place (`1.06 B/param`, reclaiming **6.59 GB RAM** vs `NANO_PREFILL_F16=1`), hitting `34.5–37.7 TFLOP/s` and outperforming `hipBLASLt` FP16 on NemoChonk dense layers.

## Benchmarks (AMD Radeon 8060S, `gfx1151`, ROCm 10.1)

### Standalone Microbenchmarks (`./build/bench_all`)

| Kernel | Shape / Config | Latency | Throughput / BW |
|---|---|---:|---:|
| Dense MXFP4 GEMV (`M=1`, preshuffled) | `[16896 × 3072]` | `0.081 ms` | **342.9 GB/s** |
| Dense MXFP4 GEMM (linear) | `2048 × 16896 × 3072` | `5.419 ms` | **39.23 TFLOP/s** |
| Dense MXFP4 GEMM (preshuffled) | `2048 × 16896 × 3072` | `5.461 ms` | **38.93 TFLOP/s** |
| Dense MXFP4 GEMM (preshuffled) | `4096 × 4096 × 4096` | `3.929 ms` | **34.98 TFLOP/s** |
| **Fused MoE UP+softcap+DOWN (`bs=2048`)** | `512E, top-10, 1024→3072→1024` | **`11.789 ms/L` (`28L = 330.1 ms`)** | **21.86 TFLOP/s** (`W @ 145.2 GB/s`) |
| **Fused MoE UP+softcap+DOWN (`bs=1`)** | `512E, top-10, 1024→3072→1024` | **`0.125 ms/L` (`28L = 3.5 ms`)** | bandwidth-saturated |
| Dense Q8_0 GEMV (`M=1`, zero F16 shadow) | `[16896 × 3072]` | `0.245 ms` | **225.1 GB/s** |
| Dense Q8_0 GEMM (W8A16 linear / preshuf `0x6400`) | `2048 × 16896 × 3072` | `5.407 / 5.03 ms` | **39.32 / 42.2 TFLOP/s** |
| Dense OCP MXFP8 GEMV (`M=1`) | `[16896 × 3072]` | `0.240 ms` | **223.7 GB/s** |
| Dense OCP MXFP8 GEMM (`E4M3FN + UE8M0`) | `2048 × 16896 × 3072` | `5.753 ms` | **36.96 TFLOP/s** |

### End-to-End NemoChonk-Nano 95B-A7B (`gufochonk` + patched `llama.cpp`, `ROCBLAS_USE_HIPBLASLT=1`)

Measured on `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf` (95B total / 7B active, 512 experts, top-10, 28 MoE layers, 32 GDN layers) with the full lossless/near-lossless stack:
- **Async-prefetched MXFP4 MoE (`strix_mxfp4_moe_ffn_relu2`):** Deferring `e8m0_to_fp16` out of `load_regs()` removes the `s_waitcnt` stall on `W_e`, dropping 28-layer MoE prefill from `444 → 330 ms` (`21.86 TFLOP/s`, `145 GB/s` across 47.9 GB of weights).
- **Preshuffled `42.2 TFLOP/s` W8A16 `Q8_0` (`0x6400` magic-FP16 `v_perm_b32` unpack) + 7-op Dense FFN Fusion + Per-Graph `A_f16` Cache:** Reclaims **6.59 GB RAM** (`NANO_PREFILL_F16=0 STRIX_MX_Q8=1`) and beats `hipBLASLt` FP16.
- **`C=32, V=32` single-pass FP16 WMMA GDN (`170 → 91 ms`) + 12-op `ssm_conv1d + q0/k` warp-shuffle head-RMSNorm (`76 → 46 ms`) + 5-op GDN output-gate fusion (`18 → 10.7 ms`).**
- **1-pass `DSV4_HC_PRE → RMS_NORM → MUL` (with register-fused FP16 cache write) + BF16 HC residual `h` (`124.5 → 72 ms`) + flat-1D `pad_f32_flat` (`18 → 0.6 ms`).**

| Benchmark (`ROCBLAS_USE_HIPBLASLT=1`, uncontended) | Baseline (`STRIX_MX_MOE=0`, stock GDN/HC/conv/pad) | Full Stack + F16 Shadow (`NANO_PREFILL_F16=1`) | **Full Stack + Zero-Shadow Q8 (`NANO_PREFILL_F16=0 STRIX_MX_Q8=1`)** |
|---|---:|---:|---:|
| Prefill Chunk 0 (`bs=2048`) | `1,562.51 ms` (`1,310.7 tok/s`) | `1,222.58 ms` (`1,675.1 tok/s`, `+27.8%`) | **`1,013.07 ms` (`2,021.6 tok/s`, `+54.2%`)** |
| Prefill Steady 8K (`4 × 2048`) | `6,615.76 ms` (`1,238.3 tok/s`) | `5,253.04 ms` (`1,559.5 tok/s`, `+25.9%`) | **`4,450.48 ms` (`1,840.7 tok/s`, `+48.6%`)** |
| Weight VRAM | `60.04 GB` | `60.13 GB` | **`53.45 GB` (`-6.59 GB`)** |
| Speculative Decode (`test-all` MTP+Lookup) | `PASSED 100%` | `PASSED 100%` | **`PASSED 100%` (`76.0 tok/s` edit, `50.7 tok/s` json, `41.2 tok/s` rust)** |
| 2048-tok full-vocab logit parity | reference | `cos = 0.99872` (`top1` exact) | **`cos = 0.99872` (`top1` exact; `0.99990` w/ `NANO_ROUTER_F16=0`, `NANO_HC_BF16=0`)** |

## Building & Testing

```sh
# Build libstrix_mx.so, libstrix_mx.a, test_parity, bench_all, bench_peak_wmma
make -j$(nproc)

# Run 23-case CPU FP32 reference parity suite
./build/test_parity

# Run standalone microbenchmarks
./build/bench_all

# Measure raw gfx1151 WMMA ceilings
./build/bench_peak_wmma
```

## Integrating into `llama.cpp` / `ggml-hip`

Pass `-DGGML_STRIX_MX_DIR=/path/to/strix-mx-kernels` when configuring `llama.cpp` with `adapters/ggml/strix_ggml_adapter.cuh` hooked into `ggml/src/ggml-cuda/fusion.cu` and `ggml/src/ggml-hip/CMakeLists.txt` (see `/home/philipp/program/gufo/llama.cpp` for the reference patch).

At runtime, set `STRIX_MX_MOE=0` to disable the fused MoE kernel for A/B comparison (enabled by default).

## Directory Layout

- `include/strix_mx.h` — Public C ABI
- `kernels/common.cuh` — `v_perm_b32` E2M1 & E4M3FN decoders, hardware `exp2f` softcap-ReLU², XOR LDS swizzle
- `kernels/convert.hip` — GGUF→OCP/preshuffled converters, GPU CSR MoE token sorter, vectorized F32→F16 cast
- `kernels/mxfp4_gemm.hip` — Dense MXFP4 WMMA GEMM & GEMV
- `kernels/mxfp4_moe.hip` — Grouped MoE WMMA, fused 2-stage `strix_mxfp4_moe_ffn_relu2`, tile-aligned decode GEMV
- `kernels/q8_0_gemm.hip` — Direct W8A16 Q8_0 WMMA GEMM & GEMV
- `kernels/mxfp8_gemm.hip` — OCP MXFP8 (`E4M3FN + UE8M0`) WMMA GEMM & GEMV
- `kernels/sparse_attn.hip` — Prefill + Split-K decode Lightning Indexer, ordered-FP16 Top-K, and Sparse FlashAttention-256
- `adapters/ggml/strix_ggml_adapter.cuh` — Drop-in `ggml-hip` MoE FFN, dense Q8_0 FFN, and sparse attention fusion adapter
- `tests/test_parity.hip` — 37-case CPU double-precision reference parity + C ABI validation suite
- `bench/bench_all.hip`, `bench/bench_sparse.hip`, `bench/bench_peak_wmma.hip` — Microbenchmarks & silicon ceiling probe
