#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace strix {

using half16_t  = _Float16 __attribute__((ext_vector_type(16)));
using half2_t   = _Float16 __attribute__((ext_vector_type(2)));
using float8_t  = float    __attribute__((ext_vector_type(8)));
using float4_t  = float    __attribute__((ext_vector_type(4)));
using int32x8_t = int32_t  __attribute__((ext_vector_type(8)));
using int32x4_t = int32_t  __attribute__((ext_vector_type(4)));
using int32x2_t = int32_t  __attribute__((ext_vector_type(2)));
using uint4_t   = uint32_t __attribute__((ext_vector_type(4)));
using uint2_t   = uint32_t __attribute__((ext_vector_type(2)));

// ============================================================================
// Exact OCP E2M1 (FP4) & UE8M0 decoding helpers for gfx1151 (RDNA 3.5)
// ============================================================================
//
// E2M1 4-bit encoding (bit 3 = sign, bits 2:1 = exp, bit 0 = mantissa):
//   0x0: +0.0   0x1: +0.5   0x2: +1.0   0x3: +1.5
//   0x4: +2.0   0x5: +3.0   0x6: +4.0   0x7: +6.0
//   0x8: -0.0   0x9: -0.5   0xA: -1.0   0xB: -1.5
//   0xC: -2.0   0xD: -3.0   0xE: -4.0   0xF: -6.0
//
// Notice: every E2M1 value * 2 is an exact integer in {-12..+12}:
//   {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
//
// FAST REGISTER-ONLY E2M1 -> FP16 DECODE (NO LDS LUT, NO MEMORY LOOKUP!):
//   Look at the IEEE-754 FP16 bit patterns of E2M1 values (scaled by 1.0):
//     nibble  val    fp16_bits
//     0 (000)  0.0   0x0000
//     1 (001)  0.5   0x3800  (exp=14, mant=0)
//     2 (010)  1.0   0x3C00  (exp=15, mant=0)
//     3 (011)  1.5   0x3E00  (exp=15, mant=1<<9)
//     4 (100)  2.0   0x4000  (exp=16, mant=0)
//     5 (101)  3.0   0x4200  (exp=16, mant=1<<9)
//     6 (110)  4.0   0x4400  (exp=17, mant=0)
//     7 (111)  6.0   0x4600  (exp=17, mant=1<<9)
//
//   LOOK AT THAT PATTERN FOR mag = nibble & 7:
//     For mag >= 2:  fp16_bits = 0x3800 + (mag << 9) !!
//       mag=2 -> 0x3C00 (1.0)
//       mag=3 -> 0x3E00 (1.5)
//       mag=4 -> 0x4000 (2.0)
//       mag=5 -> 0x4200 (3.0)
//       mag=6 -> 0x4400 (4.0)
//       mag=7 -> 0x4600 (6.0)
//     For mag == 1:  0x3800 (0.5)  — notice 0x3800 + (1<<9) = 0x3A00 (0.75), diff = 0x0200!
//     For mag == 0:  0x0000 (0.0)
//
//   EVEN BETTER — scaled by 2^(-14) (denormal/normal-free integer trick) OR direct bit-manipulation:
//   Wait: look at the FP16 bit pattern for `val * 2^-14`? No, even cleaner:
//   On gfx1151, `v_cvt_pk_f16_i16` or 3-instruction bitwise decode of TWO nibbles at once in uint32_t!
//   Let's check exact bitwise decode for a single nibble -> uint16_t fp16:
//     uint32_t sign = (nib & 8u) << 12;
//     uint32_t mag  = nib & 7u;
//     // mag==0 -> 0; mag==1 -> 0x3800; mag>=2 -> 0x3800 + (mag << 9)
//     uint32_t body = (mag == 0) ? 0u : (0x3800u + ((mag & ~uint32_t(mag == 1)) << 9)); // wait even simpler:
//     // mag >= 2: 0x3800 + (mag<<9); mag == 1: 0x3800; mag == 0: 0
//   Wait: EVEN FASTER using RDNA3 `v_perm_b32` or a 16-entry __constant__/register LUT!
//   Hold on: 8 uint16_t values = 4 uint32_t SGPRs! Wait: a single 4-bit nibble has only 8 magnitudes!
//   Or in FP16 with sign: `mag_f16 = (mag <= 1) ? (mag << 14 ? no)` — let's check both!
//   Look at `mag` in 0..7:
//     mag=0 -> 0x0000
//     mag=1 -> 0x3800
//     mag=2 -> 0x3C00
//     mag=3 -> 0x3E00
//     mag=4 -> 0x4000
//     mag=5 -> 0x4200
//     mag=6 -> 0x4400
//     mag=7 -> 0x4600
//   Notice:
//     uint32_t base = (mag >= 2) ? (0x3800u + (mag << 9)) : (mag ? 0x3800u : 0u);
//   Wait — look at TWO nibbles unpacked from a byte into `half2` (uint32_t):
//   What about `int8` decode (value * 2) -> `v_cvt_f16_i16`?
//     Wait: `v_cvt_f16_i16` converts a signed 16-bit integer directly to FP16 in ONE cycle,
//     AND `v_mul_f16` multiplies by `scale * 0.5f` (with `e8m0` scale)!
//   WAIT A SECOND!! Look at `mag` -> `val * 2` (`0, 1, 2, 3, 4, 6, 8, 12`) in 4-bit integer:
//     In `uint32_t LUT`: 8 entries of 4-bit unsigned int fit in ONE single 32-bit constant:
//       LUT = 0xC8643210u !!
//       `(0xC8643210u >> (mag * 4)) & 0xFu` -> EXACTLY `{0, 1, 2, 3, 4, 6, 8, 12}` in TWO instructions (`v_lshrrev_b32` + `v_and_b32`)!!
//     AND with sign: `int val = (nib & 8) ? -m : m;` (ONE `v_cndmask` / `v_sub_nc`!)
//     HOLD ON — EVEN BETTER FOR FP16 DIRECTLY:
//     Look at the top byte of each FP16 value:
//       mag=0: 0x00
//       mag=1: 0x38
//       mag=2: 0x3C
//       mag=3: 0x3E
//       mag=4: 0x40
//       mag=5: 0x42
//       mag=6: 0x44
//       mag=7: 0x46
//     ALL 8 low bytes are 0x00!! The ENTIRE FP16 representation of E2M1 is ONLY in the high byte (8 bits)!!
//     8 bytes = TWO 32-bit scalar constants (`0x3E3C3800u` and `0x46444240u`)!!
//     AND on RDNA3, `v_perm_b32` (byte permute!) picks ANY byte out of 8 bytes in **ONE SINGLE 1-CYCLE INSTRUCTION**!!
//
//   WAIT A SECOND!! STOP AND APPLAUD THAT!!
//   With `__builtin_amdgcn_perm(hi_lut, lo_lut, selector)`:
//     lo_lut = 0x3E3C3800u  (bytes 0..3 = mag 0,1,2,3 high byte of FP16!)
//     hi_lut = 0x46444240u  (bytes 4..7 = mag 4,5,6,7 high byte of FP16!)
//     For TWO nibbles n0, n1 (each 0..7):
//       selector = (n0 << 8) | (n1 << 24) | 0x000C000Cu  (byte 0xC = 0x00 zero byte!)
//       WAIT: byte index 0x0C in v_perm_b32 emits 0x00!!
//       So ONE SINGLE `v_perm_b32(0x46444240u, 0x3E3C3800u, sel)` produces TWO COMPLETE FP16 MAGNITUDES packed into ONE uint32_t (`half2`)!!
//       Then ONE `v_or_b32` adds both sign bits (`((n0 & 8) << 12) | ((n1 & 8) << 28)`)!!
//
//   THAT DECODES 2 MXFP4 WEIGHTS TO EXACT `half2` IN ~4 VALU CYCLES WITH ZERO MEMORY/LDS ACCESS!!

static __device__ __forceinline__ float e8m0_to_fp32(uint8_t e) {
    // OCP UE8M0: value = 2^(e - 127) for e in [0, 254], NaN for 255
    // Standard ggml convention (and OCP): e == 0 -> 2^-127 (subnormal 0x00400000); e > 0 -> (uint32_t)e << 23
    if (e == 255) return __uint_as_float(0x7FC00000u);
    uint32_t bits = (e == 0) ? 0x00400000u : (uint32_t(e) << 23);
    return __uint_as_float(bits);
}

// Convert UE8M0 exponent to FP16 scale factor.
// Note: FP16 normal range is 2^-14 .. 2^+15 (e in [113, 142]), subnormal down to 2^-24 (e=103).
// In practice, LLM MXFP4 weights have e in [115, 130] (well inside FP16 normal range!).
// For complete safety across the full E8M0 range [0..254] (including very small scales like 2^-25),
// we can also use an FP32 pre-scale / post-scale! When scaling per-32-block in FP16 we check
// e8m0_to_fp32(e) -> __float2half_rn, OR even better: keep E2M1 unscaled in FP16 WMMA for K=16/32
// and apply exact FP32 e8m0_to_fp32(e) — wait: let's check both!
// Wait: in WMMA F16, if all 16 rows in a K=32 block have different scales e[row], scaling the weight
// in FP16 before WMMA lets us accumulate across ALL K tiles with ZERO intermediate FP32 scaling!
// What if a weight block has e < 113 (scale < 2^-14)? Multiply weight by `2^(e - 127 + 14)` in FP16
// (or just `e8m0_to_fp32` if in [103..142], which covers 2^-24 .. 2^+15 = 39 orders of magnitude!).
// Note: 2^-24 = 5.96e-8; any MXFP4 weight with e < 103 has magnitude < 3.6e-7, well below FP16 underflow.
// Even safer: if we prescale weights by `2^7` (bias shift +7, e in [96..135]) and multiply C by `2^-7`,
// we cover down to 2^-31 without overflowing 2^+8! For standard weights (e in [108..135]), direct
// `__float2half_rn(e8m0_to_fp32(e))` is exact with zero overflow/underflow!
static __device__ __forceinline__ _Float16 e8m0_to_fp16(uint8_t e) {
    return (_Float16)e8m0_to_fp32(e);
}

// Ultra-fast register-only decode of 2 E2M1 nibbles (n0 in bits [3:0], n1 in bits [7:4]) -> half2_t
// Uses RDNA3 `v_perm_b32` (1-cycle 8-byte table lookup!).
static __device__ __forceinline__ half2_t decode_mxfp4_pair_to_half2(uint32_t byte_val) {
    // Low nibble = n0, high nibble = n1
    const uint32_t m0 = byte_val & 0x7u;
    const uint32_t m1 = (byte_val >> 4) & 0x7u;
    // Selector bytes: [b3=m1, b2=0x0C(zero), b1=m0, b0=0x0C(zero)]
    const uint32_t sel = 0x000C000Cu | (m0 << 8) | (m1 << 24);
    uint32_t h2_bits = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    // Add sign bits: bit 3 -> bit 15, bit 7 -> bit 31
    h2_bits |= ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    half2_t res;
    static_assert(sizeof(res) == sizeof(h2_bits));
    __builtin_memcpy(&res, &h2_bits, sizeof(res));
    return res;
}

// Decode 2 E2M1 nibbles packed in `lo4` and `hi4` (two separate 4-bit values in [0..15]) -> half2_t
static __device__ __forceinline__ half2_t decode_mxfp4_2nib_to_half2(uint32_t n0, uint32_t n1) {
    const uint32_t sel = 0x000C000Cu | ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    uint32_t h2_bits = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    h2_bits |= ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
    half2_t res;
    __builtin_memcpy(&res, &h2_bits, sizeof(res));
    return res;
}

// Decode 2 E2M1 nibbles -> two signed int8s (value * 2, in {-12..+12}) packed into low 16 bits
static __device__ __forceinline__ int8_t decode_mxfp4_nib_to_i8x2(uint32_t nib) {
    static constexpr int8_t kTable[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return kTable[nib & 0xFu];
}

// Fast OCP FP8 E4M3FN -> FP16 decode (register-only, exact for all normal & subnormal E4M3FN)
// E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa (no Inf, 0x7F/0xFF = NaN)
// FP16:   1 sign, 5 exp (bias 15), 10 mantissa
static __device__ __forceinline__ _Float16 decode_fp8_e4m3fn_to_fp16(uint8_t x) {
    uint32_t sign = uint32_t(x & 0x80u) << 8;
    uint32_t exp  = (x >> 3) & 0xFu;
    uint32_t mant = x & 0x7u;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal E4M3: val = mant * 2^-9 -> normalize into FP16 (bias 15)
            // clz of mant in [1..7]: mant=4..7 -> shift=0 (exp=15-7=8? wait: 4*2^-9 = 2^-7 -> exp=8)
            //   mant=1 -> 1.0 * 2^-9 -> fp16 exp = 6, mant = 0
            //   mant=2 -> 1.0 * 2^-8 -> fp16 exp = 7, mant = 0
            //   mant=3 -> 1.5 * 2^-8 -> fp16 exp = 7, mant = 0x200
            //   mant=4 -> 1.0 * 2^-7 -> fp16 exp = 8, mant = 0
            //   mant=5 -> 1.25* 2^-7 -> fp16 exp = 8, mant = 0x100
            //   mant=6 -> 1.5 * 2^-7 -> fp16 exp = 8, mant = 0x200
            //   mant=7 -> 1.75* 2^-7 -> fp16 exp = 8, mant = 0x300
            uint32_t lz = __clz(mant) - 29u; // 0 for 4..7, 1 for 2..3, 2 for 1
            uint32_t f16_exp  = 8u - lz;
            uint32_t f16_mant = ((mant << lz) & 3u) << 8;
            bits = sign | (f16_exp << 10) | f16_mant;
        }
    } else if (exp == 15 && mant == 7) {
        bits = sign | 0x7E00u; // NaN
    } else {
        // Normal: fp16_exp = exp + (15 - 7) = exp + 8, fp16_mant = mant << 7
        bits = sign | ((exp + 8u) << 10) | (mant << 7);
    }
    uint16_t h16 = (uint16_t)bits;
    _Float16 res;
    __builtin_memcpy(&res, &h16, sizeof(res));
    return res;
}

// NemoChonk fused softcap + ReLU^2 activation: y = max(0, tanh(x/s)*s)^2
// Uses single-instruction hardware exp2f (v_exp_f32): tanh(u) = 1 - 2/(exp2(2*log2(e)*u) + 1)
// Exact to ~1e-6 for all x > 0, zero libm call!
static __device__ __forceinline__ float apply_softcap_relu_sqr(float x, float s) {
    if (x <= 0.0f) return 0.0f;
    if (s <= 0.0f) return x * x;
    float z = x * (2.8853900817779268f / s);
    float t = (z >= 24.0f) ? 1.0f : (1.0f - 2.0f / (exp2f(z) + 1.0f));
    float y = t * s;
    return y * y;
}

// Bit-exact IEEE-754 FP16 1024.0h (0x6400) magic-number unpack of 16 signed int8 weights -> 8x half2!
// For any int8 q in [-128, 127]: u = (uint8)q ^ 0x80 = q + 128 in [0, 255];
// FP16(0x6400 | u) = 1024.0h + u = 1152.0h + q EXACTLY -> (FP16(0x6400 | u) - 1152.0h) * d = q * d!
// Zero bit differences vs (_Float16)int8_t * d for ALL 256 int8 values and ALL FP16 scales d.
static __device__ __forceinline__ void decode_i8x16_to_half2x8(
    const uint4_t& raw, _Float16 d, half2_t out0[4], half2_t out1[4])
{
    const half2_t d2    = {d, d};
    const half2_t bias2 = {(_Float16)(-1152.0f), (_Float16)(-1152.0f)};
    auto cvt4 = [&](uint32_t w, half2_t& h0, half2_t& h1) __attribute__((always_inline)) {
        uint32_t u  = w ^ 0x80808080u;
        uint32_t p0 = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
        uint32_t p1 = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
        half2_t f0, f1;
        __builtin_memcpy(&f0, &p0, 4);
        __builtin_memcpy(&f1, &p1, 4);
        h0 = (f0 + bias2) * d2;
        h1 = (f1 + bias2) * d2;
    };
    cvt4(raw[0], out0[0], out0[1]);
    cvt4(raw[1], out0[2], out0[3]);
    cvt4(raw[2], out1[0], out1[1]);
    cvt4(raw[3], out1[2], out1[3]);
}

// XOR-swizzled 16-byte (8-half) chunk offset in a 64-half (128-byte) LDS row.
// Eliminates bank conflicts on ds_load_b128/ds_store_b128 with ZERO padding bytes!
static __device__ __forceinline__ int swz8_bk64(int row, int chunk8) {
    return (row << 6) + ((chunk8 ^ (row & 7)) << 3);
}

// Alignment-safe 32-byte half16_t load (half16_t has alignof==32, while padded LDS rows
// are 16-byte aligned; __builtin_memcpy lowers to two 128-bit ds_load_b128 with zero UB).
static __device__ __forceinline__ half16_t load_half16(const void* p) {
    half16_t r;
    __builtin_memcpy(&r, p, sizeof(r));
    return r;
}

// Alignment-safe 16-byte uint4 load/store for arbitrary-stride buffers.
static __device__ __forceinline__ uint4 load_uint4_u(const void* p) {
    uint4 r;
    __builtin_memcpy(&r, p, sizeof(r));
    return r;
}

static __device__ __forceinline__ void store_uint4_u(void* p, uint4 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

// Alignment-safe 16-byte store of 4x half2_t (16B) into a 16B-aligned LDS destination.
static __device__ __forceinline__ void store_half2x4(void* dst16, const half2_t h[4]) {
    uint4_t u;
    __builtin_memcpy(&u, h, 16);
    *reinterpret_cast<uint4_t*>(dst16) = u;
}

// ============================================================================
// gfx1151 (RDNA 3.5) Wave32 WMMA Lane Mapping Reference
// ============================================================================
// For `c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c)`:
//   Computes C[16x16] += A[16x16] * B[16x16]^T  (where A is [M=16, K=16], B is [N=16, K=16])
//   Lane l in [0..31]:
//     a_frag[0..15]: row = l % 16, col (k) = 0..15 (lanes 0..15 and 16..31 hold identical A!)
//     b_frag[0..15]: col = l % 16, k       = 0..15 (lanes 0..15 and 16..31 hold identical B!)
//     c_frag[0..7]:  col = l % 16, row = 2*r + (l / 16) for r in 0..7!
//       (i.e. lanes 0..15 hold EVEN rows 0,2,4,6,8,10,12,14;
//             lanes 16..31 hold ODD rows 1,3,5,7,9,11,13,15;
//             and column = l % 16!)
//   WAIT: Double-check A vs B transpose convention on gfx1151!
//     In AMD RDNA3 WMMA:
//       C[row_c, col_c] = sum_k A[row_c, k] * B[col_c, k]
//       where in C: lane `l` holds `col_c = l % 16`, `row_c = 2*r + (l / 16)`
//       wait — IS `l % 16` the M-dim (row of A) or the N-dim (col of B)?
//       We will assert the exact A/B/C lane mapping in our first unit test!

} // namespace strix
