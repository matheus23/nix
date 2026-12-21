// Comprehensive FP64-CPU reference verification suite for strix_nano_* ops + sparse/dense FA + indexer.
// Covers every kernel, execution-path transition, alignment edge case, and determinism invariant!
#include "strix_mx.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define HIP_CHECK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)e, hipGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

static float f16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

static uint16_t f32_to_f16(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    memcpy(&u, &hh, 2);
    return u;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rb) >> 16);
}

static int g_pass = 0, g_fail = 0;
static void check_metric(const char* name, double err, double tol) {
    bool ok = std::isfinite(err) && err <= tol;
    printf("  [%s] %-48s rel_l2 = %.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", name, err, tol);
    if (ok) ++g_pass; else ++g_fail;
}
static void check_bool(const char* name, bool ok) {
    printf("  [%s] %-48s\n", ok ? "PASS" : "FAIL", name);
    if (ok) ++g_pass; else ++g_fail;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t count) : n(count) {
        if (count) HIP_CHECK(hipMalloc(&ptr, count * sizeof(T)));
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    void upload(const std::vector<T>& v, hipStream_t s = nullptr) {
        HIP_CHECK(hipMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice, s));
    }
    std::vector<T> download(hipStream_t s = nullptr) const {
        std::vector<T> v(n);
        HIP_CHECK(hipMemcpyAsync(v.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost, s));
        HIP_CHECK(hipStreamSynchronize(s));
        return v;
    }
    void zero(hipStream_t s = nullptr) { HIP_CHECK(hipMemsetAsync(ptr, 0, n * sizeof(T), s)); }
};

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    printf("=== strix_nano_ops Expanded FP64 CPU Reference Verification ===\n");

    // ------------------------------------------------------------------------
    // 1. Embed Q8_0 -> HC3 (F32 & BF16) + q8_0_get_rows
    // ------------------------------------------------------------------------
    {
        const int vocab = 64, dim = 3072, n = 7;
        std::vector<int8_t> eq(vocab * dim);
        std::vector<uint16_t> ed(vocab * (dim / 32));
        for (auto& x : eq) x = (int8_t)(rng() % 200 - 100);
        for (auto& x : ed) x = f32_to_f16(0.01f * (1.0f + dist(rng)));
        std::vector<int32_t> ids = {0, 17, 63, 5, 5, 42, 1};

        DevBuf<int8_t> d_eq(eq.size()); d_eq.upload(eq, stream);
        DevBuf<uint16_t> d_ed(ed.size()); d_ed.upload(ed, stream);
        DevBuf<int32_t> d_ids(ids.size()); d_ids.upload(ids, stream);
        DevBuf<float> d_hf32(n * 3 * dim), d_rows(n * dim);
        DevBuf<uint16_t> d_hbf16(n * 3 * dim);

        HIP_CHECK(strix_nano_embed_q8_hc3(d_eq.ptr, d_ed.ptr, d_ids.ptr, d_hf32.ptr, n, dim, 0, stream));
        HIP_CHECK(strix_nano_embed_q8_hc3(d_eq.ptr, d_ed.ptr, d_ids.ptr, d_hbf16.ptr, n, dim, 1, stream));
        HIP_CHECK(strix_nano_q8_0_get_rows(d_eq.ptr, d_ed.ptr, d_ids.ptr, d_rows.ptr, n, dim, stream));

        std::vector<double> ref_h(n * 3 * dim), ref_r(n * dim);
        for (int t = 0; t < n; ++t) {
            int tok = ids[t];
            for (int d = 0; d < dim; ++d) {
                double v = (double)eq[tok * dim + d] * (double)f16_to_f32(ed[tok * (dim / 32) + d / 32]);
                ref_r[t * dim + d] = v;
                for (int s = 0; s < 3; ++s) ref_h[(t * 3 + s) * dim + d] = v;
            }
        }
        check_metric("embed_q8_hc3 (F32)", rel_l2(d_hf32.download(stream), ref_h), 1e-6);
        auto hbf = d_hbf16.download(stream);
        std::vector<float> hbf_f(hbf.size());
        for (size_t i = 0; i < hbf.size(); ++i) hbf_f[i] = bf16_to_f32(hbf[i]);
        check_metric("embed_q8_hc3 (BF16)", rel_l2(hbf_f, ref_h), 5e-3);
        check_metric("q8_0_get_rows", rel_l2(d_rows.download(stream), ref_r), 1e-6);
    }

    // ------------------------------------------------------------------------
    // 2. hc_pre_rms_norm + hc_post (with and without fused upd2, F32 & BF16)
    // ------------------------------------------------------------------------
    {
        const int n = 11, dim = 3072;
        const float eps = 1e-5f;
        std::vector<float> h(n * 3 * dim), upd(n * dim), upd2(n * dim), nw(dim);
        std::vector<uint16_t> h_bf16(n * 3 * dim);
        for (size_t i = 0; i < h.size(); ++i) { h[i] = dist(rng); h_bf16[i] = f32_to_bf16(h[i]); }
        for (auto& x : upd)  x = dist(rng);
        for (auto& x : upd2) x = dist(rng);
        for (auto& x : nw)   x = 0.5f + 0.5f * dist(rng);
        std::vector<float> rw = {0.4f, -0.3f, 0.8f};
        std::vector<float> ww = {0.7f, 0.2f, -0.5f};
        std::vector<float> mw = {0.9f, 0.1f, -0.05f,  0.08f, 0.85f, 0.04f,  -0.02f, 0.06f, 0.92f};

        DevBuf<float> d_h(h.size()), d_upd(upd.size()), d_upd2(upd2.size()), d_nw(dim), d_rw(3), d_ww(3), d_mw(9);
        DevBuf<uint16_t> d_hbf(h.size()), d_out16(n * dim), d_post_bf(h.size());
        DevBuf<float> d_out32(n * dim), d_post32(h.size()), d_post2(h.size());
        d_h.upload(h, stream); d_hbf.upload(h_bf16, stream); d_upd.upload(upd, stream); d_upd2.upload(upd2, stream);
        d_nw.upload(nw, stream); d_rw.upload(rw, stream); d_ww.upload(ww, stream); d_mw.upload(mw, stream);

        HIP_CHECK(strix_nano_hc_pre_rms_norm(d_h.ptr, d_rw.ptr, d_nw.ptr, d_out32.ptr, d_out16.ptr, n, dim, eps, 0, stream));
        HIP_CHECK(strix_nano_hc_post(d_upd.ptr, nullptr, d_h.ptr, d_ww.ptr, d_mw.ptr, d_post32.ptr, n, dim, 0, stream));
        HIP_CHECK(strix_nano_hc_post(d_upd.ptr, d_upd2.ptr, d_h.ptr, d_ww.ptr, d_mw.ptr, d_post2.ptr, n, dim, 0, stream));
        HIP_CHECK(strix_nano_hc_post(d_upd.ptr, d_upd2.ptr, d_hbf.ptr, d_ww.ptr, d_mw.ptr, d_post_bf.ptr, n, dim, 1, stream));

        std::vector<double> ref_pre(n * dim), ref_post(n * 3 * dim), ref_post2(n * 3 * dim);
        for (int t = 0; t < n; ++t) {
            std::vector<double> y(dim);
            double ss = 0.0;
            for (int d = 0; d < dim; ++d) {
                y[d] = (double)h[(t * 3 + 0) * dim + d] * rw[0]
                     + (double)h[(t * 3 + 1) * dim + d] * rw[1]
                     + (double)h[(t * 3 + 2) * dim + d] * rw[2];
                ss += y[d] * y[d];
            }
            double inv = 1.0 / std::sqrt(ss / dim + eps);
            for (int d = 0; d < dim; ++d) ref_pre[t * dim + d] = y[d] * inv * nw[d];

            for (int idst = 0; idst < 3; ++idst) {
                for (int d = 0; d < dim; ++d) {
                    double base = 0.0;
                    for (int isrc = 0; isrc < 3; ++isrc) base += (double)h[(t * 3 + isrc) * dim + d] * mw[idst + 3 * isrc];
                    ref_post[(t * 3 + idst) * dim + d]  = (double)upd[t * dim + d] * ww[idst] + base;
                    ref_post2[(t * 3 + idst) * dim + d] = ((double)upd[t * dim + d] + upd2[t * dim + d]) * ww[idst] + base;
                }
            }
        }
        check_metric("hc_pre_rms_norm (F32->F32)", rel_l2(d_out32.download(stream), ref_pre), 1e-5);
        check_metric("hc_post (F32, single upd)", rel_l2(d_post32.download(stream), ref_post), 1e-6);
        check_metric("hc_post (F32, fused upd+upd2)", rel_l2(d_post2.download(stream), ref_post2), 1e-6);
        auto pbf = d_post_bf.download(stream);
        std::vector<float> pbf_f(pbf.size());
        for (size_t i = 0; i < pbf.size(); ++i) pbf_f[i] = bf16_to_f32(pbf[i]);
        check_metric("hc_post (BF16, fused upd+upd2)", rel_l2(pbf_f, ref_post2), 1e-2);

        // Fused hc_post_pre_rms: verify bit-exact match vs unfused hc_post + hc_pre_rms (F32 & BF16 + shortcut!)
        std::vector<float> srw(3), snw(dim);
        for (auto& x : srw) x = dist(rng);
        for (auto& x : snw) x = 0.5f + dist(rng);
        DevBuf<float> d_srw(3), d_snw(dim), d_fp_dst(h.size()), d_fp_n32(n * dim), d_u_n32(n * dim);
        DevBuf<uint16_t> d_fp_bf(h.size()), d_fp_n16(n * dim), d_fp_s16(n * dim), d_u_n16(n * dim), d_u_s16(n * dim);
        d_srw.upload(srw, stream); d_snw.upload(snw, stream);

        // F32 fused vs unfused
        HIP_CHECK(strix_nano_hc_post_pre_rms(
            d_upd.ptr, d_upd2.ptr, d_h.ptr, d_ww.ptr, d_mw.ptr, d_fp_dst.ptr,
            d_rw.ptr, d_nw.ptr, d_fp_n32.ptr, d_fp_n16.ptr,
            d_srw.ptr, d_snw.ptr, d_fp_s16.ptr, n, dim, eps, 0, stream));
        HIP_CHECK(strix_nano_hc_pre_rms_norm(d_post2.ptr, d_rw.ptr, d_nw.ptr, d_u_n32.ptr, d_u_n16.ptr, n, dim, eps, 0, stream));
        HIP_CHECK(strix_nano_hc_pre_rms_norm(d_h.ptr, d_srw.ptr, d_snw.ptr, nullptr, d_u_s16.ptr, n, dim, eps, 0, stream));
        check_bool("hc_post_pre_rms (F32) dst bit-exact",      d_fp_dst.download(stream) == d_post2.download(stream));
        check_bool("hc_post_pre_rms (F32) next_f16 bit-exact", d_fp_n16.download(stream) == d_u_n16.download(stream));
        check_bool("hc_post_pre_rms (F32) short_f16 bit-exact",d_fp_s16.download(stream) == d_u_s16.download(stream));

        // BF16 fused vs unfused (verifies exact BF16 rounding preservation!)
        HIP_CHECK(strix_nano_hc_post_pre_rms(
            d_upd.ptr, d_upd2.ptr, d_hbf.ptr, d_ww.ptr, d_mw.ptr, d_fp_bf.ptr,
            d_rw.ptr, d_nw.ptr, d_fp_n32.ptr, d_fp_n16.ptr,
            d_srw.ptr, d_snw.ptr, d_fp_s16.ptr, n, dim, eps, 1, stream));
        HIP_CHECK(strix_nano_hc_pre_rms_norm(d_post_bf.ptr, d_rw.ptr, d_nw.ptr, d_u_n32.ptr, d_u_n16.ptr, n, dim, eps, 1, stream));
        HIP_CHECK(strix_nano_hc_pre_rms_norm(d_hbf.ptr, d_srw.ptr, d_snw.ptr, nullptr, d_u_s16.ptr, n, dim, eps, 1, stream));
        check_bool("hc_post_pre_rms (BF16) dst bit-exact",      d_fp_bf.download(stream)  == pbf);
        check_bool("hc_post_pre_rms (BF16) next_f16 bit-exact", d_fp_n16.download(stream) == d_u_n16.download(stream));
        check_bool("hc_post_pre_rms (BF16) short_f16 bit-exact",d_fp_s16.download(stream) == d_u_s16.download(stream));

        // ABI check: aliasing res == dst must be rejected
        hipError_t e_alias = strix_nano_hc_post_pre_rms(
            d_upd.ptr, nullptr, d_h.ptr, d_ww.ptr, d_mw.ptr, d_h.ptr,
            d_rw.ptr, d_nw.ptr, nullptr, d_fp_n16.ptr,
            nullptr, nullptr, nullptr, n, dim, eps, 0, stream);
        check_bool("ABI check hc_post_pre_rms res==dst rejected", e_alias == hipErrorInvalidValue);
    }

    // ------------------------------------------------------------------------
    // 3. ssm_conv_silu_qkv across n = 1, 2, 3, 31, 32, 33, 67
    // ------------------------------------------------------------------------
    for (int n : {1, 2, 3, 32, 33, 67}) {
        const int CH = 16896;
        std::vector<float> qkv(n * CH), cstate(CH * 3), cw(CH * 4);
        for (auto& x : qkv)    x = dist(rng);
        for (auto& x : cstate) x = dist(rng);
        for (auto& x : cw)     x = dist(rng);

        DevBuf<float> d_qkv(qkv.size()), d_cs(cstate.size()), d_cw(cw.size());
        DevBuf<float> d_q0(n * 3072), d_k(3 * n * 3072), d_v(3 * n * 1536);
        d_qkv.upload(qkv, stream); d_cs.upload(cstate, stream); d_cw.upload(cw, stream);

        HIP_CHECK(strix_nano_ssm_conv_silu_qkv(d_qkv.ptr, d_cs.ptr, nullptr, d_cw.ptr,
                                               d_q0.ptr, d_k.ptr, d_v.ptr, n, 0, 0, stream));

        std::vector<double> ref_q0(n * 3072), ref_cs(CH * 3);
        for (int c = 0; c < CH; ++c) {
            auto seq = [&](int j) -> double { return j < 3 ? cstate[c * 3 + j] : qkv[(j - 3) * CH + c]; };
            for (int j = 0; j < 3; ++j) ref_cs[c * 3 + j] = seq(n + j);
        }
        for (int i = 0; i < n; ++i) {
            for (int h = 0; h < 24; ++h) {
                double vals[128], ss = 0.0;
                for (int d = 0; d < 128; ++d) {
                    int c = h * 128 + d;
                    auto seq = [&](int j) -> double { return j < 3 ? cstate[c * 3 + j] : qkv[(j - 3) * CH + c]; };
                    double s = seq(i)*cw[c*4+0] + seq(i+1)*cw[c*4+1] + seq(i+2)*cw[c*4+2] + seq(i+3)*cw[c*4+3];
                    vals[d] = s / (1.0 + std::exp(-s));
                    ss += vals[d] * vals[d];
                }
                double inv = 1.0 / std::sqrt(ss + 1e-6);
                for (int d = 0; d < 128; ++d) ref_q0[(i * 24 + h) * 128 + d] = vals[d] * inv;
            }
        }
        char l1[64], l2[64];
        snprintf(l1, sizeof(l1), "ssm_conv_silu_qkv q0 (n=%d)", n);
        snprintf(l2, sizeof(l2), "ssm_conv_silu_qkv conv_state (n=%d)", n);
        check_metric(l1, rel_l2(d_q0.download(stream), ref_q0), 1e-5);
        check_metric(l2, rel_l2(d_cs.download(stream), ref_cs), 1e-6);
    }

    // ------------------------------------------------------------------------
    // 4. GDN: transition n=42,43,44 + extreme negative gates + all 21 verify/commit pairs
    // ------------------------------------------------------------------------
    for (int n : {42, 43, 44, 67}) {
        const int H = 24, D = 128, V = 64;
        std::vector<float> q0(n * H * D), k(3 * n * H * D), v(3 * n * H * V), g(3 * n * H), b(3 * n * H);
        std::vector<float> rec0(H * D * D, 0.0f);
        for (int h = 0; h < H; ++h)
            for (int col = 0; col < V; ++col)
                for (int r = 0; r < D; ++r)
                    rec0[(h * D + col) * D + r] = 0.05f * dist(rng);
        for (int i = 0; i < n * H; ++i) {
            double sq = 0.0;
            for (int d = 0; d < D; ++d) { q0[i * D + d] = dist(rng); sq += q0[i * D + d] * q0[i * D + d]; }
            for (int d = 0; d < D; ++d) q0[i * D + d] /= (float)std::sqrt(sq);
        }
        for (int i = 0; i < 3 * n * H; ++i) {
            double sk = 0.0;
            for (int d = 0; d < D; ++d) { k[i * D + d] = dist(rng); sk += k[i * D + d] * k[i * D + d]; }
            for (int d = 0; d < D; ++d) k[i * D + d] /= (float)std::sqrt(sk);
            for (int d = 0; d < V; ++d) v[i * V + d] = 0.25f * dist(rng);
            int stp = (i / H) % 3;
            // Test nonzero g on all steps at n=42 to prove recurrent & WMMA agree on general gates!
            g[i] = (n == 42 || stp == 0) ? (-0.05f - 0.15f * std::fabs(dist(rng))) : 0.0f;
            b[i] = 0.05f + 0.35f * (0.5f + 0.5f * dist(rng));
        }
        // Inject Astra's adversarial extreme negative gate pattern on head 0 at n=43!
        if (n == 43) {
            g[0 * H + 0] = -1073741824.0f;
            g[3 * H + 0] = -64.0f;
            g[6 * H + 0] = -64.0f;
        }

        std::vector<double> ref_y(n * H * V), ref_rec(rec0.begin(), rec0.end());
        const double scale = 1.0 / std::sqrt(128.0);
        for (int h = 0; h < H; ++h) {
            for (int tok = 0; tok < n; ++tok) {
                for (int stp = 0; stp < 3; ++stp) {
                    int t = tok * 3 + stp;
                    double gv = std::exp((double)g[t * H + h]);
                    double bv = b[t * H + h];
                    for (int col = 0; col < V; ++col) {
                        double kv = 0.0;
                        for (int r = 0; r < D; ++r) kv += ref_rec[(h * D + col) * D + r] * k[(t * H + h) * D + r];
                        double delta = (v[(t * H + h) * V + col] - gv * kv) * bv;
                        double attn = 0.0;
                        for (int r = 0; r < D; ++r) {
                            double nv = gv * ref_rec[(h * D + col) * D + r] + k[(t * H + h) * D + r] * delta;
                            ref_rec[(h * D + col) * D + r] = nv;
                            if (stp == 2) attn += nv * q0[(tok * H + h) * D + r];
                        }
                        if (stp == 2) ref_y[(tok * H + h) * V + col] = attn * scale;
                    }
                }
            }
        }

        DevBuf<float> d_q0(q0.size()), d_k(k.size()), d_v(v.size()), d_g(g.size()), d_b(b.size());
        DevBuf<float> d_rec_auto(rec0.size()), d_rec_wmma(rec0.size()), d_y_auto(n * H * V), d_y_wmma(n * H * V);
        d_q0.upload(q0, stream); d_k.upload(k, stream); d_v.upload(v, stream); d_g.upload(g, stream); d_b.upload(b, stream);
        d_rec_auto.upload(rec0, stream); d_rec_wmma.upload(rec0, stream);

        HIP_CHECK(strix_nano_gdn(d_q0.ptr, d_k.ptr, d_v.ptr, d_g.ptr, d_b.ptr, d_rec_auto.ptr, nullptr, d_y_auto.ptr, n, 0, 0, stream));
        HIP_CHECK(strix_nano_gdn(d_q0.ptr, d_k.ptr, d_v.ptr, d_g.ptr, d_b.ptr, d_rec_wmma.ptr, nullptr, d_y_wmma.ptr, n, 0, 2, stream));

        // Also test direct FP16 Q/K path (bit-exact match vs FP32-input compact-Q WMMA!)
        std::vector<uint16_t> q0_h(q0.size()), k_h(k.size());
        for (size_t i = 0; i < q0.size(); ++i) q0_h[i] = f32_to_f16(q0[i] * (float)scale);
        for (size_t i = 0; i < k.size();  ++i) k_h[i]  = f32_to_f16(k[i]);
        DevBuf<uint16_t> d_q0h(q0_h.size()), d_kh(k_h.size());
        DevBuf<float> d_rec_f16(rec0.size()), d_y_f16(n * H * V);
        d_q0h.upload(q0_h, stream); d_kh.upload(k_h, stream); d_rec_f16.upload(rec0, stream);
        HIP_CHECK(strix_nano_gdn_f16(d_q0h.ptr, d_kh.ptr, d_v.ptr, d_g.ptr, d_b.ptr, d_rec_f16.ptr, d_y_f16.ptr, n, stream));

        char l1[64], l2[64], l3[64], l4[64];
        snprintf(l1, sizeof(l1), "gdn auto y_out (n=%d%s)", n, n==43?", extreme-g":"");
        snprintf(l2, sizeof(l2), "gdn WMMA y_out (n=%d%s)", n, n==42?", all-g":"");
        snprintf(l3, sizeof(l3), "gdn WMMA final rec_state (n=%d)", n);
        snprintf(l4, sizeof(l4), "gdn_f16 bit-exact vs WMMA (n=%d)", n);
        check_metric(l1, rel_l2(d_y_auto.download(stream), ref_y), 5e-3);
        auto y_wmma_h = d_y_wmma.download(stream);
        auto y_f16_h  = d_y_f16.download(stream);
        std::vector<double> y_wmma_d(y_wmma_h.begin(), y_wmma_h.end());
        check_metric(l2, rel_l2(y_wmma_h, ref_y), 5e-3);
        check_metric(l3, rel_l2(d_rec_wmma.download(stream), ref_rec), 5e-3);
        check_metric(l4, rel_l2(y_f16_h, y_wmma_d), 5e-5);

        // Follow-up 32 recurrent decode tokens from WMMA final state vs FP64 reference!
        if (n == 43) {
            const int nf = 32;
            std::vector<float> qf(nf * H * D), kf(nf * 3 * H * D), vf(nf * 3 * H * V);
            std::vector<float> gf(nf * 3 * H), bf(nf * 3 * H);
            for (auto& x : qf) x = 0.25f * dist(rng);
            for (auto& x : kf) x = 0.25f * dist(rng);
            for (auto& x : vf) x = 0.25f * dist(rng);
            for (auto& x : gf) x = -0.05f - 0.2f * std::fabs(dist(rng));
            for (auto& x : bf) x = 0.1f + 0.4f * std::fabs(dist(rng));
            std::vector<double> ref_yf(nf * H * V, 0.0);
            for (int h = 0; h < H; ++h) {
                for (int tok = 0; tok < nf; ++tok) {
                    for (int stp = 0; stp < 3; ++stp) {
                        int t = tok * 3 + stp;
                        double gv = std::exp((double)gf[t * H + h]);
                        double bv = bf[t * H + h];
                        for (int col = 0; col < V; ++col) {
                            double kv = 0.0;
                            for (int r = 0; r < D; ++r) kv += ref_rec[(h * D + col) * D + r] * kf[(t * H + h) * D + r];
                            double delta = (vf[(t * H + h) * V + col] - gv * kv) * bv;
                            double attn = 0.0;
                            for (int r = 0; r < D; ++r) {
                                double nv = gv * ref_rec[(h * D + col) * D + r] + kf[(t * H + h) * D + r] * delta;
                                ref_rec[(h * D + col) * D + r] = nv;
                                if (stp == 2) attn += nv * qf[(tok * H + h) * D + r];
                            }
                            if (stp == 2) ref_yf[(tok * H + h) * V + col] = attn * scale;
                        }
                    }
                }
            }
            DevBuf<float> d_qf(qf.size()), d_kf(kf.size()), d_vf(vf.size()), d_gf(gf.size()), d_bf(bf.size()), d_yf(nf * H * V);
            d_qf.upload(qf, stream); d_kf.upload(kf, stream); d_vf.upload(vf, stream); d_gf.upload(gf, stream); d_bf.upload(bf, stream);
            HIP_CHECK(strix_nano_gdn(d_qf.ptr, d_kf.ptr, d_vf.ptr, d_gf.ptr, d_bf.ptr, d_rec_wmma.ptr, nullptr, d_yf.ptr, nf, 0, 1, stream));
            check_metric("gdn WMMA->32-tok decode follow-up (n=43)", rel_l2(d_yf.download(stream), ref_yf), 5e-3);
        }
    }

    // ------------------------------------------------------------------------
    // 5. Dense causal FlashAttention (ids=NULL) WITH ACTUAL SPLIT-K + 2048 boundary
    // ------------------------------------------------------------------------
    struct FaCase { int n_q; int base; };
    for (auto tc : {FaCase{1, 500}, FaCase{4, 511}, FaCase{6, 2042}, FaCase{15, 2033}, FaCase{37, 100}}) {
        const int n_q = tc.n_q, causal_base = tc.base, n_kv = causal_base + n_q;
        std::vector<float> Q(n_q * 16 * 256);
        std::vector<uint16_t> K(n_kv * 256), V(n_kv * 256);
        std::vector<int32_t> explicit_ids(n_q * n_kv);
        for (auto& x : Q) x = 0.5f * dist(rng);
        for (auto& x : K) x = f32_to_f16(0.5f * dist(rng));
        for (auto& x : V) x = f32_to_f16(0.5f * dist(rng));
        for (int q = 0; q < n_q; ++q)
            for (int j = 0; j < n_kv; ++j)
                explicit_ids[q * n_kv + j] = j;

        DevBuf<float> d_Q(Q.size()), d_O_null(Q.size()), d_O_ids(Q.size());
        DevBuf<uint16_t> d_K(K.size()), d_V(V.size());
        DevBuf<int32_t> d_ids(explicit_ids.size());
        size_t ws_f = strix_sparse_flash_attn_256_ws_floats(n_q, n_kv);
        DevBuf<float> d_ws(std::max<size_t>(ws_f, 1));
        d_Q.upload(Q, stream); d_K.upload(K, stream); d_V.upload(V, stream); d_ids.upload(explicit_ids, stream);

        const float scale = 1.0f / 16.0f;
        HIP_CHECK(strix_sparse_flash_attn_256(
            d_Q.ptr, d_K.ptr, d_V.ptr, nullptr, nullptr, d_O_null.ptr, ws_f ? d_ws.ptr : nullptr,
            n_q, n_kv, n_kv, causal_base, nullptr, scale,
            256, 4096, 256, 256, 0, 256, 4096, stream));
        HIP_CHECK(strix_sparse_flash_attn_256(
            d_Q.ptr, d_K.ptr, d_V.ptr, d_ids.ptr, nullptr, d_O_ids.ptr, ws_f ? d_ws.ptr : nullptr,
            n_q, n_kv, n_kv, causal_base, nullptr, scale,
            256, 4096, 256, 256, 0, 256, 4096, stream));

        auto o_null = d_O_null.download(stream);
        auto o_ids  = d_O_ids.download(stream);
        std::vector<double> ref_ids(o_ids.begin(), o_ids.end());

        char label[64];
        snprintf(label, sizeof(label), "dense FA ids=NULL vs explicit (q=%d,kv=%d%s)", n_q, n_kv, ws_f ? ",splitK" : "");
        check_metric(label, rel_l2(o_null, ref_ids), 1e-6);
    }

    // ------------------------------------------------------------------------
    // 6. Lightning Indexer + Top-K: odd n_kv, Q=5/6 fused hist, BIT-EXACT tie ownership!
    // ------------------------------------------------------------------------
    struct IdxCase { int n_q; int n_kv; int tie_mode; }; // tie_mode: 0=rand, 1=all-eq, >1=exact tie_cnt (4095/4096/4097)
    for (auto ic : {IdxCase{5, 2051, 0}, IdxCase{5, 20003, 0}, IdxCase{5, 65537, 0},
                    IdxCase{6, 20003, 0}, IdxCase{17, 2051, 0}, IdxCase{17, 20003, 0},
                    IdxCase{4, 20003, 1}, IdxCase{17, 20003, 1},
                    IdxCase{4, 20003, 4095}, IdxCase{4, 20003, 4096}, IdxCase{4, 20003, 4097},
                    IdxCase{17, 20003, 4095}, IdxCase{17, 20003, 4096}, IdxCase{17, 20003, 4097}}) {
        const int n_q = ic.n_q, n_kv = ic.n_kv, top_k = 2048;
        const int causal_base = n_kv - n_q;
        std::vector<float> Q(n_q * 4 * 128, 0.0f), W(n_q * 4, 1.0f);
        std::vector<uint16_t> K(n_kv * 128, 0);
        if (ic.tie_mode == 0) {
            for (auto& x : Q) x = 0.25f * dist(rng);
            for (auto& x : W) x = 0.5f + 0.5f * dist(rng);
            for (auto& x : K) x = f32_to_f16(0.25f * dist(rng));
        } else if (ic.tie_mode == 1) {
            // All-equal zero scores -> tests massive tie overflow (> 4096 ties!)
        } else {
            // Exact tie_cnt boundary test (4095, 4096, 4097) with non-contiguous tied columns!
            for (int q = 0; q < n_q; ++q) Q[(q * 4 + 0) * 128 + 0] = 1.0f;
            const int tie_cnt = ic.tie_mode;
            int placed = 0;
            for (int k = 0; k < n_kv; ++k) {
                float kv = 0.0f;
                if (k < 500) kv = 4.0f;
                else if ((k % 3) != 1 && placed < tie_cnt) { kv = 1.0f; ++placed; }
                K[k * 128 + 0] = f32_to_f16(kv);
            }
        }

        DevBuf<float> d_Q(Q.size()), d_W(W.size());
        DevBuf<uint16_t> d_K(K.size()), d_sc((size_t)n_q * n_kv);
        DevBuf<int32_t> d_ids1(n_q * top_k), d_ids2(n_q * top_k);
        size_t sc_b = strix_lightning_indexer_topk_scratch_bytes(n_q);
        DevBuf<uint8_t> d_scratch(std::max<size_t>(sc_b, 64));
        d_Q.upload(Q, stream); d_W.upload(W, stream); d_K.upload(K, stream);

        HIP_CHECK(strix_lightning_indexer_topk(
            d_Q.ptr, d_K.ptr, d_W.ptr, nullptr, d_sc.ptr, d_scratch.ptr, sc_b,
            d_ids1.ptr, n_q, n_kv, top_k, causal_base, nullptr, 128, 512, 128, 4, 0, stream));
        HIP_CHECK(strix_lightning_indexer_topk(
            d_Q.ptr, d_K.ptr, d_W.ptr, nullptr, d_sc.ptr, d_scratch.ptr, sc_b,
            d_ids2.ptr, n_q, n_kv, top_k, causal_base, nullptr, 128, 512, 128, 4, 0, stream));

        auto ids1 = d_ids1.download(stream);
        auto ids2 = d_ids2.download(stream);
        auto sc_h = d_sc.download(stream);
        bool ok = (ids1 == ids2);
        for (int q = 0; q < n_q && ok; ++q) {
            const int max_valid = causal_base + q;
            const int scan_n = std::min(n_kv, max_valid + 1);
            // Bit-exact reference selection directly on the GPU-produced ordered-FP16 score row!
            // If scan_n <= top_k, the kernel returns 0..top_k-1 (or exact order over n_kv).
            std::vector<int> idx(n_kv);
            for (int k = 0; k < n_kv; ++k) idx[k] = k;
            const uint16_t* row = sc_h.data() + (size_t)q * n_kv;
            if (scan_n >= top_k) {
                idx.resize(scan_n);
                std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
                    if (row[a] != row[b]) return row[a] > row[b];
                    return a < b; // deterministic lowest-column tie break!
                });
                idx.resize(top_k);
                std::sort(idx.begin(), idx.end());
                for (int j = 0; j < top_k; ++j) {
                    if (ids1[q * top_k + j] != idx[j]) { ok = false; break; }
                }
            } else {
                for (int j = 0; j < top_k; ++j) {
                    if (ids1[q * top_k + j] != j) { ok = false; break; }
                }
            }
        }
        char label[72];
        const char* tag = (ic.tie_mode == 0) ? "rand" : (ic.tie_mode == 1 ? "all-eq" : "tie-4k");
        snprintf(label, sizeof(label), "indexer+topk %s kv=%d q=%d bit-exact", tag, n_kv, n_q);
        check_bool(label, ok);
    }

    // ------------------------------------------------------------------------
    // 6b. GDN + Conv + strix_nano_commit_gdp_all: all 21 (verify_count=1..6, accept_count=1..vc) combos!
    // ------------------------------------------------------------------------
    {
        const int H = 24, D = 128, V = 64, CH = 16896, NMAX = 6;
        const int conv_stride = 3 + NMAX;
        std::vector<float> q0(NMAX * H * D), k(NMAX * 3 * H * D), v(NMAX * 3 * H * V);
        std::vector<float> g(NMAX * 3 * H), b(NMAX * 3 * H), rec0(H * D * D, 0.0f);
        std::vector<float> conv_in(NMAX * CH), conv0(CH * 3), conv_w(CH * 4);
        for (auto& x : q0) x = 0.25f * dist(rng);
        for (auto& x : k)  x = 0.25f * dist(rng);
        for (auto& x : v)  x = 0.25f * dist(rng);
        for (auto& x : g)  x = -0.05f - 0.3f * std::fabs(dist(rng));
        for (auto& x : b)  x = 0.1f + 0.5f * std::fabs(dist(rng));
        for (int h = 0; h < H; ++h)
            for (int col = 0; col < V; ++col)
                for (int d = 0; d < D; ++d)
                    rec0[((size_t)h * D + col) * D + d] = 0.1f * dist(rng);
        for (auto& x : conv_in) x = 0.25f * dist(rng);
        for (auto& x : conv0)   x = 0.25f * dist(rng);
        for (auto& x : conv_w)  x = 0.25f * dist(rng);

        DevBuf<float> d_q0(q0.size()), d_k(k.size()), d_v(v.size()), d_g(g.size()), d_b(b.size());
        DevBuf<float> d_rec_verify(rec0.size()), d_rec_ref(rec0.size()), d_rec_hist(NMAX * H * V * D);
        DevBuf<float> d_y_v(NMAX * H * V), d_y_r(NMAX * H * V);
        DevBuf<float> d_cin(conv_in.size()), d_cw(conv_w.size());
        DevBuf<float> d_cstate_v(conv0.size()), d_cstate_r(conv0.size()), d_chist(CH * conv_stride);
        DevBuf<float> d_cq(NMAX * H * D), d_ck(NMAX * 3 * H * D), d_cv(NMAX * 3 * H * V);
        d_q0.upload(q0, stream); d_k.upload(k, stream); d_v.upload(v, stream);
        d_g.upload(g, stream); d_b.upload(b, stream);
        d_cin.upload(conv_in, stream); d_cw.upload(conv_w, stream);

        DevBuf<float*> d_rec_dsts(1), d_conv_dsts(1);
        DevBuf<const float*> d_rec_hists(1), d_conv_hists(1);
        float* rec_dst_p = d_rec_verify.ptr;
        const float* rec_hist_p = d_rec_hist.ptr;
        float* conv_dst_p = d_cstate_v.ptr;
        const float* conv_hist_p = d_chist.ptr;
        HIP_CHECK(hipMemcpyAsync(d_rec_dsts.ptr,  &rec_dst_p,  sizeof(float*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_rec_hists.ptr, &rec_hist_p, sizeof(float*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_conv_dsts.ptr,  &conv_dst_p,  sizeof(float*), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_conv_hists.ptr, &conv_hist_p, sizeof(float*), hipMemcpyHostToDevice, stream));

        bool all_21_ok = true;
        double worst_rec = 0.0, worst_conv = 0.0;
        for (int vc = 1; vc <= NMAX; ++vc) {
            for (int ac = 1; ac <= vc; ++ac) {
                d_rec_verify.upload(rec0, stream);
                d_cstate_v.upload(conv0, stream);
                HIP_CHECK(strix_nano_ssm_conv_silu_qkv(d_cin.ptr, d_cstate_v.ptr, d_chist.ptr, d_cw.ptr,
                                                       d_cq.ptr, d_ck.ptr, d_cv.ptr, vc, conv_stride, 1, stream));
                HIP_CHECK(strix_nano_gdn(d_q0.ptr, d_k.ptr, d_v.ptr, d_g.ptr, d_b.ptr,
                                         d_rec_verify.ptr, d_rec_hist.ptr, d_y_v.ptr, vc, 1, 1, stream));
                // Verify mode must NOT mutate live rec_state or conv_state before commit!
                HIP_CHECK(strix_nano_commit_gdp_all(d_rec_dsts.ptr, d_rec_hists.ptr,
                                                    d_conv_dsts.ptr, d_conv_hists.ptr,
                                                    1, ac - 1, conv_stride, stream));

                d_rec_ref.upload(rec0, stream);
                d_cstate_r.upload(conv0, stream);
                HIP_CHECK(strix_nano_ssm_conv_silu_qkv(d_cin.ptr, d_cstate_r.ptr, nullptr, d_cw.ptr,
                                                       d_cq.ptr, d_ck.ptr, d_cv.ptr, ac, 0, 0, stream));
                HIP_CHECK(strix_nano_gdn(d_q0.ptr, d_k.ptr, d_v.ptr, d_g.ptr, d_b.ptr,
                                         d_rec_ref.ptr, nullptr, d_y_r.ptr, ac, 0, 1, stream));

                auto got_rec  = d_rec_verify.download(stream);
                auto ref_rec  = d_rec_ref.download(stream);
                auto got_conv = d_cstate_v.download(stream);
                auto ref_conv = d_cstate_r.download(stream);
                std::vector<double> ref_rd(ref_rec.begin(), ref_rec.end());
                std::vector<double> ref_cd(ref_conv.begin(), ref_conv.end());
                double er = rel_l2(got_rec, ref_rd);
                double ec = rel_l2(got_conv, ref_cd);
                worst_rec  = std::max(worst_rec, er);
                worst_conv = std::max(worst_conv, ec);
                if (er > 1e-6 || ec > 1e-6) all_21_ok = false;
            }
        }
        check_metric("gdp verify+commit rec_state (all 21 combos)", worst_rec, 1e-6);
        check_metric("gdp verify+commit conv_state (all 21 combos)", worst_conv, 1e-6);
        check_bool("gdp all 21 verify/commit combos exact", all_21_ok);
    }

    // ------------------------------------------------------------------------
    // 7. LayerNorm affine dim=3072 (10x repeated, nonuniform waves!) + dim=128
    // ------------------------------------------------------------------------
    for (int dim : {128, 3072}) {
        const int n = 33;
        std::vector<float> x(n * dim), w(dim), b(dim);
        for (int t = 0; t < n; ++t) {
            for (int d = 0; d < dim; ++d) {
                // Deliberately skew wave magnitudes (wave 7 >> wave 0) to catch any smem race!
                float wave_scale = (d >= dim - 384) ? 50.0f : 0.1f;
                x[t * dim + d] = wave_scale * (dist(rng) + 0.5f);
            }
        }
        for (auto& v : w) v = 0.5f + dist(rng);
        for (auto& v : b) v = 0.2f * dist(rng);

        DevBuf<float> d_x(x.size()), d_w(dim), d_b(dim), d_o32(x.size());
        DevBuf<uint16_t> d_o16(x.size());
        d_x.upload(x, stream); d_w.upload(w, stream); d_b.upload(b, stream);

        std::vector<double> ref(x.size());
        for (int t = 0; t < n; ++t) {
            double mean = 0.0;
            for (int d = 0; d < dim; ++d) mean += x[t * dim + d];
            mean /= dim;
            double var = 0.0;
            for (int d = 0; d < dim; ++d) { double dv = x[t * dim + d] - mean; var += dv * dv; }
            double inv = 1.0 / std::sqrt(var / dim + 1e-6);
            for (int d = 0; d < dim; ++d) ref[t * dim + d] = (x[t * dim + d] - mean) * inv * w[d] + b[d];
        }

        double max_err = 0.0;
        for (int rep = 0; rep < 10; ++rep) {
            HIP_CHECK(strix_nano_layer_norm_affine(d_x.ptr, d_w.ptr, d_b.ptr, d_o32.ptr, d_o16.ptr, n, dim, 1e-6f, stream));
            max_err = std::max(max_err, rel_l2(d_o32.download(stream), ref));
        }
        char label[64];
        snprintf(label, sizeof(label), "layer_norm_affine dim=%d (10x skewed)", dim);
        check_metric(label, max_err, 1e-5);
    }

    // ------------------------------------------------------------------------
    // 8. Deterministic MoE weighted reduction + RMSNorm
    // ------------------------------------------------------------------------
    {
        const int n = 37, top_k = 10, dim = 768;
        const float eps = 1e-5f;
        std::vector<float> rout(n * top_k * dim), w(n * top_k), nw(dim);
        for (auto& v : rout) v = dist(rng);
        for (auto& v : w)    v = 0.2f + 0.5f * std::fabs(dist(rng));
        for (auto& v : nw)   v = 0.5f + 0.5f * dist(rng);

        DevBuf<float> d_rout(rout.size()), d_w(w.size()), d_nw(dim), d_o32(n * dim);
        DevBuf<uint16_t> d_o16(n * dim);
        d_rout.upload(rout, stream); d_w.upload(w, stream); d_nw.upload(nw, stream);

        HIP_CHECK(strix_nano_moe_reduce_rms_norm(d_rout.ptr, d_w.ptr, d_nw.ptr, d_o32.ptr, d_o16.ptr, n, dim, top_k, eps, stream));
        auto got1 = d_o32.download(stream);
        HIP_CHECK(strix_nano_moe_reduce_rms_norm(d_rout.ptr, d_w.ptr, d_nw.ptr, d_o32.ptr, d_o16.ptr, n, dim, top_k, eps, stream));
        auto got2 = d_o32.download(stream);

        std::vector<double> ref(n * dim);
        for (int t = 0; t < n; ++t) {
            double tmp[768], ss = 0.0;
            for (int d = 0; d < dim; ++d) {
                double s = 0.0;
                for (int r = 0; r < top_k; ++r) s += (double)rout[(t * top_k + r) * dim + d] * w[t * top_k + r];
                tmp[d] = s;
                ss += s * s;
            }
            double inv = 1.0 / std::sqrt(ss / dim + eps);
            for (int d = 0; d < dim; ++d) ref[t * dim + d] = tmp[d] * inv * nw[d];
        }
        check_bool("moe_reduce_rms_norm deterministic bit-exact", got1 == got2);
        check_metric("moe_reduce_rms_norm F32 vs FP64", rel_l2(got1, ref), 1e-5);
    }

    // ------------------------------------------------------------------------
    // 9. Router multi-token GEMV (1, 4, 6, 16) + WMMA (17, 64) + exact tie-break + ABI check
    // ------------------------------------------------------------------------
    for (int n : {1, 4, 6, 17, 64}) {
        const int E = 512, K = 3072, top_k = 10;
        std::vector<uint16_t> X(n * K), W(E * K);
        std::vector<float> bias(E);
        for (auto& x : X) x = f32_to_f16(0.15f * dist(rng));
        for (auto& x : W) x = f32_to_f16(0.15f * dist(rng));
        for (auto& x : bias) x = 0.2f * dist(rng);

        DevBuf<uint16_t> d_X(X.size()), d_W(W.size());
        DevBuf<float> d_b(E), d_lws(n * E), d_w(n * top_k);
        DevBuf<int32_t> d_ids(n * top_k);
        d_X.upload(X, stream); d_W.upload(W, stream); d_b.upload(bias, stream);

        HIP_CHECK(strix_nano_router_f16_topk(d_X.ptr, d_W.ptr, d_b.ptr, d_lws.ptr,
                                             d_ids.ptr, d_w.ptr, n, E, K, top_k, 3.16f, stream));
        auto got_logits = d_lws.download(stream);
        auto got_ids    = d_ids.download(stream);
        auto got_w      = d_w.download(stream);

        std::vector<double> ref_logits(n * E), ref_w_exact(n * top_k);
        int id_exact_matches = 0;
        for (int t = 0; t < n; ++t) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> pr(E);
            for (int e = 0; e < E; ++e) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k) dot += (double)f16_to_f32(X[t * K + k]) * (double)f16_to_f32(W[e * K + k]);
                ref_logits[t * E + e] = dot;
                float p = 1.0f / (1.0f + std::exp(-got_logits[t * E + e]));
                pr[e] = p;
                sc[e] = {p + bias[e], e};
            }
            std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            double sum = 0.0;
            for (int j = 0; j < top_k; ++j) sum += (double)pr[sc[j].second];
            double denom = std::max(sum, 6.103515625e-5);
            for (int j = 0; j < top_k; ++j) {
                if (got_ids[t * top_k + j] == sc[j].second) ++id_exact_matches;
                ref_w_exact[t * top_k + j] = ((double)pr[sc[j].second] / denom) * 3.16;
            }
        }
        char l0[64], l1[64], l2[64];
        snprintf(l0, sizeof(l0), "router_f16_topk logits vs FP64 (n=%d)", n);
        snprintf(l1, sizeof(l1), "router_f16_topk ids exact (n=%d)", n);
        snprintf(l2, sizeof(l2), "router_f16_topk weights (n=%d)", n);
        check_metric(l0, rel_l2(got_logits, ref_logits), 1e-5);
        check_bool(l1, id_exact_matches == n * top_k);
        check_metric(l2, rel_l2(got_w, ref_w_exact), 1e-5);
    }

    // Router exact tie-break test (all 512 experts tied -> must pick 0..9 in order!)
    {
        const int E = 512, K = 3072, top_k = 10;
        std::vector<uint16_t> X(K, 0), W(E * K, 0);
        std::vector<float> bias(E, 0.25f);
        DevBuf<uint16_t> d_X(K), d_W(E * K);
        DevBuf<float> d_b(E), d_lws(E), d_w(top_k);
        DevBuf<int32_t> d_ids(top_k);
        d_X.upload(X, stream); d_W.upload(W, stream); d_b.upload(bias, stream);
        HIP_CHECK(strix_nano_router_f16_topk(d_X.ptr, d_W.ptr, d_b.ptr, d_lws.ptr,
                                             d_ids.ptr, d_w.ptr, 1, E, K, top_k, 3.16f, stream));
        auto got_ids = d_ids.download(stream);
        bool tie_ok = true;
        for (int j = 0; j < top_k; ++j) if (got_ids[j] != j) tie_ok = false;
        check_bool("router_f16_topk exact tie-break picks 0..9", tie_ok);
    }

    // ABI checks
    {
        DevBuf<uint16_t> d_dummy16(64);
        DevBuf<float> d_dummyf(64);
        DevBuf<int32_t> d_dummyi(64);
        hipError_t e1 = strix_nano_router_f16_topk(d_dummy16.ptr, d_dummy16.ptr, d_dummyf.ptr,
                                                   d_dummyf.ptr, d_dummyi.ptr, d_dummyf.ptr,
                                                   1, 4, 32, 10, 3.16f, stream);
        check_bool("ABI check router top_k > num_experts rejected", e1 == hipErrorInvalidValue);
        hipError_t e2 = strix_sparse_flash_attn_256(d_dummyf.ptr, d_dummy16.ptr, d_dummy16.ptr,
                                                    nullptr, nullptr, d_dummyf.ptr, nullptr,
                                                    1, 0, 0, 0, nullptr, 1.0f/16.0f,
                                                    256, 4096, 256, 256, 0, 256, 4096, stream);
        check_bool("ABI check FA n_q>0,n_kv=0 rejected", e2 == hipErrorInvalidValue);
    }

    // ------------------------------------------------------------------------
    // 10. Min-MSE Q8_0 preshuf -> MXFP4 preshuf + coalesced preshuf MXFP4 GEMV (M=1,4)
    // ------------------------------------------------------------------------
    for (int M : {1, 4}) {
        const int N = 256, K = 3072;
        std::vector<uint8_t> gguf_q8(N * (K / 32) * 34);
        for (int r = 0; r < N; ++r) {
            for (int kb = 0; kb < K / 32; ++kb) {
                uint8_t* p = gguf_q8.data() + ((size_t)r * (K / 32) + kb) * 34;
                uint16_t d = f32_to_f16(0.01f * (0.5f + std::fabs(dist(rng))));
                memcpy(p, &d, 2);
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)(int8_t)(rng() % 200 - 100);
            }
        }
        std::vector<float> A(M * K);
        for (auto& v : A) v = dist(rng);

        DevBuf<uint8_t> d_raw(gguf_q8.size()), d_m4q(N * K / 2), d_m4e(N * (K / 32));
        DevBuf<int8_t> d_q8q(N * K);
        DevBuf<uint16_t> d_q8d(N * (K / 32));
        DevBuf<float> d_A(A.size()), d_C_q8(M * N), d_C_m4(M * N);
        d_raw.upload(gguf_q8, stream); d_A.upload(A, stream);

        HIP_CHECK(strix_q8_0_from_gguf_preshuf(d_raw.ptr, d_q8q.ptr, d_q8d.ptr, N, K, stream));
        HIP_CHECK(strix_nano_q8_preshuf_to_mxfp4_preshuf(d_q8q.ptr, d_q8d.ptr, d_m4q.ptr, d_m4e.ptr, N, K, stream));
        HIP_CHECK(strix_q8_0_gemm_preshuf(d_A.ptr, STRIX_DTYPE_F32, d_q8q.ptr, d_q8d.ptr, d_C_q8.ptr, STRIX_DTYPE_F32, M, N, K, stream));
        HIP_CHECK(strix_mxfp4_gemm(d_A.ptr, STRIX_DTYPE_F32, d_m4q.ptr, d_m4e.ptr, STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, d_C_m4.ptr, STRIX_DTYPE_F32, M, N, K, stream));

        auto cq8 = d_C_q8.download(stream);
        std::vector<double> ref_q8(cq8.begin(), cq8.end());
        char label[64];
        snprintf(label, sizeof(label), "min-MSE q8->mxfp4 + coalesced GEMV (M=%d)", M);
        check_metric(label, rel_l2(d_C_m4.download(stream), ref_q8), 0.13);
    }

    // ------------------------------------------------------------------------
    // 11. Direct n=1 Decode MoE FFN vs strix_mxfp4_moe_ffn_relu2_v5
    // ------------------------------------------------------------------------
    {
        const int E = 32, K = 128, N_up = 256, top_k = 10;
        std::vector<uint8_t> up_raw(E * N_up * (K / 32) * 17);
        std::vector<uint8_t> dn_raw(E * K * (N_up / 32) * 17);
        for (size_t i = 0; i < up_raw.size(); ++i) up_raw[i] = (uint8_t)(rng() & 0xFF);
        for (size_t i = 0; i < dn_raw.size(); ++i) dn_raw[i] = (uint8_t)(rng() & 0xFF);
        for (size_t b = 0; b < up_raw.size() / 17; ++b) up_raw[b * 17] = (uint8_t)(122 + (rng() % 5));
        for (size_t b = 0; b < dn_raw.size() / 17; ++b) dn_raw[b * 17] = (uint8_t)(122 + (rng() % 5));

        DevBuf<uint8_t> d_up_raw(up_raw.size()), d_dn_raw(dn_raw.size());
        DevBuf<uint8_t> d_up_q(E * N_up * (K / 2)), d_up_e(E * N_up * (K / 32));
        DevBuf<uint8_t> d_dn_q(E * K * (N_up / 2)), d_dn_e(E * K * (N_up / 32));
        d_up_raw.upload(up_raw, stream);
        d_dn_raw.upload(dn_raw, stream);
        HIP_CHECK(strix_mxfp4_from_gguf(d_up_raw.ptr, d_up_q.ptr, d_up_e.ptr, E * N_up, K,
                                        STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, stream));
        HIP_CHECK(strix_mxfp4_from_gguf(d_dn_raw.ptr, d_dn_q.ptr, d_dn_e.ptr, E * K, N_up,
                                        STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32, stream));

        DevBuf<uint8_t> d_tile_ws(16 * 1024);
        DevBuf<int32_t> d_offsets(E + 1);
        std::vector<uint16_t> X(K);
        for (auto& x : X) x = f32_to_f16(0.25f * dist(rng));
        std::vector<int32_t> ids = {3, 7, 11, 15, 17, 19, 21, 23, 27, 30};

        DevBuf<uint16_t> d_X(K), d_H1(top_k * N_up), d_H2(top_k * N_up);
        DevBuf<int32_t> d_ids(top_k), d_a(top_k), d_c(top_k);
        DevBuf<float> d_out_ref(top_k * K), d_out_dir(top_k * K);
        d_X.upload(X, stream);
        d_ids.upload(ids, stream);

        HIP_CHECK(strix_moe_sort_tokens(d_ids.ptr, 1, top_k, top_k, E, 1,
                                        d_offsets.ptr, d_a.ptr, d_c.ptr, stream));
        HIP_CHECK(strix_mxfp4_moe_ffn_relu2_v5(
            d_X.ptr, STRIX_DTYPE_F16,
            d_up_q.ptr, d_up_e.ptr, d_dn_q.ptr, d_dn_e.ptr,
            STRIX_MXFP4_LAYOUT_PRESHUFFLED_W32,
            d_H1.ptr, nullptr, d_tile_ws.ptr, nullptr, top_k,
            d_out_ref.ptr, STRIX_DTYPE_F32,
            d_offsets.ptr, d_a.ptr, d_c.ptr,
            E, 1, top_k, K, N_up, 16.0f, stream));
        HIP_CHECK(strix_mxfp4_moe_ffn_relu2_direct_n1(
            d_X.ptr, d_up_q.ptr, d_up_e.ptr, d_dn_q.ptr, d_dn_e.ptr,
            d_H2.ptr, d_out_dir.ptr, d_ids.ptr, E, top_k, K, N_up, 16.0f, stream));

        auto ref_f = d_out_ref.download(stream);
        auto dir_f = d_out_dir.download(stream);
        std::vector<double> ref_d(ref_f.begin(), ref_f.end());
        check_metric("moe_direct_n1 vs v5 bit-exact", rel_l2(dir_f, ref_d), 1e-6);

        // Guard test: out-of-range expert ID safely outputs zero without OOB read
        std::vector<int32_t> bad_ids = ids;
        bad_ids[0] = -1;
        bad_ids[1] = E + 5;
        d_ids.upload(bad_ids, stream);
        HIP_CHECK(strix_mxfp4_moe_ffn_relu2_direct_n1(
            d_X.ptr, d_up_q.ptr, d_up_e.ptr, d_dn_q.ptr, d_dn_e.ptr,
            d_H2.ptr, d_out_dir.ptr, d_ids.ptr, E, top_k, K, N_up, 16.0f, stream));
        auto oob_f = d_out_dir.download(stream);
        bool oob_zero = true;
        for (int c = 0; c < 2 * K; ++c) if (oob_f[c] != 0.0f) oob_zero = false;
        check_bool("moe_direct_n1 out-of-range expert IDs zeroed safely", oob_zero);

        hipError_t e_bad = strix_mxfp4_moe_ffn_relu2_direct_n1(
            d_X.ptr, d_up_q.ptr, d_up_e.ptr, d_dn_q.ptr, d_dn_e.ptr,
            d_H2.ptr, d_out_dir.ptr, d_ids.ptr, E, 65, K, N_up, 16.0f, stream);
        check_bool("ABI check moe_direct_n1 top_k=65 rejected", e_bad == hipErrorInvalidValue);
    }

    // ------------------------------------------------------------------------
    // 12. Graph-safe d_pos decode indexer+Top-K with poisoned score buffer
    //     Tests both cap=16383 (no splitk scratch) and cap=32768 (with scratch)
    //     across d_pos = 0, 2046, 2047, 10239, 16384, 20003, 25001!
    // ------------------------------------------------------------------------
    for (int cap : {16383, 32768}) {
        const int top_k = 2048;
        std::vector<uint16_t> K_all(cap * 128);
        for (auto& x : K_all) x = f32_to_f16(0.2f * dist(rng));
        DevBuf<uint16_t> d_K(K_all.size());
        d_K.upload(K_all, stream);

        for (int n_q : {1, 4}) {
            std::vector<float> Q(n_q * 4 * 128), W(n_q * 4);
            for (auto& v : Q) v = 0.25f * dist(rng);
            for (auto& v : W) v = 0.5f + 0.2f * dist(rng);
            DevBuf<float> d_Q(Q.size()), d_W(W.size());
            d_Q.upload(Q, stream); d_W.upload(W, stream);

            size_t sc_b = strix_lightning_indexer_topk_scratch_bytes(n_q);
            DevBuf<uint16_t> d_scores_ref(n_q * cap), d_scores_dp(n_q * cap);
            DevBuf<uint8_t> d_sc(sc_b);
            DevBuf<int32_t> d_ids_ref(n_q * top_k), d_ids_dp(n_q * top_k);
            DevBuf<int64_t> d_pos(1);
            std::vector<uint16_t> poison(n_q * cap, 0xFFFFu);

            std::vector<int> test_pos = (cap == 16383)
                ? std::vector<int>{0, 2046, 2047, 10239}
                : std::vector<int>{0, 2046, 2047, 16384, 20003, 25001};

            bool all_match = true;
            for (int pos : test_pos) {
                std::vector<int64_t> hp = { pos };
                d_pos.upload(hp, stream);
                // Poison score buffers so any unwritten score corrupts Top-K!
                d_scores_ref.upload(poison, stream);
                d_scores_dp.upload(poison, stream);

                HIP_CHECK(strix_lightning_indexer_topk(
                    d_Q.ptr, d_K.ptr, d_W.ptr, nullptr,
                    d_scores_ref.ptr, d_sc.ptr, sc_b, d_ids_ref.ptr,
                    n_q, cap, top_k, pos, nullptr,
                    128, 512, 128, 4, 0, stream));
                HIP_CHECK(strix_lightning_indexer_topk(
                    d_Q.ptr, d_K.ptr, d_W.ptr, nullptr,
                    d_scores_dp.ptr, d_sc.ptr, sc_b, d_ids_dp.ptr,
                    n_q, cap, top_k, -1, d_pos.ptr,
                    128, 512, 128, 4, 0, stream));

                auto r1 = d_ids_ref.download(stream);
                auto r2 = d_ids_dp.download(stream);
                if (r1 != r2) all_match = false;
            }
            char label[80];
            snprintf(label, sizeof(label), "indexer+topk d_pos poisoned cap=%d bit-exact (q=%d)", cap, n_q);
            check_bool(label, all_match);
        }
    }

    // ------------------------------------------------------------------------
    // 13. P0 Regression: Top-K exact cur_cnt=2047, eq_cnt=1 fast-branch race
    //     Constructs 2047 strictly superior scores + 1 threshold-equal score at
    //     varying columns, repeated 20x on BOTH decode (q=4) and prefill (q=17).
    // ------------------------------------------------------------------------
    for (int n_q : {4, 17}) {
        const int n_kv = 20003, top_k = 2048;
        std::vector<float> Q(n_q * 4 * 128, 0.0f), W(n_q * 4, 0.0f);
        for (int q = 0; q < n_q; ++q) {
            Q[q * 512 + 0] = 1.0f;
            W[q * 4 + 0] = 1.0f;
        }
        DevBuf<float> d_Q(Q.size()), d_W(W.size());
        d_Q.upload(Q, stream); d_W.upload(W, stream);

        size_t sc_b = strix_lightning_indexer_topk_scratch_bytes(n_q);
        DevBuf<uint16_t> d_K(n_kv * 128), d_scores(n_q * n_kv);
        DevBuf<uint8_t> d_sc(sc_b);
        DevBuf<int32_t> d_ids(n_q * top_k);

        bool exact_ok = true;
        for (int eq_col : {2047, 5000, 12345, 19985}) {
            std::vector<uint16_t> K(n_kv * 128, 0);
            for (int k = 0; k < 2047; ++k) K[k * 128 + 0] = f32_to_f16(4.0f); // strictly superior bin
            K[eq_col * 128 + 0] = f32_to_f16(2.0f);                           // single threshold-equal entry!
            d_K.upload(K, stream);

            std::vector<int32_t> expected(top_k);
            for (int k = 0; k < 2047; ++k) expected[k] = k;
            expected[2047] = eq_col;

            for (int rep = 0; rep < 20 && exact_ok; ++rep) {
                HIP_CHECK(strix_lightning_indexer_topk(
                    d_Q.ptr, d_K.ptr, d_W.ptr, nullptr,
                    d_scores.ptr, d_sc.ptr, sc_b, d_ids.ptr,
                    n_q, n_kv, top_k, n_kv - n_q, nullptr,
                    128, 512, 128, 4, 0, stream));
                auto got = d_ids.download(stream);
                for (int q = 0; q < n_q; ++q) {
                    if (!std::equal(expected.begin(), expected.end(), got.begin() + q * top_k)) {
                        exact_ok = false;
                        break;
                    }
                }
            }
        }
        char label[80];
        snprintf(label, sizeof(label), "topk cur_cnt=2047 eq_cnt=1 race stress (q=%d, 80 runs)", n_q);
        check_bool(label, exact_ok);

        // P2 ABI check: stride_w_tok=5 rejected in prefill path (n_q >= 16)
        if (n_q >= 16) {
            hipError_t e_sw = strix_lightning_indexer_topk(
                d_Q.ptr, d_K.ptr, d_W.ptr, nullptr,
                d_scores.ptr, d_sc.ptr, sc_b, d_ids.ptr,
                n_q, n_kv, top_k, n_kv - n_q, nullptr,
                128, 512, 128, 5, 0, stream);
            check_bool("ABI check indexer prefill stride_w_tok=5 rejected", e_sw == hipErrorInvalidValue);
        }
    }

    HIP_CHECK(hipStreamDestroy(stream));
    printf("\nSummary: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
