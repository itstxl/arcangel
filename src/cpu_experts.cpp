#include "cpu_experts.h"

#include "quant.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

namespace {

float g_ue4m3[256];  // UE4M3 scale byte -> float (halved, as q::ue4m3)
struct Init {
    Init() {
        for (int i = 0; i < 256; ++i) g_ue4m3[i] = q::ue4m3((uint8_t) i);
    }
} g_init [[maybe_unused]];

inline float h2f(const uint8_t * p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return (float) sycl::bit_cast<sycl::half>(h);
}

// x (n values) -> int8 in blocks of 32 with one scale each
void quantize(const float * x, int n, int8_t * q, float * d) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[32 * b + j]));
        const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
        d[b] = s;
        for (int j = 0; j < 32; ++j) q[32 * b + j] = (int8_t) std::lrint(x[32 * b + j] * is);
    }
}

// ---- scalar reference dots (row of the repacked layout . int8 x)

float dot_nvfp4_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 64; ++b) {
        const uint8_t * qs = v + 32 * b;
        for (int s = 0; s < 4; ++s) {
            int32_t isum = 0;
            const int8_t * x = xq + 64 * b + 16 * s;
            for (int j = 0; j < 8; ++j) {
                isum += tables::kvalues_fp4[qs[8 * s + j] & 15] * x[j];
                isum += tables::kvalues_fp4[qs[8 * s + j] >> 4] * x[8 + j];
            }
            acc += (float) isum * g_ue4m3[a[4 * b + s]] * xd[(64 * b + 16 * s) / 32];
        }
    }
    return acc;
}

float dot_q8_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const int8_t * v = (const int8_t *) (w.p + row * w.row_bytes);
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 32; ++b) {
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += v[32 * b + j] * xq[32 * b + j];
        acc += (float) isum * h2f(a + 2 * b) * xd[b];
    }
    return acc;
}

float dot_q4_kr_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        const uint8_t * qs = v + 128 * b;
        for (int c = 0; c < 8; ++c) {
            const int g = c / 2, hi = c & 1;
            const int ib = 8 * b + c;
            const uint8_t * ql = qs + 32 * g;
            const uint8_t sc = a[16 * b + 2 * c], m = a[16 * b + 2 * c + 1];
            const int8_t * x = xq + 32 * ib;
            int32_t wdot = 0, xsum = 0;
            for (int l = 0; l < 32; ++l) {
                const int w4 = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
                wdot += w4 * x[l];
                xsum += x[l];
            }
            acc += (d * sc * (float) wdot - dmin * m * (float) xsum) * xd[ib];
        }
    }
    return acc;
}

float dot_q5_0r_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    float acc = 0.0f;
    for (int ib = 0; ib < cols / 32; ++ib) {
        const uint8_t * vb = v + 16 * ib;
        uint32_t qh_bits;
        std::memcpy(&qh_bits, a + 4 * ib, 4);
        const int8_t * x = xq + 32 * ib;
        int32_t wdot = 0, xsum = 0;
        for (int j = 0; j < 16; ++j) {
            const int w0 = (vb[j] & 0xF) + (((qh_bits >> j) & 1u) ? 16 : 0);
            const int w1 = (vb[j] >> 4) + (((qh_bits >> (16 + j)) & 1u) ? 16 : 0);
            wdot += w0 * x[j] + w1 * x[16 + j];
            xsum += x[j] + x[16 + j];
        }
        acc += (float) (wdot - 16 * xsum) * h2f(a2 + 2 * ib) * xd[ib];
    }
    return acc;
}

float dot_q5_kr_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            const uint8_t * vb = v + 16 * ib;
            uint32_t qh_bits;
            std::memcpy(&qh_bits, a + 8 * ib, 4);
            const uint8_t sc = a[8 * ib + 4], m = a[8 * ib + 5];
            const int8_t * x = xq + 32 * ib;
            int32_t wdot = 0, xsum = 0;
            for (int j = 0; j < 16; ++j) {
                const int w0 = (vb[j] & 0xF) + (((qh_bits >> j) & 1u) ? 16 : 0);
                const int w1 = (vb[j] >> 4) + (((qh_bits >> (16 + j)) & 1u) ? 16 : 0);
                wdot += w0 * x[j] + w1 * x[16 + j];
                xsum += x[j] + x[16 + j];
            }
            acc += (d * sc * (float) wdot - dmin * m * (float) xsum) * xd[ib];
        }
    }
    return acc;
}

float dot_q5_k_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    float acc = 0.0f;
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t * blk = v + 176 * b;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        const uint8_t * sc_ptr = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * qs = blk + 48;
        for (int chunk = 0; chunk < 8; ++chunk) {
            const int g = chunk / 2, hi = chunk & 1;
            uint8_t sc, m;
            q::scale_min_k4(chunk, sc_ptr, sc, m);
            const uint8_t * ql = qs + 32 * g;
            const uint8_t u = (uint8_t) ((hi ? 2 : 1) << (2 * g));
            const int8_t * x = xq + 256 * b + 32 * chunk;
            int32_t wdot = 0, xsum = 0;
            for (int l = 0; l < 32; ++l) {
                const int w5 = (hi ? (ql[l] >> 4) : (ql[l] & 0xF)) + ((qh[l] & u) ? 16 : 0);
                wdot += w5 * x[l];
                xsum += x[l];
            }
            acc += (d * sc * (float) wdot - dmin * m * (float) xsum) * xd[8 * b + chunk];
        }
    }
    return acc;
}

// ---- AVX2

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// ---- multi-vector dots: one weight row against m <= 8 int8 vectors (xs[j], xds[j]); the row is decoded once

void mdot_nvfp4_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_nvfp4_scalar(w, row, cols, xs[j], xds[j]);
}
void mdot_q8_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q8_scalar(w, row, cols, xs[j], xds[j]);
}
void mdot_q4_kr_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q4_kr_scalar(w, row, cols, xs[j], xds[j]);
}
void mdot_q5_0r_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q5_0r_scalar(w, row, cols, xs[j], xds[j]);
}
void mdot_q5_kr_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q5_kr_scalar(w, row, cols, xs[j], xds[j]);
}
void mdot_q5_k_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q5_k_scalar(w, row, cols, xs[j], xds[j]);
}
// ---- the 2-bit and 1-bit formats of UD-Q2_K_XL's experts (Q2_0R, IQ2_SR, IQ2_XXSR, IQ2_XSR, IQ1_SR): each 32-value
// chunk c of a row decoded to int8 values and a scale for its first and second 16 values (sa, sb). Ported from the GPU
// decoders (kernels.h, lane_dot); the values are small integers in every format (IQ2 grids: 8, 25, 43; Q2_0: -1..2;
// IQ1_S: 8 x grid +- 1, the +-1/8 delta folded in with the scale / 8). The dec_* functions below (byte by byte) are the
// scalar path; the AVX2 path (V* further down) decodes the same values in registers.
using DecFn = void (*)(const W &, size_t, int, int8_t *, float &, float &);

inline uint32_t word_at(const uint8_t * p, int i) {
    uint32_t v;
    std::memcpy(&v, p + 4 * i, 4);
    return v;
}

void dec_q2_0(const W & w, size_t row, int c, int8_t * o, float & sa, float & sb) {
    const uint8_t * v = w.p + row * w.row_bytes + 16 * (c / 2);  // a 64-value block: 4 words of 16 x 2 bits
    const int h = c % 2;
    for (int k = 0; k < 2; ++k) {
        const uint32_t wd = word_at(v, 2 * h + k);
        for (int j = 0; j < 16; ++j) o[16 * k + j] = (int8_t) ((int) ((wd >> (2 * j)) & 3) - 1);
    }
    sa = sb = q::f16(w.aux + row * w.aux_row_bytes + 2 * (c / 2));
}

inline void grid8(int8_t * o, uint64_t grid, uint32_t signs) {
    for (int j = 0; j < 8; ++j) {
        const int8_t b = (int8_t) q::byte_of(grid, j);
        o[j] = signs & (1u << j) ? (int8_t) -b : b;
    }
}

void dec_iq2_s(const W & w, size_t row, int c, int8_t * o, float & sa, float & sb) {
    const uint8_t * v = w.p + row * w.row_bytes + 16 * (c / 2);
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const int h = c % 2;
    const uint32_t idx = word_at(v, 2 * h), sg = word_at(v, 2 * h + 1), qh = a[2 * c], sc = a[2 * c + 1];
    for (int l = 0; l < 4; ++l)
        grid8(o + 8 * l, tables::iq2s_grid[((idx >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)], (sg >> (8 * l)) & 0xFF);
    const float d = q::f16(w.aux2 + row * w.aux2_row_bytes + (c / 8) * 2);
    sa = d * (0.5f + (float) (sc & 0xf)) * 0.25f;
    sb = d * (0.5f + (float) (sc >> 4)) * 0.25f;
}

void dec_iq2_xxs(const W & w, size_t row, int c, int8_t * o, float & sa, float & sb) {
    const uint8_t * v = w.p + row * w.row_bytes + 16 * (c / 2);
    const int h = c % 2;
    const uint32_t a0 = word_at(v, 2 * h), a1 = word_at(v, 2 * h + 1);
    for (int l = 0; l < 4; ++l) grid8(o + 8 * l, tables::iq2xxs_grid[(a0 >> (8 * l)) & 0xFF], q::ksign8((a1 >> (7 * l)) & 127));
    sa = sb = q::f16(w.aux + row * w.aux_row_bytes + (c / 8) * 2) * (0.5f + (float) (a1 >> 28)) * 0.25f;
}

void dec_iq2_xs(const W & w, size_t row, int c, int8_t * o, float & sa, float & sb) {
    const uint8_t * v = w.p + row * w.row_bytes + 16 * (c / 2);
    const int h = c % 2;
    for (int l = 0; l < 4; ++l) {
        const uint32_t u = (word_at(v, 2 * h + l / 2) >> (16 * (l % 2))) & 0xFFFF;
        grid8(o + 8 * l, tables::iq2xs_grid[u & 511], q::ksign8(u >> 9));
    }
    const uint32_t sc = w.aux[row * w.aux_row_bytes + c];
    const float d = q::f16(w.aux2 + row * w.aux2_row_bytes + (c / 8) * 2);
    sa = d * (0.5f + (float) (sc & 0xf)) * 0.25f;
    sb = d * (0.5f + (float) (sc >> 4)) * 0.25f;
}

void dec_iq1_s(const W & w, size_t row, int c, int8_t * o, float & sa, float & sb) {
    const uint8_t * v = w.p + row * w.row_bytes + 16 * (c / 4);  // 128 values: one word of 4 grid bytes per chunk
    const uint32_t wd = word_at(v, c % 4), qh = q::rd16(w.aux + row * w.aux_row_bytes + 2 * c);
    const int8_t dl = qh & 0x8000 ? -1 : 1;  // the delta, +-1/8 of a grid step: x 8 below
    for (int l = 0; l < 4; ++l) {
        const uint64_t grid = tables::iq1s_grid[((wd >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)];
        for (int j = 0; j < 8; ++j) o[8 * l + j] = (int8_t) (8 * (int8_t) q::byte_of(grid, j) + dl);
    }
    sa = sb = q::f16(w.aux2 + row * w.aux2_row_bytes + (c / 8) * 2) * (float) (2 * ((qh >> 12) & 7) + 1) * 0.125f;
}

template <DecFn F> float dot_dec_scalar(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    alignas(32) int8_t v[32];
    float acc = 0.0f;
    for (int c = 0; c < cols / 32; ++c) {
        float sa, sb;
        F(w, row, c, v, sa, sb);
        int32_t ia = 0, ib = 0;
        for (int j = 0; j < 16; ++j) ia += v[j] * xq[32 * c + j], ib += v[16 + j] * xq[32 * c + 16 + j];
        acc += ((float) ia * sa + (float) ib * sb) * xd[c];
    }
    return acc;
}

template <DecFn F> void mdot_dec_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_dec_scalar<F>(w, row, cols, xs[j], xds[j]);
}

// AVX2: a chunk decoded in registers, as unsigned magnitudes (wu) and a sign vector (sm: the sign of each value, 0 for
// a zero value); the signs are applied to the activations (_mm256_sign_epi8) and maddubs multiplies the magnitudes
// (at most 43 in the IQ2 grids, 9 in IQ1_S, 2 in Q2_0: 2 x 43 x 127 < 32767, no saturation) by the signed activations.
// The codebook words of a chunk are gathered with scalar loads into an aligned array and loaded as one vector (AVX2
// gathers are slower than that on Zen 2). sc: the scale of each int32 lane of the madd result (lanes 0-3: the first
// 16 values, 4-7: the second).

// bit i of sg -> -1 in byte i if set, +1 if clear (for _mm256_sign_epi8)
__attribute__((target("avx2,fma"))) inline __m256i signmask32(uint32_t sg) {
    const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
    const __m256i bm = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) sg), sh), bm);
    return _mm256_or_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(1));
}

__attribute__((target("avx2,fma"))) inline __m256 scale2(float sa, float sb) { return _mm256_set_m128(_mm_set1_ps(sb), _mm_set1_ps(sa)); }

__attribute__((target("avx2,fma"))) inline __m256i grid4(uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3) {
    alignas(32) uint64_t g[4] = {g0, g1, g2, g3};
    return _mm256_load_si256((const __m256i *) g);
}

struct VQ2_0 {  // 2-bit values q - 1 (-1..2), a scale per 64
    const uint8_t * v;
    const uint8_t * a;
    VQ2_0(const W & w, size_t row) : v(w.p + row * w.row_bytes), a(w.aux + row * w.aux_row_bytes) {}
    __attribute__((target("avx2,fma"))) inline void chunk(int c, __m256i & wu, __m256i & sm, __m256 & sc) const {
        // the chunk's 32 x 2 bits (value j at bit 2j): sk = byte b holds value 4b + k, interleaved back to value order
        const __m128i raw = _mm_loadl_epi64((const __m128i *) (v + 8 * c));
        const __m128i m3 = _mm_set1_epi8(3);
        const __m128i s0 = _mm_and_si128(raw, m3), s1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
        const __m128i s2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3), s3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
        const __m128i p01 = _mm_unpacklo_epi8(s0, s1), p23 = _mm_unpacklo_epi8(s2, s3);
        const __m256i q = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23), _mm_unpacklo_epi16(p01, p23));
        sm = _mm256_sub_epi8(q, _mm256_set1_epi8(1));
        wu = _mm256_abs_epi8(sm);
        sc = _mm256_set1_ps(q::f16(a + 2 * (c / 2)));
    }
};

struct VIQ2_S {  // grid index bytes, a word of sign bits, qh + two 4-bit scales a chunk, d a 256
    const uint8_t * v;
    const uint8_t * a;
    const uint8_t * a2;
    float d = 0.0f;
    VIQ2_S(const W & w, size_t row) : v(w.p + row * w.row_bytes), a(w.aux + row * w.aux_row_bytes), a2(w.aux2 + row * w.aux2_row_bytes) {}
    __attribute__((target("avx2,fma"))) inline void chunk(int c, __m256i & wu, __m256i & sm, __m256 & sc) {
        if ((c & 7) == 0) d = q::f16(a2 + (c / 8) * 2) * 0.25f;
        const uint8_t * ix = v + 8 * c;
        const uint32_t qh = a[2 * c], s = a[2 * c + 1];
        wu = grid4(tables::iq2s_grid[ix[0] | ((qh << 8) & 0x300)], tables::iq2s_grid[ix[1] | ((qh << 6) & 0x300)],
                   tables::iq2s_grid[ix[2] | ((qh << 4) & 0x300)], tables::iq2s_grid[ix[3] | ((qh << 2) & 0x300)]);
        sm = signmask32(word_at(ix, 1));
        sc = scale2(d * (0.5f + (float) (s & 0xf)), d * (0.5f + (float) (s >> 4)));
    }
};

struct VIQ2_XXS {  // grid index bytes, a word of 4 x 7 sign bits + a 4-bit scale a chunk, d a 256
    const uint8_t * v;
    const uint8_t * a;
    float d = 0.0f;
    VIQ2_XXS(const W & w, size_t row) : v(w.p + row * w.row_bytes), a(w.aux + row * w.aux_row_bytes) {}
    __attribute__((target("avx2,fma"))) inline void chunk(int c, __m256i & wu, __m256i & sm, __m256 & sc) {
        if ((c & 7) == 0) d = q::f16(a + (c / 8) * 2) * 0.25f;
        const uint8_t * ix = v + 8 * c;
        const uint32_t a1 = word_at(ix, 1);
        const uint8_t * ks = tables::ksigns_iq2xs;
        wu = grid4(tables::iq2xxs_grid[ix[0]], tables::iq2xxs_grid[ix[1]], tables::iq2xxs_grid[ix[2]], tables::iq2xxs_grid[ix[3]]);
        sm = signmask32(ks[a1 & 127] | (uint32_t) ks[(a1 >> 7) & 127] << 8 | (uint32_t) ks[(a1 >> 14) & 127] << 16 |
                        (uint32_t) ks[(a1 >> 21) & 127] << 24);
        sc = _mm256_set1_ps(d * (0.5f + (float) (a1 >> 28)));
    }
};

struct VIQ2_XS {  // 4 x 16 bits (9-bit grid index, 7 sign bits) + two 4-bit scales a chunk, d a 256
    const uint8_t * v;
    const uint8_t * a;
    const uint8_t * a2;
    float d = 0.0f;
    VIQ2_XS(const W & w, size_t row) : v(w.p + row * w.row_bytes), a(w.aux + row * w.aux_row_bytes), a2(w.aux2 + row * w.aux2_row_bytes) {}
    __attribute__((target("avx2,fma"))) inline void chunk(int c, __m256i & wu, __m256i & sm, __m256 & sc) {
        if ((c & 7) == 0) d = q::f16(a2 + (c / 8) * 2) * 0.25f;
        uint16_t u[4];
        std::memcpy(u, v + 8 * c, 8);
        const uint32_t u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
        const uint8_t * ks = tables::ksigns_iq2xs;
        wu = grid4(tables::iq2xs_grid[u0 & 511], tables::iq2xs_grid[u1 & 511], tables::iq2xs_grid[u2 & 511], tables::iq2xs_grid[u3 & 511]);
        sm = signmask32(ks[u0 >> 9] | (uint32_t) ks[u1 >> 9] << 8 | (uint32_t) ks[u2 >> 9] << 16 | (uint32_t) ks[u3 >> 9] << 24);
        const uint32_t s = a[c];
        sc = scale2(d * (0.5f + (float) (s & 0xf)), d * (0.5f + (float) (s >> 4)));
    }
};

struct VIQ1_S {  // 4 grid index bytes + 16 bits (3 high index bits x 4, 3-bit scale, delta sign) a chunk, d a 256
    const uint8_t * v;
    const uint8_t * a;
    const uint8_t * a2;
    float d = 0.0f;
    VIQ1_S(const W & w, size_t row) : v(w.p + row * w.row_bytes), a(w.aux + row * w.aux_row_bytes), a2(w.aux2 + row * w.aux2_row_bytes) {}
    __attribute__((target("avx2,fma"))) inline void chunk(int c, __m256i & wu, __m256i & sm, __m256 & sc) {
        if ((c & 7) == 0) d = q::f16(a2 + (c / 8) * 2) * 0.125f;
        const uint8_t * ix = v + 4 * c;  // 128 values: one word of 4 grid bytes per chunk
        const uint32_t qh = q::rd16(a + 2 * c);
        const __m256i g = grid4(tables::iq1s_grid[ix[0] | ((qh << 8) & 0x700)], tables::iq1s_grid[ix[1] | ((qh << 5) & 0x700)],
                                tables::iq1s_grid[ix[2] | ((qh << 2) & 0x700)], tables::iq1s_grid[ix[3] | ((qh >> 1) & 0x700)]);
        // 8 x grid (-1, 0, 1) +- 1: the delta, +-1/8 of a grid step, x 8 (the scale / 8)
        sm = _mm256_add_epi8(_mm256_sign_epi8(_mm256_set1_epi8(8), g), _mm256_set1_epi8(qh & 0x8000 ? -1 : 1));
        wu = _mm256_abs_epi8(sm);
        sc = _mm256_set1_ps(d * (float) (2 * ((qh >> 12) & 7) + 1));
    }
};

// ---- the 256-bit kernels (cpu_experts_kernels.inc), once per ISA. Their integer dot products: udot (unsigned bytes
// a . signed bytes b) and sw_prep / sw_from / sw_dot (signed weights, given as magnitudes and signs or as values, .
// signed activations), 8 int32 lanes of 4 products each (lane i = bytes 4i..4i+3, as madd(maddubs) gives them). The
// integer sums are the same in every ISA: maddubs never saturates in these kernels (see each), vpdpbusd / vpdpbssd do
// not saturate (32-bit sums).
using DotFn = float (*)(const W &, size_t, int, const int8_t *, const float *);
using MDotFn = void (*)(const W &, size_t, int, int, const int8_t * const *, const float * const *, float *);

struct SW {
    __m256i m, s;  // AVX2 / AVX-VNNI / AVX-512: magnitudes (unsigned) and signs (byte < 0: negative, 0: zero); AVX-VNNI-INT8: m signed
};

namespace k_avx2 {
#define INK_KT __attribute__((target("avx2,fma")))
INK_KT inline __m256i udot(__m256i a, __m256i b) { return _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)); }
// unsigned magnitudes wu (<= 127) and their signs sm
INK_KT inline SW sw_prep(__m256i wu, __m256i sm) { return {wu, sm}; }
// signed weights
INK_KT inline SW sw_from(__m256i w) { return {_mm256_sign_epi8(w, w), w}; }
INK_KT inline __m256i sw_dot(const SW & w, __m256i x) { return udot(w.m, _mm256_sign_epi8(x, w.s)); }
#include "cpu_experts_kernels.inc"
#undef INK_KT
}  // namespace k_avx2

// AVX-VNNI (VEX vpdpbusd: Alder Lake and later, Zen 5): one vpdpbusd for maddubs + madd, the sign trick as AVX2
namespace k_vnni {
#define INK_KT __attribute__((target("avx2,fma,avxvnni")))
INK_KT inline __m256i udot(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a, b); }
INK_KT inline SW sw_prep(__m256i wu, __m256i sm) { return {wu, sm}; }
INK_KT inline SW sw_from(__m256i w) { return {_mm256_sign_epi8(w, w), w}; }
INK_KT inline __m256i sw_dot(const SW & w, __m256i x) { return udot(w.m, _mm256_sign_epi8(x, w.s)); }
#include "cpu_experts_kernels.inc"
#undef INK_KT
}  // namespace k_vnni

// AVX-VNNI-INT8 (vpdpbssd, signed x signed: Arrow Lake, Lunar Lake and later): no sign trick; the signs go on the
// weights once a chunk (magnitudes <= 43 fit int8) instead of on each token's activations, Q8_0 / NVFP4 as they are
namespace k_vnni8 {
#define INK_KT __attribute__((target("avx2,fma,avxvnni,avxvnniint8")))
INK_KT inline __m256i udot(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a, b); }
INK_KT inline SW sw_prep(__m256i wu, __m256i sm) { return {_mm256_sign_epi8(wu, sm), sm}; }
INK_KT inline SW sw_from(__m256i w) { return {w, w}; }
INK_KT inline __m256i sw_dot(const SW & w, __m256i x) { return _mm256_dpbssd_epi32(_mm256_setzero_si256(), w.m, x); }
#include "cpu_experts_kernels.inc"
#undef INK_KT
}  // namespace k_vnni8

// AVX-512 VNNI (Zen 4 / 5, Ice Lake and later): the same 256-bit kernels with the EVEX vpdpbusd (AVX512_VL), which
// Zen 4 and the Xeons before Sapphire Rapids have without AVX-VNNI, and 32 vector registers
namespace k_512 {
#define INK_KT __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")))
INK_KT inline __m256i udot(__m256i a, __m256i b) { return _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b); }
INK_KT inline SW sw_prep(__m256i wu, __m256i sm) { return {wu, sm}; }
INK_KT inline SW sw_from(__m256i w) { return {_mm256_sign_epi8(w, w), w}; }
INK_KT inline __m256i sw_dot(const SW & w, __m256i x) { return udot(w.m, _mm256_sign_epi8(x, w.s)); }
#include "cpu_experts_kernels.inc"
#undef INK_KT
}  // namespace k_512

DecFn dec_of(uint32_t ktype) {
    switch (ktype) {
        case q::Q2_0R: return dec_q2_0;
        case q::IQ2_SR: return dec_iq2_s;
        case q::IQ2_XXSR: return dec_iq2_xxs;
        case q::IQ2_XSR: return dec_iq2_xs;
        case q::IQ1_SR: return dec_iq1_s;
        default: return nullptr;
    }
}

// the kernel for a format: the ISA's 256-bit one with AVX2, else the scalar one
MDotFn mpick(uint32_t ktype, bool avx2, CpuIsa isa) {
    if (avx2) {
        MDotFn f = isa == CpuIsa::AVX512          ? k_512::mpick_simd(ktype)
                   : isa == CpuIsa::AVX_VNNI_INT8 ? k_vnni8::mpick_simd(ktype)
                   : isa == CpuIsa::AVX_VNNI      ? k_vnni::mpick_simd(ktype)
                                                  : k_avx2::mpick_simd(ktype);
        if (f) return f;
    }
    switch (ktype) {
#define INK_DEC(T, F) case T: return mdot_dec_scalar<F>;
        INK_DEC(q::Q2_0R, dec_q2_0) INK_DEC(q::IQ2_SR, dec_iq2_s) INK_DEC(q::IQ2_XXSR, dec_iq2_xxs) INK_DEC(q::IQ2_XSR, dec_iq2_xs)
        INK_DEC(q::IQ1_SR, dec_iq1_s)
#undef INK_DEC
        default: break;
    }
    if (ktype == q::NVFP4R) return mdot_nvfp4_scalar;
    if (ktype == q::Q8_0R) return mdot_q8_scalar;
    if (ktype == q::Q4_KR) return mdot_q4_kr_scalar;
    if (ktype == q::Q5_0R) return mdot_q5_0r_scalar;
    if (ktype == q::Q5_KR) return mdot_q5_kr_scalar;
    if (ktype == q::Q5_K) return mdot_q5_k_scalar;
    throw std::runtime_error("cpu experts: unsupported format");
}

DotFn pick(uint32_t ktype, bool avx2, CpuIsa isa) {
    if (avx2) {
        DotFn f = isa == CpuIsa::AVX512          ? k_512::pick_simd(ktype)
                  : isa == CpuIsa::AVX_VNNI_INT8 ? k_vnni8::pick_simd(ktype)
                  : isa == CpuIsa::AVX_VNNI      ? k_vnni::pick_simd(ktype)
                                                 : k_avx2::pick_simd(ktype);
        if (f) return f;
    }
    switch (ktype) {
#define INK_DEC(T, F) case T: return dot_dec_scalar<F>;
        INK_DEC(q::Q2_0R, dec_q2_0) INK_DEC(q::IQ2_SR, dec_iq2_s) INK_DEC(q::IQ2_XXSR, dec_iq2_xxs) INK_DEC(q::IQ2_XSR, dec_iq2_xs)
        INK_DEC(q::IQ1_SR, dec_iq1_s)
#undef INK_DEC
        default: break;
    }
    if (ktype == q::NVFP4R) return dot_nvfp4_scalar;
    if (ktype == q::Q8_0R) return dot_q8_scalar;
    if (ktype == q::Q4_KR) return dot_q4_kr_scalar;
    if (ktype == q::Q5_0R) return dot_q5_0r_scalar;
    if (ktype == q::Q5_KR) return dot_q5_kr_scalar;
    if (ktype == q::Q5_K) return dot_q5_k_scalar;
    throw std::runtime_error("cpu experts: unsupported format");
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

bool CpuExperts::supports(uint32_t ktype) {
    return ktype == q::NVFP4R || ktype == q::Q8_0R || ktype == q::Q4_KR || ktype == q::Q5_0R || ktype == q::Q5_KR || ktype == q::Q5_K ||
           dec_of(ktype);
}

CpuExperts::CpuExperts(int threads) {
    avx2_ = cpu_has(CpuIsa::AVX2);
    // the kernels: the best ISA the CPU has (AVX-512 VNNI > AVX-VNNI-INT8 > AVX-VNNI > AVX2); INK_CPU_ISA overrides
    if (avx2_) isa_ = cpu_isa_pick("INK_CPU_ISA", "cpu experts");
    if (threads <= 0) {
        if (const char * e = getenv("ARCANGEL_CPU_THREADS")) threads = atoi(e);
        if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);  // physical cores
    }
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuExperts::~CpuExperts() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto & t : workers_) t.join();
}

void CpuExperts::worker() {
    uint32_t seen = 0;  // the generation at construction: no job can have been posted before the workers exist
    while (true) {
        // spin briefly (the next job usually comes within a few ms during decode), then sleep
        int spins = 0;
        while (gen_.load(std::memory_order_acquire) == seen) {
            if (++spins < 20000) _mm_pause();
            else gen_.wait(seen);
        }
        seen = gen_.load();
        if (stop_) return;
        for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuExperts::parallel(int n, const std::function<void(int, int)> & fn) {
    job_ = fn;
    job_n_ = n;
    job_chunk_ = std::max(1, n / (threads() * 8));
    next_ = 0;
    done_ = 0;
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void CpuExperts::run(const W & gu, const float * gscale, const W & dn, const float * dscale, const float * x,
                     const int32_t * ids, const float * wts, int nu, int nff, int D, float beta, float lb, float * y) {
    const DotFn gdot = pick(gu.ktype, avx2_, isa_), ddot = pick(dn.ktype, avx2_, isa_);
    const int gcols = (int) gu.ne[0], rows_e = (int) gu.ne[1], dcols = (int) dn.ne[0];
    xq_.resize(gcols);
    xd_.resize(gcols / 32);
    quantize(x, gcols, xq_.data(), xd_.data());
    act_.resize((size_t) nu * nff);
    // gate-up with SITU: (expert k, row i) pairs
    parallel(nu * nff, [&](int b, int e) {
        for (int r = b; r < e; ++r) {
            const int k = r / nff, i = r % nff, ex = ids[k];
            if (ex < 0) {  // computed on the GPU (hot-expert cache)
                act_[r] = 0.0f;
                continue;
            }
            const float s = gscale ? gscale[ex] : 1.0f;
            const size_t r0 = (size_t) ex * rows_e;
            const float gg = gdot(gu, r0 + i, gcols, xq_.data(), xd_.data()) * s;
            const float uu = gdot(gu, r0 + nff + i, gcols, xq_.data(), xd_.data()) * s;
            const float g = beta * std::tanh(gg / beta) * sigmoid(gg);
            act_[r] = g * (lb > 0.0f ? lb * std::tanh(uu / lb) : uu);
        }
    });
    aq_.resize((size_t) nu * dcols);
    ad_.resize((size_t) nu * dcols / 32);
    for (int k = 0; k < nu; ++k) quantize(act_.data() + (size_t) k * nff, dcols, aq_.data() + (size_t) k * dcols, ad_.data() + (size_t) k * dcols / 32);
    // down: each output row sums the chosen experts
    parallel(D, [&](int b, int e) {
        for (int i = b; i < e; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < nu; ++k) {
                const int ex = ids[k];
                if (ex < 0) continue;
                acc += ddot(dn, (size_t) ex * D + i, dcols, aq_.data() + (size_t) k * dcols, ad_.data() + (size_t) k * dcols / 32) *
                       wts[k] * (dscale ? dscale[ex] : 1.0f);
            }
            y[i] = acc;
        }
    });
}

void CpuExperts::run_batch(const W & gu, const float * gscale, const W & dn, const float * dscale, const float * x,
                           const int32_t * ids, const float * wts, int n, int nu, int nff, int D, float beta, float lb, float * y) {
    if (n == 1) return run(gu, gscale, dn, dscale, x, ids, wts, nu, nff, D, beta, lb, y);
    if (n > MAX_BATCH) throw std::runtime_error("cpu experts: at most 8 tokens per batch");
    static_assert(MAX_BATCH == 8, "the per-token arrays below hold 8");
    const MDotFn gdot = mpick(gu.ktype, avx2_, isa_), ddot = mpick(dn.ktype, avx2_, isa_);
    const int gcols = (int) gu.ne[0], rows_e = (int) gu.ne[1], dcols = (int) dn.ne[0];
    xq_.resize((size_t) n * gcols);
    xd_.resize((size_t) n * gcols / 32);
    for (int t = 0; t < n; ++t)
        quantize(x + (size_t) t * D, gcols, xq_.data() + (size_t) t * gcols, xd_.data() + (size_t) t * gcols / 32);
    // the NVFP4 batched dot reads activations shifted to unsigned (see mdot_nvfp4_m)
    if (avx2_ && gu.ktype == q::NVFP4R)
        for (size_t i = 0; i < (size_t) n * gcols; ++i) xq_[i] = (int8_t) (uint8_t) ((int) xq_[i] + 128);
    // group the (token, slot) pairs by expert (experts on the GPU, id < 0, are skipped)
    bex_.clear();
    bpairs_.clear();
    boff_.assign(1, 0);
    for (int i = 0; i < n * nu; ++i) {
        const int e = ids[i];
        if (e < 0 || std::find(bex_.begin(), bex_.end(), e) != bex_.end()) continue;
        bex_.push_back(e);
        for (int j = i; j < n * nu; ++j)
            if (ids[j] == e) bpairs_.push_back(j);  // pair index = token * nu + slot; one per token at most
        boff_.push_back((int) bpairs_.size());
    }
    const int ne = (int) bex_.size();
    act_.assign((size_t) n * nu * nff, 0.0f);
    // gate-up with SITU over (distinct expert, row): the expert's two rows once, against each of its tokens
    parallel(ne * nff, [&](int b, int e) {
        const int8_t * xs[8];
        const float * xds[8];
        float g[8], u[8];
        for (int r = b; r < e; ++r) {
            const int ei = r / nff, i = r % nff, ex = bex_[ei], p0 = boff_[ei], m = boff_[ei + 1] - p0;
            for (int j = 0; j < m; ++j) {
                const int t = bpairs_[p0 + j] / nu;
                xs[j] = xq_.data() + (size_t) t * gcols;
                xds[j] = xd_.data() + (size_t) t * gcols / 32;
            }
            const size_t r0 = (size_t) ex * rows_e;
            gdot(gu, r0 + i, gcols, m, xs, xds, g);
            gdot(gu, r0 + nff + i, gcols, m, xs, xds, u);
            const float s = gscale ? gscale[ex] : 1.0f;
            for (int j = 0; j < m; ++j) {
                const float gg = g[j] * s, uu = u[j] * s;
                const float gv = beta * std::tanh(gg / beta) * sigmoid(gg);
                act_[(size_t) bpairs_[p0 + j] * nff + i] = gv * (lb > 0.0f ? lb * std::tanh(uu / lb) : uu);
            }
        }
    });
    aq_.resize((size_t) n * nu * dcols);
    ad_.resize((size_t) n * nu * dcols / 32);
    for (int pi = 0; pi < (int) bpairs_.size(); ++pi) {
        const int p = bpairs_[pi];
        quantize(act_.data() + (size_t) p * nff, dcols, aq_.data() + (size_t) p * dcols, ad_.data() + (size_t) p * dcols / 32);
        if (avx2_ && dn.ktype == q::NVFP4R)
            for (int i = 0; i < dcols; ++i) aq_[(size_t) p * dcols + i] = (int8_t) (uint8_t) ((int) aq_[(size_t) p * dcols + i] + 128);
    }
    // down over tiles of output rows: per tile, each distinct expert's rows are one contiguous run in memory (the
    // prefetcher streams it), added into each of the expert's tokens. Row by row over all experts was ~20 scattered
    // 650-byte reads per row.
    constexpr int TR = 32;
    parallel((D + TR - 1) / TR, [&](int b, int e) {
        const int8_t * xs[8];
        const float * xds[8];
        float o[8];
        float acc[8][TR];
        for (int tile = b; tile < e; ++tile) {
            const int i0 = tile * TR, i1 = std::min(D, i0 + TR);
            for (int t = 0; t < n; ++t)
                for (int r = 0; r < TR; ++r) acc[t][r] = 0.0f;
            for (int ei = 0; ei < ne; ++ei) {
                const int ex = bex_[ei], p0 = boff_[ei], m = boff_[ei + 1] - p0;
                for (int j = 0; j < m; ++j) {
                    const int p = bpairs_[p0 + j];
                    xs[j] = aq_.data() + (size_t) p * dcols;
                    xds[j] = ad_.data() + (size_t) p * dcols / 32;
                }
                const float ds = dscale ? dscale[ex] : 1.0f;
                for (int i = i0; i < i1; ++i) {
                    ddot(dn, (size_t) ex * D + i, dcols, m, xs, xds, o);
                    for (int j = 0; j < m; ++j) {
                        const int p = bpairs_[p0 + j];
                        acc[p / nu][i - i0] += o[j] * wts[p] * ds;
                    }
                }
            }
            for (int t = 0; t < n; ++t)
                for (int i = i0; i < i1; ++i) y[(size_t) t * D + i] = acc[t][i - i0];
        }
    });
}

}  // namespace ink