#include "qwen4_cpu.h"
#include "quant_tables.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink::qwen4 {

namespace {

// the repacked expert layouts of qwen4.cpp (lossless planes of the file's K-quant and IQ blocks)
constexpr uint32_t IQ3_XXSR = 2018, IQ3_SR = 2021, IQ4_XSR = 2023;
constexpr uint32_t Q4_KE = 2032, Q5_KE = 2033, Q6_KE = 2034;

inline void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__attribute__((target("avx2,fma,f16c"))) inline float h2f(const uint8_t * p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return _cvtsh_ss(v);
}

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// 32 unsigned values (u8) . 32 int8: 8 int32 partial sums (lanes 0-3: values 0-15, 4-7: values 16-31)
__attribute__((target("avx2,fma"))) inline __m256i udot32(__m256i w, __m256i x) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
}

// the nibbles of a Q4_KE / Q5_KE block (byte k: values k, 16 + k) as 32 bytes in value order
__attribute__((target("avx2,fma"))) inline __m256i nib32(const uint8_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p);
    const __m128i m = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
}

// bit i of qh -> 0x10 in byte i
__attribute__((target("avx2,fma"))) inline __m256i hibits32(uint32_t qh) {
    const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
    const __m256i bm = _mm256_set1_epi64x(0x8040201008040201ll);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh), sh), bm);
    return _mm256_and_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(0x10));
}

// activations: int8 values with a float scale per 32 (as the GPU's: per 256 measured KL 0.013 against 0.009), int sums
// per 16 and per 32 values (the offset / min terms)
struct XK {
    const int8_t * q;
    const float * d;       // per 32
    const int16_t * bs;    // per 16
    const int16_t * bs32;  // per 32
    const float * fs;      // per 32: the sum of the float values (the min terms, exactly as the GPU's)
    const float * ds16;    // per 16: scale x the int sum (the Q6 offset terms)
};

__attribute__((target("avx2,fma"))) inline int hsum_i32(__m256i v) {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}
__attribute__((target("avx2,fma"))) inline int hsum_i32x4(__m128i a) {
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}

// the 8 six-bit scales and mins of a K-quant superblock (12 bytes) as bytes (llama.cpp's unpacking)
inline void unpack_k4(const uint8_t * q, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t u[4];
    std::memcpy(u, q, 12);
    const uint32_t m1 = 0x3f3f3f3f, m2 = 0x0f0f0f0f, m3 = 0x03030303;
    u[3] = ((u[2] >> 4) & m2) | (((u[1] >> 6) & m3) << 4);
    const uint32_t ua = u[1] & m1;
    u[1] = (u[2] & m2) | (((u[0] >> 6) & m3) << 4);
    u[2] = ua;
    u[0] &= m1;
    std::memcpy(sc, u, 8);
    std::memcpy(mn, u + 2, 8);
}

// one row of a Q4_KE / Q5_KE matrix (R rows, cols values) . nt activations: out[t] += the dot product. The block
// scales go into the integer multiply-adds; one float product per 256 values.
template <bool Q5, int nt>
__attribute__((target("avx2,fma,f16c"))) void row_q45(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * qh = Q5 ? mat + (size_t) R * nb * 16 + (size_t) r * nb * 4 : nullptr;
    const uint8_t * hd = mat + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r * nsb * 16;
    __m256 acc[nt], minv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = minv[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * h = hd + sb * 16;
        const float d = h2f(h), dm = h2f(h + 2);
        alignas(16) uint8_t sc[8], mn[8];
        unpack_k4(h + 4, sc, mn);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            __m256i w = nib32(nib + ib * 16);
            if constexpr (Q5) {
                uint32_t hb;
                std::memcpy(&hb, qh + ib * 4, 4);
                w = _mm256_or_si256(w, hibits32(hb));
            }
            const __m256i scv = _mm256_set1_epi16((int16_t) sc[j]);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
            }
        }
        const __m256 dv = _mm256_set1_ps(d);
        const __m256 mv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mn))), _mm256_set1_ps(dm));
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            minv[t] = _mm256_fmadd_ps(mv, _mm256_loadu_ps(x[t].fs + sb * 8), minv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = hsum(acc[t]) - hsum(minv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

// one row of a Q6_KE matrix: values q - 32, an int8 scale per 16 values; the 64 low and 32 high bytes of each half
// superblock loaded once for its 4 blocks
template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_q6(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nsb = cols / 256;
    const uint8_t * ql = mat + (size_t) r * nsb * 128;
    const uint8_t * qh = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64;
    const uint8_t * ms = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18;
    __m256 acc[nt], offv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = offv[t] = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(0x03);
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * l0 = ql + sb * 128, * h0 = qh + sb * 64, * s = ms + sb * 18;
        const float d = h2f(s + 16);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int n = 0; n < 2; ++n) {
            const __m256i la = _mm256_loadu_si256((const __m256i *) (l0 + n * 64));
            const __m256i lb = _mm256_loadu_si256((const __m256i *) (l0 + n * 64 + 32));
            const __m256i hw = _mm256_loadu_si256((const __m256i *) (h0 + n * 32));
            const __m256i lo[4] = {_mm256_and_si256(la, m4), _mm256_and_si256(lb, m4), _mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                                   _mm256_and_si256(_mm256_srli_epi16(lb, 4), m4)};
            for (int qq = 0; qq < 4; ++qq) {
                const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hw, 2 * qq), m2), 4);
                const __m256i w = _mm256_or_si256(lo[qq], hi);
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2 + 1]),
                                                     _mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2]));
                const size_t ib = sb * 8 + n * 4 + qq;
                for (int t = 0; t < nt; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                    asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
                }
            }
        }
        // the -32 offset: 32 d sum over the 16-value groups of scale x (activation scale x int sum)
        const __m128i s8 = _mm_loadu_si128((const __m128i *) s);
        const __m256 sl = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)), sh = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
        const __m256 dv = _mm256_set1_ps(d), d32 = _mm256_set1_ps(32.0f * d);
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            const __m256 o = _mm256_fmadd_ps(sl, _mm256_loadu_ps(x[t].ds16 + sb * 16), _mm256_mul_ps(sh, _mm256_loadu_ps(x[t].ds16 + sb * 16 + 8)));
            offv[t] = _mm256_fmadd_ps(o, d32, offv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = hsum(acc[t]) - hsum(offv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

// ---- two rows at a time (gate + up of one row, or two down rows): the activations loaded once for both, the scales
// broadcast from small per-superblock tables, the min / offset terms folded into the accumulators

// a Q4_KE / Q5_KE block's 32 values (nibbles + high bits): one broadcast load, a per-lane shift
template <bool Q5>
__attribute__((target("avx2,fma"))) inline __m256i dec45(const uint8_t * nib, const uint8_t * qh) {
    const __m256i v = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) nib));
    __m256i w = _mm256_and_si256(_mm256_srlv_epi64(v, _mm256_set_epi64x(4, 4, 0, 0)), _mm256_set1_epi8(0x0F));
    if constexpr (Q5) {
        const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
        const __m256i bm = _mm256_set1_epi64x(0x8040201008040201ll);
        const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_castps_si256(_mm256_broadcast_ss((const float *) qh)), sh), bm);
        w = _mm256_or_si256(w, _mm256_and_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(0x10)));
    }
    return w;
}

// the 8 six-bit scales of a superblock as int16 pairs (s | s << 16), the mins x dm as floats
__attribute__((target("avx2,fma,f16c"))) inline void sb_scales45(const uint8_t * h, uint32_t sc2[8], __m256 & mv) {
    alignas(16) uint8_t sc[8], mn[8];
    unpack_k4(h + 4, sc, mn);
    const __m256i s = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) sc));
    _mm256_store_si256((__m256i *) sc2, _mm256_or_si256(s, _mm256_slli_epi32(s, 16)));
    mv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mn))), _mm256_set1_ps(h2f(h + 2)));
}

template <bool Q5, int nt>
__attribute__((target("avx2,fma,f16c"))) void rows2_q45(const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, const XK * x,
                                                         float * o0, float * o1) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * n0 = m0 + (size_t) r0 * nb * 16, * n1 = m1 + (size_t) r1 * nb * 16;
    const uint8_t * q0 = Q5 ? m0 + (size_t) R * nb * 16 + (size_t) r0 * nb * 4 : nullptr;
    const uint8_t * q1 = Q5 ? m1 + (size_t) R * nb * 16 + (size_t) r1 * nb * 4 : nullptr;
    const uint8_t * h0 = m0 + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r0 * nsb * 16;
    const uint8_t * h1 = m1 + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r1 * nsb * 16;
    __m256 a0[nt], a1[nt], mn0[nt], mn1[nt];  // the scaled sums and (apart, as row_q45: the same rounding) the min terms
    for (int t = 0; t < nt; ++t) a0[t] = a1[t] = mn0[t] = mn1[t] = _mm256_setzero_ps();
    alignas(32) uint32_t s0[8], s1[8];
    for (size_t sb = 0; sb < nsb; ++sb) {
        __m256 mv0, mv1;
        sb_scales45(h0 + sb * 16, s0, mv0);
        sb_scales45(h1 + sb * 16, s1, mv1);
        __m256 b0[nt], b1[nt];
        for (int t = 0; t < nt; ++t) b0[t] = b1[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            const __m256i w0 = dec45<Q5>(n0 + ib * 16, Q5 ? q0 + ib * 4 : nullptr);
            const __m256i w1 = dec45<Q5>(n1 + ib * 16, Q5 ? q1 + ib * 4 : nullptr);
            const __m256i c0 = _mm256_set1_epi32((int) s0[j]), c1 = _mm256_set1_epi32((int) s1[j]);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256 xd = _mm256_broadcast_ss(x[t].d + ib);
                b0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), c0)), xd, b0[t]);
                b1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), c1)), xd, b1[t]);
            }
        }
        const __m256 d0 = _mm256_set1_ps(h2f(h0 + sb * 16)), d1 = _mm256_set1_ps(h2f(h1 + sb * 16));
        for (int t = 0; t < nt; ++t) {
            const __m256 fs = _mm256_loadu_ps(x[t].fs + sb * 8);
            a0[t] = _mm256_fmadd_ps(b0[t], d0, a0[t]);
            a1[t] = _mm256_fmadd_ps(b1[t], d1, a1[t]);
            mn0[t] = _mm256_fmadd_ps(mv0, fs, mn0[t]);
            mn1[t] = _mm256_fmadd_ps(mv1, fs, mn1[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float r0 = hsum(a0[t]) - hsum(mn0[t]), r1 = hsum(a1[t]) - hsum(mn1[t]);
        o0[t] += r0;
        o1[t] += r1;
    }
}

// Q6_KE, two rows of one matrix; the scales of a superblock as int16 pairs, a block's two (16 values each) by a permute
template <int nt>
__attribute__((target("avx2,fma,f16c"))) void rows2_q6(const uint8_t * mat, int R, int cols, int r0, const XK * x, float * o0, float * o1) {
    const size_t nsb = cols / 256;
    const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(0x03);
    __m256 a[2][nt], f[2][nt];  // the scaled sums and (apart, as row_q6) the offset terms
    for (int k = 0; k < 2; ++k)
        for (int t = 0; t < nt; ++t) a[k][t] = f[k][t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        for (int k = 0; k < 2; ++k) {
            const int r = r0 + k;
            const uint8_t * l0 = mat + (size_t) r * nsb * 128 + sb * 128;
            const uint8_t * hq = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64 + sb * 64;
            const uint8_t * s = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18 + sb * 18;
            const __m128i s8 = _mm_loadu_si128((const __m128i *) s);
            const __m256i s16 = _mm256_cvtepi8_epi16(s8);
            const __m256i slo = _mm256_unpacklo_epi16(s16, s16), shi = _mm256_unpackhi_epi16(s16, s16);  // 32-bit lanes: [s0-3|s8-11], [s4-7|s12-15]
            __m256 bsum[nt];
            for (int t = 0; t < nt; ++t) bsum[t] = _mm256_setzero_ps();
            for (int n = 0; n < 2; ++n) {
                const __m256i la = _mm256_loadu_si256((const __m256i *) (l0 + n * 64));
                const __m256i lb = _mm256_loadu_si256((const __m256i *) (l0 + n * 64 + 32));
                const __m256i hw = _mm256_loadu_si256((const __m256i *) (hq + n * 32));
                for (int qq = 0; qq < 4; ++qq) {
                    const __m256i lo = qq == 0 ? _mm256_and_si256(la, m4) : qq == 1 ? _mm256_and_si256(lb, m4)
                                     : qq == 2 ? _mm256_and_si256(_mm256_srli_epi16(la, 4), m4) : _mm256_and_si256(_mm256_srli_epi16(lb, 4), m4);
                    const __m256i w = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hw, 2 * qq), m2), 4));
                    const int kb = n * 4 + qq;  // block in the superblock: scales 2 kb, 2 kb + 1
                    const int lane = (kb & 3) < 2 ? 0 : 1, base = (kb >= 4 ? 4 : 0) + 2 * (kb & 1);
                    const __m256i idx = _mm256_set_epi32(base + 1, base + 1, base + 1, base + 1, base, base, base, base);
                    const __m256i scv = _mm256_permutevar8x32_epi32(lane ? shi : slo, idx);
                    const size_t ib = sb * 8 + kb;
                    for (int t = 0; t < nt; ++t) {
                        const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                        bsum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), bsum[t]);
                    }
                }
            }
            const float d = h2f(s + 16);
            const __m256 sl = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)), sh = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
            const __m256 dv = _mm256_set1_ps(d), d32 = _mm256_set1_ps(32.0f * d);
            for (int t = 0; t < nt; ++t) {
                const __m256 o = _mm256_fmadd_ps(sl, _mm256_loadu_ps(x[t].ds16 + sb * 16), _mm256_mul_ps(sh, _mm256_loadu_ps(x[t].ds16 + sb * 16 + 8)));
                a[k][t] = _mm256_fmadd_ps(bsum[t], dv, a[k][t]);
                f[k][t] = _mm256_fmadd_ps(o, d32, f[k][t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float r0 = hsum(a[0][t]) - hsum(f[0][t]), r1 = hsum(a[1][t]) - hsum(f[1][t]);
        o0[t] += r0;
        o1[t] += r1;
    }
}

template <int nt> void rows2_t(uint32_t fmt, const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, const XK * x, float * o0, float * o1) {
    if (fmt == Q4_KE) rows2_q45<false, nt>(m0, m1, R, cols, r0, r1, x, o0, o1);
    else if (fmt == Q5_KE) rows2_q45<true, nt>(m0, m1, R, cols, r0, r1, x, o0, o1);
    else rows2_q6<nt>(m0, R, cols, r0, x, o0, o1);  // Q6 (down only): rows r0, r0 + 1 of m0
}

// gate row r and up row r (m1 = u, r1 = r), or down rows r, r + 1 (m1 = m0, r1 = r + 1)
void rows2(uint32_t fmt, const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, int nt, const XK * x, float * o0, float * o1) {
    switch (nt) {
        case 1: rows2_t<1>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        case 2: rows2_t<2>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        case 3: rows2_t<3>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        case 4: rows2_t<4>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        default: break;
    }
}

// bit i of sg -> -1 in byte i if set, +1 if clear (for _mm256_sign_epi8)
__attribute__((target("avx2,fma"))) inline __m256i signmask32(uint32_t sg) {
    const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
    const __m256i bm = _mm256_set1_epi64x(0x8040201008040201ll);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) sg), sh), bm);
    return _mm256_or_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(1));
}

// one row of an IQ4_XSR matrix: [nibbles: R x nb x 16][d, scales_h, scales_l[4]: R x nsb x 8]
template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq4_xsr(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * hd = mat + (size_t) R * nb * 16 + (size_t) r * nsb * 8;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tables::kvalues_iq4nl));
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * mt = hd + sb * 8;
        const float d = h2f(mt);
        uint16_t sh;
        std::memcpy(&sh, mt + 2, 2);
        for (int c = 0; c < 8; ++c) {
            const size_t ib = sb * 8 + c;
            const int ls = ((mt[4 + c / 2] >> (4 * (c % 2))) & 0xF) | (((sh >> (2 * c)) & 3) << 4);
            const float s = d * (float) (ls - 32);
            const __m256i w = _mm256_shuffle_epi8(lut, nib32(nib + ib * 16));
            const __m256i aw = _mm256_sign_epi8(w, w);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256i sx = _mm256_sign_epi8(xv, w);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(s * x[t].d[ib]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

// one row of an IQ3_SR matrix: [grid indices: R x nb x 8][signs: R x nb x 4][qh[8] scales[4] d: R x nsb x 14]
template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq3_sr(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * gp = mat + (size_t) r * nb * 8;
    const uint8_t * sp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * hd = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 14;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * mt = hd + sb * 14;
        const float d = h2f(mt + 12);
        for (int c = 0; c < 8; ++c) {
            const size_t ib = sb * 8 + c;
            const uint32_t qh = mt[c];
            const float s = d * (float) (1 + 2 * ((mt[8 + c / 2] >> (4 * (c % 2))) & 0xF));
            const uint8_t * qs = gp + ib * 8;
            alignas(32) uint32_t gw[8];
            for (int k = 0; k < 8; ++k) gw[k] = tables::iq3s_grid[qs[k] | (((qh >> k) & 1u) << 8)];
            const __m256i wu = _mm256_load_si256((const __m256i *) gw);
            uint32_t sg32;
            std::memcpy(&sg32, sp + ib * 4, 4);
            const __m256i sm = signmask32(sg32);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256i sx = _mm256_sign_epi8(xv, sm);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, sx), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(s * x[t].d[ib]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

// one row of an IQ3_XXSR matrix (UD-Q2_K_XL's gate and up): [grid indices: R x nb x 8][sign/scale words: R x nb x 4]
// [d: R x nsb x 2]. As row_iq3_sr: a 32-value block's 8 codebook words (unsigned magnitudes <= 62) gathered into one
// vector, its signs applied to the activations (maddubs: unsigned weights x signed activations, no saturation:
// 2 x 62 x 127 < 32767), then a scale per block. The 32 sign bits: four 7-bit groups, each with its parity bit.
inline uint32_t ksign8(uint32_t s7) { return s7 | ((uint32_t) (__builtin_popcount(s7) & 1) << 7); }

template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq3_xxsr(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * gp = mat + (size_t) r * nb * 8;
    const uint8_t * sp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * dp = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 2;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const float d = h2f(dp + sb * 2) * 0.5f;
        for (int c = 0; c < 8; ++c) {
            const size_t ib = sb * 8 + c;
            const uint8_t * qs = gp + ib * 8;
            uint32_t a;
            std::memcpy(&a, sp + ib * 4, 4);
            const float s = d * (0.5f + (float) (a >> 28));
            alignas(32) uint32_t gw[8];
            for (int k = 0; k < 8; ++k) gw[k] = tables::iq3xxs_grid[qs[k]];
            const __m256i wu = _mm256_load_si256((const __m256i *) gw);
            const uint32_t sg32 = ksign8(a & 127) | ksign8((a >> 7) & 127) << 8 | ksign8((a >> 14) & 127) << 16 | ksign8((a >> 21) & 127) << 24;
            const __m256i sm = signmask32(sg32);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_sign_epi8(xv, sm)), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(s * x[t].d[ib]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

template <int nt> void row_dot_t(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    if (fmt == Q4_KE) row_q45<false, nt>(mat, R, cols, r, x, out);
    else if (fmt == Q5_KE) row_q45<true, nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ4_XSR) row_iq4_xsr<nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ3_SR) row_iq3_sr<nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ3_XXSR) row_iq3_xxsr<nt>(mat, R, cols, r, x, out);
    else row_q6<nt>(mat, R, cols, r, x, out);
}

void row_dot(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, int nt, const XK * x, float * out) {
    switch (nt) {
        case 1: row_dot_t<1>(fmt, mat, R, cols, r, x, out); break;
        case 2: row_dot_t<2>(fmt, mat, R, cols, r, x, out); break;
        case 3: row_dot_t<3>(fmt, mat, R, cols, r, x, out); break;
        case 4: row_dot_t<4>(fmt, mat, R, cols, r, x, out); break;
        default: break;
    }
}

// ---- AVX-512 (F, BW, VL, VNNI): the same kernels, two 32-value blocks a 512-bit vector, the integer dot products by
// vpdpbusd (unsigned weights x signed activations, 4 products a 32-bit lane, no int16 step). The integer sums are
// the AVX2 kernels' (maddubs never saturates there, see above); a block's int scale is applied as a float multiply
// of the converted sum, exact (|sum x scale| < 2^24), so each lane's terms are the AVX2 ones, summed in another
// order. Chosen at run time (CpuMoe::CpuMoe); the AVX2 kernels above are the path everywhere else.
#define INK_AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")))

// p[0] in lanes 0-7, p[1] in lanes 8-15 (a pair of blocks' per-block float)
INK_AVX512 inline __m512 pair_ps(const float * p) {
    const __m512 v = _mm512_castps128_ps512(_mm_castpd_ps(_mm_load_sd((const double *) p)));
    return _mm512_permutexvar_ps(_mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0), v);
}
INK_AVX512 inline __m512 pair_ps(float a, float b) { return _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(a), _mm512_set1_ps(b)); }

// the nibbles of two consecutive Q4_KE / Q5_KE blocks (32 bytes) as 64 bytes in value order, the Q5 high bits
// (two blocks' 4-byte words: bit i -> value i) added as 0x10 under a byte mask
template <bool Q5>
INK_AVX512 inline __m512i dec45x2(const uint8_t * nib, const uint8_t * qh) {
    const __m512i v = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) nib));
    const __m512i l = _mm512_shuffle_i64x2(v, v, _MM_SHUFFLE(1, 1, 0, 0));  // 128-bit lanes: block j, j, j + 1, j + 1
    __m512i w = _mm512_and_si512(_mm512_srlv_epi64(l, _mm512_set_epi64(4, 4, 0, 0, 4, 4, 0, 0)), _mm512_set1_epi8(0x0F));
    if constexpr (Q5) {
        uint64_t hb;
        std::memcpy(&hb, qh, 8);
        w = _mm512_or_si512(w, _mm512_maskz_mov_epi8(_cvtu64_mask64(hb), _mm512_set1_epi8(0x10)));
    }
    return w;
}

template <bool Q5, int nt>
INK_AVX512 void row_q45_512(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * qh = Q5 ? mat + (size_t) R * nb * 16 + (size_t) r * nb * 4 : nullptr;
    const uint8_t * hd = mat + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r * nsb * 16;
    __m512 acc[nt];
    __m256 minv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps(), minv[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * h = hd + sb * 16;
        alignas(16) uint8_t sc[8], mn[8];
        unpack_k4(h + 4, sc, mn);
        alignas(32) float scf[8];
        _mm256_store_ps(scf, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) sc))));
        __m512 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm512_setzero_ps();
        for (int j = 0; j < 8; j += 2) {
            const size_t ib = sb * 8 + j;
            const __m512i w = dec45x2<Q5>(nib + ib * 16, Q5 ? qh + ib * 4 : nullptr);
            const __m512 scv = pair_ps(scf + j);
            for (int t = 0; t < nt; ++t) {
                const __m512i xv = _mm512_loadu_si512((const void *) (x[t].q + ib * 32));
                const __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xv)), scv);
                asb[t] = _mm512_fmadd_ps(p, pair_ps(x[t].d + ib), asb[t]);
            }
        }
        const __m512 dv = _mm512_set1_ps(h2f(h));
        const __m256 mv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mn))), _mm256_set1_ps(h2f(h + 2)));
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm512_fmadd_ps(asb[t], dv, acc[t]);
            minv[t] = _mm256_fmadd_ps(mv, _mm256_loadu_ps(x[t].fs + sb * 8), minv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = _mm512_reduce_add_ps(acc[t]) - hsum(minv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

template <bool Q5, int nt>
INK_AVX512 void rows2_q45_512(const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, const XK * x, float * o0, float * o1) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * n0 = m0 + (size_t) r0 * nb * 16, * n1 = m1 + (size_t) r1 * nb * 16;
    const uint8_t * q0 = Q5 ? m0 + (size_t) R * nb * 16 + (size_t) r0 * nb * 4 : nullptr;
    const uint8_t * q1 = Q5 ? m1 + (size_t) R * nb * 16 + (size_t) r1 * nb * 4 : nullptr;
    const uint8_t * h0 = m0 + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r0 * nsb * 16;
    const uint8_t * h1 = m1 + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r1 * nsb * 16;
    __m512 a0[nt], a1[nt];
    __m256 mn0[nt], mn1[nt];
    for (int t = 0; t < nt; ++t) a0[t] = a1[t] = _mm512_setzero_ps(), mn0[t] = mn1[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        alignas(16) uint8_t sc0[8], mi0[8], sc1[8], mi1[8];
        unpack_k4(h0 + sb * 16 + 4, sc0, mi0);
        unpack_k4(h1 + sb * 16 + 4, sc1, mi1);
        alignas(32) float f0[8], f1[8];
        _mm256_store_ps(f0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) sc0))));
        _mm256_store_ps(f1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) sc1))));
        __m512 b0[nt], b1[nt];
        for (int t = 0; t < nt; ++t) b0[t] = b1[t] = _mm512_setzero_ps();
        for (int j = 0; j < 8; j += 2) {
            const size_t ib = sb * 8 + j;
            const __m512i w0 = dec45x2<Q5>(n0 + ib * 16, Q5 ? q0 + ib * 4 : nullptr);
            const __m512i w1 = dec45x2<Q5>(n1 + ib * 16, Q5 ? q1 + ib * 4 : nullptr);
            const __m512 c0 = pair_ps(f0 + j), c1 = pair_ps(f1 + j);
            for (int t = 0; t < nt; ++t) {
                const __m512i xv = _mm512_loadu_si512((const void *) (x[t].q + ib * 32));
                const __m512 xd = pair_ps(x[t].d + ib);
                b0[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, xv)), c0), xd, b0[t]);
                b1[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, xv)), c1), xd, b1[t]);
            }
        }
        const __m512 d0 = _mm512_set1_ps(h2f(h0 + sb * 16)), d1 = _mm512_set1_ps(h2f(h1 + sb * 16));
        const __m256 mv0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mi0))), _mm256_set1_ps(h2f(h0 + sb * 16 + 2)));
        const __m256 mv1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mi1))), _mm256_set1_ps(h2f(h1 + sb * 16 + 2)));
        for (int t = 0; t < nt; ++t) {
            const __m256 fs = _mm256_loadu_ps(x[t].fs + sb * 8);
            a0[t] = _mm512_fmadd_ps(b0[t], d0, a0[t]);
            a1[t] = _mm512_fmadd_ps(b1[t], d1, a1[t]);
            mn0[t] = _mm256_fmadd_ps(mv0, fs, mn0[t]);
            mn1[t] = _mm256_fmadd_ps(mv1, fs, mn1[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float r0 = _mm512_reduce_add_ps(a0[t]) - hsum(mn0[t]), r1 = _mm512_reduce_add_ps(a1[t]) - hsum(mn1[t]);
        o0[t] += r0;
        o1[t] += r1;
    }
}

// one Q6_KE superblock of one row . nt activations, the scaled block sums into bsum (lanes as row_q6's terms). Its
// 128 low bytes as two 64-byte loads: half n, blocks n4, n4 + 1 = the low nibbles, n4 + 2, n4 + 3 = the high ones;
// the high 2 bits from the half's 32 qh bytes (shift 2 qq for block n4 + qq). A 512-bit vector of two blocks holds
// their four 16-value groups in its four 128-bit lanes, so its scales are 4 consecutive int8 scales, 4 lanes each.
template <int nt>
INK_AVX512 inline void q6_sb512(const uint8_t * l0, const uint8_t * hq, const uint8_t * s, size_t sb, const XK * x, __m512 * bsum) {
    const __m512i m4 = _mm512_set1_epi8(0x0F), m2 = _mm512_set1_epi8(0x03);
    const __m512 sf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) s)));
    const __m512i gi = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    for (int n = 0; n < 2; ++n) {
        const __m512i l = _mm512_loadu_si512((const void *) (l0 + n * 64));
        const __m512i hw = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (hq + n * 32)));
        for (int p = 0; p < 2; ++p) {  // blocks n4 + 2p, n4 + 2p + 1
            const __m512i lo = p == 0 ? _mm512_and_si512(l, m4) : _mm512_and_si512(_mm512_srli_epi16(l, 4), m4);
            const __m512i sh = p == 0 ? _mm512_set_epi64(2, 2, 2, 2, 0, 0, 0, 0) : _mm512_set_epi64(6, 6, 6, 6, 4, 4, 4, 4);
            const __m512i w = _mm512_or_si512(lo, _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi64(hw, sh), m2), 4));
            const int g = 2 * n + p;  // the 16-value scales 4g .. 4g + 3
            const __m512 scv = _mm512_permutexvar_ps(_mm512_add_epi32(gi, _mm512_set1_epi32(4 * g)), sf);
            const size_t ib = sb * 8 + 4 * n + 2 * p;
            for (int t = 0; t < nt; ++t) {
                const __m512i xv = _mm512_loadu_si512((const void *) (x[t].q + ib * 32));
                const __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xv)), scv);
                bsum[t] = _mm512_fmadd_ps(v, pair_ps(x[t].d + ib), bsum[t]);
            }
        }
    }
}

// the -32 offset terms of a Q6_KE superblock (as row_q6)
template <int nt>
INK_AVX512 inline void q6_off(const uint8_t * s, size_t sb, const XK * x, __m256 * offv) {
    const __m128i s8 = _mm_loadu_si128((const __m128i *) s);
    const __m256 sl = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)), sh = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
    const __m256 d32 = _mm256_set1_ps(32.0f * h2f(s + 16));
    for (int t = 0; t < nt; ++t) {
        const __m256 o = _mm256_fmadd_ps(sl, _mm256_loadu_ps(x[t].ds16 + sb * 16), _mm256_mul_ps(sh, _mm256_loadu_ps(x[t].ds16 + sb * 16 + 8)));
        offv[t] = _mm256_fmadd_ps(o, d32, offv[t]);
    }
}

template <int nt>
INK_AVX512 void row_q6_512(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nsb = cols / 256;
    const uint8_t * ql = mat + (size_t) r * nsb * 128;
    const uint8_t * qh = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64;
    const uint8_t * ms = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18;
    __m512 acc[nt];
    __m256 offv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps(), offv[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * s = ms + sb * 18;
        __m512 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm512_setzero_ps();
        q6_sb512<nt>(ql + sb * 128, qh + sb * 64, s, sb, x, asb);
        const __m512 dv = _mm512_set1_ps(h2f(s + 16));
        for (int t = 0; t < nt; ++t) acc[t] = _mm512_fmadd_ps(asb[t], dv, acc[t]);
        q6_off<nt>(s, sb, x, offv);
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = _mm512_reduce_add_ps(acc[t]) - hsum(offv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

template <int nt>
INK_AVX512 void rows2_q6_512(const uint8_t * mat, int R, int cols, int r0, const XK * x, float * o0, float * o1) {
    const size_t nsb = cols / 256;
    __m512 a[2][nt];
    __m256 f[2][nt];
    for (int k = 0; k < 2; ++k)
        for (int t = 0; t < nt; ++t) a[k][t] = _mm512_setzero_ps(), f[k][t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        for (int k = 0; k < 2; ++k) {
            const int r = r0 + k;
            const uint8_t * l0 = mat + (size_t) r * nsb * 128 + sb * 128;
            const uint8_t * hq = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64 + sb * 64;
            const uint8_t * s = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18 + sb * 18;
            __m512 bsum[nt];
            for (int t = 0; t < nt; ++t) bsum[t] = _mm512_setzero_ps();
            q6_sb512<nt>(l0, hq, s, sb, x, bsum);
            const __m512 dv = _mm512_set1_ps(h2f(s + 16));
            for (int t = 0; t < nt; ++t) a[k][t] = _mm512_fmadd_ps(bsum[t], dv, a[k][t]);
            q6_off<nt>(s, sb, x, f[k]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float r0v = _mm512_reduce_add_ps(a[0][t]) - hsum(f[0][t]), r1v = _mm512_reduce_add_ps(a[1][t]) - hsum(f[1][t]);
        o0[t] += r0v;
        o1[t] += r1v;
    }
}

// signed int8 activations, negated where the 64-bit mask has a bit (|x| <= 127: no overflow)
INK_AVX512 inline __m512i negmask(__m512i x, uint64_t m) { return _mm512_mask_sub_epi8(x, _cvtu64_mask64(m), _mm512_setzero_si512(), x); }

template <int nt>
INK_AVX512 void row_iq4_xsr_512(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * hd = mat + (size_t) R * nb * 16 + (size_t) r * nsb * 8;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) tables::kvalues_iq4nl));
    __m512 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * mt = hd + sb * 8;
        const float d = h2f(mt);
        uint16_t sh;
        std::memcpy(&sh, mt + 2, 2);
        float s[8];
        for (int c = 0; c < 8; ++c) s[c] = d * (float) ((((mt[4 + c / 2] >> (4 * (c % 2))) & 0xF) | (((sh >> (2 * c)) & 3) << 4)) - 32);
        for (int c = 0; c < 8; c += 2) {
            const size_t ib = sb * 8 + c;
            const __m512i w = _mm512_shuffle_epi8(lut, dec45x2<false>(nib + ib * 16, nullptr));  // signed codebook values
            const __m512i aw = _mm512_abs_epi8(w);
            const uint64_t neg = _cvtmask64_u64(_mm512_movepi8_mask(w));
            for (int t = 0; t < nt; ++t) {
                const __m512i xv = negmask(_mm512_loadu_si512((const void *) (x[t].q + ib * 32)), neg);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, xv);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), pair_ps(s[c] * x[t].d[ib], s[c + 1] * x[t].d[ib + 1]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += _mm512_reduce_add_ps(acc[t]);
}

template <int nt>
INK_AVX512 void row_iq3_sr_512(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * gp = mat + (size_t) r * nb * 8;
    const uint8_t * sp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * hd = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 14;
    __m512 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * mt = hd + sb * 14;
        const float d = h2f(mt + 12);
        for (int c = 0; c < 8; c += 2) {
            const size_t ib = sb * 8 + c;
            alignas(64) uint32_t gw[16];
            for (int b = 0; b < 2; ++b) {
                const uint32_t qh = mt[c + b];
                const uint8_t * qs = gp + (ib + b) * 8;
                for (int k = 0; k < 8; ++k) gw[8 * b + k] = tables::iq3s_grid[qs[k] | (((qh >> k) & 1u) << 8)];
            }
            const __m512i wu = _mm512_load_si512((const void *) gw);
            uint64_t sg;
            std::memcpy(&sg, sp + ib * 4, 8);  // the two blocks' 32 sign bits, block c in bits 0-31
            const float s0 = d * (float) (1 + 2 * ((mt[8 + c / 2] >> 0) & 0xF)), s1 = d * (float) (1 + 2 * ((mt[8 + c / 2] >> 4) & 0xF));
            for (int t = 0; t < nt; ++t) {
                const __m512i xv = negmask(_mm512_loadu_si512((const void *) (x[t].q + ib * 32)), sg);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), pair_ps(s0 * x[t].d[ib], s1 * x[t].d[ib + 1]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += _mm512_reduce_add_ps(acc[t]);
}

template <int nt>
INK_AVX512 void row_iq3_xxsr_512(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * gp = mat + (size_t) r * nb * 8;
    const uint8_t * sp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * dp = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 2;
    __m512 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const float d = h2f(dp + sb * 2) * 0.5f;
        for (int c = 0; c < 8; c += 2) {
            const size_t ib = sb * 8 + c;
            alignas(64) uint32_t gw[16];
            uint64_t sg = 0;
            float s[2];
            for (int b = 0; b < 2; ++b) {
                const uint8_t * qs = gp + (ib + b) * 8;
                for (int k = 0; k < 8; ++k) gw[8 * b + k] = tables::iq3xxs_grid[qs[k]];
                uint32_t a;
                std::memcpy(&a, sp + (ib + b) * 4, 4);
                s[b] = d * (0.5f + (float) (a >> 28));
                const uint32_t sg32 = ksign8(a & 127) | ksign8((a >> 7) & 127) << 8 | ksign8((a >> 14) & 127) << 16 | ksign8((a >> 21) & 127) << 24;
                sg |= (uint64_t) sg32 << (32 * b);
            }
            const __m512i wu = _mm512_load_si512((const void *) gw);
            for (int t = 0; t < nt; ++t) {
                const __m512i xv = negmask(_mm512_loadu_si512((const void *) (x[t].q + ib * 32)), sg);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), pair_ps(s[0] * x[t].d[ib], s[1] * x[t].d[ib + 1]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += _mm512_reduce_add_ps(acc[t]);
}

template <int nt> void row_dot512_t(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    if (fmt == Q4_KE) row_q45_512<false, nt>(mat, R, cols, r, x, out);
    else if (fmt == Q5_KE) row_q45_512<true, nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ4_XSR) row_iq4_xsr_512<nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ3_SR) row_iq3_sr_512<nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ3_XXSR) row_iq3_xxsr_512<nt>(mat, R, cols, r, x, out);
    else row_q6_512<nt>(mat, R, cols, r, x, out);
}

template <int nt> void rows2_512_t(uint32_t fmt, const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, const XK * x, float * o0, float * o1) {
    if (fmt == Q4_KE) rows2_q45_512<false, nt>(m0, m1, R, cols, r0, r1, x, o0, o1);
    else if (fmt == Q5_KE) rows2_q45_512<true, nt>(m0, m1, R, cols, r0, r1, x, o0, o1);
    else rows2_q6_512<nt>(m0, R, cols, r0, x, o0, o1);
}

#undef INK_AVX512

// the kernels of an ISA, nt = 1..4
void row_dot_isa(bool v512, uint32_t fmt, const uint8_t * mat, int R, int cols, int r, int nt, const XK * x, float * out) {
    if (!v512) return row_dot(fmt, mat, R, cols, r, nt, x, out);
    switch (nt) {
        case 1: row_dot512_t<1>(fmt, mat, R, cols, r, x, out); break;
        case 2: row_dot512_t<2>(fmt, mat, R, cols, r, x, out); break;
        case 3: row_dot512_t<3>(fmt, mat, R, cols, r, x, out); break;
        case 4: row_dot512_t<4>(fmt, mat, R, cols, r, x, out); break;
        default: break;
    }
}
void rows2_isa(bool v512, uint32_t fmt, const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, int nt, const XK * x, float * o0,
               float * o1) {
    if (!v512) return rows2(fmt, m0, m1, R, cols, r0, r1, nt, x, o0, o1);
    switch (nt) {
        case 1: rows2_512_t<1>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        case 2: rows2_512_t<2>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        case 3: rows2_512_t<3>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        case 4: rows2_512_t<4>(fmt, m0, m1, R, cols, r0, r1, x, o0, o1); break;
        default: break;
    }
}

// n floats -> int8 with a scale per 32 and sums per 16 and per 32
__attribute__((target("avx2,fma"))) void quant_k(const float * v, int n, int8_t * q, float * d, int16_t * bs, int16_t * bs32, float * fs,
                                                 float * ds16) {
    const __m256 sgn = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / 32; ++b) {
        const float * vb = v + 32 * b;
        const __m256 v0 = _mm256_loadu_ps(vb), v1 = _mm256_loadu_ps(vb + 8), v2 = _mm256_loadu_ps(vb + 16), v3 = _mm256_loadu_ps(vb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sgn, v0), _mm256_andnot_ps(sgn, v1)),
                                  _mm256_max_ps(_mm256_andnot_ps(sgn, v2), _mm256_andnot_ps(sgn, v3)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float am = _mm_cvtss_f32(m4), dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
        d[b] = dd;
        fs[b] = hsum(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
        const __m256 iv = _mm256_set1_ps(id);
        const __m256i a0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, iv)), a1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, iv));
        const __m256i a2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, iv)), a3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, iv));
        const int s01 = hsum_i32(_mm256_add_epi32(a0, a1)), s23 = hsum_i32(_mm256_add_epi32(a2, a3));
        bs[2 * b] = (int16_t) s01;
        bs[2 * b + 1] = (int16_t) s23;
        bs32[b] = (int16_t) (s01 + s23);
        ds16[2 * b] = dd * (float) s01;
        ds16[2 * b + 1] = dd * (float) s23;
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a0, a1), 0xD8), p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a2, a3), 0xD8);
        const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i *) (q + 32 * b), p8);
    }
}

}  // namespace

bool CpuMoe::supports(uint32_t g, uint32_t d) {
    auto ok = [](uint32_t f) { return f == Q4_KE || f == Q5_KE || f == Q6_KE || f == IQ4_XSR || f == IQ3_SR || f == IQ3_XXSR; };
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") && ok(g) && ok(d);
}

bool CpuMoe::has_avx512() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni");
}

CpuMoe::CpuMoe(int threads) {
    old_ = getenv("Q4_CPU_OLD") != nullptr;
    // the kernels: AVX-512 VNNI where the CPU has it, else AVX2; Q4_CPU_ISA=avx2|avx512 overrides
    v512_ = has_avx512();
    if (const char * isa = getenv("Q4_CPU_ISA"); isa && *isa) {
        if (!std::strcmp(isa, "avx2")) {
            v512_ = false;
        } else if (!std::strcmp(isa, "avx512")) {
            if (!v512_) std::fprintf(stderr, "qwen4: Q4_CPU_ISA=avx512 but this CPU lacks AVX-512 F / BW / VL / VNNI: using AVX2\n");
        } else {
            std::fprintf(stderr, "qwen4: Q4_CPU_ISA=%s not known (avx2 or avx512): using %s\n", isa, v512_ ? "AVX-512 VNNI" : "AVX2");
        }
    }
    if (threads <= 0) threads = getenv("Q4_CPU_THREADS") ? atoi(getenv("Q4_CPU_THREADS")) : 0;
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuMoe::~CpuMoe() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto & t : workers_) t.join();
}

void CpuMoe::worker() {
    uint32_t seen = 0;
    for (;;) {
        // spin a little (the next layer's job comes within ~0.3 ms while decoding), then sleep
        uint32_t g;
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 400000) _mm_pause();  // ~several ms: decode layers come every ~0.3 ms
            else gen_.wait(seen);
        }
        seen = g;
        if (stop_) return;
        for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMoe::parallel(int n, const std::function<void(int, int)> & fn) {
    job_ = fn;
    job_n_ = n;
    job_chunk_ = 1;
    next_ = 0;
    done_ = 0;
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void CpuMoe::run(const Layer & L, int n, const int32_t * ids, const float * w, int ldw, int T, const float * x, float * y) {
    const int D = L.D, FF = L.FF;
    std::fill(y, y + (size_t) T * D, 0.0f);
    if (n <= 0) return;
    // the tokens each expert serves
    int tl[64][4], ntl[64];
    for (int j = 0; j < n; ++j) {
        ntl[j] = 0;
        for (int t = 0; t < T; ++t)
            if (w[j * ldw + t] != 0.0f) tl[j][ntl[j]++] = t;
    }
    xq_.resize((size_t) T * D);
    xd_.resize((size_t) T * D / 32);
    xb_.resize((size_t) T * D / 16);
    xb32_.resize((size_t) T * D / 32);
    xfs_.resize((size_t) T * D / 32);
    xds_.resize((size_t) T * D / 16);
    for (int t = 0; t < T; ++t)
        quant_k(x + (size_t) t * D, D, xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32, xb_.data() + (size_t) t * D / 16,
                xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32, xds_.data() + (size_t) t * D / 16);
    act_.resize((size_t) n * T * FF);
    static const bool tprof = getenv("Q4_CPU_TPROF") != nullptr;
    static double tg = 0, td = 0;
    static int np = 0;
    const auto p0 = std::chrono::steady_clock::now();
    // gate-up: (expert, 16 rows) chunks
    constexpr int RC = 16;
    const int gch = FF / RC;
    parallel(n * gch, [&](int b, int e) {
        for (int c = b; c < e; ++c) {
            const int j = c / gch, r0 = (c % gch) * RC, ex = ids[j], nt = ntl[j];
            const uint8_t * g = L.g + (size_t) ex * L.gs, * u = L.u + (size_t) ex * L.us;
            XK xk[4];
            for (int k = 0; k < nt; ++k) {
                const int t = tl[j][k];
                xk[k] = {xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32, xb_.data() + (size_t) t * D / 16,
                         xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32, xds_.data() + (size_t) t * D / 16};
            }
            for (int r = r0; r < r0 + RC; ++r) {
                float gv[4] = {}, uv[4] = {};
                if (old_ || (L.gfmt != Q4_KE && L.gfmt != Q5_KE)) {
                    row_dot_isa(v512_, L.gfmt, g, FF, D, r, nt, xk, gv);
                    row_dot_isa(v512_, L.gfmt, u, FF, D, r, nt, xk, uv);
                } else {
                    rows2_isa(v512_, L.gfmt, g, u, FF, D, r, r, nt, xk, gv, uv);
                }
                for (int k = 0; k < nt; ++k) act_[((size_t) j * T + tl[j][k]) * FF + r] = gv[k] / (1.0f + std::exp(-gv[k])) * uv[k];
            }
        }
    });
    const auto p1 = std::chrono::steady_clock::now();
    aq_.resize((size_t) n * T * FF);
    ad_.resize((size_t) n * T * FF / 32);
    ab_.resize((size_t) n * T * FF / 16);
    ab32_.resize((size_t) n * T * FF / 32);
    afs_.resize((size_t) n * T * FF / 32);
    ads_.resize((size_t) n * T * FF / 16);
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < ntl[j]; ++k) {
            const size_t row = (size_t) j * T + tl[j][k];
            quant_k(act_.data() + row * FF, FF, aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16,
                    ab32_.data() + row * FF / 32, afs_.data() + row * FF / 32, ads_.data() + row * FF / 16);
        }
    // down: 32-row chunks of the output, every expert's row for every token it serves
    constexpr int DC = 32;
    parallel(D / DC, [&](int b, int e) {
        if (!old_ && (L.dfmt == Q6_KE || L.dfmt == Q5_KE || L.dfmt == Q4_KE)) {
            for (int c = b; c < e; ++c)
                for (int i = c * DC; i < (c + 1) * DC; i += 2) {
                    float acc0[4] = {}, acc1[4] = {};
                    for (int j = 0; j < n; ++j) {
                        const int nt = ntl[j];
                        XK xk[4];
                        for (int k = 0; k < nt; ++k) {
                            const size_t row = (size_t) j * T + tl[j][k];
                            xk[k] = {aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16, ab32_.data() + row * FF / 32,
                                     afs_.data() + row * FF / 32, ads_.data() + row * FF / 16};
                        }
                        float v0[4] = {}, v1[4] = {};
                        const uint8_t * dm = L.d + (size_t) ids[j] * L.ds;
                        rows2_isa(v512_, L.dfmt, dm, dm, D, FF, i, i + 1, nt, xk, v0, v1);
                        for (int k = 0; k < nt; ++k) {
                            const float wt = w[j * ldw + tl[j][k]];
                            acc0[tl[j][k]] += wt * v0[k];
                            acc1[tl[j][k]] += wt * v1[k];
                        }
                    }
                    for (int t = 0; t < T; ++t) {
                        y[(size_t) t * D + i] = acc0[t];
                        y[(size_t) t * D + i + 1] = acc1[t];
                    }
                }
            return;
        }
        for (int c = b; c < e; ++c)
            for (int i = c * DC; i < (c + 1) * DC; ++i) {
                float acc[4] = {};
                for (int j = 0; j < n; ++j) {
                    const int nt = ntl[j];
                    XK xk[4];
                    for (int k = 0; k < nt; ++k) {
                        const size_t row = (size_t) j * T + tl[j][k];
                        xk[k] = {aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16, ab32_.data() + row * FF / 32,
                                 afs_.data() + row * FF / 32, ads_.data() + row * FF / 16};
                    }
                    float v[4] = {};
                    row_dot_isa(v512_, L.dfmt, L.d + (size_t) ids[j] * L.ds, D, FF, i, nt, xk, v);
                    for (int k = 0; k < nt; ++k) acc[tl[j][k]] += w[j * ldw + tl[j][k]] * v[k];
                }
                for (int t = 0; t < T; ++t) y[(size_t) t * D + i] = acc[t];
            }
    });
    if (tprof) {
        const auto p2 = std::chrono::steady_clock::now();
        tg += std::chrono::duration<double, std::micro>(p1 - p0).count();
        td += std::chrono::duration<double, std::micro>(p2 - p1).count();
        if (++np % 200 == 0) {
            std::fprintf(stderr, "cpu moe phases: gate-up %.1f us, down %.1f us\n", tg / 200, td / 200);
            tg = td = 0;
        }
    }
}

}  // namespace ink::qwen4
