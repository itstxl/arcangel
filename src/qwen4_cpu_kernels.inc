// The AVX2 kernels of qwen4_cpu.cpp, included once per 256-bit ISA (AVX2, AVX-VNNI, AVX-VNNI-INT8), each time in a
// namespace of its own with INK_KT (the target attribute) and the dot-product steps defined: sw_prep / sw_from /
// sw_dot (signed weights . signed int8 activations: maddubs + madd with the sign trick, vpdpbusd with it, or vpdpbssd
// without it). The K-quants' int16-scaled dots (madd by the block scale) stay maddubs + madd in every ISA: vpdpbusd
// would still need the madd for the scale, the same two instructions.
// one row of a Q4_KE / Q5_KE matrix (R rows, cols values) . nt activations: out[t] += the dot product. The block
// scales go into the integer multiply-adds; one float product per 256 values.
template <bool Q5, int nt>
INK_KT void row_q45(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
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
INK_KT void row_q6(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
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

template <bool Q5, int nt>
INK_KT void rows2_q45(const uint8_t * m0, const uint8_t * m1, int R, int cols, int r0, int r1, const XK * x,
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
INK_KT void rows2_q6(const uint8_t * mat, int R, int cols, int r0, const XK * x, float * o0, float * o1) {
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

// one row of an IQ4_XSR matrix: [nibbles: R x nb x 16][d, scales_h, scales_l[4]: R x nsb x 8]
template <int nt>
INK_KT void row_iq4_xsr(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * hd = mat + (size_t) R * nb * 16 + (size_t) r * nsb * 8;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tables::kvalues_iq4nl));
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
            const SW w = sw_from(_mm256_shuffle_epi8(lut, nib32(nib + ib * 16)));
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256i p32 = sw_dot(w, xv);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(s * x[t].d[ib]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

// one row of an IQ3_SR matrix: [grid indices: R x nb x 8][signs: R x nb x 4][qh[8] scales[4] d: R x nsb x 14]
template <int nt>
INK_KT void row_iq3_sr(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * gp = mat + (size_t) r * nb * 8;
    const uint8_t * sp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * hd = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 14;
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
            const SW w = sw_prep(wu, signmask32(sg32));
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256i p32 = sw_dot(w, xv);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(s * x[t].d[ib]), acc[t]);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

// one row of an IQ3_XXSR matrix (UD-Q2_K_XL's gate and up): see ksign8 in qwen4_cpu.cpp
template <int nt>
INK_KT void row_iq3_xxsr(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * gp = mat + (size_t) r * nb * 8;
    const uint8_t * sp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * dp = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 2;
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
            const SW w = sw_prep(wu, signmask32(sg32));
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                const __m256i p32 = sw_dot(w, xv);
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
