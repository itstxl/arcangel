// The 256-bit kernels of cpu_experts.cpp (named _avx2 as they were written), included once per ISA (AVX2,
// AVX-VNNI, AVX-VNNI-INT8, AVX-512 VNNI at 256 bits), each time in a namespace of its own with INK_KT (the target
// attribute) and the dot-product steps defined: udot (unsigned bytes . signed bytes: maddubs + madd, or vpdpbusd),
// sw_prep / sw_from / sw_dot (signed weights . signed activations: the sign trick + udot, or vpdpbssd).
// signed int8 dot of 32 bytes -> 8 int32 (lane i = bytes 4i..4i+3: lanes 0-3 = bytes 0-15, lanes 4-7 = bytes 16-31)
INK_KT inline __m256i dot32(__m256i w, __m256i x) { return sw_dot(sw_from(w), x); }

INK_KT float dot_nvfp4_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) tables::kvalues_fp4);
    const __m256i lut = _mm256_set_m128i(lut128, lut128);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int c = 0; c < cols / 32; ++c) {  // 32 values = 2 sub-blocks of 16 = 16 bytes of nibbles
        const int b = c / 2, h = c % 2;
        const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 32 * b + 16 * h));
        const __m128i lo = _mm_and_si128(raw, m4), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        // sub-block 2h: [lo bytes 0-7, hi bytes 0-7]; sub-block 2h+1: [lo bytes 8-15, hi bytes 8-15]
        const __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
        const __m256i wv = _mm256_shuffle_epi8(lut, idx);
        const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * c));
        const __m256 f = _mm256_cvtepi32_ps(dot32(wv, xv));
        const float sa = g_ue4m3[a[4 * b + 2 * h]] * xd[c], sb = g_ue4m3[a[4 * b + 2 * h + 1]] * xd[c];
        acc = _mm256_fmadd_ps(f, _mm256_set_m128(_mm_set1_ps(sb), _mm_set1_ps(sa)), acc);
    }
    return hsum(acc);
}

INK_KT float dot_q8_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 32; ++b) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *) (v + 32 * b));
        const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * b));
        const __m256 f = _mm256_cvtepi32_ps(dot32(wv, xv));
        acc = _mm256_fmadd_ps(f, _mm256_set1_ps(h2f(a + 2 * b) * xd[b]), acc);
    }
    return hsum(acc);
}

INK_KT float dot_q4_kr_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        const uint8_t * qs = v + 128 * b;
        const uint8_t * ab = a + 16 * b;
        for (int g = 0; g < 4; ++g) {
            const __m256i ql = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i w0 = _mm256_and_si256(ql, m4);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
            const int ib0 = 8 * b + 2 * g, ib1 = ib0 + 1;
            const __m256i x0 = _mm256_loadu_si256((const __m256i *) (xq + 32 * ib0));
            const __m256i x1 = _mm256_loadu_si256((const __m256i *) (xq + 32 * ib1));
            const __m256i wd0 = udot(w0, x0);
            const __m256i xs0 = udot(ones8, x0);
            const __m256i wd1 = udot(w1, x1);
            const __m256i xs1 = udot(ones8, x1);
            const float s0 = xd[ib0], s1 = xd[ib1];
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wd0), _mm256_set1_ps(d * (float) ab[4 * g + 0] * s0), acc);
            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xs0), _mm256_set1_ps(dmin * (float) ab[4 * g + 1] * s0), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wd1), _mm256_set1_ps(d * (float) ab[4 * g + 2] * s1), acc);
            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xs1), _mm256_set1_ps(dmin * (float) ab[4 * g + 3] * s1), acc);
        }
    }
    return hsum(acc);
}

INK_KT float dot_q5_0r_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i byte_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80,
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < cols / 32; ++ib) {
        const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 16 * ib));
        const __m128i lo = _mm_and_si128(raw, m4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        const __m256i lo4 = _mm256_set_m128i(hi, lo);
        uint32_t qh_bits;
        std::memcpy(&qh_bits, a + 4 * ib, 4);
        const __m256i qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) qh_bits), byte_shuf);
        const __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), bit_mask), bit16);
        const __m256i wv = _mm256_or_si256(lo4, hi1);
        const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * ib));
        const __m256i wdot = udot(wv, xv);
        const __m256i xsum = udot(ones8, xv);
        const __m256i net = _mm256_sub_epi32(wdot, _mm256_slli_epi32(xsum, 4));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net), _mm256_set1_ps(h2f(a2 + 2 * ib) * xd[ib]), acc);
    }
    return hsum(acc);
}

INK_KT float dot_q5_kr_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i byte_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80,
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 16 * ib));
            const __m128i lo = _mm_and_si128(raw, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
            const __m256i lo4 = _mm256_set_m128i(hi, lo);
            uint32_t qh_bits;
            std::memcpy(&qh_bits, a + 8 * ib, 4);
            const __m256i qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) qh_bits), byte_shuf);
            const __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), bit_mask), bit16);
            const __m256i wv = _mm256_or_si256(lo4, hi1);
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 32 * ib));
            const __m256i wdot = udot(wv, xv);
            const __m256i xsum = udot(ones8, xv);
            const float sc = (float) a[8 * ib + 4], m = (float) a[8 * ib + 5], xs = xd[ib];
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wdot), _mm256_set1_ps(d * sc * xs), acc);
            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xsum), _mm256_set1_ps(dmin * m * xs), acc);
        }
    }
    return hsum(acc);
}

INK_KT float dot_q5_k_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i bit16 = _mm256_set1_epi8(16);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t * blk = v + 176 * b;
        const float d = h2f(blk), dmin = h2f(blk + 2);
        const uint8_t * sc_ptr = blk + 4;
        const __m256i qhv = _mm256_loadu_si256((const __m256i *) (blk + 16));
        const uint8_t * qs = blk + 48;
        for (int chunk = 0; chunk < 8; ++chunk) {
            const int g = chunk / 2, hi = chunk & 1;
            uint8_t sc, m;
            q::scale_min_k4(chunk, sc_ptr, sc, m);
            const __m256i qlv = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i lo4 = _mm256_and_si256(hi ? _mm256_srli_epi16(qlv, 4) : qlv, m4);
            const __m256i um = _mm256_set1_epi8((char) ((hi ? 2 : 1) << (2 * g)));
            const __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, um), um), bit16);
            const __m256i wv = _mm256_or_si256(lo4, hi1);
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq + 256 * b + 32 * chunk));
            const __m256i wdot = udot(wv, xv);
            const __m256i xsum = udot(ones8, xv);
            const float xs = xd[8 * b + chunk];
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wdot), _mm256_set1_ps(d * sc * xs), acc);
            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xsum), _mm256_set1_ps(dmin * m * xs), acc);
        }
    }
    return hsum(acc);
}

void mdot_q5_k_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q5_k_avx2(w, row, cols, xs[j], xds[j]);
}

// The token count is a template parameter so the accumulators live in registers (a runtime-indexed array of
// __m256 spills to the stack every step: the prototype paid almost a whole single-token pass per extra token).
// NVFP4 against M tokens whose int8 activations were shifted to unsigned (xu = xq + 128): maddubs(xu, w) needs no
// per-token sign trick; the shift adds 128 * (sum of the weights), subtracted per 4-byte lane (computed once per
// weight block, shared by all M tokens). No int16 saturation: |w| <= 12, so a pair is at most 2 * 255 * 12.
template <int M>
INK_KT inline void mdot_nvfp4_m(const uint8_t * v, const uint8_t * a, int cols, const int8_t * const * xs,
                                                           const float * const * xds, float * out) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) tables::kvalues_fp4);
    const __m256i lut = _mm256_set_m128i(lut128, lut128);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i u128 = _mm256_set1_epi8((char) 0x80);
    const uint8_t * x[M];
    const float * xd[M];
    __m256 acc[M];
    for (int j = 0; j < M; ++j) {
        x[j] = (const uint8_t *) xs[j];
        xd[j] = xds[j];
        acc[j] = _mm256_setzero_ps();
    }
    for (int c = 0; c < cols / 32; ++c) {
        const int b = c / 2, h = c % 2;
        const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 32 * b + 16 * h));
        const __m128i lo = _mm_and_si128(raw, m4), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        const __m256i wv = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi)));
        const __m256i corr = udot(u128, wv);
        const __m256 sc = _mm256_set_m128(_mm_set1_ps(g_ue4m3[a[4 * b + 2 * h + 1]]), _mm_set1_ps(g_ue4m3[a[4 * b + 2 * h]]));
#pragma GCC unroll 8
        for (int j = 0; j < M; ++j) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * c));
            const __m256i p = _mm256_sub_epi32(udot(xv, wv), corr);
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(sc, _mm256_broadcast_ss(xd[j] + c)), acc[j]);
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

INK_KT void mdot_nvfp4_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
                                                         const float * const * xds, float * out) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    switch (m) {
        case 1: return mdot_nvfp4_m<1>(v, a, cols, xs, xds, out);
        case 2: return mdot_nvfp4_m<2>(v, a, cols, xs, xds, out);
        case 3: return mdot_nvfp4_m<3>(v, a, cols, xs, xds, out);
        case 4: return mdot_nvfp4_m<4>(v, a, cols, xs, xds, out);
        case 5: return mdot_nvfp4_m<5>(v, a, cols, xs, xds, out);
        case 6: return mdot_nvfp4_m<6>(v, a, cols, xs, xds, out);
        case 7: return mdot_nvfp4_m<7>(v, a, cols, xs, xds, out);
        default: return mdot_nvfp4_m<8>(v, a, cols, xs, xds, out);
    }
}

template <int M>
INK_KT inline void mdot_q8_m(const uint8_t * v, const uint8_t * a, int cols, const int8_t * const * xs,
                                                         const float * const * xds, float * out) {
    const int8_t * x[M];
    const float * xd[M];
    __m256 acc[M];
    for (int j = 0; j < M; ++j) {
        x[j] = xs[j];
        xd[j] = xds[j];
        acc[j] = _mm256_setzero_ps();
    }
    for (int b = 0; b < cols / 32; ++b) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *) (v + 32 * b));
        const SW ws = sw_from(wv);
        const __m256 d = _mm256_set1_ps(h2f(a + 2 * b));
#pragma GCC unroll 8
        for (int j = 0; j < M; ++j) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * b));
            const __m256i p = sw_dot(ws, xv);
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(d, _mm256_broadcast_ss(xd[j] + b)), acc[j]);
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

INK_KT void mdot_q8_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
                                                      const float * const * xds, float * out) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    switch (m) {
        case 1: return mdot_q8_m<1>(v, a, cols, xs, xds, out);
        case 2: return mdot_q8_m<2>(v, a, cols, xs, xds, out);
        case 3: return mdot_q8_m<3>(v, a, cols, xs, xds, out);
        case 4: return mdot_q8_m<4>(v, a, cols, xs, xds, out);
        case 5: return mdot_q8_m<5>(v, a, cols, xs, xds, out);
        case 6: return mdot_q8_m<6>(v, a, cols, xs, xds, out);
        case 7: return mdot_q8_m<7>(v, a, cols, xs, xds, out);
        default: return mdot_q8_m<8>(v, a, cols, xs, xds, out);
    }
}

template <int M>
INK_KT inline void mdot_q4_kr_m(const uint8_t * v, const uint8_t * a, const uint8_t * a2, int cols,
                                                             const int8_t * const * xs, const float * const * xds, float * out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const int8_t * x[M];
    const float * xd[M];
    __m256 acc[M];
    for (int j = 0; j < M; ++j) {
        x[j] = xs[j];
        xd[j] = xds[j];
        acc[j] = _mm256_setzero_ps();
    }
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        const uint8_t * qs = v + 128 * b;
        const uint8_t * ab = a + 16 * b;
        for (int g = 0; g < 4; ++g) {
            const __m256i ql = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i w0 = _mm256_and_si256(ql, m4);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
            const int ib0 = 8 * b + 2 * g, ib1 = ib0 + 1;
            const __m256 ds0 = _mm256_set1_ps(d * (float) ab[4 * g + 0]);
            const __m256 dm0 = _mm256_set1_ps(dmin * (float) ab[4 * g + 1]);
            const __m256 ds1 = _mm256_set1_ps(d * (float) ab[4 * g + 2]);
            const __m256 dm1 = _mm256_set1_ps(dmin * (float) ab[4 * g + 3]);
#pragma GCC unroll 8
            for (int j = 0; j < M; ++j) {
                const __m256i x0 = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * ib0));
                const __m256i x1 = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * ib1));
                const __m256 s0 = _mm256_broadcast_ss(xd[j] + ib0);
                const __m256 s1 = _mm256_broadcast_ss(xd[j] + ib1);
                const __m256i wd0 = udot(w0, x0);
                const __m256i xs0 = udot(ones8, x0);
                const __m256i wd1 = udot(w1, x1);
                const __m256i xs1 = udot(ones8, x1);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wd0), _mm256_mul_ps(ds0, s0), acc[j]);
                acc[j] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xs0), _mm256_mul_ps(dm0, s0), acc[j]);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wd1), _mm256_mul_ps(ds1, s1), acc[j]);
                acc[j] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xs1), _mm256_mul_ps(dm1, s1), acc[j]);
            }
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

INK_KT void mdot_q4_kr_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
                                                         const float * const * xds, float * out) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    switch (m) {
        case 1: return mdot_q4_kr_m<1>(v, a, a2, cols, xs, xds, out);
        case 2: return mdot_q4_kr_m<2>(v, a, a2, cols, xs, xds, out);
        case 3: return mdot_q4_kr_m<3>(v, a, a2, cols, xs, xds, out);
        case 4: return mdot_q4_kr_m<4>(v, a, a2, cols, xs, xds, out);
        case 5: return mdot_q4_kr_m<5>(v, a, a2, cols, xs, xds, out);
        case 6: return mdot_q4_kr_m<6>(v, a, a2, cols, xs, xds, out);
        case 7: return mdot_q4_kr_m<7>(v, a, a2, cols, xs, xds, out);
        default: return mdot_q4_kr_m<8>(v, a, a2, cols, xs, xds, out);
    }
}

template <int M>
INK_KT inline void mdot_q5_0r_m(const uint8_t * v, const uint8_t * a, const uint8_t * a2, int cols,
                                                             const int8_t * const * xs, const float * const * xds, float * out) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i byte_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80,
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const int8_t * x[M];
    const float * xd[M];
    __m256 acc[M];
    for (int j = 0; j < M; ++j) {
        x[j] = xs[j];
        xd[j] = xds[j];
        acc[j] = _mm256_setzero_ps();
    }
    for (int ib = 0; ib < cols / 32; ++ib) {
        const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 16 * ib));
        const __m128i lo = _mm_and_si128(raw, m4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
        const __m256i lo4 = _mm256_set_m128i(hi, lo);
        uint32_t qh_bits;
        std::memcpy(&qh_bits, a + 4 * ib, 4);
        const __m256i qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) qh_bits), byte_shuf);
        const __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), bit_mask), bit16);
        const __m256i wv = _mm256_or_si256(lo4, hi1);
        const __m256 d = _mm256_set1_ps(h2f(a2 + 2 * ib));
#pragma GCC unroll 8
        for (int j = 0; j < M; ++j) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * ib));
            const __m256i wdot = udot(wv, xv);
            const __m256i xsum = udot(ones8, xv);
            const __m256i net = _mm256_sub_epi32(wdot, _mm256_slli_epi32(xsum, 4));
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(net), _mm256_mul_ps(d, _mm256_broadcast_ss(xd[j] + ib)), acc[j]);
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

INK_KT void mdot_q5_0r_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
                                                         const float * const * xds, float * out) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    switch (m) {
        case 1: return mdot_q5_0r_m<1>(v, a, a2, cols, xs, xds, out);
        case 2: return mdot_q5_0r_m<2>(v, a, a2, cols, xs, xds, out);
        case 3: return mdot_q5_0r_m<3>(v, a, a2, cols, xs, xds, out);
        case 4: return mdot_q5_0r_m<4>(v, a, a2, cols, xs, xds, out);
        case 5: return mdot_q5_0r_m<5>(v, a, a2, cols, xs, xds, out);
        case 6: return mdot_q5_0r_m<6>(v, a, a2, cols, xs, xds, out);
        case 7: return mdot_q5_0r_m<7>(v, a, a2, cols, xs, xds, out);
        default: return mdot_q5_0r_m<8>(v, a, a2, cols, xs, xds, out);
    }
}

template <int M>
INK_KT inline void mdot_q5_kr_m(const uint8_t * v, const uint8_t * a, const uint8_t * a2, int cols,
                                                             const int8_t * const * xs, const float * const * xds, float * out) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i byte_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80,
        1, 2, 4, 8, 16, 32, 64, (char) 0x80,  1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const int8_t * x[M];
    const float * xd[M];
    __m256 acc[M];
    for (int j = 0; j < M; ++j) {
        x[j] = xs[j];
        xd[j] = xds[j];
        acc[j] = _mm256_setzero_ps();
    }
    for (int b = 0; b < cols / 256; ++b) {
        const float d = h2f(a2 + 4 * b), dmin = h2f(a2 + 4 * b + 2);
        for (int c = 0; c < 8; ++c) {
            const int ib = 8 * b + c;
            const __m128i raw = _mm_loadu_si128((const __m128i *) (v + 16 * ib));
            const __m128i lo = _mm_and_si128(raw, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
            const __m256i lo4 = _mm256_set_m128i(hi, lo);
            uint32_t qh_bits;
            std::memcpy(&qh_bits, a + 8 * ib, 4);
            const __m256i qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) qh_bits), byte_shuf);
            const __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), bit_mask), bit16);
            const __m256i wv = _mm256_or_si256(lo4, hi1);
            const __m256 ds = _mm256_set1_ps(d * (float) a[8 * ib + 4]);
            const __m256 dm = _mm256_set1_ps(dmin * (float) a[8 * ib + 5]);
#pragma GCC unroll 8
            for (int j = 0; j < M; ++j) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * ib));
                const __m256 xs_v = _mm256_broadcast_ss(xd[j] + ib);
                const __m256i wdot = udot(wv, xv);
                const __m256i xsum = udot(ones8, xv);
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wdot), _mm256_mul_ps(ds, xs_v), acc[j]);
                acc[j] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(xsum), _mm256_mul_ps(dm, xs_v), acc[j]);
            }
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

INK_KT void mdot_q5_kr_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
                                                         const float * const * xds, float * out) {
    const uint8_t * v = w.p + row * w.row_bytes;
    const uint8_t * a = w.aux + row * w.aux_row_bytes;
    const uint8_t * a2 = w.aux2 + row * w.aux2_row_bytes;
    switch (m) {
        case 1: return mdot_q5_kr_m<1>(v, a, a2, cols, xs, xds, out);
        case 2: return mdot_q5_kr_m<2>(v, a, a2, cols, xs, xds, out);
        case 3: return mdot_q5_kr_m<3>(v, a, a2, cols, xs, xds, out);
        case 4: return mdot_q5_kr_m<4>(v, a, a2, cols, xs, xds, out);
        case 5: return mdot_q5_kr_m<5>(v, a, a2, cols, xs, xds, out);
        case 6: return mdot_q5_kr_m<6>(v, a, a2, cols, xs, xds, out);
        case 7: return mdot_q5_kr_m<7>(v, a, a2, cols, xs, xds, out);
        default: return mdot_q5_kr_m<8>(v, a, a2, cols, xs, xds, out);
    }
}

// one decode of each of the row's chunks, against M token vectors (signed int8)
template <class V, int M>
INK_KT inline void vdot_m(const W & w, size_t row, int cols, const int8_t * const * xs,
                                                      const float * const * xds, float * out) {
    V dec(w, row);
    __m256 acc[M];
    for (int j = 0; j < M; ++j) acc[j] = _mm256_setzero_ps();
    for (int c = 0; c < cols / 32; ++c) {
        __m256i wu, sm;
        __m256 sc;
        dec.chunk(c, wu, sm, sc);
        const SW sw = sw_prep(wu, sm);
#pragma GCC unroll 8
        for (int j = 0; j < M; ++j) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (xs[j] + 32 * c));
            const __m256i p = sw_dot(sw, xv);
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(sc, _mm256_broadcast_ss(xds[j] + c)), acc[j]);
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

template <class V>
INK_KT float dot_dec_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
    float o;
    vdot_m<V, 1>(w, row, cols, &xq, &xd, &o);
    return o;
}

template <class V>
INK_KT void mdot_dec_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
                                                       const float * const * xds, float * out) {
    switch (m) {
        case 1: return vdot_m<V, 1>(w, row, cols, xs, xds, out);
        case 2: return vdot_m<V, 2>(w, row, cols, xs, xds, out);
        case 3: return vdot_m<V, 3>(w, row, cols, xs, xds, out);
        case 4: return vdot_m<V, 4>(w, row, cols, xs, xds, out);
        case 5: return vdot_m<V, 5>(w, row, cols, xs, xds, out);
        case 6: return vdot_m<V, 6>(w, row, cols, xs, xds, out);
        case 7: return vdot_m<V, 7>(w, row, cols, xs, xds, out);
        default: return vdot_m<V, 8>(w, row, cols, xs, xds, out);
    }
}


// this ISA's kernel for a format (nullptr: none)
inline MDotFn mpick_simd(uint32_t ktype) {
    switch (ktype) {
        case q::Q2_0R: return mdot_dec_avx2<VQ2_0>;
        case q::IQ2_SR: return mdot_dec_avx2<VIQ2_S>;
        case q::IQ2_XXSR: return mdot_dec_avx2<VIQ2_XXS>;
        case q::IQ2_XSR: return mdot_dec_avx2<VIQ2_XS>;
        case q::IQ1_SR: return mdot_dec_avx2<VIQ1_S>;
        case q::NVFP4R: return mdot_nvfp4_avx2;
        case q::Q8_0R: return mdot_q8_avx2;
        case q::Q4_KR: return mdot_q4_kr_avx2;
        case q::Q5_0R: return mdot_q5_0r_avx2;
        case q::Q5_KR: return mdot_q5_kr_avx2;
        case q::Q5_K: return mdot_q5_k_avx2;
        default: return nullptr;
    }
}
inline DotFn pick_simd(uint32_t ktype) {
    switch (ktype) {
        case q::Q2_0R: return dot_dec_avx2<VQ2_0>;
        case q::IQ2_SR: return dot_dec_avx2<VIQ2_S>;
        case q::IQ2_XXSR: return dot_dec_avx2<VIQ2_XXS>;
        case q::IQ2_XSR: return dot_dec_avx2<VIQ2_XS>;
        case q::IQ1_SR: return dot_dec_avx2<VIQ1_S>;
        case q::NVFP4R: return dot_nvfp4_avx2;
        case q::Q8_0R: return dot_q8_avx2;
        case q::Q4_KR: return dot_q4_kr_avx2;
        case q::Q5_0R: return dot_q5_0r_avx2;
        case q::Q5_KR: return dot_q5_kr_avx2;
        case q::Q5_K: return dot_q5_k_avx2;
        default: return nullptr;
    }
}
