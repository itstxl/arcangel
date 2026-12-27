#include "mistral5_cpu.h"
#include "quant.h"

#include <immintrin.h>
#ifdef _WIN32
#include "compat_win.h"
#endif
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <vector>

namespace ink::mistral5 {

bool cpu_supported(uint32_t up, uint32_t down) {
    auto iq = [](uint32_t t) { return t == q::IQ2_S || t == q::IQ3_S || t == q::IQ2_XXS; };
    return iq(up) && iq(down) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

namespace {

// The CPU reads GGUF codebooks directly. Expand eight magnitudes and their
// sign bits at once, avoiding a temporary float copy of the matrix.
template<uint32_t T>
__attribute__((target("avx2,fma,f16c")))
void matvec(const uint8_t * p, int rows, int cols, const float * x, float * y) {
    const auto mask = _mm256_setr_epi32(1,2,4,8,16,32,64,128);
    for (int row = 0; row < rows; ++row) {
        __m256 acc = _mm256_setzero_ps();
        for (int block = 0; block < cols; block += 256, p += q::shape(T).bytes) {
            const float d = _cvtsh_ss(q::rd16(p));
            for (int c = 0; c < 8; ++c) {
                const unsigned hi = T == q::IQ2_XXS ? 0 : p[66 + c];
                // IQ2_XXS: per 32 values, four 8-bit grid indices, then four 7-bit sign fields and a 4-bit scale.
                const uint32_t a0 = T == q::IQ2_XXS ? q::rd32(p + 2 + 8 * c) : 0;
                const uint32_t a1 = T == q::IQ2_XXS ? q::rd32(p + 6 + 8 * c) : 0;
                for (int k = 0; k < 4; ++k) {
                    const int idx = c * 4 + k;
                    uint64_t grid;
                    float scale;
                    unsigned sign_bits;
                    if constexpr (T == q::IQ2_XXS) {
                        grid = tables::iq2xxs_grid[(a0 >> (8 * k)) & 0xFF];
                        scale = d * (0.5f + (float) (a1 >> 28)) * 0.25f;
                        sign_bits = q::ksign8((a1 >> (7 * k)) & 127);
                    } else if constexpr (T == q::IQ2_S) {
                        grid = tables::iq2s_grid[p[2 + idx] | (((hi >> (2 * k)) & 3) << 8)];
                        scale = d * 0.25f * (0.5f + ((p[74 + c] >> (4 * (k / 2))) & 15));
                        sign_bits = p[34 + idx];
                    } else {
                        const auto * low = p + 2 + 2 * idx;
                        const unsigned bits = hi >> (2 * k);
                        grid = tables::iq3s_grid[low[0] | ((bits & 1) << 8)] |
                               (uint64_t) tables::iq3s_grid[low[1] | ((bits & 2) << 7)] << 32;
                        scale = d * (1 + 2 * ((p[106 + c / 2] >> (4 * (c % 2))) & 15));
                        sign_bits = p[74 + idx];
                    }
                    const auto signs = _mm256_set1_epi32((int) sign_bits);
                    const auto neg = _mm256_cmpeq_epi32(_mm256_and_si256(signs, mask), mask);
                    const auto mag = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(grid));
                    const auto values = _mm256_sub_epi32(_mm256_xor_si256(mag, neg), neg);
                    const auto w = _mm256_mul_ps(_mm256_cvtepi32_ps(values), _mm256_set1_ps(scale));
                    acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + block + idx * 8), acc);
                }
            }
        }
        auto sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        sum = _mm_hadd_ps(sum, sum);
        y[row] = _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
    }
}

}  // namespace

void cpu_expert(const uint8_t * up, uint32_t up_type, const uint8_t * down, uint32_t down_type,
                int latent, int hidden, const float * input, float * output) {
    thread_local std::vector<float> scratch;
    scratch.resize(hidden);
    auto project = [](uint32_t type) {
        return type == q::IQ2_S ? matvec<q::IQ2_S> : type == q::IQ2_XXS ? matvec<q::IQ2_XXS> : matvec<q::IQ3_S>;
    };
    project(up_type)(up, hidden, latent, input, scratch.data());
    for (auto & v : scratch) v = relu_square(v);
    project(down_type)(down, latent, hidden, scratch.data(), output);
}


// ---- column formats ----

uint32_t columns_of(uint32_t type) { return type == q::IQ2_XXS ? iq2_columns : type == q::MXFP4 ? mxfp4_columns : type; }
uint32_t rows_of_columns(uint32_t type) {
    return type == iq2_columns ? uint32_t{q::IQ2_XXS} : type == mxfp4_columns ? uint32_t{q::MXFP4} : type;
}

namespace {

// 16 rows of 16 bytes at `from` (stride `fs`) -> 16 columns at `to` (stride 256)
inline void transpose16(const uint8_t * from, size_t fs, uint8_t * to) {
    __m128i a[16], b[16];
    for (int i = 0; i < 16; ++i) a[i] = _mm_loadu_si128((const __m128i *) (from + fs * i));
    for (int step = 0; step < 4; ++step) {  // four perfect shuffles
        for (int i = 0; i < 8; ++i) {
            b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]);
            b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
        }
        std::memcpy(a, b, sizeof a);
    }
    for (int i = 0; i < 16; ++i) _mm_storeu_si128((__m128i *) (to + 256 * i), a[i]);
}

}  // namespace

__attribute__((target("avx2,fma,f16c"))) float q8_dot(const uint8_t * row, const float * x, int cols) {
    __m256 sum = _mm256_setzero_ps();
    for (int b = 0; b < cols / 32; ++b, row += 34, x += 32) {
        __m256 part = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8)
            part = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (row + 2 + i)))),
                                   _mm256_loadu_ps(x + i), part);
        uint16_t d;
        std::memcpy(&d, row, 2);
        sum = _mm256_fmadd_ps(part, _mm256_set1_ps(_cvtsh_ss(d)), sum);
    }
    alignas(32) float v[8];
    _mm256_store_ps(v, sum);
    return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
}

void to_columns(uint32_t type, const uint8_t * from, uint8_t * to, int cols, int rows) {
    alignas(64) uint8_t lines[16][64];
    if (type == q::IQ2_XXS) {
        const size_t rb = (size_t) cols / 256 * 66;
        for (int tile = 0; tile < rows; tile += 256)
            for (int sb = 0; sb < cols / 256; ++sb, to += 512 + 8 * 2048)
                for (int r = 0; r < 256; r += 16) {
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t * p = from + (tile + r + i) * rb + (size_t) sb * 66;
                        std::memcpy(to + 2 * (r + i), p, 2);
                        for (int c = 0; c < 8; ++c) {
                            const uint32_t a = q::rd32(p + 6 + 8 * c);
                            const uint32_t s = (a & 0x7F) | ((a << 1) & 0x7F00) | ((a << 2) & 0x7F0000) | ((a << 3) & 0x7F000000) |
                                               ((a >> 21) & 0x80) | ((a >> 14) & 0x8000) | ((a >> 7) & 0x800000) | (a & 0x80000000u);
                            std::memcpy(lines[i] + 8 * c, p + 2 + 8 * c, 4);
                            std::memcpy(lines[i] + 8 * c + 4, &s, 4);
                        }
                    }
                    for (int k = 0; k < 64; k += 16) transpose16(lines[0] + k, 64, to + 512 + 256 * k + r);
                }
    } else if (type == q::MXFP4) {
        const size_t rb = (size_t) cols / 32 * 17;
        for (int tile = 0; tile < rows; tile += 256)
            for (int b = 0; b < cols / 32; ++b, to += 17 * 256) {
                const uint8_t * p = from + tile * rb + (size_t) b * 17;
                for (int r = 0; r < 256; ++r) to[r] = p[r * rb];
                for (int r = 0; r < 256; r += 16) transpose16(p + 1 + r * rb, rb, to + 256 + r);
            }
    } else throw std::invalid_argument("mistral5: no column format for type " + std::to_string(type));
}


// ---- int8 path (CpuExperts) ----

namespace {

// 7 stored sign bits -> 8 bytes of +1 / -1 (the 8th sign makes the parity even), for _mm256_sign_epi8
struct SignTable {
    uint64_t v[128];
    SignTable() {
        for (uint32_t s = 0; s < 128; ++s) {
            const uint32_t b = q::ksign8(s);
            uint64_t m = 0;
            for (int i = 0; i < 8; ++i) m |= (uint64_t) ((b >> i) & 1 ? 0xFF : 0x01) << (8 * i);
            v[s] = m;
        }
    }
};
const SignTable signs;

// int8 per 32 values with a float scale, as quantize_blocks on the GPU (activate: the squared ReLU first)
void quant32(const float * x, int n, int8_t * q8, float * d, bool activate) {
    for (int b = 0; b < n / 32; ++b) {
        float v[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = activate ? relu_square(x[32 * b + i]) : x[32 * b + i];
            amax = std::max(amax, std::fabs(v[i]));
        }
        const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
        for (int i = 0; i < 32; ++i) q8[32 * b + i] = (int8_t) std::round(v[i] * is);
        d[b] = s;
    }
}

__attribute__((target("avx2,fma"))) inline float hsum(__m256 a) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// rows [r0, r1) of an IQ2_XXS matrix (cols values a row) against NT int8 vectors xq[t] (stride xs values, scales
// xd[t] per 32): y[t][r] (stride ys)
template<int NT>
__attribute__((target("avx2,fma,f16c")))
void iq2xxs_rows(const uint8_t * w, int cols, int r0, int r1, const int8_t * const * xq, const float * const * xd,
                 float * const * y) {
    const size_t rb = (size_t) cols / 256 * 66;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int sb = 0; sb < cols / 256; ++sb, p += 66) {
            const float d = _cvtsh_ss(q::rd16(p)) * 0.25f;
            for (int c = 0; c < 8; ++c) {
                const uint32_t a0 = q::rd32(p + 2 + 8 * c), a1 = q::rd32(p + 6 + 8 * c);
                const __m256i g = _mm256_set_epi64x((long long) tables::iq2xxs_grid[a0 >> 24], (long long) tables::iq2xxs_grid[(a0 >> 16) & 255],
                                                    (long long) tables::iq2xxs_grid[(a0 >> 8) & 255], (long long) tables::iq2xxs_grid[a0 & 255]);
                const __m256i sg = _mm256_set_epi64x((long long) signs.v[(a1 >> 21) & 127], (long long) signs.v[(a1 >> 14) & 127],
                                                     (long long) signs.v[(a1 >> 7) & 127], (long long) signs.v[a1 & 127]);
                const float f = d * (0.5f + (float) (a1 >> 28));
                const int blk = sb * 8 + c;
                for (int t = 0; t < NT; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (xq[t] + 32 * blk));
                    const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(xv, sg)), ones);
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(f * xd[t][blk]), acc[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) y[t][r - r0] = hsum(acc[t]);
    }
}

// MXFP4 blocks have 16 low nibbles followed by 16 high nibbles. The integer
// magnitudes fit maddubs and the signs are applied to the activations.
template<int NT>
__attribute__((target("avx2,fma,f16c")))
void mxfp4_rows(const uint8_t * w, int cols, int r0, int r1, const int8_t * const * xq, const float * const * xd,
                 float * const * y) {
    const size_t rb = (size_t) cols / 32 * 17;
    const __m128i lut = _mm_loadu_si128((const __m128i *) tables::kvalues_fp4);
    const __m128i nibble = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[NT];
        for (auto & a : acc) a = _mm256_setzero_ps();
        for (int b = 0; b < cols / 32; ++b, p += 17) {
            const __m128i v = _mm_loadu_si128((const __m128i *) (p + 1));
            const auto lo = _mm_shuffle_epi8(lut, _mm_and_si128(v, nibble));
            const auto hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(v, 4), nibble));
            const __m256i weights = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const __m256i magnitude = _mm256_abs_epi8(weights);
            const float scale = q::e8m0_half(p[0]);
            for (int t = 0; t < NT; ++t) {
                const auto x = _mm256_loadu_si256((const __m256i *) (xq[t] + 32 * b));
                const auto signed_x = _mm256_sign_epi8(x, weights);
                const auto dot = _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, signed_x), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(scale * xd[t][b]), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) y[t][r - r0] = hsum(acc[t]);
    }
}

// Q2_K superblocks: scales[16] (4-bit scale, 4-bit min), qs[64], d, dmin. 32 values share a run of 32 bytes' bit pair.
template<int NT>
__attribute__((target("avx2,fma,f16c")))
void q2k_rows(const uint8_t * w, int cols, int r0, int r1, const int8_t * const * xq, const float * const * xd,
              float * const * y) {
    const size_t rb = (size_t) cols / 256 * 84;
    const __m256i ones = _mm256_set1_epi16(1), bytes = _mm256_set1_epi8(1), low = _mm256_set1_epi8(3);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[NT];
        for (auto & a : acc) a = _mm256_setzero_ps();
        for (int sb = 0; sb < cols / 256; ++sb, p += 84) {
            const float d = _cvtsh_ss(q::rd16(p + 80)), dmin = _cvtsh_ss(q::rd16(p + 82));
            for (int c = 0; c < 8; ++c) {
                const __m256i raw = _mm256_loadu_si256((const __m256i *) (p + 16 + 32 * (c / 4)));
                const __m256i v = _mm256_and_si256(_mm256_srl_epi16(raw, _mm_cvtsi32_si128(2 * (c % 4))), low);
                const uint8_t s0 = p[2 * c], s1 = p[2 * c + 1];
                const __m256 scale = _mm256_set_m128(_mm_set1_ps(d * (s1 & 15)), _mm_set1_ps(d * (s0 & 15)));
                const __m256 lows = _mm256_set_m128(_mm_set1_ps(dmin * (s1 >> 4)), _mm_set1_ps(dmin * (s0 >> 4)));
                for (int t = 0; t < NT; ++t) {
                    const __m256i x = _mm256_loadu_si256((const __m256i *) (xq[t] + 256 * sb + 32 * c));
                    const __m256 dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(v, x), ones));
                    const __m256 sum = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(bytes, x), ones));
                    acc[t] = _mm256_fmadd_ps(_mm256_fmsub_ps(dot, scale, _mm256_mul_ps(sum, lows)),
                                             _mm256_set1_ps(xd[t][8 * sb + c]), acc[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) y[t][r - r0] = hsum(acc[t]);
    }
}

// ---- down by columns ----
// 64 rows (part `part` of a 256-row tile at w) against one int8 vector: y[64]. Only the planes of non-zero activations are
// read, and prefetched a few blocks ahead: the gaps defeat the hardware's prefetcher.

struct ColumnTables {
    alignas(32) uint8_t level[8][4][32];  // [position][index bits 4-5][index bits 0-3]: 2-bit magnitudes, a pair a value of bits 6-7
    alignas(32) uint8_t pick[4][32], low[32], high[32], parity[32], parity3[32];
    ColumnTables() {
        for (int p = 0; p < 8; ++p)
            for (int j = 0; j < 4; ++j)
                for (int n = 0; n < 16; ++n) {
                    int v = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int m = (tables::iq2xxs_grid[((4 * j + k) << 4) | n] >> (8 * p)) & 255;
                        v |= (m == 8 ? 1 : m == 25 ? 2 : 3) << (2 * k);
                    }
                    level[p][j][n] = level[p][j][n + 16] = (uint8_t) v;
                }
        constexpr uint8_t magnitude[4] = {0, 8, 25, 43};
        for (int n = 0; n < 16; ++n) {
            for (int j = 0; j < 4; ++j) pick[j][n] = pick[j][n + 16] = n >> 2 == j ? (uint8_t) (3 << (2 * (n & 3))) : 0;
            low[n] = low[n + 16] = high[n] = high[n + 16] = magnitude[n & 3 ? n & 3 : n >> 2];
            parity[n] = parity[n + 16] = __builtin_popcount(n) & 1 ? 0x80 : 0;
            parity3[n] = parity3[n + 16] = __builtin_popcount(n & 7) & 1 ? 0x80 : 0;
        }
    }
};
const ColumnTables columns;

#define COLUMN_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) inline
COLUMN_INLINE __m256i load256(const void * p) { return _mm256_load_si256((const __m256i *) p); }
COLUMN_INLINE uint32_t nonzero32(const int8_t * x) {
    return ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *) x), _mm256_setzero_si256()));
}
// Four vectors in unpack order (rows 0-3 | 16-19, 4-7 | 20-23, ...) -> row order
COLUMN_INLINE void row_order(const __m256 * s, __m256 * r) {
    r[0] = _mm256_permute2f128_ps(s[0], s[1], 0x20), r[1] = _mm256_permute2f128_ps(s[2], s[3], 0x20);
    r[2] = _mm256_permute2f128_ps(s[0], s[1], 0x31), r[3] = _mm256_permute2f128_ps(s[2], s[3], 0x31);
}

__attribute__((target("avx2,fma,f16c")))
void iq2_columns64(const uint8_t * w, int part, int cols, const int8_t * xq, const float * xd, float * y) {
    constexpr int ahead = 4, stride = 16896;
    const __m256i nibble = _mm256_set1_epi8(15), zero = _mm256_setzero_si256();
    const auto block_at = [&](int b) { return w + (size_t) (b / 8) * stride + 512 + 2048 * (b % 8) + 64 * part; };
    __m256 acc[8];
    for (auto & a : acc) a = _mm256_setzero_ps();
    for (int sb = 0; sb < cols / 256; ++sb) {
        __m256 sum[8];
        for (auto & a : sum) a = _mm256_setzero_ps();
        bool any = false;
        for (int b = 8 * sb; b < 8 * sb + 8; ++b) {
            if (b + ahead < cols / 32) {
                if (const uint32_t next = nonzero32(xq + 32 * (b + ahead))) {
                    const uint8_t * p = block_at(b + ahead);
                    for (int g = 0; g < 4; ++g) {
                        if ((next >> (8 * g)) & 255) _mm_prefetch((const char *) p + 256 * g, _MM_HINT_T0);
                        _mm_prefetch((const char *) p + 1024 + 256 * g, _MM_HINT_T0);
                    }
                }
            }
            const int8_t * x = xq + 32 * b;
            const uint32_t live = nonzero32(x);
            if (!live) continue;
            any = true;
            const uint8_t * planes = block_at(b);
            const __m256 scale_x = _mm256_set1_ps(xd[b]);
            for (int h = 0; h < 2; ++h) {  // 32 rows
                const uint8_t * index = planes + 32 * h, * bits = index + 1024;
                __m256i scale = _mm256_set1_epi8(1);  // 2 s + 1, s's bits on the four groups' signs
                scale = _mm256_add_epi8(scale, _mm256_and_si256(_mm256_srli_epi16(load256(bits), 6), _mm256_set1_epi8(2)));
                scale = _mm256_add_epi8(scale, _mm256_and_si256(_mm256_srli_epi16(load256(bits + 256), 5), _mm256_set1_epi8(4)));
                scale = _mm256_add_epi8(scale, _mm256_and_si256(_mm256_srli_epi16(load256(bits + 512), 4), _mm256_set1_epi8(8)));
                scale = _mm256_add_epi8(scale, _mm256_and_si256(_mm256_srli_epi16(load256(bits + 768), 3), _mm256_set1_epi8(16)));
                const __m256i scale_lo = _mm256_unpacklo_epi8(scale, zero), scale_hi = _mm256_unpackhi_epi8(scale, zero);
                __m256i total[4] = {zero, zero, zero, zero}, lo = zero, hi = zero, held = zero;
                int pairs = 0, held_x = 0;
                bool holding = false;
                const auto flush = [&]() __attribute__((target("avx2,fma,f16c"), always_inline)) {
                    total[0] = _mm256_add_epi32(total[0], _mm256_madd_epi16(_mm256_unpacklo_epi16(lo, zero), _mm256_unpacklo_epi16(scale_lo, zero)));
                    total[1] = _mm256_add_epi32(total[1], _mm256_madd_epi16(_mm256_unpackhi_epi16(lo, zero), _mm256_unpackhi_epi16(scale_lo, zero)));
                    total[2] = _mm256_add_epi32(total[2], _mm256_madd_epi16(_mm256_unpacklo_epi16(hi, zero), _mm256_unpacklo_epi16(scale_hi, zero)));
                    total[3] = _mm256_add_epi32(total[3], _mm256_madd_epi16(_mm256_unpackhi_epi16(hi, zero), _mm256_unpackhi_epi16(scale_hi, zero)));
                    lo = hi = zero;
                    pairs = 0;
                };
                const auto add = [&](__m256i u, __m256i v, int xs) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                    const __m256i f = _mm256_set1_epi16((short) xs);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(f, _mm256_unpacklo_epi8(u, v)));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(f, _mm256_unpackhi_epi8(u, v)));
                    if (++pairs == 3) flush();  // 6 products of 43 * 127 at most
                };
                for (int g = 0; g < 4; ++g) {
                    uint32_t m = (live >> (8 * g)) & 255;
                    if (!m) continue;
                    const __m256i idx = load256(index + 256 * g), sg = load256(bits + 256 * g);
                    const __m256i in = _mm256_and_si256(idx, nibble), top = _mm256_and_si256(_mm256_srli_epi16(idx, 4), nibble);
                    __m256i pick[4];
                    for (int j = 0; j < 4; ++j) pick[j] = _mm256_shuffle_epi8(load256(columns.pick[j]), top);
                    for (; m; m &= m - 1) {
                        const int p = __builtin_ctz(m);
                        const auto level = [&](int j) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                            return _mm256_and_si256(_mm256_shuffle_epi8(load256(columns.level[p][j]), in), pick[j]);
                        };
                        const __m256i v = _mm256_or_si256(_mm256_or_si256(level(0), level(1)), _mm256_or_si256(level(2), level(3)));
                        const __m256i size = _mm256_or_si256(_mm256_shuffle_epi8(load256(columns.low), _mm256_and_si256(v, nibble)),
                                                             _mm256_shuffle_epi8(load256(columns.high), _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble)));
                        __m256i negative;
                        if (p < 7) {
                            const __m256i bit = _mm256_set1_epi8((char) (1 << p));
                            negative = _mm256_cmpeq_epi8(_mm256_and_si256(sg, bit), bit);
                        } else {  // the 8th sign makes the parity even
                            negative = _mm256_cmpgt_epi8(zero, _mm256_xor_si256(
                                _mm256_shuffle_epi8(load256(columns.parity), _mm256_and_si256(sg, nibble)),
                                _mm256_shuffle_epi8(load256(columns.parity3), _mm256_and_si256(_mm256_srli_epi16(sg, 4), nibble))));
                        }
                        int xs = x[8 * g + p];
                        if (xs < 0) xs = -xs, negative = _mm256_xor_si256(negative, _mm256_set1_epi8(-1));
                        const __m256i value = _mm256_sub_epi8(_mm256_xor_si256(size, negative), negative);
                        if (holding) add(held, value, held_x | xs << 8);
                        else held = value, held_x = xs;
                        holding = !holding;
                    }
                }
                if (holding) add(held, zero, held_x);
                if (pairs) flush();
                for (int k = 0; k < 4; ++k) sum[4 * h + k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(total[k]), scale_x, sum[4 * h + k]);
            }
        }
        if (!any) continue;
        const __m128i * d = (const __m128i *) (w + (size_t) sb * stride + 128 * part);
        for (int h = 0; h < 2; ++h) {
            __m256 r[4];
            row_order(sum + 4 * h, r);
            for (int k = 0; k < 4; ++k)
                acc[4 * h + k] = _mm256_fmadd_ps(_mm256_mul_ps(r[k], _mm256_set1_ps(0.125f)), _mm256_cvtph_ps(d[4 * h + k]), acc[4 * h + k]);
        }
    }
    for (int k = 0; k < 8; ++k) _mm256_storeu_ps(y + 8 * k, acc[k]);
}

__attribute__((target("avx2,fma,f16c")))
void mxfp4_columns64(const uint8_t * w, int part, int cols, const int8_t * xq, const float * xd, float * y) {
    constexpr int ahead = 4, stride = 4352;
    const __m256i nibble = _mm256_set1_epi8(15), zero = _mm256_setzero_si256();
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) tables::kvalues_fp4));
    __m256 acc[8];
    for (auto & a : acc) a = _mm256_setzero_ps();
    w += 64 * part;
    for (int b = 0; b < cols / 32; ++b, w += stride) {
        if (b + ahead < cols / 32) {
            const uint8_t * p = w + ahead * stride;
            uint32_t next = nonzero32(xq + 32 * (b + ahead));
            next = (next | next >> 16) & 0xFFFF;
            if (next) _mm_prefetch((const char *) p, _MM_HINT_T0);
            for (; next; next &= next - 1) _mm_prefetch((const char *) p + 256 + 256 * __builtin_ctz(next), _MM_HINT_T0);
        }
        const int8_t * x = xq + 32 * b;
        uint32_t live = nonzero32(x);
        if (!live) continue;
        __m256i half[4] = {zero, zero, zero, zero}, total[8];
        for (auto & t : total) t = zero;
        int pairs = 0;
        const auto flush = [&]() __attribute__((target("avx2,fma,f16c"), always_inline)) {
            for (int k = 0; k < 4; ++k) {
                total[2 * k] = _mm256_add_epi32(total[2 * k], _mm256_srai_epi32(_mm256_unpacklo_epi16(zero, half[k]), 16));
                total[2 * k + 1] = _mm256_add_epi32(total[2 * k + 1], _mm256_srai_epi32(_mm256_unpackhi_epi16(zero, half[k]), 16));
                half[k] = zero;
            }
            pairs = 0;
        };
        while (live) {
            const int j0 = __builtin_ctz(live);
            live &= live - 1;
            const int j1 = live ? __builtin_ctz(live) : -1;
            if (live) live &= live - 1;
            const int x0 = x[j0], x1 = j1 < 0 ? 0 : x[j1];
            const __m256i f = _mm256_set1_epi16((short) (std::abs(x0) | std::abs(x1) << 8));
            for (int h = 0; h < 2; ++h) {
                const auto plane = [&](int j, int sign) __attribute__((target("avx2,fma,f16c"), always_inline)) {
                    __m256i c = load256(w + 256 + 256 * (j & 15) + 32 * h);
                    if (j >> 4) c = _mm256_srli_epi16(c, 4);
                    c = _mm256_shuffle_epi8(values, _mm256_and_si256(c, nibble));
                    return sign < 0 ? _mm256_sub_epi8(zero, c) : c;
                };
                const __m256i u = plane(j0, x0), v = j1 < 0 ? zero : plane(j1, x1);
                half[2 * h] = _mm256_add_epi16(half[2 * h], _mm256_maddubs_epi16(f, _mm256_unpacklo_epi8(u, v)));
                half[2 * h + 1] = _mm256_add_epi16(half[2 * h + 1], _mm256_maddubs_epi16(f, _mm256_unpackhi_epi8(u, v)));
            }
            if (++pairs == 10) flush();  // 20 products of 12 * 127 at most
        }
        if (pairs) flush();
        const __m256 scale_x = _mm256_set1_ps(xd[b] * 0.5f);
        for (int h = 0; h < 2; ++h) {
            __m256 t[4], r[4];
            for (int k = 0; k < 4; ++k) t[k] = _mm256_cvtepi32_ps(total[4 * h + k]);
            row_order(t, r);
            for (int k = 0; k < 4; ++k) {
                const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (w + 32 * h + 8 * k)));
                acc[4 * h + k] = _mm256_fmadd_ps(_mm256_mul_ps(r[k], scale_x), _mm256_castsi256_ps(_mm256_slli_epi32(e, 23)), acc[4 * h + k]);
            }
        }
    }
    for (int k = 0; k < 8; ++k) _mm256_storeu_ps(y + 8 * k, acc[k]);
}
#undef COLUMN_INLINE

// rows [r0, r0 + 64) of a column matrix
void column_rows(uint32_t type, const uint8_t * w, int cols, int r0, const int8_t * xq, const float * xd, float * y) {
    const size_t tile = (size_t) cols / 256 * (type == iq2_columns ? 16896 : 8 * 4352);
    (type == iq2_columns ? iq2_columns64 : mxfp4_columns64)(w + r0 / 256 * tile, r0 % 256 / 64, cols, xq, xd, y);
}

using RowFn = void (*)(const uint8_t *, int, int, int, const int8_t * const *, const float * const *, float * const *);
const RowFn row_fns[CpuExperts::max_tokens] = {iq2xxs_rows<1>, iq2xxs_rows<2>, iq2xxs_rows<3>, iq2xxs_rows<4>,
                                              iq2xxs_rows<5>, iq2xxs_rows<6>, iq2xxs_rows<7>, iq2xxs_rows<8>};

const RowFn mxfp4_fns[CpuExperts::max_tokens] = {mxfp4_rows<1>, mxfp4_rows<2>, mxfp4_rows<3>, mxfp4_rows<4>,
                                               mxfp4_rows<5>, mxfp4_rows<6>, mxfp4_rows<7>, mxfp4_rows<8>};

const RowFn q2k_fns[CpuExperts::max_tokens] = {q2k_rows<1>, q2k_rows<2>, q2k_rows<3>, q2k_rows<4>,
                                               q2k_rows<5>, q2k_rows<6>, q2k_rows<7>, q2k_rows<8>};

const RowFn * rows_of(uint32_t type) { return type == q::MXFP4 ? mxfp4_fns : type == q::Q2_K ? q2k_fns : row_fns; }

}  // namespace

bool CpuExperts::supports(uint32_t up, uint32_t down) {
    const auto known = [](uint32_t t) { return t == q::IQ2_XXS || t == q::Q2_K || t == q::MXFP4; };
    down = rows_of_columns(down);
    return known(up) && known(down) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

CpuExperts::CpuExperts(int threads) {
    if (threads <= 0) threads = getenv("ARCANGEL_MISTRAL5_CPU_THREADS") ? atoi(getenv("ARCANGEL_MISTRAL5_CPU_THREADS")) : 0;
    if (threads <= 0) threads = (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuExperts::~CpuExperts() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto & t : workers_) t.join();
}

void CpuExperts::worker() {
    uint32_t seen = 0;
    for (;;) {
        uint32_t g;
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 400000) _mm_pause();  // a few ms, then sleep
            else gen_.wait(seen);
        }
        seen = g;
        if (stop_) return;
        work();
    }
}

// The items are the unit of completion: a worker the system took off its core delays a job only while it holds one.
// The job stays valid as long as an item is out; a late worker finds the count used up, or items of the next job.
void CpuExperts::work(const std::function<void()> & between) {
    for (;;) {
        const uint64_t t = ticket_.fetch_add(1, std::memory_order_acq_rel);
        const int i = (int) (uint32_t) t, n = (int) (t >> 32);
        if (i >= n) return;
        job_(i, i + 1);
        done_.fetch_add(1, std::memory_order_release);
        if (between) between();
    }
}

void CpuExperts::parallel(int n, const std::function<void(int, int)> & fn, const std::function<void()> & between) {
    job_ = fn;
    done_ = 0;
    ticket_.store((uint64_t) n << 32, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    work(between);
    while (done_.load(std::memory_order_acquire) < n) {
        if (between) between();
        _mm_pause();
    }
}

void CpuExperts::run(const Job * jobs, int n, int T, const float * x, float * y, int latent, int hidden, bool add,
                     const std::function<void()> & between) {
    if (!add) std::fill(y, y + (size_t) T * latent, 0.0f);
    if (n <= 0) return;
    xq_.resize((size_t) T * latent);
    xd_.resize((size_t) T * latent / 32);
    for (int t = 0; t < T; ++t) quant32(x + (size_t) t * latent, latent, xq_.data() + (size_t) t * latent, xd_.data() + (size_t) t * latent / 32, false);
    // the jobs' (expert, token) pairs, in order: pair p's hidden activations at hq_ + p * hidden
    std::vector<int> first(n + 1, 0);
    for (int j = 0; j < n; ++j) first[j + 1] = first[j] + jobs[j].tokens;
    const int pairs = first[n];
    hq_.resize((size_t) pairs * hidden);
    hd_.resize((size_t) pairs * hidden / 32);
    // up + activation + quantization: (expert, 64 rows) items
    constexpr int RU = 64;
    const int uch = hidden / RU;
    parallel(n * uch, [&](int b, int e) {
        float tmp[max_tokens][RU];
        for (int c = b; c < e; ++c) {
            const int j = c / uch, r0 = (c % uch) * RU;
            const Job & J = jobs[j];
            const int8_t * xs[max_tokens];
            const float * ds[max_tokens];
            float * ys[max_tokens];
            for (int k = 0; k < J.tokens; ++k) {
                xs[k] = xq_.data() + (size_t) J.token[k] * latent;
                ds[k] = xd_.data() + (size_t) J.token[k] * latent / 32;
                ys[k] = tmp[k];
            }
            rows_of(J.up_type)[J.tokens - 1](J.up, latent, r0, r0 + RU, xs, ds, ys);
            for (int k = 0; k < J.tokens; ++k) {
                const size_t at = (size_t) (first[j] + k) * hidden + r0;
                quant32(tmp[k], RU, hq_.data() + at, hd_.data() + at / 32, true);
            }
        }
    }, between);
    // down: (expert, 64 output rows) items, a pair's output at parts_ + p * latent, then added up in a fixed order
    constexpr int RD = 64;
    const int dch = latent / RD;
    parts_.resize((size_t) pairs * latent);
    parallel(n * dch, [&](int b, int e) {
        for (int c = b; c < e; ++c) {
            const int j = c / dch, r0 = (c % dch) * RD;
            const Job & J = jobs[j];
            const int8_t * xs[max_tokens];
            const float * ds[max_tokens];
            float * ys[max_tokens];
            for (int k = 0; k < J.tokens; ++k) {
                const size_t at = (size_t) (first[j] + k) * hidden;
                xs[k] = hq_.data() + at;
                ds[k] = hd_.data() + at / 32;
                ys[k] = parts_.data() + (size_t) (first[j] + k) * latent + r0;
            }
            if (rows_of_columns(J.down_type) != J.down_type)
                for (int k = 0; k < J.tokens; ++k) column_rows(J.down_type, J.down, hidden, r0, xs[k], ds[k], ys[k]);
            else rows_of(J.down_type)[J.tokens - 1](J.down, hidden, r0, r0 + RD, xs, ds, ys);
        }
    }, between);
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < jobs[j].tokens; ++k) {
            const float * part = parts_.data() + (size_t) (first[j] + k) * latent;
            float * to = y + (size_t) jobs[j].token[k] * latent;
            for (int i = 0; i < latent; ++i) to[i] += jobs[j].weight[k] * part[i];
        }
}

}  // namespace ink::mistral5
