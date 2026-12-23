#include "mistral5_cpu.h"
#include "quant.h"

#include <immintrin.h>
#include <algorithm>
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
void CpuExperts::work() {
    for (;;) {
        const uint64_t t = ticket_.fetch_add(1, std::memory_order_acq_rel);
        const int i = (int) (uint32_t) t, n = (int) (t >> 32);
        if (i >= n) return;
        job_(i, i + 1);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuExperts::parallel(int n, const std::function<void(int, int)> & fn) {
    job_ = fn;
    done_ = 0;
    ticket_.store((uint64_t) n << 32, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    work();
    while (done_.load(std::memory_order_acquire) < n) _mm_pause();
}

void CpuExperts::run(const Job * jobs, int n, int T, const float * x, float * y, int latent, int hidden, bool add) {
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
    });
    // down: (16 output rows) items over every pair, accumulated in a fixed order
    constexpr int RD = 16;
    parallel(latent / RD, [&](int b, int e) {
        float tmp[max_tokens][RD];
        for (int c = b; c < e; ++c) {
            const int r0 = c * RD;
            for (int j = 0; j < n; ++j) {
                const Job & J = jobs[j];
                const int8_t * xs[max_tokens];
                const float * ds[max_tokens];
                float * ys[max_tokens];
                for (int k = 0; k < J.tokens; ++k) {
                    const size_t at = (size_t) (first[j] + k) * hidden;
                    xs[k] = hq_.data() + at;
                    ds[k] = hd_.data() + at / 32;
                    ys[k] = tmp[k];
                }
                rows_of(J.down_type)[J.tokens - 1](J.down, hidden, r0, r0 + RD, xs, ds, ys);
                for (int k = 0; k < J.tokens; ++k)
                    for (int i = 0; i < RD; ++i) y[(size_t) J.token[k] * latent + r0 + i] += J.weight[k] * tmp[k][i];
            }
        }
    });
}

}  // namespace ink::mistral5
