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

// ---- AVX2

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// signed int8 dot of 32 bytes -> 8 int32 (pairs summed: lanes 0-3 = bytes 0-15, lanes 4-7 = bytes 16-31)
__attribute__((target("avx2,fma"))) inline __m256i dot32(__m256i w, __m256i x) {
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}

__attribute__((target("avx2,fma"))) float dot_nvfp4_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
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

__attribute__((target("avx2,fma"))) float dot_q8_avx2(const W & w, size_t row, int cols, const int8_t * xq, const float * xd) {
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

// ---- multi-vector dots: one weight row against m <= 8 int8 vectors (xs[j], xds[j]); the row is decoded once

void mdot_nvfp4_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_nvfp4_scalar(w, row, cols, xs[j], xds[j]);
}
void mdot_q8_scalar(const W & w, size_t row, int cols, int m, const int8_t * const * xs, const float * const * xds, float * out) {
    for (int j = 0; j < m; ++j) out[j] = dot_q8_scalar(w, row, cols, xs[j], xds[j]);
}

// The token count is a template parameter so the accumulators live in registers (a runtime-indexed array of
// __m256 spills to the stack every step: the prototype paid almost a whole single-token pass per extra token).
// NVFP4 against M tokens whose int8 activations were shifted to unsigned (xu = xq + 128): maddubs(xu, w) needs no
// per-token sign trick; the shift adds 128 * (sum of the weights), subtracted per 4-byte lane (computed once per
// weight block, shared by all M tokens). No int16 saturation: |w| <= 12, so a pair is at most 2 * 255 * 12.
template <int M>
__attribute__((target("avx2,fma"))) inline void mdot_nvfp4_m(const uint8_t * v, const uint8_t * a, int cols, const int8_t * const * xs,
                                                           const float * const * xds, float * out) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) tables::kvalues_fp4);
    const __m256i lut = _mm256_set_m128i(lut128, lut128);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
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
        const __m256i corr = _mm256_madd_epi16(_mm256_maddubs_epi16(u128, wv), ones);
        const __m256 sc = _mm256_set_m128(_mm_set1_ps(g_ue4m3[a[4 * b + 2 * h + 1]]), _mm_set1_ps(g_ue4m3[a[4 * b + 2 * h]]));
#pragma GCC unroll 8
        for (int j = 0; j < M; ++j) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * c));
            const __m256i p = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones), corr);
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(sc, _mm256_broadcast_ss(xd[j] + c)), acc[j]);
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

__attribute__((target("avx2,fma"))) void mdot_nvfp4_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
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
__attribute__((target("avx2,fma"))) inline void mdot_q8_m(const uint8_t * v, const uint8_t * a, int cols, const int8_t * const * xs,
                                                         const float * const * xds, float * out) {
    const __m256i ones = _mm256_set1_epi16(1);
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
        const __m256i ws = _mm256_sign_epi8(wv, wv);
        const __m256 d = _mm256_set1_ps(h2f(a + 2 * b));
#pragma GCC unroll 8
        for (int j = 0; j < M; ++j) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[j] + 32 * b));
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ws, _mm256_sign_epi8(xv, wv)), ones);
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_mul_ps(d, _mm256_broadcast_ss(xd[j] + b)), acc[j]);
        }
    }
    for (int j = 0; j < M; ++j) out[j] = hsum(acc[j]);
}

__attribute__((target("avx2,fma"))) void mdot_q8_avx2(const W & w, size_t row, int cols, int m, const int8_t * const * xs,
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

using MDotFn = void (*)(const W &, size_t, int, int, const int8_t * const *, const float * const *, float *);
MDotFn mpick(uint32_t ktype, bool avx2) {
    if (ktype == q::NVFP4R) return avx2 ? mdot_nvfp4_avx2 : mdot_nvfp4_scalar;
    if (ktype == q::Q8_0R) return avx2 ? mdot_q8_avx2 : mdot_q8_scalar;
    throw std::runtime_error("cpu experts: unsupported format");
}

using DotFn = float (*)(const W &, size_t, int, const int8_t *, const float *);
DotFn pick(uint32_t ktype, bool avx2) {
    if (ktype == q::NVFP4R) return avx2 ? dot_nvfp4_avx2 : dot_nvfp4_scalar;
    if (ktype == q::Q8_0R) return avx2 ? dot_q8_avx2 : dot_q8_scalar;
    throw std::runtime_error("cpu experts: unsupported format");
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

bool CpuExperts::supports(uint32_t ktype) { return ktype == q::NVFP4R || ktype == q::Q8_0R; }

CpuExperts::CpuExperts(int threads) {
    avx2_ = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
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
    const DotFn gdot = pick(gu.ktype, avx2_), ddot = pick(dn.ktype, avx2_);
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
    const MDotFn gdot = mpick(gu.ktype, avx2_), ddot = mpick(dn.ktype, avx2_);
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
