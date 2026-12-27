// The Qwen3-VL / Qwen4 vision tower on the CPU (AVX2 + FMA): patch embedding, interpolated position table, ViT blocks
// with 2-D rotary positions, 2 x 2 merger. Reference: llama.cpp tools/mtmd/models/qwen3vl.cpp.
#include "vision.h"

#ifdef _WIN32
#include "compat_win.h"
#include <malloc.h>
#endif

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

#define VIS_AVX2 __attribute__((target("avx2,fma,f16c")))

namespace ink::vision {

// Worker threads that sleep between images; run(n, f) calls f(0) .. f(n - 1) on them and on the caller
class Pool {
public:
    explicit Pool(int n) {
        for (int i = 1; i < n; ++i) th_.emplace_back([this] { work(); });
    }
    ~Pool() {
        quit_ = true;
        gen_.fetch_add(1);
        gen_.notify_all();
        for (auto & t : th_) t.join();
    }
    void run(int n, const std::function<void(int)> & f) {
        f_ = &f;
        n_ = n;
        next_ = 0;
        busy_ = (int) th_.size();
        gen_.fetch_add(1);
        gen_.notify_all();
        drain();
        for (int b = busy_.load(); b; b = busy_.load()) busy_.wait(b);
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    void drain() {
        try {
            for (int i; (i = next_.fetch_add(1)) < n_;) (*f_)(i);
        } catch (...) {
            std::lock_guard<std::mutex> l(m_);
            err_ = std::current_exception();
            next_ = n_;
        }
    }
    void work() {
        for (uint32_t seen = 0;;) {
            gen_.wait(seen);
            seen = gen_.load();
            if (quit_) return;
            drain();
            if (busy_.fetch_sub(1) == 1) busy_.notify_one();
        }
    }
    std::vector<std::thread> th_;
    std::atomic<uint32_t> gen_{0};
    std::atomic<int> next_{0}, busy_{0};
    std::atomic<bool> quit_{false};
    const std::function<void(int)> * f_ = nullptr;
    int n_ = 0;
    std::mutex m_;
    std::exception_ptr err_;
};

namespace {

constexpr int NR = 16;  // columns a packed panel

// 64-byte aligned floats: threads write neighbouring panels of a row without sharing cache lines
struct Buf {
#ifdef _WIN32
    // MSVC has no std::aligned_alloc; panels stay 64-byte aligned so neighbouring threads
    // never share a cache line. _aligned_free must pair with the allocator.
    explicit Buf(size_t n) : p((float *) _aligned_malloc((n * sizeof(float) + 63) / 64 * 64, 64)) {
        if (!p) throw std::bad_alloc();
    }
    ~Buf() { _aligned_free(p); }
#else
    explicit Buf(size_t n) : p((float *) std::aligned_alloc(64, (n * sizeof(float) + 63) / 64 * 64)) {
        if (!p) throw std::bad_alloc();
    }
    ~Buf() { std::free(p); }
#endif
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    float * p;
};

// out[r][16] = a[r][k] . panel[k][16] for R rows
template <int R> VIS_AVX2 inline void kernel(const float * a, size_t lda, const float * panel, int k, float * out, size_t ldo) {
    __m256 lo[R], hi[R];
    for (int r = 0; r < R; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
    for (int i = 0; i < k; ++i) {
        const __m256 b0 = _mm256_loadu_ps(panel + (size_t) i * NR), b1 = _mm256_loadu_ps(panel + (size_t) i * NR + 8);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m256 v = _mm256_broadcast_ss(a + (size_t) r * lda + i);
            lo[r] = _mm256_fmadd_ps(v, b0, lo[r]);
            hi[r] = _mm256_fmadd_ps(v, b1, hi[r]);
        }
    }
    for (int r = 0; r < R; ++r) {
        _mm256_storeu_ps(out + (size_t) r * ldo, lo[r]);
        _mm256_storeu_ps(out + (size_t) r * ldo + 8, hi[r]);
    }
}

// n rows of a against one panel
void rows_x_panel(const float * a, size_t lda, int n, const float * panel, int k, float * out, size_t ldo) {
    int r = 0;
    for (; r + 6 <= n; r += 6) kernel<6>(a + (size_t) r * lda, lda, panel, k, out + (size_t) r * ldo, ldo);
    a += (size_t) r * lda;
    out += (size_t) r * ldo;
    switch (n - r) {
        case 1: kernel<1>(a, lda, panel, k, out, ldo); break;
        case 2: kernel<2>(a, lda, panel, k, out, ldo); break;
        case 3: kernel<3>(a, lda, panel, k, out, ldo); break;
        case 4: kernel<4>(a, lda, panel, k, out, ldo); break;
        case 5: kernel<5>(a, lda, panel, k, out, ldo); break;
        default: break;
    }
}

VIS_AVX2 inline __m256 vexp(__m256 x) {  // Cephes expf
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    y = _mm256_add_ps(_mm256_fmadd_ps(y, x2, x), _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

VIS_AVX2 inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

// softmax of n values; the buffer is padded to a multiple of 16 (the padding becomes 0)
VIS_AVX2 void softmax(float * v, int n) {
    const int m = (n + NR - 1) / NR * NR;
    for (int i = n; i < m; ++i) v[i] = -INFINITY;
    __m256 mx = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < m; i += 8) mx = _mm256_max_ps(mx, _mm256_loadu_ps(v + i));
    alignas(32) float t[8];
    _mm256_store_ps(t, mx);
    mx = _mm256_set1_ps(*std::max_element(t, t + 8));
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < m; i += 8) {
        const __m256 e = vexp(_mm256_sub_ps(_mm256_loadu_ps(v + i), mx));
        _mm256_storeu_ps(v + i, e);
        s = _mm256_add_ps(s, e);
    }
    for (int i = n; i < m; ++i) v[i] = 0.0f;  // e^-87 each: nothing in the sum
    const __m256 inv = _mm256_set1_ps(1.0f / hsum(s));
    for (int i = 0; i < m; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), inv));
}

// gelu, tanh form: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) = x (1 - 1 / (e^2u + 1))
VIS_AVX2 void gelu_n(float * p, size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f), c = _mm256_set1_ps(2.0f * 0.79788456080286535588f), a = _mm256_set1_ps(0.044715f);
    alignas(32) float t[8];
    for (size_t i = 0; i < n; i += 8) {
        const size_t m = std::min<size_t>(8, n - i);
        __m256 x;
        if (m == 8) {
            x = _mm256_loadu_ps(p + i);
        } else {
            std::fill(t, t + 8, 0.0f);
            std::copy(p + i, p + n, t);
            x = _mm256_load_ps(t);
        }
        const __m256 u = _mm256_mul_ps(_mm256_mul_ps(c, x), _mm256_fmadd_ps(a, _mm256_mul_ps(x, x), one));
        const __m256 y = _mm256_mul_ps(x, _mm256_sub_ps(one, _mm256_div_ps(one, _mm256_add_ps(vexp(u), one))));
        if (m == 8) {
            _mm256_storeu_ps(p + i, y);
        } else {
            _mm256_store_ps(t, y);
            std::copy(t, t + m, p + i);
        }
    }
}

bool readable(uint32_t t) {
    return t == (uint32_t) GgmlType::F32 || t == (uint32_t) GgmlType::F16 || t == (uint32_t) GgmlType::BF16 || t == (uint32_t) GgmlType::Q8_0;
}

// n values of a tensor row (n a multiple of 32 for Q8_0) as floats
VIS_AVX2 void unpack(uint32_t type, const uint8_t * p, int64_t n, float * o) {
    int64_t i = 0;
    switch ((GgmlType) type) {
        case GgmlType::F32: std::memcpy(o, p, (size_t) n * 4); return;
        case GgmlType::F16:
            for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (p + 2 * i))));
            for (; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                o[i] = _cvtsh_ss(h);
            }
            return;
        case GgmlType::BF16:
            for (; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                const uint32_t u = (uint32_t) h << 16;
                std::memcpy(o + i, &u, 4);
            }
            return;
        case GgmlType::Q8_0:
            for (; i < n; i += 32, p += 34) {
                uint16_t h;
                std::memcpy(&h, p, 2);
                const __m256 d = _mm256_set1_ps(_cvtsh_ss(h));
                for (int j = 0; j < 32; j += 8)
                    _mm256_storeu_ps(o + i + j, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (p + 2 + j))))));
            }
            return;
        default: throw std::runtime_error("vision: unsupported tensor type");
    }
}

}  // namespace

const GgufTensor & Encoder::need(const std::string & name) const {
    const GgufTensor * t = f_->tensor(name);
    if (!t) throw std::runtime_error("mmproj: missing tensor " + name);
    if (!readable(t->type))
        throw std::runtime_error("mmproj: tensor " + name + " has type " + type_info(t->type)->name + "; F32, F16, BF16 and Q8_0 are supported");
    return *t;
}

std::vector<float> Encoder::floats(const std::string & name, int64_t n) const {
    const GgufTensor & t = need(name);
    if (t.n_elements() != n)
        throw std::runtime_error("mmproj: tensor " + name + " has " + std::to_string(t.n_elements()) + " values, expected " + std::to_string(n));
    std::vector<float> v((size_t) n);
    unpack(t.type, t.data, n, v.data());
    return v;
}

Encoder::Linear Encoder::linear(const std::string & name, int in, int out) const {
    Linear l;
    l.w = &need(name + ".weight");
    if (l.w->ne[0] != in || l.w->ne[1] != out || l.w->n_elements() != (int64_t) in * out)
        throw std::runtime_error("mmproj: unexpected shape of " + name + ".weight");
    l.in = in;
    l.out = out;
    l.bias = floats(name + ".bias", out);
    return l;
}

Encoder::Encoder(const std::string & path, int threads) : f_(std::make_unique<GgufFile>(path)) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
        throw std::runtime_error("the image encoder needs a CPU with AVX2, FMA and F16C");
    const GgufFile & f = *f_;
    auto str = [&](const char * k) { return f.find(k) ? f.get(k).s : std::string(); };
    if (str("general.architecture") != "clip") throw std::runtime_error("mmproj: " + path + " is not a clip GGUF");
    const std::string proj = f.find("clip.projector_type") ? str("clip.projector_type") : str("clip.vision.projector_type");
    if (proj != "qwen3vl_merger") throw std::runtime_error("mmproj: projector type '" + proj + "' is not supported (expected qwen3vl_merger)");
    const std::string v = "clip.vision.";
    auto gi = [&](const char * k) { return (int) f.get(v + k).as_int(); };
    patch_ = gi("patch_size");
    n_embd_ = gi("embedding_length");
    n_ff_ = gi("feed_forward_length");
    n_head_ = gi("attention.head_count");
    n_out_ = gi("projection_dim");
    const int n_block = gi("block_count");
    if (f.find(v + "spatial_merge_size")) merge_ = gi("spatial_merge_size");
    eps_ = (float) f.get(v + "attention.layer_norm_epsilon").as_float();
    if (merge_ != 2) throw std::runtime_error("mmproj: spatial_merge_size must be 2");
    if (patch_ < 1 || n_embd_ < 1 || n_ff_ < 1 || n_head_ < 1 || n_out_ < 1 || n_block < 1 || n_embd_ % n_head_ || (n_embd_ / n_head_) % 4)
        throw std::runtime_error("mmproj: bad vision sizes");
    if (const GgufValue * d = f.find(v + "is_deepstack_layers"))
        for (const GgufValue & x : d->arr)
            if (x.b) throw std::runtime_error("mmproj: deepstack layers are not supported (Qwen4's projector has none)");
    const auto & mean = f.get(v + "image_mean").arr;
    const auto & sd = f.get(v + "image_std").arr;
    if (mean.size() != 3 || sd.size() != 3) throw std::runtime_error("mmproj: image_mean / image_std need 3 values");
    for (int c = 0; c < 3; ++c) {
        mean_[c] = (float) mean[c].as_float();
        std_[c] = (float) sd[c].as_float();
        if (!(std_[c] > 0)) throw std::runtime_error("mmproj: image_std must be positive");
    }

    // the temporal pair of patch kernels: an image is two equal frames, so their sum is the kernel
    const int64_t np = (int64_t) patch_ * patch_ * 3;
    patch_w_ = floats("v.patch_embd.weight", np * n_embd_);
    const std::vector<float> w1 = floats("v.patch_embd.weight.1", np * n_embd_);
    for (size_t i = 0; i < w1.size(); ++i) patch_w_[i] += w1[i];
    patch_b_ = floats("v.patch_embd.bias", n_embd_);
    const int64_t n_pos = need("v.position_embd.weight").ne[1];
    side_ = (int) std::lround(std::sqrt((double) n_pos));
    if ((int64_t) side_ * side_ != n_pos) throw std::runtime_error("mmproj: the position table is not square");
    pos_ = floats("v.position_embd.weight", n_pos * n_embd_);
    for (int i = 0; i < n_block; ++i) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        Block k;
        k.ln1_w = floats(b + "ln1.weight", n_embd_);
        k.ln1_b = floats(b + "ln1.bias", n_embd_);
        k.ln2_w = floats(b + "ln2.weight", n_embd_);
        k.ln2_b = floats(b + "ln2.bias", n_embd_);
        k.qkv = linear(b + "attn_qkv", n_embd_, 3 * n_embd_);
        k.proj = linear(b + "attn_out", n_embd_, n_embd_);
        k.up = linear(b + "ffn_up", n_embd_, n_ff_);
        k.down = linear(b + "ffn_down", n_ff_, n_embd_);
        blocks_.push_back(std::move(k));
    }
    post_w_ = floats("v.post_ln.weight", n_embd_);
    post_b_ = floats("v.post_ln.bias", n_embd_);
    mm0_ = linear("mm.0", 4 * n_embd_, 4 * n_embd_);
    mm2_ = linear("mm.2", 4 * n_embd_, n_out_);

    if (threads <= 0) threads = std::max(1, (int) std::thread::hardware_concurrency() / 2);
    pool_ = std::make_unique<Pool>(std::min(threads, 256));
}

Encoder::~Encoder() = default;

void Encoder::run(const Linear & l, const float * x, int n, float * y) {
    const size_t rb = l.w->n_bytes / (size_t) l.out;
    pool_->run((l.out + NR - 1) / NR, [&](int pi) {
        const int c0 = pi * NR, nc = std::min(NR, l.out - c0);
        thread_local std::vector<float> row, panel, tail;
        row.resize((size_t) l.in);
        panel.assign((size_t) l.in * NR, 0.0f);
        for (int c = 0; c < nc; ++c) {
            unpack(l.w->type, l.w->data + (size_t) (c0 + c) * rb, l.in, row.data());
            for (int i = 0; i < l.in; ++i) panel[(size_t) i * NR + c] = row[i];
        }
        const float * b = l.bias.data() + c0;
        if (nc == NR) {
            rows_x_panel(x, l.in, n, panel.data(), l.in, y + c0, l.out);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < NR; ++c) y[(size_t) r * l.out + c0 + c] += b[c];
        } else {
            tail.resize((size_t) n * NR);
            rows_x_panel(x, l.in, n, panel.data(), l.in, tail.data(), NR);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < nc; ++c) y[(size_t) r * l.out + c0 + c] = tail[(size_t) r * NR + c] + b[c];
        }
    });
}

void Encoder::norm(const float * x, int n, const std::vector<float> & w, const std::vector<float> & b, float * y) {
    const int D = n_embd_;
    pool_->run((n + 63) / 64, [&](int k) {
        for (int r = k * 64; r < std::min(n, (k + 1) * 64); ++r) {
            const float * a = x + (size_t) r * D;
            float * o = y + (size_t) r * D;
            double s = 0, v = 0;
            for (int i = 0; i < D; ++i) s += a[i];
            const float m = (float) (s / D);
            for (int i = 0; i < D; ++i) v += (double) (a[i] - m) * (a[i] - m);
            const float inv = 1.0f / std::sqrt((float) (v / D) + eps_);
            for (int i = 0; i < D; ++i) o[i] = (a[i] - m) * inv * w[i] + b[i];
        }
    });
}

void Encoder::gelu(float * x, size_t n) {
    constexpr size_t C = 1 << 16;
    pool_->run((int) ((n + C - 1) / C), [&](int k) { gelu_n(x + (size_t) k * C, std::min(C, n - (size_t) k * C)); });
}

// cs: [n][head_dim / 2][2] cos and sin of each patch's rotary angles
void Encoder::attention(const Block & b, const float * x, int n, const float * cs, float * y) {
    const int D = n_embd_, H = n_head_, d = D / H, half = d / 2;
    const int np = (n + NR - 1) / NR, vp = (d + NR - 1) / NR;
    Buf qkv((size_t) n * 3 * D), kp((size_t) H * np * NR * d), vv((size_t) H * vp * NR * n), att((size_t) n * D);
    run(b.qkv, x, n, qkv.p);
    const float scale = 1.0f / std::sqrt((float) d);
    // per head: q and k rotated (q scaled); keys packed by 16 patches, values by 16 dimensions
    pool_->run(H, [&](int h) {
        float * K = kp.p + (size_t) h * np * NR * d, * V = vv.p + (size_t) h * vp * NR * n;
        std::fill(K, K + (size_t) np * NR * d, 0.0f);
        std::fill(V, V + (size_t) vp * NR * n, 0.0f);
        for (int r = 0; r < n; ++r) {
            float * q = qkv.p + (size_t) r * 3 * D + h * d, * k = q + D;
            const float * v = q + 2 * D, * t = cs + (size_t) r * d;
            for (int i = 0; i < half; ++i) {
                const float c = t[2 * i], s = t[2 * i + 1];
                const float q0 = q[i], q1 = q[i + half], k0 = k[i], k1 = k[i + half];
                q[i] = (q0 * c - q1 * s) * scale;
                q[i + half] = (q0 * s + q1 * c) * scale;
                k[i] = k0 * c - k1 * s;
                k[i + half] = k0 * s + k1 * c;
            }
            float * kd = K + (size_t) (r / NR) * NR * d + r % NR;
            for (int i = 0; i < d; ++i) kd[(size_t) i * NR] = k[i];
            for (int i = 0; i < d; ++i) V[((size_t) (i / NR) * n + r) * NR + i % NR] = v[i];
        }
    });
    constexpr int RB = 48;  // query rows a task
    const int nb = (n + RB - 1) / RB;
    pool_->run(H * nb, [&](int task) {
        const int h = task / nb, r0 = (task % nb) * RB, nr = std::min(RB, n - r0);
        const size_t ls = (size_t) np * NR;
        thread_local std::vector<float> sc, ov;
        sc.resize((size_t) RB * ls);
        ov.resize((size_t) RB * vp * NR);
        const float * Q = qkv.p + (size_t) r0 * 3 * D + h * d;
        const float * K = kp.p + (size_t) h * np * NR * d, * V = vv.p + (size_t) h * vp * NR * n;
        for (int p = 0; p < np; ++p) rows_x_panel(Q, 3 * (size_t) D, nr, K + (size_t) p * NR * d, d, sc.data() + (size_t) p * NR, ls);
        for (int r = 0; r < nr; ++r) softmax(sc.data() + (size_t) r * ls, n);
        for (int p = 0; p < vp; ++p)
            rows_x_panel(sc.data(), ls, nr, V + (size_t) p * NR * n, n, ov.data() + (size_t) p * NR, (size_t) vp * NR);
        for (int r = 0; r < nr; ++r)
            std::memcpy(att.p + (size_t) (r0 + r) * D + h * d, ov.data() + (size_t) r * vp * NR, (size_t) d * sizeof(float));
    });
    run(b.proj, att.p, n, y);
}

void Encoder::embed(const uint8_t * rgb, int w, int h, float * x, float * cs) {
    const int side = patch_ * merge_, D = n_embd_, P = patch_, M = merge_;
    if (w < side || h < side || w % side || h % side)
        throw std::runtime_error("vision: the image size must be a multiple of " + std::to_string(side));
    if ((int64_t) (w / P) * (h / P) > 1 << 17) throw std::runtime_error("vision: image too large");
    const int gw = w / P, gh = h / P, n = gw * gh, d = D / n_head_, quarter = d / 4;

    // patches in the merger's order: the 4 patches of an image token follow each other
    std::vector<int> px((size_t) n), py((size_t) n);
    for (int i = 0, y = 0; y < gh; y += M)
        for (int x = 0; x < gw; x += M)
            for (int dy = 0; dy < M; ++dy)
                for (int dx = 0; dx < M; ++dx, ++i) px[i] = x + dx, py[i] = y + dy;

    pool_->run((n + 15) / 16, [&](int k) {
        std::vector<float> in((size_t) P * P * 3);
        for (int i = k * 16; i < std::min(n, (k + 1) * 16); ++i) {
            for (int c = 0; c < 3; ++c)
                for (int yy = 0; yy < P; ++yy)
                    for (int xx = 0; xx < P; ++xx)
                        in[((size_t) c * P + yy) * P + xx] =
                            ((float) rgb[((size_t) (py[i] * P + yy) * w + px[i] * P + xx) * 3 + c] / 255.0f - mean_[c]) / std_[c];
            // the position table, bilinear with aligned corners
            const float fy = (float) py[i] * (float) (side_ - 1) / (float) (gh - 1), fx = (float) px[i] * (float) (side_ - 1) / (float) (gw - 1);
            const int y0 = std::min((int) fy, side_ - 1), x0 = std::min((int) fx, side_ - 1);
            const int y1 = std::min(y0 + 1, side_ - 1), x1 = std::min(x0 + 1, side_ - 1);
            const float wy = fy - (float) y0, wx = fx - (float) x0;
            const float * p00 = pos_.data() + ((size_t) y0 * side_ + x0) * D, * p01 = pos_.data() + ((size_t) y0 * side_ + x1) * D;
            const float * p10 = pos_.data() + ((size_t) y1 * side_ + x0) * D, * p11 = pos_.data() + ((size_t) y1 * side_ + x1) * D;
            float * o = x + (size_t) i * D;
            for (int e = 0; e < D; ++e) {
                const float * kw = patch_w_.data() + (size_t) e * in.size();
                float s = patch_b_[e];
                for (size_t j = 0; j < in.size(); ++j) s += in[j] * kw[j];
                o[e] = s + (1 - wy) * ((1 - wx) * p00[e] + wx * p01[e]) + wy * ((1 - wx) * p10[e] + wx * p11[e]);
            }
            // rotary angles: the first half of the pairs turn with the row, the second with the column
            float * r = cs + (size_t) i * d;
            for (int j = 0; j < quarter; ++j) {
                const float f = std::pow(10000.0f, -(float) j / (float) quarter);
                r[2 * j] = std::cos((float) py[i] * f);
                r[2 * j + 1] = std::sin((float) py[i] * f);
                r[2 * (j + quarter)] = std::cos((float) px[i] * f);
                r[2 * (j + quarter) + 1] = std::sin((float) px[i] * f);
            }
        }
    });
}

VIS_AVX2 static void to_half(const float * x, int n, uint16_t * o) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i *) (o + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; ++i) o[i] = _cvtss_sh(x[i], _MM_FROUND_TO_NEAREST_INT);
}

void Encoder::halves(const Linear & l, uint16_t * out) {
    const size_t rb = l.w->n_bytes / (size_t) l.out;
    constexpr int R = 32;  // rows a task
    pool_->run((l.out + R - 1) / R, [&](int k) {
        thread_local std::vector<float> row;
        row.resize((size_t) l.in);
        for (int r = k * R; r < std::min(l.out, (k + 1) * R); ++r) {
            unpack(l.w->type, l.w->data + (size_t) r * rb, l.in, row.data());
            to_half(row.data(), l.in, out + (size_t) r * l.in);
        }
    });
}

void Encoder::encode(const uint8_t * rgb, int w, int h, float * out) {
    const int D = n_embd_, M = merge_, n = (w / patch_) * (h / patch_);
    Buf x((size_t) n * D), t((size_t) n * D), a((size_t) n * D), cs((size_t) n * (D / n_head_));
    embed(rgb, w, h, x.p, cs.p);
    constexpr int FB = 2048;  // rows an MLP pass (bounds its scratch)
    Buf ff((size_t) std::min(n, FB) * n_ff_);
    auto add = [&](float * dst, const float * src) {
        pool_->run((n + 63) / 64, [&](int k) {
            for (size_t i = (size_t) k * 64 * D; i < (size_t) std::min(n, (k + 1) * 64) * D; ++i) dst[i] += src[i];
        });
    };
    for (const Block & b : blocks_) {
        norm(x.p, n, b.ln1_w, b.ln1_b, t.p);
        attention(b, t.p, n, cs.p, a.p);
        add(x.p, a.p);
        norm(x.p, n, b.ln2_w, b.ln2_b, t.p);
        for (int r = 0; r < n; r += FB) {
            const int m = std::min(FB, n - r);
            run(b.up, t.p + (size_t) r * D, m, ff.p);
            gelu(ff.p, (size_t) m * n_ff_);
            run(b.down, ff.p, m, a.p + (size_t) r * D);
        }
        add(x.p, a.p);
    }
    norm(x.p, n, post_w_, post_b_, t.p);
    const int nt = n / (M * M);
    run(mm0_, t.p, nt, a.p);
    gelu(a.p, (size_t) nt * 4 * D);
    run(mm2_, a.p, nt, out);
}

}  // namespace ink::vision
