#include "vision_gpu.h"

#ifdef INK_MKL
#include <oneapi/mkl.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ink::vision {

#ifdef INK_MKL
namespace {

struct HostMem {  // pinned
    HostMem(sycl::queue & q, size_t bytes) : q(q), p(sycl::malloc_host<uint8_t>(bytes, q)) {
        if (!p) throw std::runtime_error("vision: out of pinned host memory");
    }
    ~HostMem() { sycl::free(p, q); }
    HostMem(const HostMem &) = delete;
    HostMem & operator=(const HostMem &) = delete;
    sycl::queue & q;
    uint8_t * p;
};

}  // namespace

struct GpuPass {
    static constexpr size_t AL = 256;
    static constexpr int WG = 256;  // work-items a row in the norms and softmax
    static size_t up(size_t b) { return (b + AL - 1) / AL * AL; }

    Encoder & e;
    sycl::queue & q;
    int n, D, H, d, FF, FB, QB;
    float * x, * t, * a, * qkv, * ff, * sc, * cs, * wf, * vecs;
    sycl::half * wh;
    size_t max_w = 0, need = 0;
    std::unique_ptr<HostMem> st[2];
    sycl::event used[2];
    int turn = 0;

    GpuPass(Encoder & e, sycl::queue & q, int n) : e(e), q(q), n(n), D(e.n_embd_), H(e.n_head_), d(D / H), FF(e.n_ff_) {
        FB = std::min(n, 4096);                                                   // rows an MLP pass
        QB = std::max(16, (int) std::min<int64_t>(n, (64 << 20) / 4 / (int64_t) n));  // query rows an attention pass
        auto size = [&](const Encoder::Linear & l) { max_w = std::max(max_w, (size_t) l.in * l.out + l.out); };
        const Encoder::Block & b = e.blocks_[0];
        for (const Encoder::Linear * l : std::initializer_list<const Encoder::Linear *>{&b.qkv, &b.proj, &b.up, &b.down, &e.mm0_, &e.mm2_}) size(*l);
    }

    void carve(uint8_t * base) {
        size_t o = 0;
        auto take = [&](auto *& p, size_t count) {
            p = (std::remove_reference_t<decltype(p)>) (base + o);
            o += up(count * sizeof(*p));
        };
        const size_t N = n;
        take(x, N * D), take(t, N * D), take(a, N * D), take(qkv, N * 3 * D), take(cs, N * d);
        take(ff, (size_t) FB * FF), take(sc, (size_t) QB * N), take(wf, max_w), take(wh, max_w), take(vecs, 2 * (size_t) D);
        need = o;
    }

    // y = x . w^T + bias, the weights through one of two pinned buffers (one is filled while the GPU reads the other)
    void linear(const Encoder::Linear & l, const float * in, int rows, float * out, bool loaded = false) {
        const size_t nw = (size_t) l.in * l.out;
        if (!loaded) {
            const int k = turn ^= 1;
            used[k].wait();
            auto * h = (uint16_t *) st[k]->p;
            e.halves(l, h);
            std::copy(l.bias.begin(), l.bias.end(), (float *) (st[k]->p + max_w * 2));
            q.memcpy(wh, h, nw * 2);
            used[k] = q.memcpy(wf + nw, st[k]->p + max_w * 2, (size_t) l.out * sizeof(float));
            const sycl::half * s = wh;
            float * w = wf;
            q.parallel_for(sycl::range<1>(nw), [=](sycl::id<1> i) { w[i] = s[i]; });
        }
        oneapi::mkl::blas::row_major::gemm(q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans, rows, l.out, l.in, 1.0f, in, l.in, wf,
                                           l.in, 0.0f, out, l.out);
        const float * b = wf + nw;
        const int O = l.out;
        q.parallel_for(sycl::range<2>((size_t) rows, (size_t) O), [=](sycl::id<2> i) { out[i[0] * O + i[1]] += b[i[1]]; });
    }

    void norm(const float * in, const std::vector<float> & w, const std::vector<float> & b, float * out) {
        q.wait();  // vecs is free again
        q.memcpy(vecs, w.data(), (size_t) D * sizeof(float));
        q.memcpy(vecs + D, b.data(), (size_t) D * sizeof(float)).wait();
        const float * v = vecs;
        const float eps = e.eps_;
        const int D = this->D;
        q.parallel_for(sycl::nd_range<1>((size_t) n * WG, WG), [=](sycl::nd_item<1> it) {
            const float * r = in + it.get_group(0) * D;
            float * o = out + it.get_group(0) * D;
            const int l = (int) it.get_local_id(0);
            float m = 0, s = 0;
            for (int i = l; i < D; i += WG) m += r[i];
            m = sycl::reduce_over_group(it.get_group(), m, sycl::plus<float>()) / (float) D;
            for (int i = l; i < D; i += WG) s += (r[i] - m) * (r[i] - m);
            s = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) D + eps);
            for (int i = l; i < D; i += WG) o[i] = (r[i] - m) * s * v[i] + v[D + i];
        });
    }

    void add(float * dst, const float * src) {
        q.parallel_for(sycl::range<1>((size_t) n * D), [=](sycl::id<1> i) { dst[i] += src[i]; });
    }

    void gelu(float * p, size_t count) {
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            const float v = p[i];
            p[i] = 0.5f * v * (1.0f + sycl::tanh(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
        });
    }

    void attention(const Encoder::Block & b) {  // a = attention(t)
        linear(b.qkv, t, n, qkv);
        const int D = this->D, H = this->H, d = this->d, half = d / 2, N = n;
        const float scale = 1.0f / std::sqrt((float) d);
        float * z = qkv;
        const float * c = cs;
        q.parallel_for(sycl::range<3>((size_t) N, (size_t) 2 * H, (size_t) half), [=](sycl::id<3> i) {  // q (scaled) and k
            float * p = z + i[0] * 3 * D + i[1] * d + i[2];
            const float co = c[i[0] * d + 2 * i[2]], si = c[i[0] * d + 2 * i[2] + 1], m = i[1] < (size_t) H ? scale : 1.0f;
            const float u = p[0], v = p[half];
            p[0] = (u * co - v * si) * m;
            p[half] = (u * si + v * co) * m;
        });
        using oneapi::mkl::transpose;
        float * s = sc;
        for (int h = 0; h < H; ++h)
            for (int r0 = 0; r0 < N; r0 += QB) {
                const int m = std::min(QB, N - r0);
                oneapi::mkl::blas::row_major::gemm(q, transpose::nontrans, transpose::trans, m, N, d, 1.0f, z + (size_t) r0 * 3 * D + h * d, 3 * D,
                                                   z + D + h * d, 3 * D, 0.0f, s, N);
                q.parallel_for(sycl::nd_range<1>((size_t) m * WG, WG), [=](sycl::nd_item<1> it) {  // softmax of each row
                    float * row = s + it.get_group(0) * N;
                    const int l = (int) it.get_local_id(0);
                    float mx = -INFINITY, su = 0;
                    for (int i = l; i < N; i += WG) mx = sycl::fmax(mx, row[i]);
                    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                    for (int i = l; i < N; i += WG) su += row[i] = sycl::exp(row[i] - mx);
                    su = 1.0f / sycl::reduce_over_group(it.get_group(), su, sycl::plus<float>());
                    for (int i = l; i < N; i += WG) row[i] *= su;
                });
                oneapi::mkl::blas::row_major::gemm(q, transpose::nontrans, transpose::nontrans, m, d, N, 1.0f, s, N, z + 2 * D + h * d, 3 * D, 0.0f,
                                                   ff_att + (size_t) r0 * D + h * d, D);
            }
        linear(b.proj, ff_att, n, a);
    }
    float * ff_att = nullptr;

    void run(const uint8_t * rgb, int w, int h, float * out) {
        for (auto & s : st) s = std::make_unique<HostMem>(q, max_w * 2 + 4 * (size_t) std::max({3 * D, FF, 4 * D, e.n_out_}));
        std::vector<float> hx((size_t) n * D), hc((size_t) n * d);
        e.embed(rgb, w, h, hx.data(), hc.data());
        q.memcpy(x, hx.data(), hx.size() * sizeof(float));
        q.memcpy(cs, hc.data(), hc.size() * sizeof(float)).wait();
        ff_att = t;  // the attention's input is spent once q, k and v are computed
        for (const Encoder::Block & b : e.blocks_) {
            norm(x, b.ln1_w, b.ln1_b, t);
            attention(b);
            add(x, a);
            norm(x, b.ln2_w, b.ln2_b, t);
            if (n <= FB) {
                linear(b.up, t, n, ff);
                gelu(ff, (size_t) n * FF);
                linear(b.down, ff, n, a);
            } else {
                for (int r = 0; r < n; r += FB) {
                    const int m = std::min(FB, n - r);
                    linear(b.up, t + (size_t) r * D, m, ff);
                    gelu(ff, (size_t) m * FF);
                    linear(b.down, ff, m, a + (size_t) r * D);
                }
            }
            add(x, a);
        }
        norm(x, e.post_w_, e.post_b_, t);
        const int nt = n / (e.merge_ * e.merge_);
        linear(e.mm0_, t, nt, a);
        gelu(a, (size_t) nt * e.mm0_.out);
        linear(e.mm2_, a, nt, x);  // n_out <= 4 n_embd: fits
        q.memcpy(out, x, (size_t) nt * e.n_out_ * sizeof(float)).wait();
    }
};

size_t gpu_scratch(Encoder & e, sycl::queue & q, int w, int h) {
    GpuPass p(e, q, (w / e.patch()) * (h / e.patch()));
    p.carve(nullptr);
    return p.need;
}

bool encode_gpu(Encoder & e, sycl::queue & q, uint8_t * mem, size_t bytes, const uint8_t * rgb, int w, int h, float * out) {
    const int side = e.patch() * e.merge();
    if (w < side || h < side || w % side || h % side) return false;  // encode() says what is wrong
    if (!mem || gpu_scratch(e, q, w, h) > bytes || e.n_out() > 4 * e.n_embd_width()) return false;
    GpuPass p(e, q, (w / e.patch()) * (h / e.patch()));
    p.carve(mem);
    try {
        p.run(rgb, w, h, out);
    } catch (...) {
        try {
            q.wait();  // nothing may still use the lent memory
        } catch (...) {
        }
        throw;
    }
    return true;
}
#else
size_t gpu_scratch(Encoder &, sycl::queue &, int, int) { return 0; }
bool encode_gpu(Encoder &, sycl::queue &, uint8_t *, size_t, const uint8_t *, int, int, float *) { return false; }
#endif

}  // namespace ink::vision
