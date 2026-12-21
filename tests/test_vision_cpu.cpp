// The image encoder (src/vision.cpp) against a plain double-precision version of the same network, on small random
// GGUFs written here: every weight format, odd sizes (outputs and patches that do not fill a SIMD panel), and the
// errors for files it cannot run. No GPU, no model:
//   g++ -std=c++20 -O2 -I src -o test_vision_cpu tests/test_vision_cpu.cpp src/vision.cpp src/gguf_file.cpp -lpthread
#include "vision.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <unistd.h>

using std::string;
using std::vector;
using V = vector<double>;

static int fails = 0;
static void check(bool ok, const string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fails += !ok;
}

constexpr int D = 64, H = 4, FF = 100, OUT = 40, P = 4, SIDE = 5, NB = 2;

struct Gguf {
    string kv, info, data;
    uint64_t nkv = 0, nt = 0;
    template <typename T> static void put(string & s, T v) { s.append((const char *) &v, sizeof v); }
    static void str(string & s, const string & v) {
        put<uint64_t>(s, v.size());
        s += v;
    }
    void key(const string & k, uint32_t t) {
        str(kv, k);
        put(kv, t);
        ++nkv;
    }
    void u32(const string & k, uint32_t v) { key(k, 4), put(kv, v); }
    void f32(const string & k, float v) { key(k, 6), put(kv, v); }
    void s(const string & k, const string & v) { key(k, 8), str(kv, v); }
    void tensor(const string & n, vector<int64_t> ne, uint32_t type, const string & bytes) {
        while (data.size() % 32) data += '\0';
        str(info, n);
        put<uint32_t>(info, ne.size());
        for (int64_t x : ne) put<uint64_t>(info, x);
        put(info, type);
        put<uint64_t>(info, data.size());
        data += bytes;
        ++nt;
    }
    void write(const string & path) const {
        string o = "GGUF";
        put<uint32_t>(o, 3);
        put(o, nt);
        put(o, nkv);
        o += kv + info;
        while (o.size() % 32) o += '\0';
        std::ofstream(path, std::ios::binary) << o << data;
    }
};

static uint16_t half(float x) {
    const _Float16 h = (_Float16) x;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// the values as a tensor of `type`, and back in v what the file really holds
static string encode(uint32_t type, V & v, int width) {
    string o;
    for (size_t i = 0; i < v.size();) {
        if (type == 8 && width % 32 == 0) {
            float m = 0;
            for (int j = 0; j < 32; ++j) m = std::max(m, std::fabs((float) v[i + j]));
            const uint16_t h = half(m / 127);
            _Float16 d;
            std::memcpy(&d, &h, 2);
            Gguf::put(o, h);
            for (int j = 0; j < 32; ++j, ++i) {
                const int8_t q = d == 0 ? 0 : (int8_t) std::lround(std::max(-127.0, std::min(127.0, v[i] / (double) d)));
                Gguf::put(o, q);
                v[i] = (double) q * (double) d;
            }
        } else if (type == 30) {
            float f = (float) v[i];
            uint32_t u;
            std::memcpy(&u, &f, 4);
            u &= 0xFFFF0000u;
            Gguf::put<uint16_t>(o, u >> 16);
            std::memcpy(&f, &u, 4);
            v[i++] = f;
        } else if (type == 1 || type == 8) {
            const _Float16 h = (_Float16) v[i];
            Gguf::put(o, h);
            v[i++] = h;
        } else {
            const float f = (float) v[i];
            Gguf::put(o, f);
            v[i++] = f;
        }
    }
    return o;
}

using Weights = std::map<string, V>;

static Weights make(const string & path, uint32_t type, const std::function<void(Gguf &)> & more = {}, const string & skip = "") {
    std::mt19937 rng(7);
    std::normal_distribution<double> nd;
    Gguf g;
    Weights w;
    g.s("general.architecture", "clip");
    g.s("clip.projector_type", "qwen3vl_merger");
    const string v = "clip.vision.";
    g.u32(v + "patch_size", P), g.u32(v + "embedding_length", D), g.u32(v + "feed_forward_length", FF), g.u32(v + "attention.head_count", H);
    g.u32(v + "projection_dim", OUT), g.u32(v + "block_count", NB), g.u32(v + "spatial_merge_size", 2), g.f32(v + "attention.layer_norm_epsilon", 1e-6f);
    for (const char * k : {"image_mean", "image_std"}) {
        g.key(v + k, 9), Gguf::put<uint32_t>(g.kv, 6), Gguf::put<uint64_t>(g.kv, 3);
        for (float x : {0.5f, 0.45f, 0.4f}) Gguf::put(g.kv, x);
    }
    if (more) more(g);
    auto t = [&](const string & n, vector<int64_t> ne, uint32_t ty, double sd, double mean = 0) {
        size_t c = 1;
        for (int64_t x : ne) c *= x;
        V x(c);
        for (double & y : x) y = mean + sd * nd(rng);
        const uint32_t real = ty == 8 && ne[0] % 32 ? 1 : ty;  // as converters do: F16 where Q8_0 blocks do not fit
        const string bytes = encode(real, x, (int) ne[0]);
        if (n != skip) g.tensor(n, ne, real, bytes);
        w[n] = x;
    };
    auto lin = [&](const string & n, int in, int out) {
        t(n + ".weight", {in, out}, type, 1.0 / std::sqrt(in));
        t(n + ".bias", {out}, 0, 0.1);
    };
    t("v.patch_embd.weight", {P, P, 3, D}, 0, 0.1), t("v.patch_embd.weight.1", {P, P, 3, D}, 0, 0.1), t("v.patch_embd.bias", {D}, 0, 0.1);
    t("v.position_embd.weight", {D, SIDE * SIDE}, 0, 0.5);
    for (int i = 0; i < NB; ++i) {
        const string b = "v.blk." + std::to_string(i) + ".";
        for (const char * n : {"ln1", "ln2"}) t(b + n + ".weight", {D}, 0, 0.1, 1), t(b + n + ".bias", {D}, 0, 0.1);
        lin(b + "attn_qkv", D, 3 * D), lin(b + "attn_out", D, D), lin(b + "ffn_up", D, FF), lin(b + "ffn_down", FF, D);
    }
    t("v.post_ln.weight", {D}, 0, 0.1, 1), t("v.post_ln.bias", {D}, 0, 0.1);
    lin("mm.0", 4 * D, 4 * D), lin("mm.2", 4 * D, OUT);
    g.write(path);
    return w;
}

static V linear(const Weights & w, const string & n, const V & x, int in, int out) {
    const V & W = w.at(n + ".weight"), & b = w.at(n + ".bias");
    const size_t N = x.size() / in;
    V y(N * out);
    for (size_t r = 0; r < N; ++r)
        for (int o = 0; o < out; ++o) {
            double s = b[o];
            for (int i = 0; i < in; ++i) s += W[(size_t) o * in + i] * x[r * in + i];
            y[r * out + o] = s;
        }
    return y;
}
static V norm(const Weights & w, const string & n, const V & x) {
    V y(x.size());
    for (size_t r = 0; r < x.size() / D; ++r) {
        double m = 0, v = 0;
        for (int i = 0; i < D; ++i) m += x[r * D + i] / D;
        for (int i = 0; i < D; ++i) v += std::pow(x[r * D + i] - m, 2) / D;
        for (int i = 0; i < D; ++i) y[r * D + i] = (x[r * D + i] - m) / std::sqrt(v + 1e-6) * w.at(n + ".weight")[i] + w.at(n + ".bias")[i];
    }
    return y;
}
static void gelu(V & x) {
    for (double & v : x) v = 0.5 * v * (1 + std::tanh(std::sqrt(2 / M_PI) * (v + 0.044715 * v * v * v)));
}

static V plain(const Weights & w, const vector<uint8_t> & rgb, int W, int Hh) {
    const int gw = W / P, gh = Hh / P, d = D / H;
    const double norms[3] = {0.5, 0.45f, 0.4f};
    vector<std::pair<int, int>> at;  // (row, column), the 2 x 2 patches of a token together
    for (int y = 0; y < gh; y += 2)
        for (int x = 0; x < gw; x += 2)
            for (int k = 0; k < 4; ++k) at.push_back({y + k / 2, x + k % 2});
    const size_t n = at.size();
    V x(n * D);
    for (size_t i = 0; i < n; ++i)
        for (int e = 0; e < D; ++e) {
            double s = w.at("v.patch_embd.bias")[e];
            for (int c = 0; c < 3; ++c)
                for (int yy = 0; yy < P; ++yy)
                    for (int xx = 0; xx < P; ++xx) {
                        const size_t j = (((size_t) e * 3 + c) * P + yy) * P + xx;
                        const double px = rgb[((size_t) (at[i].first * P + yy) * W + at[i].second * P + xx) * 3 + c] / 255.0;
                        s += (px - norms[c]) / norms[c] * (w.at("v.patch_embd.weight")[j] + w.at("v.patch_embd.weight.1")[j]);
                    }
            const double fy = at[i].first * (SIDE - 1.0) / (gh - 1), fx = at[i].second * (SIDE - 1.0) / (gw - 1);
            for (int a = 0; a < SIDE; ++a)
                for (int b = 0; b < SIDE; ++b)
                    s += std::max(0.0, 1 - std::fabs(fy - a)) * std::max(0.0, 1 - std::fabs(fx - b)) *
                         w.at("v.position_embd.weight")[((size_t) a * SIDE + b) * D + e];
            x[i * D + e] = s;
        }
    auto turn = [&](double * v, size_t i) {
        for (int j = 0; j < d / 2; ++j) {
            const int q = d / 4;
            const double th = (j < q ? at[i].first : at[i].second) * std::pow(10000.0, -(double) (j % q) / q);
            const double a = v[j], b = v[j + d / 2];
            v[j] = a * std::cos(th) - b * std::sin(th);
            v[j + d / 2] = a * std::sin(th) + b * std::cos(th);
        }
    };
    for (int il = 0; il < NB; ++il) {
        const string b = "v.blk." + std::to_string(il) + ".";
        V qkv = linear(w, b + "attn_qkv", norm(w, b + "ln1", x), D, 3 * D), att(n * D);
        for (size_t i = 0; i < n; ++i)
            for (int h = 0; h < 2 * H; ++h) turn(&qkv[i * 3 * D + (size_t) h * d], i);
        for (int h = 0; h < H; ++h)
            for (size_t i = 0; i < n; ++i) {
                V s(n);
                double sum = 0;
                for (size_t j = 0; j < n; ++j) {
                    for (int e = 0; e < d; ++e) s[j] += qkv[i * 3 * D + h * d + e] * qkv[j * 3 * D + D + h * d + e] / std::sqrt(d);
                    sum += s[j] = std::exp(s[j]);
                }
                for (size_t j = 0; j < n; ++j)
                    for (int e = 0; e < d; ++e) att[i * D + h * d + e] += s[j] / sum * qkv[j * 3 * D + 2 * D + h * d + e];
            }
        att = linear(w, b + "attn_out", att, D, D);
        for (size_t i = 0; i < x.size(); ++i) x[i] += att[i];
        V f = linear(w, b + "ffn_up", norm(w, b + "ln2", x), D, FF);
        gelu(f);
        f = linear(w, b + "ffn_down", f, FF, D);
        for (size_t i = 0; i < x.size(); ++i) x[i] += f[i];
    }
    V y = linear(w, "mm.0", norm(w, "v.post_ln", x), 4 * D, 4 * D);
    gelu(y);
    return linear(w, "mm.2", y, 4 * D, OUT);
}

static string error_of(const std::function<void()> & f) {
    try {
        f();
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

int main() {
    const string path = "/tmp/test_vision_cpu." + std::to_string(getpid()) + ".gguf";
    std::mt19937 rng(1);
    for (auto [type, name] : {std::pair{0u, "F32"}, {1u, "F16"}, {30u, "BF16"}, {8u, "Q8_0 (F16 where blocks do not fit)"}}) {
        const Weights w = make(path, type);
        ink::vision::Encoder e(path, 3);
        double worst = 0;
        for (auto [W, Hh] : {std::pair{8, 8}, {24, 8}, {40, 56}, {72, 48}}) {
            vector<uint8_t> rgb((size_t) W * Hh * 3);
            for (uint8_t & v : rgb) v = rng();
            const V ref = plain(w, rgb, W, Hh);
            vector<float> out(ref.size() + 1, 1234.5f);
            if (e.n_tokens(W, Hh) * e.n_out() != (int) ref.size()) return 1;
            e.encode(rgb.data(), W, Hh, out.data());
            double err = 0, sq = 0;
            for (size_t i = 0; i < ref.size(); ++i) err += std::pow(out[i] - ref[i], 2), sq += ref[i] * ref[i];
            worst = std::max(worst, std::sqrt(err / sq));
            if (out.back() != 1234.5f) worst = 1e9;  // wrote past the end
        }
        char msg[128];
        std::snprintf(msg, sizeof msg, "%s weights: worst relative error %.2g", name, worst);
        check(worst < 1e-5, msg);
    }
    ink::vision::Encoder e(path, 2);
    vector<uint8_t> px(64 * 64 * 3);
    vector<float> out(64 * 64);
    check(error_of([&] { e.encode(px.data(), 12, 8, out.data()); }).find("multiple of 8") != string::npos, "a size off the token grid is refused");
    auto open_error = [&] { return error_of([&] { ink::vision::Encoder x(path, 1); }); };
    make(path, 0, [](Gguf & g) {
        g.key("clip.vision.is_deepstack_layers", 9), Gguf::put<uint32_t>(g.kv, 7), Gguf::put<uint64_t>(g.kv, 2);
        g.kv += string("\0\1", 2);
    });
    check(open_error().find("deepstack") != string::npos, "deepstack layers are refused");
    make(path, 0, {}, "v.blk.1.ffn_up.weight");
    check(open_error().find("missing tensor v.blk.1.ffn_up.weight") != string::npos, "a missing tensor is named");
    make(path, 0, [](Gguf & g) { g.s("clip.projector_type", "ldpv2"); });
    check(open_error().find("not supported") != string::npos, "another projector type is refused");
    unlink(path.c_str());
    return fails != 0;
}
