// test-dory2: the Dory 2.0 engine against llama.cpp's CPU results (tools/ref_dump.cpp), against itself, and its speed.
//
//   test-dory2 ref MODEL REF_DIR [N_CTX]      every layer visit's residual and the logits of REF_DIR's prompt and steps
//   test-dory2 self MODEL TOKENS.txt [N_CTX]  chunked reading, checks, snapshots and stashes against one plain run
//   test-dory2 bench MODEL TOKENS.txt PROMPT DECODE [N_CTX]
//
// DORY_TEST_KV (8 or 16, default 16), DORY_TEST_CHUNK; the engine reads ARCANGEL_DORY_LOOPS / ARCANGEL_DORY_KV.
#include "device.h"
#include "dory2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <fstream>
#include <string>
#include <vector>

using Engine = ink::dory2::Engine;

static int env(const char * k, int v) { return getenv(k) ? std::atoi(getenv(k)) : v; }

static std::vector<int32_t> read_tokens(const std::string & path) {
    std::ifstream in(path);
    std::vector<int32_t> t;
    for (int v; in >> v;) t.push_back(v);
    if (t.empty()) throw std::runtime_error("no tokens in " + path);
    return t;
}

static std::vector<float> read_bin(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    int64_t ne[4];
    if (!in.read((char *) ne, sizeof(ne))) return {};
    std::vector<float> v(ne[0] * ne[1] * ne[2] * ne[3]);
    in.read((char *) v.data(), v.size() * sizeof(float));
    return v;
}

static int argmax(const float * v, int n) { return (int) (std::max_element(v, v + n) - v); }

// KL(a || b) of the two softmaxes
static double kl(const float * a, const float * b, int n) {
    const double ma = *std::max_element(a, a + n), mb = *std::max_element(b, b + n);
    double za = 0, zb = 0, s = 0;
    for (int i = 0; i < n; ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
    for (int i = 0; i < n; ++i) {
        const double la = a[i] - ma - std::log(za), lb = b[i] - mb - std::log(zb);
        s += std::exp(la) * (la - lb);
    }
    return s;
}

static int bad = 0;
static void report(const char * what, const float * want, const float * got, int n, double limit) {
    const double d = kl(want, got, n);
    const bool ok = d < limit && std::isfinite(d);
    bad += !ok;
    std::printf("%-44s KL %.2e  top %d / %d  %s\n", what, d, argmax(want, n), argmax(got, n), ok ? "ok" : "MISMATCH");
}

int main(int argc, char ** argv) try {
    if (argc < 4) {
        std::fprintf(stderr, "usage: see the top of tests/test_dory2.cpp\n");
        return 2;
    }
    const std::string mode = argv[1];
    const int kv = env("DORY_TEST_KV", 16), chunk = env("DORY_TEST_CHUNK", 0);
    auto q = ink::make_queue();
    if (mode == "ref") {
        const std::string dir = argv[3];
        const auto toks = read_tokens(dir + "/tokens.txt");
        Engine e(q, argv[2], argc > 4 ? std::atoi(argv[4]) : 4096, chunk, kv);
        const auto tmp = std::filesystem::temp_directory_path() / ("dory2-tap-" + std::to_string(getpid()));
        std::filesystem::create_directory(tmp);
        std::vector<int32_t> in = toks;
        int pos = 0;
        for (int step = 0;; ++step) {
            const auto want = read_bin(dir + "/s" + std::to_string(step) + "_logits.bin");
            if (want.empty()) break;
            const bool taps = std::filesystem::exists(dir + "/s" + std::to_string(step) + "_l_out-0.bin");
            e.tap(taps ? tmp.string() : "", step);
            const auto got = e.forward(in.data(), (int) in.size(), pos);
            pos += (int) in.size();
            double worst = 0;
            int at = -1;
            for (int il = 0; taps; ++il) {
                const std::string name = "/s" + std::to_string(step) + "_l_out-" + std::to_string(il) + ".bin";
                const auto a = read_bin(dir + name), b = read_bin(tmp.string() + name);
                if (a.empty()) break;
                if (a.size() != b.size()) throw std::runtime_error("sizes differ: " + name);
                double d = 0, n = 0;
                for (size_t i = 0; i < a.size(); ++i) d += (a[i] - b[i]) * (double) (a[i] - b[i]), n += a[i] * (double) a[i];
                const double r = std::sqrt(d / n);
                if (getenv("DORY_TEST_LAYERS")) std::printf("  step %d visit %3d: relative error %.2e\n", step, il, r);
                if (!(r <= worst)) worst = r, at = il;
            }
            if (taps) std::printf("step %d: largest residual error %.2e, at visit %d\n", step, worst, at);
            report(("step " + std::to_string(step) + " logits").c_str(), want.data(), got.data(), e.vocab(), 0.01);
            in = {argmax(want.data(), e.vocab())};
        }
        std::filesystem::remove_all(tmp);
    } else if (mode == "self") {
        auto toks = read_tokens(argv[3]);
        Engine e(q, argv[2], argc > 4 ? std::atoi(argv[4]) : 8192, chunk, kv);
        const int V = e.vocab(), n = (int) toks.size() - 24;
        if (n < 64) throw std::runtime_error("self: at least 88 tokens");
        e.save(0, 0);
        const auto start = [&] { e.restore(0); };
        std::vector<float> whole = e.forward(toks.data(), n, 0);
        e.save(1, n);
        std::vector<std::vector<float>> next;  // logits after each of 24 more tokens, one at a time
        for (int i = 0; i < 24; ++i) next.push_back(e.forward(&toks[n + i], 1, n + i));
        for (const int piece : {200, 37, 7}) {
            start();
            std::vector<float> l;
            for (int p = 0; p < n; p += piece) l = e.forward(&toks[p], std::min(piece, n - p), p);
            report(("prompt in pieces of " + std::to_string(piece)).c_str(), whole.data(), l.data(), V, 0.01);
        }
        start();
        std::vector<float> l;
        const int slow = std::min(n, 300);
        l = e.forward(toks.data(), slow, 0);
        start();
        std::vector<float> one;
        for (int p = 0; p < slow; ++p) one = e.forward(&toks[p], 1, p);
        report("prompt one token at a time", l.data(), one.data(), V, 0.01);
        start();
        e.forward(toks.data(), n, 0);
        e.save(1, n);
        e.stash(1, 7);
        {
            const auto all = e.verify(&toks[n], 12, n);
            for (int i : {0, 5, 11}) report(("check of 12, after token " + std::to_string(i)).c_str(), next[i].data(), all.data() + (size_t) i * V, V, 0.01);
        }
        e.commit(5);
        l = e.forward(&toks[n + 5], 1, n + 5);
        report("after keeping 5 of 12", next[5].data(), l.data(), V, 0.01);
        e.verify(&toks[n + 6], 4, n + 6);
        e.commit(0);
        l = e.forward(&toks[n + 6], 1, n + 6);
        report("after keeping 0 of 4", next[6].data(), l.data(), V, 0.01);
        if (e.restore(1) != n) throw std::runtime_error("restore: wrong position");
        l = e.forward(&toks[n], 1, n);
        report("restored snapshot", next[0].data(), l.data(), V, 1e-6);
        start();
        std::vector<int32_t> other(toks.rbegin(), toks.rend());
        e.forward(other.data(), (int) other.size(), 0);
        if (e.restore(7) != n) throw std::runtime_error("restore of a stash: wrong position");
        l = e.forward(&toks[n], 1, n);
        report("restored stash after another conversation", next[0].data(), l.data(), V, 1e-6);
    } else if (mode == "bench" && argc > 5) {
        const auto corpus = read_tokens(argv[3]);
        const int prompt = std::atoi(argv[4]), decode = std::atoi(argv[5]);
        Engine e(q, argv[2], argc > 6 ? std::atoi(argv[6]) : prompt + decode + 64, chunk, kv);
        std::vector<int32_t> toks(prompt);
        for (int i = 0; i < prompt; ++i) toks[i] = corpus[i % corpus.size()];
        const auto now = [] { return std::chrono::steady_clock::now(); };
        const auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        e.save(0, 0);
        e.forward(toks.data(), std::min(prompt, e.chunk()), 0);  // warm up: kernels, scratch
        int32_t t = argmax(e.forward(toks.data(), 1, std::min(prompt, e.chunk())).data(), e.vocab());
        e.restore(0);
        const auto t0 = now();
        t = argmax(e.forward(toks.data(), prompt, 0).data(), e.vocab());
        const auto t1 = now();
        for (int i = 0; i < decode; ++i) t = argmax(e.forward(&t, 1, prompt + i).data(), e.vocab());
        const auto t2 = now();
        std::printf("loops %d, %d-bit K/V, chunk %d: prompt %d tokens %.1f tok/s, decode %d tokens %.1f tok/s (%.2f ms)\n", e.loops(),
                    e.kv_bits(), e.chunk(), prompt, prompt / sec(t0, t1), decode, decode / sec(t1, t2), 1000 * sec(t1, t2) / decode);
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    if (bad) std::printf("%d MISMATCHES\n", bad);
    return bad ? 1 : 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "test-dory2: %s\n", e.what());
    return 1;
}
