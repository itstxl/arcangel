// test-tp MODEL.gguf [PROMPT_LEN] [N_CTX] [DEVS]
//
// Tensor parallel (docs/tensor_parallel.md) against the single-card engine. The same work runs on both: a prompt
// (several prompt chunks), greedy decode steps, speculative checks of n = 2, 4, 8 and 12 drafts with commit, a
// snapshot restore, and sampled steps. The two-shard engine must give the same answers: top-1 equal everywhere
// and KL within the noise of a different summation order. Then both are timed.
// DEVS: the two shards' GPUs, default "0,0" (both on one card: checks the numerics and the event exchanges; the
// speed is not that of two cards, the two halves share one GPU).
#include "device.h"
#include "fast.h"
#include "gguf_file.h"
#include "tp_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

namespace {

double kl(const float * a, const float * b, size_t n) {  // KL(softmax a || softmax b)
    double ma = -1e30, mb = -1e30;
    for (size_t i = 0; i < n; ++i) ma = std::max(ma, (double) a[i]), mb = std::max(mb, (double) b[i]);
    double za = 0, zb = 0;
    for (size_t i = 0; i < n; ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
    double k = 0;
    for (size_t i = 0; i < n; ++i) {
        const double pa = std::exp(a[i] - ma) / za;
        if (pa > 1e-12) k += pa * ((a[i] - ma - std::log(za)) - (b[i] - mb - std::log(zb)));
    }
    return k;
}
int argmax(const float * v, size_t n) { return (int) (std::max_element(v, v + n) - v); }

// What one engine produced, in order.
struct Trace {
    std::vector<std::vector<float>> logits;  // labelled rows
    std::vector<std::string> label;
    std::vector<int> sampled;
    std::vector<int> seq;  // the greedy tokens fed back (the drafts, sampling and timing start from them)
    double step_ms = 0, prefill_tps = 0, verify8_ms = 0;
    void add(const std::string & l, const float * p, size_t n) {
        label.push_back(l);
        logits.emplace_back(p, p + n);
    }
};

// The same script on either engine (E = FastEngine or TpEngine). force: the tokens to feed back instead of this
// engine's own greedy picks (the reference engine's), so a near tie that flips one top-1 changes that row only
// instead of every row after it (each engine continuing its own text).
template <typename E> Trace script(E & eng, int L, size_t V, const std::vector<int> * force = nullptr) {
    Trace tr;
    const auto ts = clk::now();
    auto mark = [&](const char * what) {
        std::fprintf(stderr, "  [%7.1f s] %s\n", std::chrono::duration<double>(clk::now() - ts).count(), what);
    };
    std::vector<int> prompt(L);
    for (int i = 0; i < L; ++i) prompt[i] = 1000 + (i * 7919) % 50000;
    auto t0 = clk::now();
    std::vector<float> lg = eng.prefill(prompt, 0);
    tr.prefill_tps = L / std::chrono::duration<double>(clk::now() - t0).count();
    tr.add("prefill", lg.data(), V);
    mark("prompt");
    typename E::Snapshot s0;
    eng.save(s0, L);

    // greedy decoding
    const int N = 12;
    std::vector<int> seq;
    auto pick = [&](const float * l, int i) { return force && i < (int) force->size() ? (*force)[i] : argmax(l, V); };
    int t = pick(lg.data(), 0);
    for (int i = 0; i < N; ++i) {
        seq.push_back(t);
        const auto & l = eng.step(t, L + i);
        tr.add("step " + std::to_string(i), l.data(), V);
        t = pick(l.data(), i + 1);
    }
    tr.seq = seq;
    mark("greedy steps");
    std::vector<int> draft = seq;  // the last few drafts wrong, as rejected drafts would be
    for (int i = 8; i < N; ++i) draft[i] = (draft[i] + 17) % 50000;
    std::vector<int> nns = {2, 4, 8, 12};
    if (std::getenv("TP_NN")) {  // debugging: another order of the check sizes
        nns.clear();
        for (const char * c = std::getenv("TP_NN"); *c;) { nns.push_back(std::atoi(c)); while (*c && *c != ',') ++c; if (*c) ++c; }
    }
    for (int nn : nns) {
        eng.restore(s0);
        std::vector<int> d(draft.begin(), draft.begin() + nn);
        const auto & v = eng.verify(d, L);
        for (int i = 0; i < nn; ++i) tr.add("verify n=" + std::to_string(nn) + " pos " + std::to_string(i), v.data() + (size_t) i * V, V);
        const int keep = std::min(nn, 6);
        eng.commit(keep);
        // decoding continues after the kept drafts
        const auto & l = eng.step(draft[keep], L + keep);
        tr.add("after commit(" + std::to_string(keep) + ") of n=" + std::to_string(nn), l.data(), V);
    }
    mark("verify + commit");
    // sampled decoding from the snapshot (same seeds on both engines)
    eng.restore(s0);
    int tok = seq[0];
    for (int i = 0; i < 8; ++i) {
        tok = eng.step_sample(tok, L + i, 0.7f, 1234 + i);
        tr.sampled.push_back(tok);
    }
    // a sampled speculative check: accepted count and next token
    eng.restore(s0);
    {
        std::vector<int> d(seq.begin(), seq.begin() + 5);
        const auto r = eng.verify_sample(d, L, 0.7f, 99);
        tr.sampled.push_back(r[0]);
        tr.sampled.push_back(r[1]);
        eng.commit(r[0] + 1);
    }

    mark("sampling");
    // timing: greedy decode steps and verify of 8
    eng.restore(s0);
    t = seq[0];
    for (int i = 0; i < 4; ++i) t = eng.step_argmax(t, L + i);  // warm-up
    eng.restore(s0);
    t = seq[0];
    const int S = std::getenv("TP_STEPS") ? std::atoi(std::getenv("TP_STEPS")) : 64;
    t0 = clk::now();
    for (int i = 0; i < S; ++i) t = eng.step_argmax(t, L + i);
    tr.step_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / S;
    eng.restore(s0);
    std::vector<int> d8(seq.begin(), seq.begin() + 8);
    eng.verify_argmax(d8, L);
    eng.commit(0);
    t0 = clk::now();
    for (int i = 0; i < 16; ++i) {
        eng.verify_argmax(d8, L);
        eng.commit(0);
    }
    tr.verify8_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 16;
    mark("timing");
    return tr;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr, "usage: %s MODEL.gguf [PROMPT_LEN] [N_CTX] [DEVS]\n", argv[0]);
            return 2;
        }
        const int L = argc > 2 ? std::atoi(argv[2]) : 1500;
        const int n_ctx = argc > 3 ? std::atoi(argv[3]) : 8192;
        const std::string devs_s = argc > 4 ? argv[4] : "0,0";
        std::vector<int> devs;
        for (size_t i = 0; i < devs_s.size();) {
            size_t j = devs_s.find(',', i);
            if (j == std::string::npos) j = devs_s.size();
            devs.push_back(std::atoi(devs_s.substr(i, j - i).c_str()));
            i = j + 1;
        }
        const int kv = std::getenv("INK_KV") ? std::atoi(std::getenv("INK_KV")) : 4;
        const int chunk = 256;  // the same chunk on both engines, so prompt chunks line up
        ink::GgufFile f(argv[1]);
        Trace a, b;
        size_t V = 0;
        if (std::getenv("TP_ONLY")) {  // skip the single-card run (debugging the split engine)
            if (std::getenv("TP_PRE")) {  // a single-card engine created and destroyed first
                sycl::queue q = ink::make_queue();
                ink::Model model(q, f, true);
                ink::FastEngine eng(q, model, n_ctx, true, chunk, kv);
                std::vector<int> p2(L, 1000);
                eng.prefill(p2, 0);
                eng.step(1000, L);
            }
            ink::TpEngine tp(f, n_ctx, chunk, kv, devs);
            V = tp.lead().hp().n_vocab;
            std::vector<int> prompt(L);
            for (int i = 0; i < L; ++i) prompt[i] = 1000 + (i * 7919) % 50000;
            tp.prefill(prompt, 0);
            ink::TpEngine::Snapshot s0;
            tp.save(s0, L);
            // TP_SEQ: comma-separated ops: sN = N decode steps, r = restore, vN = verify N drafts, cK = commit K
            const char * sq = std::getenv("TP_SEQ");
            const std::string seq = sq ? sq : "v4,c2";
            int pos = L, tok = 1000;
            for (size_t i = 0; i < seq.size();) {
                size_t j = seq.find(',', i);
                if (j == std::string::npos) j = seq.size();
                const std::string op = seq.substr(i, j - i);
                i = j + 1;
                const int k = op.size() > 1 ? std::atoi(op.c_str() + 1) : 0;
                std::fprintf(stderr, "TP_ONLY: %s\n", op.c_str());
                if (op[0] == 's') for (int q = 0; q < k; ++q) tok = tp.step_argmax(tok, pos++);
                else if (op[0] == 'S') for (int q = 0; q < k; ++q) { const auto & l = tp.step(tok, pos++); tok = argmax(l.data(), l.size()); }
                else if (op[0] == 'r') { tp.restore(s0); pos = L; }
                else if (op[0] == 'v') { std::vector<int> d(k, tok); tp.verify(d, pos); }
                else if (op[0] == 'c') { tp.commit(k); pos += k; }
            }
            std::fprintf(stderr, "TP_ONLY: ok\n");
            return 0;
        }
        {
            sycl::queue q = ink::make_queue();
            ink::Model model(q, f, true);
            ink::FastEngine eng(q, model, n_ctx, true, chunk, kv);
            V = eng.hp().n_vocab;
            struct W {  // FastEngine with the Snapshot name the script uses
                ink::FastEngine & e;
                using Snapshot = ink::FastEngine::Snapshot;
                std::vector<float> prefill(const std::vector<int> & t, int p) { return e.prefill(t, p); }
                const std::vector<float> & step(int t, int p) { return e.step(t, p); }
                int step_argmax(int t, int p) { return e.step_argmax(t, p); }
                int step_sample(int t, int p, float temp, uint64_t s) { return e.step_sample(t, p, temp, s); }
                const std::vector<float> & verify(const std::vector<int> & t, int p) { return e.verify(t, p); }
                std::vector<int32_t> verify_argmax(const std::vector<int> & t, int p) { return e.verify_argmax(t, p); }
                std::array<int, 2> verify_sample(const std::vector<int> & t, int p, float temp, uint64_t s) { return e.verify_sample(t, p, temp, s); }
                void commit(int k) { e.commit(k); }
                void save(Snapshot & s, int p) { e.save(s, p); }
                void restore(const Snapshot & s) { e.restore(s); }
            } w{eng};
            std::printf("single card: weights %.0f MiB\n", model.weight_bytes / 1048576.0);
            a = script(w, L, V);
        }
        if (std::getenv("TP_SELF")) {  // baseline: the single-card engine against itself (its run-to-run noise)
            sycl::queue q = ink::make_queue();
            ink::Model model(q, f, true);
            ink::FastEngine eng(q, model, n_ctx, true, chunk, kv);
            struct W {
                ink::FastEngine & e;
                using Snapshot = ink::FastEngine::Snapshot;
                std::vector<float> prefill(const std::vector<int> & t, int p) { return e.prefill(t, p); }
                const std::vector<float> & step(int t, int p) { return e.step(t, p); }
                int step_argmax(int t, int p) { return e.step_argmax(t, p); }
                int step_sample(int t, int p, float temp, uint64_t s) { return e.step_sample(t, p, temp, s); }
                const std::vector<float> & verify(const std::vector<int> & t, int p) { return e.verify(t, p); }
                std::vector<int32_t> verify_argmax(const std::vector<int> & t, int p) { return e.verify_argmax(t, p); }
                std::array<int, 2> verify_sample(const std::vector<int> & t, int p, float temp, uint64_t s) { return e.verify_sample(t, p, temp, s); }
                void commit(int k) { e.commit(k); }
                void save(Snapshot & s, int p) { e.save(s, p); }
                void restore(const Snapshot & s) { e.restore(s); }
            } w{eng};
            b = script(w, L, V);
        } else {
            ink::TpEngine tp(f, n_ctx, chunk, kv, devs);
            struct W {
                ink::TpEngine & e;
                using Snapshot = ink::TpEngine::Snapshot;
                std::vector<float> prefill(const std::vector<int> & t, int p) { return e.prefill(t, p); }
                const std::vector<float> & step(int t, int p) { return e.step(t, p); }
                int step_argmax(int t, int p) { return e.step_argmax(t, p); }
                int step_sample(int t, int p, float temp, uint64_t s) { return e.step_sample(t, p, temp, s); }
                const std::vector<float> & verify(const std::vector<int> & t, int p) { return e.verify(t, p); }
                std::vector<int32_t> verify_argmax(const std::vector<int> & t, int p) { return e.verify_argmax(t, p); }
                std::array<int, 2> verify_sample(const std::vector<int> & t, int p, float temp, uint64_t s) { return e.verify_sample(t, p, temp, s); }
                void commit(int k) { e.commit(k); }
                void save(Snapshot & s, int p) { e.save(s, p); }
                void restore(const Snapshot & s) { e.restore(s); }
            } w{tp};
            b = script(w, L, V, &a.seq);
        }
        int fails = 0, ties = 0;
        double kmax = 0;
        for (size_t i = 0; i < a.logits.size(); ++i) {
            const double k = kl(a.logits[i].data(), b.logits[i].data(), V);
            const int ta = argmax(a.logits[i].data(), V), tb = argmax(b.logits[i].data(), V);
            kmax = std::max(kmax, k);
            // the single-card engine is not bit-reproducible (float atomics in attention and the experts): against
            // itself it measured max KL 2.5e-2 over this script (TP_SELF=1) with a 1,500-token prompt, and 7.6e-2 with
            // 4,096 tokens (Arc Pro B50, 2026-12-15), so the split must stay within 1e-1.
            // A different top-1 is a near tie, not an error, when the two tokens are within 0.1 logits on both
            // engines (B50 vs B580 split, 4096-token prompt: 23.075 vs 23.016 single, 23.200 vs 23.204 split)
            const double ga = a.logits[i][ta] - a.logits[i][tb], gb = b.logits[i][tb] - b.logits[i][ta];
            const bool tie = ta != tb && ga < 0.1 && gb < 0.1;
            const bool ok = (ta == tb || tie) && k < 1e-1;
            if (!ok) ++fails;
            ties += ok && tie;
            if (!ok || tie || std::getenv("VERBOSE"))
                std::printf("%-5s %-32s top %6d / %6d  KL %.2e  gaps %.3f / %.3f\n", ok ? (tie ? "tie" : "ok") : "FAIL", a.label[i].c_str(), ta, tb, k, ga, gb);
        }
        int sdiff = 0;
        for (size_t i = 0; i < a.sampled.size(); ++i) {
            sdiff += a.sampled[i] != b.sampled[i];
            if (a.sampled[i] != b.sampled[i]) std::printf("sampled %zu: %d / %d\n", i, a.sampled[i], b.sampled[i]);
        }
        std::printf("%zu logit rows: %d differ in top-1 or KL >= 1e-1 (%d near ties accepted), max KL %.2e; sampled tokens: %d of %zu differ%s\n", a.logits.size(),
                    fails, ties, kmax, sdiff, a.sampled.size(), sdiff ? " (a near tie can flip a sample)" : "");
        std::printf("timing          single   split\n");
        std::printf("  decode ms     %6.2f  %6.2f\n", a.step_ms, b.step_ms);
        std::printf("  verify 8 ms   %6.2f  %6.2f\n", a.verify8_ms, b.verify8_ms);
        std::printf("  prompt tok/s  %6.0f  %6.0f\n", a.prefill_tps, b.prefill_tps);
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
