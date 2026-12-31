// test-shared MODEL-00001-of-00002.gguf DEV_A DEV_B [N_STEPS] : ink_open_shared (one Qwen4 engine a card, one pinned host
// copy of the experts and one mapping of the n-gram table) against a single engine on each card (ink_open with
// ARCANGEL_DEVICE). The same prompt, greedy: the shared engines must give the single engines' tokens and close logits,
// with both cards decoding at once (two threads), and each handle must keep working after the other one is closed,
// in either order (closing card A's handle first leaves card B reading the experts card A's model loaded).
// Through the C API, as the server uses it; links libinkling.so (no device link of its own).
#include "../src/compat_win.h"  // _WIN32 setenv/unsetenv shims; no-op on Linux. Relative
                         // path: this target carries no src include dir (pure C-API test).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void * ink_open(const char * path, int n_ctx, int prompt_chunk, int kv_bits);
int ink_open_shared(const char * path, int n, const int * devs, const int * n_ctx, int prompt_chunk, const int * kv_bits,
                    void ** out);
void ink_close(void * h);
const char * ink_error();
int ink_n_vocab(void * h);
int ink_prefill(void * h, const int32_t * toks, int n, int pos0, float * logits);
int ink_step(void * h, int32_t tok, int pos, float * logits);
}

namespace {

constexpr int N_CTX = 8192, KV_BITS = 8;

void check(int rc, const char * what) {
    if (rc < 0) throw std::runtime_error(std::string(what) + ": " + ink_error());
}

// A decode from the prompt, or its continuation: the greedy tokens and the logits each was picked from.
struct Run {
    std::vector<int32_t> toks;
    std::vector<std::vector<float>> logits;
};

struct Decoder {
    void * h;
    int nv;
    std::vector<float> l;
    int pos = 0;
    Run run;
    Decoder(void * h_) : h(h_), nv(ink_n_vocab(h_)), l((size_t) nv) {}
    void prompt(const std::vector<int32_t> & p) {
        check(ink_prefill(h, p.data(), (int) p.size(), 0, l.data()), "prefill");
        pos = (int) p.size();
    }
    void steps(int n) {
        for (int s = 0; s < n; ++s) {
            const int32_t t = (int32_t) (std::max_element(l.begin(), l.end()) - l.begin());
            run.toks.push_back(t);
            run.logits.push_back(l);
            check(ink_step(h, t, pos++, l.data()), "step");
        }
    }
};

std::vector<int32_t> make_prompt() {  // fixed, ordinary token ids (no specials)
    std::vector<int32_t> p;
    uint32_t x = 12345;
    for (int i = 0; i < 96; ++i) {
        x = x * 1103515245u + 12345u;
        p.push_back((int32_t) (1000 + (x >> 8) % 90000));
    }
    return p;
}

Run single(const char * path, int dev, const std::vector<int32_t> & prompt, int steps) {
    setenv("ARCANGEL_DEVICE", std::to_string(dev).c_str(), 1);
    void * h = ink_open(path, N_CTX, 0, KV_BITS);
    unsetenv("ARCANGEL_DEVICE");
    if (!h) throw std::runtime_error(std::string("ink_open: ") + ink_error());
    Decoder d(h);
    d.prompt(prompt);
    d.steps(steps);
    ink_close(h);
    return d.run;
}

int failures = 0;

// the shared engine's decode against the single engine's on the same card, step by step
void compare(const char * name, const Run & got, const Run & ref) {
    const size_t n = std::min(got.toks.size(), ref.toks.size());
    size_t same = 0;
    while (same < n && got.toks[same] == ref.toks[same]) ++same;
    double max_diff = 0.0;
    for (size_t s = 0; s < std::min(same + 1, n); ++s) {  // logits match while the tokens fed in match
        const auto & a = got.logits[s];
        const auto & b = ref.logits[s];
        for (size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, (double) std::fabs(a[i] - b[i]));
    }
    const bool ok = same == n && max_diff < 0.5;
    std::printf("%-38s %s: %zu of %zu greedy tokens match, max |logit diff| %.4g\n", name, ok ? "PASS" : "FAIL", same, n,
                max_diff);
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL-00001-of-00002.gguf DEV_A DEV_B [N_STEPS]\n", argv[0]);
        return 2;
    }
    const char * path = argv[1];
    const int A = std::atoi(argv[2]), B = std::atoi(argv[3]);
    const int N = argc > 4 ? std::atoi(argv[4]) : 32, M = N / 2;  // M: steps after the other handle is closed
    const std::vector<int32_t> prompt = make_prompt();
    try {
        std::printf("single engines (references), %d + %d steps each\n", N, M);
        const Run refA = single(path, A, prompt, N + M);
        const Run refB = single(path, B, prompt, N + M);

        const int devs[2] = {A, B}, ctx[2] = {N_CTX, N_CTX}, kv[2] = {KV_BITS, KV_BITS};
        void * h[2] = {nullptr, nullptr};

        // 1. both cards at once; then card A's handle (its model holds the experts) closed while card B goes on
        check(ink_open_shared(path, 2, devs, ctx, 0, kv, h), "ink_open_shared");
        {
            Decoder da(h[0]), db(h[1]);
            std::exception_ptr ea, eb;
            std::thread ta([&] { try { da.prompt(prompt); da.steps(N); } catch (...) { ea = std::current_exception(); } });
            std::thread tb([&] { try { db.prompt(prompt); db.steps(N); } catch (...) { eb = std::current_exception(); } });
            ta.join();
            tb.join();
            if (ea) std::rethrow_exception(ea);
            if (eb) std::rethrow_exception(eb);
            ink_close(h[0]);
            db.steps(M);  // card B on the experts card A's (closed) handle loaded
            ink_close(h[1]);
            compare("shared, card A (side by side)", da.run, refA);
            compare("shared, card B (A's handle closed)", db.run, refB);
        }

        // 2. the other order: card B's handle closed first, card A alone
        check(ink_open_shared(path, 2, devs, ctx, 0, kv, h), "ink_open_shared (again)");
        ink_close(h[1]);
        {
            Decoder da(h[0]);
            da.prompt(prompt);
            da.steps(N + M);
            ink_close(h[0]);
            compare("shared, card A (B's handle closed)", da.run, refA);
        }

        // 3. bad arguments fail cleanly, leaving nothing open
        const int twice[2] = {A, A};
        if (ink_open_shared(path, 2, twice, ctx, 0, kv, h) >= 0) {
            std::printf("%-38s FAIL: accepted the same card twice\n", "ink_open_shared rejects bad devices");
            ++failures;
        } else {
            std::printf("%-38s PASS: %s\n", "ink_open_shared rejects bad devices", ink_error());
        }
    } catch (const std::exception & e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
