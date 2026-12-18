// prefill_logits MODEL.gguf N_TOKENS OUT.bin [N_CTX] : prefill N_TOKENS pseudo-random token ids (fixed seed) and
// write the last position's logits (float32) to OUT.bin; then 4 greedy decode steps, their logits appended.
// Compare two builds or two env settings with tools/logits_kl.py.
// INK_FORCE=t1,t2,...: feed these tokens to the decode steps instead of the greedy picks, so two runs compare the
// same inputs (a near tie that flips one top-1 otherwise sends the two runs down different texts).
#include "fast.h"
#include "gguf_file.h"
#include "model.h"
#include "device.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s MODEL.gguf N_TOKENS OUT.bin [N_CTX]\n", argv[0]); return 2; }
    const int n = std::atoi(argv[2]);
    const int n_ctx = argc > 4 ? std::atoi(argv[4]) : n + 64;
    ink::GgufFile f(argv[1]);
    sycl::queue q = ink::make_queue(false);
    ink::Model model(q, f, true);
    const int chunk = std::getenv("INK_CHUNK") ? std::atoi(std::getenv("INK_CHUNK")) : 1024;
    ink::FastEngine eng(q, model, n_ctx, false, chunk);
    std::vector<int> toks(n);
    uint32_t x = 12345;
    for (int i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; toks[i] = 300 + (int) ((x >> 8) % 60000); }
    FILE * o = std::fopen(argv[3], "wb");
    std::vector<float> lg = eng.prefill(toks, 0);
    std::fwrite(lg.data(), 4, lg.size(), o);
    std::vector<int> force;
    if (const char * e = std::getenv("INK_FORCE"))
        for (const char * c = e; *c;) {
            force.push_back(std::atoi(c));
            while (*c && *c != ',') ++c;
            if (*c) ++c;
        }
    for (int s = 0; s < 4; ++s) {
        const int t = s < (int) force.size() ? force[s] : (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        lg = eng.step(t, n + s);
        std::fwrite(lg.data(), 4, lg.size(), o);
    }
    std::fclose(o);
    std::printf("wrote %s (%d tokens, chunk %d)\n", argv[3], n, eng.prefill_chunk());
    return 0;
}
