// test-cpu-experts MODEL.gguf [LAYER ...]
//
// The CPU experts (expert offloading, src/cpu_experts.cpp) against a float reference, for every layer whose expert
// formats the CPU computes (default: all layers). Each layer's gate-up and down are loaded the way offloading loads
// them (repacked, in pinned host memory: no GPU kernel runs), then for random activations and a random choice of
// experts: CpuExperts::run (one token) and run_batch (3 tokens, sharing some experts) against the same computation
// from the file's bytes, decoded with the engine's reference decoders (quant.h decode32). The check: a reference that
// rounds the activations (x, and the SITU output before the down) to int8 in blocks of 32 as the CPU path does, so
// only the summation order differs and a wrong weight decode shows plainly (limit 1e-3). The error against a float
// reference is printed too, for information: the int8 activations alone cost 1-13% of the output on random inputs,
// the same for every format (and as on the GPU's int8 paths).
// Every check runs for each kernel ISA the CPU has (AVX2, AVX-VNNI, AVX-VNNI-INT8, AVX-512 VNNI) and for the one
// INK_CPU_ISA forces (on a CPU without it CpuExperts takes the best below it: said, and not run twice).
// INK_CPU_BENCH=N also times each layer: the median of N calls of run (one token) and of run_batch (4 tokens), with
// fresh random experts per call.
#include "cpu_experts.h"
#include "device.h"
#include "gguf_file.h"
#include "model.h"
#include "quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace ink;

namespace {

// row r (of ne[1] x experts) of a file-format tensor, decoded to float
std::vector<float> row_f32(const GgufTensor & t, int64_t r) {
    const TypeInfo * ti = type_info(t.type);
    const q::BlockShape bs = q::shape(t.type);
    const size_t rb = (size_t) (t.ne[0] / ti->block_elems) * ti->block_bytes;
    const uint8_t * row = t.data + (size_t) r * rb;
    std::vector<float> y((size_t) t.ne[0]);
    for (int64_t e0 = 0; e0 < t.ne[0]; e0 += 32) q::decode32(t.type, row + (size_t) (e0 / bs.elems) * bs.bytes, (int) ((e0 % bs.elems) / 32), y.data() + e0);
    return y;
}

// x -> its int8 rounding per block of 32 (amax / 127, as CpuExperts' quantize), back in float
void round_q8(float * x, int n) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[32 * b + j]));
        const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
        for (int j = 0; j < 32; ++j) x[32 * b + j] = (float) std::lrint(x[32 * b + j] * is) * s;
    }
}

float situ(float gg, float uu, float beta, float lb) {
    const float g = beta * std::tanh(gg / beta) / (1.0f + std::exp(-gg));
    return g * (lb > 0.0f ? lb * std::tanh(uu / lb) : uu);
}

// y[D] for one token: sum_k wts[k] * down_e(SITU(gate_e x, up_e x))
std::vector<float> reference(const GgufTensor & gu, const GgufTensor & dn, const float * x_in, const int32_t * ids, const float * wts, int nu,
                             int nff, int D, float beta, float lb, bool q8) {
    std::vector<float> xs(x_in, x_in + D);
    if (q8) round_q8(xs.data(), D);
    const float * x = xs.data();
    std::vector<double> y((size_t) D, 0.0);
    for (int k = 0; k < nu; ++k) {
        const int e = ids[k];
        std::vector<float> act((size_t) nff);
        for (int i = 0; i < nff; ++i) {
            const std::vector<float> g = row_f32(gu, (int64_t) e * gu.ne[1] + i), u = row_f32(gu, (int64_t) e * gu.ne[1] + nff + i);
            double gg = 0, uu = 0;
            for (int c = 0; c < D; ++c) gg += (double) g[c] * x[c], uu += (double) u[c] * x[c];
            act[i] = situ((float) gg, (float) uu, beta, lb);
        }
        if (q8) round_q8(act.data(), nff);
        for (int r = 0; r < D; ++r) {
            const std::vector<float> w = row_f32(dn, (int64_t) e * D + r);
            double s = 0;
            for (int i = 0; i < nff; ++i) s += (double) w[i] * act[i];
            y[r] += s * wts[k];
        }
    }
    return std::vector<float>(y.begin(), y.end());
}

// the hyperparameters this test needs, from the GGUF header
Hparams read_hp(const GgufFile & f) {
    const std::string a = f.get("general.architecture").s + ".";
    auto gi = [&](const std::string & k) { return (int) f.get(a + k).as_int(); };
    auto gf = [&](const std::string & k) { return (float) f.get(a + k).as_float(); };
    Hparams h;
    h.n_embd = gi("embedding_length");
    h.n_layer = gi("block_count");
    h.n_expert = gi("expert_count");
    h.n_used = gi("expert_used_count");
    h.n_ff = gi("expert_feed_forward_length");
    h.situ_beta = gf("activation.situ_beta");
    h.situ_lb = gf("activation.situ_linear_beta");
    return h;
}

double rel_err(const float * a, const float * b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) num += (double) (a[i] - b[i]) * (a[i] - b[i]), den += (double) b[i] * b[i];
    return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr, "usage: %s MODEL.gguf [LAYER ...]\n", argv[0]);
            return 2;
        }
        const GgufFile f(argv[1]);
        const Hparams h = read_hp(f);
        std::vector<int> layers;
        for (int i = 2; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
        if (layers.empty())
            for (int i = 0; i < h.n_layer; ++i) layers.push_back(i);
        sycl::queue q = make_queue(false);  // for the pinned host memory only
        // a CpuExperts per ISA
        std::vector<std::string> isas;
        for (int i = 0; i < CPU_ISA_COUNT; ++i)
            if (cpu_has((CpuIsa) i)) isas.push_back(cpu_isa_key((CpuIsa) i));
        const char * forced = getenv("INK_CPU_ISA");
        const std::string forced_s = forced ? forced : "";
        if (!forced_s.empty() && std::find(isas.begin(), isas.end(), forced_s) == isas.end()) isas.push_back(forced_s);
        std::vector<std::unique_ptr<CpuExperts>> cpus;
        for (const std::string & isa : isas) {
            setenv("INK_CPU_ISA", isa.c_str(), 1);
            auto c = std::make_unique<CpuExperts>();
            if (isa != cpu_isa_key(c->isa_kind()) || !cpu_has(CpuIsa::AVX2)) std::printf("INK_CPU_ISA=%s runs [%s]\n", isa.c_str(), c->isa());
            bool dup = false;
            for (auto & o : cpus) dup |= std::string(o->isa()) == c->isa();
            if (!dup) cpus.push_back(std::move(c));
        }
        if (forced) setenv("INK_CPU_ISA", forced_s.c_str(), 1);
        else unsetenv("INK_CPU_ISA");
        std::printf("testing ISA:");
        for (auto & c : cpus) std::printf(" [%s]", c->isa());
        std::printf("\n");
        const int D = h.n_embd, nu = h.n_used, nff = h.n_ff, NB = 3;
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        int tested = 0, failed = 0;
        double worst = 0;
        for (int ip : layers) {
            const std::string p = "blk." + std::to_string(ip) + ".";
            const GgufTensor * tg = f.tensor(p + "ffn_gate_up_exps.weight"), * td = f.tensor(p + "ffn_down_exps.weight");
            if (!tg || !td) continue;
            std::vector<void *> allocs;
            uint64_t total = 0;
            const W gu = load_weight(q, tg, tg->name, total, allocs, true, true), dn = load_weight(q, td, td->name, total, allocs, true, true);
            const TypeInfo * tig = type_info(tg->type), * tid = type_info(td->type);
            if (!CpuExperts::supports(gu.ktype) || !CpuExperts::supports(dn.ktype)) {
                std::printf("skip  layer %2d: %s / %s (not a CPU format)\n", ip, tig->name, tid->name);
                for (void * a : allocs) sycl::free(a, q);
                continue;
            }
            // NB tokens; token 1 shares two experts with token 0 (the batch reads those once)
            std::vector<float> x((size_t) NB * D), wts((size_t) NB * nu);
            std::vector<int32_t> ids((size_t) NB * nu);
            for (auto & v : x) v = nd(rng);
            std::uniform_int_distribution<int> ue(0, h.n_expert - 1);
            for (int t = 0; t < NB; ++t) {
                float ws = 0;
                for (int k = 0; k < nu; ++k) {
                    int e;
                    bool dup;
                    do {
                        e = t == 1 && k < 2 ? ids[k] : ue(rng);
                        dup = false;
                        for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * nu + j] == e;
                    } while (dup);
                    ids[(size_t) t * nu + k] = e;
                    wts[(size_t) t * nu + k] = 0.5f + (float) (rng() % 100) / 100.0f;
                    ws += wts[(size_t) t * nu + k];
                }
                for (int k = 0; k < nu; ++k) wts[(size_t) t * nu + k] /= ws;
            }
            // the references (int8-rounded activations; float for token 0), once for all ISAs
            std::vector<std::vector<float>> refs(NB);
            std::vector<float> ref_f;
            for (int t = 0; t < NB; ++t) {
                const float * xt = x.data() + (size_t) t * D;
                const int32_t * it = ids.data() + (size_t) t * nu;
                const float * wt = wts.data() + (size_t) t * nu;
                refs[t] = reference(*tg, *td, xt, it, wt, nu, nff, D, h.situ_beta, h.situ_lb, true);
                if (t == 0) ref_f = reference(*tg, *td, xt, it, wt, nu, nff, D, h.situ_beta, h.situ_lb, false);
            }
            bool all_ok = true;
            for (auto & cp : cpus) {
                CpuExperts & cpu = *cp;
                std::vector<float> y1((size_t) D), yb((size_t) NB * D);
                cpu.run(gu, nullptr, dn, nullptr, x.data(), ids.data(), wts.data(), nu, nff, D, h.situ_beta, h.situ_lb, y1.data());
                cpu.run_batch(gu, nullptr, dn, nullptr, x.data(), ids.data(), wts.data(), NB, nu, nff, D, h.situ_beta, h.situ_lb, yb.data());
                const double e1 = rel_err(y1.data(), refs[0].data(), D), ef = rel_err(y1.data(), ref_f.data(), D);
                double eb = 0;
                for (int t = 0; t < NB; ++t) eb = std::max(eb, rel_err(yb.data() + (size_t) t * D, refs[t].data(), D));
                const bool ok = e1 < 1e-3 && eb < 1e-3;
                all_ok &= ok;
                worst = std::max({worst, e1, eb});
                std::printf("%-5s layer %2d [%s]: %-7s / %-7s  relative error, against int8 activations: one token %.2e, batch of %d %.2e"
                            " (against float: %.2e)\n", ok ? "ok" : "FAIL", ip, cpu.isa(), tig->name, tid->name, e1, NB, eb, ef);
            }
            ++tested;
            failed += !all_ok;
            // INK_CPU_BENCH=N: time N one-token calls (run) and N calls for 4 tokens (run_batch), fresh random experts each
            const char * be = getenv("INK_CPU_BENCH");
            for (size_t ci = 0; be && ci < cpus.size(); ++ci) {
                CpuExperts & cpu = *cpus[ci];
                const int iters = std::max(1, std::atoi(be)), NT = 4;
                std::vector<double> t1v, t4v;
                std::vector<float> bx((size_t) NT * D), bw((size_t) NT * nu, 1.0f / nu), by((size_t) NT * D);
                std::vector<int32_t> bi((size_t) NT * nu);
                for (auto & v : bx) v = nd(rng);
                std::uniform_int_distribution<int> be_(0, h.n_expert - 1);
                auto pick_ids = [&](int n) {
                    for (int t = 0; t < n; ++t)
                        for (int k = 0; k < nu; ++k) {
                            int e;
                            bool dup;
                            do {
                                e = be_(rng);
                                dup = false;
                                for (int j = 0; j < k; ++j) dup |= bi[(size_t) t * nu + j] == e;
                            } while (dup);
                            bi[(size_t) t * nu + k] = e;
                        }
                };
                for (int it = 0; it < iters + 3; ++it) {
                    pick_ids(1);
                    auto a = std::chrono::steady_clock::now();
                    cpu.run(gu, nullptr, dn, nullptr, bx.data(), bi.data(), bw.data(), nu, nff, D, h.situ_beta, h.situ_lb, by.data());
                    auto b = std::chrono::steady_clock::now();
                    pick_ids(NT);
                    auto c = std::chrono::steady_clock::now();
                    cpu.run_batch(gu, nullptr, dn, nullptr, bx.data(), bi.data(), bw.data(), NT, nu, nff, D, h.situ_beta, h.situ_lb, by.data());
                    auto d = std::chrono::steady_clock::now();
                    if (it < 3) continue;  // warm-up
                    t1v.push_back(std::chrono::duration<double, std::micro>(b - a).count());
                    t4v.push_back(std::chrono::duration<double, std::micro>(d - c).count());
                }
                std::sort(t1v.begin(), t1v.end());
                std::sort(t4v.begin(), t4v.end());
                std::printf("bench layer %2d [%s]: %-7s / %-7s  run (1 token) median %.1f us, run_batch (%d tokens) median %.1f us\n", ip, cpu.isa(), tig->name,
                            tid->name, t1v[t1v.size() / 2], NT, t4v[t4v.size() / 2]);
            }
            for (void * a : allocs) sycl::free(a, q);
        }
        std::printf("%d layers tested, worst relative error %.2e (limit 1e-3): %s\n", tested, worst, failed || !tested ? "FAILED" : "ok");
        return failed || !tested ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
