// test-qwen4-cpu MODEL-00001-of-00002.gguf [LAYER ...]
//
// The Qwen4 CPU experts (the GPU cache's misses, src/qwen4_cpu.cpp) against a reference from the file's bytes, for
// every layer (default) and every expert format the CPU computes: the IQ ones of UD-Q2_K_XL (IQ3_XXS gate-up, IQ3_S /
// IQ4_XS down) and the K-quants. CPU only, no SYCL queue: some random experts of a layer are repacked as the loader
// repacks them (repack_experts / repack_experts_k, qwen4.cpp) into plain memory, then CpuMoe::run (1 token, and 4
// tokens sharing some experts; the two-row kernels and Q4_CPU_OLD's one-row ones) against the same computation from
// the file's blocks decoded with the reference decoders (quant.h decode32). The reference rounds x and the SiLU
// output to int8 per block of 32 (amax / 127) as the CPU does (and takes the Q4_K / Q5_K min terms against the float
// sums, as the CPU does), so only the summation order differs and a wrong decode or a wrong plane offset shows
// plainly (limit 1e-3 relative). Every check runs for each kernel instruction set the CPU has (AVX2, and AVX-512 VNNI
// where present) and for the one Q4_CPU_ISA forces; each result line names its ISA.
#include "gguf_file.h"
#include "qwen4_cpu.h"
#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ink::qwen4 {  // qwen4.cpp: the expert repacks the loader runs on the host copies
void repack_experts(uint32_t type, const uint8_t * src, uint8_t * dst, int cols, int rows, int n_exp);
void repack_experts_k(uint32_t type, const uint8_t * src, uint8_t * dst, int cols, int rows, int n_exp);
}  // namespace ink::qwen4

using namespace ink;

namespace {

// the repacked formats' ids (qwen4.cpp)
constexpr uint32_t IQ3_XXSR = 2018, IQ3_SR = 2021, IQ4_XSR = 2023, Q4_KE = 2032, Q5_KE = 2033, Q6_KE = 2034;

uint32_t repacked(uint32_t t) {
    switch (t) {
        case q::IQ3_XXS: return IQ3_XXSR;
        case q::IQ3_S: return IQ3_SR;
        case q::IQ4_XS: return IQ4_XSR;
        case q::Q4_K: return Q4_KE;
        case q::Q5_K: return Q5_KE;
        case q::Q6_K: return Q6_KE;
        default: return 0;
    }
}

// expert e's matrix [rows x cols] of tensor t, repacked into dst as the loader does
void repack(const GgufTensor & t, int e, uint8_t * dst) {
    const size_t mat = t.n_bytes / t.ne[2];
    const uint8_t * src = t.data + (size_t) e * mat;
    if (t.type == q::IQ3_XXS || t.type == q::IQ3_S || t.type == q::IQ4_XS) qwen4::repack_experts(t.type, src, dst, (int) t.ne[0], (int) t.ne[1], 1);
    else qwen4::repack_experts_k(t.type, src, dst, (int) t.ne[0], (int) t.ne[1], 1);
}

// row r of expert e, decoded to float
std::vector<float> row_f32(const GgufTensor & t, int e, int r) {
    const q::BlockShape bs = q::shape(t.type);
    const size_t rb = (size_t) (t.ne[0] / bs.elems) * bs.bytes;
    const uint8_t * row = t.data + ((size_t) e * t.ne[1] + r) * rb;
    std::vector<float> y((size_t) t.ne[0]);
    for (int64_t e0 = 0; e0 < t.ne[0]; e0 += 32) q::decode32(t.type, row + (size_t) (e0 / bs.elems) * bs.bytes, (int) ((e0 % bs.elems) / 32), y.data() + e0);
    return y;
}

// Q4_K / Q5_K: the dmin x min of each 32-value block of row r (the CPU, as the GPU, takes these terms against the
// float sums of x, not the int8 ones: the reference corrects for that)
std::vector<float> row_mins(const GgufTensor & t, int e, int r) {
    std::vector<float> mn((size_t) t.ne[0] / 32, 0.0f);
    if (t.type != q::Q4_K && t.type != q::Q5_K) return mn;
    const q::BlockShape bs = q::shape(t.type);
    const uint8_t * row = t.data + ((size_t) e * t.ne[1] + r) * (size_t) (t.ne[0] / 256) * bs.bytes;
    for (int64_t sb = 0; sb < t.ne[0] / 256; ++sb) {
        const uint8_t * b = row + sb * bs.bytes;
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            q::scale_min_k4(j, b + 4, sc, m);
            mn[sb * 8 + j] = q::f16(b + 2) * m;
        }
    }
    return mn;
}

// x -> its int8 rounding per block of 32 (amax / 127, as qwen4_cpu.cpp's quant_k), back in float
void round_q8(float * x, int n) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[32 * b + j]));
        const float s = amax / 127.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
        for (int j = 0; j < 32; ++j) x[32 * b + j] = (float) std::lrint(x[32 * b + j] * is) * s;
    }
}

// a decoded row (w, its block mins mn) . x rounded to int8 (xr), the min terms against the float sums of x
double dot(const std::vector<float> & w, const std::vector<float> & mn, const float * xr, const float * x, int n) {
    double s = 0;
    for (int b = 0; b < n / 32; ++b) {
        double fs = 0, rs = 0;
        for (int c = 32 * b; c < 32 * b + 32; ++c) s += (double) w[c] * xr[c], fs += x[c], rs += xr[c];
        s -= (double) mn[b] * (fs - rs);
    }
    return s;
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
            std::fprintf(stderr, "usage: %s MODEL-00001-of-00002.gguf [LAYER ...]\n", argv[0]);
            return 2;
        }
        std::vector<std::unique_ptr<GgufFile>> files;
        files.push_back(std::make_unique<GgufFile>(argv[1]));
        std::string p1 = argv[1];
        const size_t k = p1.find("-00001-of-00002.gguf");
        if (k != std::string::npos) files.push_back(std::make_unique<GgufFile>(p1.replace(k, 20, "-00002-of-00002.gguf")));
        auto find = [&](const std::string & n) -> const GgufTensor * {
            for (auto & f : files)
                if (const GgufTensor * t = f->tensor(n)) return t;
            return nullptr;
        };
        const int n_layer = (int) files[0]->get("qwen4exp.block_count").as_int();
        std::vector<int> layers;
        for (int i = 2; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
        if (layers.empty())
            for (int i = 0; i < n_layer; ++i) layers.push_back(i);

        // the ISAs: each the CPU has (AVX2, AVX-VNNI, AVX-VNNI-INT8, AVX-512 VNNI) and the one Q4_CPU_ISA forces (on a CPU
        // without it, CpuMoe takes the best ISA below it: said, and not tested twice); a two-row and a one-row
        // (Q4_CPU_OLD) CpuMoe each
        std::vector<std::string> isas;
        for (int i = 0; i < CPU_ISA_COUNT; ++i)
            if (cpu_has((CpuIsa) i)) isas.push_back(cpu_isa_key((CpuIsa) i));
        const char * forced = getenv("Q4_CPU_ISA");
        if (forced && *forced && std::find(isas.begin(), isas.end(), std::string(forced)) == isas.end()) isas.push_back(forced);
        struct Isa {
            std::string name;
            std::unique_ptr<qwen4::CpuMoe> rows2, row1;
            int failed = 0;
        };
        std::vector<Isa> runs;
        for (const std::string & isa : isas) {
            setenv("Q4_CPU_ISA", isa.c_str(), 1);
            auto a = std::make_unique<qwen4::CpuMoe>(4);
            setenv("Q4_CPU_OLD", "1", 1);
            auto b = std::make_unique<qwen4::CpuMoe>(4);
            unsetenv("Q4_CPU_OLD");
            const std::string nm = a->isa();
            if (isa != cpu_isa_key(a->isa_kind())) std::printf("Q4_CPU_ISA=%s runs [%s]\n", isa.c_str(), nm.c_str());
            bool dup = false;
            for (auto & r : runs) dup |= r.name == nm;
            if (dup) continue;
            runs.push_back({nm, std::move(a), std::move(b)});
        }
        if (forced) setenv("Q4_CPU_ISA", forced, 1);
        else unsetenv("Q4_CPU_ISA");
        std::printf("testing ISA:");
        for (auto & r : runs) std::printf(" [%s]", r.name.c_str());
        std::printf("\n");

        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int NX = 8;  // experts a run
        int tested = 0, failed = 0;
        for (int il : layers) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const GgufTensor * tg = find(p + "ffn_gate_exps.weight"), * tu = find(p + "ffn_up_exps.weight"), * td = find(p + "ffn_down_exps.weight");
            if (!tg || !tu || !td) continue;
            const uint32_t gk = repacked(tg->type), dk = repacked(td->type);
            const char * gn = type_info(tg->type)->name, * dn = type_info(td->type)->name;
            if (tg->type != tu->type || !qwen4::CpuMoe::supports(gk, dk)) {
                std::printf("skip  layer %2d: gate %s, down %s (not a CPU format)\n", il, gn, dn);
                continue;
            }
            const int D = (int) tg->ne[0], FF = (int) tg->ne[1], NE = (int) tg->ne[2];
            const size_t gs = tg->n_bytes / NE, us = tu->n_bytes / NE, ds = td->n_bytes / NE;
            // NX random experts, repacked side by side (the layer's expert j at + j * stride)
            std::vector<int32_t> ex(NX), slot(NX);
            for (int j = 0; j < NX; ++j) {
                bool dup;
                do {
                    ex[j] = (int32_t) (rng() % NE);
                    dup = false;
                    for (int i = 0; i < j; ++i) dup |= ex[i] == ex[j];
                } while (dup);
                slot[j] = j;
            }
            std::vector<uint8_t> G(gs * NX), U(us * NX), Dm(ds * NX);
            for (int j = 0; j < NX; ++j) repack(*tg, ex[j], G.data() + j * gs), repack(*tu, ex[j], U.data() + j * us), repack(*td, ex[j], Dm.data() + j * ds);
            const qwen4::CpuMoe::Layer L{gk, dk, G.data(), U.data(), Dm.data(), gs, us, ds, D, FF};

            // the reference rows, decoded once
            std::vector<std::vector<float>> rg(NX * FF), ru(NX * FF), rd(NX * D), mg(NX * FF), mu(NX * FF), md(NX * D);
            for (int j = 0; j < NX; ++j) {
                for (int r = 0; r < FF; ++r) {
                    rg[j * FF + r] = row_f32(*tg, ex[j], r), ru[j * FF + r] = row_f32(*tu, ex[j], r);
                    mg[j * FF + r] = row_mins(*tg, ex[j], r), mu[j * FF + r] = row_mins(*tu, ex[j], r);
                }
                for (int r = 0; r < D; ++r) rd[j * D + r] = row_f32(*td, ex[j], r), md[j * D + r] = row_mins(*td, ex[j], r);
            }
            std::vector<double> worst(runs.size(), 0.0);
            for (int T : {1, 4}) {
                // w[j * T + t]: token t uses expert j (each token 4-8 experts of the NX; some shared)
                std::vector<float> x((size_t) T * D), w((size_t) NX * T, 0.0f);
                for (auto & v : x) v = nd(rng);
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < NX; ++j)
                        if (T == 1 || rng() % 3) w[j * T + t] = 0.1f + (float) (rng() % 100) / 200.0f;
                std::vector<float> ref((size_t) T * D, 0.0f);
                for (int t = 0; t < T; ++t) {
                    const float * xt = x.data() + (size_t) t * D;
                    std::vector<float> xr(xt, xt + D);
                    round_q8(xr.data(), D);
                    for (int j = 0; j < NX; ++j) {
                        if (w[j * T + t] == 0.0f) continue;
                        std::vector<float> act(FF);
                        for (int r = 0; r < FF; ++r) {
                            const double g = dot(rg[j * FF + r], mg[j * FF + r], xr.data(), xt, D), u = dot(ru[j * FF + r], mu[j * FF + r], xr.data(), xt, D);
                            act[r] = (float) (g / (1.0 + std::exp(-g)) * u);
                        }
                        std::vector<float> ar = act;
                        round_q8(ar.data(), FF);
                        for (int r = 0; r < D; ++r) ref[(size_t) t * D + r] += (float) (dot(rd[j * D + r], md[j * D + r], ar.data(), act.data(), FF) * w[j * T + t]);
                    }
                }
                for (size_t i = 0; i < runs.size(); ++i)
                    for (qwen4::CpuMoe * m : {runs[i].rows2.get(), runs[i].row1.get()}) {
                        std::vector<float> y((size_t) T * D);
                        m->run(L, NX, slot.data(), w.data(), T, T, x.data(), y.data());
                        worst[i] = std::max(worst[i], rel_err(y.data(), ref.data(), y.size()));
                    }
            }
            ++tested;
            bool all_ok = true;
            for (size_t i = 0; i < runs.size(); ++i) {
                const bool ok = worst[i] < 1e-3;
                all_ok &= ok;
                runs[i].failed += !ok;
                std::printf("%s layer %2d [%s]: gate-up %-7s down %-7s experts %3d..: rel err %.2e\n", ok ? "ok   " : "FAIL ", il, runs[i].name.c_str(), gn,
                            dn, ex[0], worst[i]);
            }
            failed += !all_ok;
        }
        for (auto & r : runs) std::printf("[%s] %d layers, %d failed\n", r.name.c_str(), tested, r.failed);
        std::printf("%d layers, %d failed\n", tested, failed);
        return failed || !tested ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
