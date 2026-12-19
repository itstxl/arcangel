// The int8 CPU expert path (CpuExperts) against the float one, and its speed from RAM at Nano's sizes.
#include "mistral5_cpu.h"
#include "quant.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace ink;

int main(int argc, char ** argv) {
    if (!mistral5::CpuExperts::supports(q::IQ2_XXS, q::IQ2_XXS)) return 0;
    const int latent = 768, hidden = 4096, experts = argc > 1 ? atoi(argv[1]) : 256;
    const size_t ub = (size_t) hidden * latent / 256 * 66, db = ub;
    std::mt19937 rng(7);
    std::vector<uint8_t> w((ub + db) * experts);
    for (auto & b : w) b = (uint8_t) rng();
    for (size_t i = 0; i < w.size(); i += 66) { w[i] = (uint8_t) rng(); w[i + 1] = 0x10 + rng() % 3; }
    std::vector<float> x(8 * latent), y(8 * latent), ref(latent);
    for (auto & v : x) v = std::normal_distribution<float>(0, 1)(rng);
    mistral5::CpuExperts cpu;
    std::printf("threads %d\n", cpu.threads());
    // correctness: one expert, one token, against the float path
    {
        mistral5::CpuExperts::Job j{w.data(), w.data() + ub, 1, {0}, {1.0f}};
        cpu.run(&j, 1, 1, x.data(), y.data(), latent, hidden);
        mistral5::cpu_expert(w.data(), q::IQ2_XXS, w.data() + ub, q::IQ2_XXS, latent, hidden, x.data(), ref.data());
        double num = 0, den = 0;
        for (int i = 0; i < latent; ++i) { num += (y[i] - ref[i]) * (y[i] - ref[i]); den += ref[i] * ref[i]; }
        std::printf("relative error vs float: %.4f\n", std::sqrt(num / den));
    }
    auto bench = [&](int n, int T, int share) {
        std::vector<mistral5::CpuExperts::Job> jobs(n);
        const int reps = 200;
        double tot = 0;
        for (int r = 0; r < reps; ++r) {
            for (int j = 0; j < n; ++j) {
                const int e = (int) (rng() % experts);
                jobs[j] = {w.data() + e * (ub + db), w.data() + e * (ub + db) + ub, 0, {}, {}};
                for (int t = 0; t < T; ++t)
                    if (t == 0 || (int) (rng() % 100) < share) { jobs[j].token[jobs[j].tokens] = t; jobs[j].weight[jobs[j].tokens++] = 0.1f; }
            }
            const auto a = std::chrono::steady_clock::now();
            cpu.run(jobs.data(), n, T, x.data(), y.data(), latent, hidden);
            tot += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        }
        std::printf("experts %2d tokens %d share %3d%%: %8.1f us (%.1f us an expert)\n", n, T, share, tot / reps, tot / reps / n);
    };
    for (int n : {1, 2, 3, 4, 6, 10}) bench(n, 1, 0);
    bench(6, 2, 30);
    bench(12, 4, 30);
    bench(24, 8, 30);
    return 0;
}
