// Exercise both native IQ codebooks without a GPU or model download.
#include "mistral5_budget.h"
#include "mistral5_cpu.h"
#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace ink;

int main() {
    // A broad layer benefits from extra slots more than a single hot expert.
    // Keep an unprofiled layer's share, skip dense layers, never round up.
    const std::vector<size_t> slots{10, 0, 10, 20};
    const std::vector<std::vector<uint64_t>> routes{{50, 0, 0, 0, 0}, {}, {10, 10, 10, 10, 10}, {0, 0}};
    auto budgets = mistral5::expert_ram_budgets(slots, routes, 90, 0);
    if (budgets != std::vector<size_t>{20, 0, 40, 30}) return 1;
    for (size_t ram = 0; ram <= 150; ++ram) {
        budgets = mistral5::expert_ram_budgets(slots, routes, ram, 40);
        if (std::accumulate(budgets.begin(), budgets.end(), size_t{0}) > ram || budgets[1] ||
            budgets[3] != ram / 3 || budgets[0] > 50 || budgets[2] > 50) return 1;
    }
    // Hybrid layers: hot experts are larger and live in their own pool. Budgets stay whole slots of the right
    // pool, never more hot slots than hot experts, and never exceed the RAM given.
    const std::vector<mistral5::ExpertSlots> mixed{{20, 10, 2}, {}, {20, 10, 1}};
    const std::vector<std::vector<uint64_t>> mixed_routes{{40, 30, 5, 5, 5}, {}, {10, 10, 10, 10, 10}};
    for (size_t ram = 0; ram <= 200; ++ram) {
        const auto b = mistral5::expert_ram_budgets(mixed, mixed_routes, ram, 25);
        if (b[0][0] + b[0][1] + b[2][0] + b[2][1] > ram || b[1][0] || b[1][1]) return 1;
        if (b[0][0] % 20 || b[0][0] > 40 || b[0][1] % 10 || b[0][1] > 30) return 1;
        if (b[2][0] % 20 || b[2][0] > 20 || b[2][1] % 10 || b[2][1] > 40) return 1;
    }
    if (!mistral5::cpu_supported(q::IQ2_S, q::IQ3_S)) return 0;
    if (mistral5::cpu_supported(q::MXFP4, q::IQ2_S)) return 1;
    constexpr int latent = 256, hidden = 512;
    std::mt19937 rng(42);
    auto matrix = [&](uint32_t type) {
        const int stride = q::shape(type).bytes;
        std::vector<uint8_t> data(latent * hidden / 256 * stride);
        for (auto & b : data) b = (uint8_t) rng();
        for (size_t i = 0; i < data.size(); i += stride) {
            data[i] = (uint8_t) rng();
            data[i + 1] = 0x10 + rng() % 5;
        }
        return data;
    };
    auto reference = [](const uint8_t * data, uint32_t type, int rows, const std::vector<float> & x) {
        std::vector<float> out(rows);
        for (auto & y : out) {
            double sum = 0;
            for (size_t col = 0; col < x.size(); col += 256, data += q::shape(type).bytes) {
                for (int c = 0; c < 8; ++c) {
                    float w[32];
                    q::decode32(type, data, c, w);
                    for (int i = 0; i < 32; ++i) sum += w[i] * x[col + 32 * c + i];
                }
            }
            y = (float) sum;
        }
        return out;
    };
    std::vector<float> input(latent), output(latent);
    for (auto & v : input) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (auto up : {q::IQ2_S, q::IQ3_S, q::IQ2_XXS}) for (auto down : {q::IQ2_S, q::IQ3_S, q::IQ2_XXS}) {
        auto a = matrix(up), b = matrix(down);
        auto mid = reference(a.data(), up, hidden, input);
        for (auto & v : mid) {  // spelled out, not the shared helper: it must catch a wrong activation
            const float act = std::fmax(0.0f, 16.0f * std::tanh(v / 16.0f));
            v = act * act;
        }
        auto expected = reference(b.data(), down, latent, mid);
        mistral5::cpu_expert(a.data(), up, b.data(), down, latent, hidden, input.data(), output.data());
        for (int i = 0; i < latent; ++i) {
            if (!std::isfinite(output[i]) || std::abs(expected[i] - output[i]) > 2e-5f * (1 + std::abs(expected[i]))) {
                std::fprintf(stderr, "formats %u/%u row %d expected %g got %g\n", up, down, i, expected[i], output[i]);
                return 1;
            }
        }
    }
    // Check MXFP4 CPU offload with int8 activations against independent scalar decoding.
    if (!mistral5::CpuExperts::supports(q::MXFP4, q::MXFP4)) return 1;
    auto mx = [&](int rows, int cols) {
        std::vector<uint8_t> w((size_t) rows * cols / 32 * 17);
        for (auto & b : w) b = (uint8_t) rng();
        for (size_t i = 0; i < w.size(); i += 17) w[i] = 120 + rng() % 3;
        return w;
    };
    auto scalar = [](const std::vector<uint8_t> & w, int rows, int cols, const std::vector<float> & v) {
        std::vector<float> y(rows);
        for (int r = 0; r < rows; ++r) for (int b = 0; b < cols / 32; ++b) {
            float vals[32]; q::decode32(q::MXFP4, w.data() + ((size_t) r * cols / 32 + b) * 17, 0, vals);
            for (int i = 0; i < 32; ++i) y[r] += vals[i] * v[b * 32 + i];
        }
        return y;
    };
    const auto mu = mx(hidden, latent), md = mx(latent, hidden);
    auto mid = scalar(mu, hidden, latent, input);
    for (auto & v : mid) { const float a = std::fmax(0.0f, 16.0f * std::tanh(v / 16.0f)); v = a * a; }
    auto expect = scalar(md, latent, hidden, mid);
    mistral5::CpuExperts cpu(2);
    mistral5::CpuExperts::Job job{mu.data(), md.data(), 1, {0}, {1.0f}, q::MXFP4, q::MXFP4};
    cpu.run(&job, 1, 1, input.data(), output.data(), latent, hidden);
    double err = 0, norm = 0;
    for (int i = 0; i < latent; ++i) { err += std::pow(output[i] - expect[i], 2); norm += expect[i] * expect[i]; }
    if (!(std::sqrt(err / norm) <= 0.04)) { std::fprintf(stderr, "MXFP4 relative error %.5f\n", std::sqrt(err / norm)); return 1; }
    std::puts("Mistral CPU experts match scalar decoding");
}
