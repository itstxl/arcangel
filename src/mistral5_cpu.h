#pragma once

#include <cmath>
#include <cstdint>

namespace ink::mistral5 {

// Same activation as the GPU path (relu_square in mistral5.cpp): squared ReLU of a tanh-clamped value.
inline float relu_square(float v) {
    const float act = std::fmax(0.0f, 16.0f * std::tanh(v / 16.0f));
    return act * act;
}

// Native GGUF blocks. Keep float activations on both sides of the squared ReLU.
bool cpu_supported(uint32_t up, uint32_t down);
void cpu_expert(const uint8_t * up, uint32_t up_type, const uint8_t * down, uint32_t down_type,
                int latent, int hidden, const float * input, float * output);

}  // namespace ink::mistral5

#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace ink::mistral5 {

// The routed experts the GPU's cache misses, computed on the CPU from their pinned RAM copies (the CPU reads RAM
// ~3x faster than the GPU over PCIe). IQ2_XXS, Q2_K or MXFP4, int8 activations per 32 values as the GPU's DP4A kernels
// (quantize_blocks), AVX2. Spinning worker threads: a decode layer's job comes every ~0.5 ms.
class CpuExperts {
public:
    explicit CpuExperts(int threads = 0);  // 0: ARCANGEL_MISTRAL5_CPU_THREADS, else the physical cores
    ~CpuExperts();
    CpuExperts(const CpuExperts &) = delete;
    CpuExperts & operator=(const CpuExperts &) = delete;

    static bool supports(uint32_t up, uint32_t down);
    static constexpr int max_tokens = 8;
    struct Job {
        const uint8_t * up, * down;   // [hidden][latent] and [latent][hidden] blocks
        int tokens;                   // the tokens this expert serves (<= max_tokens)
        int token[max_tokens];
        float weight[max_tokens];
        uint32_t up_type = 16, down_type = 16;  // GGML IQ2_XXS by default
    };
    // y[t][latent] = sum over the jobs' (token t, weight w) of w * down(act(up(x[t]))); x [T][latent]. y is zeroed first,
    // unless `add`.
    void run(const Job * jobs, int n, int T, const float * x, float * y, int latent, int hidden, bool add = false);
    int threads() const { return (int) workers_.size() + 1; }

private:
    void parallel(int n, const std::function<void(int, int)> & fn);
    void worker();
    void work();

    std::vector<std::thread> workers_;
    std::function<void(int, int)> job_;
    std::atomic<uint64_t> ticket_{0};  // the job's item count (high half) and the next item: claimed together
    std::atomic<int> done_{0};         // finished items
    std::atomic<uint32_t> gen_{0};
    std::atomic<bool> stop_{false};
    std::vector<int8_t> xq_, hq_;
    std::vector<float> xd_, hd_;
};

}  // namespace ink::mistral5
