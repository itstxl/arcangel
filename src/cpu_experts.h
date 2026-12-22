// Routed experts on the CPU, for expert offloading: the experts of some layers stay in pinned system RAM
// (INK_OFFLOAD) and, during decode, the CPU computes their gate-up, SITU and down for the chosen experts, since
// it reads system RAM ~3x faster than the GPU can over PCIe. Formats: the repacked NVFP4R and Q8_0R layouts
// (what UD-Q4_K_XL's experts use), the K-quant / Q5_0 ones, and Q2_0R, IQ2_SR, IQ2_XXSR, IQ2_XSR, IQ1_SR (UD-Q2_K_XL's), each 32
// values of the last five decoded to int8 first. AVX2 int8 dot products, built also for AVX-VNNI, AVX-VNNI-INT8 and
// AVX-512 VNNI (the best the CPU has, chosen at run time: cpu_isa.h), a scalar fallback.
#pragma once

#include "cpu_isa.h"
#include "model.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace ink {

class CpuExperts {
public:
    explicit CpuExperts(int threads = 0);  // 0: ARCANGEL_CPU_THREADS, else the physical cores
    ~CpuExperts();
    CpuExperts(const CpuExperts &) = delete;
    CpuExperts & operator=(const CpuExperts &) = delete;

    static bool supports(uint32_t ktype);

    // y[D] = sum_k wts[k] * dscale[e_k] * down_e(SITU(gate_e(x) * gscale, up_e(x) * gscale)), e_k = ids[k]
    void run(const W & gate_up, const float * gscale, const W & down, const float * dscale, const float * x,
             const int32_t * ids, const float * wts, int n_used, int n_ff, int D, float beta, float lb, float * y);
    // The same for n <= MAX_BATCH tokens at once (a speculative check): x [n][D], ids / wts [n][n_used], y [n][D]. The
    // tokens are grouped by expert, so each distinct expert's rows are read from RAM once for all the tokens that chose
    // it. FastEngine::max_check() keeps the checks within this with offload.
    static constexpr int MAX_BATCH = 8;
    void run_batch(const W & gate_up, const float * gscale, const W & down, const float * dscale, const float * x,
                   const int32_t * ids, const float * wts, int n, int n_used, int n_ff, int D, float beta, float lb, float * y);
    int threads() const { return (int) workers_.size() + 1; }
    // the kernels' instruction set: the best the CPU has of AVX-512 VNNI (256-bit vectors), AVX-VNNI-INT8, AVX-VNNI,
    // AVX2, "scalar" without AVX2 / FMA; INK_CPU_ISA=avx2|avxvnni|avxvnniint8|avx512 overrides (one the CPU lacks: the
    // best below it, with a log line)
    const char * isa() const { return avx2_ ? cpu_isa_name(isa_) : "scalar"; }
    CpuIsa isa_kind() const { return isa_; }

private:
    void parallel(int n, const std::function<void(int, int)> & fn);  // fn(begin, end) over [0, n) in chunks
    void worker();

    std::vector<std::thread> workers_;
    std::function<void(int, int)> job_;
    int job_n_ = 0, job_chunk_ = 1;
    std::atomic<int> next_{0}, done_{0};
    std::atomic<uint32_t> gen_{0};
    std::atomic<bool> stop_{false};
    bool avx2_ = false;
    CpuIsa isa_ = CpuIsa::AVX2;
    std::vector<int8_t> xq_, aq_;
    std::vector<float> xd_, ad_, act_;
    std::vector<int32_t> bex_, bpairs_, boff_;  // batch: distinct experts, their (token, slot) pairs, offsets
};

}  // namespace ink
