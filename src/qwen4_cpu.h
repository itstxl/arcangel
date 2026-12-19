// Qwen4: the routed experts a decode / check pass misses in the GPU's hot-expert cache, computed on the CPU from the
// pinned host copies (the CPU reads system RAM ~3x faster than the GPU over PCIe). Formats: the repacked K-quant
// expert layouts (Q4_KE / Q5_KE gate-up, Q4_KE / Q5_KE / Q6_KE down) and the IQ ones (IQ3_XXSR, IQ3_SR, IQ4_XSR),
// int8 activations as the GPU kernels use. AVX2 kernels, their AVX-VNNI / AVX-VNNI-INT8 builds and AVX-512 VNNI ones,
// the best the CPU has chosen at run time (cpu_isa.h).
#pragma once

#include "cpu_isa.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace ink::qwen4 {

class CpuMoe {
public:
    explicit CpuMoe(int threads = 0);  // 0: Q4_CPU_THREADS, else the physical cores (hardware threads / 2)
    ~CpuMoe();
    CpuMoe(const CpuMoe &) = delete;
    CpuMoe & operator=(const CpuMoe &) = delete;

    static bool supports(uint32_t gate_fmt, uint32_t down_fmt);

    struct Layer {
        uint32_t gfmt, dfmt;              // gate / up and down formats
        const uint8_t * g, * u, * d;      // expert 0's matrices; expert e at + e * gs / us / ds
        size_t gs, us, ds;
        int D, FF;                        // hidden size (gate cols, down rows), expert FF (gate rows, down cols)
    };
    // y[t * D + i] = sum_j w[j * ldw + t] * down_j(act_jt)[i], act_jt = silu(gate_j . x_t) * (up_j . x_t), for the n
    // experts ids[j] and T tokens (w = 0: token t did not choose expert j); x [T][D] floats (quantized here, int8 with
    // a scale per 256 values)
    void run(const Layer & L, int n, const int32_t * ids, const float * w, int ldw, int T, const float * x, float * y);
    int threads() const { return (int) workers_.size() + 1; }
    // the kernels' instruction set: the best the CPU has of AVX-512 (F, BW, VL, VNNI), AVX-VNNI-INT8, AVX-VNNI, AVX2;
    // Q4_CPU_ISA=avx2|avxvnni|avxvnniint8|avx512 overrides (one the CPU lacks: the best below it, with a log line)
    const char * isa() const { return cpu_isa_name(isa_); }
    CpuIsa isa_kind() const { return isa_; }
    static bool has_avx512();

private:
    void parallel(int n, const std::function<void(int, int)> & fn);
    void worker();

    std::vector<std::thread> workers_;
    std::function<void(int, int)> job_;
    int job_n_ = 0, job_chunk_ = 1;
    std::atomic<int> next_{0}, done_{0};
    std::atomic<uint32_t> gen_{0};
    std::atomic<bool> stop_{false};
    bool old_ = false;
    CpuIsa isa_ = CpuIsa::AVX2;
    int mix_ = 0;  // Q4_CPU_OLD: the one-row kernels (A/B)
    std::vector<float> act_, xd_, ad_, xfs_, afs_, xds_, ads_;
    std::vector<int8_t> xq_, aq_;
    std::vector<int16_t> xb_, ab_, xb32_, ab32_;
};

}  // namespace ink::qwen4
