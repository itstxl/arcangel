// The one GPU the engine runs on, and what it can hold.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct DeviceInfo {
    std::string name;
    std::string backend;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;   // 0 when the driver does not report it
    uint64_t max_alloc_bytes = 0;
    uint32_t compute_units = 0;
    std::string sub_group_sizes;
};

// Picks the first Level Zero GPU (Intel Arc). Enables the Level Zero sysman layer first so that the
// card's real free memory can be read; that number is what the memory planner budgets against.
sycl::queue make_queue(bool profiling = false);  // profiling: kernel timestamps for FastEngine::profile
DeviceInfo describe(const sycl::device & dev);

// The Level Zero GPUs in ARCANGEL_DEVICE numbering, and an in-order queue on one of them in a given context
// (tensor parallel: one context holding both cards, so pinned host memory is visible to both).
std::vector<sycl::device> level_zero_gpus();
// tensor parallel without ARCANGEL_TP_DEVS: the two discrete GPUs with the most memory (an integrated GPU's global
// memory is the system's RAM, so it is skipped when two cards exist), preferring two of the same model
// (throws with fewer than two)
std::vector<int> tp_pick_devices();
sycl::queue make_queue_in(const sycl::context & ctx, const sycl::device & dev, bool profiling = false);

// Pinned host memory that GPU kernels can poll while another device or the CPU writes it (Level Zero
// ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED; the default USM host allocation is cached by the GPU, so a spinning kernel
// never sees a later write). flags: 2 = uncached, 4 = write-combined. Free with host_free_raw.
void * host_alloc_uncached(const sycl::context & ctx, size_t bytes, unsigned flags = 2);
void host_free_raw(const sycl::context & ctx, void * p);

}  // namespace ink
