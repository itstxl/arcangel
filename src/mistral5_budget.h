#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

namespace ink::mistral5 {

// MiB. The stream buffers are allocated after the cache. Keep another 2 GiB for
// desktop allocations. A missing device counter retains the small legacy fallback.
inline constexpr size_t expert_gpu_mb(size_t free_mb, size_t stream_mb) {
    if (!free_mb) return 256;
    const size_t reserve = 2048 + stream_mb;
    return free_mb >= reserve + 256 ? free_mb - reserve : 0;
}

// One MoE layer's expert slot sizes: the `hot` most routed experts take `hot_bytes` (native precision), the rest
// `cold_bytes` (a hybrid's 2-bit cold experts). A uniform layer has hot = all experts. A non-expert layer has
// hot_bytes = 0.
struct ExpertSlots {
    size_t hot_bytes = 0, cold_bytes = 0;
    size_t hot = 0;
};

// Rank additional RAM slots by expected avoided reads per byte. Keep two thirds of each layer's equal share as a
// floor for routes missing from the profile. Returns each layer's RAM for its hot and its cold experts. An
// unprofiled layer (such as MTP) keeps its equal share, split as the cache would split it.
inline std::vector<std::array<size_t, 2>> expert_ram_budgets(const std::vector<ExpertSlots> & slots,
                                                             const std::vector<std::vector<uint64_t>> & profile,
                                                             size_t ram, size_t gpu_per_layer) {
    const size_t layers = std::count_if(slots.begin(), slots.end(), [](const ExpertSlots & s) { return s.hot_bytes != 0; });
    std::vector<std::array<size_t, 2>> budget(slots.size());
    if (!layers) return budget;
    struct Candidate { double score; size_t layer, bytes; int pool; };
    std::vector<Candidate> candidates;
    size_t left = ram;
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & s = slots[i];
        if (!s.hot_bytes) continue;
        auto counts = profile[i];
        const double sum = std::accumulate(counts.begin(), counts.end(), 0.0);
        const size_t share = ram / layers;
        if (!sum) {
            const size_t n = counts.size(), hot = std::min(s.hot, n);
            const double total = (double) hot * s.hot_bytes + (double) (n - hot) * s.cold_bytes;
            budget[i][0] = total > 0 ? (size_t) (share * (hot * s.hot_bytes / total)) : share;
            budget[i][1] = share - budget[i][0];
            left -= share;
            continue;
        }
        std::sort(counts.begin(), counts.end(), std::greater<>());
        const auto bytes_of = [&](size_t rank) { return rank < s.hot ? s.hot_bytes : s.cold_bytes; };
        const auto pool_of = [&](size_t rank) { return rank < s.hot ? 0 : 1; };
        // Allow for a quarter of the GPU's slots also retaining a host copy.
        size_t gpu_ranks = 0;
        for (size_t used = 0; gpu_ranks < counts.size() && used + bytes_of(gpu_ranks) <= gpu_per_layer; ++gpu_ranks)
            used += bytes_of(gpu_ranks);
        const size_t covered = gpu_ranks * 3 / 4;
        size_t j = 0, floor = share * 2 / 3;
        for (; j < counts.size() && bytes_of(j) <= floor; ++j) {
            budget[i][pool_of(j)] += bytes_of(j);
            floor -= bytes_of(j);
            left -= bytes_of(j);
        }
        for (; j < counts.size(); ++j) {
            const size_t rank = std::min(j + covered, counts.size() - 1);
            candidates.push_back({counts[rank] / sum / bytes_of(j), i, bytes_of(j), pool_of(j)});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate & a, const Candidate & b) { return a.score > b.score; });
    for (const auto & c : candidates) {
        if (c.bytes > left) continue;
        budget[c.layer][c.pool] += c.bytes;
        left -= c.bytes;
    }
    return budget;
}

// RAM that holds every expert: each layer's pools at exactly their size. An equal share a layer would leave the
// larger layers of a mixed-format file short while the smaller ones cannot use their surplus.
inline std::vector<std::array<size_t, 2>> expert_ram_all(const std::vector<ExpertSlots> & slots, size_t experts) {
    std::vector<std::array<size_t, 2>> budget(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const size_t hot = std::min(slots[i].hot, experts);
        if (slots[i].hot_bytes) budget[i] = {hot * slots[i].hot_bytes, (experts - hot) * slots[i].cold_bytes};
    }
    return budget;
}

// Uniform layers (every expert one size): each layer's RAM budget.
inline std::vector<size_t> expert_ram_budgets(const std::vector<size_t> & slot_bytes,
                                              const std::vector<std::vector<uint64_t>> & profile,
                                              size_t ram, size_t gpu_per_layer) {
    std::vector<ExpertSlots> slots(slot_bytes.size());
    for (size_t i = 0; i < slot_bytes.size(); ++i) slots[i] = {slot_bytes[i], slot_bytes[i], profile[i].size()};
    std::vector<size_t> out;
    for (const auto & b : expert_ram_budgets(slots, profile, ram, gpu_per_layer)) out.push_back(b[0] + b[1]);
    return out;
}

}  // namespace ink::mistral5
