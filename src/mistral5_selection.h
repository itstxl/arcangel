#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace ink::mistral5 {

// Select the kth largest finite score by binary search on order-preserving
// float keys. Contiguous lane ranges let a single prefix scan break ties by
// position, exactly like the host comparator. Zero marks padding only.
template <int Items>
inline void attention_mask(sycl::queue & queue, float * scores, int rows, int stride, int seen, int k) {
    constexpr int lanes = 256;
    queue.parallel_for(sycl::nd_range<1>((size_t) rows * lanes, lanes), [=](sycl::nd_item<1> it) {
        const int row = it.get_group(0), start = it.get_local_id(0) * Items;
        auto * dst = scores + (size_t) row * stride;
        uint32_t keys[Items];
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int pos = start + j;
            const float x = pos < seen + row ? dst[pos] : 0.0f;
            const uint32_t bits = x == 0 ? 0 : sycl::bit_cast<uint32_t>(x);
            keys[j] = pos < seen + row ? (bits & 0x80000000u ? ~bits : bits ^ 0x80000000u) : 0;
        }
        uint32_t cut = 0;
        for (uint32_t bit = 1u << 31; bit; bit >>= 1) {
            const uint32_t trial = cut | bit;
            int n = 0;
#pragma unroll
            for (int j = 0; j < Items; ++j) n += keys[j] >= trial;
            if (sycl::reduce_over_group(it.get_group(), n, sycl::plus<int>()) >= k) cut = trial;
        }
        int higher = 0, equal = 0;
        for (uint32_t key : keys) {
            higher += key > cut;
            equal += key == cut;
        }
        const int limit = k - sycl::reduce_over_group(it.get_group(), higher, sycl::plus<int>());
        int rank = sycl::exclusive_scan_over_group(it.get_group(), equal, sycl::plus<int>());
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (start + j < stride) dst[start + j] = keys[j] > cut || (keys[j] == cut && rank < limit);
            rank += keys[j] == cut;
        }
    });
}

inline void select_attention_mask(sycl::queue & queue, float * scores, int rows, int stride, int seen, int k) {
    if (stride <= 4096) attention_mask<16>(queue, scores, rows, stride, seen, k);
    else if (stride <= 8192) attention_mask<32>(queue, scores, rows, stride, seen, k);
    else attention_mask<64>(queue, scores, rows, stride, seen, k);
}

// One subgroup per row. Return only the winning IDs and unbiased weights.
// The lowest ID wins ties. Reserve -infinity for already selected experts.
inline sycl::event select_experts(sycl::queue & queue, int count, int used, const float * rank,
                                  const float * raw, float * ids, float * weights) {
    return queue.parallel_for(sycl::nd_range<1>((size_t) count * 32, 32),
                                  [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const auto sg = it.get_sub_group();
        const int t = it.get_group(0), lane = it.get_local_id(0);
        float scores[16];
        for (int j = 0; j < 16; ++j) scores[j] = sycl::fmax(rank[t * 512 + j * 32 + lane], -FLT_MAX);
        for (int i = 0; i < used; ++i) {
            float best = -INFINITY;
            int id = 512;
            for (int j = 0; j < 16; ++j) {
                if (scores[j] > best) {
                    best = scores[j];
                    id = j * 32 + lane;
                }
            }
            const float top = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            const int winner = sycl::reduce_over_group(sg, best == top ? id : 512, sycl::minimum<int>());
            if (id == winner) {
                ids[t * used + i] = id;
                weights[t * used + i] = raw[t * 512 + id];
                scores[id / 32] = -INFINITY;
            }
        }
    });
}

}  // namespace ink::mistral5
