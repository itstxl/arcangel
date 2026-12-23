// Check the device top-k mask against the host comparator, including ties,
// future positions with larger scores, and incomplete tiles.
#include "mistral5_selection.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    sycl::queue queue(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::mt19937 rng(42);
    constexpr int rows = 13, k = 2048;
    for (int stride : {2061, 4096, 4097, 8192, 8193, 16384}) {
        const int seen = stride - rows + 1;
        std::vector<float> scores(rows * stride), expected(scores.size());
        for (int row = 0; row < rows; ++row) {
            auto * s = scores.data() + row * stride;
            std::vector<int> order(seen + row);
            std::iota(order.begin(), order.end(), 0);
            for (int i = 0; i < stride; ++i) {
                if (i >= seen + row) s[i] = 1e6f;
                else if (row == 0) s[i] = i % 2 ? -0.0f : 0.0f;
                else if (row % 2) s[i] = (int) (rng() % 9) - 7;
                else s[i] = std::uniform_real_distribution<float>(-10, 10)(rng);
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return s[a] == s[b] ? a < b : s[a] > s[b];
            });
            for (int i = 0; i < k; ++i) expected[row * stride + order[i]] = 1;
        }
        auto * device = sycl::malloc_device<float>(scores.size(), queue);
        queue.memcpy(device, scores.data(), scores.size() * sizeof(float));
        ink::mistral5::select_attention_mask(queue, device, rows, stride, seen, k);
        queue.memcpy(scores.data(), device, scores.size() * sizeof(float)).wait_and_throw();
        sycl::free(device, queue);
        if (scores != expected) {
            std::fprintf(stderr, "mask mismatch at stride %d\n", stride);
            return 1;
        }
    }
    // The compact key list: any length over k, also past the mask's limit.
    for (const auto [stride, keys] : {std::pair{2051, 2048}, std::pair{4110, 4096}, std::pair{9001, 4096}, std::pair{70003, 4096}}) {
        const int seen = stride - 2;
        auto * device = sycl::malloc_shared<float>((size_t) 3 * stride, queue);
        auto * out = sycl::malloc_shared<int32_t>((size_t) 3 * keys, queue);
        for (int i = 0; i < 3 * stride; ++i)
            device[i] = i % stride >= seen + i / stride ? 1e6f : i < stride ? (float) ((int) (rng() % 9) - 7)
                        : i < 2 * stride ? (rng() % 4 ? 0.0f : -0.0f) : std::uniform_real_distribution<float>(-1, 10)(rng);
        ink::mistral5::select_attention_keys(queue, device, 3, stride, seen, keys, out);
        queue.wait_and_throw();
        for (int row = 0; row < 3; ++row) {
            const auto * s = device + (size_t) row * stride;
            std::vector<int> order(seen + row);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return s[a] == s[b] ? a < b : s[a] > s[b]; });
            std::sort(order.begin(), order.begin() + keys);
            if (!std::equal(order.begin(), order.begin() + keys, out + (size_t) row * keys)) {
                std::fprintf(stderr, "key mismatch at stride %d row %d\n", stride, row);
                return 1;
            }
        }
        for (void * p : {(void *) device, (void *) out}) sycl::free(p, queue);
    }
    constexpr int n = rows * 512, used = 32;
    auto * rank = sycl::malloc_host<float>(n, queue);
    auto * raw = sycl::malloc_host<float>(n, queue);
    auto * ids = sycl::malloc_host<float>(rows * used, queue);
    auto * weights = sycl::malloc_host<float>(rows * used, queue);
    for (int i = 0; i < n; ++i) {
        rank[i] = i < 512 ? 0 : (int) (rng() % 50) - 25;
        raw[i] = (float) i;
    }
    ink::mistral5::select_experts(queue, rows, used, rank, raw, ids, weights).wait_and_throw();
    for (int row = 0; row < rows; ++row) {
        std::vector<int> order(512);
        std::iota(order.begin(), order.end(), 0);
        const float * s = rank + row * 512;
        std::partial_sort(order.begin(), order.begin() + used, order.end(), [=](int a, int b) {
            return s[a] == s[b] ? a < b : s[a] > s[b];
        });
        for (int i = 0; i < used; ++i) {
            const int pos = row * used + i;
            if (ids[pos] != order[i] || weights[pos] != raw[row * 512 + order[i]]) {
                std::fprintf(stderr, "expert mismatch at row %d rank %d\n", row, i);
                return 1;
            }
        }
    }
    for (auto * ptr : {rank, raw, ids, weights}) sycl::free(ptr, queue);
    std::puts("Nano GPU top-k masks and expert routes match the CPU reference");
}
