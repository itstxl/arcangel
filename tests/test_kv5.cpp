// Model-free check of the packed Q5_0 cache on an Arc device.
#include "device.h"
#include "kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

int main() {
    using namespace ink;
    constexpr int n = 3 * HD;
    std::array<float, n> x{}, want{};
    for (int i = 0; i < HD; ++i) {
        x[HD + i] = (i % 32 - 16) / 16.0f;
        x[2 * HD + i] = (i % 32 - 16) * -0.113f;
    }
    x[HD + 31] = 1.0f; // Equal absolute maxima: first one is negative.
    x[HD + 32] = 1.0f;
    for (int offset = 0; offset < n; offset += 32) {
        float vmax = 0.0f;
        for (int j = 0; j < 32; ++j)
            if (std::abs(x[offset + j]) > std::abs(vmax)) vmax = x[offset + j];
        const float scale = vmax / -16.0f;
        const float id = scale ? 1.0f / scale : 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp(int(x[offset + j] * id + 16.5f), 0, 31);
            want[offset + j] = float(sycl::half(scale)) * (q - 16);
        }
    }
    auto q = make_queue();
    auto * in = sycl::malloc_shared<float>(n, q);
    auto * out = sycl::malloc_shared<float>(n, q);
    auto * dot_layout = sycl::malloc_shared<float>(n, q);
    auto * low = sycl::malloc_device<int8_t>(n / 2, q);
    auto * high = sycl::malloc_device<uint8_t>(n / 8, q);
    auto * scale = sycl::malloc_device<sycl::half>(n / 32, q);
    std::copy(x.begin(), x.end(), in);
    q.parallel_for(sycl::nd_range<1>(n, HD), [=](sycl::nd_item<1> it) {
        const size_t o = it.get_global_linear_id();
        kv_put(it.get_group(), it.get_sub_group(), it.get_local_linear_id(), in[o], low, scale, o, true, high);
    });
    q.parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> it) {
        const size_t o = it[0] * 8;
        float raw[8];
        kv_get<8>(low, true, high, o, raw);
        const float d = float(scale[o / 32]);
        const uint32_t nibble = *(const uint32_t *) (low + o / 2);
        const uint32_t even = (nibble & 0x0F0F0F0Fu) | kv5_high_even(high[o / 8]);
        const uint32_t odd = ((nibble >> 4) & 0x0F0F0F0Fu) | kv5_high_even(high[o / 8] >> 1);
        for (int j = 0; j < 8; ++j) {
            out[o + j] = raw[j] * d;
            dot_layout[o + j] = (int(((j & 1 ? odd : even) >> (8 * (j / 2))) & 31) - 16) * d;
        }
    }).wait_and_throw();
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (out[i] != want[i] || dot_layout[i] != want[i]) {
            std::fprintf(stderr, "Q5_0 mismatch at %d: dequant %g, score layout %g, expected %g\n", i, out[i], dot_layout[i], want[i]);
            ok = false;
            break;
        }
    }
    sycl::free(in, q);
    sycl::free(out, q);
    sycl::free(dot_layout, q);
    sycl::free(low, q);
    sycl::free(high, q);
    sycl::free(scale, q);
    if (ok) std::printf("Q5_0 cache: %d values match reference\n", n);
    return ok ? 0 : 1;
}
