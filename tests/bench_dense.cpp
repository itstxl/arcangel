// Dense repacked matvec timings: separate quantize + matvec against the fused segmented kernel.
#include "weight_ops.h"
#include "quant.h"
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "compat_win.h"  // _WIN32 setenv/unsetenv shims; AFTER the sycl includes (windows.h
                         // macros collide with sycl's usm.hpp) -- same order as device.cpp/qwen4.cpp
using namespace ink;
int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    auto run = [&](const char * name, int cols, int rows, uint32_t type, int count) {
        const size_t wb = type == q::Q8_0R ? (size_t) rows * cols : (size_t) rows * cols / 2;
        const size_t ab = type == q::Q8_0R ? (size_t) rows * cols / 16 : (size_t) rows * cols / 32;
        std::vector<uint8_t> h(wb + ab);
        for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t) (rand() & 0x3F);
        auto * w = sycl::malloc_device<uint8_t>(h.size(), q);
        q.memcpy(w, h.data(), h.size()).wait();
        auto * x = sycl::malloc_device<float>((size_t) count * cols, q);
        auto * y = sycl::malloc_device<float>((size_t) count * rows, q);
        std::vector<float> hx((size_t) count * cols);
        for (auto & v : hx) v = (float) rand() / RAND_MAX - 0.5f;
        q.memcpy(x, hx.data(), hx.size() * 4).wait();
        for (int mode = 0; mode < 2; ++mode) {
            setenv("ARCANGEL_DENSE_FUSED", mode ? "1" : "0", 1);
            auto go = [&] {
                if (mode) {
                    DenseSegment s{w, w + wb, rows, y};
                    dense_multi(q, type, &s, 1, cols, x, count);
                } else if (type == q::Q8_0R) q8r_matvec(q, w, w + wb, cols, rows, x, y, count);
                else iq4r_matvec(q, w, w + wb, cols, rows, x, y, count);
            };
            for (int i = 0; i < 20; ++i) go();
            q.wait();
            const int R = 400;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < R; ++i) go();
            q.wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
            std::printf("%-10s %s T=%d %s: %7.1f us %6.0f GB/s\n", name, type == q::Q8_0R ? "Q8R " : "IQ4R", count,
                        mode ? "fused" : "split", us, (wb + ab) / us / 1e3);
        }
    };
    for (uint32_t t : {(uint32_t) q::Q8_0R, iq4r_type})
        for (int c : {1, 2, 4}) {
            run("k 3072x6144", 3072, 6144, t, c);  // rough DeltaProduct key shape
            run("sh 3072x4096", 3072, 4096, t, c);
            run("small 3072x32", 3072, 32, t, c);
        }
}
