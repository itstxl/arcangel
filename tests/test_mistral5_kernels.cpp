// The GPU's batched expert kernels against the scalar decoder, on random blocks (every code, MXFP4's negative zero
// included) and with empty slots, which must leave their output alone.
#include "mistral5_kernels.h"
#include "quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ink;

int main() {
    sycl::queue queue{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::mt19937 random(7);
    int bad = 0;
    for (const uint32_t type : {q::MXFP4, q::IQ2_XXS, q::Q2_K})
        for (const auto [cols, rows] : {std::pair{768, 512}, std::pair{4096, 96}}) {
            constexpr int slots = 5, empty = 3;
            const auto shape = q::shape(type);
            const size_t row_bytes = (size_t) cols / shape.elems * shape.bytes;
            auto * weights = sycl::malloc_shared<uint8_t>(row_bytes * rows * slots, queue);
            auto * bases = sycl::malloc_shared<const uint8_t *>(slots, queue);
            auto * xq = sycl::malloc_shared<int8_t>(cols * slots, queue);
            auto * xd = sycl::malloc_shared<float>(cols / 32 * slots, queue);
            auto * y = sycl::malloc_shared<float>(rows * slots, queue);
            for (size_t i = 0; i < row_bytes * rows * slots; ++i) weights[i] = (uint8_t) random();
            for (size_t b = 0; b < row_bytes * rows * slots; b += shape.bytes) {  // ordinary scales
                const uint16_t half = 0x3000 + random() % 0x400;
                if (type == q::MXFP4) weights[b] = (uint8_t) (120 + random() % 8);
                else for (const size_t at : type == q::Q2_K ? std::vector<size_t>{80, 82} : std::vector<size_t>{0})
                    std::memcpy(weights + b + at, &half, 2);
            }
            for (int i = 0; i < cols * slots; ++i) xq[i] = (int8_t) ((int) (random() % 255) - 127);
            for (int i = 0; i < cols / 32 * slots; ++i) xd[i] = 0.01f * (1 + random() % 9);
            for (int s = 0; s < slots; ++s) bases[s] = s == empty ? nullptr : weights + row_bytes * rows * s;
            std::fill_n(y, rows * slots, -7.0f);
            mistral5::expert_matvec(queue, type, bases, row_bytes, cols, rows, slots, xq, xd, cols / 32, y);
            queue.wait_and_throw();
            double worst = 0;
            for (int s = 0; s < slots; ++s)
                for (int r = 0; r < rows; ++r) {
                    if (s == empty) {
                        worst = std::max(worst, y[s * rows + r] == -7.0f ? 0.0 : 1.0);
                        continue;
                    }
                    const uint8_t * row = bases[s] + row_bytes * r;
                    double sum = 0, size = 0;
                    for (int c = 0; c < cols; c += 32) {
                        float v[32];
                        q::decode32(type, row + (size_t) (c / shape.elems) * shape.bytes, c % shape.elems / 32, v);
                        for (int i = 0; i < 32; ++i) {
                            const double term = (double) v[i] * xq[s * cols + c + i] * xd[(s * cols + c) / 32];
                            sum += term, size += std::fabs(term);
                        }
                    }
                    worst = std::max(worst, std::fabs(y[s * rows + r] - sum) / size);
                }
            std::printf("type %u, %d x %d: worst error %.1e of the terms' size\n", type, rows, cols, worst);
            bad += !(worst < 1e-5);
            for (void * p : {(void *) weights, (void *) bases, (void *) xq, (void *) xd, (void *) y}) sycl::free(p, queue);
        }
    return bad != 0;
}
