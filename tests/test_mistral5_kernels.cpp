// The GPU's batched expert kernels against the scalar decoder, on random blocks (every code, MXFP4's negative zero
// included) and with empty slots, which must leave their output alone.
#include "mistral5_cpu.h"
#include "mistral5_dense.h"
#include "mistral5_kernels.h"
#include "quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ink;

namespace {

double difference(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) e += std::pow(a[i] - b[i], 2), n += (double) a[i] * a[i];
    return n > 0 ? std::sqrt(e / n) : 1;
}

// Down matrices by columns against the same by rows: a decode launch and prefill tiles.
int columns(sycl::queue & queue, std::mt19937 & random, uint32_t type) {
    constexpr int cols = 4096, rows = 768, slots = 3;
    const auto shape = q::shape(type);
    const size_t row_bytes = (size_t) cols / shape.elems * shape.bytes, bytes = row_bytes * rows;
    std::vector<uint8_t> plain(bytes * slots), turned(bytes * slots);
    for (auto & b : plain) b = (uint8_t) random();
    for (size_t b = 0; b < plain.size(); b += shape.bytes) {
        const uint16_t half = 0x1000 + random() % 0x300;
        if (type == q::MXFP4) plain[b] = (uint8_t) (118 + random() % 5);
        else std::memcpy(&plain[b], &half, 2);
    }
    for (int s = 0; s < slots; ++s) mistral5::to_columns(type, &plain[s * bytes], &turned[s * bytes], cols, rows);
    std::normal_distribution<float> normal;
    int bad = 0;
    auto * w = sycl::aligned_alloc_device<uint8_t>(4096, bytes * slots, queue);
    auto * bases = sycl::malloc_shared<const uint8_t *>(slots, queue);
    auto * xq = sycl::malloc_shared<int8_t>(cols * slots, queue);
    auto * xd = sycl::malloc_shared<float>(cols / 32 * slots, queue);
    auto * y = sycl::malloc_shared<float>(rows * slots, queue);
    for (int i = 0; i < cols * slots; ++i) xq[i] = random() % 8 ? 0 : (int8_t) (random() % 127);
    for (int i = 0; i < cols / 32 * slots; ++i) xd[i] = 0.01f * (1 + random() % 9);
    for (int s = 0; s < slots; ++s) bases[s] = w + s * bytes;
    std::vector<float> decode[2];
    for (int c = 0; c < 2; ++c) {
        queue.memcpy(w, (c ? turned : plain).data(), bytes * slots);
        mistral5::expert_matvec(queue, c ? mistral5::columns_of(type) : type, bases, row_bytes, cols, rows, slots, xq, xd, cols / 32, y);
        queue.wait_and_throw();
        decode[c].assign(y, y + rows * slots);
    }
    const double d = difference(decode[0], decode[1]);
    std::printf("type %u by columns: decode differs by %.1e", type, d);
    bad += !(d < 1e-5);
    for (const int count : {2, 8, 32, 64}) {
        const int stride = (count + 7) / 8 * 8, total = stride * slots;
        auto * x = sycl::malloc_shared<sycl::half>((size_t) total * cols, queue);
        auto * out = sycl::malloc_shared<sycl::half>((size_t) total * rows, queue);
        for (size_t i = 0; i < (size_t) total * cols; ++i) {
            const float v = normal(random) - 1.12f;
            x[i] = v > 0 ? v * v : 0;
        }
        std::vector<float> tiles[2];
        for (int c = 0; c < 2; ++c) {
            queue.memcpy(w, (c ? turned : plain).data(), bytes * slots);
            mistral5::ExpertGroup group;
            for (int s = 0; s < slots; ++s) group.append(w + s * bytes, 0, s * stride, count);
            mistral5::expert_tiles(queue, c ? mistral5::columns_of(type) : type, group, row_bytes, cols, rows, x, out, false);
            queue.wait_and_throw();
            for (int s = 0; s < slots; ++s)
                for (int i = 0; i < count * rows; ++i) tiles[c].push_back(out[(size_t) s * stride * rows + i]);
        }
        const double t = difference(tiles[0], tiles[1]);
        std::printf(", %d tokens %.1e", count, t);
        bad += !(t < 1e-4);
        sycl::free(x, queue), sycl::free(out, queue);
    }
    std::puts("");
    for (void * p : {(void *) w, (void *) bases, (void *) xq, (void *) xd, (void *) y}) sycl::free(p, queue);
    return bad;
}

// The linear 4-bit dense kernels against the matrix they unpack to, and the bf16 router against its floats.
int dense(sycl::queue & queue, std::mt19937 & random) {
    constexpr int cols = 3072, rows = 512, most = 40;
    std::normal_distribution<float> normal;
    int bad = 0;
    std::vector<uint8_t> q8((size_t) rows * cols / 32 * 34);
    for (auto & b : q8) b = (uint8_t) random();
    for (size_t i = 1; i < q8.size(); i += 34) q8[i] = 0x1c + random() % 4;
    auto * src = sycl::malloc_device<uint8_t>(q8.size(), queue);
    auto * codes = sycl::aligned_alloc_device<uint8_t>(4096, mistral5::linear4_codes(rows, cols), queue);
    auto * scales = sycl::aligned_alloc_device<uint8_t>(4096, mistral5::linear4_scales(rows, cols), queue);
    auto * flat = sycl::malloc_shared<sycl::half>((size_t) rows * cols, queue);
    auto * x = sycl::malloc_shared<float>((size_t) most * cols, queue);
    auto * y = sycl::malloc_shared<float>((size_t) most * rows, queue);
    queue.memcpy(src, q8.data(), q8.size());
    mistral5::linear4_quantize(queue, src, codes, scales, rows, cols);
    mistral5::linear4_unpack(queue, codes, scales, flat, rows, cols);
    for (size_t i = 0; i < (size_t) most * cols; ++i) x[i] = normal(random);
    queue.wait_and_throw();
    std::printf("linear 4-bit:");
    for (const int count : {1, 2, 5, 8, 16, 40}) {
        const DenseSegment segment{codes, scales, rows, y};
        mistral5::linear4_multi(queue, &segment, 1, cols, x, count);
        queue.wait_and_throw();
        std::vector<float> want, got(y, y + (size_t) count * rows);
        for (int t = 0; t < count; ++t) for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int c = 0; c < cols; ++c) sum += (double) flat[(size_t) r * cols + c] * x[(size_t) t * cols + c];
            want.push_back((float) sum);
        }
        const double d = difference(want, got);  // the inputs are rounded to int8
        std::printf(" %d tokens %.1e", count, d);
        bad += !(d < 0.02);
    }
    std::vector<float> w((size_t) rows * cols), bias(rows);
    for (auto & v : w) v = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(0.02f * normal(random)) & 0xFFFF0000u);
    if (!mistral5::router_fits(w.data(), rows, cols)) ++bad;
    auto * floats = sycl::malloc_shared<float>(w.size(), queue);
    auto * packed = sycl::aligned_alloc_device<uint16_t>(4096, w.size(), queue);
    auto * extra = sycl::malloc_shared<float>(rows, queue);
    auto * raw = sycl::malloc_shared<float>(8 * rows, queue);
    auto * rank = sycl::malloc_shared<float>(8 * rows, queue);
    std::copy(w.begin(), w.end(), floats);
    for (int i = 0; i < rows; ++i) extra[i] = 0.1f * normal(random);
    mistral5::router_pack(queue, floats, packed, rows, cols);
    std::printf("; router:");
    for (const int count : {1, 2, 8}) for (const bool logits : {false, true}) {
        mistral5::router_scores(queue, packed, extra, x, rows, cols, count, logits, raw, rank);
        queue.wait_and_throw();
        double worst = 0;
        for (int t = 0; t < count; ++t) for (int r = 0; r < rows; ++r) {
            double z = 0;
            for (int c = 0; c < cols; ++c) z += (double) w[(size_t) r * cols + c] * x[(size_t) t * cols + c];
            const double p = 1 / (1 + std::exp(-z));
            worst = std::max({worst, std::fabs(raw[t * rows + r] - p), std::fabs(rank[t * rows + r] - (logits ? z : p) - extra[r])});
        }
        std::printf(" %.1e", worst);
        bad += !(worst < 1e-4);
    }
    std::puts("");
    for (void * p : {(void *) src, (void *) codes, (void *) scales, (void *) flat, (void *) x, (void *) y, (void *) floats, (void *) packed,
                     (void *) extra, (void *) raw, (void *) rank}) sycl::free(p, queue);
    return bad;
}

}  // namespace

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
    for (const uint32_t type : {(uint32_t) q::IQ2_XXS, (uint32_t) q::MXFP4}) bad += columns(queue, random, type);
    bad += dense(queue, random);
    return bad != 0;
}
