// test-vision-gpu MMPROJ [W H ...]: the image encoder on the GPU against the CPU's, on random pixels over a gradient, and
// the time both take. ARCANGEL_DEVICE picks the card.
#include "device.h"
#include "vision_gpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    sycl::queue q = ink::make_queue();
    std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    ink::vision::Encoder e(argv[1]);
    std::vector<std::pair<int, int>> sizes;
    for (int i = 2; i + 1 < argc; i += 2) sizes.push_back({atoi(argv[i]), atoi(argv[i + 1])});
    if (sizes.empty()) sizes = {{64, 64}, {640, 448}, {768, 768}, {1440, 704}};
    const size_t bytes = (size_t) 1200 << 20;
    uint8_t * mem = sycl::malloc_device<uint8_t>(bytes, q);
    if (!mem) return 1;
    bool ok = !encode_gpu(e, q, mem, 1 << 20, std::vector<uint8_t>(64 * 64 * 3).data(), 64, 64, nullptr);
    std::printf("too little memory is refused: %s\n", ok ? "ok" : "FAIL");
    std::mt19937 rng(3);
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (auto [w, h] : sizes) {
        std::vector<uint8_t> rgb((size_t) w * h * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t) std::min<size_t>(255, i * 200 / rgb.size() + rng() % 56);
        std::vector<float> a((size_t) e.n_tokens(w, h) * e.n_out()), b(a.size());
        const double t0 = now();
        e.encode(rgb.data(), w, h, a.data());
        const double t1 = now();
        if (!encode_gpu(e, q, mem, bytes, rgb.data(), w, h, b.data())) {
            std::printf("FAIL: the GPU encoder did not run\n");
            return 1;
        }
        const double t2 = now();
        encode_gpu(e, q, mem, bytes, rgb.data(), w, h, b.data());
        const double t3 = now();
        double d = 0, s = 0;
        for (size_t i = 0; i < a.size(); ++i) d += std::pow(a[i] - b[i], 2), s += (double) a[i] * a[i];
        const double rel = std::sqrt(d / s);
        const bool good = rel < 0.02;
        ok &= good;
        std::printf("%4d x %4d, %4d tokens: relative difference %.2g %s; CPU %.2f s, GPU %.2f s (first %.2f)\n", w, h, e.n_tokens(w, h), rel, good ? "ok" : "FAIL",
                    t1 - t0, t3 - t2, t2 - t1);
    }
    sycl::free(mem, q);
    return !ok;
}
