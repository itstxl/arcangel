#include "mistral5_dense.h"

#include "kernels.h"

#include <algorithm>
#include <bit>
#include <mutex>
#include <stdexcept>

// The sub-group's own matrix instruction: joint_matrix can only fill a matrix from memory.
typedef uint16_t v8us __attribute__((ext_vector_type(8)));
typedef int32_t v8i __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
extern SYCL_EXTERNAL v8i __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int, v8us, v8i, v8i, int);
#endif

namespace ink::mistral5 {
namespace {

[[maybe_unused]] constexpr int int8_operands = 0x1 | 0x2 | 0x10 | 0x20;  // A, B signed; A, B packed int8

constexpr int SG = 16, WG = 256, RPG = WG / SG;

// A block read: component k of lane i is element 16 k + i.
template <typename T, int N> inline sycl::vec<T, N> block(const sycl::sub_group & sg, const T * p) {
    namespace sx = sycl::ext::oneapi::experimental;
    sycl::vec<T, N> v;
    sx::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p), v,
                   sx::properties(sx::data_placement_striped, sx::contiguous_memory, sx::full_group));
    return v;
}

}  // namespace

void linear4_quantize(sycl::queue & q, const uint8_t * src, uint8_t * codes, uint8_t * scales, int rows, int cols) {
    const int nsb = cols / 256, nb = cols / 32;
    q.parallel_for(sycl::range<1>((size_t) rows * nsb), [=](sycl::id<1> id) {
        const int r = (int) (id[0] / nsb), sb = (int) (id[0] % nsb), tile = r / 16, lane = r % 16;
        auto load = [&](int h, float * x) {  // 16 values: half h of the superblock's 16
            const uint8_t * b = src + ((size_t) r * nb + sb * 8 + h / 2) * 34;
            const float d8 = (float) sycl::bit_cast<sycl::half>((uint16_t) (b[0] | (b[1] << 8)));
            for (int j = 0; j < 16; ++j) x[j] = d8 * (int8_t) b[2 + 16 * (h % 2) + j];
        };
        auto code = [](float v) { return sycl::clamp(sycl::rint(v), -8.0f, 7.0f); };
        float best[16], top = 0;
        for (int h = 0; h < 16; ++h) {
            float x[16], amax = 0;
            load(h, x);
            for (int j = 0; j < 16; ++j) amax = sycl::fmax(amax, sycl::fabs(x[j]));
            float scale = 0, score = 0;
            if (amax > 0)
                for (int k = 0; k < 32; ++k) {
                    const float step = amax * (0.6f + 0.7f / 15 * (k / 2)) / 8 * (k % 2 ? -1 : 1), inv = 1 / step;
                    float xv = 0, vv = 0;
                    for (int j = 0; j < 16; ++j) {
                        const float v = code(x[j] * inv);
                        xv += x[j] * v;
                        vv += v * v;
                    }
                    if (vv > 0 && xv * xv > score * vv) {
                        score = xv * xv / vv;
                        scale = xv / vv;
                    }
                }
            best[h] = scale;
            top = sycl::fmax(top, sycl::fabs(scale));
        }
        const sycl::half d = (sycl::half) (top / 127);
        const float df = (float) d, inv = df > 0 ? 1 / df : 0;
        uint8_t * meta = scales + ((size_t) tile * nsb + sb) * 288;
        *(uint16_t *) (meta + 256 + 2 * lane) = sycl::bit_cast<uint16_t>(d);
        for (int h = 0; h < 16; ++h) {
            float x[16];
            load(h, x);
            const int s = (int) sycl::clamp(sycl::rint(best[h] * inv), -127.0f, 127.0f);
            meta[16 * h + lane] = (uint8_t) (int8_t) s;
            const float back = s ? 1 / (s * df) : 0;
            uint8_t * out = codes + ((size_t) tile * nb + sb * 8 + h / 2) * 256;
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = (uint8_t) ((int) code(x[j] * back) & 15);
                uint8_t & at = out[(j / 4) * 64 + lane * 4 + j % 4];
                at = h % 2 ? (uint8_t) ((at & 0x0F) | (v << 4)) : v;
            }
        }
    });
}

void linear4_unpack(sycl::queue & q, const uint8_t * codes, const uint8_t * scales, sycl::half * out, int rows, int cols) {
    const int nb = cols / 32, nsb = cols / 256;
    q.parallel_for(sycl::range<2>((size_t) rows, (size_t) nb), [=](sycl::id<2> id) {
        const int tile = (int) id[0] / SG, lane = (int) id[0] % SG, b = (int) id[1];
        const uint8_t * meta = scales + ((size_t) tile * nsb + b / 8) * 288;
        const auto * w = (const uint32_t *) (codes + ((size_t) tile * nb + b) * 256);
        const float d = h2f_bits(*(const uint16_t *) (meta + 256 + 2 * lane)) * (1.0f / 16);
        const float s0 = d * (int8_t) meta[32 * (b % 8) + lane], s1 = d * (int8_t) meta[32 * (b % 8) + 16 + lane];
        sycl::half * o = out + id[0] * cols + 32 * (size_t) b;
        for (int j = 0; j < 16; ++j) {
            const uint32_t byte = w[(j / 4) * 16 + lane] >> (8 * (j % 4));
            o[j] = (sycl::half) (s0 * (int8_t) (uint8_t) (byte << 4));
            o[16 + j] = (sycl::half) (s1 * (int8_t) (uint8_t) (byte & 0xF0));
        }
    });
}

namespace {
template <int N>
sycl::event linear4_run(sycl::queue & q, const DenseSegment * segments, int n, int cols, const float * x) {
    struct Segs {
        DenseSegment s[8];
        int start[9];
    } g{};
    int tiles = 0;
    for (int i = 0; i < 8; ++i) {
        g.start[i] = tiles;
        if (i < n) {
            g.s[i] = segments[i];
            tiles += segments[i].rows / SG;
        }
    }
    g.start[8] = tiles;
    const int nb = cols / 32, nsb = cols / 256;
    // A sub-group reads a quarter of a tile's columns: few enough work-groups (each rounds x for itself) with enough
    // reads in flight (B580: 280-380 GB/s).
    const int parts = std::min(4, nsb);
    const int per = RPG / parts;  // tiles of a work-group at a time
    constexpr int cap = 32;
    const int groups = std::min((tiles + per - 1) / per, cap);
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::int4, 1> sq((size_t) N * cols / 16, cgh);
        sycl::local_accessor<float, 1> sd((size_t) N * nb, cgh);
        sycl::local_accessor<float, 1> part(parts > 1 ? (size_t) WG * N : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            int8_t * xq = (int8_t *) &sq[0];
            for (int bt = sgid; bt < N * nb; bt += RPG) {
                const sycl::vec<float, 2> v = block<float, 2>(sg, x + 32 * (size_t) bt);
                const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])), sycl::maximum<float>());
                const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                xq[32 * bt + lane] = (int8_t) sycl::round(v[0] * id);
                xq[32 * bt + 16 + lane] = (int8_t) sycl::round(v[1] * id);
                if (lane == 0) sd[bt] = d;
            }
            sycl::group_barrier(it.get_group());
            const int mine = sgid / parts, piece = sgid % parts;
            const int from = nsb * piece / parts, to = nsb * (piece + 1) / parts;
            for (int base = (int) it.get_group(0) * per; base < tiles; base += groups * per) {
                const int tile = base + mine;
                float acc[N];
#pragma unroll
                for (int j = 0; j < N; ++j) acc[j] = 0.0f;
                if (tile < tiles) {
                    int k = 0;
                    while (tile >= g.start[k + 1]) ++k;
                    const DenseSegment & seg = g.s[k];
                    const int own = tile - g.start[k];
                    const auto * codes = (const uint32_t *) (seg.w + (size_t) own * nb * 256);
                    const uint8_t * meta = seg.a + (size_t) own * nsb * 288;
                    for (int sb = from; sb < to; ++sb) {
                        const sycl::vec<uint8_t, 16> scale = block<uint8_t, 16>(sg, meta + (size_t) sb * 288);
                        const float d = h2f_bits(block<uint16_t, 1>(sg, (const uint16_t *) (meta + (size_t) sb * 288 + 256))[0]) * (1.0f / 16);
                        float sum[N];
#pragma unroll
                        for (int j = 0; j < N; ++j) sum[j] = 0.0f;
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            const sycl::uint4 w = block<uint32_t, 4>(sg, codes + ((size_t) sb * 8 + b) * 64);
                            const int s0 = (int8_t) scale[2 * b], s1 = (int8_t) scale[2 * b + 1];
#pragma unroll
                            for (int j = 0; j < N; ++j) {
                                const int xb = j * nb + sb * 8 + b;
                                const sycl::int4 x0 = sq[2 * xb], x1 = sq[2 * xb + 1];
                                int32_t i0 = 0, i1 = 0;
#pragma unroll
                                for (int m = 0; m < 4; ++m) {
                                    i0 = dp4a((int32_t) ((w[m] << 4) & 0xF0F0F0F0u), x0[m], i0);
                                    i1 = dp4a((int32_t) (w[m] & 0xF0F0F0F0u), x1[m], i1);
                                }
                                sum[j] += (float) (s0 * i0 + s1 * i1) * sd[xb];
                            }
                        }
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[j] += sum[j] * d;
                    }
                }
                if (parts > 1) {
#pragma unroll
                    for (int j = 0; j < N; ++j) part[(sgid * N + j) * SG + lane] = acc[j];
                    sycl::group_barrier(it.get_group());
                    if (piece == 0) {
#pragma unroll
                        for (int j = 0; j < N; ++j)
                            for (int p = 1; p < parts; ++p) acc[j] += part[((sgid + p) * N + j) * SG + lane];
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (tile < tiles && piece == 0) {
                    int k = 0;
                    while (tile >= g.start[k + 1]) ++k;
                    const DenseSegment & seg = g.s[k];
                    const int row = (tile - g.start[k]) * SG + lane;
#pragma unroll
                    for (int j = 0; j < N; ++j) seg.y[(size_t) j * seg.rows + row] = acc[j];
                }
            }
        });
    });
}

// Rounded input rows of a long batch, in groups of 8 M tokens: codes [group][block][token][32], scales
// [group][block][token].
struct Rounded {
    int8_t * codes = nullptr;
    float * scales = nullptr;
    size_t room = 0;
};
Rounded & rounded(sycl::queue & q, size_t values) {
    static Rounded r;
    if (values > r.room) {
        q.wait();
        if (r.codes) sycl::free(r.codes, q);
        if (r.scales) sycl::free(r.scales, q);
        r.codes = sycl::malloc_device<int8_t>(values, q);
        r.scales = sycl::malloc_device<float>(values / 32, q);
        r.room = values;
        if (!r.codes || !r.scales) throw std::runtime_error("mistral5: not enough GPU memory for rounded inputs");
    }
    return r;
}

// Batches from 9 tokens: XMX, a sub-group a tile of rows times 8 M tokens. Same rounding and result as linear4_run.
template <int M>
sycl::event linear4_tiles(sycl::queue & q, const DenseSegment * segments, int n, int cols, const float * x, int count) {
    constexpr int T = 8 * M;
    const int nb = cols / 32, nsb = cols / 256, sets = (count + T - 1) / T;
    const Rounded & r = rounded(q, (size_t) sets * T * cols);
    auto * xq = r.codes;
    auto * xd = r.scales;
    q.parallel_for(sycl::nd_range<2>({(size_t) sets * T, (size_t) nb * SG}, {1, SG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int t = (int) it.get_group(0), b = (int) it.get_group(1), lane = (int) sg.get_local_id()[0];
        sycl::float2 v(0.0f);
        if (t < count) v = block<float, 2>(sg, x + (size_t) t * cols + 32 * (size_t) b);
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])), sycl::maximum<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        const size_t at = ((size_t) (t / T) * nb + b) * T + t % T;
        xq[at * 32 + lane] = (int8_t) sycl::round(v[0] * id);
        xq[at * 32 + 16 + lane] = (int8_t) sycl::round(v[1] * id);
        if (lane == 0) xd[at] = d;
    });
    sycl::event last;
    for (int i = 0; i < n; ++i) {
        const DenseSegment seg = segments[i];
        // The token sets of a tile run together, so its weights come from the cache after the first.
        last = q.parallel_for(sycl::nd_range<2>({(size_t) seg.rows / SG, (size_t) sets * SG}, {1, SG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int tile = (int) it.get_group(0), set = (int) it.get_group(1), lane = (int) sg.get_local_id()[0];
            const auto * codes = (const uint32_t *) (seg.w + (size_t) tile * nb * 256);
            const uint8_t * meta = seg.a + (size_t) tile * nsb * 288;
            const int8_t * a = xq + (size_t) set * nb * T * 32;
            const float * ad = xd + (size_t) set * nb * T;
            float acc[T];
#pragma unroll
            for (int j = 0; j < T; ++j) acc[j] = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                const sycl::vec<uint8_t, 16> scale = block<uint8_t, 16>(sg, meta + (size_t) sb * 288);
                const float d = h2f_bits(block<uint16_t, 1>(sg, (const uint16_t *) (meta + (size_t) sb * 288 + 256))[0]) * (1.0f / 16);
                float sum[T];
#pragma unroll
                for (int j = 0; j < T; ++j) sum[j] = 0.0f;
                for (int b = 0; b < 8; ++b) {
                    const size_t at = (size_t) sb * 8 + b;
                    const sycl::uint4 w = block<uint32_t, 4>(sg, codes + at * 64);
                    const int s0 = (int8_t) scale[2 * b], s1 = (int8_t) scale[2 * b + 1];
                    v8i lo(0), hi(0);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        lo[m] = (int32_t) ((w[m] << 4) & 0xF0F0F0F0u);
                        hi[4 + m] = (int32_t) (w[m] & 0xF0F0F0F0u);
                    }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const auto v = block<uint16_t, 8>(sg, (const uint16_t *) (a + (at * T + m * 8) * 32));
                        const float * xs = ad + at * T + m * 8;
                        v8us av;
#pragma unroll
                        for (int j = 0; j < 8; ++j) av[j] = v[j];
                        v8i i0(0), i1(0);
#ifdef __SYCL_DEVICE_ONLY__
                        i0 = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, av, lo, i0, int8_operands);
                        i1 = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, av, hi, i1, int8_operands);
#endif
#pragma unroll
                        for (int j = 0; j < 8; ++j) sum[m * 8 + j] += (float) (s0 * i0[j] + s1 * i1[j]) * xs[j];
                    }
                }
#pragma unroll
                for (int j = 0; j < T; ++j) acc[j] += sum[j] * d;
            }
#pragma unroll
            for (int j = 0; j < T; ++j)
                if (set * T + j < count) seg.y[(size_t) (set * T + j) * seg.rows + tile * SG + lane] = acc[j];
        });
    }
    return last;
}

}  // namespace

sycl::event linear4_multi(sycl::queue & q, const DenseSegment * segments, int n, int cols, const float * x, int count) {
    if (n < 1 || n > 8 || count < 1) throw std::runtime_error("mistral5: unsupported 4-bit product");
    switch (count) {
        case 1: return linear4_run<1>(q, segments, n, cols, x);
        case 2: return linear4_run<2>(q, segments, n, cols, x);
        case 3: return linear4_run<3>(q, segments, n, cols, x);
        case 4: return linear4_run<4>(q, segments, n, cols, x);
        case 5: return linear4_run<5>(q, segments, n, cols, x);
        case 6: return linear4_run<6>(q, segments, n, cols, x);
        case 7: return linear4_run<7>(q, segments, n, cols, x);
        case 8: return linear4_run<8>(q, segments, n, cols, x);
        default: break;
    }
    if (count <= 16) return linear4_tiles<2>(q, segments, n, cols, x, count);
    return linear4_tiles<4>(q, segments, n, cols, x, count);
}

bool router_fits(const float * w, int rows, int cols) {
    if (rows % SG || cols % 256) return false;
    for (size_t i = 0; i < (size_t) rows * cols; ++i)
        if (std::bit_cast<uint32_t>(w[i]) & 0xFFFF) return false;
    return true;
}

void router_pack(sycl::queue & q, const float * src, uint16_t * dst, int rows, int cols) {
    q.parallel_for(sycl::range<2>((size_t) rows, (size_t) cols), [=](sycl::id<2> id) {
        dst[(id[0] / SG * cols + id[1]) * SG + id[0] % SG] = (uint16_t) (sycl::bit_cast<uint32_t>(src[id[0] * cols + id[1]]) >> 16);
    });
}

void router_unpack(sycl::queue & q, const uint16_t * src, float * dst, int rows, int cols) {
    q.parallel_for(sycl::range<2>((size_t) rows, (size_t) cols), [=](sycl::id<2> id) {
        dst[id[0] * cols + id[1]] = sycl::bit_cast<float>((uint32_t) src[(id[0] / SG * cols + id[1]) * SG + id[0] % SG] << 16);
    });
}

namespace {
template <int N>
sycl::event router_run(sycl::queue & q, const uint16_t * w, const float * bias, const float * x, int rows, int cols,
                       bool logits, float * raw, float * rank) {
    // A work-group a tile, a sub-group a sixteenth of its columns.
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> part((size_t) WG * N, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) rows / SG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int tile = (int) it.get_group(0), piece = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const int mine = cols / RPG;
            const uint16_t * at = w + ((size_t) tile * cols + piece * mine) * SG;
            float acc[N];
#pragma unroll
            for (int t = 0; t < N; ++t) acc[t] = 0.0f;
            for (int c = 0; c < mine; c += 16) {
                const auto lo = block<uint16_t, 8>(sg, at + c * SG), hi = block<uint16_t, 8>(sg, at + (c + 8) * SG);
                float v[N];
#pragma unroll
                for (int t = 0; t < N; ++t) v[t] = block<float, 1>(sg, x + (size_t) t * cols + piece * mine + c)[0];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float f = sycl::bit_cast<float>((uint32_t) (j < 8 ? lo[j % 8] : hi[j % 8]) << 16);
#pragma unroll
                    for (int t = 0; t < N; ++t) acc[t] = sycl::mad(f, sycl::group_broadcast(sg, v[t], j), acc[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < N; ++t) part[(piece * N + t) * SG + lane] = acc[t];
            sycl::group_barrier(it.get_group());
            if (piece < N) {  // sub-group t adds up token t
                float z = 0.0f;
                for (int k = 0; k < RPG; ++k) z += part[(k * N + piece) * SG + lane];
                const float p = 1.0f / (1.0f + sycl::exp(-z));
                const int r = tile * SG + lane, at = piece * rows + r;
                rank[at] = (logits ? z : p) + bias[r];
                if (raw) raw[at] = p;
            }
        });
    });
}
}  // namespace

sycl::event router_scores(sycl::queue & q, const uint16_t * w, const float * bias, const float * x, int rows, int cols,
                          int count, bool logits, float * raw, float * rank) {
    switch (count) {
        case 1: return router_run<1>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 2: return router_run<2>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 3: return router_run<3>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 4: return router_run<4>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 5: return router_run<5>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 6: return router_run<6>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 7: return router_run<7>(q, w, bias, x, rows, cols, logits, raw, rank);
        case 8: return router_run<8>(q, w, bias, x, rows, cols, logits, raw, rank);
        default: throw std::runtime_error("mistral5: too many inputs for one routing pass");
    }
}

}
