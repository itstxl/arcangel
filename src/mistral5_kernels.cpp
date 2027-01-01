#include "mistral5_kernels.h"

#include "kernels.h"
#include "mistral5_cpu.h"
#include "quant.h"
#include "quant_tables.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>

#include <array>
#include <stdexcept>
#include <string>

// The sub-group's own matrix and 2D block instructions: joint_matrix can only fill a matrix from memory.
typedef uint16_t v8us __attribute__((ext_vector_type(8)));
typedef int32_t v8i __attribute__((ext_vector_type(8)));
typedef int32_t v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
extern SYCL_EXTERNAL v8f __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int, v8us, v8i, v8f, int);
extern SYCL_EXTERNAL void __spirv_Subgroup2DBlockLoadINTEL(int, int, int, int, const __attribute__((opencl_global)) void *, int, int, int, v2i, void *);
extern SYCL_EXTERNAL void __spirv_Subgroup2DBlockStoreINTEL(int, int, int, int, const void *, __attribute__((opencl_global)) void *, int, int, int, v2i);
#endif

namespace ink::mistral5 {

namespace {

[[maybe_unused]] constexpr int fp16_operands = 0x400 | 0x800;  // MatrixAPackedFloat16 | MatrixBPackedFloat16

inline int32_t ld32(const uint8_t * p) {  // 2-byte aligned (IQ2_XXS's 66-byte blocks)
    const auto * h = (const uint16_t *) p;
    return (int32_t) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
}

// One unit of row . x for format T; units are 32 values (IQ2_XXS) or 128 (Q2_K, half a super-block).
template <uint32_t T> constexpr int unit_values() { return T == q::Q2_K ? 128 : 32; }

template <uint32_t T>
inline float unit_dot(const uint8_t * row, int u, const int8_t * xq, const float * xd, const uint64_t * grid) {
    if constexpr (T == q::MXFP4) {
        // 17-byte blocks: E8M0 scale, 16 bytes of nibbles (low: values 0-15, high: 16-31). Whole dwords from memory (the
        // block never ends before the last one starts), then the int8 values (2 x E2M1) from the codes' bits.
        const auto at = (uintptr_t) (row + (size_t) u * 17);
        const auto * p = (const uint32_t *) (at & ~(uintptr_t) 3);
        const auto w4 = *(const sycl::uint4 *) p;
        const uint32_t w[5] = {w4[0], w4[1], w4[2], w4[3], p[4]};
        const int sh = 8 * (int) (at & 3);
        const sycl::int4 * xv = (const sycl::int4 *) (xq + 32 * (size_t) u);
        const sycl::int4 x0 = xv[0], x1 = xv[1];
        const auto values = [](uint32_t c) {
            constexpr uint32_t m = 0x01010101u;
            const uint32_t b0 = c & m, b1 = (c >> 1) & m, b2 = (c >> 2) & m, n1 = b1 ^ m, n2 = b2 ^ m;
            const uint32_t mag = ((b2 & b1) << 3) | ((b2 & (n1 | b0)) << 2) | (((n2 & b1) | (b2 & n1 & b0)) << 1) | (n2 & b0);
            return signed4(mag, ((c >> 3) & (b0 | b1 | b2)) * 0xFFu);  // no sign on a zero: signed4 would carry
        };
        int32_t isum = 0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = sh == 24 ? w[k + 1] : (w[k] >> (sh + 8)) | (w[k + 1] << (24 - sh));
            isum = dp4a(values(c), x0[k], isum);
            isum = dp4a(values(c >> 4), x1[k], isum);
        }
        return xd[u] * q::e8m0_half((uint8_t) (w[0] >> sh)) * (float) isum;
    } else if constexpr (T == q::IQ2_XXS) {
        // 66-byte blocks: f16 d, then 8 chunks of (4 grid indices, 4 x 7 sign bits + 4-bit scale)
        const uint8_t * b = row + (size_t) (u / 8) * 66;
        const uint8_t * p = b + 2 + 8 * (u % 8);
        const uint32_t a0 = (uint32_t) ld32(p), a1 = (uint32_t) ld32(p + 4);
        const sycl::int4 * xv = (const sycl::int4 *) (xq + 32 * (size_t) u);
        const sycl::int4 x0 = xv[0], x1 = xv[1];
        int32_t isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = grid[(a0 >> (8 * l)) & 0xFF];
            const uint32_t s = q::ksign8((a1 >> (7 * l)) & 127);
            const int32_t xa = l < 2 ? x0[2 * l] : x1[2 * l - 4], xb = l < 2 ? x0[2 * l + 1] : x1[2 * l - 3];
            isum = dp4a(signed4((uint32_t) g, byte_mask4(s & 0xF)), xa, isum);
            isum = dp4a(signed4((uint32_t) (g >> 32), byte_mask4(s >> 4)), xb, isum);
        }
        const float d = h2f_bits(*(const uint16_t *) b);
        return xd[u] * d * (0.5f + (float) (a1 >> 28)) * 0.25f * (float) isum;
    } else {  // Q2_K: 84-byte blocks: scales[16] (4-bit scale, 4-bit min), qs[64], f16 d, f16 dmin
        const uint8_t * b = row + (size_t) (u / 2) * 84;
        const int half = u % 2;
        const uint32_t * qw = (const uint32_t *) (b + 16 + 32 * half);  // 4-byte aligned (84-byte blocks)
        uint32_t q0[4], q1[4];
        for (int k = 0; k < 4; ++k) q0[k] = qw[k], q1[k] = qw[4 + k];
        const float d = h2f_bits(*(const uint16_t *) (b + 80)), dmin = h2f_bits(*(const uint16_t *) (b + 82));
        const int8_t * xb = xq + 128 * (size_t) u;
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) {  // 32 values: q[l] >> 2j, l < 16 with scale 2j, l >= 16 with scale 2j + 1
            const sycl::int4 * xv = (const sycl::int4 *) (xb + 32 * j);
            const sycl::int4 x0 = xv[0], x1 = xv[1];
            int32_t i0 = 0, i1 = 0, s0 = 0, s1 = 0;
            for (int k = 0; k < 4; ++k) {
                i0 = dp4a((int32_t) ((q0[k] >> (2 * j)) & 0x03030303u), x0[k], i0);
                i1 = dp4a((int32_t) ((q1[k] >> (2 * j)) & 0x03030303u), x1[k], i1);
                s0 = dp4a(0x01010101, x0[k], s0);
                s1 = dp4a(0x01010101, x1[k], s1);
            }
            const uint8_t c0 = b[8 * half + 2 * j], c1 = b[8 * half + 2 * j + 1];
            acc += xd[4 * u + j] * (d * ((float) (c0 & 0xF) * (float) i0 + (float) (c1 & 0xF) * (float) i1) -
                                    dmin * ((float) (c0 >> 4) * (float) s0 + (float) (c1 >> 4) * (float) s1));
        }
        return acc;
    }
}

// LPR lanes a row, PASSES rows a lane group in turn; the IQ2_XXS codebook in local memory.
template <uint32_t T, int LPR>
void launch(sycl::queue & q, const uint8_t * const * bases, size_t rb, int cols, int rows_e, int slots,
            const int8_t * xq, const float * xd, int x_slot_blocks, float * y, const int32_t * map, int x_div) {
    constexpr int PASSES = 2, RPS = SG / LPR, ROWS_WG = (WG / SG) * RPS * PASSES;
    const int total = rows_e * slots, units = cols / unit_values<T>();
    const size_t groups = ((size_t) total + ROWS_WG - 1) / ROWS_WG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint64_t, 1> grid(T == q::IQ2_XXS ? 256 : 1, h);
        h.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            uint64_t * g = &grid[0];
            // Slots without a matrix have no output. A group covers few rows: two slots at most.
            const int top = (int) it.get_group(0) * ROWS_WG, end = std::min(top + ROWS_WG, total) - 1;
            if (!bases[top / rows_e] && !bases[end / rows_e]) return;
            if constexpr (T == q::IQ2_XXS) {
                for (int i = (int) it.get_local_id(0); i < 256; i += WG) g[i] = tables::iq2xxs_grid[i];
                sycl::group_barrier(it.get_group());
            }
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sub = lane / LPR, ll = lane % LPR;
            for (int pass = 0; pass < PASSES; ++pass) {
                const int r = (int) (((it.get_group(0) * (WG / SG) + sg.get_group_id()[0]) * PASSES + pass) * RPS + sub);
                float acc = 0.0f;
                const bool used = r < total && bases[r / rows_e];
                if (used) {
                    const int s = r / rows_e, row = r % rows_e, slot = map ? map[s] : s;
                    const uint8_t * w = bases[s] + (size_t) row * rb;
                    const size_t xo = (size_t) (slot / x_div) * x_slot_blocks;
                    for (int u = ll; u < units; u += LPR) acc += unit_dot<T>(w, u, xq + 32 * xo, xd + xo, g);
                }
                for (int off = LPR / 2; off > 0; off /= 2) acc += sycl::permute_group_by_xor(sg, acc, off);
                if (used && ll == 0) y[(map ? (size_t) map[r / rows_e] * rows_e + r % rows_e : (size_t) r)] = acc;
            }
        });
    });
}


namespace sx = sycl::ext::oneapi::experimental;
using half = sycl::half;

// bytes of a 256-column chunk of a row and its SLM stride in dwords (+3 bytes of misalignment, multiple of 4)
template <uint32_t T> constexpr bool by_columns = T == iq2_columns || T == mxfp4_columns;
template <uint32_t T> constexpr int chunk_bytes() { return T == q::IQ2_XXS ? 66 : T == q::MXFP4 ? 136 : 84; }
template <uint32_t T> constexpr int chunk_words() { return ((chunk_bytes<T>() + 3 + 3) / 4 + 3) / 4 * 4; }
[[maybe_unused]] inline uint32_t sign2(uint32_t s) { return ((s << 15) | (s << 30)) & 0x80008000u; }
// 32 weights of unit u (of 8) of the row staged at r (off: its byte misalignment), as 16 VNNI half pairs
template <uint32_t T> inline void unit_slm(const uint32_t * r, int off, int u, const uint32_t * grid, uint32_t * dst) {
    auto scaled = [](uint32_t bits, half d) { return sycl::bit_cast<uint32_t>(sycl::bit_cast<sycl::vec<half, 2>>(bits) * d); };
    if constexpr (T == q::IQ2_XXS) {
        const uint32_t head = r[0] >> (8 * off);
        const int p = off + 2 + 8 * u;
        const auto w = *(const sycl::vec<uint32_t, 3> *) (r + p / 4);
        const bool sh = p & 2;
        const uint32_t a0 = sh ? (w[0] >> 16) | (w[1] << 16) : w[0], a1 = sh ? (w[1] >> 16) | (w[2] << 16) : w[1];
        const half d = (half) (h2f_bits((uint16_t) head) * (0.5f + (float) (a1 >> 28)) * 0.25f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const auto v = *(const sycl::uint4 *) (grid + 4 * ((a0 >> (8 * l)) & 0xFF));
            const uint32_t s = q::ksign8((a1 >> (7 * l)) & 127);
#pragma unroll
            for (int k = 0; k < 4; ++k) dst[4 * l + k] = scaled(v[k] ^ sign2(s >> (2 * k)), d);
        }
    } else if constexpr (T == q::MXFP4) {
        const int p = off + 17 * u, sh = 8 * (p & 3);
        const auto lo = *(const sycl::uint4 *) (r + p / 4);
        const uint32_t w4 = r[p / 4 + 4];
        const uint32_t w[5] = {lo[0], lo[1], lo[2], lo[3], w4};
        const half d = (half) (q::e8m0_half((uint8_t) (w[0] >> sh)) * 32768.0f);
        // eem as a half's exponent and top mantissa bit: the same small-float rules, scaled by 2^-15
        auto pair = [](uint32_t x) { return ((x & 0x00070007u) << 9) | ((x & 0x00080008u) << 12); };
        const int s1 = sh + 8;
#pragma unroll
        for (int k = 0; k < 4; ++k) {  // code bytes 4k..4k+3
            const uint32_t c = s1 == 32 ? w[k + 1] : (w[k] >> s1) | (w[k + 1] << (32 - s1));
            const uint32_t a = (c & 0xFFu) | ((c & 0xFF00u) << 8), b = ((c >> 16) & 0xFFu) | ((c >> 8) & 0xFF0000u);
            dst[2 * k] = scaled(pair(a), d);
            dst[2 * k + 1] = scaled(pair(b), d);
            dst[8 + 2 * k] = scaled(pair(a >> 4), d);
            dst[9 + 2 * k] = scaled(pair(b >> 4), d);
        }
    } else {
        const int hf = u / 4, j = u % 4;
        const uint32_t dd = r[20];
        const float d = h2f_bits((uint16_t) dd), dm = h2f_bits((uint16_t) (dd >> 16));
        const uint32_t c = r[2 * hf + j / 2] >> (16 * (j % 2));
        const auto q0 = *(const sycl::uint4 *) (r + 4 + 8 * hf), q1 = *(const sycl::uint4 *) (r + 8 + 8 * hf);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t cc = c >> (8 * h);
            const half sc = (half) (d * (cc & 15)), mn = (half) (dm * ((cc >> 4) & 15));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = (h ? q1 : q0)[w] >> (2 * j);
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const uint32_t vv = v >> (16 * z);
                    const sycl::vec<half, 2> o{(half) (uint16_t) (vv & 3) * sc - mn, (half) (uint16_t) ((vv >> 8) & 3) * sc - mn};
                    dst[8 * h + 2 * w + z] = sycl::bit_cast<uint32_t>(o);
                }
            }
        }
    }
}

// As unit_slm, from the planes of a column format: byte p of a lane's row, d its scale.
template <uint32_t T> inline void unit_planes(const uint8_t * p, float d, const uint32_t * grid, uint32_t * dst) {
    auto scaled = [](uint32_t bits, half d) { return sycl::bit_cast<uint32_t>(sycl::bit_cast<sycl::vec<half, 2>>(bits) * d); };
    if constexpr (T == iq2_columns) {
        const int scale = (p[4] >> 7) | ((p[5] >> 6) & 2) | ((p[6] >> 5) & 4) | ((p[7] >> 4) & 8);
        const half f = (half) (d * (0.5f + (float) scale) * 0.25f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const auto v = *(const sycl::uint4 *) (grid + 4 * p[l]);
            const uint32_t s = q::ksign8(p[4 + l] & 127);
#pragma unroll
            for (int k = 0; k < 4; ++k) dst[4 * l + k] = scaled(v[k] ^ sign2(s >> (2 * k)), f);
        }
    } else {
        const half f = (half) (d * 32768.0f);
        auto pair = [](uint32_t x) { return ((x & 0x00070007u) << 9) | ((x & 0x00080008u) << 12); };
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t c = p[2 * k] | ((uint32_t) p[2 * k + 1] << 16);
            dst[k] = scaled(pair(c), f);
            dst[8 + k] = scaled(pair(c >> 4), f);
        }
    }
}

// One sub-group: 16 rows of an expert by up to XT routed tokens. Rows are staged in SLM a 256-column chunk at a time (a
// gather down a column touches a cache line a row), decoded to scaled FP16 pairs in registers and fed to XMX.
template <uint32_t T, int XT, int GRF, bool Up> struct ExpertTiles {
    static constexpr int SGW = 16;
    ExpertGroup group;
    size_t rb;
    int cols, tiles, slices, rows, height;
    const half * x;
    half * y;
    sycl::local_accessor<uint32_t, 1> grid, stage;
    auto get(sx::properties_tag) const { return sx::properties{sycl::ext::intel::experimental::grf_size<GRF>, sx::sub_group_size<16>}; }
    void operator()([[maybe_unused]] sycl::nd_item<1> it) const {
#ifdef __SYCL_DEVICE_ONLY__
        const auto sg = it.get_sub_group();
        if constexpr (T == q::IQ2_XXS || T == iq2_columns) {
            for (int i = (int) it.get_local_id(0); i < 1024; i += 16 * SGW) {
                auto bits = [](uint64_t v) { return (uint32_t) sycl::bit_cast<uint16_t>((half) (float) (v & 0xFF)); };
                const uint64_t v = tables::iq2xxs_grid[i / 4] >> (16 * (i % 4));
                grid[i] = bits(v) | (bits(v >> 8) << 16);
            }
            sycl::group_barrier(it.get_group());
        }
        const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
        const int gi = (int) it.get_group(0) * SGW + sgid, ti = gi / slices, r0 = (gi % slices) * 16;
        if (ti >= tiles) return;
        int e = 0;
        while (e + 1 < group.size && group.entries[e + 1].tile <= ti) ++e;
        const auto & entry = group.entries[e];
        const int p0 = (ti - entry.tile) * XT, y0 = entry.offset + p0;
        constexpr int M = XT / 8, BH = XT < 32 ? XT : 32, CB = chunk_bytes<T>(), CW = chunk_words<T>();
        const int live = (sycl::min(XT, entry.count - p0) + 7) / 8;
        const uint8_t * w = entry.base + (size_t) (by_columns<T> ? r0 / 256 * 256 : r0) * rb;
        [[maybe_unused]] uint32_t * st = &stage[by_columns<T> ? 0 : (size_t) sgid * CW * 16];
        // Planes of 256 rows; 2D reads start on a cache line.
        [[maybe_unused]] constexpr int planes = T == iq2_columns ? 8 : 16;
        [[maybe_unused]] const auto rows16 = [&]<int B, int N>(const uint8_t * p, void * to) {
            __spirv_Subgroup2DBlockLoadINTEL(B, 16, N, 1, (const __attribute__((opencl_global)) void *) (p + (r0 % 256) * B / 64 * 64), 256, N, 256, v2i{r0 % (64 / B), 0}, to);
        };
        v8f acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = v8f(0.0f);
        const auto * xg = (const __attribute__((opencl_global)) void *) x;
        for (int c = 0, u = 0; c < cols / 256; ++c) {
            [[maybe_unused]] int off = 0;
            [[maybe_unused]] half d16;
            if constexpr (T == iq2_columns) rows16.template operator()<2, 1>(w + (size_t) c * 16896, &d16);
            else if constexpr (!by_columns<T>) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const auto src = (uintptr_t) (w + (size_t) r * rb + (size_t) c * CB);
                const auto * p = (const uint32_t *) (src & ~(uintptr_t) 3);
                const int words = (int) ((src & 3) + CB + 3) / 4;
#pragma unroll
                for (int o = 0; o < CW; o += 16) if (o + lane < words) st[r * CW + o + lane] = p[o + lane];
            }
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::sub_group);
            off = (int) ((uintptr_t) (w + (size_t) lane * rb + (size_t) c * CB) & 3);
            }
            for (int k8 = 0; k8 < 8; ++k8, ++u) {
                // Whole tiles of activations, issued before the decode that overlaps their latency.
                uint16_t a[(M + 3) / 4][2 * BH];
                __spirv_Subgroup2DBlockLoadINTEL(2, 16, BH, 2, xg, cols * 2, height, cols * 2, v2i{u * 32, y0}, &a[0][0]);
#pragma unroll
                for (int g = 1; g < M / 4; ++g)
                    if (live > 4 * g) __spirv_Subgroup2DBlockLoadINTEL(2, 16, 32, 2, xg, cols * 2, height, cols * 2, v2i{u * 32, y0 + 32 * g}, &a[g][0]);
                uint32_t v[16];
                if constexpr (by_columns<T>) {
                    uint8_t p[planes];
                    if constexpr (T == iq2_columns) {
                        rows16.template operator()<1, 8>(w + (size_t) c * 16896 + 512 + 2048 * k8, p);
                        unit_planes<T>(p, (float) d16, &grid[0], v);
                    } else {
                        uint8_t e8;
                        rows16.template operator()<1, 1>(w + (size_t) u * 4352, &e8);
                        rows16.template operator()<1, 16>(w + (size_t) u * 4352 + 256, p);
                        unit_planes<T>(p, q::e8m0_half(e8), nullptr, v);
                    }
                } else unit_slm<T>(st + lane * CW, off, k8, &grid[0], v);
                v8i b0, b1;
#pragma unroll
                for (int k = 0; k < 8; ++k) { b0[k] = (int) v[k]; b1[k] = (int) v[8 + k]; }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (m >= live) break;
                    v8us a0, a1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) { a0[r] = a[m / 4][(m % 4) * 8 + r]; a1[r] = a[m / 4][BH + (m % 4) * 8 + r]; }
                    acc[m] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, a0, b0, acc[m], fp16_operands);
                    acc[m] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, a1, b1, acc[m], fp16_operands);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m >= live) break;
            v8us o;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float z = acc[m][r];
                if constexpr (Up) {
                    z = sycl::fmax(0.0f, 16.0f * sycl::tanh(z / 16.0f));
                    z *= z;
                }
                o[r] = sycl::bit_cast<uint16_t>((half) z);
            }
            __spirv_Subgroup2DBlockStoreINTEL(2, 16, 8, 1, &o, (__attribute__((opencl_global)) void *) y, rows * 2, height, rows * 2, v2i{r0, y0 + m * 8});
        }
#endif
    }
};

template <uint32_t T, int XT, int GRF, bool Up>
void tiles_launch(sycl::queue & q, ExpertGroup group, size_t rb, int cols, int rows, const half * x, half * y) {
    using Kernel = ExpertTiles<T, XT, GRF, Up>;
    int tiles = 0;
    for (int e = 0; e < group.size; ++e) {
        group.entries[e].tile = tiles;
        tiles += (group.entries[e].count + XT - 1) / XT;
    }
    // Clamp the final 32-row block load to the group's actual padded extent.
    const auto & last = group.entries[group.size - 1];
    const int height = last.offset + (last.count + 7) / 8 * 8;
    const int slices = rows / 16;
    const size_t groups = ((size_t) slices * tiles + Kernel::SGW - 1) / Kernel::SGW;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint32_t, 1> grid(T == q::IQ2_XXS || T == iq2_columns ? 1024 : 1, h),
            stage(by_columns<T> ? 1 : Kernel::SGW * 16 * chunk_words<T>(), h);
        h.parallel_for(sycl::nd_range<1>(groups * Kernel::SGW * 16, Kernel::SGW * 16),
                       Kernel{group, rb, cols, tiles, slices, rows, height, x, y, grid, stage});
    });
}

// Column-major down matrices (see mistral5_cpu.h): a work-group a 64-row tile, its sub-groups a run of columns each, 4 rows
// a lane. Activations are mostly zero, and a zero's weights are never read (MXFP4) or decoded (IQ2_XXS: 8 at a time).
template <class E, int N> inline std::array<E, N> stripe(const sycl::sub_group & sg, const uint8_t * p) {
    std::array<E, N> v;
    sx::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>((const E *) p), sycl::span<E, N>(v),
                   sx::properties(sx::data_placement_striped, sx::contiguous_memory, sx::full_group));
    return v;
}

template <uint32_t T>
void columns_launch(sycl::queue & q, const uint8_t * const * bases, int cols, int rows_e, int slots, const int8_t * xq,
                    const float * xd, int x_slot_blocks, float * y, const int32_t * map, int x_div) {
        constexpr int PIECES = 16, LOADS = 8, ROWS = 64, BYTES = T == iq2_columns ? 528 : 1088;  // a 32-column block of a tile, d included
    const int tiles = rows_e / ROWS, blocks = cols / 32;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint64_t, 1> grid(T == iq2_columns ? 256 : 1, h);
        sycl::local_accessor<float, 1> parts(PIECES * ROWS, h);
        h.parallel_for(sycl::nd_range<1>((size_t) tiles * slots * PIECES * SG, PIECES * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int s = (int) it.get_group(0) / tiles, tile = (int) it.get_group(0) % tiles;
            const uint8_t * base = bases[s];
            if (!base) return;
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], piece = (int) sg.get_group_id()[0], slot = map ? map[s] : s;
            if constexpr (T == iq2_columns) {
                for (int i = (int) it.get_local_id(0); i < 256; i += PIECES * SG) grid[i] = tables::iq2xxs_grid[i];
                sycl::group_barrier(it.get_group());
            }
            base += (size_t) (tile / 4) * 4 * blocks * BYTES;
            const int part = tile % 4;  // of a 256-row tile
            const size_t xo = (size_t) (slot / x_div) * x_slot_blocks;
            const int8_t * xs = xq + 32 * xo;
            const float * ds = xd + xo;
            float acc[4] = {};
            constexpr uint32_t ones = 0x01010101u;
            if constexpr (T == iq2_columns) {
                for (int sb = blocks / 8 * piece / PIECES; sb < blocks / 8 * (piece + 1) / PIECES; ++sb) {
                    const uint8_t * w = base + (size_t) sb * 4 * 4224;
                    float sum[4] = {};
                    for (int c = 0; c < 8; ++c) {
                        const int u = 8 * sb + c;
                        const float d = ds[u];
                        if (d == 0.0f) continue;
                        const auto x = *(const sycl::int8 *) (xs + 32 * (size_t) u);
                        const uint8_t * at = w + 512 + 2048 * c + 64 * part;
                        uint32_t v[8];
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            v[4 + g] = stripe<uint32_t, 1>(sg, at + 1024 + 256 * g)[0];
                            if (x[2 * g] | x[2 * g + 1]) v[g] = stripe<uint32_t, 1>(sg, at + 256 * g)[0];
                        }
                        int32_t dot[4] = {};
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            if (!(x[2 * g] | x[2 * g + 1])) continue;
                            uint32_t t = v[4 + g] & 0x7F7F7F7Fu, par = t ^ (t >> 4);
                            par ^= (par >> 2) & 0x3F3F3F3Fu;
                            par ^= par >> 1;
                            t |= (par & ones) << 7;
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const uint64_t e = grid[(v[g] >> (8 * k)) & 0xFF];
                                const uint32_t n = t >> (8 * k);
                                dot[k] = dp4a(signed4((uint32_t) e, byte_mask4(n & 0xF)), x[2 * g], dot[k]);
                                dot[k] = dp4a(signed4((uint32_t) (e >> 32), byte_mask4((n >> 4) & 0xF)), x[2 * g + 1], dot[k]);
                            }
                        }
                        const uint32_t scale = ((v[4] >> 7) & ones) | ((v[5] >> 6) & (2 * ones)) | ((v[6] >> 5) & (4 * ones)) | ((v[7] >> 4) & (8 * ones));
#pragma unroll
                        for (int k = 0; k < 4; ++k) sum[k] += d * (0.5f + (float) ((scale >> (8 * k)) & 0xFF)) * (float) dot[k];
                    }
                    const uint64_t dd = stripe<uint64_t, 1>(sg, w + 128 * part)[0];
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[k] += 0.25f * h2f_bits((uint16_t) (dd >> (16 * k))) * sum[k];
                }
            } else {
                const auto live = [&](const sycl::uint8 & x) {  // the planes a block needs
                    uint32_t m = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t v = x[j] | x[4 + j], n1 = ((((v & (127 * ones)) + 127 * ones) | v) >> 7) & ones;
                        m |= ((n1 * 0x10204080u) >> 28) << (4 * j);
                    }
                    return m;
                };
                for (int first = blocks * piece / PIECES; first < blocks * (piece + 1) / PIECES; first += 8) {
                sycl::vec<uint32_t, 16> xx[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) xx[i] = *(const sycl::vec<uint32_t, 16> *) (xs + 32 * (size_t) first + 64 * i);
                const auto dd = *(const sycl::float8 *) (ds + first);
                for (int bi = 0; bi < 8; ++bi) {
                    const int u = first + bi;
                    const float d = dd[bi];
                    if (d == 0.0f) continue;
                    const uint8_t * w = base + (size_t) u * 4 * BYTES + 64 * part;
                    sycl::uint8 x;
#pragma unroll
                    for (int i = 0; i < 8; ++i) x[i] = xx[bi / 2][bi % 2 * 8 + i];
                    uint32_t dot[4] = {}, even = 0, odd = 0;
                    int held = 0;
                    // Two rows' sums in one word: the low one's borrow is undone when it is taken out.
                    const auto flush = [&] {
                        const int32_t e = (int16_t) even, o = (int16_t) odd;
                        dot[0] += e, dot[1] += o;
                        dot[2] += (int32_t) (even - e) >> 16, dot[3] += (int32_t) (odd - o) >> 16;
                        even = odd = 0, held = 0;
                    };
                    const auto add = [&](uint32_t c, int32_t f) {
                        const uint32_t b0 = c & ones, b1 = (c >> 1) & ones, b2 = (c >> 2) & ones, n1 = b1 ^ ones, n2 = b2 ^ ones;
                        const uint32_t mag = ((b2 & b1) << 3) | ((b2 & (n1 | b0)) << 2) | (((n2 & b1) | (b2 & n1 & b0)) << 1) | (n2 & b0);
                        const uint32_t neg = (c >> 3) & ones;
                        const auto wide = [](uint32_t m, uint32_t n) {  // two magnitudes and signs -> a pair of int16 as one sum
                            const uint32_t mm = m & 0x00FF00FFu, nn = (n & 0x00FF00FFu) * 0xFFFFu;
                            return mm - 2 * (mm & nn);
                        };
                        even += wide(mag, neg) * (uint32_t) f;
                        odd += wide(mag >> 8, neg >> 8) * (uint32_t) f;
                    };
                    // The reads go out together: each takes longer than the work on it.
                    uint32_t m = live(x);
                    const uint32_t e8 = stripe<uint32_t, 1>(sg, w)[0];
                    while (m) {
                        int at[LOADS];
                        uint32_t code[LOADS];
                        const int n = sycl::min((int) sycl::popcount(m), LOADS);
#pragma unroll
                        for (int i = 0; i < LOADS; ++i) {
                            at[i] = m ? (int) sycl::ctz(m) : at[i ? i - 1 : 0];
                            m &= m - 1;
                        }
#pragma unroll
                        for (int i = 0; i < LOADS; ++i) code[i] = stripe<uint32_t, 1>(sg, w + 256 + 256 * at[i])[0];
#pragma unroll
                        for (int i = 0; i < LOADS; ++i) {
                            if (i >= n) break;
                            const int j = at[i];
                            const int32_t a = (int8_t) (x[j / 4] >> (8 * (j % 4))), b = (int8_t) (x[4 + j / 4] >> (8 * (j % 4)));
                            if (a) add(code[i], a);
                            if (b) add(code[i] >> 4, b);
                        }
                        if ((held += 2 * LOADS) > 20 - 2 * LOADS) flush();
                    }
                    flush();
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[k] += d * q::e8m0_half((uint8_t) (e8 >> (8 * k))) * (float) (int32_t) dot[k];
                }
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) parts[piece * ROWS + 4 * lane + k] = acc[k];
            sycl::group_barrier(it.get_group());
            if (piece) return;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float sum = acc[k];
#pragma unroll
                for (int p = 1; p < PIECES; ++p) sum += parts[p * ROWS + 4 * lane + k];
                y[(size_t) slot * rows_e + tile * ROWS + 4 * lane + k] = sum;
            }
        });
    });
}

}  // namespace

bool expert_kernel_supported(uint32_t type) { return type == q::IQ2_XXS || type == q::Q2_K || type == q::MXFP4 || type == iq2_columns || type == mxfp4_columns; }

void quantize_blocks(sycl::queue & q, const float * x, int n, int8_t * xq, float * xd, bool activate) {
    const int blocks = n / 32;
    q.parallel_for(sycl::nd_range<1>((size_t) (blocks + WG / SG - 1) / (WG / SG) * WG, WG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int b = (int) (it.get_group(0) * (WG / SG) + sg.get_group_id()[0]);
        if (b >= blocks) return;
        const int lane = (int) sg.get_local_id()[0];
        float v0 = x[32 * b + 2 * lane], v1 = x[32 * b + 2 * lane + 1];
        if (activate) {
            v0 = sycl::fmax(0.0f, 16.0f * sycl::tanh(v0 / 16.0f));
            v1 = sycl::fmax(0.0f, 16.0f * sycl::tanh(v1 / 16.0f));
            v0 *= v0;
            v1 *= v1;
        }
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        xq[32 * b + 2 * lane] = (int8_t) sycl::round(v0 * id);
        xq[32 * b + 2 * lane + 1] = (int8_t) sycl::round(v1 * id);
        if (lane == 0) xd[b] = d;
    });
}

void expert_matvec(sycl::queue & q, uint32_t type, const uint8_t * const * bases, size_t rb, int cols, int rows_e,
                   int slots, const int8_t * xq, const float * xd, int x_slot_blocks, float * y, const int32_t * map,
                   int x_div) {
    if (type == q::MXFP4) {
        if (cols / 32 <= 32) launch<q::MXFP4, 8>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
        else launch<q::MXFP4, 16>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
    } else if (type == q::IQ2_XXS) {
        if (cols % 256) throw std::runtime_error("mistral5: IQ2_XXS expert width");
        if (cols / 32 <= 32) launch<q::IQ2_XXS, 8>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
        else launch<q::IQ2_XXS, 16>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
    } else if (type == iq2_columns || type == mxfp4_columns) {
        if (cols % 4096 || rows_e % 256) throw std::runtime_error("mistral5: column expert size");
        if (type == iq2_columns) columns_launch<iq2_columns>(q, bases, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
        else columns_launch<mxfp4_columns>(q, bases, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
    } else if (type == q::Q2_K) {
        if (cols % 256) throw std::runtime_error("mistral5: Q2_K expert width");
        if (cols / 128 <= 8) launch<q::Q2_K, 4>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
        else launch<q::Q2_K, 16>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
    } else {
        throw std::runtime_error("mistral5: no expert kernel for format " + std::to_string(type));
    }
}

bool expert_tiles_supported(uint32_t type, int cols, int rows) {
    return expert_kernel_supported(type) && cols % 256 == 0 && rows % 256 == 0;
}

void gather_rows(sycl::queue & q, const ExpertGroup & group, int total, const float * src, const int32_t * in, half * dst, int cols) {
    constexpr int lanes = 64;
    q.parallel_for(sycl::nd_range<1>((size_t) total * lanes, lanes), [=](sycl::nd_item<1> it) {
        const int r = (int) it.get_group(0);
        int e = 0;
        while (e + 1 < group.size && group.entries[e + 1].offset <= r) ++e;
        const int j = r - group.entries[e].offset;
        if (j >= group.entries[e].count) return;
        const auto * s = (const sycl::float4 *) (src + (size_t) in[group.entries[e].start + j] * cols);
        auto * d = (sycl::vec<half, 4> *) (dst + (size_t) r * cols);
        for (int c = (int) it.get_local_id(0); c < cols / 4; c += lanes) d[c] = s[c].convert<half>();
    });
}

void expert_tiles(sycl::queue & q, uint32_t type, ExpertGroup group, size_t rb, int cols, int rows, const half * x,
                  half * y, bool activate) {
    auto run = [&]<uint32_t T, int XT, int GRF>() {
        if (activate) tiles_launch<T, XT, GRF, true>(q, group, rb, cols, rows, x, y);
        else tiles_launch<T, XT, GRF, false>(q, group, rb, cols, rows, x, y);
    };
    // Short prompts route a token or two to most experts: load 8 rows of activations for them, not 32.
    // (n_small/n_large, not small/large: the Windows SDK rpcndr.h defines small/large as macros.)
    int n_small = 0, n_large = 0;
    for (int e = 0; e < group.size; ++e) {
        n_small += (group.entries[e].count + 7) / 8;
        n_large += (group.entries[e].count + 31) / 32;
    }
    const bool narrow = n_small * 4 <= n_large * 5;
    if (type == q::IQ2_XXS) narrow ? run.template operator()<q::IQ2_XXS, 8, 128>() : run.template operator()<q::IQ2_XXS, 32, 128>();
    else if (type == q::Q2_K) narrow ? run.template operator()<q::Q2_K, 8, 128>() : run.template operator()<q::Q2_K, 32, 128>();
    // MXFP4's decode costs more: share it between more tokens at twice the registers.
    else if (type == q::MXFP4) narrow ? run.template operator()<q::MXFP4, 8, 128>() : run.template operator()<q::MXFP4, 64, 256>();
    else if (type == iq2_columns) narrow ? run.template operator()<iq2_columns, 8, 128>() : run.template operator()<iq2_columns, 32, 128>();
    else if (type == mxfp4_columns) narrow ? run.template operator()<mxfp4_columns, 8, 128>() : run.template operator()<mxfp4_columns, 64, 256>();
    else throw std::invalid_argument("unsupported grouped expert format");
}

void recurrent_chunk(sycl::queue & q, const RecurrentChunk & r) {
    // A sub-group owns two value columns, so they share the key and query loads.
    constexpr int KW = 128, VW = 64, ST = 3, C = 2, E = KW / 32;
    const auto [query, key, value, decay, write, gate, state, out, groups, count] = r;
    const int keys = groups * KW, vals = groups * VW;
    q.parallel_for(sycl::nd_range<1>((size_t) vals / C * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const auto sg = it.get_sub_group();
        const int c0 = (int) it.get_group(0) * C, h = c0 / VW, i = (int) it.get_local_id(0);
        auto load = [&](const float * p, float * d) {
#pragma unroll
            for (int j = 0; j < E; ++j)
                sx::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p + j * 32), d[j],
                               sx::properties{sx::contiguous_memory, sx::full_group});
        };
        auto project = [&](const float (&s)[C][E], const float * k) {
            sycl::vec<float, C> d;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                float z = 0;
#pragma unroll
                for (int j = 0; j < E; ++j) z = sycl::mad(s[c][j], k[j], z);
                d[c] = z;
            }
            return sycl::reduce_over_group(sg, d, sycl::plus<>());
        };
        float s[C][E], k[E];
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int j = 0; j < E; ++j) s[c][j] = state[(size_t) (c0 + c) * KW + i + j * 32];
        for (int t = 0; t < count; ++t) {
            float carry = decay[t * groups + h];  // applied with the first step's update
#pragma unroll
            for (int st = 0; st < ST; ++st) {
                load(key + (size_t) (t * ST + st) * keys + h * KW, k);
                const auto target = *(const sycl::vec<float, C> *) (value + (size_t) (t * ST + st) * vals + c0);
                const auto error = (target - project(s, k) * carry) * write[(t * ST + st) * groups + h];
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const float ec = error[c];
#pragma unroll
                    for (int j = 0; j < E; ++j) s[c][j] = sycl::mad(k[j], ec, s[c][j] * carry);
                }
                carry = 1.0f;
            }
            load(query + (size_t) t * keys + h * KW, k);
            const auto sum = project(s, k);
            if (i < C) {
                const float z = gate[(size_t) t * vals + c0 + i];
                out[(size_t) t * vals + c0 + i] = sum[i] * sycl::rsqrt((float) KW) * z / (1.0f + sycl::exp(-z));
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int j = 0; j < E; ++j) state[(size_t) (c0 + c) * KW + i + j * 32] = s[c][j];
    });
}

}  // namespace ink::mistral5
