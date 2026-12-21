#include "mistral5_kernels.h"

#include "kernels.h"
#include "quant.h"
#include "quant_tables.h"

#include <stdexcept>
#include <string>

namespace ink::mistral5 {

namespace {

inline int32_t ld32(const uint8_t * p) {  // 2-byte aligned (IQ2_XXS's 66-byte blocks)
    const auto * h = (const uint16_t *) p;
    return (int32_t) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
}

// One unit of row . x for format T; units are 32 values (IQ2_XXS) or 128 (Q2_K, half a super-block).
template <uint32_t T> constexpr int unit_values() { return T == q::Q2_K ? 128 : 32; }

template <uint32_t T>
inline float unit_dot(const uint8_t * row, int u, const int8_t * xq, const float * xd, const uint64_t * grid) {
    if constexpr (T == q::MXFP4) {
        // 17-byte blocks: E8M0 scale, 16 bytes of nibbles (low: values 0-15, high: 16-31). grid holds, per byte, the
        // two int8 values (2 x E2M1) in its low 16 bits.
        const uint8_t * b = row + (size_t) u * 17;
        const sycl::int4 * xv = (const sycl::int4 *) (xq + 32 * (size_t) u);
        const sycl::int4 x0 = xv[0], x1 = xv[1];
        int32_t isum = 0;
        for (int k = 0; k < 4; ++k) {
            uint32_t lo = 0, hi = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t v = (uint32_t) grid[b[1 + 4 * k + j]];
                lo |= (v & 0xFFu) << (8 * j);
                hi |= ((v >> 8) & 0xFFu) << (8 * j);
            }
            isum = dp4a((int32_t) lo, x0[k], isum);
            isum = dp4a((int32_t) hi, x1[k], isum);
        }
        return xd[u] * q::e8m0_half(b[0]) * (float) isum;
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
        sycl::local_accessor<uint64_t, 1> grid(T == q::IQ2_XXS || T == q::MXFP4 ? 256 : 1, h);
        h.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            uint64_t * g = &grid[0];
            if constexpr (T == q::IQ2_XXS) {
                for (int i = (int) it.get_local_id(0); i < 256; i += WG) g[i] = tables::iq2xxs_grid[i];
                sycl::group_barrier(it.get_group());
            } else if constexpr (T == q::MXFP4) {
                for (int i = (int) it.get_local_id(0); i < 256; i += WG)
                    g[i] = (uint64_t) (uint8_t) tables::kvalues_fp4[i & 0xF] | ((uint64_t) (uint8_t) tables::kvalues_fp4[i >> 4] << 8);
                sycl::group_barrier(it.get_group());
            }
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sub = lane / LPR, ll = lane % LPR;
            for (int pass = 0; pass < PASSES; ++pass) {
                const int r = (int) (((it.get_group(0) * (WG / SG) + sg.get_group_id()[0]) * PASSES + pass) * RPS + sub);
                float acc = 0.0f;
                if (r < total) {
                    const int s = r / rows_e, row = r % rows_e, slot = map ? map[s] : s;
                    const uint8_t * w = bases[s] + (size_t) row * rb;
                    const size_t xo = (size_t) (slot / x_div) * x_slot_blocks;
                    for (int u = ll; u < units; u += LPR) acc += unit_dot<T>(w, u, xq + 32 * xo, xd + xo, g);
                }
                for (int off = LPR / 2; off > 0; off /= 2) acc += sycl::permute_group_by_xor(sg, acc, off);
                if (r < total && ll == 0) y[(map ? (size_t) map[r / rows_e] * rows_e + r % rows_e : (size_t) r)] = acc;
            }
        });
    });
}


// A decoded 32-value unit: 8 words of 4 int8 weights and the unit's scale (IQ2_XXS, MXFP4).
struct Unit {
    int32_t w[8];
    float d;
};

template <uint32_t T> inline Unit unit_decode(const uint8_t * row, int u, const uint64_t * grid) {
    Unit o;
    if constexpr (T == q::MXFP4) {
        const uint8_t * b = row + (size_t) u * 17;
        for (int k = 0; k < 4; ++k) {
            uint32_t lo = 0, hi = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t v = (uint32_t) grid[b[1 + 4 * k + j]];
                lo |= (v & 0xFFu) << (8 * j);
                hi |= ((v >> 8) & 0xFFu) << (8 * j);
            }
            o.w[k] = (int32_t) lo;
            o.w[4 + k] = (int32_t) hi;
        }
        o.d = q::e8m0_half(b[0]);
    } else {
        const uint8_t * b = row + (size_t) (u / 8) * 66;
        const uint8_t * p = b + 2 + 8 * (u % 8);
        const uint32_t a0 = (uint32_t) ld32(p), a1 = (uint32_t) ld32(p + 4);
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = grid[(a0 >> (8 * l)) & 0xFF];
            const uint32_t s = q::ksign8((a1 >> (7 * l)) & 127);
            o.w[2 * l] = signed4((uint32_t) g, byte_mask4(s & 0xF));
            o.w[2 * l + 1] = signed4((uint32_t) (g >> 32), byte_mask4(s >> 4));
        }
        o.d = h2f_bits(*(const uint16_t *) b) * (0.5f + (float) (a1 >> 28)) * 0.25f;
    }
    return o;
}

inline int32_t unit_isum(const Unit & w, const int8_t * x) {
    const sycl::int4 * xv = (const sycl::int4 *) x;
    const sycl::int4 x0 = xv[0], x1 = xv[1];
    // Words in value order: IQ2_XXS word i holds values 4i..; MXFP4 words k and 4 + k values 4k.. and 16 + 4k..
    int32_t s = 0;
    for (int k = 0; k < 4; ++k) s = dp4a(w.w[k], x0[k], s);
    for (int k = 0; k < 4; ++k) s = dp4a(w.w[4 + k], x1[k], s);
    return s;
}

// IQ2_XXS has one scale per 32 values, matching an int8 XMX reduction.
// As in Qwen4's k_xmm8, stage a 128-column panel with packed int8 weights.
namespace xmx = sycl::ext::oneapi::experimental::matrix;
template <uint32_t T> void expert_xmx(sycl::queue & q, ExpertGroup group, size_t rb, int cols, int rows, const int32_t * in,
             const int32_t * out, const int8_t * xq, const float * xd, float * y) {
    constexpr int XMT = 2, XT = 32 * XMT, XR = 64, XK = 128;
    static_assert(XT == ExpertGroup::tile_size);
    const int rtiles = rows / XR, ntiles = group.tiles;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int8_t, 1> sA(XT * XK, cgh);
        sycl::local_accessor<float, 1> sD(XT * 4, cgh);
        sycl::local_accessor<uint32_t, 1> sB(XK / 4 * XR, cgh);
        sycl::local_accessor<float, 1> sW(4 * XR, cgh);
        sycl::local_accessor<uint64_t, 1> g(256, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) rtiles * ntiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int index = it.get_local_id(0);
            if constexpr (T == q::IQ2_XXS) g[index] = tables::iq2xxs_grid[index];
            else g[index] = (uint8_t) tables::kvalues_fp4[index & 15] | ((uint64_t) (uint8_t) tables::kvalues_fp4[index >> 4] << 8);
            sycl::group_barrier(it.get_group());
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), t = (int) it.get_local_id(0), sgid = (int) sg.get_group_id()[0];
            const int rt = gi % rtiles, ti = gi / rtiles;
            const int row_base = rt * XR;
            int e = 0;
            while (e + 1 < group.size && group.entries[e + 1].tile <= ti) ++e;
            const auto & entry = group.entries[e];
            const auto * base = entry.base;
            const int p0 = (ti - entry.tile) * XT, cnt = sycl::min(XT, entry.count - p0);
            const int sm = sgid / 4, sn = sgid % 4;
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[XMT];
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            const int n = t % XR, stp = t / XR;
            const int r = row_base + n;
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                reinterpret_cast<int8_t *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get()));
            const int nb = cols / 32;
            for (int k0 = 0; k0 < cols; k0 += XK) {
                // activations: XT rows x XK int8 (16 bytes an item) and their block scales
                for (int i = t; i < XT * XK / 16; i += WG) {
                    const int u = i / (XK / 16), c = k0 + (i % (XK / 16)) * 16;
                    sycl::int4 v(0);
                    if (u < cnt) {
                        const int row = in ? in[entry.start + p0 + u] : entry.offset + p0 + u;
                        v = *(const sycl::int4 *) (xq + (size_t) row * cols + c);
                    }
                    *(sycl::int4 *) &sA[u * XK + (i % (XK / 16)) * 16] = v;
                }
                for (int i = t; i < XT * 4; i += WG) {
                    const int u = i / 4, kb = i % 4;
                    float d = 0.0f;
                    if (u < cnt) {
                        const int row = in ? in[entry.start + p0 + u] : entry.offset + p0 + u;
                        d = xd[(size_t) row * nb + k0 / 32 + kb];
                    }
                    sD[i] = d;
                }
                // weights: one 32-value block a work-item, its 8 words in packed rows (k / 4) of the tile
                const Unit b = unit_decode<T>(base + (size_t) r * rb, k0 / 32 + stp, &g[0]);
#pragma unroll
                for (int k = 0; k < 8; ++k) sB[(stp * 8 + k) * XR + n] = (uint32_t) b.w[k];
                sW[stp * XR + n] = b.d;
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int kb = 0; kb < XK / 32; ++kb) {
                    xmx::joint_matrix<sycl::sub_group, int8_t, xmx::use::b, 32, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + (size_t) kb * 8 * XR * 4 + sn * 64, 4 * XR);
#pragma unroll
                    for (int m = 0; m < XMT; ++m) {
                        const int tok0 = (sm * XMT + m) * 8;
                        xmx::joint_matrix<sycl::sub_group, int8_t, xmx::use::a, 8, 32, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + tok0 * XK + kb * 32, XK);
                        xmx::joint_matrix<sycl::sub_group, int32_t, xmx::use::accumulator, 8, 16> ai;
                        xmx::joint_matrix_fill(sg, ai, 0);
                        xmx::joint_matrix_mad(sg, ai, ma, mb, ai);
                        float tmp[8];
                        int j = 0;
                        sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, ai, [&](int32_t & v, size_t row, size_t col) {
                            tmp[j++] = (float) v * sD[(tok0 + (int) row) * 4 + kb] * sW[kb * XR + sn * 16 + (int) col];
                        });
                        j = 0;
                        xmx::joint_matrix_apply(sg, acc[m], [&](float & f) { f += tmp[j++]; });
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            // Write each accumulator directly to its routed token. Avoid
            // staging an extra 16 KiB tile in local memory just for scatter.
            for (int m = 0; m < XMT; ++m) {
                const int tok0 = (sm * XMT + m) * 8;
                sycl::ext::intel::experimental::matrix::joint_matrix_apply(
                    sg, acc[m], [&](float & v, size_t row, size_t col) {
                        const int u = tok0 + (int) row;
                        if (u < cnt) {
                            const int dest = out ? out[entry.start + p0 + u] : entry.offset + p0 + u;
                            y[(size_t) dest * rows + row_base + sn * 16 + col] = v;
                        }
                    });
            }
        });
    });
}

// One expert's rows for `count` routed tokens: y[out[j]] = W . x[in[j]], NT tokens a pass reusing each decoded unit.
template <uint32_t T, int LPR, int NT>
void launch_tokens(sycl::queue & q, const uint8_t * base, size_t rb, int cols, int rows, int count, const int32_t * in,
                   const int32_t * out, const int8_t * xq, const float * xd, float * y) {
    constexpr int RPS = SG / LPR, ROWS_WG = (WG / SG) * RPS;
    const int units = cols / unit_values<T>(), xb = cols / 32;
    const size_t groups = ((size_t) rows + ROWS_WG - 1) / ROWS_WG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint64_t, 1> grid(T == q::IQ2_XXS || T == q::MXFP4 ? 256 : 1, h);
        h.parallel_for(sycl::nd_range<1>(groups * ((count + NT - 1) / NT) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            uint64_t * g = &grid[0];
            if constexpr (T == q::IQ2_XXS) {
                for (int i = (int) it.get_local_id(0); i < 256; i += WG) g[i] = tables::iq2xxs_grid[i];
                sycl::group_barrier(it.get_group());
            } else if constexpr (T == q::MXFP4) {
                for (int i = (int) it.get_local_id(0); i < 256; i += WG)
                    g[i] = (uint64_t) (uint8_t) tables::kvalues_fp4[i & 0xF] | ((uint64_t) (uint8_t) tables::kvalues_fp4[i >> 4] << 8);
                sycl::group_barrier(it.get_group());
            }
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sub = lane / LPR, ll = lane % LPR;
            const int r = (int) (((it.get_group(0) % groups) * (WG / SG) + sg.get_group_id()[0]) * RPS + sub);
            const bool live = r < rows;
            const uint8_t * w = base + (size_t) (live ? r : 0) * rb;
            // Split popular experts across token tiles as well as rows, keeping the GPU busy.
            const int t0 = (int) (it.get_group(0) / groups) * NT;
            {
                float acc[NT];
                size_t xo[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[j] = 0.0f;
                    const int k = t0 + j < count ? t0 + j : t0;
                    xo[j] = (size_t) (in ? in[k] : k) * xb;
                }
                if (live) {
                    for (int u = ll; u < units; u += LPR) {
                        if constexpr (T == q::Q2_K) {
#pragma unroll
                            for (int j = 0; j < NT; ++j)
                                if (t0 + j < count) acc[j] += unit_dot<T>(w, u, xq + 32 * xo[j], xd + xo[j], g);
                        } else {
                            const Unit d = unit_decode<T>(w, u, g);
#pragma unroll
                            for (int j = 0; j < NT; ++j)
                                if (t0 + j < count)
                                    acc[j] += xd[xo[j] + u] * d.d * (float) unit_isum(d, xq + 32 * (xo[j] + u));
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    float a = acc[j];
                    for (int off = LPR / 2; off > 0; off /= 2) a += sycl::permute_group_by_xor(sg, a, off);
                    if (live && ll == 0 && t0 + j < count) y[(size_t) (out ? out[t0 + j] : t0 + j) * rows + r] = a;
                }
            }
        });
    });
}

}  // namespace

bool expert_kernel_supported(uint32_t type) { return type == q::IQ2_XXS || type == q::Q2_K || type == q::MXFP4; }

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
    } else if (type == q::Q2_K) {
        if (cols % 256) throw std::runtime_error("mistral5: Q2_K expert width");
        if (cols / 128 <= 8) launch<q::Q2_K, 4>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
        else launch<q::Q2_K, 16>(q, bases, rb, cols, rows_e, slots, xq, xd, x_slot_blocks, y, map, x_div);
    } else {
        throw std::runtime_error("mistral5: no expert kernel for format " + std::to_string(type));
    }
}

void expert_group(sycl::queue & q, uint32_t type, ExpertGroup group, size_t rb, int cols, int rows,
                  const int32_t * in, const int32_t * out, const int8_t * xq, const float * xd, float * y) {
    if (type == q::IQ2_XXS) expert_xmx<q::IQ2_XXS>(q, group, rb, cols, rows, in, out, xq, xd, y);
    else if (type == q::MXFP4) expert_xmx<q::MXFP4>(q, group, rb, cols, rows, in, out, xq, xd, y);
    else throw std::invalid_argument("unsupported grouped expert format");
}

void expert_tokens(sycl::queue & q, uint32_t type, const uint8_t * base, size_t rb, int cols, int rows, int count,
                   const int32_t * in, const int32_t * out, const int8_t * xq, const float * xd, float * y) {
    if (count <= 0) return;
    if ((type == q::IQ2_XXS || type == q::MXFP4) && count >= ExpertGroup::threshold && rows % 64 == 0 && cols % 256 == 0) {
        ExpertGroup group;
        group.append(base, 0, 0, count);
        return expert_group(q, type, group, rb, cols, rows, in, out, xq, xd, y);
    }
    constexpr int NT = 8;
    if (type == q::MXFP4) {
        if (cols / 32 <= 32) launch_tokens<q::MXFP4, 8, NT>(q, base, rb, cols, rows, count, in, out, xq, xd, y);
        else launch_tokens<q::MXFP4, 16, NT>(q, base, rb, cols, rows, count, in, out, xq, xd, y);
    } else if (type == q::IQ2_XXS) {
        if (cols % 256) throw std::runtime_error("mistral5: IQ2_XXS expert width");
        if (cols / 32 <= 32) launch_tokens<q::IQ2_XXS, 8, NT>(q, base, rb, cols, rows, count, in, out, xq, xd, y);
        else launch_tokens<q::IQ2_XXS, 16, NT>(q, base, rb, cols, rows, count, in, out, xq, xd, y);
    } else if (type == q::Q2_K) {
        if (cols % 256) throw std::runtime_error("mistral5: Q2_K expert width");
        if (cols / 128 <= 8) launch_tokens<q::Q2_K, 4, NT>(q, base, rb, cols, rows, count, in, out, xq, xd, y);
        else launch_tokens<q::Q2_K, 16, NT>(q, base, rb, cols, rows, count, in, out, xq, xd, y);
    } else {
        throw std::runtime_error("mistral5: no expert kernel for format " + std::to_string(type));
    }
}

}  // namespace ink::mistral5
