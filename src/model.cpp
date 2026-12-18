#include "model.h"

#include "device.h"
#include "quant.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ink {

namespace {

// host = true: the tensor lives in pinned host memory (USM host allocation) that the GPU reads over PCIe and
// the CPU can read directly: expert offloading. `total` counts device bytes only, `host_total` the rest.
W load_impl(sycl::queue & q, const GgufTensor * t, const std::string & name, bool required, uint64_t & total,
       std::vector<void *> & allocs, bool repack, bool host, uint64_t * host_total) {
    W w;
    if (!t) {
        if (required) throw std::runtime_error("model is missing tensor " + name);
        return w;
    }
    auto alloc = [&](size_t n) { return host ? sycl::malloc_host<uint8_t>(n, q) : sycl::malloc_device<uint8_t>(n, q); };
    uint64_t dummy = 0;
    uint64_t & tot = host ? (host_total ? *host_total : dummy) : total;
    // a pinned host destination is filled by the CPU: q.memcpy between two host buffers goes through the
    // driver's staging copies (measured: minutes for UD-Q4_K_XL's 8 GiB of offloaded experts)
    auto upload = [&](void * dst, const void * src, size_t n) {
        if (host) std::memcpy(dst, src, n);
        else q.memcpy(dst, src, n).wait();
    };
    auto * dev = alloc(t->n_bytes);
    if (!dev) throw std::runtime_error("device allocation failed for " + name);
    allocs.push_back(dev);
    tot += t->n_bytes;
    const q::BlockShape bs = q::shape(t->type);
    w.type = w.ktype = t->type;
    for (int i = 0; i < 4; ++i) w.ne[i] = t->ne[i];
    w.p = dev;
    w.row_bytes = (size_t) (t->ne[0] / bs.elems) * bs.bytes;
    const int64_t cols = t->ne[0], rows = t->n_elements() / cols;
    if (repack && t->type == q::Q8_0 && cols % 32 == 0) {
        // Q8_0R: int8 values of every row contiguous (row stride = cols bytes), then the fp16 scales
        // (row stride = cols / 32 halves). Same values as the file, lossless.
        std::vector<uint8_t> host(t->n_bytes);
        const int64_t nb = cols / 32;
        uint8_t * vals = host.data();
        uint8_t * scl = host.data() + (size_t) rows * cols;
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t * src = t->data + (size_t) r * w.row_bytes;
            for (int64_t b = 0; b < nb; ++b) {
                std::memcpy(scl + ((size_t) r * nb + b) * 2, src + b * 34, 2);
                std::memcpy(vals + (size_t) r * cols + b * 32, src + b * 34 + 2, 32);
            }
        }
        upload(dev, host.data(), t->n_bytes);
        w.ktype = q::Q8_0R;
        w.row_bytes = (size_t) cols;
        w.aux = dev + (size_t) rows * cols;
        w.aux_row_bytes = (size_t) nb * 2;
        return w;
    }
    // Repacked layouts: allocate the planes, fill them on the host, upload, point the weight at them.
    auto planes = [&](uint32_t ktype, size_t vrow, size_t arow, size_t a2row, auto && fill) {
        const size_t vb = (size_t) rows * vrow, ab = (size_t) rows * arow, a2b = (size_t) rows * a2row;
        auto * d2 = alloc(vb + ab + a2b);
        if (!d2) throw std::runtime_error("device allocation failed for " + name);
        allocs.back() = d2;
        sycl::free(dev, q);
        tot += vb + ab + a2b - t->n_bytes;
        std::vector<uint8_t> host(vb + ab + a2b);
        for (int64_t r = 0; r < rows; ++r)
            fill(t->data + (size_t) r * w.row_bytes, host.data() + (size_t) r * vrow, host.data() + vb + (size_t) r * arow,
                 host.data() + vb + ab + (size_t) r * a2row);
        upload(d2, host.data(), host.size());
        w.ktype = ktype;
        w.p = d2;
        w.row_bytes = vrow;
        w.aux = arow ? d2 + vb : nullptr;
        w.aux_row_bytes = arow;
        w.aux2 = a2row ? d2 + vb + ab : nullptr;
        w.aux2_row_bytes = a2row;
        return w;
    };
    const int64_t n256 = cols / 256, n64 = cols / 64, n32 = cols / 32;
    if (repack && t->type == q::NVFP4 && cols % 64 == 0) {
        return planes(q::NVFP4R, cols / 2, cols / 16, 0, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t *) {
            for (int64_t b = 0; b < n64; ++b) {
                std::memcpy(v + b * 32, src + b * 36 + 4, 32);
                std::memcpy(a + b * 4, src + b * 36, 4);
                // negative zero (code 8) -> zero (code 0): the same value, and the fast decode (fp4x8) relies on it
                for (int k = 0; k < 32; ++k) {
                    uint8_t & c = v[b * 32 + k];
                    if ((c & 0x0F) == 0x08) c &= 0xF0;
                    if ((c & 0xF0) == 0x80) c &= 0x0F;
                }
            }
        });
    }
    // MXFP4 -> NVFP4R, exactly: the same E2M1 codes, and every E8M0 scale 2^k with k in [-10, 7] is a UE4M3 value
    // (UE4M3 here is halved like E8M0 -> e8m0_half). Two 32-value blocks make one 64-value NVFP4 block (scale per
    // 16: each MXFP4 scale twice). Every NVFP4R kernel then serves it (decode was the generic float path: 49 GB/s).
    auto mx_ok = [&] {
        if (t->type != q::MXFP4 || cols % 64 != 0) return false;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < n32; ++b) {
                const int k = (int) t->data[(size_t) r * w.row_bytes + b * 17] - 128;
                if (k < -10 || k > 7) return false;
            }
        return true;
    };
    if (repack && mx_ok()) {
        auto ue4m3_pow2 = [](int k) -> uint8_t {  // 2^k: normal (e = k + 8, m = 0) or subnormal m * 2^-10
            return k >= -7 ? (uint8_t) ((k + 8) << 3) : (uint8_t) (1 << (k + 10));
        };
        return planes(q::NVFP4R, cols / 2, cols / 16, 0, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t *) {
            for (int64_t b = 0; b < n64; ++b) {
                for (int h = 0; h < 2; ++h) {  // MXFP4 block 2b + h = NVFP4 sub-blocks 2h, 2h + 1
                    const uint8_t * mb = src + (2 * b + h) * 17;
                    const uint8_t sc = ue4m3_pow2((int) mb[0] - 128);
                    uint8_t code[32];
                    for (int j = 0; j < 16; ++j) {
                        code[j] = mb[1 + j] & 0x0F;
                        code[j + 16] = mb[1 + j] >> 4;
                    }
                    for (int j = 0; j < 32; ++j)
                        if (code[j] == 0x08) code[j] = 0;  // negative zero -> zero (fp4x8 relies on it)
                    for (int s = 0; s < 2; ++s) {  // NVFP4 sub-block: byte j = value j | value j + 8 << 4
                        a[b * 4 + 2 * h + s] = sc;
                        for (int j = 0; j < 8; ++j)
                            v[b * 32 + (2 * h + s) * 8 + j] = (uint8_t) (code[16 * s + j] | (code[16 * s + j + 8] << 4));
                    }
                }
            }
        });
    }
    if (repack && t->type == q::Q2_0 && cols % 64 == 0) {
        return planes(q::Q2_0R, cols / 4, n64 * 2, 0, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t *) {
            for (int64_t b = 0; b < n64; ++b) {
                std::memcpy(v + b * 16, src + b * 18 + 2, 16);
                std::memcpy(a + b * 2, src + b * 18, 2);
            }
        });
    }
    if (repack && t->type == q::Q5_0 && cols % 32 == 0) {
        return planes(q::Q5_0R, n32 * 16, n32 * 4, n32 * 2, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
            for (int64_t b = 0; b < n32; ++b) {
                const uint8_t * blk = src + b * 22;
                std::memcpy(a2 + b * 2, blk, 2);       // d
                std::memcpy(a + b * 4, blk + 2, 4);    // qh
                std::memcpy(v + b * 16, blk + 6, 16);  // qs
            }
        });
    }
    if (repack && t->type == q::IQ2_S && cols % 256 == 0) {
        return planes(q::IQ2_SR, n32 * 8, n32 * 2, n256 * 2, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
            for (int64_t b = 0; b < n256; ++b) {
                const uint8_t * blk = src + b * 82;
                std::memcpy(a2 + b * 2, blk, 2);
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t c = b * 8 + ib;
                    std::memcpy(v + c * 8, blk + 2 + 4 * ib, 4);       // grid index low bytes
                    std::memcpy(v + c * 8 + 4, blk + 34 + 4 * ib, 4);  // sign bytes
                    a[c * 2 + 0] = blk[66 + ib];                       // qh
                    a[c * 2 + 1] = blk[74 + ib];                       // two 4-bit scales
                }
            }
        });
    }
    if (repack && t->type == q::IQ2_XXS && cols % 256 == 0) {
        return planes(q::IQ2_XXSR, n256 * 64, n256 * 2, 0, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t *) {
            for (int64_t b = 0; b < n256; ++b) {
                std::memcpy(v + b * 64, src + b * 66 + 2, 64);
                std::memcpy(a + b * 2, src + b * 66, 2);
            }
        });
    }
    if (repack && t->type == q::IQ2_XS && cols % 256 == 0) {
        return planes(q::IQ2_XSR, n256 * 64, n32, n256 * 2, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
            for (int64_t b = 0; b < n256; ++b) {
                std::memcpy(v + b * 64, src + b * 74 + 2, 64);
                std::memcpy(a + b * 8, src + b * 74 + 66, 8);
                std::memcpy(a2 + b * 2, src + b * 74, 2);
            }
        });
    }
    if (repack && t->type == q::IQ1_S && cols % 256 == 0) {
        return planes(q::IQ1_SR, n256 * 32, n32 * 2, n256 * 2, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
            for (int64_t b = 0; b < n256; ++b) {
                std::memcpy(v + b * 32, src + b * 50 + 2, 32);
                std::memcpy(a + b * 16, src + b * 50 + 34, 16);
                std::memcpy(a2 + b * 2, src + b * 50, 2);
            }
        });
    }
    if (repack && t->type == q::Q4_K && cols % 256 == 0) {
        return planes(q::Q4_KR, n256 * 128, n256 * 16, n256 * 4, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
            for (int64_t b = 0; b < n256; ++b) {
                const uint8_t * blk = src + b * 144;
                std::memcpy(a2 + b * 4, blk, 4);  // d, dmin
                std::memcpy(v + b * 128, blk + 16, 128);
                for (int j = 0; j < 8; ++j) {     // 6-bit (scale, min) of each 32 values, unpacked to bytes
                    uint8_t sc, m;
                    q::scale_min_k4(j, blk + 4, sc, m);
                    a[b * 16 + 2 * j] = sc;
                    a[b * 16 + 2 * j + 1] = m;
                }
            }
        });
    }
    if (repack && t->type == q::Q5_K && cols % 256 == 0) {
        return planes(q::Q5_KR, n32 * 16, n32 * 8, n256 * 4, [&](const uint8_t * src, uint8_t * v, uint8_t * a, uint8_t * a2) {
            for (int64_t b = 0; b < n256; ++b) {
                const uint8_t * blk = src + b * 176;
                std::memcpy(a2 + b * 4, blk, 4);  // d, dmin
                const uint8_t * qh_src = blk + 16;
                const uint8_t * qs_src = blk + 48;
                for (int c = 0; c < 8; ++c) {
                    const int64_t ib = b * 8 + c;
                    const int g = c / 2, hi = c & 1;
                    const uint8_t * ql = qs_src + 32 * g;
                    uint8_t sc, m;
                    q::scale_min_k4(c, blk + 4, sc, m);
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t lo = hi ? (ql[j] >> 4) : (ql[j] & 0xF);
                        const uint8_t up = hi ? (ql[16 + j] >> 4) : (ql[16 + j] & 0xF);
                        v[ib * 16 + j] = (uint8_t) (lo | (up << 4));
                    }
                    uint32_t qh_bits = 0;
                    const uint8_t mask = (uint8_t) (1u << c);
                    for (int l = 0; l < 32; ++l)
                        if (qh_src[l] & mask) qh_bits |= (1u << l);
                    std::memcpy(a + ib * 8, &qh_bits, 4);
                    a[ib * 8 + 4] = sc;
                    a[ib * 8 + 5] = m;
                    a[ib * 8 + 6] = 0;
                    a[ib * 8 + 7] = 0;
                }
            }
        });
    }
    if (repack && t->type == q::Q6_K && cols % 256 == 0) {
        // Q6_KR: the 6-bit values unpacked to int8 (q - 32), the int8 sub-block scales, the fp16 block scales.
        // Lossless: value = d * scale * q exactly as the file decodes. 8 + 0.5 + 0.06 bits per value.
        const int64_t nb = cols / 256;
        const size_t vbytes = (size_t) rows * cols, sbytes = (size_t) rows * cols / 16, dbytes = (size_t) rows * nb * 2;
        auto * dev2 = alloc(vbytes + sbytes + dbytes);
        if (!dev2) throw std::runtime_error("device allocation failed for " + name);
        allocs.back() = dev2;
        sycl::free(dev, q);
        tot += vbytes + sbytes + dbytes - t->n_bytes;
        std::vector<uint8_t> host(vbytes + sbytes + dbytes);
        int8_t * vals = (int8_t *) host.data();
        int8_t * scl = (int8_t *) (host.data() + vbytes);
        uint8_t * dd = host.data() + vbytes + sbytes;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t * blk = t->data + (size_t) r * w.row_bytes + b * 210;
                const uint8_t * ql0 = blk, * qh0 = blk + 128;
                const int8_t * sc0 = (const int8_t *) (blk + 192);
                std::memcpy(dd + ((size_t) r * nb + b) * 2, blk + 208, 2);
                int8_t * y = vals + (size_t) r * cols + b * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t * ql = ql0 + 64 * n, * qh = qh0 + 32 * n;
                    for (int l = 0; l < 32; ++l) {
                        y[128 * n + l + 0] = (int8_t) (((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        y[128 * n + l + 32] = (int8_t) (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        y[128 * n + l + 64] = (int8_t) (((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                        y[128 * n + l + 96] = (int8_t) (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
                }
                // sub-block j (16 values) uses scales[j]: the reference indexes sc[is + 0/2/4/6] with is = l/16
                // over each half, i.e. scale index = (value index within the block) / 16
                for (int j = 0; j < 16; ++j) scl[(size_t) r * (cols / 16) + b * 16 + j] = sc0[j];
            }
        }
        upload(dev2, host.data(), host.size());
        w.ktype = q::Q6_KR;
        w.p = dev2;
        w.row_bytes = (size_t) cols;
        w.aux = dev2 + vbytes;
        w.aux_row_bytes = (size_t) cols / 16;
        w.aux2 = dev2 + vbytes + sbytes;
        w.aux2_row_bytes = (size_t) nb * 2;
        return w;
    }
    if (host) std::memcpy(dev, t->data, t->n_bytes);
    else q.memcpy(dev, t->data, t->n_bytes);
    return w;
}

// file pages already copied, dropped about every GiB (device uploads read the mapping asynchronously, so each
// batch waits for the queue once; per tensor that made start-up 2.5x slower)
std::vector<std::pair<const uint8_t *, size_t>> g_release;
size_t g_release_bytes = 0;
bool g_release_on = false;  // only with offloading: otherwise a cached file makes restarts ~2.5x faster
void release_now(sycl::queue & q, const GgufFile & f) {
    if (g_release.empty()) return;
    q.wait();
    for (auto & [p, n] : g_release) f.release(p, n);
    g_release.clear();
    g_release_bytes = 0;
}
void release_later(sycl::queue & q, const GgufFile & f, const uint8_t * p, size_t n) {
    if (!g_release_on) return;
    g_release.emplace_back(p, n);
    if ((g_release_bytes += n) >= (1ull << 30)) release_now(q, f);
}

// shard: load this shard's slice of the tensor (full: the unsliced hyperparameters)
W load(sycl::queue & q, const GgufFile & f, const std::string & name, bool required, uint64_t & total,
       std::vector<void *> & allocs, bool repack, bool host = false, uint64_t * host_total = nullptr,
       const Hparams * full = nullptr, Shard shard = {}) {
    const GgufTensor * t = f.tensor(name);
    std::vector<uint8_t> buf;
    GgufTensor part;
    const GgufTensor * src = t;
    if (t && shard.on() && full) {
        part = shard_tensor(*t, *full, shard, buf);
        src = &part;
    }
    W w = load_impl(q, src, name, required, total, allocs, repack, host, host_total);
    if (!buf.empty()) q.wait();  // the upload reads buf
    if (t) release_later(q, f, t->data, t->n_bytes);
    return w;
}

Schedule make_schedule_impl(const Hparams & h) {
    Schedule s;
    int next = 0;
    std::vector<int> blocks;
    auto visit = [&](int slot, int ip, int pass) {
        Visit v;
        v.slot = slot;
        v.ip = ip;
        v.pass = pass;
        v.blocks = blocks;
        if (ip % h.block == 0) {
            v.push = next++;
            blocks.push_back(v.push);
        }
        return v;
    };
    for (int il = 0; il < h.loop_start; ++il) s.visits.push_back(visit(il, il, 0));
    s.prelude_end = (int) s.visits.size();
    const std::vector<int> prelude_blocks = blocks;
    for (int pass = 0; pass < h.n_pass; ++pass) {
        std::vector<int> bank;
        int restart = -1;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            restart = next++;
            bank.push_back(restart);
            blocks = prelude_blocks;
        }
        for (int ip = h.loop_start; ip < h.loop_end; ++ip) {
            const int slot = pass == 0 ? ip : h.n_layer + (pass - 1) * h.n_core() + (ip - h.loop_start);
            Visit v = visit(slot, ip, pass);
            v.bank = bank;
            if (ip == h.loop_start) v.restart = restart;
            s.visits.push_back(v);
        }
    }
    for (int il = h.loop_end; il < h.n_layer; ++il) s.visits.push_back(visit(il, il, 0));
    s.out_blocks = blocks;
    s.n_vectors = next;
    return s;
}


// How a shard slices one tensor: a list of row ranges per matrix (ne[1] rows, for every ne[2] x ne[3] matrix), or
// one range of input columns (ne[0]) in every row. kind NONE: replicated.
struct SlicePlan {
    enum Kind { NONE, ROWS, COLS } kind = NONE;
    std::vector<std::pair<int64_t, int64_t>> rows;  // (first, count)
    int64_t c0 = 0, nc = 0;
};

SlicePlan slice_plan(const GgufTensor & t, const Hparams & h, Shard s) {
    SlicePlan p;
    if (!s.on() || t.name.rfind("blk.", 0) != 0) return p;
    const size_t dot = t.name.find('.', 4);
    const std::string b = t.name.substr(dot + 1);
    auto part = [&](int n, const char * what) {
        if (n % s.count) throw std::runtime_error(std::string("tensor parallel: ") + what + " does not split " + std::to_string(s.count) + " ways");
        return n / s.count;
    };
    const int qh = part(h.n_head, "the query heads"), kh = part(h.n_head_kv, "the KV heads");
    if (s.ff_n <= 0) part(h.n_ff, "the expert width");
    const int f0 = s.ff_first(h.n_ff), fh = s.ff_count(h.n_ff);  // this shard's expert width (even, or ff0 / ff_n)
    if (f0 < 0 || fh <= 0 || f0 + fh > h.n_ff) throw std::runtime_error("tensor parallel: bad expert split");
    const int HDim = h.head_dim;
    auto rows = [&](int64_t per) {
        p.kind = SlicePlan::ROWS;
        p.rows = {{s.index * per, per}};
    };
    if (b == "attn_q.weight" || b == "attn_gate.weight") rows((int64_t) qh * HDim);
    else if (b == "attn_q_clip.weight" || b == "attn_rel_clip.weight" || b == "attn_sink_proj.weight") rows(qh);
    else if (b == "attn_rel.weight") rows((int64_t) qh * h.n_rel);
    else if (b == "attn_k.weight" || b == "attn_v.weight" || b == "attn_k_conv.weight" || b == "attn_v_conv.weight") rows((int64_t) kh * HDim);
    else if (b == "attn_k_conv_proj.weight" || b == "attn_v_conv_proj.weight") rows((int64_t) kh * h.n_conv);
    else if (b == "ffn_gate_up_exps.weight") {
        p.kind = SlicePlan::ROWS;
        p.rows = {{(int64_t) f0, fh}, {(int64_t) h.n_ff + f0, fh}};  // gate rows, then up rows
    } else if (b == "attn_output.weight") {
        p.kind = SlicePlan::COLS;
        p.c0 = (int64_t) s.index * qh * HDim;
        p.nc = (int64_t) qh * HDim;
    } else if (b == "ffn_down_exps.weight") {
        p.kind = SlicePlan::COLS;
        p.c0 = f0;
        p.nc = fh;
    }
    const bool expert = b == "ffn_gate_up_exps.weight" || b == "ffn_down_exps.weight";  // full size: 2 n_ff rows / n_ff columns
    if (p.kind == SlicePlan::ROWS) {
        int64_t n = 0;
        for (auto & r : p.rows) n += r.second;
        if (expert ? t.ne[1] != 2 * (int64_t) h.n_ff : n * s.count != t.ne[1]) throw std::runtime_error("tensor parallel: unexpected shape of " + t.name);
    }
    if (p.kind == SlicePlan::COLS) {
        const TypeInfo * ti = type_info(t.type);
        if (!ti) throw std::runtime_error("tensor parallel: unknown format of " + t.name);
        if (expert ? t.ne[0] != h.n_ff : p.nc * s.count != t.ne[0]) throw std::runtime_error("tensor parallel: unexpected shape of " + t.name);
        if (p.c0 % ti->block_elems || p.nc % ti->block_elems)
            throw std::runtime_error("tensor parallel: " + t.name + " (" + ti->name + ", blocks of " + std::to_string(ti->block_elems) +
                                     ") cannot be split at column " + std::to_string(p.nc));
    }
    return p;
}

uint64_t row_bytes_of(const GgufTensor & t) {
    const TypeInfo * ti = type_info(t.type);
    if (!ti) throw std::runtime_error("unknown format of " + t.name);
    return (uint64_t) (t.ne[0] / ti->block_elems) * ti->block_bytes;
}

// bytes of a shard's slice
uint64_t shard_bytes(const GgufTensor & t, const Hparams & h, Shard s) {
    const SlicePlan p = slice_plan(t, h, s);
    if (p.kind == SlicePlan::NONE) return t.n_bytes;
    const int64_t nmat = t.ne[2] * t.ne[3];
    if (p.kind == SlicePlan::ROWS) {
        int64_t nr = 0;
        for (auto & r : p.rows) nr += r.second;
        return (uint64_t) (nmat * nr) * row_bytes_of(t);
    }
    const TypeInfo * ti = type_info(t.type);
    return (uint64_t) (t.ne[1] * nmat) * (uint64_t) (p.nc / ti->block_elems) * ti->block_bytes;
}
}  // namespace

W load_weight(sycl::queue & q, const GgufTensor * t, const std::string & name, uint64_t & total,
              std::vector<void *> & allocs, bool repack, bool host) {
    return load_impl(q, t, name, true, total, allocs, repack, host, nullptr);
}

Schedule make_schedule(const Hparams & h) { return make_schedule_impl(h); }

GgufTensor shard_tensor(const GgufTensor & t, const Hparams & h, Shard s, std::vector<uint8_t> & buf) {
    buf.clear();
    const SlicePlan p = slice_plan(t, h, s);
    if (p.kind == SlicePlan::NONE) return t;
    const uint64_t rb = row_bytes_of(t);
    const int64_t nmat = t.ne[2] * t.ne[3];
    GgufTensor o = t;
    if (p.kind == SlicePlan::ROWS) {
        int64_t nr = 0;
        for (auto & r : p.rows) nr += r.second;
        buf.resize((size_t) (nmat * nr) * rb);
        uint8_t * d = buf.data();
        for (int64_t m = 0; m < nmat; ++m)
            for (auto & [r0, cnt] : p.rows) {
                std::memcpy(d, t.data + (size_t) (m * t.ne[1] + r0) * rb, (size_t) cnt * rb);
                d += (size_t) cnt * rb;
            }
        o.ne[1] = nr;
    } else {
        const TypeInfo * ti = type_info(t.type);
        const size_t off = (size_t) (p.c0 / ti->block_elems) * ti->block_bytes, ob = (size_t) (p.nc / ti->block_elems) * ti->block_bytes;
        const int64_t R = t.ne[1] * nmat;
        buf.resize((size_t) R * ob);
        for (int64_t r = 0; r < R; ++r) std::memcpy(buf.data() + (size_t) r * ob, t.data + (size_t) r * rb + off, ob);
        o.ne[0] = p.nc;
    }
    o.n_bytes = buf.size();
    o.data = buf.data();
    return o;
}

// The one safety margin every VRAM plan and load check keeps free: the runtime's own allocations after start-up (check
// graphs, library workspaces: ~200 MB measured on a B580) and the desktop's swings (~+-80 MB between runs). 384 MB; was
// 512 for the engine and again 512 for the drafter on top (B580, 96k: a server run's lowest free VRAM was 453 MB).
// INK_MARGIN_MB overrides it.
uint64_t shard_weight_bytes(const GgufFile & f, const Hparams & full, Shard s) {
    uint64_t b = 0;
    for (const auto & t : f.tensors()) {
        if (s.index > 0 && t.name == "output.weight") continue;  // the LM head lives on shard 0
        b += s.on() ? shard_bytes(t, full, s) : t.n_bytes;
    }
    return b;
}

int expert_split_unit(const GgufFile & f, const Hparams & full) {
    (void) full;
    int u = 64;  // the expert kernels: a shard's width / 4 (fused gate-up rows) in whole work-groups of 16 rows
    for (const auto & t : f.tensors()) {
        if (t.name.rfind("blk.", 0) != 0 || t.name.find("ffn_down_exps.weight") == std::string::npos) continue;
        const TypeInfo * ti = type_info(t.type);
        if (!ti) throw std::runtime_error("unknown format of " + t.name);
        u = std::lcm(u, (int) ti->block_elems);
    }
    return u;
}

uint64_t vram_margin_bytes() {
    static const uint64_t m = (uint64_t) (getenv("INK_MARGIN_MB") ? std::max(0, atoi(getenv("INK_MARGIN_MB"))) : 384) << 20;
    return m;
}

void Model::check_fits(sycl::queue & q, uint64_t need, const std::string & what) {
    const DeviceInfo d = describe(q.get_device());
    // INK_RESERVE_MB: more to leave free (the server sets it while the engine sizes itself, for the drafter it loads next)
    const char * rv = getenv("INK_RESERVE_MB");
    const uint64_t margin = vram_margin_bytes() + ((rv ? (uint64_t) std::max(0, atoi(rv)) : 0) << 20);
    if (d.free_bytes && need + margin > d.free_bytes) {
        throw std::runtime_error("not enough free VRAM for " + what + ": need " + std::to_string(need >> 20) +
                                 " MiB + " + std::to_string(margin >> 20) + " MiB margin, the card has " +
                                 std::to_string(d.free_bytes >> 20) + " MiB free (is another model loaded?)");
    }
}

Hparams read_hparams(const GgufFile & f) {
    Hparams hp;
    const std::string a = f.get("general.architecture").s + ".";
    auto gi = [&](const std::string & k) { return (int) f.get(a + k).as_int(); };
    auto gf = [&](const std::string & k) { return (float) f.get(a + k).as_float(); };
    auto first = [&](const std::string & k) {
        const GgufValue & v = f.get(a + k);
        return (int) (v.kind == GgufValue::ARRAY ? v.arr.at(0).as_int() : v.as_int());
    };
    hp.n_embd = gi("embedding_length");
    hp.n_layer = gi("block_count");
    hp.n_head = first("attention.head_count");
    hp.n_head_kv = first("attention.head_count_kv");
    hp.head_dim = gi("attention.key_length");
    hp.loop_start = gi("loop.start");
    hp.loop_end = gi("loop.end");
    hp.n_pass = gi("loop.count");
    hp.n_expert = gi("expert_count");
    hp.n_used = gi("expert_used_count");
    hp.n_ff = gi("expert_feed_forward_length");
    hp.n_conv = gi("shortconv.l_cache");
    hp.n_rel = gi("attention.relative_length");
    hp.n_swa = gi("attention.sliding_window");
    hp.block = gi("attn_res.block_size");
    hp.n_vocab = gi("vocab_size_unpadded");
    hp.eps = gf("attention.layer_norm_rms_epsilon");
    hp.qk_clip = gf("attention.qk_clip");
    hp.rel_clip = gf("attention.relative_clip");
    hp.log_floor = gf("attention.log_scale_floor");
    hp.log_alpha = gf("attention.log_scale_alpha");
    hp.situ_beta = gf("activation.situ_beta");
    hp.situ_lb = gf("activation.situ_linear_beta");
    hp.w_scale = f.find(a + "expert_weights_scale") ? gf("expert_weights_scale") : 1.0f;
    hp.softcap = f.find(a + "final_logit_softcapping") ? gf("final_logit_softcapping") : 0.0f;
    for (const auto & v : f.get(a + "attention.sliding_window_pattern").arr) hp.is_swa.push_back(v.b);
    if (hp.n_conv != 4) throw std::runtime_error("engine assumes 4 convolution taps");
    if (hp.head_dim != 128) throw std::runtime_error("engine assumes head dim 128");
    return hp;
}

Model::Model(sycl::queue & q, const GgufFile & f, bool repack, Shard sh) : shard(sh), q_(q) {
    hp = read_hparams(f);
    full = hp;
    if (shard.on()) {
        if (shard.index < 0 || shard.index >= shard.count) throw std::runtime_error("tensor parallel: bad shard index");
        if (hp.n_head % shard.count || hp.n_head_kv % shard.count || (shard.ff_n <= 0 && hp.n_ff % shard.count))
            throw std::runtime_error("tensor parallel: the model does not split " + std::to_string(shard.count) + " ways");
        hp.n_head /= shard.count;
        hp.n_head_kv /= shard.count;
        hp.n_ff = shard.ff_count(hp.n_ff);
        if (getenv("INK_OFFLOAD") && std::string(getenv("INK_OFFLOAD")) != "none" && *getenv("INK_OFFLOAD"))
            throw std::runtime_error("tensor parallel: expert offloading is not supported");
    }

    // Expert offloading (INK_OFFLOAD): the routed experts of chosen layers stay in pinned system RAM. "once" =
    // the layers outside the loop core, which run once per token (the core's run n_pass times): half the expert
    // bytes for a quarter of the per-token expert reads. Or a list of layers, e.g. "0-5,18-23".
    std::vector<bool> off(hp.n_layer, false);
    if (const char * e = getenv("INK_OFFLOAD")) {
        const std::string spec = e;
        if (spec == "once") {
            for (int i = 0; i < hp.n_layer; ++i) off[i] = i < hp.loop_start || i >= hp.loop_end;
        } else if (!spec.empty() && spec != "none") {
            size_t i = 0;
            while (i < spec.size()) {
                size_t j = spec.find(',', i);
                if (j == std::string::npos) j = spec.size();
                const std::string part = spec.substr(i, j - i);
                const size_t dash = part.find('-');
                const int lo = std::stoi(part.substr(0, dash)), hi = dash == std::string::npos ? lo : std::stoi(part.substr(dash + 1));
                for (int l = lo; l <= hi && l < hp.n_layer; ++l) off[l] = true;
                i = j + 1;
            }
        }
    }
    offloaded = off;
    auto is_off = [&](const std::string & n) {
        if (n.rfind("blk.", 0) != 0 || n.find("_exps.weight") == std::string::npos) return false;
        return (bool) off[std::stoi(n.substr(4))];
    };
    uint64_t weights = 0, host_need = 0;
    for (const auto & t : f.tensors()) {
        if (shard.index > 0 && t.name == "output.weight") continue;  // the LM head lives on shard 0
        (is_off(t.name) ? host_need : weights) += shard.on() ? shard_bytes(t, full, shard) : t.n_bytes;
    }
    check_fits(q_, weights, "the weights");
    if (host_need) {
        // pinned memory cannot be swapped: refuse rather than push the machine into swap (keep 4 GiB spare)
        uint64_t avail = 0;
        if (FILE * mi = fopen("/proc/meminfo", "r")) {
            char key[64];
            unsigned long long kb;
            while (fscanf(mi, "%63s %llu kB", key, &kb) == 2)
                if (std::string(key) == "MemAvailable:") avail = kb << 10;
            fclose(mi);
        }
        if (avail && host_need + (4ull << 30) > avail)
            throw std::runtime_error("not enough free system RAM for the offloaded experts: need " + std::to_string(host_need >> 20) +
                                     " MiB + 4096 MiB spare, " + std::to_string(avail >> 20) + " MiB available");
    }

    g_release_on = host_need > 0 || q_.get_device().get_info<sycl::info::device::host_unified_memory>();
    auto L = [&](const std::string & n, bool req = true) {
        return load(q_, f, n, req, weight_bytes, allocs_, repack, is_off(n), &host_bytes, &full, shard);
    };
    // the embedding is read one row at a time by its file format (decode32), never by a matrix kernel: keep the
    // file layout (repacking a Q8_0 embedding, as in UD-Q4_K_XL, made every embedding row garbage)
    tok_embd = load(q_, f, "token_embd.weight", true, weight_bytes, allocs_, false);
    tok_norm = L("token_embd_norm.weight");
    if (shard.index == 0) {
        output = L("output.weight");
    } else if (const GgufTensor * t = f.tensor("output.weight")) {  // shape only: no LM head on this shard
        for (int i = 0; i < 4; ++i) output.ne[i] = t->ne[i];
        output.type = output.ktype = t->type;
    }
    output_norm = L("output_norm.weight");
    output_res_query = L("output_res_query.weight");
    layers.resize(hp.n_layer);
    for (int i = 0; i < hp.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        LayerW & l = layers[i];
        const bool swa = hp.is_swa[i];
        l.attn_norm = L(p + "attn_norm.weight", swa);
        l.q_inp_norm = L(p + "attn_q_inp_norm.weight", !swa);
        l.k_inp_norm = L(p + "attn_k_inp_norm.weight", !swa);
        l.v_inp_norm = L(p + "attn_v_inp_norm.weight", !swa);
        l.k_conv_proj = L(p + "attn_k_conv_proj.weight", !swa);
        l.v_conv_proj = L(p + "attn_v_conv_proj.weight", !swa);
        l.wq = L(p + "attn_q.weight");
        l.wk = L(p + "attn_k.weight");
        l.wv = L(p + "attn_v.weight");
        l.wo = L(p + "attn_output.weight");
        l.gate = L(p + "attn_gate.weight");
        l.q_clip = L(p + "attn_q_clip.weight");
        l.sink_proj = L(p + "attn_sink_proj.weight");
        l.rel = L(p + "attn_rel.weight");
        l.rel_bias = L(p + "attn_rel_bias.weight");
        l.rel_clip = L(p + "attn_rel_clip.weight");
        l.k_conv = L(p + "attn_k_conv.weight");
        l.v_conv = L(p + "attn_v_conv.weight");
        l.post_conv = L(p + "attn_post_conv.weight");
        l.ffn_post_conv = L(p + "ffn_post_conv.weight");
        l.attn_res_query = L(p + "attn_res_query.weight", i > 0);
        l.ffn_res_query = L(p + "ffn_res_query.weight");
        l.ffn_norm = L(p + "ffn_norm.weight");
        l.gate_inp = L(p + "ffn_gate_inp.weight");
        l.probs_b = L(p + "exp_probs_b.bias", false);
        l.gate_up = L(p + "ffn_gate_up_exps.weight");
        l.gate_up_s = L(p + "ffn_gate_up_exps.scale", false);
        l.down = L(p + "ffn_down_exps.weight");
        l.down_s = L(p + "ffn_down_exps.scale", false);
    }
    const char * ctrl[4] = {"q", "k", "v", "ffn"};
    loops.resize(hp.n_core());
    for (int i = hp.loop_start; i < hp.loop_end; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".loop_";
        LoopW & lw = loops[i - hp.loop_start];
        lw.msg_query = L(p + "msg_query.weight");
        for (int c = 0; c < 4; ++c) {
            lw.down[c] = L(p + ctrl[c] + "_ctrl_down.weight");
            lw.gain[c] = L(p + ctrl[c] + "_ctrl_gain.weight");
            lw.forget[c] = L(p + ctrl[c] + "_ctrl_forget.weight");
        }
    }
    schedule = make_schedule(hp);
    release_now(q_, f);  // the last batch of copied file pages
    q_.wait();
}

Model::~Model() {
    q_.wait();
    for (void * p : allocs_) sycl::free(p, q_);
}

}  // namespace ink
