#include "mistral5.h"

#include "device.h"
#include "gguf_file.h"
#include "mistral5_selection.h"
#include "mistral5_budget.h"
#include "mistral5_cpu.h"
#include "mistral5_experts.h"
#include "mistral5_dense.h"
#include "mistral5_kernels.h"
#include "quant.h"
#include "quant_tables.h"
#include "weight_ops.h"

#ifdef INK_MKL
#include <oneapi/mkl.hpp>
#include "compat_win.h"  // _WIN32 shims (CPU-feature detection macro over __cpuid, POSIX pieces);
                         // AFTER the sycl-pulling headers (mistral5.h -> sycl.hpp) -- windows.h
                         // macros collide with sycl's usm.hpp. Linux: no-op (header self-guards).
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>

namespace ink::mistral5 {

namespace {

constexpr int streams = 3;
constexpr int head_tile = 32;
constexpr int max_copy = 512;
constexpr int sample_check_limit = 512;
constexpr int fast_check = 8;  // seed and up to seven proposals (MTP or copied from the context)
constexpr int steps = 3;
constexpr int conv_width = 4;
constexpr int key_width = 128;
constexpr int value_width = 64;
constexpr int wg = 128;
// Hyper-connection reads and writes: one work-group per token row. A full-width group shortens the chain of dependent
// loads that bounds these small kernels (B580 decode: 23 us a launch with 128 lanes, 5 us with 1024).
constexpr int conn_wg = 1024;
constexpr size_t mib = size_t{1} << 20;

struct Weight {
    const uint8_t * data = nullptr;
    uint32_t type = 0;
    int cols = 0, rows = 0;
    size_t stride = 0;
    const uint8_t * aux = nullptr;  // Q8_0R (repacked Q8_0): the f16 scale plane; data holds the int8 rows
    const float * floats() const { return reinterpret_cast<const float *>(data); }
};

struct Connection {
    Weight read, write, mix;
};

struct Layer {
    const uint16_t * router_tiles = nullptr;
    Connection attn, ffn;
    Weight attn_norm, wq, wk, wv, wo;
    Weight gate, alpha, beta, decay, dt, conv, state_norm;
    Weight idx_q, idx_k, idx_q_norm, idx_q_bias, idx_k_norm, idx_k_bias, idx_proj;
    Weight ffn_norm, up, down, moe_read, router, bias, pre_exp_norm, project_in, project_out, routed_norm;
    Weight mtp_proj, mtp_enorm, mtp_hnorm, mtp_final;
    ExpertTensor expert_up, expert_down;
    ExpertTensor cold_up, cold_down;  // hybrid: the cold experts' tensors in ARCANGEL_MISTRAL5_COLD
    std::unique_ptr<ExpertCache> experts;
    bool recurrent = false;
    int ordinal = -1;  // among the recurrent trunk layers
    int mlp = 0, expert_hidden = 0, used = 0;
    float * history = nullptr, * state = nullptr;
    float * histories = nullptr, * states = nullptr;  // the ring they move through (state_slots)
    sycl::half * keys = nullptr, * values = nullptr, * index_keys = nullptr;
    int8_t * keys8 = nullptr, * values8 = nullptr, * index_keys8 = nullptr;
    float * key_scales = nullptr, * value_scales = nullptr, * index_scales = nullptr;
    std::vector<int32_t> last_experts;
    std::vector<int32_t> predicted;  // ARCANGEL_MISTRAL5_PREDICT: routes guessed from an earlier residual
};

// The engine's weights and buffers. The driver backs every allocation with whole 2 MiB pages, which costs hundreds of
// small ones a tenth of the card: they share blocks instead.
struct Allocations {
    static constexpr size_t page = size_t{2} << 20, block = 16 * page, grain = 4096;
    struct Block { uint8_t * at; size_t left; };
    sycl::queue & queue;
    std::vector<void *> allocs;
    std::vector<Block> blocks;
    explicit Allocations(sycl::queue & q) : queue(q) {}
    ~Allocations() {
        queue.wait();
        for (auto p : allocs) sycl::free(p, queue);
    }
    template <typename T> T * device(size_t count) {
        const size_t bytes = (std::max(count * sizeof(T), size_t{1}) + grain - 1) / grain * grain;
        auto b = std::find_if(blocks.begin(), blocks.end(), [&](const Block & x) { return x.left >= bytes; });
        if (b == blocks.end()) {
            const size_t size = bytes > block / 2 ? (bytes + page - 1) / page * page : block;
            auto * p = sycl::aligned_alloc_device<uint8_t>(page, size, queue);
            if (!p) throw std::runtime_error("mistral5: not enough GPU memory");
            allocs.push_back(p);
            b = blocks.insert(blocks.end(), {p, size});
        }
        auto * p = b->at;
        b->at += bytes, b->left -= bytes;
        return reinterpret_cast<T *>(p);
    }
    // Pinned host memory the GPU reads directly (zero-copy), e.g. the embedding table.
    template <typename T> T * host(size_t count) {
        auto p = sycl::malloc_host<T>(count, queue);
        if (!p) throw std::runtime_error("mistral5: cannot pin host memory");
        allocs.push_back(p);
        return p;
    }
};

// A fixed-size pinned host array: copies to and from it are asynchronous (to pageable memory they block the host
// until the queue reaches them).
template <typename T> struct Pinned {
    T * p = nullptr;
    size_t n = 0;
    void allocate(Allocations & memory, size_t count) {
        p = memory.host<T>(count);
        n = count;
    }
    T * data() const { return p; }
    size_t size() const { return n; }
    T & operator[](size_t i) const { return p[i]; }
    T * begin() const { return p; }
    T * end() const { return p + n; }
};

// Q8_0 blocks (f16 scale, 32 int8) -> Q8_0R planes: the int8 values row after row, then the scales.
void repack_q8r(sycl::queue & q, const uint8_t * src, uint8_t * values, uint8_t * scales, size_t blocks) {
    q.parallel_for(sycl::range<1>(blocks), [=](sycl::id<1> id) {
        const uint8_t * b = src + id[0] * 34;
        scales[2 * id[0]] = b[0];
        scales[2 * id[0] + 1] = b[1];
        for (int j = 0; j < 32; ++j) values[32 * id[0] + j] = b[2 + j];
    });
}

// Q8_0 -> IQ4_NL, one 32-value block per work-item (both formats use 32-value blocks). Mirrors llama.cpp's
// quantize_row_iq4_nl_impl without an importance matrix: weights x^2, 7 scale trials on each side.
void requantize_q8_iq4nl(sycl::queue & q, const uint8_t * src, uint8_t * dst, size_t blocks) {
    q.parallel_for(sycl::range<1>(blocks), [=](sycl::id<1> id) {
        constexpr int8_t values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const uint8_t * b = src + id[0] * 34;
        uint8_t * out = dst + id[0] * 18;
        const float d8 = (float) sycl::bit_cast<sycl::half>((uint16_t) (b[0] | (b[1] << 8)));
        float x[32], w[32];
        float amax = 0, max = 0;
        for (int j = 0; j < 32; ++j) {
            x[j] = d8 * (int8_t) b[2 + j];
            w[j] = x[j] * x[j];
            if (sycl::fabs(x[j]) > amax) { amax = sycl::fabs(x[j]); max = x[j]; }
        }
        auto nearest = [&](float v) {
            int best = 0;
            float err = sycl::fabs(v - values[0]);
            for (int k = 1; k < 16; ++k) {
                const float e = sycl::fabs(v - values[k]);
                if (e < err) { err = e; best = k; }
            }
            return best;
        };
        uint8_t L[32];
        float scale = 0;
        if (amax > 0) {
            float best_score = -1;
            for (int itry = -7; itry <= 7; ++itry) {
                const float inv = (itry + values[0]) / max;
                float sumqx = 0, sumq2 = 0;
                uint8_t trial[32];
                for (int j = 0; j < 32; ++j) {
                    trial[j] = (uint8_t) nearest(inv * x[j]);
                    const float v = values[trial[j]];
                    sumqx += w[j] * v * x[j];
                    sumq2 += w[j] * v * v;
                }
                if (sumq2 > 0 && sumqx * sumqx > best_score * sumq2) {
                    best_score = sumqx * sumqx / sumq2;
                    scale = sumqx / sumq2;
                    for (int j = 0; j < 32; ++j) L[j] = trial[j];
                }
            }
        }
        if (scale == 0) for (int j = 0; j < 32; ++j) L[j] = 8;
        const uint16_t bits = sycl::bit_cast<uint16_t>((sycl::half) scale);
        out[0] = (uint8_t) bits;
        out[1] = (uint8_t) (bits >> 8);
        for (int j = 0; j < 16; ++j) out[2 + j] = (uint8_t) (L[j] | (L[j + 16] << 4));
    });
}

// Q8_0 -> IQ4_XS, straight into the IQ4_XSR planes (qwen4's repacked layout: 16 nibble bytes a 32-value block, row
// after row, then d / scales_h / scales_l[4] per 256-value superblock), one superblock per work-item. Mirrors
// llama.cpp's quantize_row_iq4_xs_impl without an importance matrix (weights x^2, 7 scale trials on each side).
void requantize_q8_iq4xsr(sycl::queue & q, const uint8_t * src, uint8_t * nibbles, uint8_t * meta, int rows, int cols) {
    const int nsb = cols / 256, nb = cols / 32;
    q.parallel_for(sycl::range<1>((size_t) rows * nsb), [=](sycl::id<1> id) {
        constexpr int8_t values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const int r = (int) (id[0] / nsb), sb = (int) (id[0] % nsb);
        auto nearest = [&](float v) {
            int best = 0;
            float err = sycl::fabs(v - values[0]);
            for (int k = 1; k < 16; ++k) {
                const float e = sycl::fabs(v - values[k]);
                if (e < err) { err = e; best = k; }
            }
            return best;
        };
        auto load = [&](int c, float * x) {
            const uint8_t * b = src + ((size_t) r * nb + sb * 8 + c) * 34;
            const float d8 = (float) sycl::bit_cast<sycl::half>((uint16_t) (b[0] | (b[1] << 8)));
            for (int j = 0; j < 32; ++j) x[j] = d8 * (int8_t) b[2 + j];
        };
        float scales[8];
        float max_scale = 0, amax_scale = 0;
        for (int c = 0; c < 8; ++c) {
            float x[32], amax = 0, max = 0;
            load(c, x);
            for (int j = 0; j < 32; ++j)
                if (sycl::fabs(x[j]) > amax) { amax = sycl::fabs(x[j]); max = x[j]; }
            float scale = 0;
            if (amax > 0) {
                float best_score = -1;
                for (int itry = -7; itry <= 7; ++itry) {
                    const float inv = (itry + values[0]) / max;
                    float sumqx = 0, sumq2 = 0;
                    for (int j = 0; j < 32; ++j) {
                        const float v = values[nearest(inv * x[j])], w = x[j] * x[j];
                        sumqx += w * v * x[j];
                        sumq2 += w * v * v;
                    }
                    if (sumq2 > 0 && sumqx * sumqx > best_score * sumq2) {
                        best_score = sumqx * sumqx / sumq2;
                        scale = sumqx / sumq2;
                    }
                }
            }
            scales[c] = scale;
            if (sycl::fabs(scale) > amax_scale) { amax_scale = sycl::fabs(scale); max_scale = scale; }
        }
        const float d = -max_scale / 32, inv_d = d != 0 ? 1.0f / d : 0.0f;
        uint16_t scales_h = 0;
        uint8_t scales_l[4] = {0, 0, 0, 0};
        for (int c = 0; c < 8; ++c) {
            float x[32];
            load(c, x);
            int l = (int) sycl::round(inv_d * scales[c]);
            l = sycl::max(-32, sycl::min(31, l));
            const float dl = d * l, idl = dl != 0 ? 1.0f / dl : 0.0f;
            uint8_t * out = nibbles + ((size_t) r * nb + sb * 8 + c) * 16;
            for (int j = 0; j < 16; ++j) out[j] = (uint8_t) (nearest(idl * x[j]) | (nearest(idl * x[j + 16]) << 4));
            l += 32;
            scales_l[c / 2] |= (uint8_t) ((l & 15) << (4 * (c % 2)));
            scales_h |= (uint16_t) ((l >> 4) << (2 * c));
        }
        uint8_t * mt = meta + ((size_t) r * nsb + sb) * 8;
        const uint16_t bits = sycl::bit_cast<uint16_t>((sycl::half) d);
        mt[0] = (uint8_t) bits;
        mt[1] = (uint8_t) (bits >> 8);
        mt[2] = (uint8_t) scales_h;
        mt[3] = (uint8_t) (scales_h >> 8);
        for (int k = 0; k < 4; ++k) mt[4 + k] = scales_l[k];
    });
}

int setting(const char * key, int fallback, int max) {
    const char * s = getenv(key);
    if (!s || !*s) return fallback;
    int result;
    const auto * end = s + std::strlen(s);
    auto [p, error] = std::from_chars(s, end, result);
    if (error != std::errc{} || p != end || result < 0 || result > max)
        throw std::runtime_error(std::string("mistral5: invalid ") + key);
    return result;
}

void open_shards(std::vector<std::unique_ptr<GgufFile>> & files, const std::string & path) {
    files.push_back(std::make_unique<GgufFile>(path));
    const auto * count_key = files[0]->find("split.count");
    const int count = count_key ? (int) count_key->as_int() : 1;
    if (count == 1) return;
    if (count <= 1 || count > 99999 || files[0]->get("split.no").as_int() != 0)
        throw std::runtime_error("mistral5: open the first GGUF shard");
    char suffix[24];
    std::snprintf(suffix, sizeof(suffix), "-00001-of-%05d.gguf", count);
    if (!path.ends_with(suffix)) throw std::runtime_error("mistral5: invalid split GGUF filename");
    const auto stem = path.substr(0, path.size() - std::strlen(suffix));
    for (int i = 1; i < count; ++i) {
        std::snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", i + 1, count);
        auto shard = std::make_unique<GgufFile>(stem + suffix);
        if (shard->get("split.no").as_int() != i || shard->get("split.count").as_int() != count)
            throw std::runtime_error("mistral5: inconsistent split GGUF metadata");
        files.push_back(std::move(shard));
    }
}

void mul(sycl::queue & q, const Weight & w, const float * x, float * y, int count) {
    if (w.type == linear4_type) {
        const DenseSegment seg{w.data, w.aux, w.rows, y};
        linear4_multi(q, &seg, 1, w.cols, x, count);
        return;
    }
    if (w.type == iq4r_type && dense_fused(w.cols, count)) {
        const DenseSegment seg{w.data, w.aux, w.rows, y};
        return dense_multi(q, w.type, &seg, 1, w.cols, x, count);
    }
    if (w.type == iq4r_type) return iq4r_matvec(q, w.data, w.aux, w.cols, w.rows, x, y, count);
    if (w.aux) return q8r_matvec(q, w.data, w.aux, w.cols, w.rows, x, y, count);
    packed_matvec(q, w.type, w.data, w.stride, w.cols, w.rows, x, y, count);
}

// Matrices over one input: a single launch (one int8 rounding of x) when every one is Q8_0R, else one by one.
void mul_many(sycl::queue & q, std::initializer_list<std::pair<const Weight *, float *>> list, const float * x, int count) {
    {
        DenseSegment fours[8];
        Q8RSegment eights[8];
        int n4 = 0, n8 = 0, cols = list.begin()->first->cols;
        bool all = list.size() <= 8;
        for (const auto & [w, y] : list) {
            if (w->cols != cols) all = false;
            else if (w->type == linear4_type) fours[n4 < 7 ? n4++ : 7] = {w->data, w->aux, w->rows, y};
            else if (w->type == q::Q8_0R && w->aux) eights[n8 < 7 ? n8++ : 7] = {w->data, w->aux, w->rows, y};
            else all = false;
        }
        if (all && n4) {
            linear4_multi(q, fours, n4, cols, x, count);
            if (n8) q8r_multi(q, eights, n8, cols, x, count);
            return;
        }
    }
    {
        const Weight & w0 = *list.begin()->first;
        bool same = list.size() <= 8 && w0.type == iq4r_type && dense_fused(w0.cols, count);
        for (const auto & [w, y] : list) same = same && w->aux && w->type == w0.type && w->cols == w0.cols;
        if (same) {
            DenseSegment ds[8];
            int k = 0;
            for (const auto & [w, y] : list) ds[k++] = {w->data, w->aux, w->rows, y};
            return dense_multi(q, w0.type, ds, k, w0.cols, x, count);
        }
    }
    Q8RSegment segs[8];
    int n = 0;
    bool fused = list.size() <= 8;
    for (const auto & [w, y] : list) {
        if (!w->aux || w->type == iq4r_type || w->cols != list.begin()->first->cols) fused = false;
        if (fused) segs[n++] = {w->data, w->aux, w->rows, y};
    }
    if (fused) return q8r_multi(q, segs, n, list.begin()->first->cols, x, count);
    for (const auto & [w, y] : list) mul(q, *w, x, y, count);
}

void normalize(sycl::queue & q, const float * x, float * y, const float * w, const float * bias,
               int width, int count, float epsilon) {
    q.parallel_for(sycl::nd_range<1>((size_t) count * wg, wg), [=](sycl::nd_item<1> it) {
        const size_t start = it.get_group(0) * width;
        const auto group = it.get_group();
        const int lane = it.get_local_id(0);
        float mean = 0;
        if (bias) {
            for (int i = lane; i < width; i += wg) mean += x[start + i];
            mean = sycl::reduce_over_group(group, mean, sycl::plus<float>()) / width;
        }
        float sum = 0;
        for (int i = lane; i < width; i += wg) {
            const float v = x[start + i] - mean;
            sum += v * v;
        }
        const float scale = sycl::rsqrt(sycl::reduce_over_group(group, sum, sycl::plus<float>()) / width + epsilon);
        for (int i = lane; i < width; i += wg)
            y[start + i] = (x[start + i] - mean) * scale * (w ? w[i] : 1.0f) + (bias ? bias[i] : 0.0f);
    });
}

void add(sycl::queue & q, float * a, const float * b, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { a[i] += b[i]; });
}

void relu_square(sycl::queue & q, float * a, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float act = sycl::fmax(0.0f, 16.0f * sycl::tanh(a[i] / 16.0f));
        a[i] = act * act;
    });
}

// MemAvailable from /proc/meminfo (0 if unknown).
size_t available_memory() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    size_t kib = 0;
    while (in >> key >> kib) {
        if (key == "MemAvailable:") return kib * 1024;
        in.ignore(256, '\n');
    }
    return 0;
}


}  // namespace

struct Engine::Impl {
    sycl::queue & queue;
    Allocations memory;
    std::vector<std::unique_ptr<GgufFile>> files, mtp_files, cold_files;
    // A single-file hybrid (tools/mistral5_hybrid_gguf.py): hot experts 0..hot_file-1 in ffn_*_exps, the rest in
    // ffn_*_exps_cold, the routing profile in the metadata. 0 for an ordinary GGUF.
    int hot_file = 0;
    std::optional<sycl::queue> copy_q;  // Must outlive the stream owned by readers.
    ExpertReaders readers{setting("ARCANGEL_MISTRAL5_READERS",
                                  std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 6), 32),
                          setting("ARCANGEL_MISTRAL5_GPU_PACK", 1, 1) != 0,
                          ExpertPolicy{setting("ARCANGEL_MISTRAL5_ZERO_COPY", 0, 1) != 0,
                                       (unsigned) setting("ARCANGEL_MISTRAL5_ADMIT_HITS", 3, 1 << 20),
                                       (unsigned) setting("ARCANGEL_MISTRAL5_RELEASE_HITS", 3, 1 << 20),
                                       setting("ARCANGEL_MISTRAL5_CPU_MXFP4", 1, 1) != 0}};
    std::unique_ptr<ExpertStore> store;  // one expert cache for all trunk layers, instead of one each
    std::unique_ptr<ExpertStore> store3;  // the MTP block's
    std::unique_ptr<ExpertStore> store2;  // but the first ones, when their experts are larger: a unit of their own size
    bool larger(const Layer & l) const { return store2 && (l.cold_up.tensor ? l.cold_down : l.expert_down).tensor->type != common_down; }
    uint32_t common_down = 0;
    std::vector<Layer> layers;  // Drain the queue before freeing the readers' staging buffer.
    Weight embedding, output, draft_output, head_read, head_norm;
    // A Q8_0 output head stays in the file, like the embedding. The GPU multiplies a 4-bit copy, and the host scores the
    // best tokens again with their exact rows (rescore).
    Weight exact_output;
    static constexpr int short_cap = 512, short_keep = 64;
    Pinned<int32_t> short_count, short_id;
    Pinned<float> short_value, short_hidden;
    void shortlist(const float * hidden, int count, float margin);  // of output_device's rows
    int rescore(int row, float * logits);  // the best token; its and the other candidates' logits, unless null
    int picks_at = 0, picks_left = 0;      // shortlisted, to be settled once the queue has drained
    void settle_picks();
    int part = 0;  // rows the mixers, routers and FFNs process at once; a longer chunk runs in several parts
    int context, batch, width, vocab, depth, heads, head_dim, idx_dim, idx_heads, top_k, groups, latent, n_experts, n_used;
    int position = 0;
    float eps, idx_eps, expert_scale, decay_min;
    bool use_mtp = false, logit_bias, normalize_experts;
    size_t history_len, state_len;
    float * residual, * x, * y, * routed, * temp, * qkv_q, * qkv_k, * qkv_v, * combined, * alpha, * beta, * gate;
    float * idx_q, * idx_weight, * idx_scores, * attn_scores, * wide, * output_device;
    float * route_logits, * latent_in, * latent_out, * expert_up, * expert_down, * route_weights;
    float * mtp_input = nullptr, * mtp_hidden = nullptr, * next_hidden = nullptr, * draft_hidden = nullptr;
    int32_t * indices, * expert_inputs, * expert_outputs;
    const uint8_t ** expert_ptrs = nullptr;  // decode: every routed expert's up, then down matrix (rank order)
    Pinned<const uint8_t *> host_ptrs;
    std::vector<ExpertWeights> rank_weights;  // decode: the routed experts' weights in rank order
    Pinned<int32_t> host_map;
    int32_t * expert_map = nullptr;            // decode: each grouped slot's rank
    void run_experts(int m, int ff, int tokens, int used);
    int8_t * latent_q = nullptr, * hidden_q = nullptr;  // int8 inputs of the DP4A expert kernels
    float * latent_d = nullptr, * hidden_d = nullptr;
    int8_t * chunk_q = nullptr, * chunk_hq = nullptr;  // the same for a check of a few tokens
    // Prefill: the routed rows of a group of experts, their activated hidden rows and every output, compact (FP16).
    sycl::half * group_in = nullptr, * group_hidden = nullptr, * group_out = nullptr;
    Pinned<int32_t> host_rows;
    int32_t * expert_rows = nullptr;  // (token, rank) -> row of group_out
    int group_rows = 0;
    // With a shared expert store, chunks of lend_rows tokens and more borrow their buffers from its VRAM.
    static constexpr int lend_rows = 512;
    struct Borrowed { void ** buffer; void * own; size_t bytes; void * lent; };
    std::vector<Borrowed> borrowed;
    int own_group_rows = 0, lent_group_rows = 0;
    bool borrowing = false;
    void borrow(int rows);
    float * chunk_d = nullptr, * chunk_hd = nullptr;
    bool dp4a_experts = setting("ARCANGEL_MISTRAL5_DP4A_EXPERTS", 1, 1);
    bool mixed_experts = false;
    bool batch_experts = setting("ARCANGEL_MISTRAL5_BATCH_EXPERTS", 1, 1);
    std::vector<float> logits;
    Pinned<float> host_routes, host_weights;
    std::vector<int32_t> host_indices;
    int attn_tile;
    int gemm_limit = 0;
#ifdef INK_MKL
    float * dense_keys = nullptr, * dense_values = nullptr, * dense_index = nullptr;
    float * window_mass = nullptr;   // the largest score and the sum of weights so far, per query and head
    int32_t * used_keys = nullptr;   // the positions any query of a tile selected, in order
    int32_t * used_at = nullptr;     // and where in that list each position is
    int32_t * used_count = nullptr;
#endif
    Pinned<int32_t> input_rows, output_rows;
    std::vector<std::vector<uint64_t>> route_counts;
    std::string profile_output;
    FILE * routes_log = nullptr;  // ARCANGEL_MISTRAL5_ROUTES: every decode token's experts, a line a MoE layer
    int trace_tokens = 0;
    // Dense Q8_0 matrices requantized to IQ4_NL at load (frees ~2.4 GiB of VRAM for experts). The LM head stays
    // Q8_0 unless ARCANGEL_MISTRAL5_HEAD4=1. Read before any load().
    // ARCANGEL_MISTRAL5_DENSE4=2: IQ4_XS instead, in the repacked layout with DP4A / XMX kernels (fast).
    int dense4 = setting("ARCANGEL_MISTRAL5_DENSE4", 2, 2);
    bool head4 = setting("ARCANGEL_MISTRAL5_HEAD4", 1, 1);
    size_t dense_saved = 0;
    // Dense Q8_0 matrices in the Q8_0R layout, multiplied with int8 activations (DP4A).
    bool q8r = setting("ARCANGEL_MISTRAL5_Q8R", 1, 1);
    int cpu_tokens = setting("ARCANGEL_MISTRAL5_CPU", 0, 8);
    // Decode and checks: up to this many of a MoE layer's RAM-resident (missed) experts run on the CPU (int8 AVX2)
    // while the GPU runs the mixer and the cached ones, instead of crossing PCIe. Needs the early routes.
    int cpu_experts = setting("ARCANGEL_MISTRAL5_CPU_EXPERTS", 2, 64);
    // Cache-aware routing (an approximation, off by default): during decode and checks of up to 8 tokens, the
    // lightest routed experts that are not on the GPU are dropped while together they carry under SKIP per mille of
    // the token's routing weight, at most SKIP_MAX a token and layer, and the rest are renormalized. SKIP_TIER=1
    // drops RAM and SSD experts, 2 only SSD reads. Prompt processing never skips. Faster, but it cost Hybrid 179
    // about a fifth of its passing Python tests (PERF.md).
    int skip_permille = setting("ARCANGEL_MISTRAL5_SKIP", 0, 1000);
    int skip_tier = std::clamp(setting("ARCANGEL_MISTRAL5_SKIP_TIER", 1, 2), 1, 2);
    int skip_max = setting("ARCANGEL_MISTRAL5_SKIP_MAX", 4, 32);
    std::vector<char> skipped_rank;
    std::unique_ptr<CpuExperts> cpu_pool;
    Pinned<float> cpu_x, cpu_y;
    float * cpu_out = nullptr;
    bool protect = setting("ARCANGEL_MISTRAL5_HOT_CACHE", 1, 1);
    bool report_cache = setting("ARCANGEL_MISTRAL5_STATS", 0, 1);
    // ARCANGEL_MISTRAL5_PREDICT=1+n: measure how well layer il + n's router, applied to the residual at layer il's
    // start, predicts its experts (decode only).
    int predict = setting("ARCANGEL_MISTRAL5_PREDICT", 0, 4);
    uint64_t predict_hits = 0, predict_total = 0;
    float * predict_logits = nullptr;
    void predict_routes(int il);
    // ARCANGEL_MISTRAL5_PROF=1: wait after each decode phase and print ms per token every 32 decoded tokens
    // (=2: prefill chunks, every 256 prompt tokens).
    enum Phase { P_EMBED, P_CONN, P_DELTA, P_ATTN, P_FFN, P_ROUTE, P_EXPERTS, P_COMBINE, P_HEAD, P_COUNT };
    struct Prof {
        int on = setting("ARCANGEL_MISTRAL5_PROF", 0, 3);  // =3: checks of 2-8 tokens, ms per check
        bool active = false;
        double ms[P_COUNT] = {};
        int tokens = 0;
        double get0 = 0, cpu0 = 0, rw0 = 0, sy0 = 0;
        uint64_t ns0 = 0;
        std::chrono::steady_clock::time_point last;
    } prof;
    void tick(Phase p) {
        if (!prof.active) return;
        queue.wait_and_throw();
        const auto now = std::chrono::steady_clock::now();
        prof.ms[p] += std::chrono::duration<double, std::milli>(now - prof.last).count();
        prof.last = now;
    }
    ExpertStats stats;
    // ARCANGEL_MISTRAL5_HOSTPROF=1: per decoded token, wall time vs the host's time blocked on the GPU.
    struct HostProf {
        int on = setting("ARCANGEL_MISTRAL5_HOSTPROF", 0, 8);
        double wait = 0, reads0 = 0, cpu0 = 0, pre0 = 0, adm0 = 0, early0 = 0, guessed0 = 0;
        double blocked = 0, wall = 0, get0 = 0, route = 0, join = 0, cpu = 0;
        int tokens = 0;
    } hprof;
    // Copies to ordinary host memory hold the driver until the GPU gets there: not while its kernels wait for the
    // routing thread.
    template <class F> void blocking(F && f, double * also = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        if (events) route_job.drain();
        if (!hprof.on) return f();
        f();
        const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        hprof.blocked += d;
        if (also) *also += d;
    }
    std::vector<float> host_latent, host_parts;

    // A check leaves the state after each of its tokens in a slot of its own; committing a prefix picks one.
    static constexpr int state_slots = fast_check + 1;
    int state_slot = 0;
    bool recording = false;
    float * saved_hidden = nullptr;
    void checkpoint(bool save, int prefix = 0);
    void select_state(int slot);

    struct Snapshot {
        bool device = false;
        int pos = 0;
        std::vector<float> state, hidden;
        // stashes only: every attention layer's K/V rows [0, pos), one array after the other (each_kv's order).
        // Shared, never written once filled.
        std::shared_ptr<uint8_t[]> rows;
    };
    // f(array, bytes a token) for each per-position array of the attention layers, the MTP block's too
    template <typename F> void each_kv(F f) const {
        for (const auto & l : layers) {
            if (l.keys) {
                f((uint8_t *) l.keys, head_dim * sizeof(sycl::half));
                f((uint8_t *) l.values, head_dim * sizeof(sycl::half));
                f((uint8_t *) l.index_keys, idx_dim * sizeof(sycl::half));
            } else if (l.keys8) {
                f((uint8_t *) l.keys8, (size_t) head_dim);
                f((uint8_t *) l.values8, (size_t) head_dim);
                f((uint8_t *) l.index_keys8, (size_t) idx_dim);
                f((uint8_t *) l.key_scales, head_dim / 32 * sizeof(float));
                f((uint8_t *) l.value_scales, head_dim / 32 * sizeof(float));
                f((uint8_t *) l.index_scales, idx_dim / 32 * sizeof(float));
            }
        }
    }
    std::map<int, Snapshot> snapshots;
    std::optional<Snapshot> check_base;
    std::vector<int32_t> check_tokens;

    Impl(sycl::queue &, const std::string &, int, int);
    Weight load(const std::string &, int, int, bool = false, bool = false, bool requant = true);
    Weight mapped(const std::string &, int, int);
    ExpertTensor find(const std::string &, bool) const;
    void read_connection(float *, const Weight &, const Weight &, const float *, int);
    void write_connection(const Connection &, const float *, int);
    void write_read(const Connection &, const Weight &, const Weight &, int count);
    // The rows of some tokens in pinned memory, for kernels queued right after this. They are copied from the mapped
    // file: the kernel's file cache holds the table, and can drop it when memory runs short.
    const uint8_t * embed_rows(const int32_t * tokens, int count);
    void embed(const int32_t * tokens, int count, float *);
    Pinned<uint8_t> embed_ring;
    int embed_half = 0, embed_at = 0;             // the ring's half in use, its next row
    std::optional<sycl::event> embed_done[2];     // the kernels that read a half
    // A layer's work in submission order. Run at once, or kept as steps the expert streaming interleaves.
    using Steps = std::deque<std::function<void()>>;
    template <class F> static void step(Steps * steps, F && f) {
        if (steps) steps->emplace_back(std::forward<F>(f));
        else f();
    }
    void delta(Layer &, int, Steps * steps = nullptr);
    sycl::half * panel = nullptr, * inputs = nullptr;
    void project(const Weight &, const float *, float *, int, int * prepared_cols = nullptr);
    void projections(std::initializer_list<std::pair<const Weight *, float *>>, const float *, int, Steps * steps = nullptr);
    void attention(Layer &, int, int, bool = false);
    void feed_forward(Layer &, int, size_t);
    // Decode: a MoE layer's routes depend only on the residual at the layer start, so they are read back before the
    // mixer runs and the expert uploads (on copy_q) overlap the mixer and the shared expert.
    bool direct_routes = setting("ARCANGEL_MISTRAL5_DIRECT_ROUTES", 1, 1);
    bool fuse_conn = setting("ARCANGEL_MISTRAL5_FUSE_CONN", 1, 1);
    bool early_route = setting("ARCANGEL_MISTRAL5_EARLY_ROUTE", 1, 1);
    std::optional<sycl::event> route_event;
    // Decode on the shared store: the next MoE layer's routes guessed from this layer's residual (3 of 4 right).
    Pinned<float> guess_rank;
    int guess_max = fast_check;
    bool guessing = setting("ARCANGEL_MISTRAL5_READ_AHEAD", 1, 1);
    int guessed = -1;
    sycl::event guess_event;
    void guess_routes(int il, int count);
    // The first two MoE layers route by the token above all: each token's last routes there, to send its experts ahead.
    static constexpr int seen_layers = 2;
    std::array<int, seen_layers> seen_at{-1, -1};
    std::vector<std::array<std::array<int16_t, 10>, seen_layers>> seen;
    std::vector<int32_t> visit_tokens;
    void foresee(std::vector<int32_t> tokens, int most) {
        if (seen.empty()) return;
        route_job.push([this, tokens = std::move(tokens), most] {
            for (int i = 0; i < seen_layers; ++i) {
                std::vector<int> likely;
                for (int r = 0; r < 10; ++r)
                    for (const auto t : tokens) if (seen[t][i][0] >= 0) likely.push_back(seen[t][i][r]);
                if (!likely.empty()) layers[seen_at[i]].experts->foresee(readers, likely, most * (int) tokens.size());
            }
        });
    }
    Pinned<float> host_rank;
    // With a shared store every call that does not decode streams: its CPU path takes fast_check tokens.
    int stream_from() const { return store ? fast_check + 1 : ExpertReaders::stream_tokens; }
    bool compact_routes(int count) const { return count >= stream_from() && n_experts == 512; }
    void route_begin(Layer &, int, int at = 0);
    // A MoE layer's routing and expert fetches (route_visit), then its expert launches and mixture (finish_experts).
    // Decode runs route_visit on the routing thread while this thread queues the mixer, so uploads start as soon as
    // the routes are read back.
    bool streaming = false;
    bool streamable(int count) const { return streaming && early_route && cpu_tokens < count && count >= stream_from(); }
    double chunk_ms = 0;
    struct PartView;
    bool stream_layer(Layer & l, int count, int pos, int il);
    struct Routed {
        bool early = false, overlap = false, batched = false, trace = false, cpu = false;
        int copies = 0;  // routing rows still to copy to the device
        bool tiled = false;  // outputs in group_out, found through expert_rows
        std::optional<sycl::event> uploaded = {};  // the kernels' weights arrive with it
    };
    // Decode on the shared store: the host queues a token's layers without waiting for their routes. Each layer's expert
    // kernels wait on the GPU for an event the routing thread signals once the CPU's share is in host memory.
    struct Ahead {
        int signal;
        sycl::event routes;
        std::optional<sycl::event> guess;
        int guessed;
    };
    std::unique_ptr<HostEvents> events;
    // What a queued layer reads once its events are signalled: expert pointers, mixture weights, the CPU's sum.
    std::unique_ptr<HostWindow> window;
    static constexpr size_t window_mix = 4096, window_sum = 8192;
    // The current layer's, until its expert kernels are queued: its GPU experts may run; the CPU's results are in.
    std::optional<sycl::event> visited, summed;
    bool runs_ahead(int count) const {
        return events && count <= fast_check && !prof.active && !timeline && !predict && !cpu_tokens;
    }
    Routed route_visit(Layer &, int, size_t, Steps * steps = nullptr, const Ahead * ahead = nullptr);
    void finish_ahead(Layer &, int);
    void mix_experts(Layer &, int, const Routed &, const float * extra, const float * weights = nullptr);
    void finish_experts(Layer &, int, const Routed &);
    struct RouteJob {
        std::mutex mutex;
        std::condition_variable wake;
        std::function<Routed()> job;
        std::deque<std::function<void()>> queued;  // decode layers, in order
        bool busy = false;
        Routed result;
        std::exception_ptr error;
        bool active = false, pending = false, done = false, stop = false;
        std::thread worker;
        void start(std::function<Routed()> f) {
            {
                std::lock_guard lock(mutex);
                job = std::move(f);
                pending = true;
                done = false;
                active = true;
            }
            wake.notify_all();
        }
        Routed join() {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return done; });
            active = false;
            if (error) {
                auto e = error;
                error = nullptr;
                std::rethrow_exception(e);
            }
            return result;
        }
        void push(std::function<void()> f) {
            {
                std::lock_guard lock(mutex);
                queued.push_back(std::move(f));
            }
            wake.notify_all();
        }
        void drain() {  // every pushed job has run
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return queued.empty() && !busy; });
        }
        void check() {
            std::lock_guard lock(mutex);
            if (error) std::rethrow_exception(std::exchange(error, nullptr));
        }
        void run() {
            std::unique_lock lock(mutex);
            for (;;) {
                wake.wait(lock, [&] { return pending || !queued.empty() || stop; });
                if (stop) return;
                if (!queued.empty()) {
                    auto f = std::move(queued.front());
                    queued.pop_front();
                    busy = true;
                    lock.unlock();
                    std::exception_ptr err;
                    try {
                        f();
                    } catch (...) {
                        err = std::current_exception();
                    }
                    lock.lock();
                    if (err && !error) error = err;
                    busy = false;
                    if (queued.empty()) wake.notify_all();
                    continue;
                }
                pending = false;
                auto f = std::move(job);
                lock.unlock();
                Routed out;
                std::exception_ptr err;
                try {
                    out = f();
                } catch (...) {
                    err = std::current_exception();
                }
                lock.lock();
                result = out;
                error = err;
                done = true;
                wake.notify_all();
            }
        }
        ~RouteJob() {
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            wake.notify_all();
            if (worker.joinable()) worker.join();
        }
    } route_job;
    bool async_route = setting("ARCANGEL_MISTRAL5_ASYNC_ROUTE", 1, 1);
    // ARCANGEL_MISTRAL5_TIMELINE=1 (with ARCANGEL_QUEUE_PROFILING=1): per decode token, GPU timestamps of each MoE
    // layer's route read-back, uploads and expert launches.
    struct LayerTrace {
        sycl::event route, ready, done;
        std::vector<sycl::event> uploads;
        std::chrono::steady_clock::time_point woke, visit;
    };
    bool timeline = setting("ARCANGEL_MISTRAL5_TIMELINE", 0, 1) != 0;
    std::vector<LayerTrace> traces;
    double tl[10] = {};
    int tl_tokens = 0;
    void report_timeline();
    void read_logits(const float * hidden, int count, float * out);
    // MTP drafts: the greedy token over the first ARCANGEL_MISTRAL5_DRAFT_VOCAB ids (default 65536: ~92% of the
    // tokens of code and prose; Tekken ids follow merge rank), argmax on the device.
    int draft_vocab = setting("ARCANGEL_MISTRAL5_DRAFT_VOCAB", 65536, 1 << 20);
    int32_t * draft_pick = nullptr;
    // A draft the drafter doubts costs a check more than it brings: below 55% for the first token and 75% for the ones
    // after it (all so far right) it is dropped, and only above 90% does another follow.
    bool draft_sure_only = setting("ARCANGEL_MISTRAL5_DRAFT_SURE", 1, 1);
    bool greedy = false;
    // A long greedy check keeps each recurrent layer's input on the host. Committing a prefix then reruns only
    // the recurrent mixers over it, rather than the whole model with its experts.
    bool keep_inputs = false;
    size_t replay_tokens = 0;
    int replay_count = 0;  // tokens of the pending check whose inputs were kept
    std::unique_ptr<float, std::function<void(float *)>> replay;
    void replay_prefix(int keep);
    void pick_tokens(const float * hidden, int count, int offset);
    float * draft_sure = nullptr;    // the drafter's probability of its pick
    std::vector<float> confidence;   // of each token of the last draft
    int32_t draft_token(const float * hidden);
    void forward_chunk(const int32_t *, int, int, bool, bool);
    void load_profile(const std::string &, std::vector<std::vector<uint64_t>> &);
    void write_profile();
    Snapshot capture();
    void apply(const Snapshot &);
    void invalidate(int);
    void check_bounds(const int32_t *, int, int) const;
    void mtp_prepare(const int32_t *, int, int);
    void mtp_embed(int32_t, const float *);
};

ExpertTensor Engine::Impl::find(const std::string & name, bool draft) const {
    const auto & sources = draft && !mtp_files.empty() ? mtp_files : files;
    for (const auto & f : sources)
        if (const auto * t = f->tensor(name)) return {f.get(), t};
    return {};
}

Weight Engine::Impl::load(const std::string & name, int cols, int rows, bool floats, bool draft, bool requant) {
    [[maybe_unused]] const auto [file, tensor, first_] = find(name, draft);
    if (!tensor || tensor->ne[0] != cols || tensor->ne[1] != rows || tensor->ne[2] != 1 || tensor->ne[3] != 1)
        throw std::runtime_error("mistral5: missing or invalid tensor " + name);
    const auto & t = *tensor;
    const auto shape = ink::q::shape(t.type);
    if (!shape.elems) throw std::runtime_error("mistral5: unsupported weight format in " + name);
    // ARCANGEL_MISTRAL5_DENSE4_KEEP: comma-separated name fragments that stay Q8_0 (e.g. "attn_k,attn_v")
    const auto keep8 = [&] {
        // Default: the small matrices that cost the most quality per byte (teacher-forced KL against the Q4: 0.551
        // all Q8, 0.609 all 4-bit, 0.565 with these at Q8; warm decode 43 / 52.6 / 50.9 tok/s).
        const char * k = getenv("ARCANGEL_MISTRAL5_DENSE4_KEEP");
        if (!k) k = "latent,ssm_alpha,ssm_beta,indexer,attn_gate,attn_output";
        std::string list = k;
        for (size_t at = 0; at <= list.size();) {
            const size_t end = std::min(list.find(',', at), list.size());
            if (end > at && name.find(list.substr(at, end - at)) != std::string::npos) return true;
            at = end + 1;
        }
        return false;
    };
    if (dense4 == 2 && requant && !floats && t.type == q::Q8_0 && cols % 256 == 0 && cols <= 16384 && !keep8()) {
        auto * staged = sycl::malloc_device<uint8_t>(t.n_bytes, queue);
        if (!staged) throw std::runtime_error("mistral5: not enough GPU memory to requantize " + name);
        const bool linear = linear4_fits(rows, cols);
        const size_t nib = (size_t) rows * cols / 2, meta = linear ? linear4_scales(rows, cols) : (size_t) rows * (cols / 256) * 8;
        auto * dest = memory.device<uint8_t>(nib + meta);
        try {
            queue.memcpy(staged, t.data, t.n_bytes);
            if (linear) linear4_quantize(queue, staged, dest, dest + nib, rows, cols);
            else requantize_q8_iq4xsr(queue, staged, dest, dest + nib, rows, cols);
            queue.wait_and_throw();
        } catch (...) {
            sycl::free(staged, queue);
            throw;
        }
        sycl::free(staged, queue);
        file->release(t.data, t.n_bytes);
        dense_saved += t.n_bytes - (nib + meta);
        Weight w{dest, linear ? linear4_type : iq4r_type, cols, rows, (size_t) cols / 2};
        w.aux = dest + nib;
        return w;
    }
    if (dense4 == 1 && requant && !floats && t.type == q::Q8_0 && cols % 32 == 0) {
        // Stage the Q8_0 matrix in a temporary buffer; only the IQ4_NL copy stays resident.
        auto * staged = sycl::malloc_device<uint8_t>(t.n_bytes, queue);
        if (!staged) throw std::runtime_error("mistral5: not enough GPU memory to requantize " + name);
        const size_t blocks = t.n_bytes / 34;
        auto * dest = memory.device<uint8_t>(blocks * 18);
        try {
            queue.memcpy(staged, t.data, t.n_bytes);
            requantize_q8_iq4nl(queue, staged, dest, blocks);
            queue.wait_and_throw();
        } catch (...) {
            sycl::free(staged, queue);
            throw;
        }
        sycl::free(staged, queue);
        file->release(t.data, t.n_bytes);
        dense_saved += t.n_bytes - blocks * 18;
        return {dest, q::IQ4_NL, cols, rows, (size_t) cols / 32 * 18};
    }
    if (q8r && !floats && t.type == q::Q8_0 && name != "token_embd.weight" && cols % 32 == 0 && cols <= 16384) {
        auto * staged = sycl::malloc_device<uint8_t>(t.n_bytes, queue);
        if (!staged) throw std::runtime_error("mistral5: not enough GPU memory to repack " + name);
        const size_t blocks = t.n_bytes / 34;
        auto * dest = memory.device<uint8_t>(blocks * 34);
        try {
            queue.memcpy(staged, t.data, t.n_bytes);
            repack_q8r(queue, staged, dest, dest + blocks * 32, blocks);
            queue.wait_and_throw();
        } catch (...) {
            sycl::free(staged, queue);
            throw;
        }
        sycl::free(staged, queue);
        file->release(t.data, t.n_bytes);
        Weight w{dest, q::Q8_0R, cols, rows, (size_t) cols};
        w.aux = dest + blocks * 32;
        return w;
    }
    auto * dest = memory.device<uint8_t>(t.n_bytes);
    queue.memcpy(dest, t.data, t.n_bytes).wait_and_throw();
    file->release(t.data, t.n_bytes);
    if (floats && t.type != q::F32) {
        auto * fp32 = memory.device<float>((size_t) rows * cols);
        q::dequantize(queue, t.type, dest, fp32, (int64_t) rows * cols).wait_and_throw();
        return {reinterpret_cast<uint8_t *>(fp32), q::F32, cols, rows, (size_t) cols * sizeof(float)};
    }
    return {dest, t.type, cols, rows, (size_t) cols / shape.elems * shape.bytes};
}

// A table read a few rows at a time (the embedding), left in the file.
Weight Engine::Impl::mapped(const std::string & name, int cols, int rows) {
    [[maybe_unused]] const auto [file, tensor, first_] = find(name, false);
    if (!tensor || tensor->ne[0] != cols || tensor->ne[1] != rows || tensor->ne[2] != 1 || tensor->ne[3] != 1)
        throw std::runtime_error("mistral5: missing or invalid tensor " + name);
    const auto shape = ink::q::shape(tensor->type);
    if (!shape.elems || cols % shape.elems) throw std::runtime_error("mistral5: unsupported weight format in " + name);
    return {const_cast<uint8_t *>(tensor->data), tensor->type, cols, rows, (size_t) cols / shape.elems * shape.bytes};
}

Engine::Impl::Impl(sycl::queue & q, const std::string & model, int n_ctx, int chunk)
    : queue(q), memory(q), context(n_ctx), batch(chunk) {
    open_shards(files, model);
    // Hybrid: the most routed experts (ARCANGEL_MISTRAL5_PROFILE) from this model, the rest from a smaller GGUF.
    const auto & f = *files.front();
    if (const auto * v = f.find("arcangel.hybrid.hot_experts")) hot_file = (int) v->as_int();
    if (const char * cold = getenv("ARCANGEL_MISTRAL5_COLD"); cold && *cold) {
        if (hot_file) throw std::runtime_error("mistral5: this hybrid GGUF holds its cold experts; unset ARCANGEL_MISTRAL5_COLD");
        open_shards(cold_files, cold);
    }
    if (f.get("general.architecture").s != "nemochonk") throw std::runtime_error("mistral5: expected a nemochonk GGUF");
    const auto get = [&](const char * suffix) -> const GgufValue & { return f.get(std::string("nemochonk.") + suffix); };
    const auto dim = [&](const char * suffix, int max) {
        const int64_t n = get(suffix).as_int();
        if (n <= 0 || n > max) throw std::runtime_error(std::string("mistral5: unsupported ") + suffix);
        return (int) n;
    };
    const auto array = [&](const char * suffix, int size, int max) {
        const auto & v = get(suffix);
        if (v.kind != GgufValue::ARRAY || v.arr.size() != (size_t) size)
            throw std::runtime_error(std::string("mistral5: invalid layer metadata ") + suffix);
        std::vector<int> result;
        for (const auto & x : v.arr) {
            const auto n = x.as_int();
            if (n < 0 || n > max) throw std::runtime_error(std::string("mistral5: unsupported ") + suffix);
            result.push_back((int) n);
        }
        return result;
    };
    width = dim("embedding_length", 4096);
    const auto * token_weights = f.tensor("token_embd.weight");
    if (!token_weights || token_weights->ne[1] <= 0 || token_weights->ne[1] > 300000)
        throw std::runtime_error("mistral5: invalid vocabulary size");
    vocab = (int) token_weights->ne[1];
    const int total = dim("block_count", 48);
    const auto * nextn = f.find("nemochonk.nextn_predict_layers");
    const int head_layers = nextn ? (int) nextn->as_int() : 0;
    if (head_layers < 0 || head_layers > 1 || head_layers >= total) throw std::runtime_error("mistral5: invalid MTP count");
    depth = total - head_layers;
    if (context <= 0 || context > dim("context_length", 1048576)) throw std::runtime_error("mistral5: unsupported context");
    if (const char * path = getenv("ARCANGEL_MISTRAL5_MTP"); path && *path) {
        open_shards(mtp_files, path);
        if (mtp_files[0]->get("general.architecture").s != "nemochonk" || mtp_files[0]->get("nemochonk.nextn_predict_layers").as_int() != 1)
            throw std::runtime_error("mistral5: incompatible MTP GGUF");
        use_mtp = true;
    } else {
        use_mtp = head_layers && setting("ARCANGEL_MTP", 0, 1);
    }
    heads = dim("attention.head_count", 32);
    head_dim = dim("attention.key_length", 256);
    idx_dim = dim("attention.indexer.key_length", 256);
    idx_heads = dim("attention.indexer.head_count", 8);
    top_k = dim("attention.indexer.top_k", 4096);
    groups = dim("ssm.group_count", 32);
    latent = dim("moe_latent_size", 1024);
    n_experts = dim("expert_count", 512);
    n_used = dim("expert_used_count", n_experts);
    eps = (float) get("attention.layer_norm_rms_epsilon").as_float();
    idx_eps = (float) get("attention.layer_norm_epsilon").as_float();
    expert_scale = (float) get("expert_weights_scale").as_float();
    normalize_experts = get("expert_weights_norm").as_int();
    logit_bias = get("router_bias_space").s == "logit";
    const auto * decay_key = f.find("nemochonk.ssm.decay_min");
    decay_min = decay_key ? (float) decay_key->as_float() : -INFINITY;
    if (decay_min >= 0) decay_min = -INFINITY;
    if (get("hyper_connection.count").as_int() != streams || get("ssm.state_size").as_int() != key_width ||
        get("ssm.inner_size").as_int() != groups * value_width || get("ssm.conv_kernel").as_int() != conv_width ||
        get("expert_gating_func").as_int() != 2 || get("expert_shared_count").as_int() != 1 ||
        get("attention.value_length").as_int() != head_dim || head_dim % 16 || n_used > 32 || idx_dim != wg ||
        (!logit_bias && get("router_bias_space").s != "score"))
        throw std::runtime_error("mistral5: unsupported Nano architecture parameters");
    auto kv = array("attention.head_count_kv", total, 1);
    auto ffn = array("feed_forward_length", total, 16384);
    auto moe = array("expert_feed_forward_length", total, 8192);
    if (use_mtp && !head_layers) {
        // Standalone MTP shards carry a head for the next layer after the trunk.
        const auto * up = find("blk." + std::to_string(depth) + ".ffn_up_exps.weight", true).tensor;
        if (!up || up->ne[1] <= 0 || up->ne[1] > 8192) throw std::runtime_error("mistral5: missing standalone MTP expert weights");
        kv.push_back(1);
        ffn.push_back(0);
        moe.push_back((int) up->ne[1]);
    }
    layers.resize(depth + use_mtp);
    embedding = mapped("token_embd.weight", width, vocab);
    if (const auto * t = find("output.weight", false).tensor;
        head4 && t && t->type == q::Q8_0 && linear4_fits(vocab, width) && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
        exact_output = mapped("output.weight", width, vocab);
        output = load("output.weight", width, vocab, false, false, true);
        short_count.allocate(memory, head_tile);
        short_id.allocate(memory, (size_t) head_tile * short_cap);
        short_value.allocate(memory, (size_t) head_tile * short_cap);
        short_hidden.allocate(memory, (size_t) head_tile * width);
    } else output = load("output.weight", width, vocab, false, false, false);
    if (output.type == linear4_type) draft_output = output;  // its first draft_vocab rows
    else
    // A separate compact head changes draft guesses only. The target keeps its original head.
    if (use_mtp && setting("ARCANGEL_MISTRAL5_DRAFT4", 1, 1) && width % 256 == 0) {
        [[maybe_unused]] const auto [file, tensor, first_] = find("output.weight", false);
        if (tensor && tensor->type == q::Q8_0) {
            const int rows = std::min(vocab, std::max(1, draft_vocab));
            const size_t raw = (size_t) rows * width / 32 * 34;
            const bool linear = linear4_fits(rows, width);
            const size_t nib = (size_t) rows * width / 2, meta = linear ? linear4_scales(rows, width) : (size_t) rows * (width / 256) * 8;
            auto * staged = sycl::malloc_device<uint8_t>(raw, queue);
            if (!staged) throw std::runtime_error("mistral5: cannot allocate MTP draft head staging");
            auto * dest = memory.device<uint8_t>(nib + meta);
            try {
                queue.memcpy(staged, tensor->data, raw);
                if (linear) linear4_quantize(queue, staged, dest, dest + nib, rows, width);
                else requantize_q8_iq4xsr(queue, staged, dest, dest + nib, rows, width);
                queue.wait_and_throw();
            } catch (...) {
                sycl::free(staged, queue);
                throw;
            }
            sycl::free(staged, queue);
            file->release(tensor->data, raw);
            draft_output = {dest, linear ? linear4_type : iq4r_type, width, rows, (size_t) width / 2};
            draft_output.aux = dest + nib;
        }
    }
    head_read = load("hc_head_read.weight", streams, 1, true);
    head_norm = load("output_norm.weight", width, 1, true);

    const int key = groups * key_width, val = groups * value_width;
    const int channels = key + steps * (key + val);
    history_len = (size_t) channels * (conv_width - 1);
    state_len = (size_t) groups * key_width * value_width;
    int expert_layers = 0, max_ff = 1, max_expert_ff = 1;
    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & l = layers[il];
        const bool draft = il == depth;
        const auto prefix = "blk." + std::to_string(il) + ".";
        auto w = [&](const char * name, int in, int out = 1, bool floats = false) {
            return load(prefix + name, in, out, floats, draft);
        };
        auto connection = [&](const std::string & stem) -> Connection {
            return {w((stem + "_read.weight").c_str(), streams, 1, true),
                    w((stem + "_write.weight").c_str(), streams, 1, true),
                    w((stem + "_mix.weight").c_str(), streams, streams, true)};
        };
        l.recurrent = kv[il] == 0;
        l.mlp = ffn[il];
        l.expert_hidden = moe[il];
        // Draft guesses route to one expert by default (0: the shared FFN only); the target checks every guess.
        l.used = draft ? setting("ARCANGEL_MISTRAL5_MTP_EXPERTS", 4, n_used) : n_used;
        l.attn_norm = w("attn_norm.weight", width, 1, true);
        if (!draft) l.attn = connection("hc_attn");
        if (l.recurrent) {
            l.wq = w("attn_q.weight", width, key);
            l.wk = w("attn_k.weight", width, key * steps);
            l.wv = w("attn_v.weight", width, val * steps);
            l.wo = w("attn_output.weight", val, width);
            l.gate = w("attn_gate.weight", width, val);
            l.alpha = w("ssm_alpha.weight", width, groups);
            l.beta = w("ssm_beta.weight", width, groups * steps);
            l.decay = w("ssm_a.weight", groups, 1, true);
            l.dt = w("ssm_dt.bias", groups, 1, true);
            l.conv = w("ssm_conv1d.weight", conv_width, channels, true);
            l.state_norm = w("ssm_norm.weight", val, 1, true);
            l.histories = l.history = memory.device<float>(history_len * state_slots);
            l.states = l.state = memory.device<float>(state_len * state_slots);
            queue.memset(l.history, 0, history_len * sizeof(float));
            queue.memset(l.state, 0, state_len * sizeof(float));
        } else {
            l.wq = w("attn_q.weight", width, heads * head_dim);
            l.wk = w("attn_k.weight", width, head_dim);
            l.wv = w("attn_v.weight", width, head_dim);
            l.wo = w("attn_output.weight", heads * head_dim, width);
            l.idx_q = w("indexer.attn_q_b.weight", width, idx_dim * idx_heads);
            l.idx_k = w("indexer.attn_k.weight", width, idx_dim);
            l.idx_q_norm = w("indexer.q_norm.weight", width, 1, true);
            l.idx_q_bias = w("indexer.q_norm.bias", width, 1, true);
            l.idx_k_norm = w("indexer.k_norm.weight", idx_dim, 1, true);
            l.idx_k_bias = w("indexer.k_norm.bias", idx_dim, 1, true);
            l.idx_proj = w("indexer.proj.weight", width, idx_heads);
            if (head_dim % wg == 0 && idx_dim % wg == 0 &&
                (draft ? setting("ARCANGEL_MISTRAL5_MTP_KV8", 1, 1) : setting("ARCANGEL_MISTRAL5_KV8", 0, 1))) {
                l.keys8 = memory.device<int8_t>((size_t) context * head_dim);
                l.values8 = memory.device<int8_t>((size_t) context * head_dim);
                l.index_keys8 = memory.device<int8_t>((size_t) context * idx_dim);
                l.key_scales = memory.device<float>((size_t) context * head_dim / 32);
                l.value_scales = memory.device<float>((size_t) context * head_dim / 32);
                l.index_scales = memory.device<float>((size_t) context * idx_dim / 32);
            } else {
                l.keys = memory.device<sycl::half>((size_t) context * head_dim);
                l.values = memory.device<sycl::half>((size_t) context * head_dim);
                l.index_keys = memory.device<sycl::half>((size_t) context * idx_dim);
            }
        }
        if (draft) {
            l.mtp_proj = w("nextn.eh_proj.weight", width * 2, width);
            l.mtp_enorm = w("nextn.enorm.weight", width, 1, true);
            l.mtp_hnorm = w("nextn.hnorm.weight", width, 1, true);
            l.mtp_final = w("nextn.shared_head_norm.weight", width, 1, true);
        }
        if (!l.mlp && !l.expert_hidden) continue;
        if (!draft) l.ffn = connection("hc_ffn");
        l.ffn_norm = w("ffn_norm.weight", width, 1, true);
        if (draft && l.expert_hidden && !l.used) {
            // Draft-only approximation. Keep the shared FFN and let the
            // full target verify the proposal without caching draft experts.
            l.up = w("ffn_up_shexp.weight", width, l.expert_hidden);
            l.down = w("ffn_down_shexp.weight", l.expert_hidden, width);
            l.expert_hidden = 0;
        } else if (l.expert_hidden) {
            ++expert_layers;
            max_expert_ff = std::max(max_expert_ff, l.expert_hidden);
            if (!draft) l.moe_read = w("hc_moe_read.weight", streams, 1, true);
            if (find(prefix + "ffn_pre_exp_norm.weight", draft).tensor)
                l.pre_exp_norm = w("ffn_pre_exp_norm.weight", width, 1, true);
            l.router = w("ffn_gate_inp.weight", width, n_experts);
            if (const auto * host = find(prefix + "ffn_gate_inp.weight", draft).tensor;
                host->type == q::F32 && router_fits(reinterpret_cast<const float *>(host->data), n_experts, width)) {
                auto * packed = memory.device<uint16_t>((size_t) n_experts * width);
                router_pack(queue, l.router.floats(), packed, n_experts, width);
                queue.wait_and_throw();
                l.router_tiles = packed;
            }
            l.bias = w("exp_probs_b.bias", n_experts, 1, true);
            l.project_in = w("ffn_latent_down.weight", width, latent);
            l.project_out = w("ffn_latent_up.weight", latent, width);
            l.routed_norm = w("ffn_routed_norm.weight", latent, 1, true);
            l.expert_up = find(prefix + "ffn_up_exps.weight", draft);
            l.expert_down = find(prefix + "ffn_down_exps.weight", draft);
            if (hot_file && !draft) {
                l.cold_up = find(prefix + "ffn_up_exps_cold.weight", false);
                l.cold_down = find(prefix + "ffn_down_exps_cold.weight", false);
                l.cold_up.first = l.cold_down.first = hot_file;
                for (auto [h, c] : {std::pair{l.expert_up, l.cold_up}, std::pair{l.expert_down, l.cold_down}})
                    if (!h.tensor || !c.tensor || c.tensor->ne[0] != h.tensor->ne[0] || c.tensor->ne[1] != h.tensor->ne[1] ||
                        h.tensor->ne[2] != hot_file || c.tensor->ne[2] != n_experts - hot_file || !q::shape(c.tensor->type).elems)
                        throw std::runtime_error("mistral5: invalid hybrid experts in " + prefix);
            } else if (!cold_files.empty() && !draft) {
                for (const auto & f : cold_files) {
                    if (const auto * t = f->tensor(prefix + "ffn_up_exps.weight")) l.cold_up = {f.get(), t};
                    if (const auto * t = f->tensor(prefix + "ffn_down_exps.weight")) l.cold_down = {f.get(), t};
                }
                for (auto [hot, cold] : {std::pair{l.expert_up, l.cold_up}, std::pair{l.expert_down, l.cold_down}})
                    if (!hot.tensor || !cold.tensor || cold.tensor->ne[0] != hot.tensor->ne[0] ||
                        cold.tensor->ne[1] != hot.tensor->ne[1] || cold.tensor->ne[2] != hot.tensor->ne[2] ||
                        !q::shape(cold.tensor->type).elems)
                        throw std::runtime_error("mistral5: the cold-expert GGUF does not match " + prefix + "experts");
            }
            for (bool is_up : {true, false}) {
                const auto * t = (is_up ? l.expert_up : l.expert_down).tensor;
                if (!t || t->ne[0] != (is_up ? latent : l.expert_hidden) ||
                    t->ne[1] != (is_up ? l.expert_hidden : latent) ||
                    t->ne[2] != (hot_file && !draft ? hot_file : n_experts) || t->ne[3] != 1 ||
                    (t->type == q::MXFP4 && t->ne[0] % 64))
                    throw std::runtime_error("mistral5: invalid routed expert tensor in " + prefix);
            }
            l.up = w("ffn_up_shexp.weight", width, l.expert_hidden);
            l.down = w("ffn_down_shexp.weight", l.expert_hidden, width);
        } else {
            l.up = w("ffn_up.weight", width, l.mlp);
            l.down = w("ffn_down.weight", l.mlp, width);
        }
        max_ff = std::max(max_ff, l.up.rows);
    }

    for (int il = 0, n = 0; il < depth; ++il)
        if (layers[il].recurrent) layers[il].ordinal = n++;
    const bool iq2 = std::any_of(layers.begin(), layers.end(), [](const Layer & l) {
        return l.expert_hidden && l.expert_up.tensor->type == q::IQ2_XXS;
    });
    // Larger chunks amortize expert uploads. Leave space for the working set on a busy card.
    const bool hybrid = hot_file || !cold_files.empty();
    const size_t available = describe(queue.get_device()).free_bytes;
    const bool converts = setting("ARCANGEL_MISTRAL5_MIXED", 0, 1) && !hybrid;
    const char * routes_file = getenv("ARCANGEL_MISTRAL5_PROFILE");
    const bool can_stream = early_route && ((iq2 && !converts) || hybrid) && (hot_file || (routes_file && *routes_file)) &&
        setting("ARCANGEL_MISTRAL5_COPY_QUEUE", 1, 1) && setting("ARCANGEL_MISTRAL5_PRELOAD", 1, 1) &&
        setting("ARCANGEL_MISTRAL5_STREAM", 1, 1);
    // Streamed experts are read once a chunk, however many tokens it holds.
    const int preferred = !(iq2 || hybrid) ? 512 : available >= 5632 * mib ? (can_stream ? 8192 : 4096)
                          : available >= 4096 * mib ? 2048 : 512;
    if (batch <= 0) batch = setting("ARCANGEL_MISTRAL5_CHUNK", preferred, 16384);
    batch = std::clamp(batch, 1, std::min(context, can_stream ? 16384 : 8192));
    part = can_stream ? std::min(batch, std::max(setting("ARCANGEL_MISTRAL5_PART", 4096, 8192), 512)) : batch;
    // Decode from one cache shared by the layers: the CPU runs what is not in VRAM, from RAM.
    const auto cpu_runs = [](const Layer & l) {
        return CpuExperts::supports(l.expert_up.tensor->type, l.expert_down.tensor->type) &&
               (!l.cold_up.tensor || CpuExperts::supports(l.cold_up.tensor->type, l.cold_down.tensor->type));
    };
    const int trunk_moe = (int) std::count_if(layers.begin(), layers.begin() + depth, [](const Layer & l) { return l.expert_hidden; });
    const bool shared = can_stream && batch >= 128 && (hot_file || (routes_file && *routes_file)) && cpu_experts && !cpu_tokens && batch_experts && dp4a_experts &&
                        n_experts == 512 && setting("ARCANGEL_MISTRAL5_PRELOAD", 1, 1) && setting("ARCANGEL_MISTRAL5_STORE", 1, 1) &&
                        std::all_of(layers.begin(), layers.begin() + depth, [&](const Layer & l) { return !l.expert_hidden || cpu_runs(l); });
    // Buffers of a chunk's rows. With the shared store they hold only short chunks; a long one borrows larger ones.
    const bool lends = shared && batch > lend_rows && setting("ARCANGEL_MISTRAL5_LEND", 1, 1);
    const auto sized = [&]<typename T>(T *& buffer, auto && count) {
        const size_t rows = batch, part_rows = part;
        if (!lends) {
            buffer = memory.device<T>(count(rows, part_rows));
            return;
        }
        const size_t own = count(size_t{lend_rows}, size_t{lend_rows});
        buffer = own ? memory.device<T>(own) : nullptr;
        borrowed.push_back({reinterpret_cast<void **>(&buffer), buffer, count(rows, part_rows) * sizeof(T), nullptr});
    };
#ifdef INK_MKL
    if (batch >= 512 && setting("ARCANGEL_MISTRAL5_HALF", iq2 || hybrid, 1)) {
        // Used from 512 rows: only by chunks that borrow.
        sized(panel, [&](size_t batch, size_t) { return batch > lend_rows || !lends ? size_t{36} * 1024 * 1024 : 0; });
        sized(inputs, [&](size_t batch, size_t part) { return batch > lend_rows || !lends ? part * 12288 : 0; });
    }
#endif
    sized(residual, [&](size_t batch, size_t) { return batch * width * streams; });
    sized(x, [&](size_t batch, size_t) { return batch * width; });
    sized(y, [&](size_t batch, size_t) { return batch * width; });
    sized(routed, [&](size_t, size_t part) { return part * width; });
    sized(temp, [&](size_t, size_t part) { return part * width; });
    sized(qkv_q, [&](size_t, size_t part) { return part * std::max(key, heads * head_dim); });
    sized(qkv_k, [&](size_t, size_t part) { return part * std::max(key * steps, head_dim); });
    sized(qkv_v, [&](size_t, size_t part) { return part * std::max(val * steps, head_dim); });
    sized(combined, [&](size_t, size_t part) { return part * std::max(n_experts, idx_dim); });
    sized(alpha, [&](size_t, size_t part) { return part * groups; });
    sized(beta, [&](size_t, size_t part) { return part * groups * steps; });
    sized(gate, [&](size_t, size_t part) { return part * val; });
    sized(idx_q, [&](size_t, size_t part) { return part * idx_dim * idx_heads; });
    sized(idx_weight, [&](size_t, size_t part) { return part * idx_heads; });
    // Limit the indexer scratch to 32 MiB even at million-token context.
    attn_tile = std::min({batch, 64, std::max(1, (1 << 23) / context)});
    idx_scores = memory.device<float>((size_t) attn_tile * context);
#ifdef INK_MKL
    const int limit = setting("ARCANGEL_MISTRAL5_GEMM_LIMIT", 16384, 16384);
    if (limit && batch >= 64 && top_k <= 4096 && idx_heads <= heads) {
        gemm_limit = std::min(context, limit);
        const size_t size = (size_t) gemm_limit * head_dim;
        dense_index = memory.device<float>((size_t) gemm_limit * idx_dim);
        dense_keys = memory.device<float>(size);
        dense_values = memory.device<float>(size);
        if (context > gemm_limit) {
            window_mass = memory.device<float>((size_t) attn_tile * heads * 2);
            used_keys = memory.device<int32_t>(context);
            used_at = memory.device<int32_t>(context);
            used_count = memory.host<int32_t>(1);
        }
    }
#endif
    attn_scores = memory.device<float>((size_t) attn_tile * heads * std::max(gemm_limit, std::min(top_k, context)));
    sized(wide, [&](size_t, size_t part) { return part * std::max({max_ff, val, heads * head_dim}); });
    output_device = memory.device<float>((size_t) std::min(batch, head_tile) * vocab);
    draft_pick = memory.host<int32_t>(max_copy);
    draft_sure = memory.host<float>(1);
    sized(route_logits, [&](size_t, size_t part) { return part * n_experts; });
    predict_logits = memory.device<float>((size_t) n_experts);
    guess_rank.allocate(memory, (size_t) n_experts * fast_check);
    sized(latent_in, [&](size_t batch, size_t) { return batch * latent; });
    sized(latent_out, [&](size_t, size_t part) { return part * latent; });
    if (cpu_tokens) cpu_experts = 0;
    if (cpu_experts) {
        const size_t rows = (size_t) std::min(batch, fast_check) * latent;
        cpu_x.allocate(memory, rows);
        cpu_y.allocate(memory, rows);
        cpu_out = memory.device<float>(rows);
        cpu_pool = std::make_unique<CpuExperts>();
    }
    // A prefill reuses up to one chunk of hidden rows per expert group.
    // Only short checks need all routed hidden rows simultaneously.
    const size_t check_rows = (size_t) std::min(batch, fast_check) * n_used;
    // A group holds two parts of FP16 rows, or all of one expert's.
    sized(expert_up, [&](size_t batch, size_t part) { return std::max({part, (batch + 1) / 2 + 4, check_rows}) * max_expert_ff; });
    // Every expert's rows start at a multiple of 8, and a group holds at least one whole expert's.
    constexpr int align = ExpertGroup::row_align;
    const bool tiled = batch > 1 && latent % 256 == 0 && max_expert_ff % 256 == 0;
    sized(expert_down, [&](size_t batch, size_t) {
        const size_t rows = batch * n_used + (size_t) (align - 1) * std::min((size_t) n_experts, batch * n_used);
        return tiled ? std::max((rows + 1) / 2, check_rows) * latent : batch * n_used * latent;
    });
    if (tiled) {
        const auto rows_for = [](int batch, int part) { return std::max(2 * part, (batch + align - 1) / align * align); };
        lent_group_rows = rows_for(batch, part);
        own_group_rows = group_rows = lends ? rows_for(lend_rows, lend_rows) : lent_group_rows;
        group_hidden = reinterpret_cast<sycl::half *>(expert_up);
        group_out = reinterpret_cast<sycl::half *>(expert_down);
        sized(group_in, [&](size_t batch, size_t part) { return (size_t) rows_for((int) batch, (int) part) * latent; });
        host_rows.allocate(memory, (size_t) batch * n_used);
        sized(expert_rows, [&](size_t batch, size_t) { return batch * n_used; });
    }
    sized(route_weights, [&](size_t batch, size_t) { return batch * n_used; });
    const size_t selected = (size_t) attn_tile * std::min(top_k, context);  // sparse attention's keys
    sized(indices, [&](size_t batch, size_t) { return std::max(selected, batch); });
    sized(expert_inputs, [&](size_t batch, size_t) { return batch * n_used; });
    sized(expert_outputs, [&](size_t batch, size_t) { return batch * n_used; });
    expert_ptrs = memory.device<const uint8_t *>((size_t) 4 * fast_check * n_used);
    host_ptrs.allocate(memory, (size_t) 4 * fast_check * n_used);
    rank_weights.resize((size_t) fast_check * n_used);
    host_map.allocate(memory, (size_t) fast_check * n_used);
    expert_map = memory.device<int32_t>((size_t) fast_check * n_used);
    latent_q = memory.device<int8_t>(latent);
    latent_d = memory.device<float>(latent / 32);
    hidden_q = memory.device<int8_t>((size_t) n_used * max_expert_ff);
    hidden_d = memory.device<float>((size_t) n_used * max_expert_ff / 32);
    if (batch > 1) {
        chunk_q = memory.device<int8_t>(check_rows * latent);
        chunk_d = memory.device<float>(check_rows * latent / 32);
        chunk_hq = memory.device<int8_t>(check_rows * max_expert_ff);
        chunk_hd = memory.device<float>(check_rows * max_expert_ff / 32);
    }
    if (use_mtp) {
        mtp_input = memory.device<float>((size_t) batch * width * 2);
        mtp_hidden = memory.device<float>((size_t) batch * width);
        next_hidden = memory.device<float>(width);
        saved_hidden = memory.device<float>(width);
        draft_hidden = memory.device<float>(width);
        queue.memset(next_hidden, 0, (size_t) width * sizeof(float));
    }
    logits.resize(vocab);
    embed_ring.allocate(memory, 2 * (size_t) std::max(batch, 256) * embedding.stride);
    host_routes.allocate(memory, (size_t) batch * n_experts);
    host_rank.allocate(memory, (size_t) batch * n_experts);
    if (cpu_tokens) {
        host_latent.resize((size_t) batch * latent);
        host_parts.resize((size_t) batch * n_used * latent);
    }
    host_weights.allocate(memory, (size_t) batch * n_used);
    host_indices.resize(n_experts);
    input_rows.allocate(memory, (size_t) batch * n_used);
    output_rows.allocate(memory, (size_t) batch * n_used);

    if (const char * p = getenv("ARCANGEL_MISTRAL5_TRACE")) profile_output = p;
    if (const char * p = getenv("ARCANGEL_MISTRAL5_ROUTES"); p && *p) routes_log = std::fopen(p, "a");
    route_counts.resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i)
        if (layers[i].expert_hidden) route_counts[i].resize(n_experts);
    auto profile = route_counts;
    const char * profile_env = getenv("ARCANGEL_MISTRAL5_PROFILE");
    bool have_profile = profile_env && *profile_env;
    if (have_profile) load_profile(profile_env, profile);
    if (hot_file) {
        // The file's experts are renumbered: a profile in the original numbering is permuted, else the
        // file's own is used.
        const auto & f = *files.front();
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].expert_hidden || (int) il >= depth) continue;
            const auto * ids = f.find("arcangel.hybrid.expert_ids." + std::to_string(il));
            const auto * counts = f.find("arcangel.routes." + std::to_string(il));
            if (!ids || !counts || ids->arr.size() != (size_t) n_experts || counts->arr.size() != (size_t) n_experts)
                throw std::runtime_error("mistral5: hybrid GGUF without its routing order for layer " + std::to_string(il));
            std::vector<uint64_t> renumbered(n_experts);
            for (int e = 0; e < n_experts; ++e) {
                const auto id = ids->arr[e].as_int();
                if (id < 0 || id >= n_experts) throw std::runtime_error("mistral5: invalid hybrid expert order");
                renumbered[e] = have_profile ? profile[il][id] : (uint64_t) counts->arr[e].as_int();
            }
            profile[il] = std::move(renumbered);
        }
        have_profile = true;
    }
    const bool mixed = setting("ARCANGEL_MISTRAL5_MIXED", 0, 1) || !cold_files.empty() || hot_file;
    const bool l_cold = !cold_files.empty() || hot_file;  // cold experts in their own tensors
    mixed_experts = mixed;
    // Hybrid default: the 51 most routed experts a layer from the larger file (the measured quality / speed point).
    const int hot_default = !have_profile ? 0 : hot_file ? hot_file : !cold_files.empty() ? std::min(51, n_experts) : n_experts / 5;
    const int hot = setting("ARCANGEL_MISTRAL5_HOT_EXPERTS", hot_default, n_experts);
    if (hot_file && hot != hot_file)
        throw std::runtime_error("mistral5: this hybrid GGUF has " + std::to_string(hot_file) +
                                 " hot experts a layer; unset ARCANGEL_MISTRAL5_HOT_EXPERTS or match it");
    if (mixed && hot && !have_profile)
        throw std::runtime_error("mistral5: preserving hot expert precision requires ARCANGEL_MISTRAL5_PROFILE");
    const size_t free = describe(queue.get_device()).free_bytes;
    const size_t stream_mb = can_stream && batch >= 128 ? setting("ARCANGEL_MISTRAL5_STREAM_MB", 256, 4096) : 0;
    const int auto_vram = expert_gpu_mb(free / mib, stream_mb);
    if (!auto_vram && !getenv("ARCANGEL_MISTRAL5_GPU_MB"))
        throw std::runtime_error("mistral5: insufficient free VRAM for desktop headroom; close GPU applications or lower the context");
    const size_t vram = (size_t) setting("ARCANGEL_MISTRAL5_GPU_MB", auto_vram, 131072) * mib;
    // Each layer's expert sizes: all native, or a hybrid's hot experts plus its cold file's.
    std::vector<ExpertSlots> slots(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & l = layers[i];
        if (!l.expert_hidden) continue;
        const size_t native = (l.expert_up.tensor->n_bytes + l.expert_down.tensor->n_bytes) / l.expert_up.tensor->ne[2];
        slots[i] = {native, native, (size_t) n_experts};
        if (l.cold_up.tensor)
            slots[i] = {native, (l.cold_up.tensor->n_bytes + l.cold_down.tensor->n_bytes) / l.cold_up.tensor->ne[2],
                        (size_t) hot};
    }
    // RAM tier: every expert when it fits, leaving 4 GiB of the memory available now to the rest of the system.
    const auto every = expert_ram_all(slots, (size_t) n_experts);
    size_t all_experts = 0;
    for (const auto & b : every) all_experts += b[0] + b[1];
    const size_t headroom = 4096 * mib, avail = available_memory();
    const size_t auto_ram = std::clamp(std::min(all_experts + 64 * mib, avail > headroom ? avail - headroom : 0),
                                       2048 * mib, std::max(all_experts + 64 * mib, 2048 * mib));
    const size_t ram = (size_t) setting("ARCANGEL_MISTRAL5_RAM_MB", (int) (auto_ram / mib), 524288) * mib;
    if (shared) {
        // A unit holds a layer's common 2-bit expert and half an MXFP4 one.
        const auto one = [](const ExpertTensor & u, const ExpertTensor & d) {
            return (u.tensor->n_bytes / u.tensor->ne[2] + d.tensor->n_bytes / d.tensor->ne[2] + 4095) / 4096 * 4096;
        };
        const auto common = [&](const Layer & l) { return l.cold_up.tensor ? one(l.cold_up, l.cold_down) : one(l.expert_up, l.expert_down); };
        size_t native = 0, smallest = SIZE_MAX, largest = 0;
        int first = 0, n_moe = 0;
        for (int i = 0; i < depth; ++i) if (layers[i].expert_hidden) {
            const auto & l = layers[i];
            native = std::max(native, one(l.expert_up, l.expert_down));
            if (common(l) < smallest) smallest = common(l), common_down = (l.cold_up.tensor ? l.cold_down : l.expert_down).tensor->type;
        }
        const auto unit_of = [&](size_t s) { return std::max(s, native > s ? (native + 1) / 2 : 0); };
        const size_t unit = unit_of(smallest);
        // The first MoE layers (two in every GGUF so far) may have larger 2-bit experts, which would take two units.
        for (int i = 0; i < depth; ++i) if (layers[i].expert_hidden) {
            if (common(layers[i]) > unit && first == n_moe) ++first, largest = std::max(largest, common(layers[i]));
            ++n_moe;
        }
        size_t dev = vram / expert_layers * trunk_moe, host = ram / expert_layers * trunk_moe;
        if (first && first <= seen_layers && first < n_moe) {
            const size_t all = (size_t) first * n_experts * unit_of(largest);
            const size_t d2 = std::min(all, dev / 1000 * 150), h2 = std::min(all, host / 1000 * 100);
            store2 = std::make_unique<ExpertStore>(queue, unit_of(largest), d2, h2, first);
            dev -= d2, host -= h2;
        }
        store = std::make_unique<ExpertStore>(queue, unit, dev, host);
        if (use_mtp && layers.back().expert_hidden &&
            CpuExperts::supports(layers.back().expert_up.tensor->type, layers.back().expert_down.tensor->type)) {
            const auto & l = layers.back();
            const size_t each = one(l.expert_up, l.expert_down), all = each * n_experts;
            store3 = std::make_unique<ExpertStore>(queue, (each / 2 + 4095) / 4096 * 4096, std::min(all, vram / expert_layers), std::min(all, ram / 1000 * 90), -1);
        }
        std::vector<size_t> sizes;
        for (const auto & b : borrowed) sizes.push_back(b.bytes);
        const auto lent = store->reserve(sizes);
        if (lent.empty() && lends) {  // a nearly full card
            batch = part = lend_rows - 1;
            borrowed.clear();
        }
        for (size_t i = 0; i < lent.size(); ++i) borrowed[i].lent = lent[i];
    }
    std::vector<size_t> host_budget(layers.size(), expert_layers ? ram / expert_layers : 0);
    std::vector<size_t> native_host(layers.size(), SIZE_MAX);
    const auto assign = [&](const std::vector<std::array<size_t, 2>> & budgets) {
        for (size_t i = 0; i < layers.size(); ++i) {
            host_budget[i] = budgets[i][0] + budgets[i][1];
            if (layers[i].cold_up.tensor) native_host[i] = budgets[i][0];
        }
    };
    if (ram >= all_experts) {
        assign(every);
    } else if ((!mixed || (l_cold && hot)) && have_profile && setting("ARCANGEL_MISTRAL5_BALANCE", 1, 1)) {
        // Share RAM by routing spread: native IQ2 experts, or a hybrid's hot experts plus its cold file's.
        assign(expert_ram_budgets(slots, profile, ram, vram / expert_layers));
    }
    size_t expert_vram = 0, expert_ram = 0, ram_slots = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto & l = layers[i];
        if (l.expert_hidden && store && (int) i < depth) {
            l.experts = std::make_unique<ExpertCache>(queue, l.expert_up, l.expert_down, profile[i], hot, l.cold_up, l.cold_down,
                                                     l.used, larger(l) ? *store2 : *store);
        } else if (l.expert_hidden && store3) {
            l.experts = std::make_unique<ExpertCache>(queue, l.expert_up, l.expert_down, profile[i], hot, l.cold_up, l.cold_down, l.used, *store3);
        } else if (l.expert_hidden) {
            // The MTP block beside a store keeps its own format: its uploads go to a queue that only copies.
            l.experts = std::make_unique<ExpertCache>(queue, l.expert_up, l.expert_down, vram / expert_layers,
                                                     host_budget[i], profile[i], hot, mixed && !store, l.cold_up, l.cold_down,
                                                     native_host[i], l.used);
            expert_vram += l.experts->device_bytes();
            expert_ram += l.experts->host_bytes();
            ram_slots += l.experts->host_slots();
        }
    }
    if (!store)
        std::fprintf(stderr, "mistral5: RAM slots for %zu of %zu experts\n", ram_slots, (size_t) expert_layers * n_experts);
    if (store) {
        expert_vram += store->device_bytes() + (store2 ? store2->device_bytes() : 0);
        expert_ram += store->host_bytes() + (store2 ? store2->host_bytes() : 0);
    }
    queue.wait_and_throw();
    bool copy_engine = false;
    if (early_route && setting("ARCANGEL_MISTRAL5_COPY_QUEUE", 1, 1)) {
        const bool profiled = queue.has_property<sycl::property::queue::enable_profiling>();
        if (store && !profiled) copy_q = make_copy_queue(queue);
        copy_engine = copy_q.has_value();
        if (!copy_q)
            copy_q.emplace(queue.get_context(), queue.get_device(),
                           profiled ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
                                    : sycl::property_list{sycl::property::queue::in_order{}});
    }
    const bool preload = setting("ARCANGEL_MISTRAL5_PRELOAD", 1, 1);
    if (can_stream && batch >= 128) {
        const size_t bytes = stream_mb * mib;
        const size_t host = (size_t) setting("ARCANGEL_MISTRAL5_STREAM_HOST_MB", 128, 4096) * mib;
        readers.stream_buffers(&*copy_q, memory.device<uint8_t>(bytes), bytes, memory.host<uint8_t>(host), host,
                               setting("ARCANGEL_MISTRAL5_STREAM_BANKS", 8, 64));
        streaming = true;
    }
    // Opt in only: under eviction, GPU waits on the host can block the very submission needed to release them.
    // Swaps within VRAM must not wait behind the kernels that wait for them: only with the copy engine's own queue.
    if (copy_engine && async_route && latent % 32 == 0 && latent >= 4 * n_used && setting("ARCANGEL_MISTRAL5_AHEAD", 0, 1) &&
        std::all_of(layers.begin(), layers.begin() + depth, [&](const Layer & l) {
            const auto known = [](const ExpertTensor & t) { return !t.tensor || expert_kernel_supported(t.tensor->type); };
            return !l.expert_hidden || (l.expert_hidden % 32 == 0 && known(l.expert_up) && known(l.expert_down) && known(l.cold_up) && known(l.cold_down));
        })) {
        events = std::make_unique<HostEvents>(queue, 2 * depth);
        static_assert(4 * fast_check * 10 * sizeof(void *) <= window_mix);
        window = std::make_unique<HostWindow>(queue, window_sum + (size_t) fast_check * latent * sizeof(float));
        if (!events->ok()) events.reset();
        if (events && n_used == 10 && store2) {
            int n = 0;
            for (int i = 0; i < depth && n < seen_layers; ++i) if (layers[i].experts) seen_at[n++] = i;
            std::array<std::array<int16_t, 10>, seen_layers> none;
            for (auto & x : none) x.fill(-1);
            if (n == seen_layers) seen.assign(vocab, none);
        }
    }
    if (early_route && async_route) route_job.worker = std::thread([this] { route_job.run(); });
    if (preload) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t bytes = 0;
        for (auto & l : layers)
            if (l.experts && !l.experts->stored()) bytes += l.experts->preload(readers);
        if (store3) bytes += store3->preload(readers);
        if (store2) bytes += store2->preload(readers);
        if (store) bytes += store->preload(readers);
        std::fprintf(stderr, "mistral5: preloaded %zu MiB of experts into RAM in %.1f s\n", bytes / mib,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    files.front()->will_need(embedding.data, (size_t) vocab * embedding.stride);
    if (exact_output.data) files.front()->will_need(exact_output.data, (size_t) vocab * exact_output.stride);
    std::fprintf(stderr, "mistral5: %d trunk layers, %zu MiB expert VRAM, %zu MiB pinned expert RAM, MTP %s%s",
                 depth, expert_vram / mib, expert_ram / mib, use_mtp ? "on" : "off", hot_file ? ", hybrid GGUF" : !cold_files.empty() ? ", cold experts from a second GGUF" : mixed ? ", 2-bit cold experts" : "");
    const int kv8_layers = std::count_if(layers.begin(), layers.end(), [](const auto & l) { return l.keys8 != nullptr; });
    if (kv8_layers) std::fprintf(stderr, ", 8-bit KV on %d attention layers", kv8_layers);
    if (draft_output.data) std::fprintf(stderr, ", 4-bit MTP output head");
    if (dense4) std::fprintf(stderr, ", 4-bit dense (-%zu MiB)", dense_saved / mib);
    std::fprintf(stderr, "\n");
}

void Engine::Impl::read_connection(float * dst, const Weight & read, const Weight & norm, const float * source, int count) {
    // The stream mix and its RMS norm in one launch (the same arithmetic as the two kernels, in the same order).
    const auto * rw = read.floats();
    const auto * nw = norm.floats();
    const int n = width;
    const float epsilon = eps;
    queue.parallel_for(sycl::nd_range<1>((size_t) count * conn_wg, conn_wg), [=](sycl::nd_item<1> it) {
        const size_t start = it.get_group(0) * n;
        const int lane = it.get_local_id(0);
        float sum = 0;
        for (int i = lane; i < n; i += conn_wg) {
            const auto * row = source + (start + i) * streams;
            const float v = row[0] * rw[0] + row[1] * rw[1] + row[2] * rw[2];
            dst[start + i] = v;
            sum += v * v;
        }
        const float scale = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / n + epsilon);
        for (int i = lane; i < n; i += conn_wg) dst[start + i] = dst[start + i] * scale * (nw ? nw[i] : 1.0f);
    });
}

void Engine::Impl::write_connection(const Connection & c, const float * update, int count) {
    const auto * mix = c.mix.floats();
    const auto * write = c.write.floats();
    auto * out = residual;
    queue.parallel_for(sycl::range<1>((size_t) count * width), [=](sycl::id<1> i) {
        auto * row = out + i[0] * streams;
        const float a = row[0], b = row[1], c = row[2], u = update[i];
        for (int j = 0; j < streams; ++j)
            row[j] = a * mix[3 * j] + b * mix[3 * j + 1] + c * mix[3 * j + 2] + u * write[j];
    });
}

// The same lane owns a residual row through the write and the next read.
// Preserve the RMS reduction layout while saving a separate kernel launch.
void Engine::Impl::write_read(const Connection & c, const Weight & read, const Weight & norm, int count) {
    const auto * mix = c.mix.floats(), * write = c.write.floats();
    const auto * rw = read.floats(), * nw = norm.floats();
    const int n = width;
    const float epsilon = eps;
    auto * out = residual, * dst = x;
    const auto * update = y;
    queue.parallel_for(sycl::nd_range<1>((size_t) count * conn_wg, conn_wg), [=](sycl::nd_item<1> it) {
        const int lane = it.get_local_id(0), start = it.get_group(0) * n;
        float sum = 0;
        for (int i = start + lane; i < start + n; i += conn_wg) {
            auto * row = out + i * streams;
            const float a = row[0], b = row[1], c = row[2], u = update[i];
            for (int j = 0; j < streams; ++j)
                row[j] = a * mix[3 * j] + b * mix[3 * j + 1] + c * mix[3 * j + 2] + u * write[j];
            const float v = row[0] * rw[0] + row[1] * rw[1] + row[2] * rw[2];
            dst[i] = v;
            sum += v * v;
        }
        const float scale = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / n + epsilon);
        for (int i = start + lane; i < start + n; i += conn_wg) dst[i] = dst[i] * scale * (nw ? nw[i - start] : 1.0f);
    });
}

const uint8_t * Engine::Impl::embed_rows(const int32_t * tokens, int count) {
    const int half = (int) (embed_ring.n / embedding.stride / 2);
    if (count > half) throw std::runtime_error("mistral5: more tokens than a chunk");
    if (embed_at + count > half) {
        embed_done[embed_half] = queue.ext_oneapi_submit_barrier();
        embed_half ^= 1, embed_at = 0;
        if (embed_done[embed_half]) embed_done[embed_half]->wait_and_throw();
    }
    // A prompt's rows that left the file cache come back together instead of one fault at a time.
    if (count > 8) for (int i = 0; i < count; ++i)
        files.front()->will_need(embedding.data + (size_t) tokens[i] * embedding.stride, embedding.stride);
    auto * rows = embed_ring.p + (size_t) (embed_half * half + std::exchange(embed_at, embed_at + count)) * embedding.stride;
    for (int i = 0; i < count; ++i)
        std::memcpy(rows + (size_t) i * embedding.stride, embedding.data + (size_t) tokens[i] * embedding.stride, embedding.stride);
    return rows;
}

void Engine::Impl::embed(const int32_t * tokens, int count, float * out) {
    q::dequantize(queue, embedding.type, embed_rows(tokens, count), out, (int64_t) count * width);
}

void Engine::Impl::project(const Weight & w, const float * src, float * dst, int count, int * prepared_cols) {
#ifdef INK_MKL
    const int n = w.cols, m = w.rows;
    if (panel && count >= 512 && w.aux && n <= 12288 && m >= 512 && (size_t) m * n <= 36 * 1024 * 1024) {
        using namespace oneapi::mkl;
        auto * a = inputs, * b = panel;
        const auto * data = w.data, * aux = w.aux;
        const bool iq4 = w.type == iq4r_type;
        if (w.type == linear4_type) linear4_unpack(queue, data, aux, b, m, n);
        else queue.parallel_for(sycl::range<1>((size_t) m * n / 32), [=](sycl::id<1> i) {
            const size_t block = i[0];
            if (iq4) {
                const auto & values = tables::kvalues_iq4nl;
                const auto * mt = aux + 8 * (block / 8);
                const int c = block % 8;
                const uint32_t sh = *(const uint16_t *)(mt + 2);
                const int ls = ((mt[4 + c / 2] >> (4 * (c % 2))) & 15) | (((sh >> (2 * c)) & 3) << 4);
                const float scale = q::f16(mt) * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = data[block * 16 + j];
                    b[block * 32 + j] = scale * values[v & 15];
                    b[block * 32 + j + 16] = scale * values[v >> 4];
                }
            } else {
                const float scale = q::f16(aux + block * 2);
                for (int j = 0; j < 32; ++j) b[block * 32 + j] = scale * (int8_t) data[block * 32 + j];
            }
        });
        if (!prepared_cols || *prepared_cols != n) {
            queue.parallel_for(sycl::range<1>((size_t) count * n), [=](sycl::id<1> i) { a[i] = src[i]; });
            if (prepared_cols) *prepared_cols = n;
        }
        blas::row_major::gemm(queue, transpose::nontrans, transpose::trans, count, m, n,
                              1.0f, a, n, b, n, 0.0f, dst, m);
        return;
    }
#endif
    mul(queue, w, src, dst, count);
}

void Engine::Impl::projections(std::initializer_list<std::pair<const Weight *, float *>> list, const float * src, int count,
                               Steps * steps) {
    if (!panel || count < 512) {
        if (!steps) return mul_many(queue, list, src, count);
        const std::vector<std::pair<const Weight *, float *>> all(list);
        return step(steps, [=, this] { for (const auto & [w, dst] : all) mul(queue, *w, src, dst, count); });
    }
    // The projections share their input, so convert it once per set.
    auto prepared = std::make_shared<int>(0);
    for (const auto & [w, dst] : list) step(steps, [=, this] { project(*w, src, dst, count, prepared.get()); });
}

void Engine::Impl::delta(Layer & l, int count, Steps * steps_out) {
    const int groups_count = groups, key = groups * key_width, val = groups * value_width;
    const int channels = key + steps * (key + val);
    projections({{&l.wq, qkv_q}, {&l.wk, qkv_k}, {&l.wv, qkv_v}, {&l.alpha, alpha}, {&l.beta, beta}, {&l.gate, gate}},
             x, count, steps_out);

    auto * history = l.history;
    // Where each token's state goes: in place, or on through the ring.
    const bool record = recording;
    std::array<float *, fast_check> next_history{}, next_state{};
    if (record) for (int t = 0; t < count; ++t) {
        const size_t slot = (state_slot + 1 + t) % state_slots;
        next_history[t] = l.histories + slot * history_len;
        next_state[t] = l.states + slot * state_len;
    }
    const auto * conv = l.conv.floats();
    auto * q = qkv_q, * k = qkv_k, * v = qkv_v;
    step(steps_out, [=, this] {
    queue.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> i) {
        const int c = (int) i[0];
        auto * h = history + c * (conv_width - 1);
        const auto * w = conv + c * conv_width;
        float a = h[0], b = h[1], d = h[2];
        // A lane owns a whole channel, so its input can be overwritten
        // once captured in the rolling history.
        const bool query = c < key, value = c >= key * (1 + steps);
        auto * channel = query ? q + c : value ? v + (c - key * (1 + steps)) : k + (c - key);
        const int stride = query ? key : value ? val * steps : key * steps;
        for (int t = 0; t < count; ++t) {
            const float e = channel[t * stride];
            const float z = a * w[0] + b * w[1] + d * w[2] + e * w[3];
            channel[t * stride] = z / (1.0f + sycl::exp(-z));
            a = b;
            b = d;
            d = e;
            if (record) {
                auto * dst = next_history[t] + c * (conv_width - 1);
                dst[0] = a; dst[1] = b; dst[2] = d;
            }
        }
        if (!record) { h[0] = a; h[1] = b; h[2] = d; }
    });

    queue.parallel_for(sycl::nd_range<1>((size_t) count * key * (steps + 1), key_width), [=](sycl::nd_item<1> it) {
        const int row = it.get_group(0), t = row / (groups_count * (steps + 1)), h = row % (groups_count * (steps + 1));
        auto * head = h < groups_count ? q + (size_t) t * key + h * key_width
                                      : k + (size_t) t * key * steps + (h - groups_count) * key_width;
        const float z = head[it.get_local_id(0)];
        const float sum = sycl::reduce_over_group(it.get_group(), z * z, sycl::plus<float>());
        head[it.get_local_id(0)] = z * sycl::rsqrt(sum + 1e-6f);
    });
    });

    auto * state = l.state;
    const auto * aa = alpha, * bb = beta, * g = gate, * decay = l.decay.floats(), * dt = l.dt.floats();
    const float min_decay = decay_min;
    auto * out = wide;
    auto recurrent = [=, this] {
        constexpr int lanes = key_width, elements = 1;
        queue.parallel_for(sycl::nd_range<1>((size_t) val * lanes, lanes), [=](sycl::nd_item<1> it)
                           [[sycl::reqd_sub_group_size(32)]] {
            const int column = it.get_group(0), h = column / value_width, i = it.get_local_id(0);
            const size_t state_idx = (size_t) column * key_width + i;
            float s[elements];
            for (int j = 0; j < elements; ++j) s[j] = state[state_idx + j * lanes];
            auto reduce = [&](float v) { return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()); };
            for (int t = 0; t < count; ++t) {
                const auto * row = q + (size_t) t * key;
                const float a = aa[t * groups_count + h] + dt[h];
                const float softplus = sycl::fmax(a, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(a)));
                const float factor = sycl::exp(sycl::fmax(min_decay, decay[h] * softplus));
                for (auto & v : s) v *= factor;
                for (int st = 0; st < steps; ++st) {
                    const auto * kv = k + (size_t) (t * steps + st) * key + h * key_width + i;
                    const float vv = v[(size_t) (t * steps + st) * val + column];
                    const float b = bb[(t * steps + st) * groups_count + h];
                    float dot = 0;
                    for (int j = 0; j < elements; ++j) dot += s[j] * kv[j * lanes];
                    const float error = vv - reduce(dot);
                    for (int j = 0; j < elements; ++j) s[j] += kv[j * lanes] * error / (1.0f + sycl::exp(-b));
                }
                float dot = 0;
                for (int j = 0; j < elements; ++j) {
                    if (record) next_state[t][state_idx + j * lanes] = s[j];
                    dot += s[j] * row[h * key_width + i + j * lanes];
                }
                const float sum = reduce(dot);
                if (i == 0) {
                    const float z = g[t * val + column];
                    out[t * val + column] = sum * sycl::rsqrt((float) key_width) * z / (1.0f + sycl::exp(-z));
                }
            }
            if (!record) for (int j = 0; j < elements; ++j) state[state_idx + j * lanes] = s[j];
        });
    };
    const float epsilon = eps;
    const auto * norm = l.state_norm.floats();
    step(steps_out, [=, this] {
    if (count > fast_check) {
        // The coefficients are shared by a group's value columns: evaluate their activations once, in place.
        auto * a = alpha, * b = beta;
        queue.parallel_for(sycl::range<1>((size_t) count * groups_count), [=](sycl::id<1> i) {
            const int h = i[0] % groups_count;
            const float z = a[i] + dt[h];
            const float softplus = sycl::fmax(z, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(z)));
            a[i] = sycl::exp(sycl::fmax(min_decay, decay[h] * softplus));
        });
        queue.parallel_for(sycl::range<1>((size_t) count * groups_count * steps), [=](sycl::id<1> i) {
            b[i] = 1.0f / (1.0f + sycl::exp(-b[i]));
        });
        recurrent_chunk(queue, {q, k, v, aa, bb, g, state, out, groups_count, count});
    } else recurrent();
    queue.parallel_for(sycl::nd_range<1>((size_t) count * val, value_width), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        const float v = out[i];
        const float sum = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        out[i] = v * sycl::rsqrt(sum / value_width + epsilon) * norm[i % val];
    });
    });
    step(steps_out, [=, this, &l] { project(l.wo, wide, y, count); });
    if (record) l.history = next_history[count - 1], l.state = next_state[count - 1];
}

void Engine::Impl::attention(Layer & l, int count, int pos, bool cache_only) {
    const int d = head_dim, h = heads, id = idx_dim, ih = idx_heads;
    if (cache_only) projections({{&l.wk, qkv_k}, {&l.wv, qkv_v}, {&l.idx_k, combined}}, x, count);
    else projections({{&l.wq, qkv_q}, {&l.wk, qkv_k}, {&l.wv, qkv_v}, {&l.idx_k, combined}}, x, count);
    normalize(queue, combined, combined, l.idx_k_norm.floats(), l.idx_k_bias.floats(), id, count, idx_eps);
    const auto * k = qkv_k, * v = qkv_v, * ix = combined;
    auto * keys = l.keys, * values = l.values, * index_keys = l.index_keys;
    auto * keys8 = l.keys8, * values8 = l.values8, * index_keys8 = l.index_keys8;
    auto * ks = l.key_scales, * vs = l.value_scales, * is = l.index_scales;
    const bool kv8 = keys8 != nullptr;
    if (kv8) {
        // Per-block scales limit error while keeping the cache compact.
        const int kd = d / 32, ki = id / 32, blocks = 2 * kd + ki;
        queue.parallel_for(sycl::nd_range<1>((size_t) count * blocks * 32, 32), [=](sycl::nd_item<1> it) {
            const int group = it.get_group(0), lane = it.get_local_id(0);
            const int row = group / blocks, which = group % blocks;
            const bool key = which < kd, value = which >= kd && which < 2 * kd;
            const int block = key ? which : value ? which - kd : which - 2 * kd;
            const int dim = (key || value) ? d : id;
            const int col = block * 32 + lane;
            const float item = (key ? k : value ? v : ix)[(size_t) row * dim + col];
            const float scale = sycl::reduce_over_group(it.get_group(), sycl::fabs(item), sycl::maximum<float>()) / 127.0f;
            if (!lane) (key ? ks : value ? vs : is)[(size_t) (pos + row) * (dim / 32) + block] = scale;
            (key ? keys8 : value ? values8 : index_keys8)[(size_t) (pos + row) * dim + col] =
                (int8_t) (scale ? sycl::clamp(sycl::rint(item / scale), -127.0f, 127.0f) : 0);
        });
    } else {
        queue.parallel_for(sycl::range<1>((size_t) count * d), [=](sycl::id<1> i) {
            keys[(size_t) pos * d + i[0]] = (sycl::half) k[i];
            values[(size_t) pos * d + i[0]] = (sycl::half) v[i];
        });
        queue.parallel_for(sycl::range<1>((size_t) count * id), [=](sycl::id<1> i) {
            index_keys[(size_t) pos * id + i[0]] = (sycl::half) ix[i];
        });
    }
    if (cache_only) return;

    if (pos + count > top_k) {
        normalize(queue, x, temp, l.idx_q_norm.floats(), l.idx_q_bias.floats(), width, count, idx_eps);
        mul(queue, l.idx_q, temp, idx_q, count);
        mul(queue, l.idx_proj, x, idx_weight, count);
    }
    const auto * query = qkv_q, * iq = idx_q, * iw = idx_weight;
    auto * sel = indices;
    auto * iscores = idx_scores;
    auto * scores = attn_scores;
    auto * attn = wide;
#ifdef INK_MKL
    using namespace oneapi::mkl;
    const bool gemm = dense_keys && count >= 64 && pos < gemm_limit;
    // Expands n keys of the already rounded KV cache to F32: the first ones, or those at the listed positions.
    const auto expand_kv = [&](const int32_t * list, int n) {
        float * dk = dense_keys, * dv = dense_values;
        queue.parallel_for(sycl::range<1>((size_t) n * d), [=](sycl::id<1> i) {
            const size_t at = list ? (size_t) list[i[0] / d] * d + i[0] % d : i[0];
            dk[i] = kv8 ? (float) keys8[at] * ks[at / 32] : (float) keys[at];
            dv[i] = kv8 ? (float) values8[at] * vs[at / 32] : (float) values[at];
        });
    };
    const auto expand_index = [&](int first, int n) {
        float * di = dense_index;
        const size_t from = (size_t) first * id;
        queue.parallel_for(sycl::range<1>((size_t) n * id), [=](sycl::id<1> i) {
            const size_t at = from + i[0];
            di[i] = kv8 ? (float) index_keys8[at] * is[at / 32] : (float) index_keys[at];
        });
    };
    // Scores expanded keys first .. first + n for a tile's queries. Borrows the attention workspace for the heads.
    const auto score_index = [&](int t, int nq, int last, int first, int n) {
        blas::row_major::gemm(queue, transpose::nontrans, transpose::trans, nq * ih, n, id, 1.0f,
                              iq + (size_t) t * ih * id, id, dense_index, id, 0.0f, scores, n);
        queue.parallel_for(sycl::range<1>((size_t) nq * n), [=](sycl::id<1> i) {
            const int row = i[0] / n, p = i[0] % n;
            float sum = 0;
            for (int j = 0; j < ih; ++j)
                sum += sycl::fmax(0.0f, scores[(size_t) (row * ih + j) * n + p]) * iw[(t + row) * ih + j];
            iscores[(size_t) row * last + first + p] = sum;
        });
    };
    if (gemm) {
        // Once for all dense tiles in the chunk.
        const int n = std::min(pos + count, gemm_limit);
        expand_kv(nullptr, n);
        if (pos + count > top_k) expand_index(0, n);
    }
#endif
    for (int t = 0; t < count;) {
        const int seen = pos + t + 1;
        // Keep a tile on one side of the sparse boundary. Each dense row only visits
        // its causal prefix. Sparse rows have individual, position-sorted key lists.
        const bool sparse = seen > top_k;
        const int nq = std::min({attn_tile, count - t, sparse ? attn_tile : top_k - seen + 1});
        const int last = seen + nq - 1;
        const bool rectangular = count >= 64 && last <= gemm_limit;
        const int stride = rectangular ? last : std::min(last, top_k);
        const int span = std::min(seen, top_k);
#ifdef INK_MKL
        if (sparse && count >= 64 && dense_keys && !rectangular) {
            for (int first = 0; first < last; first += gemm_limit) {
                const int n = std::min(gemm_limit, last - first);
                expand_index(first, n);
                score_index(t, nq, last, first, n);
            }
            select_attention_keys(queue, iscores, nq, last, seen, span, sel);
            // Neighbouring queries mostly select the same keys, so only the union is gathered and scored.
            auto * list = used_keys, * at = used_at, * total = used_count;
            queue.fill(at, 0, last);
            queue.parallel_for(sycl::range<1>((size_t) nq * span), [=](sycl::id<1> i) { at[sel[i[0]]] = 1; });
            queue.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
                const int lane = it.get_local_id(0), share = (last + wg - 1) / wg;
                const int from = std::min(lane * share, last), to = std::min(from + share, last);
                int n = 0;
                for (int p = from; p < to; ++p) n += at[p];
                int rank = sycl::exclusive_scan_over_group(it.get_group(), n, sycl::plus<int>());
                if (lane == wg - 1) *total = rank + n;
                for (int p = from; p < to; ++p)
                    if (at[p]) list[rank] = p, at[p] = rank++;
            }).wait();
            const int used = *total;
            queue.fill(iscores, 0.0f, (size_t) nq * used);
            queue.parallel_for(sycl::range<1>((size_t) nq * span), [=](sycl::id<1> i) {
                iscores[i[0] / span * used + at[sel[i[0]]]] = 1.0f;
            });
            // More keys than the workspace holds are visited in windows. The softmax runs on across them, rescaling
            // the sum so far whenever a window brings a larger score.
            auto * mass = window_mass;
            auto * sums = attn + (size_t) t * h * d;
            for (int first = 0; first < used; first += gemm_limit) {
                const int n = std::min(gemm_limit, used - first);
                expand_kv(list + first, n);
                blas::row_major::gemm(queue, transpose::nontrans, transpose::trans, nq * h, n, d,
                                      1.0f / std::sqrt((float) d), query + (size_t) t * h * d, d, dense_keys, d, 0.0f, scores, n);
                queue.parallel_for(sycl::nd_range<1>((size_t) nq * h * wg, wg), [=](sycl::nd_item<1> it) {
                    const int head = it.get_group(0), i = it.get_local_id(0);
                    auto * s = scores + (size_t) head * n;
                    const auto * chosen = iscores + (size_t) (head / h) * used + first;
                    float top = -INFINITY;
                    for (int p = i; p < n; p += wg)
                        if (chosen[p]) top = sycl::fmax(top, s[p]);
                    top = sycl::reduce_over_group(it.get_group(), top, sycl::maximum<float>());
                    const float before = first ? mass[head * 2] : -INFINITY, best = sycl::fmax(before, top);
                    float sum = 0;
                    for (int p = i; p < n; p += wg) {
                        s[p] = chosen[p] ? sycl::exp(s[p] - best) : 0.0f;
                        sum += s[p];
                    }
                    sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                    const float keep = before == best ? 1.0f : sycl::exp(before - best);
                    if (first && keep != 1.0f)
                        for (int c = i; c < d; c += wg) sums[(size_t) head * d + c] *= keep;
                    sycl::group_barrier(it.get_group());
                    if (i) return;
                    mass[head * 2 + 1] = sum + (first ? mass[head * 2 + 1] * keep : 0.0f);
                    mass[head * 2] = best;
                });
                blas::row_major::gemm(queue, transpose::nontrans, transpose::nontrans, nq * h, d, n,
                                      1.0f, scores, n, dense_values, d, first ? 1.0f : 0.0f, sums, d);
            }
            queue.parallel_for(sycl::range<1>((size_t) nq * h * d), [=](sycl::id<1> i) { sums[i] /= mass[i[0] / d * 2 + 1]; });
            t += nq;
            continue;
        }
#endif
        if (sparse) {
#ifdef INK_MKL
            if (rectangular) {
                score_index(t, nq, last, 0, last);
            } else
#endif
            queue.parallel_for(sycl::nd_range<1>((size_t) nq * last * id, id), [=](sycl::nd_item<1> it) {
                const int pair = it.get_group(0), i = it.get_local_id(0);
                const int row = pair / last, p = pair % last;
                if (p >= seen + row) return;
                const float k = kv8 ? (float) index_keys8[(size_t) p * id + i] * is[((size_t) p * id + i) / 32] : (float) index_keys[(size_t) p * id + i];
                float s = 0;
                for (int head = 0; head < ih; ++head) {
                    const float prod = iq[((t + row) * ih + head) * id + i] * k;
                    const float dot = sycl::reduce_over_group(it.get_group(), prod, sycl::plus<float>());
                    s += sycl::fmax(0.0f, dot) * iw[(t + row) * ih + head];
                }
                if (i == 0) iscores[pair] = s;
            });
#ifdef INK_MKL
            if (rectangular) {
                select_attention_mask(queue, iscores, nq, last, seen, span);
            } else
#endif
            select_attention_keys(queue, iscores, nq, last, seen, span, sel);
        }
        constexpr int subgroup = 16;
        constexpr int per_group = wg / subgroup;
        const size_t score_groups = ((size_t) nq * h * stride + per_group - 1) / per_group;
#ifdef INK_MKL
        if (rectangular) {
            blas::row_major::gemm(queue, transpose::nontrans, transpose::trans, nq * h, stride, d,
                                  1.0f / std::sqrt((float) d), query + (size_t) t * h * d, d, dense_keys, d, 0.0f, scores, stride);
        } else
#endif
        queue.parallel_for(sycl::nd_range<1>(score_groups * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int pair = it.get_group(0) * per_group + sg.get_group_id()[0];
            if (pair >= nq * h * stride) return;
            const int row = pair / stride, j = pair % stride;
            if (!sparse && j >= span + row / h) return;
            const int p = sparse ? sel[(row / h) * span + j] : j;
            const auto * q = query + (t * h + row) * d;
            const auto * k = kv8 ? nullptr : keys + p * d;
            float sum = 0;
            const int lane = sg.get_local_id()[0];
            for (int i = lane; i < d; i += subgroup) sum += q[i] * (kv8 ? (float) keys8[(size_t) p * d + i] * ks[((size_t) p * d + i) / 32] : (float) k[i]);
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) scores[pair] = sum * sycl::rsqrt((float) d);
        });
        queue.parallel_for(sycl::nd_range<1>((size_t) nq * h * wg, wg), [=](sycl::nd_item<1> it) {
            const int head = it.get_group(0), i = it.get_local_id(0);
            auto * s = scores + head * stride;
            const int length = sparse ? stride : span + head / h;
            if (rectangular && sparse)
                for (int p = i; p < stride; p += wg)
                    if (!iscores[(head / h) * stride + p]) s[p] = -INFINITY;
            float max_score = -INFINITY;
            for (int p = i; p < length; p += wg) max_score = sycl::fmax(max_score, s[p]);
            max_score = sycl::reduce_over_group(it.get_group(), max_score, sycl::maximum<float>());
            float sum = 0;
            for (int p = i; p < length; p += wg) {
                s[p] = sycl::exp(s[p] - max_score);
                sum += s[p];
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            for (int p = i; p < length; p += wg) s[p] /= sum;
            for (int p = length + i; p < stride; p += wg) s[p] = 0;
        });
#ifdef INK_MKL
        if (rectangular) {
            blas::row_major::gemm(queue, transpose::nontrans, transpose::nontrans, nq * h, d, stride,
                                  1.0f, scores, stride, dense_values, d, 0.0f, attn + (size_t) t * h * d, d);
        } else
#endif
        {
            // A work-group sums 16 neighbouring columns of a head, its sub-groups a share of the keys each.
            constexpr int parts = wg / subgroup;
            queue.submit([&](sycl::handler & cgh) {
                sycl::local_accessor<float, 1> partial(wg, cgh);
                cgh.parallel_for(sycl::nd_range<1>((size_t) nq * h * (d / subgroup) * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const auto sg = it.get_sub_group();
                    const int block = it.get_group(0), head = block / (d / subgroup), first = block % (d / subgroup) * subgroup;
                    const int part = sg.get_group_id()[0], lane = sg.get_local_id()[0], col = first + lane;
                    const int length = sparse ? stride : span + head / h, share = (length + parts - 1) / parts;
                    const auto * weight = scores + (size_t) head * stride;
                    const auto * ids = sel + (size_t) (head / h) * span;
                    const int end = std::min((part + 1) * share, length);
                    float sum = 0;
#pragma unroll 8
                    for (int p = part * share; p < end; ++p) {
                        const size_t row = (size_t) (sparse ? ids[p] : p) * d;
                        sum += weight[p] * (kv8 ? (float) values8[row + col] * vs[(row + first) / 32] : (float) values[row + col]);
                    }
                    partial[part * subgroup + lane] = sum;
                    sycl::group_barrier(it.get_group());
                    if (part) return;
                    for (int j = 1; j < parts; ++j) sum += partial[j * subgroup + lane];
                    attn[((size_t) t * h + head) * d + col] = sum;
                });
            });
        }
        t += nq;
    }
    project(l.wo, wide, y, count);
}

// Points the chunk-wide buffers at one part's rows. Everything else a part uses is scratch.
struct Engine::Impl::PartView {
    Impl & e;
    const ptrdiff_t at;
    PartView(Impl & impl, int row) : e(impl), at(row) { move(at); }
    ~PartView() { move(-at); }
    void move(ptrdiff_t rows) {
        e.residual += rows * e.width * streams;
        e.x += rows * e.width;
        e.y += rows * e.width;
        e.latent_in += rows * e.latent;
        e.route_weights += rows * e.n_used;
        if (e.expert_rows) e.expert_rows += rows * e.n_used;
    }
};

// One layer of a long prompt chunk. The routed experts read the residual at the layer's start, so their uploads and
// kernels run in any order with the mixer and the shared FFN: those become steps that fill the wait for weights.
// The parts of a chunk share one visit of the experts. True when x already holds the next layer's input.
bool Engine::Impl::stream_layer(Layer & l, int count, int pos, int il) {
    const int parts = (count + part - 1) / part;
    const bool ffn = l.ffn_norm.data;  // some layers are a mixer alone
    // Even parts: a short last one would take the kernels meant for decoding.
    const auto start = [=](int p) { return (int) ((int64_t) count * p / parts); };
    const auto each = [&](auto && f) {
        for (int p = 0; p < parts; ++p) {
            PartView view(*this, start(p));
            f(start(p), start(p + 1) - start(p));
        }
    };
    if (l.experts) each([&](int at, int n) {
        read_connection(routed, l.moe_read, l.pre_exp_norm, residual, n);
        route_begin(l, n, at);
    });
    Steps steps;
    each([&](int at, int n) {
        Steps own;
        if (l.recurrent) {
            if (keep_inputs) queue.memcpy(replay.get() + ((size_t) l.ordinal * replay_tokens + at) * width, x,
                                          (size_t) n * width * sizeof(float));
            delta(l, n, &own);
        } else own.emplace_back([=, this, &l] { attention(l, n, pos + at); });
        own.emplace_back([=, this, &l] {
            if (!ffn) write_connection(l.attn, y, n);
            else if (fuse_conn) write_read(l.attn, l.ffn.read, l.ffn_norm, n);
            else {
                write_connection(l.attn, y, n);
                read_connection(x, l.ffn.read, l.ffn_norm, residual, n);
            }
        });
        if (ffn) {
            own.emplace_back([=, this, &l] { project(l.up, x, wide, n); });
            own.emplace_back([=, this, &l] {
                relu_square(queue, wide, (size_t) n * l.up.rows);
                project(l.down, wide, y, n);
            });
        }
        for (auto & f : own) steps.emplace_back([this, at, f = std::move(f)] {
            PartView view(*this, at);
            f();
        });
    });
    Routed r;
    if (l.experts) {
        // Keep the GPU busy while the host reads the routes.
        for (int i = 0; i < 2 && !steps.empty(); ++i) {
            steps.front()();
            steps.pop_front();
        }
        r = route_visit(l, count, (size_t) il, &steps);
    }
    for (auto & f : steps) f();
    if (!ffn) return false;
    if (l.experts) each([&](int, int n) { finish_experts(l, n, r); });
    if (fuse_conn && il + 1 < depth) {
        const auto & next = layers[il + 1];
        write_read(l.ffn, next.attn.read, next.attn_norm, count);
        tick(P_EXPERTS);
        return true;
    }
    write_connection(l.ffn, y, count);
    tick(P_EXPERTS);
    return false;
}

void Engine::Impl::feed_forward(Layer & l, int count, size_t il) {
    project(l.up, x, wide, count);
    relu_square(queue, wide, (size_t) count * l.up.rows);
    project(l.down, wide, y, count);
    tick(P_FFN);
    if (!l.experts) return;
    if (visited) return finish_ahead(l, count);
    Routed r;
    if (route_job.active) {
        const auto t0 = std::chrono::steady_clock::now();
        r = route_job.join();
        if (hprof.on) hprof.join += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else r = route_visit(l, count, il);
    finish_experts(l, count, r);
}

Engine::Impl::Routed Engine::Impl::route_visit(Layer & l, int count, size_t il, Steps * steps, const Ahead * ahead) {

    const bool early = ahead || route_event.has_value();
    if (!early) route_begin(l, count);
    const int n = n_experts, used = l.used, m = latent;
    const bool cpu = count <= cpu_tokens && (int) il < depth;
    if (cpu) queue.memcpy(host_latent.data(), latent_in, (size_t) count * m * sizeof(float));
    if (cpu) queue.wait_and_throw();
    else if (ahead) sycl::event(ahead->routes).wait_and_throw();
    else if (route_job.active) route_event->wait_and_throw();  // on the routing thread
    else if (steps) {
        // Weights of this layer and the next ones keep moving while the GPU works out the routes.
        while (route_event->get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete)
            if (!readers.pump()) std::this_thread::sleep_for(std::chrono::microseconds(20));
        route_event->wait_and_throw();
    } else blocking([&] { route_event->wait_and_throw(); }, &hprof.route);
    const bool trace = timeline && count == 1;
    if (trace) {
        traces.emplace_back();
        traces.back().route = *route_event;
        traces.back().woke = std::chrono::steady_clock::now();
        readers.trace_uploads(&traces.back().uploads);
    }
    if (!ahead) route_event.reset();
    readers.drained();  // in order: everything that read a host slot (earlier layers' experts) finished
    std::vector<std::vector<int>> batches(n);
    const bool skipping = skip_permille > 0 && count <= fast_check && (int) il < depth;
    if (skipping) skipped_rank.assign((size_t) count * used, 0);
    int skipped = 0;
    for (int t = 0; t < count; ++t) {
        if (compact_routes(count)) {
            for (int i = 0; i < used; ++i) host_indices[i] = (int) host_rank[t * used + i];
        } else {
            const float * row = host_rank.data() + t * n;
            std::iota(host_indices.begin(), host_indices.begin() + n, 0);
            std::partial_sort(host_indices.begin(), host_indices.begin() + used, host_indices.begin() + n,
                              [=](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
        }
        if (!seen.empty() && t < (int) visit_tokens.size())
            for (int i = 0; i < seen_layers; ++i)
                if ((int) il == seen_at[i]) for (int r = 0; r < 10; ++r) seen[visit_tokens[t]][i][r] = (int16_t) host_indices[r];
        float sum = 0;
        for (int i = 0; i < used; ++i) {
            const int e = host_indices[i];
            const float p = host_routes[compact_routes(count) ? t * used + i : t * n + e];
            host_weights[t * used + i] = p;
            sum += p;
        }
        if (skipping) {
            // Lightest first, so the cap keeps the heavier misses.
            std::array<int, 32> order;
            std::iota(order.begin(), order.begin() + used, 0);
            std::sort(order.begin(), order.begin() + used,
                      [&](int a, int b) { return host_weights[t * used + a] < host_weights[t * used + b]; });
            const float limit = sum * skip_permille * 0.001f;
            float dropped = 0;
            for (int k = 0, n_skip = 0; k < used && n_skip < skip_max; ++k) {
                const int i = order[k], p = t * used + i;
                const float w = host_weights[p];
                if (w + dropped >= limit) break;
                if (l.experts->tier(host_indices[i]) < skip_tier) continue;
                // A rank that every token of the batch would skip still has to leave one expert routed.
                if (n_skip + 1 >= used) break;
                skipped_rank[p] = 1;
                dropped += w;
                ++n_skip;
                ++skipped;
            }
            sum -= dropped;
        }
        for (int i = 0; i < used; ++i) {
            const int e = host_indices[i];
            if (skipping && skipped_rank[t * used + i]) {
                host_weights[t * used + i] = 0.0f;
                continue;
            }
            batches[e].push_back(t * used + i);
            route_counts[il][e]++;
        }
        if (t == count - 1) l.last_experts.assign(host_indices.begin(), host_indices.begin() + used);
        if (predict && count == 1 && !l.predicted.empty()) {
            for (int i = 0; i < used; ++i)
                predict_hits += std::count(l.predicted.begin(), l.predicted.end(), host_indices[i]);
            predict_total += used;
            l.predicted.clear();
        }
        if (routes_log && count == 1) {
            std::fprintf(routes_log, "%zu", il);
            for (int i = 0; i < used; ++i) std::fprintf(routes_log, " %d", host_indices[i]);
            std::fprintf(routes_log, "\n");
        }
        const float scale = expert_scale / (normalize_experts ? std::max(sum, 0.00006103515625f) : 1.0f);
        for (int i = 0; i < used; ++i) host_weights[t * used + i] *= scale;
    }
    stats.skipped += skipped;
    std::vector<ExpertTask> work;
    int at = 0;
    for (int e = 0; e < n; ++e) {
        if (batches[e].empty()) continue;
        work.push_back({e, at, (int) batches[e].size()});
        for (int pos : batches[e]) {
            input_rows[at] = pos / used;
            output_rows[at++] = pos;
        }
    }
    const int ff = l.expert_hidden;
    // Decode: the routed experts in a few launches (one per projection and format group) instead of three each.
    // The layer's experts keep their GPU slots until the launches are queued (ExpertCache pins them).
    // Checks (a few tokens) too, while the layer's GPU slots hold every routed expert at once (the launches follow
    // the visit).
    const bool batched = batch_experts && !cpu && count <= std::min(batch, fast_check) &&
                         (count == 1 ? (int) work.size() + skipped == used : (int) work.size() <= l.experts->gpu_slots());
    // Batched kernels index by rank directly. Only the mixture weights need to
    // cross the bus, after CPU claims have zeroed their slots.
    const bool deferred = (ahead || route_job.active) && batched;
    if (!batched) {
        queue.memcpy(expert_inputs, input_rows.data(), (size_t) at * sizeof(int32_t));
        queue.memcpy(expert_outputs, output_rows.data(), (size_t) at * sizeof(int32_t));
    }
    tick(P_ROUTE);
    const bool tiled = group_out && count > fast_check && !batched && !cpu;
    // A prefill can reuse a device slot within the same layer. Keep uploads and their
    // consumers in order when the full working set does not fit.
    const bool stored = l.experts->stored() && count <= fast_check;
    const bool overlap = early && copy_q && !cpu && batched && !stored;
    if (overlap) readers.copy_queue(&*copy_q);
    struct Restore {
        ExpertReaders & r;
        ~Restore() { r.copy_queue(nullptr); }
    } restore{readers};
    if (stored) {
        auto visit = l.experts->begin(readers, work, stats);
        const int next = ahead ? ahead->guessed : guessed;
        if (next > (int) il) {
            // Ready a few microseconds after the routes.
            sycl::event(ahead ? *ahead->guess : guess_event).wait();
            std::array<std::array<int, 512>, fast_check> orders;
            std::vector<int> likely;  // every token's best first
            for (int t = 0; t < count; ++t) {
                auto & order = orders[t];
                std::iota(order.begin(), order.end(), 0);
                const auto * rank = guess_rank.data() + (size_t) t * n_experts;
                std::partial_sort(order.begin(), order.begin() + n_used, order.end(), [&](int a, int b) { return rank[a] > rank[b]; });
            }
            for (int i = 0; i < n_used; ++i)
                for (int t = 0; t < count; ++t) likely.push_back(orders[t][i]);
            layers[next].experts->expect(readers, likely, count);
        }
        std::fill_n(rank_weights.begin(), count * used, ExpertWeights{});
        for (const auto & [i, w] : visit.gpu)
            for (int j = 0; j < work[i].count; ++j) rank_weights[output_rows[work[i].start + j]] = w;
        // The CPU runs the rest from RAM while the GPU works through the mixer, the SSD's as they arrive.
        std::vector<CpuExperts::Job> jobs;
        bool started = false;
        const auto add = [&](size_t i, const ExpertWeights & w) {
            const auto & task = work[i];
            CpuExperts::Job job{w.up, w.down, task.count, {}, {}, w.up_type, w.down_type};
            for (int j = 0; j < task.count; ++j) {
                const int pos = output_rows[task.start + j];
                job.token[j] = input_rows[task.start + j];
                job.weight[j] = std::exchange(host_weights[pos], 0.0f);
            }
            jobs.push_back(job);
        };
        // The GPU starts on its experts as soon as their copies have landed, whatever the CPU still has to do.
        bool told = !ahead;
        const std::function<void()> tell = [&] {
            if (told || (visit.uploaded && visit.uploaded->get_info<sycl::info::event::command_execution_status>() !=
                                               sycl::info::event_command_status::complete)) return;
            told = true;
            events->signal(ahead->signal);
        };
        const auto run = [&] {
            if (jobs.empty()) return;
            const auto t0 = std::chrono::steady_clock::now();
            cpu_pool->run(jobs.data(), (int) jobs.size(), count, cpu_x.data(), cpu_y.data(), m, ff, started, tell);
            if (hprof.on) hprof.cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats.cpu += jobs.size();
            started = true;
            jobs.clear();
        };
        for (const auto & [i, w] : visit.ram) add(i, w);
        std::vector<CpuExperts::Job> late;
        {
            auto now = std::exchange(jobs, {});
            for (auto & r : visit.reads) add(r.task, r.weights);
            late = std::exchange(jobs, std::move(now));
        }
        if (ahead) {
            // Pointers by format: the hot (or only) experts' up and down matrices a slot, then the cold ones'.
            const int slots = count * used;
            std::array<const uint8_t *, 4 * fast_check * 10> ptrs{};
            for (int r = 0; r < slots; ++r) {
                const auto & w = rank_weights[r];
                if (!w.up) continue;
                const bool cold = w.up_type != l.expert_up.tensor->type || rows_of_columns(w.down_type) != l.expert_down.tensor->type;
                ptrs[(cold ? 2 : 0) * slots + r] = w.up;
                ptrs[(cold ? 3 : 1) * slots + r] = w.down;
            }
            std::memcpy(window->cpu<char>(), ptrs.data(), (size_t) 4 * slots * sizeof(ptrs[0]));
            std::memcpy(window->cpu<char>(window_mix), host_weights.data(), (size_t) slots * sizeof(float));
            HostWindow::flush();
            tell();
        }
        try {
            run();
            size_t next_late = 0;
            for (auto & r : visit.reads) {
                const auto t0 = std::chrono::steady_clock::now();
                r.ready.get();
                stats.get_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                jobs.push_back(late[next_late++]);
                run();
            }
        } catch (...) {
            for (auto & r : visit.reads) if (r.ready.valid()) r.ready.wait();
            throw;
        }
        if (ahead) {
            if (started) std::memcpy(window->cpu<char>(window_sum), cpu_y.data(), (size_t) count * m * sizeof(float));
            else std::memset(window->cpu<char>(window_sum), 0, (size_t) count * m * sizeof(float));
            HostWindow::flush();
            events->signal(depth + ahead->signal);
            if (!told) {
                visit.uploaded->wait_and_throw();
                tell();
            }
        }
        l.experts->end(readers, work, count, stats);
        if (!deferred) queue.memcpy(route_weights, host_weights.data(), (size_t) count * used * sizeof(float));
        Routed result{early, false, true, false, false, deferred ? count * used : 0, false};
        result.cpu = started;
        result.uploaded = visit.uploaded;
        return result;
    }
    const bool cpu_moe = cpu_pool && early && count <= std::min(batch, fast_check);
    std::vector<std::pair<size_t, ExpertWeights>> claims;
    if (cpu_moe) claims.reserve(cpu_experts);
    ExpertGroup group;
    int grouped = 0, out_row = 0;
    std::pair<uint32_t, uint32_t> format;
    size_t down_offset = 0;
    auto flush = [&] {
        if (!grouped) return;
        const auto [up, down] = format;
        const auto us = q::shape(up), ds = q::shape(rows_of_columns(down));
        gather_rows(queue, group, grouped, latent_in, expert_inputs, group_in, m);
        expert_tiles(queue, up, group, (size_t) m / us.elems * us.bytes, m, ff, group_in, group_hidden, true);
        for (int e = 0; e < group.size; ++e) group.entries[e].base += down_offset;
        expert_tiles(queue, down, group, (size_t) ff / ds.elems * ds.bytes, ff, m, group_hidden,
                     group_out + (size_t) out_row * m, false);
        out_row += grouped;
        grouped = 0;
        group = {};
    };
    bool on_cpu = false;
    std::vector<int> ids;
    std::vector<char> claimed;
    auto run_cpu = [&] {
        if (claims.empty() || on_cpu) return;
        // The claimed pairs leave the GPU's mixture (weight 0; batched launches run a stand-in expert in their slots)
        std::vector<CpuExperts::Job> jobs;
        claimed.resize(count * used);
        for (const auto & [i, w] : claims) {
            const auto & task = work[i];
            CpuExperts::Job job{w.up, w.down, task.count, {}, {}, w.up_type, w.down_type};
            for (int j = 0; j < task.count; ++j) {
                const int pos = output_rows[task.start + j];
                job.token[j] = input_rows[task.start + j];
                job.weight[j] = host_weights[pos];
                host_weights[pos] = 0.0f;
                claimed[pos] = 1;
            }
            jobs.push_back(job);
            ids.push_back(task.id);
        }
        const auto c0 = std::chrono::steady_clock::now();
        cpu_pool->run(jobs.data(), (int) jobs.size(), count, cpu_x.data(), cpu_y.data(), m, ff);
        if (hprof.on) hprof.cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        on_cpu = true;
    };
    l.experts->visit(readers, work, count, protect, cpu ? host_latent.data() : nullptr,
                     input_rows.data(), output_rows.data(), host_parts.data(), expert_down, stats,
                     [&](const ExpertTask & task, ExpertWeights w, bool last) {
        if (batched) {
            for (int j = 0; j < task.count; ++j) rank_weights[output_rows[task.start + j]] = w;
            return;
        }
        const auto up_shape = q::shape(w.up_type), down_shape = q::shape(rows_of_columns(w.down_type));
        const size_t up_row = (size_t) m / up_shape.elems * up_shape.bytes, down_row = (size_t) ff / down_shape.elems * down_shape.bytes;
        auto * hidden = expert_up;
        if (tiled) {
            constexpr int align = ExpertGroup::row_align;
            const int rows = (task.count + align - 1) / align * align;
            const bool grouping = expert_tiles_supported(w.up_type, m, ff) && expert_tiles_supported(w.down_type, ff, m);
            const std::pair kind{w.up_type, w.down_type};
            const size_t offset = (size_t) (w.down - w.up);
            if (!grouping || format != kind || down_offset != offset || grouped + rows > group_rows ||
                group.size == ExpertGroup::capacity) flush();
            for (int j = 0; j < task.count; ++j) host_rows[output_rows[task.start + j]] = out_row + grouped + j;
            if (grouping) {
                format = kind;
                down_offset = offset;
                group.append(w.up, task.start, grouped, task.count);
                grouped += rows;
            } else {
                // A format without a group kernel (converted 2-bit experts): float kernels, FP16 rows out.
                auto * parts = reinterpret_cast<float *>(group_in);
                for (int at = 0; at < task.count; at += part) {
                    const int n = std::min(part, task.count - at);
                    packed_matvec(queue, w.up_type, w.up, up_row, m, ff, latent_in, hidden, n, expert_inputs + task.start + at);
                    relu_square(queue, hidden, (size_t) n * ff);
                    packed_matvec(queue, w.down_type, w.down, down_row, ff, m, hidden, parts, n);
                    auto * dst = group_out + (size_t) (out_row + at) * m;
                    queue.parallel_for(sycl::range<1>((size_t) n * m), [=](sycl::id<1> i) { dst[i] = (sycl::half) parts[i]; });
                }
                out_row += rows;
            }
            // A bank may be overwritten as soon as its last callback returns.
            if (last) flush();
            return;
        }
        packed_matvec(queue, w.up_type, w.up, up_row, m, ff, latent_in, hidden, task.count, expert_inputs + task.start);
        relu_square(queue, hidden, (size_t) task.count * ff);
        packed_matvec(queue, w.down_type, w.down, down_row, ff, m, hidden, expert_down, task.count, nullptr,
                      expert_outputs + task.start);
    }, cpu_moe ? std::min(cpu_experts, (int) work.size() - 1) : 0, cpu_moe ? &claims : nullptr, run_cpu,
                     [&] {
        if (!steps || steps->empty()) return false;
        steps->front()();
        steps->pop_front();
        return true;
    }, tiled ? std::function<void()>(flush) : std::function<void()>());
    run_cpu();
    if (on_cpu) {
        l.experts->release_cpu(ids);
        if (batched) {
            int stand_in = -1;
            for (int p = 0; p < count * used && stand_in < 0; ++p) if (!claimed[p]) stand_in = p;
            if (stand_in < 0) throw std::runtime_error("mistral5: every routed expert went to the CPU in a batched launch");
            for (int p = 0; p < count * used; ++p) if (claimed[p]) rank_weights[p] = rank_weights[stand_in];
        }
    }
    if (batched && skipped) {
        // Skipped ranks run a stand-in expert at weight 0, like CPU claims.
        int stand_in = -1;
        for (int p = 0; p < count * used && stand_in < 0; ++p)
            if (!skipped_rank[p] && !(on_cpu && claimed[p])) stand_in = p;
        if (stand_in < 0) throw std::runtime_error("mistral5: every routed expert was skipped in a batched launch");
        for (int p = 0; p < count * used; ++p) if (skipped_rank[p]) rank_weights[p] = rank_weights[stand_in];
    }
    // Every rank's weight (skipped ranks are not in the work list but read as 0).
    const int ranks = count * used;
    if (!deferred) queue.memcpy(route_weights, host_weights.data(), (size_t) ranks * sizeof(float));
    if (tiled) queue.memcpy(expert_rows, host_rows.data(), (size_t) ranks * sizeof(int32_t));
    Routed result{early, overlap, batched, trace, false, deferred ? ranks : 0, tiled};
    result.cpu = on_cpu;
    return result;
}

void Engine::Impl::finish_experts(Layer & l, int count, const Routed & r) {
    const int used = l.used, m = latent, ff = l.expert_hidden;
    const bool overlap = r.overlap, batched = r.batched, trace = r.trace;
    if (r.copies) {
        queue.memcpy(route_weights, host_weights.data(), (size_t) r.copies * sizeof(float));
    }
    if (overlap) {
        auto ready = queue.ext_oneapi_submit_barrier({copy_q->ext_oneapi_submit_barrier()});
        if (trace) traces.back().ready = ready;
    }
    if (trace) {
        readers.trace_uploads(nullptr);
        if (!traces.back().uploads.empty()) traces.back().visit = readers.first_upload();
    }
    if (r.uploaded) queue.ext_oneapi_submit_barrier({*r.uploaded});
    if (batched) run_experts(m, ff, count, used);
    if (trace) traces.back().done = queue.ext_oneapi_submit_barrier();
    tick(P_EXPERTS);
    if (r.cpu) queue.memcpy(cpu_out, cpu_y.data(), (size_t) count * m * sizeof(float));
    mix_experts(l, count, r, r.cpu ? cpu_out : nullptr);
}

// The experts' weighted outputs (and `extra`, the CPU's sum) back into the residual's update.
void Engine::Impl::mix_experts(Layer & l, int count, const Routed & r, const float * extra, const float * weights) {
    const int used = l.used, m = latent;
    auto * sum = latent_out;
    const auto * parts = expert_down, * mix = weights ? weights : route_weights;
    if (r.tiled) {
        const auto * out = group_out;
        const auto * row = expert_rows;
        queue.parallel_for(sycl::range<1>((size_t) count * m), [=](sycl::id<1> i) {
            const int token = i[0] / m, col = i[0] % m;
            float value = 0.0f;
            for (int e = 0; e < used; ++e) value += (float) out[(size_t) row[token * used + e] * m + col] * mix[token * used + e];
            sum[i] = value;
        });
    } else {
    queue.parallel_for(sycl::range<1>((size_t) count * m), [=](sycl::id<1> i) {
        const int token = i[0] / m, col = i[0] % m;
        float value = extra ? extra[i] : 0.0f;
        for (int e = 0; e < used; ++e) {
            const float w = mix[token * used + e];
            if (w != 0.0f) value += parts[(token * used + e) * m + col] * w;
        }
        sum[i] = value;
    });
    }
    normalize(queue, latent_out, latent_out, l.routed_norm.floats(), nullptr, m, count, eps);
    project(l.project_out, latent_out, temp, count);
    add(queue, y, temp, (size_t) count * width);
    tick(P_COMBINE);
}

// Queue a decode layer's experts before their routes are known: kernels over every slot of both formats, which skip the
// slots without a pointer.
void Engine::Impl::finish_ahead(Layer & l, int count) {
    const int m = latent, ff = l.expert_hidden, slots = count * l.used, inputs = count == 1 ? 0 : m / 32;
    int8_t * lq = count == 1 ? latent_q : chunk_q, * hq = count == 1 ? hidden_q : chunk_hq;
    float * ld = count == 1 ? latent_d : chunk_d, * hd = count == 1 ? hidden_d : chunk_hd;
    quantize_blocks(queue, latent_in, count * m, lq, ld, false);
    queue.ext_oneapi_submit_barrier({*std::exchange(visited, std::nullopt)});
    const auto * const * ptrs = window->gpu<const uint8_t *>();
    const auto * mix = window->gpu<float>(window_mix);
    if (!window->mapped()) {  // pinned RAM: read it once
        const auto * const * from = ptrs;
        const auto * host_mix = mix;
        auto ** to = expert_ptrs;
        auto * weights = route_weights;
        queue.parallel_for(sycl::range<1>((size_t) 4 * slots), [=](sycl::id<1> i) {
            to[i] = from[i];
            if (i[0] < (size_t) slots) weights[i] = host_mix[i];
        });
        ptrs = to;
        mix = weights;
    }
    const auto rows = [](const ExpertTensor & t) { const auto sh = q::shape(t.tensor->type); return (size_t) t.tensor->ne[0] / sh.elems * sh.bytes; };
    const std::pair<const ExpertTensor *, const ExpertTensor *> formats[] = {{&l.expert_up, &l.expert_down}, {&l.cold_up, &l.cold_down}};
    for (int f = 0; f < 2; ++f)
        if (const auto * up = formats[f].first; up->tensor)
            expert_matvec(queue, up->tensor->type, ptrs + 2 * f * slots, rows(*up), m, ff, slots, lq, ld, inputs, expert_up, nullptr, l.used);
    quantize_blocks(queue, expert_up, slots * ff, hq, hd, true);
    for (int f = 0; f < 2; ++f)
        if (const auto * down = formats[f].second; down->tensor)
            expert_matvec(queue, l.experts->stored_down(down->tensor->type), ptrs + (2 * f + 1) * slots, rows(*down), ff, m, slots, hq, hd, ff / 32, expert_down);
    queue.ext_oneapi_submit_barrier({*std::exchange(summed, std::nullopt)});
    mix_experts(l, count, {}, window->gpu<float>(window_sum), mix);
}

void Engine::Impl::report_timeline() {
    // Per token: [0] GPU span of the MoE layers (first route to last expert launch done), [1] sum of upload busy time,
    // [2] sum over layers of (uploads done - route read), [3] sum of (experts ready - route read),
    // [4] sum of (experts done - experts ready), [5] sum of gaps between a layer's experts and the next route.
    auto t = [](const sycl::event & e, bool end) {
        return (double) (end ? e.get_profiling_info<sycl::info::event_profiling::command_end>()
                             : e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
    };
    if (traces.empty()) return;
    tl[0] += t(traces.back().done, true) - t(traces.front().route, true);
    for (size_t i = 0; i < traces.size(); ++i) {
        const auto & r = traces[i];
        const double route = t(r.route, true);
        double up_end = route, up_start = 1e300;
        for (const auto & u : r.uploads) {
            tl[1] += t(u, true) - t(u, false);
            up_end = std::max(up_end, t(u, true));
            up_start = std::min(up_start, t(u, false));
        }
        if (!r.uploads.empty()) {
            tl[6] += up_start - route;
            tl[7] += 1;
            tl[8] += std::chrono::duration<double, std::milli>(r.visit - r.woke).count();
        }
        tl[2] += up_end - route;
        const double ready = r.ready.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete &&
                                     copy_q ? t(r.ready, true) : route;
        tl[3] += ready - route;
        tl[4] += t(r.done, true) - ready;
        if (i + 1 < traces.size()) tl[5] += t(traces[i + 1].route, true) - t(r.done, true);
    }
    traces.clear();
    if (++tl_tokens == 32) {
        std::fprintf(stderr, "mistral5 timeline (ms/token): moe span %.2f | uploads busy %.2f, done after route %.2f | "
                             "experts ready after route %.2f, experts %.2f | to next route %.2f\n",
                     tl[0] / 32, tl[1] / 32, tl[2] / 32, tl[3] / 32, tl[4] / 32, tl[5] / 32);
        std::fprintf(stderr, "mistral5 timeline: %.1f layers a token upload; first upload starts %.3f ms after the route read "
                             "(host: %.3f ms from waking to issuing it)\n",
                     tl[7] / 32, tl[7] ? tl[6] / tl[7] : 0.0, tl[7] ? tl[8] / tl[7] : 0.0);
        std::fill(std::begin(tl), std::end(tl), 0.0);
        tl_tokens = 0;
    }
}

void Engine::Impl::guess_routes(int il, int count) {
    guessed = -1;
    int next = il + 1;
    while (next < depth && !layers[next].experts) ++next;
    if (next >= depth || layers[next].router.type != q::F32) return;
    const auto & l = layers[next];
    read_connection(temp, l.moe_read, l.pre_exp_norm, residual, count);
    const auto * w = reinterpret_cast<const sycl::float4 *>(l.router.floats());
    const auto * input = reinterpret_cast<const sycl::float4 *>(temp);
    const auto * bias = l.bias.floats();
    auto * rank = guess_rank.data();
    const int cols = width / 4, n = n_experts;
    const bool logits_bias = logit_bias;
    guessed = next;
    if (l.router_tiles) {
        guess_event = router_scores(queue, l.router_tiles, bias, temp, n, width, count, logits_bias, nullptr, rank);
        return;
    }
    guess_event = queue.parallel_for(sycl::nd_range<1>((size_t) count * n * wg, wg), [=](sycl::nd_item<1> it) {
        const int i = it.get_group(0), lane = it.get_local_id(0), e = i % n, t = i / n;
        float dot = 0;
        for (int c = lane; c < cols; c += wg) dot += sycl::dot(w[e * cols + c], input[t * cols + c]);
        const float z = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
        if (lane == 0) rank[i] = (logits_bias ? z : 1.0f / (1.0f + sycl::exp(-z))) + bias[e];
    });
}

void Engine::Impl::route_begin(Layer & l, int count, int at) {
    // Add selection bias on the GPU, leaving the router logits intact for the mixture weights.
    const auto * bias = l.bias.floats();
    auto * raw = route_logits;
    auto * rank = combined;
    const int n = n_experts;
    const bool logits_bias = logit_bias;
    const bool is_small = count <= fast_check && l.router.type == q::F32 && width % 4 == 0;
    const bool direct = is_small && direct_routes;
    if (direct) {
        raw = host_routes.data();
        rank = host_rank.data();
    }
    sycl::event scores;
    if (is_small && l.router_tiles) {
        scores = router_scores(queue, l.router_tiles, bias, routed, n, width, count, logits_bias, raw, rank);
    } else if (is_small) {
        // The router has only 512 rows. Give each row a full work-group and
        // calculate the selection score before writing the two routing tables.
        const int cols = width / 4;
        const auto * w = reinterpret_cast<const sycl::float4 *>(l.router.floats());
        const auto * input = reinterpret_cast<const sycl::float4 *>(routed);
        scores = queue.parallel_for(sycl::nd_range<1>((size_t) count * n * wg, wg), [=](sycl::nd_item<1> it) {
            const int i = it.get_group(0), lane = it.get_local_id(0);
            const int e = i % n, t = i / n;
            float dot = 0;
            for (int c = lane; c < cols; c += wg)
                dot += sycl::dot(w[e * cols + c], input[t * cols + c]);
            const float z = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
            if (lane == 0) {
                const float p = 1.0f / (1.0f + sycl::exp(-z));
                rank[i] = (logits_bias ? z : p) + bias[e];
                raw[i] = p;
            }
        });
    } else {
#ifdef INK_MKL
        if (count >= 16 && l.router.type == q::F32) {
            using namespace oneapi::mkl;
            blas::row_major::gemm(queue, transpose::nontrans, transpose::trans, count, n_experts, width,
                                  1.0f, routed, width, l.router.floats(), width, 0.0f, route_logits, n_experts);
        } else
#endif
        mul(queue, l.router, routed, route_logits, count);
        queue.parallel_for(sycl::range<1>((size_t) count * n), [=](sycl::id<1> i) {
            const float z = raw[i];
            const float p = 1.0f / (1.0f + sycl::exp(-z));
            rank[i] = (logits_bias ? z : p) + bias[i[0] % n];
            raw[i] = p;
        });
    }
    project(l.project_in, routed, latent_in, count);
    if (cpu_pool && count <= std::min(batch, fast_check)) {
        // Kernel stores into pinned RAM: a copy-engine transfer of these few KB costs more than the PCIe writes.
        auto * dst = cpu_x.data();
        const auto * src = latent_in;
        scores = queue.parallel_for(sycl::range<1>((size_t) count * latent), [=](sycl::id<1> i) { dst[i] = src[i]; });
    }
    if (direct) {
        route_event = scores;
        return;
    }
    if (compact_routes(count)) {
        route_event = select_experts(queue, count, n_used, rank, raw, host_rank.data() + (size_t) at * n_used,
                                     host_routes.data() + (size_t) at * n_used);
        return;
    }
    queue.memcpy(host_routes.data(), raw, (size_t) count * n * sizeof(float));
    route_event = queue.memcpy(host_rank.data(), rank, (size_t) count * n * sizeof(float));
}

void Engine::Impl::predict_routes(int il) {
    const int target = il + predict - 1;
    if (target >= depth) return;
    auto & l = layers[target];
    if (!l.experts) return;
    read_connection(temp, l.moe_read, l.pre_exp_norm, residual, 1);
    mul(queue, l.router, temp, predict_logits, 1);
    std::vector<float> host(n_experts);
    queue.memcpy(host.data(), predict_logits, (size_t) n_experts * sizeof(float)).wait_and_throw();
    readers.drained();
    std::vector<float> bias(n_experts);
    queue.memcpy(bias.data(), l.bias.floats(), (size_t) n_experts * sizeof(float)).wait_and_throw();
    std::vector<int> idx(n_experts);
    std::iota(idx.begin(), idx.end(), 0);
    for (int e = 0; e < n_experts; ++e) {
        const float z = host[e];
        host[e] = (logit_bias ? z : 1.0f / (1.0f + std::exp(-z))) + bias[e];
    }
    std::partial_sort(idx.begin(), idx.begin() + n_used, idx.end(), [&](int a, int b) { return host[a] > host[b]; });
    l.predicted.assign(idx.begin(), idx.begin() + n_used);
}

void Engine::Impl::run_experts(int m, int ff, int tokens, int used) {
    // Slot = token * used + rank (the mixture's order); slots of one format group run in one launch.
    const int slots = tokens * used;
    const auto rb = [](uint32_t type, int cols) { const auto sh = q::shape(rows_of_columns(type)); return (size_t) cols / sh.elems * sh.bytes; };
    // Group the slots by (up, down) format: hot and cold experts of a hybrid differ.
    std::vector<std::pair<uint32_t, uint32_t>> kinds;
    std::vector<int> starts;
    int at = 0;
    bool dp4a = dp4a_experts && m % 32 == 0 && ff % 32 == 0;
    for (int r = 0; r < slots; ++r) {
        if (!rank_weights[r].up) continue;  // on the CPU
        const std::pair<uint32_t, uint32_t> k{rank_weights[r].up_type, rank_weights[r].down_type};
        if (std::find(kinds.begin(), kinds.end(), k) == kinds.end()) kinds.push_back(k);
        dp4a = dp4a && expert_kernel_supported(k.first) && expert_kernel_supported(k.second);
    }
    for (const auto & k : kinds) {
        starts.push_back(at);
        for (int r = 0; r < slots; ++r)
            if (rank_weights[r].up && rank_weights[r].up_type == k.first && rank_weights[r].down_type == k.second) {
                host_ptrs[at] = rank_weights[r].up;
                host_ptrs[slots + at] = rank_weights[r].down;
                host_map[at++] = r;
            }
    }
    starts.push_back(at);
    if (!at) return;
    const bool one = kinds.size() == 1 && at == slots;
    queue.memcpy(expert_ptrs, host_ptrs.data(), (size_t) 2 * slots * sizeof(const uint8_t *));
    if (!one) queue.memcpy(expert_map, host_map.data(), (size_t) slots * sizeof(int32_t));
    if (dp4a) {
        // One token: every slot reads the same input; more: slot s reads token s / used.
        int8_t * lq = tokens == 1 ? latent_q : chunk_q;
        float * ld = tokens == 1 ? latent_d : chunk_d;
        int8_t * hq = tokens == 1 ? hidden_q : chunk_hq;
        float * hd = tokens == 1 ? hidden_d : chunk_hd;
        quantize_blocks(queue, latent_in, tokens * m, lq, ld, false);
        for (size_t g = 0; g < kinds.size(); ++g)
            expert_matvec(queue, kinds[g].first, expert_ptrs + starts[g], rb(kinds[g].first, m), m, ff,
                          starts[g + 1] - starts[g], lq, ld, tokens == 1 ? 0 : m / 32, expert_up,
                          one ? nullptr : expert_map + starts[g], used);
        quantize_blocks(queue, expert_up, slots * ff, hq, hd, true);
        for (size_t g = 0; g < kinds.size(); ++g)
            expert_matvec(queue, kinds[g].second, expert_ptrs + slots + starts[g], rb(kinds[g].second, ff), ff, m,
                          starts[g + 1] - starts[g], hq, hd, ff / 32, expert_down,
                          one ? nullptr : expert_map + starts[g]);
    } else if (one && tokens == 1) {
        const auto [up_type, down_type] = kinds[0];
        packed_matvec_slots(queue, up_type, expert_ptrs, rb(up_type, m), m, ff, used, latent_in, 0, expert_up);
        relu_square(queue, expert_up, (size_t) used * ff);
        packed_matvec_slots(queue, down_type, expert_ptrs + used, rb(down_type, ff), ff, m, used, expert_up, ff,
                            expert_down);
    } else {
        for (int r = 0; r < slots; ++r) {
            const auto & w = rank_weights[r];
            if (!w.up) continue;
            auto * hidden = expert_up + (size_t) r * ff;
            packed_matvec(queue, w.up_type, w.up, rb(w.up_type, m), m, ff, latent_in + (size_t) (r / used) * m, hidden, 1);
            relu_square(queue, hidden, ff);
            packed_matvec(queue, w.down_type, w.down, rb(w.down_type, ff), ff, m, hidden, expert_down + (size_t) r * m, 1);
        }
    }
}

int32_t Engine::Impl::draft_token(const float * hidden) {
    Weight head = draft_output.data ? draft_output : output;
    // Q8_0R keeps its int8 rows and their scales in two row-major planes, so a row prefix is a valid matrix.
    const int rows = head.aux ? std::min(head.rows, std::max(1, draft_vocab)) : head.rows;
    head.rows = rows;
    mul(queue, head, hidden, output_device, 1);
    const auto * v = output_device;
    auto * pick = draft_pick;
    auto * sure = draft_sure;
    constexpr int threads = 1024;
    queue.parallel_for(sycl::nd_range<1>(threads, threads), [=](sycl::nd_item<1> it) {
        const int lane = (int) it.get_local_id(0);
        float best = -INFINITY;
        int at = 0;
        for (int i = lane; i < rows; i += threads)
            if (v[i] > best) best = v[i], at = i;
        const float top = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
        const int first = sycl::reduce_over_group(it.get_group(), best == top ? at : INT32_MAX, sycl::minimum<int>());
        float sum = 0;
        for (int i = lane; i < rows; i += threads) sum += sycl::exp(v[i] - top);
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (lane == 0) *pick = first, *sure = 1.0f / sum;
    });
    blocking([&] { queue.wait_and_throw(); });
    return *pick;
}

// One bounded vocabulary tile at a time. Reduce over all token IDs, breaking ties
// by the lowest ID just as the scalar argmax does.
void Engine::Impl::pick_tokens(const float * hidden, int count, int offset) {
    const int rows = vocab;
    for (int at = 0; at < count; at += head_tile) {
        const int n = std::min(head_tile, count - at);
        if (picks_left) {
            blocking([&] { queue.wait_and_throw(); });
            settle_picks();
        }
        mul(queue, output, hidden + (size_t) at * width, output_device, n);
        if (exact_output.data) {
            shortlist(hidden + (size_t) at * width, n, 3.0f);
            picks_at = offset + at, picks_left = n;
            continue;
        }
        const auto * values = output_device;
        auto * picks = draft_pick + offset + at;
        constexpr int threads = 1024;
        queue.parallel_for(sycl::nd_range<1>((size_t) n * threads, threads), [=](sycl::nd_item<1> it) {
            const int row = it.get_group(0), lane = it.get_local_id(0);
            const auto * v = values + (size_t) row * rows;
            float best = -INFINITY;
            int index = 0;
            for (int i = lane; i < rows; i += threads)
                if (v[i] > best) best = v[i], index = i;
            const float top = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
            const int first = sycl::reduce_over_group(it.get_group(), best == top ? index : INT32_MAX, sycl::minimum<int>());
            if (!lane) picks[row] = first;
        });
    }
}

// The tokens within a margin of each row's best, for the host.
void Engine::Impl::shortlist(const float * hidden, int count, float margin) {
    // By a kernel: a copy behind kernels that wait for the routing thread would hold up the engine it copies with.
    auto * kept = short_hidden.data();
    queue.parallel_for(sycl::range<1>((size_t) count * width), [=](sycl::id<1> i) { kept[i] = hidden[i]; });
    const auto * values = output_device;
    auto * found = short_count.data(), * ids = short_id.data();
    auto * scores = short_value.data();
    const int rows = vocab;
    constexpr int threads = 1024, cap = short_cap;
    queue.submit([&](sycl::handler & h) {
        sycl::local_accessor<int, 1> at(1, h);
        h.parallel_for(sycl::nd_range<1>((size_t) count * threads, threads), [=](sycl::nd_item<1> it) {
            const int row = it.get_group(0), lane = it.get_local_id(0);
            const auto * v = values + (size_t) row * rows;
            float best = -INFINITY;
            for (int i = lane; i < rows; i += threads) best = sycl::fmax(best, v[i]);
            if (!lane) at[0] = 0;
            sycl::group_barrier(it.get_group());
            const float floor = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>()) - margin;
            if (best >= floor)
                for (int i = lane; i < rows; i += threads) {
                    if (v[i] < floor) continue;
                    const int n = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                   sycl::access::address_space::local_space>(at[0]).fetch_add(1);
                    if (n < cap) ids[row * cap + n] = i, scores[row * cap + n] = v[i];
                }
            sycl::group_barrier(it.get_group());
            if (!lane) found[row] = at[0];
        });
    });
}

int Engine::Impl::rescore(int row, float * logits) {
    const int n = std::min(short_count[row], short_cap);
    if (n <= 0) return 0;  // not a number anywhere
    const auto * id = short_id.data() + (size_t) row * short_cap;
    const auto * value = short_value.data() + (size_t) row * short_cap;
    if (n == 1 && !logits) return id[0];
    std::array<int, short_cap> order;
    std::iota(order.begin(), order.begin() + n, 0);
    const int keep = std::min(n, short_keep);
    std::partial_sort(order.begin(), order.begin() + keep, order.begin() + n,
                      [&](int a, int b) { return value[a] != value[b] ? value[a] > value[b] : id[a] < id[b]; });
    float best = -INFINITY;
    int pick = id[order[0]];
    for (int i = 0; i < keep; ++i) {
        const int token = id[order[i]];
        const float v = q8_dot(exact_output.data + (size_t) token * exact_output.stride, short_hidden.data() + (size_t) row * width, width);
        if (v > best || (v == best && token < pick)) best = v, pick = token;
        if (logits) logits[token] = v;
    }
    return pick;
}

void Engine::Impl::settle_picks() {
    for (int i = 0; i < picks_left; ++i) draft_pick[picks_at + i] = rescore(i, nullptr);
    picks_left = 0;
}

void Engine::Impl::read_logits(const float * hidden, int count, float * out) {
    mul(queue, output, hidden, output_device, count);
    if (exact_output.data) shortlist(hidden, count, 10.0f);
    blocking([&] { queue.memcpy(out, output_device, (size_t) count * vocab * sizeof(float)).wait_and_throw(); });
    if (exact_output.data) for (int i = 0; i < count; ++i) rescore(i, out + (size_t) i * vocab);
}

void Engine::Impl::mtp_embed(int32_t token, const float * hidden) {
    auto & l = layers.back();
    embed(&token, 1, mtp_input);
    normalize(queue, mtp_input, mtp_input, l.mtp_enorm.floats(), nullptr, width, 1, eps);
    normalize(queue, hidden, mtp_input + width, l.mtp_hnorm.floats(), nullptr, width, 1, eps);
}

void Engine::Impl::mtp_prepare(const int32_t * tokens, int count, int pos) {
    auto & l = layers.back();
    if (count == 1) {
        embed(tokens, 1, mtp_input);
        normalize(queue, mtp_input, mtp_input, l.mtp_enorm.floats(), nullptr, width, 1, eps);
        normalize(queue, next_hidden, mtp_input + width, l.mtp_hnorm.floats(), nullptr, width, 1, eps);
    } else {
        // Gather all token embeddings in one launch and normalize both inputs together.
        const auto * table = embed_rows(tokens, count);
        const size_t stride = embedding.stride;
        const auto shape = q::shape(embedding.type);
        const uint32_t type = embedding.type;
        const int n = width;
        auto * input = mtp_input;
        if (shape.elems == 1) {
            queue.parallel_for(sycl::range<1>((size_t) count * n), [=](sycl::id<1> i) {
                const int row = i[0] / n, col = i[0] % n;
                const auto * p = table + (size_t) row * stride + (size_t) col * shape.bytes;
                input[(size_t) row * 2 * n + col] = type == q::F32 ? sycl::bit_cast<float>(q::rd32(p))
                                                                  : type == q::F16 ? q::f16(p) : q::bf16(p);
            });
        } else {
            queue.parallel_for(sycl::range<1>((size_t) count * n / 32), [=](sycl::id<1> i) {
                const int row = i[0] / (n / 32), block32 = i[0] % (n / 32);
                const int element = block32 * 32;
                const auto * p = table + (size_t) row * stride + (size_t) (element / shape.elems) * shape.bytes;
                q::decode32(type, p, (element % shape.elems) / 32, input + (size_t) row * 2 * n + element);
            });
        }
        const auto * prior = next_hidden, * hidden = mtp_hidden;
        const auto * en = l.mtp_enorm.floats(), * hn = l.mtp_hnorm.floats();
        const float epsilon = eps;
        queue.parallel_for(sycl::nd_range<1>((size_t) count * wg, wg), [=](sycl::nd_item<1> it) {
            const int row = it.get_group(0), lane = it.get_local_id(0);
            auto * dst = input + (size_t) row * 2 * n;
            const auto * prev = row ? hidden + (size_t) (row - 1) * n : prior;
            float es = 0, hs = 0;
            for (int i = lane; i < n; i += wg) { es += dst[i] * dst[i]; hs += prev[i] * prev[i]; }
            const float ea = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), es, sycl::plus<float>()) / n + epsilon);
            const float ha = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), hs, sycl::plus<float>()) / n + epsilon);
            for (int i = lane; i < n; i += wg) { dst[i] = dst[i] * ea * en[i]; dst[n + i] = prev[i] * ha * hn[i]; }
        });
    }
    mul(queue, l.mtp_proj, mtp_input, x, count);
    normalize(queue, x, x, l.attn_norm.floats(), nullptr, width, count, eps);
    for (int at = 0; at < count; at += part) {
        PartView view(*this, at);
        attention(l, std::min(part, count - at), pos + at, true);
    }
    queue.memcpy(next_hidden, mtp_hidden + (size_t) (count - 1) * width, (size_t) width * sizeof(float));
}

// Point the buffers at VRAM lent by the expert store (rows >= lend_rows), or back at their own.
void Engine::Impl::borrow(int rows) {
    const bool want = rows >= lend_rows;
    if (borrowed.empty() || want == borrowing) return;
    queue.wait_and_throw();
    if (want) store->lend(*copy_q);
    else store->take_back();
    borrowing = want;
    for (const auto & b : borrowed) *b.buffer = want ? b.lent : b.own;
    group_rows = want ? lent_group_rows : own_group_rows;
    if (group_out) {
        group_hidden = reinterpret_cast<sycl::half *>(expert_up);
        group_out = reinterpret_cast<sycl::half *>(expert_down);
    }
}

void Engine::Impl::forward_chunk(const int32_t * tokens, int count, int pos, bool all_logits, bool want_logits) {
    prof.active = prof.on == 3 ? count > 1 && count <= fast_check : prof.on && (count == 1) == (prof.on == 1);
    const auto hprof_start = std::chrono::steady_clock::now();
    if (prof.active) {
        queue.wait_and_throw();
        prof.last = std::chrono::steady_clock::now();
    }
    if (events && !runs_ahead(count)) route_job.drain();
    if (!seen.empty()) {
        visit_tokens.assign(tokens, tokens + count);
        if (runs_ahead(count)) foresee(visit_tokens, 4);
    }
    if (count >= lend_rows) borrow(count);
    if (streamable(count)) readers.pump();
    embed(tokens, count, x);
    auto * res = residual;
    auto * input = x;
    queue.parallel_for(sycl::range<1>((size_t) count * width), [=](sycl::id<1> i) {
        for (int j = 0; j < streams; ++j) res[i[0] * streams + j] = input[i];
    });
    const bool guess = store && guessing && count <= guess_max;
    const bool fuse = fuse_conn;
    bool prepared = false;
    for (int il = 0; il < depth; ++il) {
        auto & l = layers[il];
        if (count == 1 && il + 1 < depth && !store) {
            auto & next = layers[il + 1];
            if (next.experts) next.experts->prefetch(next.last_experts);
        }
        tick(il ? P_CONN : P_EMBED);
        if (predict && count == 1) predict_routes(il);
        if (!prepared) read_connection(x, l.attn.read, l.attn_norm, residual, count);
        prepared = false;
        if (count > part || (l.experts && streamable(count))) {
            prepared = stream_layer(l, count, pos, il);
            continue;
        }
        if (l.expert_hidden) read_connection(routed, l.moe_read, l.pre_exp_norm, residual, count);
        if (early_route && l.experts && cpu_tokens < 1) {
            route_begin(l, count);
            guessed = -1;
            if (guess) guess_routes(il, count);
            if (runs_ahead(count)) {
                const Ahead ahead{il, *route_event, guessed > il ? std::optional(guess_event) : std::nullopt, guessed};
                route_event.reset();
                visited = events->arm(il);
                summed = events->arm(depth + il);
                route_job.push([this, &l, il, count, ahead] {
                    try {
                        route_visit(l, count, (size_t) il, nullptr, &ahead);
                    } catch (...) {
                        events->signal(il);  // the GPU goes on, its results are dropped
                        events->signal(depth + il);
                        throw;
                    }
                });
            } else if (async_route && route_job.worker.joinable() && !prof.active)
                route_job.start([this, &l, il, count] { return route_visit(l, count, (size_t) il); });
        }
        tick(P_CONN);
        if (l.recurrent) {
            if (keep_inputs) queue.memcpy(replay.get() + (size_t) l.ordinal * replay_tokens * width, x,
                                          (size_t) count * width * sizeof(float));
            delta(l, count);
        }
        else attention(l, count, pos);
        tick(l.recurrent ? P_DELTA : P_ATTN);
        if (fuse && l.ffn_norm.data) write_read(l.attn, l.ffn.read, l.ffn_norm, count);
        else write_connection(l.attn, y, count);
        if (l.ffn_norm.data) {
            if (!fuse) read_connection(x, l.ffn.read, l.ffn_norm, residual, count);
            tick(P_CONN);
            feed_forward(l, count, il);
            if (fuse && il + 1 < depth) {
                const auto & next = layers[il + 1];
                write_read(l.ffn, next.attn.read, next.attn_norm, count);
                prepared = true;
            } else write_connection(l.ffn, y, count);
        }
    }
    tick(P_CONN);
    if (use_mtp || want_logits) {
        if (use_mtp || all_logits) {
            auto * hidden = use_mtp ? mtp_hidden : x;
            read_connection(hidden, head_read, head_norm, residual, count);
            if (want_logits && greedy) {
                pick_tokens(hidden, count, pos - position);
            } else if (want_logits && all_logits && count > 1) {
                // Bound device memory while sharing each head read across a tile of rows.
                for (int at = 0; at < count; at += head_tile) {
                    const int n = std::min(head_tile, count - at);
                    read_logits(hidden + (size_t) at * width, n, logits.data() + (size_t) (pos + at - position) * vocab);
                }
            } else if (want_logits) {
                for (int t = all_logits ? 0 : count - 1; t < count; ++t)
                    read_logits(hidden + (size_t) t * width, 1, logits.data() + (all_logits ? (size_t) (pos + t - position) * vocab : 0));
            }
            if (use_mtp) mtp_prepare(tokens, count, pos);
        } else {
            read_connection(x, head_read, head_norm, residual + (size_t) (count - 1) * width * streams, 1);
            if (greedy) pick_tokens(x, 1, 0);
            else read_logits(x, 1, logits.data());
        }
    }
    blocking([&] { queue.wait_and_throw(); });
    settle_picks();
    if (events) route_job.check();
    chunk_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hprof_start).count();
    if (timeline && count == 1) report_timeline();
    if (hprof.on == count) {
        hprof.wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hprof_start).count();
        if (++hprof.tokens == 32) {
            const double n = hprof.tokens;
            std::fprintf(stderr, "mistral5 host (ms/token): wall %.2f blocked %.2f (route waits %.2f) expert get %.2f -> host busy %.2f"
                                 " | routing-thread joins %.2f, cpu experts %.2f | reads %.1f ahead %.1f cpu %.1f admitted %.1f early %.1f of %.1f\n",
                         hprof.wall / n, hprof.blocked / n, hprof.route / n, (stats.get_ms - hprof.get0) / n,
                         (hprof.wall - hprof.blocked - (stats.get_ms - hprof.get0)) / n, hprof.join / n, hprof.cpu / n,
                         (stats.reads - hprof.reads0) / n, (stats.prefetched - hprof.pre0) / n, (stats.cpu - hprof.cpu0) / n, (stats.admitted - hprof.adm0) / n,
                         (stats.early - hprof.early0) / n, (stats.guessed - hprof.guessed0) / n);
            hprof = HostProf{};
            hprof.get0 = stats.get_ms, hprof.reads0 = stats.reads, hprof.cpu0 = stats.cpu, hprof.pre0 = stats.prefetched, hprof.adm0 = stats.admitted, hprof.early0 = stats.early, hprof.guessed0 = stats.guessed;
        }
    }
    if (prof.active) {
        tick(P_HEAD);
        prof.tokens += prof.on == 3 ? 1 : count;
        if (prof.tokens >= (prof.on == 2 ? 256 : 32)) {
            static const char * names[] = {"embed", "conn", "delta", "attn", "ffn", "route", "experts", "combine", "head"};
            double total = 0;
            std::fprintf(stderr, "mistral5 prof (ms/token): [get %.2f (read-wait %.2f sync %.2f x%.1f) cpu-wait %.2f]",
                         (stats.get_ms - prof.get0) / prof.tokens, (stats.read_wait_ms - prof.rw0) / prof.tokens,
                         (stats.sync_ms - prof.sy0) / prof.tokens, (double) (stats.syncs - prof.ns0) / prof.tokens,
                         (stats.cpu_wait_ms - prof.cpu0) / prof.tokens);
            prof.get0 = stats.get_ms;
            prof.cpu0 = stats.cpu_wait_ms;
            prof.rw0 = stats.read_wait_ms;
            prof.sy0 = stats.sync_ms;
            prof.ns0 = stats.syncs;
            for (int i = 0; i < P_COUNT; ++i) {
                std::fprintf(stderr, " %s %.2f", names[i], prof.ms[i] / prof.tokens);
                total += prof.ms[i];
                prof.ms[i] = 0;
            }
            std::fprintf(stderr, " | total %.2f\n", total / prof.tokens);
            prof.tokens = 0;
        }
    }
    if (predict && want_logits && predict_total)
        std::fprintf(stderr, "mistral5: predicted routes %.1f%% (%llu of %llu)\n", 100.0 * predict_hits / predict_total,
                     (unsigned long long) predict_hits, (unsigned long long) predict_total);
    if (report_cache && want_logits) {
        std::fprintf(stderr, "mistral5: expert visits gpu=%llu ram=%llu ssd=%llu cpu=%llu zero-copy=%llu admitted=%llu demoted=%llu skipped=%llu ahead=%llu\n",
                     (unsigned long long) stats.gpu_hits, (unsigned long long) stats.host_hits,
                     (unsigned long long) stats.reads, (unsigned long long) stats.cpu,
                     (unsigned long long) stats.zero_copy, (unsigned long long) stats.admitted,
                     (unsigned long long) stats.demoted, (unsigned long long) stats.skipped, (unsigned long long) stats.prefetched);
        if (stats.stream_ms > 0) {
            std::fprintf(stderr, "mistral5: streamed %.2f GB (%.2f from SSD) in %.0f ms; idle: GPU %.0f, PCIe %.0f, SSD %.0f ms; prefill %.0f ms\n",
                         stats.upload_bytes * 1e-9, stats.read_bytes * 1e-9, stats.stream_ms, stats.gpu_idle_ms,
                         stats.copy_idle_ms, stats.read_idle_ms, chunk_ms);
            stats.stream_ms = stats.gpu_idle_ms = stats.copy_idle_ms = stats.read_idle_ms = chunk_ms = 0;
            stats.upload_bytes = stats.read_bytes = 0;
        }
    }
    if (!profile_output.empty()) {
        trace_tokens += count;
        if (trace_tokens >= 32 || want_logits) {
            write_profile();
            trace_tokens = 0;
        }
    }
}

void Engine::Impl::load_profile(const std::string & path, std::vector<std::vector<uint64_t>> & profile) {
    std::ifstream in(path);
    std::string magic;
    int layer_count = 0, experts = 0;
    in >> magic >> layer_count >> experts;
    // A trunk-only trace is also valid for an MTP run.
    if (magic != "nemochonk-routing-v1" || layer_count < depth || layer_count > depth + 1 || experts != n_experts)
        throw std::runtime_error("mistral5: incompatible expert profile " + path);
    for (int il = 0; il < layer_count; ++il) {
        const bool has_experts = il >= depth || layers[il].expert_hidden;
        if (!has_experts) continue;
        for (int e = 0; e < n_experts; ++e) {
            uint64_t c;
            if (!(in >> c)) throw std::runtime_error("mistral5: truncated expert profile " + path);
            if (il < (int) profile.size() && !profile[il].empty()) profile[il][e] = c;
        }
    }
}

void Engine::Impl::write_profile() {
    // Readers see a complete trace even when a new request is updating it.
    const std::string tmp = profile_output + ".new";
    std::ofstream out(tmp, std::ios::trunc);
    out << "nemochonk-routing-v1 " << layers.size() << ' ' << n_experts << '\n';
    for (const auto & row : route_counts) {
        if (row.empty()) continue;
        for (auto hits : row) out << hits << ' ';
        out << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("mistral5: cannot write routing profile " + profile_output);
    std::filesystem::rename(tmp, profile_output);
}

// Before a check: its tokens' states are to go through the ring. After it: the state after `prefix` of them is the
// current one. KV entries beyond the committed position are overwritten.
void Engine::Impl::checkpoint(bool save, int prefix) {
    recording = save;
    if (save) {
        if (use_mtp) queue.memcpy(saved_hidden, next_hidden, width * sizeof(float));
        return;
    }
    select_state((state_slot + prefix) % state_slots);
}

void Engine::Impl::select_state(int slot) {
    state_slot = slot;
    for (auto & l : layers) {
        if (!l.recurrent) continue;
        l.history = l.histories + (size_t) slot * history_len;
        l.state = l.states + (size_t) slot * state_len;
    }
}

Engine::Impl::Snapshot Engine::Impl::capture() {
    Snapshot snap;
    snap.pos = position;
    if (position == 0) return snap;
    const size_t recurrent = std::count_if(layers.begin(), layers.end(), [](const auto & l) { return l.recurrent; });
    snap.state.resize(recurrent * (history_len + state_len));
    size_t at = 0;
    for (const auto & l : layers) {
        if (!l.recurrent) continue;
        queue.memcpy(snap.state.data() + at, l.history, history_len * sizeof(float));
        queue.memcpy(snap.state.data() + at + history_len, l.state, state_len * sizeof(float));
        at += history_len + state_len;
    }
    if (use_mtp) {
        snap.hidden.resize(width);
        queue.memcpy(snap.hidden.data(), next_hidden, (size_t) width * sizeof(float));
    }
    queue.wait_and_throw();
    return snap;
}

void Engine::Impl::apply(const Snapshot & snap) {
    select_state(0);
    size_t at = 0;
    for (const auto & l : layers) {
        if (!l.recurrent) continue;
        if (snap.pos) {
            queue.memcpy(l.history, snap.state.data() + at, history_len * sizeof(float));
            queue.memcpy(l.state, snap.state.data() + at + history_len, state_len * sizeof(float));
        } else {
            queue.memset(l.history, 0, history_len * sizeof(float));
            queue.memset(l.state, 0, state_len * sizeof(float));
        }
        at += history_len + state_len;
    }
    if (use_mtp) {
        if (snap.pos) queue.memcpy(next_hidden, snap.hidden.data(), (size_t) width * sizeof(float));
        else queue.memset(next_hidden, 0, (size_t) width * sizeof(float));
    }
    queue.wait_and_throw();
    position = snap.pos;
}

// The rows from pos on are about to be overwritten: snapshots past it lose theirs. Stashes have their own copy.
void Engine::Impl::invalidate(int pos) {
    std::erase_if(snapshots, [pos](const auto & entry) { return entry.second.pos > pos && !entry.second.rows; });
}

void Engine::Impl::check_bounds(const int32_t * tokens, int count, int pos) const {
    if (!tokens || count <= 0 || pos != position || pos < 0 || count > context - pos)
        throw std::runtime_error("mistral5: invalid token range or position");
    for (int i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= vocab) throw std::runtime_error("mistral5: invalid token ID");
}

Engine::Engine(sycl::queue & queue, const std::string & model, int context, int chunk)
    : impl_(std::make_unique<Impl>(queue, model, context, chunk)) {}
Engine::~Engine() = default;

int Engine::vocab() const { return impl_->vocab; }
int Engine::chunk() const { return impl_->batch; }
const std::vector<float> & Engine::confidence() const { return impl_->confidence; }

bool Engine::has_mtp() const { return impl_->use_mtp; }
int Engine::kv_bits(bool mtp) const {
    const auto & e = *impl_;
    if (mtp) return e.use_mtp ? (e.layers.back().keys8 ? 8 : 16) : 0;
    for (int i = 0; i < e.depth; ++i)
        if (!e.layers[i].recurrent) return e.layers[i].keys8 ? 8 : 16;
    return 0;
}

void Engine::Impl::replay_prefix(int keep) {
    for (int il = 0; il < depth; ++il) {
        auto & l = layers[il];
        if (!l.recurrent) continue;
        queue.memcpy(x, replay.get() + (size_t) l.ordinal * replay_tokens * width, (size_t) keep * width * sizeof(float));
        delta(l, keep);
    }
    queue.wait_and_throw();
}

const std::vector<float> & Engine::forward(const int32_t * tokens, int count, int pos, bool all_logits) {
    auto & e = *impl_;
    if (e.check_base.has_value()) throw std::runtime_error("mistral5: commit the pending check first");
    e.check_bounds(tokens, count, pos);
    e.invalidate(pos);
    if (!e.greedy) e.logits.resize((size_t) (all_logits ? count : 1) * e.vocab);
    try {
        e.borrow(std::min(count, e.batch));
        if (e.streaming)
            for (int i = 0; i < count; i += e.batch)
                for (int il = 0; il < e.depth && e.streamable(std::min(e.batch, count - i)); ++il)
                    if (e.layers[il].experts) e.readers.expect(*e.layers[il].experts, std::min(e.batch, count - i), e.stats);
        for (int i = 0; i < count; i += e.batch) {
            const int n = std::min(e.batch, count - i);
            e.forward_chunk(tokens + i, n, pos + i, all_logits, all_logits || i + n == count);
        }
        if (e.streamable(std::min(e.batch, count))) e.readers.stream_reset();
    } catch (...) {
        e.readers.stream_reset();
        e.position = -1;  // a named snapshot can still recover the sequence
        throw;
    }
    e.position = pos + count;
    return e.logits;
}

int Engine::max_sample_check() const {
    return std::min(sample_check_limit, impl_->batch);
}

int Engine::max_greedy_check() const {
    return std::min(max_copy, impl_->batch);
}

void Engine::greedy(const int32_t * tokens, int count, int pos, int32_t * out, bool check) {
    auto & e = *impl_;
    if (!check && count != 1) throw std::runtime_error("mistral5: greedy step requires one token");
    struct Reset {
        bool & flag;
        ~Reset() { flag = false; }
    } reset{e.greedy};
    e.greedy = true;
    if (check) verify(tokens, count, pos);
    else forward(tokens, 1, pos);
    if (out) std::copy_n(e.draft_pick, count, out);
}

const std::vector<float> & Engine::verify(const int32_t * tokens, int count, int pos) {
    auto & e = *impl_;
    if (e.check_base || count > (e.greedy ? max_greedy_check() : max_sample_check())) throw std::runtime_error("mistral5: invalid speculative check");
    e.check_bounds(tokens, count, pos);
    std::vector<int32_t> proposed(tokens, tokens + count);
    Impl::Snapshot base;
    if (count <= fast_check && count <= e.batch) {
        base.device = true;
        base.pos = pos;
        e.checkpoint(true);
    } else {
        base = e.capture();
        if (count > fast_check && setting("ARCANGEL_MISTRAL5_REPLAY", 1, 1)) {
            const size_t recurrent = std::count_if(e.layers.begin(), e.layers.begin() + e.depth,
                                                   [](const auto & l) { return l.recurrent; });
            if (e.replay_tokens < (size_t) count) {
                const size_t tokens = std::max<size_t>(count, 64);
                auto * p = sycl::malloc_host<float>(recurrent * tokens * e.width, e.queue);
                if (p) {
                    auto & q = e.queue;
                    e.queue.wait_and_throw();
                    e.replay = {p, [&q](float * f) { sycl::free(f, q); }};
                    e.replay_tokens = tokens;
                }
            }
            e.keep_inputs = e.replay_tokens >= (size_t) count;
        }
    }
    e.replay_count = 0;
    try {
        forward(tokens, count, pos, true);
        if (e.keep_inputs) e.replay_count = count;
        e.keep_inputs = false;
    } catch (...) {
        e.keep_inputs = false;
        e.recording = false;
        if (base.device) {
            e.checkpoint(false);
            e.position = pos;
        } else e.apply(base);
        throw;
    }
    e.recording = false;
    e.check_base.emplace(std::move(base));
    e.check_tokens = std::move(proposed);
    return e.logits;
}

void Engine::commit(int keep) {
    auto & e = *impl_;
    if (!e.check_base || keep < 0 || (size_t) keep > e.check_tokens.size())
        throw std::runtime_error("mistral5: invalid commit length");
    if (e.check_base->device) {
        e.checkpoint(false, keep);
        e.position = e.check_base->pos + keep;
        if (e.use_mtp && (size_t) keep != e.check_tokens.size())
            e.queue.memcpy(e.next_hidden, keep ? e.mtp_hidden + (size_t) (keep - 1) * e.width : e.saved_hidden, (size_t) e.width * sizeof(float));
    } else if ((size_t) keep != e.check_tokens.size() && keep <= e.replay_count) {
        // The attention caches already hold the prefix. Only the recurrent states need it again.
        e.apply(*e.check_base);
        try {
            if (keep) {
                e.replay_prefix(keep);
                if (e.use_mtp) {
                    e.queue.memcpy(e.next_hidden, e.mtp_hidden + (size_t) (keep - 1) * e.width,
                                   (size_t) e.width * sizeof(float)).wait_and_throw();
                }
            }
        } catch (...) {
            e.apply(*e.check_base);
            e.replay_count = 0;
            throw;
        }
        e.position += keep;
    } else if ((size_t) keep != e.check_tokens.size()) {
        e.apply(*e.check_base);
        try {
            for (int i = 0; i < keep; i += e.batch)
                e.forward_chunk(e.check_tokens.data() + i, std::min(e.batch, keep - i), e.position + i, false, false);
        } catch (...) {
            e.apply(*e.check_base);
            throw;
        }
        e.position += keep;
    }
    e.check_base.reset();
    e.check_tokens.clear();
    e.replay_count = 0;
}

std::vector<int32_t> Engine::draft(int32_t token, int pos, int count) {
    auto & e = *impl_;
    if (!e.use_mtp || e.check_base.has_value()) throw std::runtime_error("mistral5: MTP is unavailable");
    e.check_bounds(&token, 1, pos);
    e.invalidate(pos);
    std::vector<int32_t> result;
    e.confidence.clear();
    auto & l = e.layers.back();
    const auto * hidden = e.next_hidden;
    const auto seed = token;
    float sure = 1;  // that every draft so far is right
    e.guessed = -1;
    e.foresee({token}, 2);
    for (int t = 0; t < count && pos + t < e.context; ++t) {
        e.mtp_embed(token, hidden);
        mul(e.queue, l.mtp_proj, e.mtp_input, e.draft_hidden, 1);
        normalize(e.queue, e.draft_hidden, e.x, l.attn_norm.floats(), nullptr, e.width, 1, e.eps);
        // The MoE input is the block input's norm: route it before the attention so its uploads overlap that.
        const bool early = l.pre_exp_norm.data && e.early_route && e.cpu_tokens < 1;
        if (early) {
            normalize(e.queue, e.draft_hidden, e.routed, l.pre_exp_norm.floats(), nullptr, e.width, 1, e.eps);
            e.route_begin(l, 1);
            if (e.async_route && e.route_job.worker.joinable() && !e.prof.active)
                e.route_job.start([&e, &l] { return e.route_visit(l, 1, (size_t) e.depth); });
        }
        e.attention(l, 1, pos + t);
        if (l.pre_exp_norm.data && !early)
            normalize(e.queue, e.draft_hidden, e.routed, l.pre_exp_norm.floats(), nullptr, e.width, 1, e.eps);
        add(e.queue, e.draft_hidden, e.y, e.width);
        normalize(e.queue, e.draft_hidden, e.x, l.ffn_norm.floats(), nullptr, e.width, 1, e.eps);
        if (!l.pre_exp_norm.data) e.queue.memcpy(e.routed, e.x, (size_t) e.width * sizeof(float));
        e.feed_forward(l, 1, e.depth);
        if (t == 0) e.foresee({seed}, 8);  // behind the draft's own experts
        add(e.queue, e.draft_hidden, e.y, e.width);
        normalize(e.queue, e.draft_hidden, e.draft_hidden, l.mtp_final.floats(), nullptr, e.width, 1, e.eps);
        token = e.draft_token(e.draft_hidden);
        sure *= *e.draft_sure;
        if (e.draft_sure_only && sure < (t ? 0.75f : 0.55f)) break;
        result.push_back(token);
        e.confidence.push_back(*e.draft_sure);
        if (e.draft_sure_only && sure < 0.9f) break;
        hidden = e.draft_hidden;
    }
    return result;
}

void Engine::save(int id, int pos) {
    auto & e = *impl_;
    if (pos < 0 || pos != e.position || e.check_base.has_value()) throw std::runtime_error("mistral5: cannot save this position");
    e.snapshots.insert_or_assign(id, e.capture());
}

int Engine::restore(int id) {
    auto & e = *impl_;
    const auto it = e.snapshots.find(id);
    if (it == e.snapshots.end()) return -1;
    if (const auto & snap = it->second; snap.rows) {
        // another conversation's rows replace the live ones, which every plain snapshot relies on
        std::erase_if(e.snapshots, [](const auto & entry) { return entry.second.pos > 0 && !entry.second.rows; });
        e.position = -1;  // until apply: a failed copy leaves no usable sequence
        const uint8_t * from = snap.rows.get();
        e.each_kv([&](uint8_t * array, size_t bytes) {
            if (snap.pos) e.queue.memcpy(array, from, snap.pos * bytes);
            from += snap.pos * bytes;
        });
    }
    e.apply(it->second);
    e.check_base.reset();
    e.check_tokens.clear();
    return e.position;
}

void Engine::drop(int id) { impl_->snapshots.erase(id); }

size_t Engine::stash_bytes_per_token() const {
    size_t bytes = 0;
    impl_->each_kv([&](uint8_t *, size_t b) { bytes += b; });
    return bytes;
}

void Engine::stash(int src, int dst) {
    auto & e = *impl_;
    const auto it = e.snapshots.find(src);
    if (it == e.snapshots.end()) throw std::runtime_error("mistral5: stash: no snapshot " + std::to_string(src));
    Impl::Snapshot snap = it->second;
    if (!snap.rows) {
        const size_t n = snap.pos;
        snap.rows = std::shared_ptr<uint8_t[]>(new uint8_t[std::max<size_t>(1, n * stash_bytes_per_token())]);
        uint8_t * to = snap.rows.get();
        e.each_kv([&](uint8_t * array, size_t bytes) {
            if (n) e.queue.memcpy(to, array, n * bytes);
            to += n * bytes;
        });
        e.queue.wait_and_throw();
    }
    e.snapshots.insert_or_assign(dst, std::move(snap));
}

}  // namespace ink::mistral5
