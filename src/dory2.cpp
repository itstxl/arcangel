#include "dory2.h"

#include "device.h"
#include "gguf_file.h"
#include "model.h"
#include "quant.h"
#include "weight_ops.h"

#ifdef INK_MKL
#include <oneapi/mkl.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <stdexcept>

namespace ink::dory2 {

namespace {

constexpr int conv_width = 4;
constexpr int check_limit = 16;   // tokens a speculative check may hold
constexpr int key_chunk = 1024;   // keys an attention work-group scores in the small-batch kernel
constexpr int small_batch = 8;    // up to here attention runs in that kernel, above it through oneMKL
#ifdef INK_MKL
constexpr size_t score_cap = size_t{32} << 20;  // attention scores held at once while reading a prompt
#endif

struct Mat {
    W w;
    float alpha = 1.0f;
    int cols = 0, rows = 0;
};

struct Layer {
    char kind = 0;  // 'M' delta product, '*' attention, '-' MLP
    const float * norm = nullptr;
    Mat q, k, v, out;                  // M and *
    Mat gate, alpha, beta;             // M
    const float * decay = nullptr, * dt = nullptr, * conv = nullptr, * state_norm = nullptr;
    Mat up, down;                      // -
    Mat adapter_down, adapter_up;      // conditioned layers
};

// What the loop conditioning comes to for one layer at one loop: constants of the loop count, computed at load.
struct Cond {
    const float * scale = nullptr, * shift = nullptr, * gate = nullptr, * adapter = nullptr;
};

struct Seam {
    const float * scale = nullptr, * shift = nullptr, * mix = nullptr, * exit = nullptr;
};

struct Visit {
    int layer = 0;
    int state = -1;  // delta products: which recurrent state
    int kv = -1;     // attention: which K/V cache
    Cond cond;
};

struct Cache {
    // [kv head][context][head_dim]; 8 bits: int8 with an f16 scale per 32 values
    sycl::half * k = nullptr, * v = nullptr;
    int8_t * k8 = nullptr, * v8 = nullptr;
    sycl::half * ks = nullptr, * vs = nullptr;
};

float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

}  // namespace

struct Engine::Impl {
    sycl::queue & queue;
    std::vector<void *> allocs;
    std::unique_ptr<GgufFile> file;
    int context, batch, bits;
    int width = 0, ff = 0, vocab = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int n_in = 0, n_rec = 0, n_out = 0, n_loops = 2, max_loops = 4, open_loops = 4, n_cond = 0, rank = 0;
    int val = 0, key = 0, key_width = 0, value_heads = 0, key_heads = 0, value_width = 0, steps = 0, channels = 0;
    bool input_mixing = false, last_loop = false;
    float eps = 0;
    size_t history_len = 0, state_len = 0;
    uint64_t weight_bytes = 0;

    std::vector<Layer> layers;
    // What a loop count runs. The counts share the caches and states: a plan with L loops uses the first n_caches of
    // `caches` and the first n_states of `states`, so what they hold is only valid for the plan that wrote it.
    struct Plan {
        std::vector<Visit> visits;
        std::vector<Seam> seams;
        int n_caches = 0, n_states = 0;
    };
    std::vector<Plan> plans;  // [loops - 1], up to open_loops
    const Plan & plan() const { return plans[n_loops - 1]; }
    std::vector<Cache> caches;
    const GgufTensor * embedding = nullptr;
    Mat output, state_update;
    const float * output_norm = nullptr, * entry_norm = nullptr, * state_bias = nullptr, * state_alpha = nullptr;
    int n_states = 0;
    float * states = nullptr;       // [n_states][history_len + state_len]
    float * base_states = nullptr;  // the states before a check
    float * check_inputs = nullptr; // [n_states][check_limit][width]

    // scratch
    float * h, * x, * y, * input_h, * state_h, * loop_h;
    float * qp, * kp, * vp, * zp, * ap, * bp, * mix, * wide, * low, * logits_dev;
    float * host_embed = nullptr;
    float * partial = nullptr;
#ifdef INK_MKL
    sycl::half * dense_q = nullptr, * dense_k = nullptr, * dense_v = nullptr, * probs = nullptr;
    float * scores = nullptr, * attn_rows = nullptr, * row_sums = nullptr;
#endif

    int position = 0;
    std::vector<float> logits;
    struct Snapshot {
        int pos = 0;
        int loops = 0;  // the loop count it was read with
        std::vector<float> state;
        std::shared_ptr<uint8_t[]> rows;  // stashes: every cache's rows [0, pos), in each_kv's order
    };
    std::map<int, Snapshot> snapshots;
    int check_base = -1, check_count = 0;  // a pending check's position and length
    bool recording = false;
    std::string tap_dir;
    int tap_step = 0;

    Impl(sycl::queue & q, const std::string & model, int n_ctx, int chunk, int kv_bits);
    ~Impl() {
        try {
            queue.wait();
        } catch (...) {
        }
        for (void * p : allocs) sycl::free(p, queue);
        dense_scratch_free(queue);
    }

    template <typename T> T * device(size_t n) {
        T * p = sycl::malloc_device<T>(n, queue);
        if (!p) throw std::runtime_error("dory2: not enough GPU memory");
        allocs.push_back(p);
        return p;
    }

    const GgufTensor & tensor(const std::string & name, int cols, int rows) const {
        const auto * t = file->tensor(name);
        if (!t || t->ne[0] != cols || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1)
            throw std::runtime_error("dory2: missing or invalid tensor " + name);
        return *t;
    }
    std::vector<float> host_floats(const std::string & name, int cols, int rows) const;
    float scale_of(const std::string & name) const;
    const float * vector(const std::string & name, int cols, int rows = 1);
    const float * upload(const std::vector<float> & v) {
        float * p = device<float>(v.size());
        queue.memcpy(p, v.data(), v.size() * sizeof(float)).wait_and_throw();
        weight_bytes += v.size() * sizeof(float);
        return p;
    }
    Mat matrix(const std::string & name, int cols, int rows);
    // bias + weight . c for a conditioning head, on the host in float
    std::vector<float> head(const std::string & name, const std::vector<float> & c, int rows, float add) const;

    float * history(int s) const { return states + (size_t) s * (history_len + state_len); }
    template <typename F> void each_kv(int loops, F f) const {
        for (int at = 0; at < plans[loops - 1].n_caches; ++at) {
            const auto & c = caches[at];
            for (int i = 0; i < kv_heads; ++i) {
                const size_t row = (size_t) i * context;
                if (bits == 16) {
                    f((uint8_t *) (c.k + row * head_dim), head_dim * sizeof(sycl::half));
                    f((uint8_t *) (c.v + row * head_dim), head_dim * sizeof(sycl::half));
                } else {
                    f((uint8_t *) (c.k8 + row * head_dim), (size_t) head_dim);
                    f((uint8_t *) (c.v8 + row * head_dim), (size_t) head_dim);
                    f((uint8_t *) (c.ks + row * (head_dim / 32)), head_dim / 32 * sizeof(sycl::half));
                    f((uint8_t *) (c.vs + row * (head_dim / 32)), head_dim / 32 * sizeof(sycl::half));
                }
            }
        }
    }

    void mul(std::initializer_list<std::pair<const Mat *, float *>> list, const float * in, int count);
    void embed(const int32_t * tokens, int count);
    void delta(const Visit & v, const float * in, float * out, int count);
    void attention(const Visit & v, int count, int pos);
    template <bool KV8> void attend_small(const Cache & c, int count, int pos);
#ifdef INK_MKL
    void attend_large(const Cache & c, int count, int pos);
#endif
    void visit(const Visit & v, int count, int pos);
    void forward_chunk(const int32_t * tokens, int count, int pos, bool all, bool want);
    void write_tap(int index, int count);

    void check_bounds(const int32_t * tokens, int count, int pos) const;
    Snapshot capture();
    void apply(const Snapshot & s);
};

std::vector<float> Engine::Impl::host_floats(const std::string & name, int cols, int rows) const {
    const auto & t = tensor(name, cols, rows);
    const auto shape = q::shape(t.type);
    if (!shape.elems) throw std::runtime_error("dory2: unsupported weight format in " + name);
    const size_t n = (size_t) cols * rows;
    std::vector<float> out(n);
    if (shape.elems == 1) {
        for (size_t i = 0; i < n; ++i) {
            const uint8_t * p = t.data + i * shape.bytes;
            out[i] = t.type == q::F32 ? sycl::bit_cast<float>(q::rd32(p)) : t.type == q::F16 ? q::f16(p) : q::bf16(p);
        }
    } else {
        for (size_t i = 0; i < n; i += 32)
            q::decode32(t.type, t.data + i / shape.elems * shape.bytes, (int) (i % shape.elems) / 32, out.data() + i);
    }
    const float s = scale_of(name);
    if (s != 1.0f)
        for (float & f : out) f *= s;
    return out;
}

// NVFP4 matrices carry one more factor for the whole matrix, stored next to them as NAME.scale (llama.cpp's convention).
float Engine::Impl::scale_of(const std::string & name) const {
    if (!name.ends_with(".weight")) return 1.0f;
    const auto * t = file->tensor(name.substr(0, name.size() - 6) + "scale");
    if (!t) return 1.0f;
    if (t->type != q::F32 || t->n_elements() != 1) throw std::runtime_error("dory2: unsupported scale of " + name);
    float s;
    std::memcpy(&s, t->data, sizeof(s));
    return s;
}

const float * Engine::Impl::vector(const std::string & name, int cols, int rows) { return upload(host_floats(name, cols, rows)); }

Mat Engine::Impl::matrix(const std::string & name, int cols, int rows) {
    const auto & t = tensor(name, cols, rows);
    Mat m;
    m.cols = cols;
    m.rows = rows;
    m.alpha = scale_of(name);
    m.w = load_weight(queue, &t, name, weight_bytes, allocs, true);
    if (m.w.ktype != q::BF16 && m.w.ktype != q::Q8_0R && m.w.ktype != q::NVFP4R)
        throw std::runtime_error("dory2: " + name + " is in a format this engine does not run (BF16, Q8_0 and NVFP4 are)");
    file->release(t.data, t.n_bytes);
    return m;
}

std::vector<float> Engine::Impl::head(const std::string & name, const std::vector<float> & c, int rows, float add) const {
    const int cols = (int) c.size();
    const auto w = host_floats(name + ".weight", cols, rows);
    auto out = host_floats(name + ".bias", rows, 1);
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int i = 0; i < cols; ++i) s += (double) w[(size_t) r * cols + i] * c[i];
        out[r] += (float) s + add;
    }
    return out;
}

Engine::Impl::Impl(sycl::queue & q, const std::string & model, int n_ctx, int chunk, int kv_bits)
    : queue(q), file(std::make_unique<GgufFile>(model)), context(n_ctx), bits(kv_bits) {
    const auto & f = *file;
    if (f.get("general.architecture").s != "dory2") throw std::runtime_error("dory2: expected a dory2 GGUF");
    if (bits != 8 && bits != 16) throw std::runtime_error("dory2: the K/V cache takes 8 or 16 bits");
    const auto dim = [&](const char * suffix, int max) {
        const int64_t n = f.get(std::string("dory2.") + suffix).as_int();
        if (n <= 0 || n > max) throw std::runtime_error(std::string("dory2: unsupported ") + suffix);
        return (int) n;
    };
    width = dim("embedding_length", 8192);
    ff = dim("feed_forward_length", 32768);
    heads = dim("attention.head_count", 256);
    kv_heads = dim("attention.head_count_kv", 256);
    head_dim = dim("attention.key_length", 1024);
    n_in = dim("input_layer_count", 512);
    n_rec = dim("recurrent_layer_count", 512);
    n_out = dim("output_layer_count", 512);
    max_loops = dim("loop_conditioning.max_loops", 16);
    n_cond = dim("loop_conditioning.hidden_size", width);
    rank = dim("loop_adapter_rank", width);
    val = dim("ssm.inner_size", 16384);
    key_width = dim("ssm.state_size", 1024);
    value_heads = dim("ssm.time_step_rank", 1024);
    key_heads = dim("ssm.group_count", 1024);
    steps = dim("ssm.householder_count", 16);
    input_mixing = f.get("dory2.loop_input_mixing").b;
    eps = (float) f.get("dory2.attention.layer_norm_rms_epsilon").as_float();
    const std::string pattern = f.get("dory2.layer_pattern").s;
    const auto * tokens = f.tensor("token_embd.weight");
    if (!tokens) throw std::runtime_error("dory2: missing tensor token_embd.weight");
    vocab = (int) tokens->ne[1];
    // The kernels below are written for the released 4B's shapes; other sizes that keep these relations work too.
    if (n_cond % 2 || heads % kv_heads || head_dim % 128 || value_heads % key_heads || val % value_heads || key_width != 64 ||
        val % key_heads || dim("ssm.conv_kernel", 16) != conv_width || (int) pattern.size() != n_in + n_rec + n_out ||
        dim("block_count", 1536) != n_in + n_rec + n_out || heads / kv_heads > 4 || width % 128 || val % 128)
        throw std::runtime_error("dory2: unsupported model shape");
    value_width = val / value_heads;
    key = key_heads * key_width;
    channels = steps * val + (steps + 1) * key;
    history_len = (size_t) channels * (conv_width - 1);
    state_len = (size_t) val * key_width;

    if (const char * e = getenv("ARCANGEL_DORY_LOOPS"); e && *e) n_loops = std::atoi(e);
    if (n_loops < 1 || n_loops > max_loops)
        throw std::runtime_error("ARCANGEL_DORY_LOOPS: 1 to " + std::to_string(max_loops) + " loops");
    open_loops = max_loops;
    bool lower = true;  // without a setting: fewer loops when the K/V of all of them does not fit
    if (const char * e = getenv("ARCANGEL_DORY_MAX_LOOPS"); e && *e) open_loops = std::atoi(e), lower = false;
    if (open_loops < n_loops || open_loops > max_loops)
        throw std::runtime_error("ARCANGEL_DORY_MAX_LOOPS: " + std::to_string(n_loops) + " (the default loop count) to " +
                                 std::to_string(max_loops));
    if (const char * e = getenv("ARCANGEL_DORY_KV"); e && *e) {
        if (std::string(e) == "last_loop") last_loop = true;
        else if (std::string(e) != "per_loop") throw std::runtime_error("ARCANGEL_DORY_KV: per_loop or last_loop");
    }
    if (context < 1) throw std::runtime_error("dory2: invalid context length");

    // The visits a token makes: the input layers, the recurrent ones once a loop, the output ones.
    for (int loops = 1; loops <= open_loops; ++loops) {
        Plan p;
        const auto add_visit = [&](int layer, int loop) {
            Visit v;
            v.layer = layer;
            const char kind = pattern[layer];
            if (kind == 'M') v.state = p.n_states++;
            else if (kind == '*') {
                if (last_loop && loop > 0)  // the first loop's cache, overwritten by every later loop
                    v.kv = p.visits[p.visits.size() - n_rec].kv;
                else v.kv = p.n_caches++;
            } else if (kind != '-') throw std::runtime_error("dory2: unknown layer kind in layer_pattern");
            p.visits.push_back(v);
        };
        for (int i = 0; i < n_in; ++i) add_visit(i, 0);
        for (int k = 0; k < loops; ++k)
            for (int i = 0; i < n_rec; ++i) add_visit(n_in + i, k);
        for (int i = 0; i < n_out; ++i) add_visit(n_in + n_rec + i, 0);
        plans.push_back(std::move(p));
    }

    // Memory: everything is allocated here, so a context that does not fit fails now with numbers.
    embedding = &tensor("token_embd.weight", width, vocab);
    uint64_t weights = 0;
    for (const auto & t : f.tensors())
        if (&t != embedding) weights += t.n_bytes;
    const size_t row = bits == 16 ? head_dim * 4 : head_dim * 2 + head_dim / 32 * 4;
    const auto kv_bytes = [&](int loops) { return (uint64_t) plans[loops - 1].n_caches * kv_heads * context * row; };
    const int part = heads / kv_heads * (head_dim + 2);
    const auto scratch = [&](int c) {
        uint64_t n = (uint64_t) c * (6 * (uint64_t) width + key + 2 * (uint64_t) steps * (key + val) + key + 2 * (uint64_t) val +
                                     (steps + 1) * (uint64_t) value_heads + std::max(ff, std::max(val, heads * head_dim)) + rank);
        n += (uint64_t) std::min(c, small_batch) * kv_heads * ((context + key_chunk - 1) / key_chunk) * part;
        n *= sizeof(float);
        n += (uint64_t) c * std::max(width, ff) * 2 + (uint64_t) width * ff * 2;  // dense_matmul's f16 copies
#ifdef INK_MKL
        n += score_cap * 6 + (uint64_t) c * heads * head_dim * 6 + (bits == 8 ? (uint64_t) context * head_dim * 4 : 0);
#endif
        return n;
    };
    const auto fixed = [&](int loops) {
        const uint64_t n = plans[loops - 1].n_states;
        return weights + kv_bytes(loops) + (2 * n * (history_len + state_len) + n * check_limit * width +
                                            (uint64_t) check_limit * vocab) * sizeof(float);
    };
    const uint64_t free_bytes = describe(queue.get_device()).free_bytes;
    const auto fits = [&](int loops, int c) {
        return !free_bytes || fixed(loops) + scratch(c) + vram_margin_bytes() <= free_bytes;
    };
    if (lower)
        while (open_loops > n_loops && !fits(open_loops, chunk > 0 ? chunk : 512)) --open_loops;
    plans.resize(open_loops);
    n_states = plans.back().n_states;  // the largest plan's
    caches.resize(plans.back().n_caches);
    const uint64_t kv = kv_bytes(open_loops);
    batch = chunk > 0 ? chunk : fits(open_loops, 1024) ? 1024 : fits(open_loops, 512) ? 512 : 256;
    batch = std::min(std::max(batch, check_limit), std::max(context, check_limit));
    Model::check_fits(queue, fixed(open_loops) + scratch(batch), "Dory 2.0 at " + std::to_string(context) + " tokens of context and " +
                      std::to_string(open_loops) + " loops");

    layers.resize(pattern.size());
    for (int i = 0; i < (int) layers.size(); ++i) {
        auto & l = layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        l.kind = pattern[i];
        l.norm = vector(p + "attn_norm.weight", width);
        if (l.kind == '-') {
            l.up = matrix(p + "ffn_up.weight", width, ff);
            l.down = matrix(p + "ffn_down.weight", ff, width);
        } else if (l.kind == '*') {
            l.q = matrix(p + "attn_q.weight", width, heads * head_dim);
            l.k = matrix(p + "attn_k.weight", width, kv_heads * head_dim);
            l.v = matrix(p + "attn_v.weight", width, kv_heads * head_dim);
            l.out = matrix(p + "attn_output.weight", heads * head_dim, width);
        } else {
            l.q = matrix(p + "attn_q.weight", width, key);
            l.k = matrix(p + "attn_k.weight", width, steps * key);
            l.v = matrix(p + "attn_v.weight", width, steps * val);
            l.gate = matrix(p + "attn_gate.weight", width, val);
            l.alpha = matrix(p + "ssm_alpha.weight", width, value_heads);
            l.beta = matrix(p + "ssm_beta.weight", width, steps * value_heads);
            l.out = matrix(p + "ssm_out.weight", val, width);
            l.decay = vector(p + "ssm_a", value_heads);
            l.dt = vector(p + "ssm_dt.bias", value_heads);
            l.conv = vector(p + "ssm_conv1d.weight", conv_width, channels);
            l.state_norm = vector(p + "ssm_norm.weight", val);
        }
        if (i >= n_in) {
            l.adapter_down = matrix(p + "loop_adapter_down.weight", width, rank);
            l.adapter_up = matrix(p + "loop_adapter_up.weight", rank, width);
        }
    }
    output = matrix("output.weight", width, vocab);
    state_update = matrix("state_update.weight", width, width);
    output_norm = vector("output_norm.weight", width);
    entry_norm = vector("loop_entry_norm.weight", width);
    state_bias = vector("state_update.bias", width);
    auto raw_alpha = host_floats("state_alpha.weight", width, 1);
    for (float & a : raw_alpha) a = std::max(a, 0.0f) + std::log1p(std::exp(-std::fabs(a)));
    state_alpha = upload(raw_alpha);

    // The conditioning depends only on the loop and the loop count.
    for (int loops = 1; loops <= open_loops; ++loops) {
        auto & p = plans[loops - 1];
        std::vector<std::vector<float>> conditions;
        const float budget = (float) std::min(loops, max_loops) / max_loops;
        for (int k = 0; k < loops; ++k) {
            std::vector<float> in;
            const int half = n_cond / 2;
            for (const float value : {(float) (k + 1) / loops, budget}) {
                for (const bool sine : {false, true})
                    for (int i = 0; i < half; ++i) {
                        const float arg = 100.0f * value * std::exp(-std::log(100.0f) / half * i);
                        in.push_back(sine ? std::sin(arg) : std::cos(arg));
                    }
            }
            auto c = head("loop_cond_up", in, n_cond, 0.0f);
            for (float & v : c) v = v / (1.0f + std::exp(-v));
            conditions.push_back(head("loop_cond_down", c, n_cond, 0.0f));
            Seam s;
            const auto & cond = conditions.back();
            if (k > 0) {
                s.scale = upload(head("loop_entry_gamma", cond, width, 1.0f));
                s.shift = upload(head("loop_entry_beta", cond, width, 0.0f));
                if (input_mixing) s.mix = upload(head("loop_input_mix", cond, width, 0.0f));
            }
            s.exit = upload(head("loop_exit_gate", cond, width, k == 0 ? 1.0f : 0.0f));
            p.seams.push_back(s);
        }
        for (int i = 0; i < (int) p.visits.size(); ++i) {
            auto & v = p.visits[i];
            if (v.layer < n_in) continue;
            const auto & c = conditions[v.layer < n_in + n_rec ? (i - n_in) / n_rec : loops - 1];
            const std::string name = "blk." + std::to_string(v.layer) + ".loop_";
            v.cond.scale = upload(head(name + "gamma", c, width, 1.0f));
            v.cond.shift = upload(head(name + "beta", c, width, 0.0f));
            v.cond.gate = upload(head(name + "gate", c, width, 1.0f));
            v.cond.adapter = upload(head(name + "adapter_gate", c, rank, 0.0f));
        }
    }

    const size_t kv_values = (size_t) kv_heads * context * head_dim;
    for (auto & c : caches) {
        if (bits == 16) {
            c.k = device<sycl::half>(kv_values);
            c.v = device<sycl::half>(kv_values);
        } else {
            c.k8 = device<int8_t>(kv_values);
            c.v8 = device<int8_t>(kv_values);
            c.ks = device<sycl::half>(kv_values / 32);
            c.vs = device<sycl::half>(kv_values / 32);
        }
    }
    states = device<float>((size_t) n_states * (history_len + state_len));
    base_states = device<float>((size_t) n_states * (history_len + state_len));
    check_inputs = device<float>((size_t) n_states * check_limit * width);
    const size_t b = batch;
    for (float ** p : {&h, &x, &y, &input_h, &state_h, &loop_h}) *p = device<float>(b * width);
    qp = device<float>(b * std::max(key, heads * head_dim));
    kp = device<float>(b * std::max(steps * key, kv_heads * head_dim));
    vp = device<float>(b * std::max(steps * val, kv_heads * head_dim));
    zp = device<float>(b * val);
    ap = device<float>(b * value_heads);
    bp = device<float>(b * steps * value_heads);
    mix = device<float>(b * channels);
    wide = device<float>(b * std::max({ff, val, heads * head_dim}));
    low = device<float>(b * rank);
    logits_dev = device<float>((size_t) check_limit * vocab);
    partial = device<float>((size_t) small_batch * kv_heads * ((context + key_chunk - 1) / key_chunk) * part);
    host_embed = sycl::malloc_host<float>(b * width, queue);
    if (!host_embed) throw std::runtime_error("dory2: not enough host memory");
    allocs.push_back(host_embed);
#ifdef INK_MKL
    dense_q = device<sycl::half>(b * heads * head_dim);
    if (bits == 8) {
        dense_k = device<sycl::half>((size_t) context * head_dim);
        dense_v = device<sycl::half>((size_t) context * head_dim);
    }
    scores = device<float>(std::max(score_cap, (size_t) (heads / kv_heads) * context));
    probs = device<sycl::half>(std::max(score_cap, (size_t) (heads / kv_heads) * context));
    attn_rows = device<float>(b * (heads / kv_heads) * head_dim);
    row_sums = device<float>(b * (heads / kv_heads));
#endif
    apply({});
    std::fprintf(stderr, "dory2: %d loops (%s K/V, %d bits), %zu layer visits a token, %.2f GiB of weights, %.2f GiB of K/V, "
                 "prompt chunk %d\n", n_loops, last_loop ? "last-loop" : "per-loop", bits, plan().visits.size(),
                 weight_bytes / 1073741824.0, kv / 1073741824.0, batch);
    std::fprintf(stderr, "dory2: requests may ask for 1 to %d loops\n", open_loops);
}

// Several matrices over the same rows: for a few rows, those of one packed format share a launch.
void Engine::Impl::mul(std::initializer_list<std::pair<const Mat *, float *>> list, const float * in, int count) {
    const int cols = list.begin()->first->cols;
    const bool fuse = dense_fused(cols, count);
    for (const uint32_t type : {(uint32_t) q::Q8_0R, (uint32_t) q::NVFP4R}) {
        DenseSegment segs[8];
        int n = 0;
        if (fuse)
            for (const auto & [m, out] : list)
                if (m->w.ktype == type) segs[n++] = {m->w.p, m->w.aux, m->rows, out, m->alpha};
        if (n) dense_multi(queue, type, segs, n, cols, in, count);
    }
    for (const auto & [m, out] : list)
        if (!fuse || m->w.ktype == q::BF16) dense_matmul(queue, m->w, in, out, count, m->alpha);
}

// The table stays in the mapped file: a token reads one row of it.
void Engine::Impl::embed(const int32_t * tokens, int count) {
    const auto & t = *embedding;
    const auto shape = q::shape(t.type);
    const size_t stride = (size_t) width / shape.elems * shape.bytes;
    for (int i = 0; i < count; ++i) {
        const uint8_t * row = t.data + (size_t) tokens[i] * stride;
        float * out = host_embed + (size_t) i * width;
        if (t.type == q::BF16) {
            for (int j = 0; j < width; ++j) out[j] = q::bf16(row + 2 * j);
        } else if (shape.elems == 1) {
            for (int j = 0; j < width; ++j)
                out[j] = t.type == q::F32 ? sycl::bit_cast<float>(q::rd32(row + 4 * j)) : q::f16(row + 2 * j);
        } else {
            for (int j = 0; j < width; j += 32)
                q::decode32(t.type, row + j / shape.elems * shape.bytes, j % shape.elems / 32, out + j);
        }
    }
    queue.memcpy(h, host_embed, (size_t) count * width * sizeof(float));
}

namespace {

// out = rmsnorm(in) * norm, then the conditioning's scale and shift, then extra * mix.
void normalize(sycl::queue & q, const float * in, float * out, const float * norm, const float * scale, const float * shift,
               const float * extra, const float * mix, int width, int count, float eps) {
    constexpr int WG = 128;
    q.parallel_for(sycl::nd_range<1>((size_t) count * WG, WG), [=](sycl::nd_item<1> it) {
        const size_t start = it.get_group(0) * width;
        const int lane = (int) it.get_local_id(0);
        float sum = 0;
        for (int i = lane; i < width; i += WG) sum += in[start + i] * in[start + i];
        const float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / width + eps);
        for (int i = lane; i < width; i += WG) {
            float v = in[start + i] * r * norm[i];
            if (scale) v = v * scale[i] + shift[i];
            if (mix) v += extra[start + i] * mix[i];
            out[start + i] = v;
        }
    });
}

}  // namespace

// Gated DeltaProduct: per value head h (key head h / (value_heads / key_heads)) a state S [value_width][key_width];
// a token decays it once, then makes `steps` delta updates, then reads it with its query.
void Engine::Impl::delta(const Visit & vis, const float * in, float * out, int count) {
    const auto & l = layers[vis.layer];
    mul({{&l.q, qp}, {&l.k, kp}, {&l.v, vp}, {&l.gate, zp}, {&l.alpha, ap}, {&l.beta, bp}}, in, count);
    float * hist = history(vis.state), * state = hist + history_len;
    const int channels = this->channels, val = this->val, key = this->key, steps = this->steps, VW = value_width;
    const int vh = value_heads, per_key = value_heads / key_heads;
    const float * qr = qp, * kr = kp, * vr = vp, * w = l.conv;
    float * mix = this->mix;
    // the causal convolution over v | k | q (the order of the convolution's channels), then silu
    const auto raw = [=](int t, int c) {
        return c < steps * val ? vr[(size_t) t * steps * val + c]
             : c < steps * (val + key) ? kr[(size_t) t * steps * key + c - steps * val]
                                       : qr[(size_t) t * key + c - steps * (val + key)];
    };
    if (count == 1) {
        queue.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> id) {
            const int c = (int) id[0];
            float * b = hist + (size_t) c * 3;
            const float * wc = w + (size_t) c * conv_width;
            const float e = raw(0, c);
            const float z = b[0] * wc[0] + b[1] * wc[1] + b[2] * wc[2] + e * wc[3];
            mix[c] = z * sigmoid(z);
            b[0] = b[1];
            b[1] = b[2];
            b[2] = e;
        });
    } else {
        queue.parallel_for(sycl::range<2>(count, channels), [=](sycl::id<2> id) {
            const int t = (int) id[0], c = (int) id[1];
            const float * wc = w + (size_t) c * conv_width;
            float z = 0;
            for (int j = 0; j < conv_width; ++j) {
                const int at = t - 3 + j;
                z += wc[j] * (at < 0 ? hist[(size_t) c * 3 + at + 3] : raw(at, c));
            }
            mix[(size_t) t * channels + c] = z * sigmoid(z);
        });
        queue.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> id) {
            const int c = (int) id[0];
            float * b = hist + (size_t) c * 3;
            float next[3];
            for (int j = 0; j < 3; ++j) {
                const int at = count - 3 + j;
                next[j] = at < 0 ? b[at + 3] : raw(at, c);
            }
            for (int j = 0; j < 3; ++j) b[j] = next[j];
        });
    }
    constexpr int KW = 64, SG = 16, E = KW / SG;
    // keys and queries to unit length
    const int units = (steps + 1) * key / KW, k_off = steps * val, q_off = steps * (val + key);
    queue.parallel_for(sycl::nd_range<1>((size_t) count * units * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t g = it.get_group(0);
        sycl::vec<float, E> * p = (sycl::vec<float, E> *) (mix + g / units * channels + k_off + g % units * KW) + it.get_local_id(0);
        const sycl::vec<float, E> z = *p;
        float s = 0;
        for (int j = 0; j < E; ++j) s += z[j] * z[j];
        *p = z * sycl::rsqrt(sycl::reduce_over_group(it.get_sub_group(), s, sycl::plus<float>()) + 1e-6f);
    });
    const float * aa = ap, * bb = bp, * gate = zp, * decay = l.decay, * dt = l.dt;
    float * wide = this->wide;
    const float read_scale = 1.0f / std::sqrt((float) KW);
    // one sub-group a state column, over all the tokens
    queue.parallel_for(sycl::nd_range<1>((size_t) val * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const int col = (int) it.get_group(0), lane = (int) it.get_local_id(0), hv = col / VW, kh = hv / per_key;
        using V = sycl::vec<float, E>;
        V * home = (V *) (state + (size_t) col * KW) + lane;
        V s = *home;
        const auto dot = [&](const V & a, const V & b) {
            float d = 0;
            for (int j = 0; j < E; ++j) d += a[j] * b[j];
            return sycl::reduce_over_group(sg, d, sycl::plus<float>());
        };
        for (int t = 0; t < count; ++t) {
            const float * row = mix + (size_t) t * channels;
            const float a = aa[(size_t) t * vh + hv] + dt[hv];
            const float softplus = sycl::fmax(a, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(a)));
            s *= sycl::exp(decay[hv] * softplus);
            for (int st = 0; st < steps; ++st) {
                const V k = *((const V *) (row + k_off + st * key + kh * KW) + lane);
                const float err = row[st * val + col] - dot(s, k);
                s += k * (err * sigmoid(bb[((size_t) t * steps + st) * vh + hv]));
            }
            const float o = dot(s, *((const V *) (row + q_off + kh * KW) + lane));
            if (lane == 0) {
                const float z = gate[(size_t) t * val + col];
                wide[(size_t) t * val + col] = o * read_scale * z * sigmoid(z);
            }
        }
        *home = s;
    });
    if (!out) return;  // only the state was wanted
    // RMS norm per key head's share of the values
    const int span = val / key_heads, groups = key_heads;
    const float e = eps;
    const float * norm = l.state_norm;
    queue.parallel_for(sycl::nd_range<1>((size_t) count * groups * 32, 32), [=](sycl::nd_item<1> it) {
        float * p = wide + it.get_group(0) * span;
        const float * n = norm + it.get_group(0) % groups * span;
        const int lane = (int) it.get_local_id(0);
        float s = 0;
        for (int i = lane; i < span; i += 32) s += p[i] * p[i];
        const float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / span + e);
        for (int i = lane; i < span; i += 32) p[i] *= r * n[i];
    });
    mul({{&l.out, out}}, wide, count);
}

// A few query tokens against the whole cache: every work-group scores key_chunk keys of one K/V head for the query
// heads that share it and returns their partial softmax; a second kernel joins the parts.
template <bool KV8> void Engine::Impl::attend_small(const Cache & c, int count, int pos) {
    constexpr int WG = 256, SG = 16, NSG = WG / SG, MAXG = 4;
    const int D = head_dim, G = heads / kv_heads, KH = kv_heads, ctx = context;
    const int chunks = (pos + count + key_chunk - 1) / key_chunk, unit = G * (D + 2);
    const auto cache = c;
    const float * query = qp;
    float * part = partial, * out = wide;
    const float scale = 1.0f / std::sqrt((float) D);
    queue.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sc((size_t) G * key_chunk, cgh);
        sycl::local_accessor<float, 1> acc((size_t) NSG * G * D, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) count * KH * chunks * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), ch = g % chunks, kh = g / chunks % KH, t = g / chunks / KH;
            const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const int first = ch * key_chunk, n = sycl::min(key_chunk, pos + t + 1 - first);
            float * o = part + (size_t) g * unit;
            if (n <= 0) {
                if (it.get_local_id(0) < (size_t) G) {
                    o[it.get_local_id(0)] = -INFINITY;
                    o[G + it.get_local_id(0)] = 0;
                }
                return;
            }
            const size_t row0 = (size_t) kh * ctx + first;
            float qv[MAXG][8];
            const int steps = D / (SG * 8);  // 8 values a lane a step
            float best[MAXG];
            for (int j = 0; j < G; ++j) best[j] = -INFINITY;
            for (int s = 0; s < steps; ++s) {
                const int at = (s * SG + lane) * 8;
                for (int j = 0; j < G; ++j)
                    for (int e = 0; e < 8; ++e) qv[j][e] = query[((size_t) t * KH * G + kh * G + j) * D + at + e] * scale;
                for (int p = sgid; p < n; p += NSG) {
                    const size_t r = row0 + p;
                    float kv[8];
                    if constexpr (KV8) {
                        const auto b = *(const sycl::vec<int8_t, 8> *) (cache.k8 + r * D + at);
                        const float ks = (float) cache.ks[(r * D + at) / 32];
                        for (int e = 0; e < 8; ++e) kv[e] = ks * (float) b[e];
                    } else {
                        const auto b = *(const sycl::vec<sycl::half, 8> *) (cache.k + r * D + at);
                        for (int e = 0; e < 8; ++e) kv[e] = (float) b[e];
                    }
                    for (int j = 0; j < G; ++j) {
                        float d = 0;
                        for (int e = 0; e < 8; ++e) d += qv[j][e] * kv[e];
                        d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                        if (lane == 0) sc[j * key_chunk + p] = s ? sc[j * key_chunk + p] + d : d;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
            const int item = (int) it.get_local_id(0);
            float total[MAXG];
            for (int j = 0; j < G; ++j) {
                for (int p = item; p < n; p += WG) best[j] = sycl::fmax(best[j], sc[j * key_chunk + p]);
                best[j] = sycl::reduce_over_group(it.get_group(), best[j], sycl::maximum<float>());
                total[j] = 0;
                for (int p = item; p < n; p += WG) {
                    const float v = sycl::exp(sc[j * key_chunk + p] - best[j]);
                    sc[j * key_chunk + p] = v;
                    total[j] += v;
                }
                total[j] = sycl::reduce_over_group(it.get_group(), total[j], sycl::plus<float>());
            }
            sycl::group_barrier(it.get_group());
            for (int s = 0; s < steps; ++s) {
                const int at = (s * SG + lane) * 8;
                float sum[MAXG][8];
                for (int j = 0; j < G; ++j)
                    for (int e = 0; e < 8; ++e) sum[j][e] = 0;
                for (int p = sgid; p < n; p += NSG) {
                    const size_t r = row0 + p;
                    float vv[8];
                    if constexpr (KV8) {
                        const auto b = *(const sycl::vec<int8_t, 8> *) (cache.v8 + r * D + at);
                        const float vs = (float) cache.vs[(r * D + at) / 32];
                        for (int e = 0; e < 8; ++e) vv[e] = vs * (float) b[e];
                    } else {
                        const auto b = *(const sycl::vec<sycl::half, 8> *) (cache.v + r * D + at);
                        for (int e = 0; e < 8; ++e) vv[e] = (float) b[e];
                    }
                    for (int j = 0; j < G; ++j) {
                        const float pr = sc[j * key_chunk + p];
                        for (int e = 0; e < 8; ++e) sum[j][e] += pr * vv[e];
                    }
                }
                for (int j = 0; j < G; ++j)
                    for (int e = 0; e < 8; ++e) acc[(size_t) (sgid * G + j) * D + at + e] = sum[j][e];
            }
            sycl::group_barrier(it.get_group());
            for (int i = item; i < G * D; i += WG) {
                float v = 0;
                for (int s = 0; s < NSG; ++s) v += acc[(size_t) s * G * D + i];
                o[2 * G + i] = v;
            }
            if (item < G) {
                o[item] = best[item];
                o[G + item] = total[item];
            }
        });
    });
    queue.parallel_for(sycl::nd_range<1>((size_t) count * KH * G * 128, 128), [=](sycl::nd_item<1> it) {
        const int g = (int) it.get_group(0), j = g % G, kh = g / G % KH, t = g / G / KH;
        const float * p = part + (size_t) (t * KH + kh) * chunks * unit;
        float best = -INFINITY;
        for (int c = 0; c < chunks; ++c) best = sycl::fmax(best, p[(size_t) c * unit + j]);
        float total = 0;
        for (int c = 0; c < chunks; ++c) total += sycl::exp(p[(size_t) c * unit + j] - best) * p[(size_t) c * unit + G + j];
        for (int i = (int) it.get_local_id(0); i < D; i += 128) {
            float v = 0;
            for (int c = 0; c < chunks; ++c) {
                const float top = p[(size_t) c * unit + j];
                if (top != -INFINITY) v += sycl::exp(top - best) * p[(size_t) c * unit + 2 * G + j * D + i];
            }
            out[((size_t) t * KH * G + kh * G + j) * D + i] = v / total;
        }
    });
}

#ifdef INK_MKL
// Many query tokens (reading a prompt): one K/V head at a time, scores and values as two GEMMs over a tile of rows.
void Engine::Impl::attend_large(const Cache & c, int count, int pos) {
    using namespace oneapi::mkl;
    const int D = head_dim, G = heads / kv_heads, KH = kv_heads;
    const float * query = qp;
    sycl::half * dq = dense_q;
    queue.parallel_for(sycl::range<3>(KH, count, (size_t) G * D), [=](sycl::id<3> id) {
        dq[(id[0] * count + id[1]) * G * D + id[2]] = (sycl::half) query[(id[1] * KH + id[0]) * G * D + id[2]];
    });
    float * out = wide, * sc = scores, * rows = attn_rows, * sums = row_sums;
    sycl::half * pr = probs;
    for (int kh = 0; kh < KH; ++kh) {
        const size_t base = (size_t) kh * context * D;
        const sycl::half * k = c.k + base, * v = c.v + base;
        if (bits == 8) {
            const int8_t * k8 = c.k8 + base, * v8 = c.v8 + base;
            const sycl::half * ks = c.ks + base / 32, * vs = c.vs + base / 32;
            sycl::half * dk = dense_k, * dv = dense_v;
            queue.parallel_for(sycl::range<1>((size_t) (pos + count) * D), [=](sycl::id<1> i) {
                dk[i] = (sycl::half) ((float) ks[i[0] / 32] * k8[i]);
                dv[i] = (sycl::half) ((float) vs[i[0] / 32] * v8[i]);
            });
            k = dk;
            v = dv;
        }
        for (int t = 0; t < count;) {
            const int nq = (int) std::clamp<size_t>(score_cap / ((size_t) G * (pos + count)), 1, count - t);
            const int keys = pos + t + nq;
            blas::row_major::gemm(queue, transpose::nontrans, transpose::trans, nq * G, keys, D, 1.0f / std::sqrt((float) D),
                                  dq + ((size_t) kh * count + t) * G * D, D, k, D, 0.0f, sc, keys);
            const int seen = pos + t + 1;
            // exp(score - max) stays in f16's normal range near the maximum; the sums are applied after the product
            queue.parallel_for(sycl::nd_range<1>((size_t) nq * G * 256, 256), [=](sycl::nd_item<1> it) {
                const int r = (int) it.get_group(0), n = seen + r / G, lane = (int) it.get_local_id(0);
                const float * s = sc + (size_t) r * keys;
                sycl::half * p = pr + (size_t) r * keys;
                float best = -INFINITY;
                for (int i = lane; i < n; i += 256) best = sycl::fmax(best, s[i]);
                best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
                float sum = 0;
                for (int i = lane; i < keys; i += 256) {
                    const float e = i < n ? sycl::exp(s[i] - best) : 0.0f;
                    p[i] = (sycl::half) e;
                    sum += e;
                }
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                if (lane == 0) sums[r] = 1.0f / sum;
            });
            blas::row_major::gemm(queue, transpose::nontrans, transpose::nontrans, nq * G, D, keys, 1.0f, pr, keys, v, D, 0.0f,
                                  rows, D);
            const int t0 = t;
            queue.parallel_for(sycl::range<2>((size_t) nq * G, D), [=](sycl::id<2> id) {
                const size_t tok = t0 + id[0] / G, j = id[0] % G;
                out[((tok * KH + kh) * G + j) * D + id[1]] = rows[id[0] * D + id[1]] * sums[id[0]];
            });
            t += nq;
        }
    }
}
#endif

void Engine::Impl::attention(const Visit & vis, int count, int pos) {
    const auto & l = layers[vis.layer];
    const auto c = caches[vis.kv];
    mul({{&l.q, qp}, {&l.k, kp}, {&l.v, vp}}, x, count);
    const int D = head_dim, KH = kv_heads, ctx = context;
    const float * k = kp, * v = vp;
    if (bits == 16) {
        queue.parallel_for(sycl::range<3>(count, KH, D), [=](sycl::id<3> id) {
            const size_t from = (id[0] * KH + id[1]) * D + id[2], to = (id[1] * ctx + pos + id[0]) * D + id[2];
            c.k[to] = (sycl::half) k[from];
            c.v[to] = (sycl::half) v[from];
        });
    } else {
        queue.parallel_for(sycl::range<3>(count, KH, D / 32), [=](sycl::id<3> id) {
            const size_t from = ((id[0] * KH + id[1]) * D) + id[2] * 32, to = ((id[1] * ctx + pos + id[0]) * D) + id[2] * 32;
            const auto pack = [&](const float * src, int8_t * dst, sycl::half * scale) {
                float top = 0;
                for (int i = 0; i < 32; ++i) top = sycl::fmax(top, sycl::fabs(src[from + i]));
                const sycl::half s = (sycl::half) (top / 127.0f);
                const float inv = (float) s > 0 ? 1.0f / (float) s : 0.0f;
                scale[to / 32] = s;
                for (int i = 0; i < 32; ++i) dst[to + i] = (int8_t) sycl::clamp(sycl::rint(src[from + i] * inv), -127.0f, 127.0f);
            };
            pack(k, c.k8, c.ks);
            pack(v, c.v8, c.vs);
        });
    }
#ifdef INK_MKL
    if (count > small_batch) {
        attend_large(c, count, pos);
        mul({{&l.out, y}}, wide, count);
        return;
    }
#endif
    // whole rows of small_batch tokens; each pass reads its queries at qp and writes its rows of `wide`
    float * const q0 = qp, * const w0 = wide;
    for (int t = 0; t < count; t += small_batch) {
        const int n = std::min(small_batch, count - t);
        qp = q0 + (size_t) t * heads * D;
        wide = w0 + (size_t) t * heads * D;
        if (bits == 8) attend_small<true>(c, n, pos + t);
        else attend_small<false>(c, n, pos + t);
    }
    qp = q0;
    wide = w0;
    mul({{&l.out, y}}, wide, count);
}

void Engine::Impl::visit(const Visit & v, int count, int pos) {
    const auto & l = layers[v.layer];
    const int W = width;
    normalize(queue, h, x, l.norm, v.cond.scale, v.cond.shift, nullptr, nullptr, W, count, eps);
    if (v.cond.scale) {
        mul({{&l.adapter_down, low}}, x, count);
        const int R = rank;
        float * lo = low;
        const float * g = v.cond.adapter;
        queue.parallel_for(sycl::range<1>((size_t) count * R), [=](sycl::id<1> i) { lo[i] *= g[i[0] % R]; });
        mul({{&l.adapter_up, y}}, low, count);
        float * a = x;
        const float * b = y;
        queue.parallel_for(sycl::range<1>((size_t) count * W), [=](sycl::id<1> i) { a[i] += b[i]; });
    }
    if (l.kind == '-') {
        mul({{&l.up, wide}}, x, count);
        float * w = wide;
        queue.parallel_for(sycl::range<1>((size_t) count * ff), [=](sycl::id<1> i) {
            const float r = sycl::fmax(w[i], 0.0f);
            w[i] = r * r;
        });
        mul({{&l.down, y}}, wide, count);
    } else if (l.kind == '*') {
        attention(v, count, pos);
    } else {
        if (recording) queue.memcpy(check_inputs + (size_t) v.state * check_limit * W, x, (size_t) count * W * sizeof(float));
        delta(v, x, y, count);
    }
    float * r = h;
    const float * o = y, * g = v.cond.gate;
    queue.parallel_for(sycl::range<1>((size_t) count * W), [=](sycl::id<1> i) { r[i] += g ? o[i] * g[i[0] % W] : o[i]; });
}

void Engine::Impl::write_tap(int index, int count) {
    if (tap_dir.empty()) return;
    std::vector<float> out((size_t) count * width);
    queue.memcpy(out.data(), h, out.size() * sizeof(float)).wait_and_throw();
    const std::string name = tap_dir + "/s" + std::to_string(tap_step) + "_l_out-" + std::to_string(index) + ".bin";
    FILE * f = std::fopen(name.c_str(), "wb");
    if (!f) throw std::runtime_error("dory2: cannot write " + name);
    const int64_t ne[4] = {width, count, 1, 1};
    std::fwrite(ne, sizeof(ne), 1, f);
    std::fwrite(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
}

void Engine::Impl::forward_chunk(const int32_t * tokens, int count, int pos, bool all, bool want) {
    embed(tokens, count);
    const size_t n = (size_t) count * width;
    const int W = width;
    int at = 0;
    for (int i = 0; i < n_in; ++i, ++at) {
        visit(plan().visits[at], count, pos);
        write_tap(at, count);
    }
    queue.memcpy(input_h, h, n * sizeof(float));
    queue.memcpy(state_h, h, n * sizeof(float));
    float * cur = h, * st = state_h, * in = loop_h, * upd = y;
    const float * first = input_h, * bias = state_bias, * alpha = state_alpha;
    for (int k = 0; k < n_loops; ++k) {
        const auto & s = plan().seams[k];
        queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { cur[i] = in[i] = st[i] + first[i]; });
        if (k > 0) normalize(queue, loop_h, h, entry_norm, s.scale, s.shift, input_h, s.mix, W, count, eps);
        for (int i = 0; i < n_rec; ++i, ++at) {
            visit(plan().visits[at], count, pos);
            write_tap(at, count);
        }
        mul({{&state_update, y}}, loop_h, count);
        const float * exit = s.exit;
        queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const size_t c = i[0] % W;
            st[i] += sigmoid(upd[i] + bias[c]) * alpha[c] * (cur[i] - st[i]) * exit[c];
        });
    }
    queue.memcpy(h, state_h, n * sizeof(float));
    for (int i = 0; i < n_out; ++i, ++at) {
        visit(plan().visits[at], count, pos);
        write_tap(at, count);
    }
    if (want) {
        const int from = all ? 0 : count - 1;
        const size_t base = all ? (size_t) (pos - position) * vocab : 0;
        for (int t = from; t < count; t += check_limit) {
            const int m = std::min(check_limit, count - t);
            normalize(queue, h + (size_t) t * W, x, output_norm, nullptr, nullptr, nullptr, nullptr, W, m, eps);
            // fewer than 8 rows a call: the decode kernels, which need no f16 copy of the whole head
            for (int i = 0; i < m; i += 7) mul({{&output, logits_dev + (size_t) i * vocab}}, x + (size_t) i * W, std::min(7, m - i));
            queue.memcpy(logits.data() + base + (size_t) (t - from) * vocab, logits_dev, (size_t) m * vocab * sizeof(float))
                .wait_and_throw();
        }
    }
    queue.wait_and_throw();
}

void Engine::Impl::check_bounds(const int32_t * tokens, int count, int pos) const {
    if (check_base >= 0) throw std::runtime_error("dory2: commit the pending check first");
    if (!tokens || count <= 0 || pos != position || pos < 0 || count > context - pos)
        throw std::runtime_error("dory2: invalid token range or position");
    for (int i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= vocab) throw std::runtime_error("dory2: invalid token ID");
}

Engine::Impl::Snapshot Engine::Impl::capture() {
    Snapshot s;
    s.pos = position;
    s.loops = n_loops;
    if (position > 0) {
        s.state.resize((size_t) plan().n_states * (history_len + state_len));
        queue.memcpy(s.state.data(), states, s.state.size() * sizeof(float)).wait_and_throw();
    }
    return s;
}

void Engine::Impl::apply(const Snapshot & s) {
    const size_t n = (size_t) n_states * (history_len + state_len) * sizeof(float);
    if (s.pos) queue.memcpy(states, s.state.data(), s.state.size() * sizeof(float)).wait_and_throw();
    else queue.memset(states, 0, n).wait_and_throw();
    if (s.pos) n_loops = s.loops;  // the empty state suits every loop count
    position = s.pos;
    check_base = -1;
}

Engine::Engine(sycl::queue & queue, const std::string & model, int context, int chunk, int kv_bits)
    : impl_(std::make_unique<Impl>(queue, model, context, chunk, kv_bits)) {}
Engine::~Engine() = default;

int Engine::vocab() const { return impl_->vocab; }
int Engine::chunk() const { return impl_->batch; }
int Engine::loops() const { return impl_->n_loops; }
int Engine::max_loops() const { return impl_->open_loops; }

void Engine::set_loops(int loops) {
    auto & e = *impl_;
    if (loops < 1 || loops > e.open_loops)
        throw std::runtime_error("dory2: 1 to " + std::to_string(e.open_loops) + " loops");
    if (loops == e.n_loops) return;
    // the caches and states hold what the current loop count wrote
    if (e.position != 0) throw std::runtime_error("dory2: the loop count can change only at an empty context");
    e.n_loops = loops;
}

int Engine::kv_bits() const { return impl_->bits; }
int Engine::max_check() const { return check_limit; }

const std::vector<float> & Engine::forward(const int32_t * tokens, int count, int pos, bool all_logits) {
    auto & e = *impl_;
    e.check_bounds(tokens, count, pos);
    // these rows are overwritten: snapshots past them lose theirs (stashes have their own copy)
    std::erase_if(e.snapshots, [pos](const auto & s) { return s.second.pos > pos && !s.second.rows; });
    e.logits.resize((size_t) (all_logits ? count : 1) * e.vocab);
    try {
        for (int i = 0; i < count; i += e.batch) {
            const int n = std::min(e.batch, count - i);
            e.forward_chunk(tokens + i, n, pos + i, all_logits, all_logits || i + n == count);
        }
    } catch (...) {
        e.position = -1;  // a snapshot can still recover the sequence
        throw;
    }
    e.position = pos + count;
    return e.logits;
}

const std::vector<float> & Engine::verify(const int32_t * tokens, int count, int pos) {
    auto & e = *impl_;
    e.check_bounds(tokens, count, pos);
    if (count > check_limit) throw std::runtime_error("dory2: a check holds up to " + std::to_string(check_limit) + " tokens");
    e.queue.memcpy(e.base_states, e.states, (size_t) e.n_states * (e.history_len + e.state_len) * sizeof(float));
    e.recording = true;
    try {
        forward(tokens, count, pos, true);
    } catch (...) {
        e.recording = false;
        throw;
    }
    e.recording = false;
    e.check_base = pos;
    e.check_count = count;
    return e.logits;
}

void Engine::commit(int keep) {
    auto & e = *impl_;
    if (e.check_base < 0 || keep < 0 || keep > e.check_count) throw std::runtime_error("dory2: invalid commit length");
    const int base = e.check_base;
    e.check_base = -1;
    if (keep == e.check_count) return;
    // The K/V rows already hold the prefix. Only the recurrent states have to take the kept tokens again.
    e.position = -1;
    e.queue.memcpy(e.states, e.base_states, (size_t) e.n_states * (e.history_len + e.state_len) * sizeof(float));
    if (keep)
        for (const auto & v : e.plan().visits)
            if (v.state >= 0) e.delta(v, e.check_inputs + (size_t) v.state * check_limit * e.width, nullptr, keep);
    e.queue.wait_and_throw();
    e.position = base + keep;
}

void Engine::save(int id, int pos) {
    auto & e = *impl_;
    if (pos < 0 || pos != e.position || e.check_base >= 0) throw std::runtime_error("dory2: cannot save this position");
    e.snapshots.insert_or_assign(id, e.capture());
}

int Engine::restore(int id) {
    auto & e = *impl_;
    const auto it = e.snapshots.find(id);
    if (it == e.snapshots.end()) return -1;
    if (const auto & s = it->second; s.rows) {
        // another conversation's rows replace the live ones, which every plain snapshot relies on
        std::erase_if(e.snapshots, [](const auto & o) { return o.second.pos > 0 && !o.second.rows; });
        e.position = -1;  // until apply: a failed copy leaves no usable sequence
        const uint8_t * from = s.rows.get();
        e.each_kv(s.pos ? s.loops : e.n_loops, [&](uint8_t * array, size_t bytes) {
            if (s.pos) e.queue.memcpy(array, from, s.pos * bytes);
            from += s.pos * bytes;
        });
    }
    e.apply(it->second);
    return e.position;
}

void Engine::drop(int id) { impl_->snapshots.erase(id); }

size_t Engine::stash_bytes_per_token(int loops) const {
    size_t n = 0;
    impl_->each_kv(loops ? loops : impl_->open_loops, [&](uint8_t *, size_t bytes) { n += bytes; });
    return n;
}

void Engine::stash(int src, int dst) {
    auto & e = *impl_;
    const auto it = e.snapshots.find(src);
    if (it == e.snapshots.end()) throw std::runtime_error("dory2: stash: no snapshot " + std::to_string(src));
    Impl::Snapshot s = it->second;
    if (!s.rows) {
        const size_t n = s.pos;
        s.rows = std::shared_ptr<uint8_t[]>(new uint8_t[std::max<size_t>(1, n * stash_bytes_per_token(s.loops))]);
        uint8_t * to = s.rows.get();
        e.each_kv(s.loops, [&](uint8_t * array, size_t bytes) {
            if (n) e.queue.memcpy(to, array, n * bytes);
            to += n * bytes;
        });
        e.queue.wait_and_throw();
    }
    e.snapshots.insert_or_assign(dst, std::move(s));
}

void Engine::tap(const std::string & dir, int step) {
    impl_->tap_dir = dir;
    impl_->tap_step = step;
}

}  // namespace ink::dory2
