// The Inkling 2 Mini weights on the GPU, still in their GGUF formats, plus the hyperparameters and the
// static schedule of the 48 layer visits. Shared by the reference engine and the fast engine.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_file.h"

namespace ink {

// A weight on the device, still in its GGUF format.
struct W {
    uint32_t type = 0;   // format in the file
    uint32_t ktype = 0;  // format the kernels read: type, or a repacked layout (quant.h, e.g. Q8_0R)
    int64_t ne[4] = {1, 1, 1, 1};
    const uint8_t * p = nullptr;
    size_t row_bytes = 0;  // bytes of one ne[0]-row (repacked: bytes of one row in the value plane)
    const uint8_t * aux = nullptr;  // repacked: second plane (scales)
    size_t aux_row_bytes = 0;       // repacked: bytes of one row in the second plane
    const uint8_t * aux2 = nullptr; // repacked: third plane (per-block scales), if the layout has one
    size_t aux2_row_bytes = 0;
    bool ok() const { return p != nullptr; }
    const float * f32() const { return (const float *) p; }
};

struct LayerW {
    W attn_norm, q_inp_norm, k_inp_norm, v_inp_norm;  // SWA: attn_norm; full: three input norms
    W wq, wk, wv, wo, gate, q_clip, sink_proj, rel, rel_bias, rel_clip;
    W k_conv, v_conv, post_conv, ffn_post_conv, k_conv_proj, v_conv_proj;
    W attn_res_query, ffn_res_query, ffn_norm, gate_inp, probs_b, gate_up, gate_up_s, down, down_s;
};

struct LoopW {
    W msg_query;  // [n_embd, 4]: Q, K, V, FFN
    W down[4], gain[4], forget[4];
};

struct Hparams {
    int n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_layer = 0;
    int loop_start = 0, loop_end = 0, n_pass = 0;
    int n_expert = 0, n_used = 0, n_ff = 0, n_conv = 0, n_rel = 0, n_swa = 0, block = 0, n_vocab = 0;
    float eps = 1e-6f, qk_clip = 0, rel_clip = 0, log_floor = 0, log_alpha = 0, situ_beta = 0, situ_lb = 0;
    float w_scale = 1, softcap = 0;
    std::vector<bool> is_swa;
    int n_core() const { return loop_end - loop_start; }
    int n_slot() const { return n_layer + (n_pass - 1) * n_core(); }
    int conv_channels() const { return 2 * n_head_kv * head_dim + 2 * n_embd; }
};

// One layer visit in execution order. Vector ids index a per-token store of n_embd vectors: blocks are
// stored RMS-normalised (they are only ever read through the depth mix), `prelude` raw.
struct Visit {
    int slot = 0;                  // cache slot (KV, conv history)
    int ip = 0;                    // physical layer
    int pass = 0;                  // loop pass (0 outside the core)
    std::vector<int> blocks;       // normalised blocks the depth mix reads, before this visit
    int push = -1;                 // >= 0: store this visit's normalised input as that block id
    // loop passes > 0: the message bank (normalised block ids + the previous pass output's id)
    std::vector<int> bank;
    int restart = -1;              // first visit of a pass > 0: id to store the previous pass output in
                                   // (normalised), then x restarts from the prelude
};

struct Schedule {
    std::vector<Visit> visits;
    std::vector<int> out_blocks;  // blocks the output mix reads
    int n_vectors = 0;            // ids used
    int prelude_end = 0;          // visits before this index are the prelude; save x after them
};

Schedule make_schedule(const Hparams & h);  // n_pass < the model's: an early exit after that many loop passes

// Tensor parallel (docs/tensor_parallel.md): shard `index` of `count` holds query heads, KV heads and expert widths
// [index * n / count, (index + 1) * n / count) and the input columns of wo and the expert downs that go with them;
// everything else is replicated. count = 1: the whole model.
// ff_n > 0: this shard's expert width is [ff0, ff0 + ff_n) instead of an even share (an uneven split, e.g. more of the
// experts on the card with more free VRAM). The heads still split evenly.
struct Shard {
    int index = 0, count = 1;
    int ff0 = 0, ff_n = 0;
    bool on() const { return count > 1; }
    int ff_first(int n_ff) const { return ff_n > 0 ? ff0 : index * (n_ff / count); }
    int ff_count(int n_ff) const { return ff_n > 0 ? ff_n : n_ff / count; }
};

// The part of a tensor a shard holds, as a new tensor whose data is `buf` (empty: the tensor is replicated and
// returned unchanged). `full` is the unsliced model's hyperparameters. Throws when a split point is not on a
// block boundary of the tensor's format.
GgufTensor shard_tensor(const GgufTensor & t, const Hparams & full, Shard s, std::vector<uint8_t> & buf);

uint64_t vram_margin_bytes();  // the safety margin every VRAM plan keeps free (model.cpp)

// The model's hyperparameters from its GGUF header (unsliced).
Hparams read_hparams(const GgufFile & f);
// The weight bytes a shard puts in VRAM (no expert offloading), as Model would load them: for choosing a split.
uint64_t shard_weight_bytes(const GgufFile & f, const Hparams & full, Shard s);
// The step an uneven expert split moves in (columns of the expert width): every expert down's block and what the
// expert kernels need of a shard's width (a multiple of 64).
int expert_split_unit(const GgufFile & f, const Hparams & full);

// One tensor to the device (host = pinned host memory), repacked into its kernel layout when `repack` (quant.h R
// formats; lossless). Used by other models' loaders (qwen4.cpp); counts the bytes into `total`.
W load_weight(sycl::queue & q, const GgufTensor * t, const std::string & name, uint64_t & total,
              std::vector<void *> & allocs, bool repack, bool host = false);

class Model {
public:
    // repack: store some formats in kernel-friendly layouts (the fast engine); the reference engine needs false
    // shard: this card's part of a tensor-parallel split (hp then holds the shard's head and expert widths)
    Model(sycl::queue & q, const GgufFile & f, bool repack = false, Shard shard = {});
    ~Model();
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;

    Hparams hp;
    Hparams full;  // the unsliced model's (= hp without a shard)
    Shard shard;
    W tok_embd, tok_norm, output, output_norm, output_res_query;  // output: not loaded on shards > 0 (LM head on shard 0)
    std::vector<LayerW> layers;
    std::vector<LoopW> loops;
    Schedule schedule;
    uint64_t weight_bytes = 0;  // on the GPU
    uint64_t host_bytes = 0;    // offloaded expert weights in pinned system RAM (INK_OFFLOAD)
    std::vector<bool> offloaded;  // per physical layer: routed experts in system RAM

    // Throws when `extra` bytes beyond the weights would not fit in the card's free memory with a margin.
    static void check_fits(sycl::queue & q, uint64_t need, const std::string & what);

private:
    sycl::queue & q_;
    std::vector<void *> allocs_;
};

}  // namespace ink
