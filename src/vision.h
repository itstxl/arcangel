// Image encoder for Qwen4 (docs/vision.md): the CLIP-style GGUF ("mmproj") with projector type qwen3vl_merger, run on
// the CPU. Independent of the engines and of SYCL: pixels in, one row of the text model's width per image token out.
#pragma once

#include "gguf_file.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink::vision {

class Pool;

class Encoder {
public:
    // threads: 0 = half the hardware threads (the physical cores of most CPUs)
    explicit Encoder(const std::string & path, int threads = 0);
    ~Encoder();
    Encoder(const Encoder &) = delete;
    Encoder & operator=(const Encoder &) = delete;

    int patch() const { return patch_; }  // pixels a patch side
    int merge() const { return merge_; }  // patches an image token side
    int n_embd_width() const { return n_embd_; }  // the encoder's own width
    int n_out() const { return n_out_; }  // the text model's embedding width
    int n_tokens(int w, int h) const { return (w / (patch_ * merge_)) * (h / (patch_ * merge_)); }

    // rgb: [h][w][3]; w and h are multiples of patch() * merge(). out: [n_tokens(w, h)][n_out()], row by row
    void encode(const uint8_t * rgb, int w, int h, float * out);

private:
    friend struct GpuPass;  // vision_gpu.cpp: the blocks and the merger on the GPU
    // a linear layer: weights stay in the mapping (F32, F16, BF16 or Q8_0) and are unpacked 16 outputs at a time
    struct Linear {
        const GgufTensor * w = nullptr;
        std::vector<float> bias;
        int in = 0, out = 0;
    };
    struct Block {
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
        Linear qkv, proj, up, down;
    };
    const GgufTensor & need(const std::string & name) const;
    std::vector<float> floats(const std::string & name, int64_t n) const;
    Linear linear(const std::string & name, int in, int out) const;
    // the patches' embeddings x [patches][n_embd] and the cos / sin of their rotary angles cs [patches][head_dim / 2][2]
    void embed(const uint8_t * rgb, int w, int h, float * x, float * cs);
    void halves(const Linear & l, uint16_t * out);  // a layer's weights as f16 [out][in]
    void run(const Linear & l, const float * x, int n, float * y);  // y[n][out] = x[n][in] . w^T + bias
    void norm(const float * x, int n, const std::vector<float> & w, const std::vector<float> & b, float * y);
    void gelu(float * x, size_t n);
    void attention(const Block & b, const float * x, int n, const float * cs, float * y);

    std::unique_ptr<GgufFile> f_;
    std::unique_ptr<Pool> pool_;
    int patch_ = 16, merge_ = 2, n_embd_ = 0, n_ff_ = 0, n_head_ = 0, n_out_ = 0, side_ = 0;
    float eps_ = 1e-6f, mean_[3] = {}, std_[3] = {};
    std::vector<float> patch_w_, patch_b_, pos_, post_w_, post_b_;
    std::vector<Block> blocks_;
    Linear mm0_, mm2_;
};

}  // namespace ink::vision
