// NVIDIA Nemotron-Labs Dory 2.0 (GGUF architecture "dory2"): a dense looped model of Gated DeltaProduct, attention and
// MLP layers whose middle block runs 1 to 4 times a token. docs/dory2.md
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink::dory2 {

class Engine {
public:
    // kv_bits: 8 or 16. chunk: prompt tokens a pass (0: chosen by free memory). Read from the environment:
    // ARCANGEL_DORY_LOOPS (1 to the model's maximum, default 2), ARCANGEL_DORY_MAX_LOOPS (what set_loops may ask for,
    // default: as many as fit; it sizes the K/V) and ARCANGEL_DORY_KV (per_loop, the default, or last_loop).
    Engine(sycl::queue & queue, const std::string & model, int context, int chunk, int kv_bits);
    ~Engine();

    int vocab() const;
    int chunk() const;
    int loops() const;
    int max_loops() const;
    // The loop count of the tokens that follow: only at an empty context. Restoring a snapshot brings its count back.
    void set_loops(int loops);
    int kv_bits() const;
    int max_check() const;

    // Logits after the last token (or after every one).
    const std::vector<float> & forward(const int32_t * tokens, int count, int pos, bool all_logits = false);
    // Speculative checks: logits after every token, then commit() says how many of them stay.
    const std::vector<float> & verify(const int32_t * tokens, int count, int pos);
    void commit(int keep);

    void save(int id, int pos);
    int restore(int id);  // the position restored, -1: no such snapshot
    void drop(int id);
    // Snapshot src with its K/V rows in host RAM as dst: restore(dst) works whatever ran since.
    void stash(int src, int dst);
    size_t stash_bytes_per_token(int loops = 0) const;  // 0: at max_loops

    // Tests: write the residual after every layer visit to dir/s<step>_l_out-<visit>.bin (tools/ref_dump.cpp's format).
    void tap(const std::string & dir, int step);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ink::dory2
