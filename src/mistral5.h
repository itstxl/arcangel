#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink::mistral5 {

class Engine {
public:
    Engine(sycl::queue & queue, const std::string & model, int context, int chunk);
    ~Engine();

    int vocab() const;
    int chunk() const;
    bool has_mtp() const;
    int kv_bits(bool mtp = false) const;
    const std::vector<float> & forward(const int32_t * tokens, int count, int pos, bool all_logits = false);
    const std::vector<float> & verify(const int32_t * tokens, int count, int pos);
    // Greedy checks keep the full vocabulary logits on device and return just token IDs.
    int max_greedy_check() const;
    int max_sample_check() const;
    void greedy(const int32_t * tokens, int count, int pos, int32_t * out, bool check);
    void commit(int keep);
    std::vector<int32_t> draft(int32_t token, int pos, int count);
    const std::vector<float> & confidence() const;  // the drafter's probability of each token of the last draft
    void save(int id, int pos);
    int restore(int id);
    void drop(int id);
    // Snapshot src plus the K/V rows below its position, kept in host RAM as dst: restore(dst) brings the whole
    // conversation back whatever ran since.
    void stash(int src, int dst);
    size_t stash_bytes_per_token() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
