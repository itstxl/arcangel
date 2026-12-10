// Tensor parallel across two cards (experimental, docs/tensor_parallel.md): two FastEngines, one per shard of the
// model, driven in lockstep. Shard 0 (the lead) holds the LM head and gives the logits; drafters (DFlash2) attach
// to the lead. Shard 1 runs every forward pass alongside on a worker thread and follows the lead's commits.
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "fast.h"
#include "gguf_file.h"
#include "model.h"
#include "tp.h"

namespace ink {

class TpEngine {
public:
    // devs: the Level Zero GPUs of the two shards (ARCANGEL_DEVICE numbering; the same twice = both shards on one
    // card, a test mode). use_graph: the decode step as command-graph segments (else submitted directly).
    TpEngine(const GgufFile & f, int n_ctx, int prompt_chunk, int kv_bits, const std::vector<int> & devs,
             bool use_graph = true);
    ~TpEngine();
    TpEngine(const TpEngine &) = delete;
    TpEngine & operator=(const TpEngine &) = delete;

    FastEngine & lead() { return *eng_[0]; }
    FastEngine & shard(int i) { return *eng_[i]; }
    const Model & lead_model() const { return *model_[0]; }
    sycl::queue & lead_queue() { return q_[0]; }
    std::string describe() const;
    // True once a shard died and the engine is broken for good (every call now throws "restart the engine")
    bool broken() const { return broken_; }

    const std::vector<float> & step(int token, int pos);
    int step_argmax(int token, int pos);
    int step_sample(int token, int pos, float temp, uint64_t seed);
    const std::vector<float> & prefill(const std::vector<int> & tokens, int pos0);
    const std::vector<float> & verify(const std::vector<int> & tokens, int pos0);
    std::vector<int32_t> verify_argmax(const std::vector<int> & tokens, int pos0);
    std::array<int, 2> verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed);
    void commit(int keep);

    using Snapshot = std::array<FastEngine::Snapshot, 2>;
    void save(Snapshot & s, int pos);
    void restore(const Snapshot & s);
    void stash(Snapshot & dst, const Snapshot & src);

private:
    // runs f1 on shard 1 (the worker thread) while f0 runs on shard 0 here; rethrows either's exception
    template <typename F0, typename F1> auto both(F0 && f0, F1 && f1) -> decltype(f0());
    void post(std::function<void()> f);
    void join();
    void check_link();

    std::vector<sycl::device> devs_;
    std::unique_ptr<sycl::context> ctx_;
    std::vector<sycl::queue> q_;
    std::unique_ptr<Model> model_[2];
    std::unique_ptr<FastEngine> eng_[2];
    TpLink link_;
    std::vector<void *> raw_host_;  // uncached pinned host memory (host_alloc_uncached)
    double op_ms_ = 0;               // INK_TP_TIME
    uint64_t ops_ = 0;
    void time_op(double ms);
    bool broken_ = false;           // a shard failed: the two are out of step
    std::vector<std::pair<void *, int>> dev_allocs_;  // (pointer, shard)

    std::thread worker_;
    std::atomic<uint32_t> job_seq_{0}, done_seq_{0};
    std::atomic<bool> quit_{false};
    std::function<void()> job_;
    std::exception_ptr job_err_;
};

}  // namespace ink
