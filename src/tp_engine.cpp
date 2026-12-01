#include "tp_engine.h"

#include "device.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace ink {

TpEngine::TpEngine(const GgufFile & f, int n_ctx, int prompt_chunk, int kv_bits, const std::vector<int> & devs,
                   bool use_graph) {
    if (devs.size() != 2) throw std::runtime_error("tensor parallel: ARCANGEL_TP_DEVS needs two devices");
    std::vector<sycl::device> gpus = level_zero_gpus();
    for (int d : devs)
        if (d < 0 || d >= (int) gpus.size())
            throw std::runtime_error("tensor parallel: device " + std::to_string(d) + " does not exist (" + std::to_string(gpus.size()) +
                                     " Level Zero GPU(s))");
    const bool same = devs[0] == devs[1];
    devs_ = same ? std::vector<sycl::device>{gpus[devs[0]]} : std::vector<sycl::device>{gpus[devs[0]], gpus[devs[1]]};
    ctx_ = std::make_unique<sycl::context>(devs_);
    q_.push_back(make_queue_in(*ctx_, gpus[devs[0]]));
    q_.push_back(make_queue_in(*ctx_, gpus[devs[1]]));

    // the weights, one shard at a time (shard 1's fit check then sees what shard 0 took on a shared card)
    for (int i = 0; i < 2; ++i) model_[i] = std::make_unique<Model>(q_[i], f, true, Shard{i, 2});

    // both shards must use the same prompt chunk (they exchange chunk by chunk): the largest that fits on both
    std::vector<int> chunks = prompt_chunk > 0 ? std::vector<int>{prompt_chunk} : std::vector<int>{1024, 512, 256, 128};
    for (size_t k = 0; k < chunks.size(); ++k) {
        try {
            eng_[0] = std::make_unique<FastEngine>(q_[0], *model_[0], n_ctx, false, chunks[k], kv_bits);
            eng_[1] = std::make_unique<FastEngine>(q_[1], *model_[1], n_ctx, false, chunks[k], kv_bits);
            break;
        } catch (const std::exception &) {
            eng_[1].reset();
            eng_[0].reset();
            if (k + 1 == chunks.size()) throw;
        }
    }

    const int TB = eng_[0]->prefill_chunk();
    link_.max_floats = (size_t) std::max(TB, FastEngine::VMAX) * model_[0]->hp.n_embd;
    const size_t xb = link_.max_floats * sizeof(float);
    // peer-to-peer when both cards can reach each other's memory (ARCANGEL_TP_P2P=0: never): each card copies its
    // partial into the other's memory and reads its own. Otherwise both go through pinned host memory.
    const char * pe = getenv("ARCANGEL_TP_P2P");
    link_.p2p = !same && !(pe && std::string(pe) == "0") && gpus[devs[0]].ext_oneapi_can_access_peer(gpus[devs[1]]) &&
                gpus[devs[1]].ext_oneapi_can_access_peer(gpus[devs[0]]);
    if (link_.p2p) {
        try {
            gpus[devs[0]].ext_oneapi_enable_peer_access(gpus[devs[1]]);
            gpus[devs[1]].ext_oneapi_enable_peer_access(gpus[devs[0]]);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "tensor parallel: peer-to-peer access refused (%s), exchanging through host memory\n", e.what());
            link_.p2p = false;
        }
    }
    for (int s = 0; s < 2; ++s) {
        float * buf;  // what shard s reads: the other shard's partials, in card s's memory (p2p) or in host memory
        if (link_.p2p) {
            buf = (float *) sycl::malloc_device(2 * xb, q_[s]);
            if (!buf) throw std::runtime_error("tensor parallel: device allocation for the exchanges failed");
            dev_allocs_.push_back({buf, s});
        } else {
            buf = (float *) host_alloc_uncached(*ctx_, 2 * xb);
            raw_host_.push_back(buf);
            std::memset(buf, 0, 2 * xb);
        }
        for (int pp = 0; pp < 2; ++pp) {
            link_.rd[s][pp] = buf + pp * link_.max_floats;
            link_.wr[1 - s][pp] = buf + pp * link_.max_floats;
        }
    }
    for (int i = 0; i < 2; ++i) eng_[i]->set_link(&link_, use_graph);

    worker_ = std::thread([this] {
        uint32_t seen = 0;
        for (;;) {
            // spin briefly (a decode step hands over every few ms), then sleep on the counter
            for (int k = 0; k < 20000 && job_seq_.load(std::memory_order_acquire) == seen && !quit_.load(); ++k) __builtin_ia32_pause();
            job_seq_.wait(seen, std::memory_order_acquire);
            if (quit_.load()) return;
            seen = job_seq_.load(std::memory_order_acquire);
            try {
                job_();
            } catch (...) {
                job_err_ = std::current_exception();
            }
            done_seq_.store(seen, std::memory_order_release);
            done_seq_.notify_one();
        }
    });
    std::fprintf(stderr, "%s\n", describe().c_str());
}

TpEngine::~TpEngine() {
    quit_.store(true);
    job_seq_.fetch_add(1);
    job_seq_.notify_one();
    if (worker_.joinable()) worker_.join();
    for (int i = 1; i >= 0; --i) {
        if (eng_[i]) q_[i].wait();
        eng_[i].reset();
        model_[i].reset();
    }
    for (void * p : raw_host_) host_free_raw(*ctx_, p);
    for (auto & [p, s] : dev_allocs_) sycl::free(p, q_[s]);
}

std::string TpEngine::describe() const {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "tensor parallel (EXPERIMENTAL): 2 shards, exchanges %s, %s; weights %.0f + %.0f MiB, prompt chunk %d",
                  link_.p2p ? "peer-to-peer" : "through host memory",
                  devs_.size() == 1 ? "both on one card (test mode)" : "two cards", model_[0]->weight_bytes / 1048576.0,
                  model_[1]->weight_bytes / 1048576.0, eng_[0]->prefill_chunk());
    return buf;
}

void TpEngine::post(std::function<void()> f) {
    job_ = std::move(f);
    job_err_ = nullptr;
    job_seq_.fetch_add(1, std::memory_order_release);
    job_seq_.notify_one();
}

void TpEngine::join() {
    const uint32_t want = job_seq_.load();
    for (int k = 0; k < 20000 && done_seq_.load(std::memory_order_acquire) != want; ++k) __builtin_ia32_pause();
    for (uint32_t d = done_seq_.load(std::memory_order_acquire); d != want; d = done_seq_.load(std::memory_order_acquire)) done_seq_.wait(d);
}

void TpEngine::check_link() {
    if (broken_) throw std::runtime_error("tensor parallel: a shard failed earlier; restart the engine");
}

template <typename F0, typename F1> auto TpEngine::both(F0 && f0, F1 && f1) -> decltype(f0()) {
    check_link();
    post([&] {
        try {
            f1();
            q_[1].wait();
        } catch (...) {
            link_.fail();  // the lead may be waiting for this shard's exchanges
            throw;
        }
    });
    auto fail0 = [&] {
        link_.fail();
        broken_ = true;
    };
    std::exception_ptr e0;
    using R = decltype(f0());
    if constexpr (std::is_void_v<R>) {
        try {
            f0();
            q_[0].wait();
        } catch (...) {
            e0 = std::current_exception();
            fail0();
        }
        join();
        if (job_err_) broken_ = true;
        if (e0) std::rethrow_exception(e0);
        if (job_err_) std::rethrow_exception(job_err_);
    } else {
        // the result is a copy or a reference into the lead engine, which outlives this call
        std::optional<std::conditional_t<std::is_reference_v<R>, std::reference_wrapper<std::remove_reference_t<R>>, R>> r;
        try {
            r.emplace(f0());
            q_[0].wait();
        } catch (...) {
            e0 = std::current_exception();
            fail0();
        }
        join();
        if (job_err_) broken_ = true;
        if (e0) std::rethrow_exception(e0);
        if (job_err_) std::rethrow_exception(job_err_);
        if constexpr (std::is_reference_v<R>) return r->get();
        else return std::move(*r);
    }
}

const std::vector<float> & TpEngine::step(int token, int pos) {
    return both([&]() -> const std::vector<float> & { return eng_[0]->step(token, pos); }, [&] { eng_[1]->run_only(token, pos); });
}

int TpEngine::step_argmax(int token, int pos) {
    return both([&] { return eng_[0]->step_argmax(token, pos); }, [&] { eng_[1]->run_only(token, pos); });
}

int TpEngine::step_sample(int token, int pos, float temp, uint64_t seed) {
    return both([&] { return eng_[0]->step_sample(token, pos, temp, seed); }, [&] { eng_[1]->run_only(token, pos); });
}

const std::vector<float> & TpEngine::prefill(const std::vector<int> & tokens, int pos0) {
    return both([&]() -> const std::vector<float> & { return eng_[0]->prefill(tokens, pos0); }, [&] { eng_[1]->prefill(tokens, pos0); });
}

const std::vector<float> & TpEngine::verify(const std::vector<int> & tokens, int pos0) {
    return both([&]() -> const std::vector<float> & { return eng_[0]->verify(tokens, pos0); }, [&] { eng_[1]->verify_only(tokens, pos0); });
}

std::vector<int32_t> TpEngine::verify_argmax(const std::vector<int> & tokens, int pos0) {
    return both([&] { return eng_[0]->verify_argmax(tokens, pos0); }, [&] { eng_[1]->verify_only(tokens, pos0); });
}

std::array<int, 2> TpEngine::verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) {
    return both([&] { return eng_[0]->verify_sample(tokens, pos0, temp, seed); }, [&] { eng_[1]->verify_only(tokens, pos0); });
}

void TpEngine::commit(int keep) {
    both([&] { eng_[0]->commit(keep); }, [&] { eng_[1]->commit(keep); });
}

void TpEngine::save(Snapshot & s, int pos) {
    both([&] { eng_[0]->save(s[0], pos); }, [&] { eng_[1]->save(s[1], pos); });
}

void TpEngine::restore(const Snapshot & s) {
    both([&] { eng_[0]->restore(s[0]); }, [&] { eng_[1]->restore(s[1]); });
}

void TpEngine::stash(Snapshot & dst, const Snapshot & src) {
    both([&] { eng_[0]->stash(dst[0], src[0]); }, [&] { eng_[1]->stash(dst[1], src[1]); });
}

}  // namespace ink
