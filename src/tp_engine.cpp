#include "tp_engine.h"

#include <chrono>

#include "device.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include "compat_win.h"
#endif
#include <optional>
#include <string>
#include <stdexcept>
#include <type_traits>

namespace ink {

namespace {
// The drafter (DFlash2) runs on the lead card only (shard 0), so the VRAM the server keeps free for it while the engine
// sizes itself (INK_RESERVE_MB) is not needed on the other card: this hides the variable while shard 1 plans and loads.
// (On a two-card B580 + B50 the reserve on shard 1 kept Inkling Q4 at 32k from fitting.) Not when both shards share
// one card (test mode): the drafter then needs the room there too.
class NoReserve {
  public:
    explicit NoReserve(bool on) {
        const char * e = on ? getenv("INK_RESERVE_MB") : nullptr;
        if (!e) return;
        saved_ = e;
        unsetenv("INK_RESERVE_MB");
    }
    ~NoReserve() {
        if (saved_) setenv("INK_RESERVE_MB", saved_->c_str(), 1);
    }
    NoReserve(const NoReserve &) = delete;
    NoReserve & operator=(const NoReserve &) = delete;

  private:
    std::optional<std::string> saved_;
};

// The expert width shard 0 takes (columns of n_ff; shard 1 takes the rest). ARCANGEL_TP_SPLIT=n sets it. Otherwise
// an even split, unless that leaves one card of a mixed pair without room for its engine (KV cache, prompt buffers;
// estimated) plus the safety margin and ~0.5 GiB of slack: then the experts move to the other card in steps of `unit`
// columns, as few steps as make both fit, or the split with the most room on the tighter card if none does.
// Moving experts to a card makes it do more of every token's work, so even stays the default: on a B580 + Arc Pro B50
// the B580 (with the desktop on it) has the bandwidth but not the VRAM for Inkling UD-Q4_K_XL's half.
int choose_split(const GgufFile & f, const Hparams & full, const sycl::device & d0, const sycl::device & d1, bool same,
                 int n_ctx, int kv_bits) {
    const int nff = full.n_ff;
    const int unit = expert_split_unit(f, full);
    if (const char * e = getenv("ARCANGEL_TP_SPLIT")) {
        const int v = atoi(e);
        if (v <= 0 || v >= nff || v % unit)
            throw std::runtime_error("ARCANGEL_TP_SPLIT=" + std::string(e) + ": shard 0's expert width, a multiple of " + std::to_string(unit) +
                                     " between 0 and " + std::to_string(nff) + " (exclusive)");
        return v;
    }
    const int even = nff / 2;
    if (same) return even;
    const uint64_t fr[2] = {describe(d0).free_bytes, describe(d1).free_bytes};
    if (!fr[0] || !fr[1]) return even;
    const char * rv = getenv("INK_RESERVE_MB");  // the drafter's room, on shard 0 only
    const int64_t reserve0 = (int64_t) (rv ? std::max(0, atoi(rv)) : 0) << 20;
    // one shard's engine (Inkling, measured: 277 MiB at 32k, 565 at 98k with a 4-bit cache), the margin, and slack
    const int64_t engine = (160ll << 20) + (int64_t) n_ctx * (kv_bits == 8 ? 8900 : 4500) / 1024 * 1024;
    const int64_t need = engine + (int64_t) vram_margin_bytes() + (512ll << 20);
    auto room = [&](int ff0) {  // the room left on the tighter card after weights, drafter and engine
        const int64_t r0 = (int64_t) fr[0] - (int64_t) shard_weight_bytes(f, full, Shard{0, 2, 0, ff0}) - reserve0;
        const int64_t r1 = (int64_t) fr[1] - (int64_t) shard_weight_bytes(f, full, Shard{1, 2, ff0, nff - ff0});
        return std::min(r0, r1) - need;
    };
    if (room(even) >= 0) return even;
    int best = even;
    int64_t best_room = room(even);
    for (int step = 1;; ++step) {  // nearest to even first, toward whichever side has more room
        bool any = false;
        for (int ff0 : {even + step * unit, even - step * unit}) {
            if (ff0 <= 0 || ff0 >= nff || ff0 % unit) continue;
            any = true;
            const int64_t r = room(ff0);
            if (r >= 0) return ff0;
            if (r > best_room) best_room = r, best = ff0;
        }
        if (!any) break;
    }
    return best;
}
}  // namespace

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
    const Hparams full = read_hparams(f);
    const int ff0 = choose_split(f, full, gpus[devs[0]], gpus[devs[1]], same, n_ctx, kv_bits);
    for (int i = 0; i < 2; ++i) {
        NoReserve nr(i == 1 && !same);
        const Shard sh = ff0 * 2 == full.n_ff ? Shard{i, 2} : i == 0 ? Shard{0, 2, 0, ff0} : Shard{1, 2, ff0, full.n_ff - ff0};
        model_[i] = std::make_unique<Model>(q_[i], f, true, sh);
    }

    // both shards must use the same prompt chunk (they exchange chunk by chunk): the largest that fits on both
    std::vector<int> chunks = prompt_chunk > 0 ? std::vector<int>{prompt_chunk} : auto_prompt_chunks(q_[0].get_device());
    if (chunks.size() > 1) {  // the chunk whose memory plan reads prompts fastest on both cards, tried first
        const uint64_t f0 = ::ink::describe(q_[0].get_device()).free_bytes, f1 = ::ink::describe(q_[1].get_device()).free_bytes;
        int best = chunks.back();
        double score = -1.0;
        for (int c : chunks) {
            const double s0 = FastEngine::prompt_score(FastEngine::plan_memory(*model_[0], n_ctx, c, kv_bits, f0), c);
            NoReserve nr(!same);
            const double sc = std::min(s0, FastEngine::prompt_score(FastEngine::plan_memory(*model_[1], n_ctx, c, kv_bits, f1), c));
            if (sc > score) score = sc, best = c;
        }
        chunks.erase(std::remove(chunks.begin(), chunks.end(), best), chunks.end());
        chunks.insert(chunks.begin(), best);
    }
    for (size_t k = 0; k < chunks.size(); ++k) {
        FastEngine::lib_required = false;
        try {
            eng_[0] = std::make_unique<FastEngine>(q_[0], *model_[0], n_ctx, false, chunks[k], kv_bits);
            {
                NoReserve nr(!same);
                eng_[1] = std::make_unique<FastEngine>(q_[1], *model_[1], n_ctx, false, chunks[k], kv_bits);
            }
            FastEngine::lib_required = false;
            break;
        } catch (const std::exception &) {
            FastEngine::lib_required = false;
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
                  "tensor parallel (EXPERIMENTAL): 2 shards, exchanges %s, %s; weights %.0f + %.0f MiB, expert width %d + %d, prompt chunk %d",
                  link_.p2p ? "peer-to-peer" : "through host memory",
                  devs_.size() == 1 ? "both on one card (test mode)" : "two cards", model_[0]->weight_bytes / 1048576.0,
                  model_[1]->weight_bytes / 1048576.0, model_[0]->hp.n_ff, model_[1]->hp.n_ff, eng_[0]->prefill_chunk());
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

// INK_TP_TIME: every 64 operations, the wall time an operation and where each shard's host thread waited
void TpEngine::time_op(double ms) {
    op_ms_ += ms;
    if (++ops_ % 64) return;
    TpLink & L = link_;
    const double n = 64.0, nx = (double) std::max<uint64_t>(1, L.n_take[0]);
    std::fprintf(stderr,
                 "tp timing, %.0f operations: %.2f ms an operation, %.0f exchanges each; waiting for its own GPU %.2f / %.2f ms, "
                 "for the other card %.2f / %.2f ms (shard 0 / 1); %.1f us an exchange waiting for the other card (shard 0)\n",
                 n, op_ms_ / n, nx / n, L.own_ms[0] / n, L.own_ms[1] / n, L.peer_ms[0] / n, L.peer_ms[1] / n, 1000.0 * L.peer_ms[0] / nx);
    op_ms_ = 0;
    for (int s = 0; s < TpLink::N; ++s) L.own_ms[s] = L.peer_ms[s] = 0, L.n_take[s] = 0;
}

template <typename F0, typename F1> auto TpEngine::both(F0 && f0, F1 && f1) -> decltype(f0()) {
    check_link();
    struct Timer {  // the operation's wall time (INK_TP_TIME)
        TpEngine * t;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        uint64_t x0 = t->link_.n_take[0];
        ~Timer() {  // operations with exchanges only (not commits, snapshots)
            if (t->link_.timing && t->link_.n_take[0] != x0) t->time_op(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    } timer{this};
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
    for (auto & e : eng_) e->prepare_checks();  // first check: its graph segments, one card after the other
    return both([&]() -> const std::vector<float> & { return eng_[0]->verify(tokens, pos0); }, [&] { eng_[1]->verify_only(tokens, pos0); });
}

std::vector<int32_t> TpEngine::verify_argmax(const std::vector<int> & tokens, int pos0) {
    for (auto & e : eng_) e->prepare_checks();  // first check: its graph segments, one card after the other
    return both([&] { return eng_[0]->verify_argmax(tokens, pos0); }, [&] { eng_[1]->verify_only(tokens, pos0); });
}

std::array<int, 2> TpEngine::verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) {
    for (auto & e : eng_) e->prepare_checks();  // first check: its graph segments, one card after the other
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
