#include <chrono>
#include "mistral5_experts.h"
#include "mistral5_cpu.h"

#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ink::mistral5 {

namespace {

size_t matrix_bytes(const GgufTensor & t, uint32_t format) {
    const auto block = q::shape(format);
    return (size_t) (t.ne[0] / block.elems) * t.ne[1] * block.bytes;
}

struct PackedExpert {
    // Every byte is filled by a GGUF read or conversion before publication.
    // Avoid zeroing a multi-megabyte buffer on every cache miss.
    std::unique_ptr<uint8_t[]> data;
    size_t bytes = 0;
    void allocate(size_t n) {
        data = std::make_unique_for_overwrite<uint8_t[]>(n);
        bytes = n;
    }
    bool convert = false;
    size_t up_bytes = 0;
    uint32_t up_type = 0, down_type = 0;
};

}  // namespace

void quantize_mxfp4_q2(const uint8_t * source, uint8_t * target, size_t elements) {
    // Q2_0 has the levels [-1, 0, 1, 2]. Fit both signs of the scale to each 64-value block.
    for (size_t i = 0; i < elements; i += 64, source += 34, target += 18) {
        float x[64];
        q::decode32(q::MXFP4, source, 0, x);
        q::decode32(q::MXFP4, source + 17, 0, x + 32);
        float max_abs = 0;
        for (float v : x) max_abs = std::max(max_abs, std::abs(v));
        float best_error = INFINITY;
        for (float sign : {-1.0f, 1.0f}) {
            float scale = sign * max_abs / 2;
            auto level = [&](float v) {
                return scale == 0 ? 0 : (int) sycl::rint(std::clamp(v / scale, -1.0f, 2.0f));
            };
            for (int iter = 0; iter < 2; ++iter) {
                float cross = 0, sq = 0;
                for (float v : x) {
                    const int l = level(v);
                    cross += v * l;
                    sq += l * l;
                }
                if (sq > 0) scale = cross / sq;
            }
            const sycl::half fp16 = (sycl::half) scale;
            scale = (float) fp16;
            float error = 0;
            for (float v : x) {
                const float delta = v - scale * level(v);
                error += delta * delta;
            }
            if (error < best_error) {
                best_error = error;
                const uint16_t bits = sycl::bit_cast<uint16_t>(fp16);
                target[0] = (uint8_t) bits;
                target[1] = (uint8_t) (bits >> 8);
                std::memset(target + 2, 0, 16);
                for (int j = 0; j < 64; ++j)
                    target[2 + j / 4] |= (uint8_t) ((level(x[j]) + 1) << ((j % 4) * 2));
            }
        }
    }
}

struct ExpertStream;

struct ExpertReaders::Impl {
    using Job = std::packaged_task<PackedExpert()>;
    std::mutex mutex;
    std::condition_variable_any ready;
    std::deque<Job> jobs;
    std::vector<std::jthread> workers;
    // One in-order compute queue per engine, so consecutive layers can reuse the staging buffer.
    uint8_t * staging = nullptr;
    size_t capacity = 0;
    std::optional<sycl::context> context;
    std::unique_ptr<ExpertStream> stream;
    bool gpu_pack = true;
    ExpertPolicy policy;
    // Host slots the GPU may still be reading (zero-copy kernels, asynchronous uploads) carry the sequence number of
    // their last use; `drained` is the highest number known complete. A slot is reused only once its use drained.
    uint64_t zc_seq = 0, drained = 0;

    ~Impl();

    ExpertStats * stats = nullptr;  // the visit's counters (sync timing)
    bool cpu_jobs = false;          // the visit runs CPU experts (they read RAM slots)
    bool prefill = false;           // a multi-token visit: no RAM releases (they would churn the copy-backs)
    // The visit's experts whose kernels wait to be launched together. They go before anything overwrites their weights,
    // and before a drain counts their RAM slots as read.
    const std::function<void()> * launch = nullptr;
    void launch_pending() const { if (launch && *launch) (*launch)(); }
    sycl::queue * copy = nullptr;   // the upload queue, when not the compute queue
    std::vector<sycl::event> * traced = nullptr;
    std::chrono::steady_clock::time_point first_upload{};
    sycl::queue & uploads(sycl::queue & compute) { return copy ? *copy : compute; }
    void sync(sycl::queue & queue) {
        launch_pending();
        const uint64_t seq = zc_seq;
        const auto t0 = std::chrono::steady_clock::now();
        if (copy) copy->wait_and_throw();
        queue.wait_and_throw();
        if (stats) {
            stats->sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++stats->syncs;
        }
        drained = seq;
    }

    // A pinned source is copied asynchronously (the caller marks its slot busy); a pageable one is waited for.
    sycl::event upload(sycl::queue & queue, uint8_t * target, const uint8_t * source, size_t bytes, bool convert, bool pinned) {
        if (!pinned) launch_pending();
        if (!convert) {
            auto done = queue.memcpy(target, source, bytes);
            if (traced) {
                if (traced->empty()) first_upload = std::chrono::steady_clock::now();
                traced->push_back(done);
            }
            if (!pinned) {
                const uint64_t seq = zc_seq;
                done.wait_and_throw();  // in order: everything before it finished too
                drained = seq;
            }
            return done;
        }
        if (capacity < bytes) {
            sync(queue);
            if (staging) sycl::free(staging, *context);
            staging = nullptr;
            capacity = 0;
            context = queue.get_context();
            staging = sycl::malloc_device<uint8_t>(bytes, queue);
            if (!staging) throw std::runtime_error("mistral5: cannot allocate conversion buffer");
            capacity = bytes;
        }
        auto * raw = staging;
        const uint64_t seq = zc_seq;
        queue.memcpy(raw, source, bytes).wait_and_throw();
        drained = seq;
        queue.parallel_for(sycl::range<1>(bytes / 34), [=](sycl::id<1> i) {
            quantize_mxfp4_q2(raw + 34 * i[0], target + 18 * i[0], 64);
        });
        return {};
    }

    Impl(int threads, bool pack, ExpertPolicy p) : gpu_pack(pack), policy(p) {
        for (int i = 0; i < threads; ++i) {
            workers.emplace_back([this](std::stop_token stop) {
                for (;;) {
                    std::unique_lock lock(mutex);
                    if (!ready.wait(lock, stop, [&] { return !jobs.empty(); })) return;
                    auto job = std::move(jobs.front());
                    jobs.pop_front();
                    lock.unlock();
                    job();
                }
            });
        }
    }

    std::future<PackedExpert> submit(Job job) {
        auto result = job.get_future();
        if (workers.empty()) {
            job();
            return result;
        }
        {
            std::lock_guard lock(mutex);
            jobs.push_back(std::move(job));
        }
        ready.notify_one();
        return result;
    }
};

ExpertReaders::ExpertReaders(int threads, bool pack, ExpertPolicy policy)
    : impl_(std::make_unique<Impl>(threads, pack, policy)) {}
void ExpertReaders::drained() { impl_->drained = impl_->zc_seq; }
void ExpertReaders::copy_queue(sycl::queue * queue) { impl_->copy = queue; }
void ExpertReaders::trace_uploads(std::vector<sycl::event> * events) { impl_->traced = events; }
std::chrono::steady_clock::time_point ExpertReaders::first_upload() const { return impl_->first_upload; }

struct ExpertCache::Impl {
    struct Entry {
        int slot = -1, hslot = -1;  // GPU slot, pinned host slot
        uint64_t gpu_at = 0, host_at = 0;
        bool hot = false, prefetched = false, in_use = false;
        bool layer = false;
        bool released = false;  // hot on the GPU, its RAM slot given back: copied back to RAM if evicted  // routed in the layer being visited: its GPU slot stays until the layer's kernels are queued
        unsigned hits = 0;
    };
    struct Pool {
        size_t slot_bytes = 0;
        std::vector<int> owners;
        std::vector<uint64_t> busy;  // host pools: sequence number of the last GPU read
        // Host pools: the last asynchronous copy from or into the slot, when that was its only pending use (busy
        // marks from zero-copy kernels have no event). A finished copy frees the slot without draining the GPU.
        std::vector<sycl::event> copies;
        std::vector<char> zero_copy;
        uint8_t * data = nullptr;
    };
    sycl::queue & queue;
    ExpertTensor up, down;
    ExpertTensor cold_up, cold_down;  // a second GGUF the cold experts are read from (hybrid), else empty
    bool mixed;
    uint64_t clock = 0;
    int since_decay = 0;
    bool protect = false;
    std::vector<Entry> entries;
    std::vector<int> ranked;  // most routed first (the profile), else by id
    std::vector<float> share;  // the profile: how often a token routes to each expert
    std::array<Pool, 2> pools, hosts;  // [0] native precision, [1] 2-bit cold experts (mixed mode)

    Impl(sycl::queue & q, ExpertTensor u, ExpertTensor d, size_t vram, size_t ram, std::span<const uint64_t> profile,
         int hot, bool quantize, ExpertTensor cu, ExpertTensor cd, size_t native_host, int routes)
        : queue(q), up(u), down(d), cold_up(cu), cold_down(cd),
          mixed(cu.tensor || (quantize && (up.tensor->type == q::MXFP4 || down.tensor->type == q::MXFP4))),
          entries((size_t) (up.tensor->ne[2] + (cu.first ? cu.tensor->ne[2] : 0))) {
        if (!profile.empty() && profile.size() != entries.size()) throw std::runtime_error("mistral5: invalid expert profile");
        std::vector<int> order(entries.size());
        std::iota(order.begin(), order.end(), 0);
        if (!profile.empty()) {
            const auto peak = *std::max_element(profile.begin(), profile.end());
            if (peak) for (size_t i = 0; i < profile.size(); ++i)
                entries[i].hits = (unsigned) (16.0 * profile[i] / peak);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return profile[a] > profile[b]; });
            if (peak) ranked = order;
            // Every token routes to the same number of experts, and none to one expert twice.
            const double total = std::accumulate(profile.begin(), profile.end(), 0.0);
            for (const auto n : profile) share.push_back(total ? (float) std::min(1.0, n / total * routes) : 0.0f);
        }
        // A single-file hybrid numbers its hot experts first: they are the native tensor's.
        const int native = cold_up.first ? cold_up.first : mixed ? std::min(hot, (int) entries.size()) : (int) entries.size();
        const int cold = (int) entries.size() - native;
        if (cold_up.first) for (int i = 0; i < native; ++i) entries[i].hot = true;
        else for (int i = 0; i < native; ++i) entries[order[i]].hot = true;
        const int coldest = cold_up.first ? (int) entries.size() - 1 : order.back();
        const uint32_t up_cold = format(*up.tensor, coldest);
        const uint32_t down_cold = format(*down.tensor, coldest);
        const size_t native_bytes = matrix_bytes(*up.tensor, up.tensor->type) + matrix_bytes(*down.tensor, down.tensor->type);
        const size_t cold_bytes = matrix_bytes(*up.tensor, up_cold) + matrix_bytes(*down.tensor, down_cold);
        pools[0].slot_bytes = hosts[0].slot_bytes = native_bytes;
        pools[1].slot_bytes = hosts[1].slot_bytes = cold_bytes;
        // A cold file: the budgets split by footprint (every hot expert at its size, every cold one at its own).
        const double native_share = cold_up.tensor && native
            ? (double) native * native_bytes / ((double) native * native_bytes + (double) cold * cold_bytes)
            : (double) native / entries.size();
        const size_t native_vram = (size_t) (vram * native_share);
        // The caller may size the two RAM pools itself (budgets ranked by routing, mistral5_budget.h).
        const size_t native_ram = native_host != SIZE_MAX ? std::min(native_host, ram) : (size_t) (ram * native_share);
        try {
            allocate(pools[0], native_vram, native, false);
            allocate(pools[1], vram - native_vram, cold, false);
            allocate(hosts[0], native_ram, native, true);
            allocate(hosts[1], ram - native_ram, cold, true);
        } catch (...) {
            release();
            throw;
        }
    }

    void allocate(Pool & pool, size_t bytes, int experts, bool host) {
        if (!experts) return;
        // The GPU always has a slot to stage a miss in; a zero host budget disables the RAM tier.
        const size_t slots = std::min(host ? bytes / pool.slot_bytes : std::max(bytes / pool.slot_bytes, size_t{1}),
                                      (size_t) experts);
        if (!slots) return;
        pool.owners.assign(slots, -1);
        pool.busy.assign(host ? slots : 0, 0);
        pool.copies.assign(host ? slots : 0, sycl::event{});
        pool.zero_copy.assign(host ? slots : 0, 0);
        pool.data = host ? sycl::malloc_host<uint8_t>(slots * pool.slot_bytes, queue)
                         : sycl::malloc_device<uint8_t>(slots * pool.slot_bytes, queue);
        if (!pool.data)
            throw std::runtime_error(host ? "mistral5: cannot pin the expert RAM cache (lower ARCANGEL_MISTRAL5_RAM_MB)"
                                          : "mistral5: cannot allocate the expert cache");
    }

    void release() {
        queue.wait();
        for (auto * group : {&pools, &hosts})
            for (auto & pool : *group)
                if (pool.data) sycl::free(pool.data, queue), pool.data = nullptr;
    }

    ~Impl() { release(); }

    uint32_t format(const GgufTensor & t, int expert) const {
        if (cold_up.tensor && !entries[expert].hot) return &t == up.tensor ? cold_up.tensor->type : cold_down.tensor->type;
        return mixed && !entries[expert].hot && t.type == q::MXFP4 ? uint32_t{q::Q2_0} : t.type;
    }

    // Converted on the GPU or CPU (costly to redo); experts read from a cold file are not.
    bool converted(int expert) const {
        if (cold_up.tensor) return false;
        return format(*up.tensor, expert) != up.tensor->type || format(*down.tensor, expert) != down.tensor->type;
    }

    int id(const Entry & e) const { return (int) (&e - entries.data()); }

    ExpertWeights weights(int expert, const Pool & pool, int slot) const {
        return weights_at(expert, pool.data + (size_t) slot * pool.slot_bytes);
    }

    ExpertWeights weights_at(int expert, const uint8_t * base) const {
        const uint32_t up_type = format(*up.tensor, expert), down_type = format(*down.tensor, expert);
        return {base, base + matrix_bytes(*up.tensor, up_type), up_type, down_type};
    }

    uint8_t * host_data(const Entry & e) { auto & h = hosts[e.hot ? 0 : 1]; return h.data + (size_t) e.hslot * h.slot_bytes; }

    PackedExpert read(int expert, bool gpu_pack) {
        thread_local std::vector<uint8_t> raw;
        PackedExpert result;
        if (cold_up.tensor && !entries[expert].hot) {
            result.up_type = cold_up.tensor->type;
            result.down_type = cold_down.tensor->type;
            result.up_bytes = matrix_bytes(*cold_up.tensor, result.up_type);
            const size_t down_bytes = matrix_bytes(*cold_down.tensor, result.down_type);
            result.allocate(result.up_bytes + down_bytes);
            entries[expert].prefetched = false;
            const std::array requests{
                GgufFile::Read{cold_up.file, cold_up.tensor->data + (size_t) (expert - cold_up.first) * result.up_bytes, result.data.get(),
                               result.up_bytes, false},
                GgufFile::Read{cold_down.file, cold_down.tensor->data + (size_t) (expert - cold_down.first) * down_bytes,
                               result.data.get() + result.up_bytes, down_bytes, false},
            };
            GgufFile::read(requests);
            return result;
        }
        result.up_type = format(*up.tensor, expert);
        result.down_type = format(*down.tensor, expert);
        result.up_bytes = matrix_bytes(*up.tensor, result.up_type);

        bool convert_up = result.up_type != up.tensor->type;
        bool convert_down = result.down_type != down.tensor->type;
        const size_t up_raw = matrix_bytes(*up.tensor, up.tensor->type);
        const size_t down_raw = matrix_bytes(*down.tensor, down.tensor->type);
        if (gpu_pack && convert_up && convert_down) {
            result.convert = true;
            result.up_bytes = up_raw;
            result.allocate(up_raw + down_raw);
            convert_up = convert_down = false;
        } else {
            result.allocate(result.up_bytes + matrix_bytes(*down.tensor, result.down_type));
        }
        const size_t raw_down_offset = convert_up ? up_raw : 0;
        raw.resize(raw_down_offset + (convert_down ? down_raw : 0));
        const bool prefetched = std::exchange(entries[expert].prefetched, false);
        const std::array requests{
            GgufFile::Read{up.file, up.tensor->data + expert * up_raw, convert_up ? raw.data() : result.data.get(),
                           up_raw, prefetched},
            GgufFile::Read{down.file, down.tensor->data + expert * down_raw,
                           convert_down ? raw.data() + raw_down_offset : result.data.get() + result.up_bytes, down_raw, prefetched},
        };
        GgufFile::read(requests);
        if (convert_up) quantize_mxfp4_q2(raw.data(), result.data.get(), (size_t) up.tensor->ne[0] * up.tensor->ne[1]);
        if (convert_down) quantize_mxfp4_q2(raw.data() + raw_down_offset, result.data.get() + result.up_bytes,
                                           (size_t) down.tensor->ne[0] * down.tensor->ne[1]);
        return result;
    }

    // Wait until the GPU no longer uses host slot s: its last copy alone when it has one, else drain the GPU.
    void wait_host_slot(Pool & pool, int s, ExpertReaders::Impl & r) {
        if (pool.zero_copy[s]) {  // a kernel may still read it in place: no event to wait for
            r.sync(queue);
            pool.zero_copy[s] = 0;
            return;
        }
        auto & copy = pool.copies[s];
        if (copy.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
            const auto t0 = std::chrono::steady_clock::now();
            copy.wait_and_throw();
            if (r.stats) {
                r.stats->sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ++r.stats->syncs;
            }
        }
        pool.busy[s] = 0;
        copy = {};
    }

    // A pinned slot for e: a free one, else the least recently used whose entry is not serving a CPU job.
    bool take_host_slot(Entry & e, ExpertReaders::Impl & r) {
        auto & pool = hosts[e.hot ? 0 : 1];
        if (pool.owners.empty()) return false;
        int best = -1;
        for (int s = 0; s < (int) pool.owners.size(); ++s) {
            const int o = pool.owners[s];
            if (o < 0) { best = s; break; }
            if (entries[o].in_use || entries[o].layer) continue;
            if (best < 0) { best = s; continue; }
            const auto & incumbent = entries[pool.owners[best]];
            if (protect && entries[o].hits != incumbent.hits) {
                if (entries[o].hits < incumbent.hits) best = s;
            } else if (entries[o].host_at < incumbent.host_at) best = s;
        }
        if (best < 0) return false;
        if (pool.busy[best] > r.drained) wait_host_slot(pool, best, r);  // the GPU may still be reading the old contents
        if (const int o = pool.owners[best]; o >= 0) entries[o].hslot = -1;
        pool.owners[best] = id(e);
        e.hslot = best;
        return true;
    }

    // A GPU slot for e. The victim keeps its RAM copy if it has one; converted experts without one are copied back.
    int take_gpu_slot(Entry & e, ExpertReaders::Impl & r) {
        auto & pool = pools[e.hot ? 0 : 1];
        auto slot = std::min_element(pool.owners.begin(), pool.owners.end(), [&](int a, int b) {
            if (a < 0 || b < 0) return a < b;
            if (entries[a].layer != entries[b].layer) return !entries[a].layer;
            if (protect && entries[a].hits != entries[b].hits) return entries[a].hits < entries[b].hits;
            return entries[a].gpu_at < entries[b].gpu_at;
        });
        const int index = (int) (slot - pool.owners.begin());
        if (*slot >= 0) {
            auto & old = entries[*slot];
            if (old.layer) r.launch_pending();
            if (old.hslot < 0 && (converted(*slot) || old.released) && take_host_slot(old, r)) {
                auto & host = hosts[old.hot ? 0 : 1];
                const auto back = r.uploads(queue).memcpy(host_data(old), pool.data + (size_t) index * pool.slot_bytes, pool.slot_bytes);
                if (r.cpu_jobs) r.sync(queue);  // a CPU job may read the copy before the GPU next drains
                else {  // a later CPU claim or reuse of the slot waits for the copy
                    host.busy[old.hslot] = ++r.zc_seq;
                    host.copies[old.hslot] = back;
                }
                old.host_at = clock;
                ++r.stats->demoted;
            }
            old.released = false;
            old.slot = -1;
            *slot = -1;
        }
        return index;
    }

    ExpertWeights admit(Entry & e, const uint8_t * source, size_t bytes, bool convert, bool pinned,
                        ExpertReaders::Impl & r, ExpertStats & stats) {
        auto & pool = pools[e.hot ? 0 : 1];
        const int index = take_gpu_slot(e, r);
        const auto done = r.upload(r.uploads(queue), pool.data + (size_t) index * pool.slot_bytes, source, bytes, convert, pinned);
        if (pinned) {
            auto & host = hosts[e.hot ? 0 : 1];
            host.busy[e.hslot] = ++r.zc_seq;
            host.copies[e.hslot] = done;
        }
        e.slot = index;
        pool.owners[index] = id(e);
        ++stats.admitted;
        return weights(id(e), pool, index);
    }

    // An expert already stored at its final precision, straight into a pinned upload slot.
    void read_into(int expert, uint8_t * dest) const {
        const bool cold = cold_up.tensor && !entries[expert].hot;
        const auto & u = cold ? cold_up : up, & d = cold ? cold_down : down;
        const size_t ub = matrix_bytes(*u.tensor, u.tensor->type), db = matrix_bytes(*d.tensor, d.tensor->type);
        const std::array requests{
            GgufFile::Read{u.file, u.tensor->data + (size_t) (expert - (cold ? u.first : 0)) * ub, dest, ub, false},
            GgufFile::Read{d.file, d.tensor->data + (size_t) (expert - (cold ? d.first : 0)) * db, dest + ub, db, false},
        };
        GgufFile::read(requests);
    }

    ExpertWeights get(int expert, std::future<PackedExpert> & pending, ExpertReaders::Impl & r, ExpertStats & stats) {
        auto & e = entries.at(expert);
        e.gpu_at = e.host_at = ++clock;
        auto & pool = pools[e.hot ? 0 : 1];
        if (e.slot >= 0) return weights(expert, pool, e.slot);
        if (e.hslot < 0) {
            const auto t0 = std::chrono::steady_clock::now();
            auto fresh = pending.valid() ? pending.get() : read(expert, r.gpu_pack);
            stats.read_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const auto & host = hosts[e.hot ? 0 : 1];
            if (fresh.convert || fresh.bytes != host.slot_bytes || !take_host_slot(e, r))
                return admit(e, fresh.data.get(), fresh.bytes, fresh.convert, false, r, stats);
            std::memcpy(host_data(e), fresh.data.get(), fresh.bytes);
        }
        auto & host = hosts[e.hot ? 0 : 1];
        if (r.policy.zero_copy && e.hits <= r.policy.admit_hits) {
            host.busy[e.hslot] = ++r.zc_seq;
            host.zero_copy[e.hslot] = 1;
            ++stats.zero_copy;
            return weights(expert, host, e.hslot);
        }
        auto w = admit(e, host_data(e), host.slot_bytes, false, true, r, stats);
        if (r.policy.release_hits && !r.prefill && e.hits >= r.policy.release_hits) {  // keeps its busy mark until the upload drains
            host.owners[e.hslot] = -1;
            e.hslot = -1;
            e.released = true;
        }
        return w;
    }
};

// Long prompts: SSD reads, uploads and kernels in flight at once, across layers. Experts go up in whatever order they
// are ready, through a ring of device banks that each hold one layer's. The current visit comes first. Ahead of it, the
// profile picks experts of the next layers that a chunk this long almost surely routes to; a wrong guess costs its
// transfer only. Cache placements never change here. One thread drives all of it.
struct ExpertStream {
    using Cache = ExpertCache::Impl;
    using Clock = std::chrono::steady_clock;
    static constexpr int none = -1, window = 3, reserve = 2;  // layers ahead; banks a guess may not take
    struct Item {
        int expert;
        size_t offset;
    };
    struct Bank {
        Cache * cache = nullptr;
        std::vector<Item> items;
        size_t used = 0;
        sycl::event uploaded, consumed;
        uint64_t seq = 0;
        bool closed = false, running = false;
    };
    struct Read {
        Cache * cache;  // nullptr: nobody needs it any more
        int expert, host;
        std::future<PackedExpert> ready;
    };
    struct Target {  // a layer's experts not yet on their way
        Cache * cache = nullptr;
        int tokens = 0;
        bool planned = false;
        std::deque<int> ram, ssd;
    };
    ExpertReaders::Impl & r;
    sycl::queue & copy;
    uint8_t * device, * host;
    size_t bank_bytes, host_slot = 0, host_bytes;
    std::vector<Bank> banks;
    std::vector<int> free_hosts;
    std::deque<std::pair<sycl::event, int>> uploading;  // host slots a copy still reads
    std::deque<Read> reads;
    std::deque<Target> targets;  // the visits to come, the current one first
    bool visiting = false;
    uint64_t seq = 0;
    sycl::event last_copy;

    ExpertStream(ExpertReaders::Impl & readers, sycl::queue & c, uint8_t * d, size_t bytes, uint8_t * h, size_t hb, size_t n)
        : r(readers), copy(c), device(d), host(h), bank_bytes(bytes / std::max<size_t>(n, reserve + 2) / 4096 * 4096), host_bytes(hb),
          banks(std::max<size_t>(n, reserve + 2)) {}
    ~ExpertStream() { reset(); }

    static bool done(const sycl::event & e) {
        return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    }
    static size_t bytes(const Cache & c, int expert) { return c.pools[c.entries[expert].hot ? 0 : 1].slot_bytes; }
    static bool usable(const Cache & c) {
        return !c.ranked.empty() && (c.cold_up.tensor || (!c.mixed && c.up.tensor->type == q::IQ2_XXS));
    }

    // Forget everything in flight: placements may change afterwards.
    void reset() noexcept {
        for (auto & f : reads) if (f.ready.valid()) f.ready.wait();
        try { copy.wait(); } catch (...) {}
        for (auto & b : banks) {
            try { if (b.running) b.consumed.wait(); } catch (...) {}
            b = Bank{};
        }
        reads.clear();
        uploading.clear();
        targets.clear();
        visiting = false;
        free_hosts.clear();
        if (host_slot) for (int i = 0; i < (int) (host_bytes / host_slot); ++i) free_hosts.push_back(i);
    }

    void expect(Cache * c, int tokens) {
        size_t slot = 0;
        for (const auto & pool : c->pools) slot = std::max(slot, pool.slot_bytes);
        slot = (slot + 4095) / 4096 * 4096;
        if (slot > bank_bytes || slot > host_bytes)
            throw std::runtime_error("mistral5: stream bank or pinned staging area smaller than one expert");
        if (slot > host_slot) {
            if (!targets.empty() || !reads.empty()) reset();
            host_slot = slot;
            reset();
        }
        targets.push_back({c, tokens, false, {}, {}});
    }

    bool coming(const Cache * c, int expert) const {
        for (const auto & b : banks)
            if (b.cache == c && !b.running)
                for (const auto & i : b.items) if (i.expert == expert) return true;
        return std::any_of(reads.begin(), reads.end(), [&](const Read & x) { return x.cache == c && x.expert == expert; });
    }

    void plan(Target & t) {
        t.planned = true;
        if (!usable(*t.cache)) return;
        for (const int e : t.cache->ranked) {
            // Tokens of one text share experts, so count them as a third as many independent draws, a sixth in a
            // short chunk: there a wrong guess costs more than the head start gains.
            if (t.cache->share[e] * t.tokens < (t.tokens < 1024 ? 6 : 3) * 3.0f) break;  // under 95%
            const auto & entry = t.cache->entries[e];
            if (entry.slot < 0) (entry.hslot >= 0 ? t.ram : t.ssd).push_back(e);
        }
    }

    Bank * open_bank(Cache * c, size_t need, bool guess) {
        for (auto & b : banks)
            if (b.cache == c && !b.closed && !b.running) {
                if (b.used + need <= bank_bytes) return &b;
                b.closed = true;
            }
        Bank * free = nullptr;
        int count = 0;
        for (auto & b : banks) {
            if (b.running && done(b.consumed)) b = Bank{};
            if (!b.cache) free = &b, ++count;
        }
        if (!free || (guess && count <= reserve)) return nullptr;
        free->cache = c;
        free->seq = ++seq;
        return free;
    }

    bool put(Cache * c, int expert, const uint8_t * src, int host_id, bool guess) {
        const size_t live = bytes(*c, expert), room = (live + 255) / 256 * 256;
        auto * b = open_bank(c, room, guess);
        if (!b) return false;
        last_copy = b->uploaded = copy.memcpy(device + (size_t) (b - banks.data()) * bank_bytes + b->used, src, live);
        b->items.push_back({expert, b->used});
        b->used += room;
        if (host_id >= 0) uploading.emplace_back(last_copy, host_id);
        if (r.stats) {
            r.stats->upload_bytes += live;
            if (host_id >= 0) r.stats->read_bytes += live;
        }
        return true;
    }

    // Move everything that can move. Returns whether anything did.
    bool pump() {
        bool progress = false;
        while (!uploading.empty() && done(uploading.front().first)) {
            free_hosts.push_back(uploading.front().second);
            uploading.pop_front();
        }
        for (auto it = reads.begin(); it != reads.end();) {
            if (it->cache || it->ready.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                ++it;
                continue;
            }
            free_hosts.push_back(it->host);
            it = reads.erase(it);
        }
        const size_t ahead = std::min(targets.size(), (size_t) window);
        for (size_t t = 0; t < ahead; ++t) {
            auto & target = targets[t];
            if (!target.planned) plan(target);
            // Reserve a staging slot for an unpredicted miss in the current layer.
            while (!target.ssd.empty() && free_hosts.size() > (t ? 1u : 0u)) {
                const int slot = free_hosts.back(), id = target.ssd.front();
                free_hosts.pop_back();
                target.ssd.pop_front();
                auto * dest = host + (size_t) slot * host_slot;
                reads.push_back({target.cache, id, slot, r.submit(ExpertReaders::Impl::Job([c = target.cache, id, dest] {
                                     c->read_into(id, dest);
                                     return PackedExpert{};
                                 }))});
                progress = true;
            }
        }
        for (size_t t = 0; t < ahead; ++t) {
            auto & target = targets[t];
            const bool guess = t || !visiting;
            // A finished read first: it holds a slot the SSD could be filling.
            for (auto it = reads.begin(); it != reads.end();) {
                if (it->cache != target.cache || it->ready.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                    ++it;
                    continue;
                }
                if (!put(it->cache, it->expert, host + (size_t) it->host * host_slot, it->host, guess)) break;
                it->ready.get();
                it = reads.erase(it);
                progress = true;
            }
            while (!target.ram.empty()) {
                const int id = target.ram.front();
                if (!put(target.cache, id, target.cache->host_data(target.cache->entries[id]), none, guess)) break;
                target.ram.pop_front();
                progress = true;
            }
        }
        return progress;
    }

    void visit(Cache & cache, std::span<const ExpertTask> tasks,
               const std::function<void(const ExpertTask &, ExpertWeights, bool)> & run,
               const std::function<bool()> & idle_work) {
        // Visits that were not announced (or came in another order) start afresh.
        if (targets.empty() || targets.front().cache != &cache) {
            reset();
            expect(&cache, 0);
        }
        std::vector<int> task(cache.entries.size(), none);
        for (size_t i = 0; i < tasks.size(); ++i) task[tasks[i].id] = (int) i;
        auto & target = targets.front();
        target.planned = true;
        target.ram.clear();
        target.ssd.clear();
        visiting = true;
        for (auto & x : reads) if (x.cache == &cache && task[x.expert] < 0) x.cache = nullptr;  // a wrong guess
        std::vector<size_t> resident;
        size_t to_run = 0;
        std::vector<int> ram, ssd;
        for (size_t i = 0; i < tasks.size(); ++i) {
            auto & e = cache.entries[tasks[i].id];
            if (e.slot >= 0) {
                e.gpu_at = ++cache.clock;
                resident.push_back(i);
                continue;
            }
            ++to_run;
            if (e.hslot >= 0) e.host_at = ++cache.clock;
            if (!coming(&cache, tasks[i].id)) (e.hslot >= 0 ? ram : ssd).push_back(tasks[i].id);
        }
        target.ram.assign(ram.begin(), ram.end());
        target.ssd.assign(ssd.begin(), ssd.end());

        auto & stats = *r.stats;
        const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        const auto begin = Clock::now();
        auto last = begin;
        std::deque<sycl::event> queued;  // compute submissions the GPU has not finished
        const auto mark = [&] { return queued.emplace_back(cache.queue.ext_oneapi_submit_barrier()); };
        for (size_t j = 0; j < resident.size(); ++j) {
            const auto & t = tasks[resident[j]];
            const auto & e = cache.entries[t.id];
            run(t, cache.weights(t.id, cache.pools[e.hot ? 0 : 1], e.slot), j + 1 == resident.size());
        }
        if (!resident.empty()) mark();
        const auto execute = [&](Bank & bank) {
            const auto * base = device + (size_t) (&bank - banks.data()) * bank_bytes;
            std::vector<const Item *> live;
            for (const auto & i : bank.items) if (task[i.expert] >= 0) live.push_back(&i);
            // Keep each format together so hybrid banks launch full tiles.
            std::stable_partition(live.begin(), live.end(), [&](const Item * i) { return cache.entries[i->expert].hot; });
            for (size_t j = 0; j < live.size(); ++j)
                run(tasks[task[live[j]->expert]], cache.weights_at(live[j]->expert, base + live[j]->offset), j + 1 == live.size());
            to_run -= live.size();
            bank.closed = bank.running = true;
            bank.consumed = mark();
        };
        bool idle = (bool) idle_work;
        while (to_run) {
            const auto t = Clock::now();
            while (!queued.empty() && done(queued.front())) queued.pop_front();
            if (queued.empty()) stats.gpu_idle_ms += ms(t - last);
            if (done(last_copy)) stats.copy_idle_ms += ms(t - last);
            if (reads.empty()) stats.read_idle_ms += ms(t - last);
            last = t;
            bool progress = pump();
            // Two submissions ahead keep the GPU fed without committing it to work an arriving bank should precede.
            while (to_run && queued.size() < 2) {
                Bank * next = nullptr;
                for (auto & b : banks)
                    if (b.cache == &cache && !b.running && !b.items.empty() && (!next || b.seq < next->seq)) next = &b;
                const bool all = target.ram.empty() && target.ssd.empty() &&
                    std::none_of(reads.begin(), reads.end(), [&](const Read & x) { return x.cache == &cache; });
                const bool closed = next && (next->closed || all);
                if (closed && done(next->uploaded)) execute(*next);
                else if (idle && (idle = idle_work())) mark();
                else if (closed) {
                    cache.queue.ext_oneapi_submit_barrier({next->uploaded});
                    execute(*next);
                } else if (next && queued.empty() && done(next->uploaded)) execute(*next);  // a part bank beats waiting
                else break;
                progress = true;
            }
            if (!progress) std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        // Guesses still on their way for this layer are of no use any more.
        for (auto & b : banks) if (b.cache == &cache && !b.running) {
            b.consumed = b.uploaded;
            b.closed = b.running = true;
        }
        visiting = false;
        targets.pop_front();
        pump();
        stats.stream_ms += ms(Clock::now() - begin);
    }
};

ExpertReaders::Impl::~Impl() {
    stream.reset();
    if (staging) sycl::free(staging, *context);
}
ExpertReaders::~ExpertReaders() = default;
void ExpertReaders::stream_buffers(sycl::queue * copy, uint8_t * device, size_t bytes, uint8_t * host, size_t host_bytes, size_t banks) {
    impl_->stream = std::make_unique<ExpertStream>(*impl_, *copy, device, bytes, host, host_bytes, banks);
}
void ExpertReaders::expect(ExpertCache & cache, int tokens, ExpertStats & stats) {
    impl_->stats = &stats;
    if (impl_->stream) impl_->stream->expect(cache.impl_.get(), tokens);
}
bool ExpertReaders::pump() { return impl_->stream && impl_->stream->pump(); }
void ExpertReaders::stream_reset() { if (impl_->stream) impl_->stream->reset(); }

ExpertCache::ExpertCache(sycl::queue & queue, ExpertTensor up, ExpertTensor down, size_t device_bytes, size_t host_bytes,
                         std::span<const uint64_t> profile, int hot_count, bool mixed, ExpertTensor cold_up,
                         ExpertTensor cold_down, size_t native_host_bytes, int routes)
    : impl_(std::make_unique<Impl>(queue, up, down, device_bytes, host_bytes, profile, hot_count, mixed, cold_up,
                                   cold_down, native_host_bytes, routes)) {}

ExpertCache::~ExpertCache() = default;

size_t ExpertCache::preload(ExpertReaders & readers) {
    auto & pool = *readers.impl_;
    auto & cache = *impl_;
    std::vector<int> order = cache.ranked;
    if (order.empty()) {
        order.resize(cache.entries.size());
        std::iota(order.begin(), order.end(), 0);
    }
    std::vector<int> picks;
    std::array<size_t, 2> room{};
    for (int i = 0; i < 2; ++i) {
        const auto & h = cache.hosts[i];
        room[i] = (size_t) std::count(h.owners.begin(), h.owners.end(), -1);
    }
    // A routing profile lets us populate disjoint GPU and RAM tiers before the first prompt.
    // A hybrid has separate hot and cold slot sizes. Only preload formats
    // already stored at their final precision.
    const bool place = !cache.ranked.empty() &&
        (cache.cold_up.tensor || (!cache.mixed && cache.up.tensor->type == q::IQ2_XXS));
    std::array<size_t, 2> next_device{};
    if (place) for (int i = 0; i < 2; ++i) room[i] += cache.pools[i].owners.size();
    size_t next_host = 0;
    for (int id : order) {
        auto & e = cache.entries[id];
        if (e.hslot >= 0 || e.slot >= 0 || cache.converted(id)) continue;
        if (room[e.hot ? 0 : 1] == 0) continue;
        --room[e.hot ? 0 : 1];
        picks.push_back(id);
    }
    const size_t window = std::max<size_t>(pool.workers.size() * 2, 1);
    std::deque<std::pair<int, std::future<PackedExpert>>> inflight;
    size_t loaded = 0, next = 0;
    while (next < picks.size() || !inflight.empty()) {
        while (next < picks.size() && inflight.size() < window) {
            const int id = picks[next++];
            inflight.emplace_back(id, pool.submit(ExpertReaders::Impl::Job([this, id] { return impl_->read(id, false); })));
        }
        auto [id, f] = std::move(inflight.front());
        inflight.pop_front();
        auto fresh = f.get();
        auto & e = cache.entries[id];
        const auto & host = cache.hosts[e.hot ? 0 : 1];
        if (fresh.convert || fresh.bytes != host.slot_bytes) continue;
        const int kind = e.hot ? 0 : 1;
        auto & gpu = cache.pools[kind];
        auto & slot = next_device[kind];
        if (place && slot < gpu.owners.size()) {
            cache.queue.memcpy(gpu.data + slot * gpu.slot_bytes, fresh.data.get(), gpu.slot_bytes).wait_and_throw();
            gpu.owners[slot] = id;
            e.slot = (int) slot++;
            e.released = true;
            continue;
        }
        if (!cache.take_host_slot(e, pool)) continue;
        std::memcpy(cache.host_data(e), fresh.data.get(), fresh.bytes);
        // The profile is in descending popularity order. Evict the tail first
        // when decode starts bringing in experts that missed both tiers.
        e.host_at = cache.ranked.empty() ? ++cache.clock : picks.size() - next_host++;
        loaded += fresh.bytes;
    }
    cache.clock = std::max<uint64_t>(cache.clock, picks.size());
    return loaded;
}

void ExpertCache::visit(ExpertReaders & readers, std::span<const ExpertTask> tasks, int tokens, bool protect,
                        const float * host_input, const int32_t * input_rows, const int32_t * output_rows,
                        float * host_output, float * device_output, ExpertStats & stats,
                        const std::function<void(const ExpertTask &, ExpertWeights, bool)> & run,
                        int cpu_max, std::vector<std::pair<size_t, ExpertWeights>> * cpu_claims,
                        const std::function<void()> & before_read_wait, const std::function<bool()> & idle_work,
                        const std::function<void()> & launch) {
    auto & pool = *readers.impl_;
    auto & cache = *impl_;
    pool.stats = &stats;
    cache.protect = protect;
    // Routing counts decide placement (GPU, zero-copy, CPU) and, with protect, eviction order.
    if ((cache.since_decay += tokens) >= 64) {
        for (auto & e : cache.entries) e.hits /= 2;
        cache.since_decay %= 64;
    }
    const auto & up = *cache.up.tensor;
    const int latent = (int) up.ne[0], hidden = (int) up.ne[1];
    const bool cpu = host_input && !pool.workers.empty() && cpu_supported(up.type, cache.down.tensor->type);
    pool.cpu_jobs = cpu;
    pool.prefill = tokens > 8;
    // Read ahead while the GPU is working through resident experts.
    const size_t window = pool.workers.empty() ? 1 : pool.workers.size() * 2;
    std::vector<std::future<PackedExpert>> pending(tasks.size());
    size_t next = 0, outstanding = 0;
    for (const auto & t : tasks) cache.entries.at(t.id).layer = true;
    struct Unpin {
        std::vector<Impl::Entry> & entries;
        std::span<const ExpertTask> tasks;
        ExpertReaders::Impl & readers;
        ~Unpin() {
            for (const auto & t : tasks) entries[t.id].layer = false;
            readers.launch = nullptr;
        }
    } unpin{cache.entries, tasks, pool};
    try {
        // Reserve RAM hits for the CPU before GPU admissions can displace them. Only singleton routes of experts
        // that are not hot use the CPU; shared experts amortize one GPU read across the batch.
        for (size_t i = 0; i < tasks.size(); ++i) {
            const auto [id, start, count] = tasks[i];
            auto & e = cache.entries.at(id);
            e.hits += count;
            if (e.slot >= 0) ++stats.gpu_hits;
            else if (e.hslot < 0) ++stats.reads;
            else {
                ++stats.host_hits;
                if (!cpu || count != 1 || e.hits > pool.policy.admit_hits) continue;
                e.in_use = true;
                e.host_at = ++cache.clock;
                const auto w = cache.weights(id, cache.hosts[e.hot ? 0 : 1], e.hslot);
                auto * x = host_input + (size_t) input_rows[start] * latent;
                auto * y = host_output + (size_t) output_rows[start] * latent;
                pending[i] = pool.submit(ExpertReaders::Impl::Job([=] {
                    cpu_expert(w.up, w.up_type, w.down, w.down_type, latent, hidden, x, y);
                    return PackedExpert{};
                }));
                ++stats.cpu;
            }
        }
        if (cpu_max > 0 && cpu_claims && !cpu) {
            std::vector<size_t> host;
            for (size_t i = 0; i < tasks.size(); ++i) {
                const auto & e = cache.entries[tasks[i].id];
                if (e.slot < 0 && e.hslot >= 0 && !e.in_use) host.push_back(i);
            }
            std::stable_sort(host.begin(), host.end(), [&](size_t a, size_t b) {
                return cache.entries[tasks[a].id].hits < cache.entries[tasks[b].id].hits;
            });
            for (size_t k = 0; k < host.size() && (int) cpu_claims->size() < cpu_max; ++k) {
                const int id = tasks[host[k]].id;
                auto & e = cache.entries[id];
                const auto w = cache.weights(id, cache.hosts[e.hot ? 0 : 1], e.hslot);
                if (w.up_type == q::MXFP4 && (!cache.cold_up.tensor || !pool.policy.cpu_mxfp4)) continue;
                if (!CpuExperts::supports(w.up_type, w.down_type)) continue;
                if (auto & host = cache.hosts[e.hot ? 0 : 1]; host.busy[e.hslot] > pool.drained)
                    host.copies[e.hslot].wait_and_throw();  // a copy-back into the slot may still be running
                e.in_use = true;
                e.host_at = ++cache.clock;
                cpu_claims->push_back({host[k], w});
                ++stats.cpu;
            }
        }
        // GPU-resident experts first, then RAM uploads, then SSD reads (started now, finishing meanwhile). Hits run
        // before any admission, so no admission evicts an expert this layer still needs from the GPU.
        std::vector<size_t> order, misses;
        order.reserve(tasks.size());
        for (int tier = 0; tier < 3; ++tier)
            for (size_t i = 0; i < tasks.size(); ++i) {
                const auto & e = cache.entries[tasks[i].id];
                if (e.in_use) continue;
                const int t = e.slot >= 0 ? 0 : e.hslot >= 0 ? 1 : 2;
                if (t != tier) continue;
                order.push_back(i);
                if (t == 2) misses.push_back(i);
            }
        const auto top_up = [&] {
            while (next < misses.size() && outstanding < window) {
                const size_t i = misses[next++];
                const int id = tasks[i].id;
                pending[i] = pool.submit(ExpertReaders::Impl::Job([this, id, &pool] { return impl_->read(id, pool.gpu_pack); }));
                ++outstanding;
            }
        };
        if (tokens >= ExpertReaders::stream_tokens && pool.stream && !cpu && ExpertStream::usable(cache))
            return pool.stream->visit(cache, tasks, run, idle_work);
        top_up();
        pool.launch = &launch;
        bool waited = false;
        for (const size_t i : order) {
            top_up();
            if (pending[i].valid()) {
                // Resident uploads are queued. Compute CPU claims while the
                // readers finish, before blocking on the first missing expert.
                if (!waited && before_read_wait) before_read_wait();
                waited = true;
                --outstanding;
                // Give the GPU what is ready before waiting for the SSD.
                if (pending[i].wait_for(std::chrono::seconds(0)) != std::future_status::ready) pool.launch_pending();
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto w = cache.get(tasks[i].id, pending[i], pool, stats);
            stats.get_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            run(tasks[i], w, !launch);
        }
        pool.launch_pending();
        if (cpu) for (size_t i = 0; i < tasks.size(); ++i) {
            auto & e = cache.entries[tasks[i].id];
            if (!e.in_use) continue;
            const auto t0 = std::chrono::steady_clock::now();
            pending[i].get();
            stats.cpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            e.in_use = false;
            const size_t off = (size_t) output_rows[tasks[i].start] * latent;
            cache.queue.memcpy(device_output + off, host_output + off, latent * sizeof(float));
        }
    } catch (...) {
        if (pool.stream) pool.stream->reset();
        for (auto & f : pending) if (f.valid()) f.wait();
        for (auto & e : cache.entries) e.in_use = false;
        throw;
    }
}

void ExpertCache::release_cpu(std::span<const int> experts) {
    for (const int id : experts) impl_->entries.at(id).in_use = false;
}

size_t ExpertCache::device_bytes() const {
    size_t bytes = 0;
    for (const auto & pool : impl_->pools) bytes += pool.owners.size() * pool.slot_bytes;
    return bytes;
}

int ExpertCache::tier(int expert) const {
    const auto & e = impl_->entries.at(expert);
    return e.slot >= 0 ? 0 : e.hslot >= 0 ? 1 : 2;
}

int ExpertCache::gpu_slots() const {
    int slots = 1 << 30;
    for (const auto & pool : impl_->pools)
        if (!pool.owners.empty()) slots = std::min(slots, (int) pool.owners.size());
    return slots == 1 << 30 ? 0 : slots;
}

size_t ExpertCache::host_slots() const { return impl_->hosts[0].owners.size() + impl_->hosts[1].owners.size(); }

size_t ExpertCache::host_bytes() const {
    size_t bytes = 0;
    for (const auto & pool : impl_->hosts) bytes += pool.owners.size() * pool.slot_bytes;
    return bytes;
}

void ExpertCache::prefetch(std::span<const int32_t> experts) {
    int remaining = 2;  // Avoid flooding the SSD with guesses while the current layer is still reading.
    for (int expert : experts) {
        auto & e = impl_->entries.at(expert);
        if (e.slot >= 0 || e.hslot >= 0 || (impl_->cold_up.tensor && !e.hot)) continue;
        e.prefetched = true;
        for (ExpertTensor w : {impl_->up, impl_->down}) {
            const size_t bytes = matrix_bytes(*w.tensor, w.tensor->type);
            w.file->prefetch(w.tensor->data + bytes * (size_t) (expert - w.first), bytes);
        }
        if (--remaining == 0) break;
    }
}

}  // namespace ink::mistral5
