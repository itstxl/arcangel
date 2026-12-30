#include <chrono>
#include "mistral5_experts.h"
#include "mistral5_cpu.h"
#include "device.h"

#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#include <optional>
#include <thread>
#include <numeric>
#include <stdexcept>
#include <string>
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

    std::future<PackedExpert> submit(Job job, bool urgent = false) {
        auto result = job.get_future();
        if (workers.empty()) {
            job();
            return result;
        }
        {
            std::lock_guard lock(mutex);
            if (urgent) jobs.push_front(std::move(job));
            else jobs.push_back(std::move(job));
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

struct ExpertStore::Impl {
    using Cache = ExpertCache::Impl;
    using Key = int;  // layer * experts + expert; -1: free
    static constexpr size_t chunk_bytes = size_t{1} << 30;
    // Tokens; tokens of profile the preload counts as seen; how much better a RAM expert must score to enter VRAM.
    static constexpr double half_life = 200, seed = 10, margin = 1.3;
    // What a one-frame expert saves against a one-unit one: SSD time (RAM), CPU time (VRAM; 2-bit decoding is slower).
    static constexpr double weight[2] = {1.7, 0.67};
    // Microseconds an expert takes on the CPU and over the bus (B580 at PCIe 4.0 x8, 6 Zen 3 cores), to split a visit.
    static constexpr double cpu_big = 70, cpu_small = 95, bus_big = 330, bus_small = 160;
    enum { ram, vram };
    // Scores only grow (a route at token t adds 2^(t / half_life)), so their order holds without decaying them.
    struct Tier {
        std::vector<uint8_t *> chunks;
        size_t per_chunk = 0;
        std::vector<std::array<Key, 2>> frames;       // one expert in both units, or an expert (or none) in each
        std::set<std::pair<double, int>> whole, split, units;  // by score: one-expert frames, two-unit frames, their units
    };
    struct Swap { sycl::event done; std::array<Key, 4> keys; int frame; };  // frame: in RAM
    sycl::queue & queue;
    size_t unit;
    std::array<Tier, 2> tiers;
    std::vector<char> loan;  // VRAM frames under the reserved buffers
    bool lent = false;
    std::vector<Cache *> layers;
    int experts = 0;
    std::vector<double> score;
    std::vector<int8_t> where;  // -1: SSD
    std::vector<int> place;     // unit index in its tier
    std::vector<char> pinned;
    std::vector<double> clock;  // tokens a layer has seen
    std::deque<Swap> swaps;
    std::map<Key, std::shared_future<void>> loading;  // in RAM once read; pinned until then
    // Read, but still in the file's row layout: usable like that by the visit that waits for it, turned to columns after
    // it. Such an expert stays in `loading`, so nothing copies it to the GPU meanwhile.
    std::vector<char> raw;
    std::vector<Key> guesses;  // reads ahead of their layer: pinned until its visit, or the next read would take their place
    std::shared_future<void> turn(Key k);
    ExpertReaders::Impl * readers = nullptr;
    uint8_t * lanes = nullptr;                        // VRAM for a visit's uploads
    static constexpr int lane_units = 8;
    uint8_t * scratch = nullptr;  // a VRAM frame the swaps go through
    // Copies of RAM experts the next MoE layer will probably route to, on their way while this layer runs. Two banks:
    // a layer's kernels are done with theirs when the layer after next gets its own.
    struct Early { Key key; uint8_t * data; sycl::event done; };
    std::vector<Early> early;
    int early_bank = 0;
    const int early_units;
    // The first MoE layers' experts follow from the token more than from the context: they are sent when it is known.
    const int seen_layers, seen_units = 28;
    std::vector<int> seen_used = std::vector<int>(seen_layers);
    static constexpr int early_most = 2;  // a token

    Impl(sycl::queue & q, size_t unit_bytes, size_t device_bytes, size_t host_bytes, int foreseen)
        : queue(q), unit(unit_bytes), early_units(foreseen < 0 ? 0 : 16), seen_layers(std::max(foreseen, 0)) {
        device_bytes -= std::min(device_bytes / 2, (size_t) spare_units() * unit);
        for (const int t : {ram, vram}) {
            auto & tier = tiers[t];
            const size_t frame = 2 * unit, n = (t == vram ? device_bytes : host_bytes) / frame;
            tier.per_chunk = chunk_bytes / frame;
            for (size_t left = n; left; left -= std::min(left, tier.per_chunk)) {
                const size_t bytes = std::min(left, tier.per_chunk) * frame;
                auto * data = t == vram ? sycl::malloc_device<uint8_t>(bytes, queue) : host_alloc_large(queue, bytes);
                if (!data) {
                    release();
                    throw std::runtime_error(t == ram ? "mistral5: cannot pin the expert RAM cache (lower ARCANGEL_MISTRAL5_RAM_MB)"
                                                      : "mistral5: cannot allocate the expert cache");
                }
                tier.chunks.push_back(data);
            }
            tier.frames.assign(n, {-1, -1});
        }
        scratch = sycl::malloc_device<uint8_t>(spare_units() * unit, queue);
        if (scratch) lanes = scratch + 2 * unit;
        if (!scratch) {
            release();
            throw std::runtime_error("mistral5: cannot allocate the expert cache");
        }
    }
    int spare_units() const { return 2 + lane_units + 2 * early_units + seen_layers * seen_units; }
    ~Impl() { release(); }
    void release() {
        std::ranges::fill(raw, 0);  // the readers may be gone
        settle();
        queue.wait();
        for (const int t : {ram, vram}) {
            for (auto * c : tiers[t].chunks) {
                if (t == ram) host_free_large(queue, c);
                else sycl::free(c, queue);
            }
            tiers[t].chunks.clear();
        }
        if (scratch) sycl::free(scratch, queue);
        scratch = nullptr;
    }

    uint8_t * at(int t, int u) const {
        const auto & tier = tiers[t];
        return tier.chunks[u / 2 / tier.per_chunk] + ((size_t) (u / 2) % tier.per_chunk * 2 + u % 2) * unit;
    }
    size_t bytes(Key k) const;
    bool big(Key k) const { return bytes(k) > unit; }
    double value(int t, Key k) const { return k < 0 ? 0.0 : score[k] * (big(k) ? weight[t] : 1.0); }
    static bool one(const std::array<Key, 2> & f) { return f[0] >= 0 && f[0] == f[1]; }

    // The sets mirror the frames: unlink before touching a frame or a score in it, link after.
    void link(int t, int f, bool add) {
        if (t == vram && lent && loan[f]) return;  // not a place for experts now
        auto & tier = tiers[t];
        const auto & x = tier.frames[f];
        auto put = [&](auto & set, std::pair<double, int> v) { add ? (void) set.insert(v) : (void) set.erase(v); };
        if (one(x)) return put(tier.whole, {value(t, x[0]), f});
        put(tier.split, {value(t, x[0]) + value(t, x[1]), f});
        for (int h = 0; h < 2; ++h) put(tier.units, {value(t, x[h]), 2 * f + h});
    }
    void set(int t, int u, Key k) {  // the frame must be unlinked
        auto & x = tiers[t].frames[u / 2];
        if (k >= 0 && big(k)) x = {k, k};
        else x[u % 2] = k;
        if (k >= 0) where[k] = (int8_t) t, place[k] = u;
    }

    // The cheapest place for an expert: a unit index (a frame's first unit when it has to be emptied) and its score.
    struct Victim { double score = 1e300; int unit = -1; bool frame = false; };
    Victim victim(int t, bool whole_frame) const {
        const auto & tier = tiers[t];
        Victim v;
        const auto held = [&](Key k) { return k >= 0 && pinned[k]; };
        const auto swapping = [&](int f) {
            return t == ram && std::any_of(swaps.begin(), swaps.end(), [&](const Swap & s) { return s.frame == f; });
        };
        const auto first = [&](const auto & set, auto && usable, auto && take) {
            for (const auto & [s, i] : set) if (usable(i)) return take(s, i);
        };
        const auto free_frame = [&](int f) { return !held(tier.frames[f][0]) && !held(tier.frames[f][1]) && !swapping(f); };
        const double share = whole_frame ? 1.0 : 0.5;
        first(tier.whole, free_frame, [&](double s, int f) { v = {s * share, 2 * f, true}; });
        if (whole_frame) first(tier.split, free_frame, [&](double s, int f) { if (s < v.score) v = {s, 2 * f, true}; });
        else first(tier.units, [&](int u) { return !held(tier.frames[u / 2][u % 2]) && !swapping(u / 2); },
                   [&](double s, int u) { if (s <= v.score) v = {s, u, false}; });
        return v;
    }

    // Swaps still running: their experts' memory is not readable yet, on either side.
    void retire() {
        while (!swaps.empty() && swaps.front().done.get_info<sycl::info::event::command_execution_status>() ==
                                     sycl::info::event_command_status::complete) swaps.pop_front();
        for (auto it = loading.begin(); it != loading.end();) {
            const Key k = it->first;
            if (it->second.wait_for(std::chrono::seconds(0)) != std::future_status::ready || (raw[k] && pinned[k] > 1)) ++it;
            else if (raw[k]) it->second = turn(k), ++it;
            else --pinned[it->first], it = loading.erase(it);
        }
    }
    void settle() {
        for (const Key k : guesses) --pinned[k];
        guesses.clear();
        for (auto & s : swaps) s.done.wait_and_throw();
        swaps.clear();
        for (auto & [k, f] : loading) {
            f.wait();
            if (raw[k]) turn(k).wait();
            --pinned[k];
        }
        loading.clear();
    }

    // Empty a place in RAM for k and mark it there; the caller fills it.
    uint8_t * claim(Key k) {
        const auto v = victim(ram, big(k));
        if (v.unit < 0) throw std::runtime_error("mistral5: expert RAM cache too small (raise ARCANGEL_MISTRAL5_RAM_MB)");
        link(ram, v.unit / 2, false);
        auto & x = tiers[ram].frames[v.unit / 2];
        for (int h = 0; h < 2; ++h)
            if ((v.frame || h == v.unit % 2) && x[h] >= 0) {
                where[x[h]] = -1;
                x[h] = -1;
            }
        if (v.frame) x = {-1, -1};
        set(ram, v.unit, k);
        link(ram, v.unit / 2, true);
        return at(ram, v.unit);
    }

    // Start reading an expert into RAM.
    void load(ExpertReaders::Impl & readers, Key k, bool urgent = false);

    // Trade a RAM frame (or unit) with a VRAM one, through the scratch frame, on the in-order copy queue.
    void trade(sycl::queue & copy, int from, int to, bool whole_frame) {
        const size_t n = whole_frame ? 2 * unit : unit;
        auto * r = at(ram, from), * v = at(vram, to);
        copy.memcpy(scratch, v, n);
        copy.memcpy(v, r, n);
        const auto done = copy.memcpy(r, scratch, n);
        link(ram, from / 2, false);
        link(vram, to / 2, false);
        auto & a = tiers[ram].frames[from / 2], & b = tiers[vram].frames[to / 2];
        Swap s{done, {-1, -1, -1, -1}, from / 2};
        if (whole_frame) {
            std::swap(a, b);
            s.keys = {a[0], a[1], b[0], b[1]};
            for (int h = 1; h >= 0; --h) {
                if (a[h] >= 0) where[a[h]] = ram, place[a[h]] = from + h;
                if (b[h] >= 0) where[b[h]] = vram, place[b[h]] = to + h;
            }
        } else {
            std::swap(a[from % 2], b[to % 2]);
            s.keys = {a[from % 2], b[to % 2], -1, -1};
            if (s.keys[0] >= 0) where[s.keys[0]] = ram, place[s.keys[0]] = from;
            if (s.keys[1] >= 0) where[s.keys[1]] = vram, place[s.keys[1]] = to;
        }
        link(ram, from / 2, true);
        link(vram, to / 2, true);
        swaps.push_back(std::move(s));
    }

    // Move k to VRAM if it (or its frame) earns the place of what is there by a margin.
    bool promote(sycl::queue & copy, Key k) {
        if (where[k] != ram || tiers[vram].frames.empty() || loading.count(k)) return false;
        // The visit's own GPU experts have not run yet.
        const auto held = [&](Key x) { return x >= 0 && (pinned[x] || busy(x)); };
        const int u = place[k];
        if (!big(k)) {
            const auto & units = tiers[vram].units;
            for (const auto & [s, at] : units) {
                if (held(tiers[vram].frames[at / 2][at % 2])) continue;
                if (score[k] <= s * margin) break;
                trade(copy, u, at, false);
                return true;
            }
        }
        const auto & mine = tiers[ram].frames[u / 2];
        const double worth = one(mine) ? value(vram, mine[0]) : value(vram, mine[0]) + value(vram, mine[1]);
        if (!one(mine)) for (const Key x : mine) if (busy(x) || loading.count(x)) return false;
        for (const auto * set : {&tiers[vram].whole, &tiers[vram].split})
            for (const auto & [s, f] : *set) {
                const auto & x = tiers[vram].frames[f];
                if (held(x[0]) || held(x[1])) continue;
                if (worth <= s * margin) break;
                if (one(mine) == one(x) && !one(x)) break;  // two pairs: their units trade alone
                trade(copy, u / 2 * 2, 2 * f, true);
                return true;
            }
        return false;
    }
    bool busy(Key k) const {
        if (k < 0) return false;
        for (const auto & s : swaps) if (std::find(s.keys.begin(), s.keys.end(), k) != s.keys.end()) return true;
        return false;
    }

    // Count a visit's routes: each of the layer's next `tokens` tokens adds its weight.
    void count(int layer, std::span<const ExpertTask> tasks, int tokens) {
        const double rate = std::log(2.0) / half_life, now = clock[layer];
        const double each = tokens == 1 ? std::exp(rate * now) : std::exp(rate * now) * std::expm1(rate * tokens) / (rate * tokens);
        for (const auto & t : tasks) {
            const Key k = layer * experts + t.id;
            if (where[k] >= 0) link(where[k], place[k] / 2, false);
            score[k] += each * t.count;
            if (where[k] >= 0) link(where[k], place[k] / 2, true);
        }
        if ((clock[layer] += tokens) * rate > 500) rebase();
    }
    void rebase() {  // long before the scores overflow
        const double rate = std::log(2.0) / half_life, by = *std::min_element(clock.begin(), clock.end());
        for (auto & s : score) s *= std::exp(-rate * by);
        for (auto & c : clock) c -= by;
        for (const int t : {ram, vram}) {
            auto & tier = tiers[t];
            tier.whole.clear(), tier.split.clear(), tier.units.clear();
            for (int f = 0; f < (int) tier.frames.size(); ++f) link(t, f, true);
        }
    }
};

struct ExpertCache::Impl {
    ExpertStore::Impl * store = nullptr;  // with one, slot and pools stay empty
    int layer_index = 0;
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

    // A layer of a shared store.
    Impl(sycl::queue & q, ExpertTensor u, ExpertTensor d, std::span<const uint64_t> profile, int hot, ExpertTensor cu,
         ExpertTensor cd, int routes, ExpertStore::Impl & s)
        : store(&s), queue(q), up(u), down(d), cold_up(cu), cold_down(cd), mixed(cu.tensor),
          entries((size_t) (u.tensor->ne[2] + (cu.first ? cu.tensor->ne[2] : 0))) {
        if (profile.size() != entries.size()) throw std::runtime_error("mistral5: invalid expert profile");
        ranked.resize(entries.size());
        std::iota(ranked.begin(), ranked.end(), 0);
        std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return profile[a] > profile[b]; });
        const double total = std::accumulate(profile.begin(), profile.end(), 0.0);
        for (const auto n : profile) share.push_back(total ? (float) std::min(1.0, n / total * routes) : 0.0f);
        const int native = cu.first ? cu.first : cu.tensor ? hot : (int) entries.size();
        for (int i = 0; i < native; ++i) entries[cu.first ? i : ranked[i]].hot = true;
        layer_index = (int) s.layers.size();
        s.layers.push_back(this);
        s.experts = (int) entries.size();
        for (const float p : share) {
            s.score.push_back(s.seed * p);
            s.where.push_back(-1);
            s.place.push_back(-1);
            s.pinned.push_back(0);
            s.raw.push_back(0);
        }
        s.clock.push_back(0);
    }

    ~Impl() { release(); }

    size_t bytes(int expert) const {
        return matrix_bytes(*up.tensor, format(*up.tensor, expert)) + matrix_bytes(*down.tensor, format(*down.tensor, expert));
    }
    // Where an expert is, whoever owns the memory.
    int key(int expert) const { return layer_index * store->experts + expert; }
    bool on_gpu(int expert) const { return store ? store->where[key(expert)] == ExpertStore::Impl::vram : entries[expert].slot >= 0; }
    bool in_ram(int expert) const { return store ? store->where[key(expert)] == ExpertStore::Impl::ram : entries[expert].hslot >= 0; }
    ExpertWeights gpu_weights(int expert) const {
        return store ? weights_at(expert, store->at(ExpertStore::Impl::vram, store->place[key(expert)]))
                     : weights(expert, pools[entries[expert].hot ? 0 : 1], entries[expert].slot);
    }
    const uint8_t * ram_data(int expert) {
        return store ? store->at(ExpertStore::Impl::ram, store->place[key(expert)]) : host_data(entries[expert]);
    }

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

    // A shared store keeps down matrices by columns: a hidden vector is mostly zeros.
    uint32_t stored_down(uint32_t type) const {
        return store && down.tensor->ne[0] % 4096 == 0 && down.tensor->ne[1] % 256 == 0 ? columns_of(type) : type;
    }

    ExpertWeights weights_at(int expert, const uint8_t * base) const {
        const uint32_t up_type = format(*up.tensor, expert), down_type = format(*down.tensor, expert);
        return {base, base + matrix_bytes(*up.tensor, up_type), up_type, stored_down(down_type)};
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

    // An expert already stored at its final precision, into a pinned upload slot.
    void read_into(int expert, uint8_t * dest, bool as_stored = true) const {
        const bool cold = cold_up.tensor && !entries[expert].hot;
        const auto & u = cold ? cold_up : up, & d = cold ? cold_down : down;
        const size_t ub = matrix_bytes(*u.tensor, u.tensor->type), db = matrix_bytes(*d.tensor, d.tensor->type);
        const bool turn = as_stored && stored_down(d.tensor->type) != d.tensor->type;
        thread_local std::vector<uint8_t> rows;
        if (turn) rows.resize(db);
        const std::array requests{
            GgufFile::Read{u.file, u.tensor->data + (size_t) (expert - (cold ? u.first : 0)) * ub, dest, ub, false},
            GgufFile::Read{d.file, d.tensor->data + (size_t) (expert - (cold ? d.first : 0)) * db, turn ? rows.data() : dest + ub, db, false},
        };
        GgufFile::read(requests);
        if (turn) to_columns(d.tensor->type, rows.data(), dest + ub, (int) d.tensor->ne[0], (int) d.tensor->ne[1]);
    }

    bool turns(int expert) const {
        const uint32_t type = (cold_up.tensor && !entries[expert].hot ? cold_down : down).tensor->type;
        return stored_down(type) != type;
    }
    // Turn the down matrix of an expert read as in the file.
    void turn(int expert, uint8_t * at) const {
        const auto & t = *(cold_up.tensor && !entries[expert].hot ? cold_down : down).tensor;
        const size_t db = matrix_bytes(t, t.type);
        thread_local std::vector<uint8_t> rows;
        rows.resize(db);
        at += bytes(expert) - db;
        std::memcpy(rows.data(), at, db);
        to_columns(t.type, rows.data(), at, (int) t.ne[0], (int) t.ne[1]);
    }
    ExpertWeights as_read(int expert, const uint8_t * base) const {
        auto w = weights_at(expert, base);
        if (store->raw[key(expert)]) w.down_type = rows_of_columns(w.down_type);
        return w;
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
    static size_t bytes(const Cache & c, int expert) { return c.bytes(expert); }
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
        if (c->store) slot = 2 * c->store->unit;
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
            if (!t.cache->on_gpu(e)) (t.cache->in_ram(e) ? t.ram : t.ssd).push_back(e);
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
                if (!put(target.cache, id, target.cache->ram_data(id), none, guess)) break;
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
            if (cache.on_gpu(tasks[i].id)) {
                e.gpu_at = ++cache.clock;
                resident.push_back(i);
                continue;
            }
            ++to_run;
            const bool in_ram = cache.in_ram(tasks[i].id);
            if (in_ram) e.host_at = ++cache.clock;
            if (!coming(&cache, tasks[i].id)) (in_ram ? ram : ssd).push_back(tasks[i].id);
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
            run(t, cache.gpu_weights(t.id), j + 1 == resident.size());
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
        auto moved = std::chrono::steady_clock::now();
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
            const auto now = std::chrono::steady_clock::now();
            if (progress) moved = now;
            else if (now - moved > std::chrono::seconds(10)) {  // throws if the device was lost
                cache.queue.wait_and_throw();
                moved = now;
            } else std::this_thread::sleep_for(std::chrono::microseconds(20));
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

ExpertCache::ExpertCache(sycl::queue & queue, ExpertTensor up, ExpertTensor down, std::span<const uint64_t> profile,
                         int hot_count, ExpertTensor cold_up, ExpertTensor cold_down, int routes, ExpertStore & store)
    : impl_(std::make_unique<Impl>(queue, up, down, profile, hot_count, cold_up, cold_down, routes, *store.impl_)) {}

ExpertCache::~ExpertCache() = default;

bool ExpertCache::stored() const { return impl_->store; }
uint32_t ExpertCache::stored_down(uint32_t type) const { return impl_->stored_down(type); }

void ExpertStore::Impl::load(ExpertReaders::Impl & readers, Key k, bool urgent) {
    auto * dest = claim(k);
    ++pinned[k];
    this->readers = &readers;
    raw[k] = layers[k / experts]->turns(k % experts);
    auto done = std::make_shared<std::promise<void>>();
    loading.emplace(k, done->get_future().share());
    readers.submit(ExpertReaders::Impl::Job([c = layers[k / experts], id = k % experts, dest, done] {
        try {
            c->read_into(id, dest, false);
            done->set_value();
        } catch (...) {
            done->set_exception(std::current_exception());
        }
        return PackedExpert{};
    }), urgent);
}

std::shared_future<void> ExpertStore::Impl::turn(Key k) {
    raw[k] = 0;
    auto done = std::make_shared<std::promise<void>>();
    readers->submit(ExpertReaders::Impl::Job([c = layers[k / experts], id = k % experts, at = at(ram, place[k]), done] {
        c->turn(id, at);
        done->set_value();
        return PackedExpert{};
    }));
    return done->get_future().share();
}

void ExpertCache::fetch(ExpertReaders & readers, std::span<const int> experts, int most) {
    auto & store = *impl_->store;
    int room = most;
    for (const auto & [k, f] : store.loading) room -= f.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    for (const int e : experts) {
        if (room <= 0) break;
        if (const int k = impl_->key(e); store.where[k] < 0) {
            store.load(*readers.impl_, k), --room;
            ++store.pinned[k];
            store.guesses.push_back(k);
        }
    }
}

void ExpertCache::expect(ExpertReaders & readers, std::span<const int> experts, int tokens) {
    auto & store = *impl_->store;
    store.retire();
    // Only the 8 likeliest a token are worth the SSD's time: wrong ones hold up the reads a layer waits for.
    fetch(readers, experts.first(std::min<size_t>(experts.size(), 8 * tokens)), 4 * tokens);
    store.early_bank ^= 1;
    auto * bank = store.lanes + (store.lane_units + (size_t) store.early_bank * store.early_units) * store.unit;
    auto & copy = readers.impl_->stream->copy;
    int used = 0, left = store.early_most * tokens;
    for (const int e : experts) {
        const int k = impl_->key(e), units = 1 + store.big(k);
        if (!left || used + units > store.early_units) break;
        if (store.where[k] != ExpertStore::Impl::ram || store.loading.count(k) || units > 1) continue;
        if (std::any_of(store.early.begin(), store.early.end(), [&](const auto & x) { return x.key == k; })) continue;
        auto * dest = bank + (size_t) used * store.unit;
        // Behind the swaps on the same queue, so a RAM place one of them fills is ready when this reads it.
        store.early.push_back({k, dest, copy.memcpy(dest, impl_->ram_data(e), impl_->bytes(e))});
        ++store.pinned[k];
        used += units, --left;
    }
}

int ExpertCache::foresee(ExpertReaders & readers, std::span<const int> experts, int most) {
    auto & store = *impl_->store;
    const int layer = impl_->layer_index;
    if (layer >= store.seen_layers || store.lent) return 0;
    store.retire();
    if (std::none_of(store.early.begin(), store.early.end(), [&](const auto & x) { return x.key / store.experts == layer; }))
        store.seen_used[layer] = 0;
    auto * bank = store.lanes + (store.lane_units + 2 * (size_t) store.early_units + (size_t) layer * store.seen_units) * store.unit;
    auto & copy = readers.impl_->stream->copy;
    int sent = 0;
    for (const int e : experts) {
        const int k = impl_->key(e), units = 1 + store.big(k);
        if (sent >= most || store.seen_used[layer] + units > store.seen_units) break;
        if (store.where[k] != ExpertStore::Impl::ram || store.loading.count(k)) continue;
        if (std::any_of(store.early.begin(), store.early.end(), [&](const auto & x) { return x.key == k; })) continue;
        auto * dest = bank + (size_t) store.seen_used[layer] * store.unit;
        store.early.push_back({k, dest, copy.memcpy(dest, impl_->ram_data(e), impl_->bytes(e))});
        ++store.pinned[k];
        store.seen_used[layer] += units, ++sent;
    }
    return sent;
}

ExpertCache::Visit ExpertCache::begin(ExpertReaders & readers, std::span<const ExpertTask> tasks, ExpertStats & stats) {
    auto & cache = *impl_;
    auto & store = *cache.store;
    Visit visit;
    store.retire();
    std::vector<ExpertStore::Impl::Early> early;
    std::erase_if(store.early, [&](auto & x) {
        if (x.key / store.experts != cache.layer_index) return false;
        --store.pinned[x.key];
        early.push_back(x);
        return true;
    });
    int on_way = 0;
    const auto coming = [](const auto & x) {
        return x.done.template get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete;
    };
    {
        // Copies still queued race the CPU: drop the last ones where it would be done sooner.
        std::vector<char> wanted(store.experts);
        int cpu = 0;
        for (const auto & t : tasks) wanted[t.id] = 1, cpu += !cache.on_gpu(t.id);
        for (const auto & x : early) if (wanted[x.key % store.experts]) --cpu;
        for (const auto & x : early) on_way += coming(x);
        while (on_way && (cpu + 1) * store.cpu_small < on_way * store.bus_small) {
            cpu += wanted[early.back().key % store.experts];
            early.pop_back(), --on_way;
        }
    }
    const auto sent = [&](int id) {
        return std::find_if(early.begin(), early.end(), [&](const auto & x) { return x.key == cache.key(id); });
    };
    for (const auto & t : tasks) {
        ++store.pinned[cache.key(t.id)];
        if (sent(t.id) == early.end() && store.busy(cache.key(t.id))) store.settle();
    }
    stats.guessed += early.size();
    for (size_t i = 0; i < tasks.size(); ++i) {
        const int id = tasks[i].id;
        if (const auto x = sent(id); x != early.end()) {
            ++stats.early;
            visit.gpu.push_back({i, cache.weights_at(id, x->data)});
            visit.uploaded = early.back().done;
        } else if (cache.on_gpu(id)) {
            ++stats.gpu_hits;
            visit.gpu.push_back({i, cache.gpu_weights(id)});
        } else if (cache.in_ram(id) && !store.loading.count(cache.key(id))) {
            ++stats.host_hits;
            visit.ram.push_back({i, cache.weights_at(id, cache.ram_data(id))});
        } else {
            const int k = cache.key(id);
            if (!store.loading.count(k)) ++stats.reads, store.load(*readers.impl_, k, true);
            else ++stats.prefetched;
            visit.reads.push_back({i, cache.as_read(id, cache.ram_data(id)), store.loading.at(k)});
        }
    }
    // The bus and the CPU share the RAM experts so that both finish early. 2-bit experts are the CPU's slowest and the
    // bus's fastest. Swaps on the way keep the bus.
    if (visit.ram.size() > 1) {
        const auto big = [&](const auto & r) { return store.big(cache.key(tasks[r.first].id)); };
        std::stable_partition(visit.ram.begin(), visit.ram.end(), big);
        double cpu = 0, bus = on_way * store.bus_small;
        for (const auto & x : store.swaps) bus += 2 * (x.keys[2] < 0 && x.keys[3] < 0 ? store.bus_small : store.bus_big);
        for (const auto & r : visit.ram) cpu += big(r) ? store.cpu_big : store.cpu_small;
        auto & copy = readers.impl_->stream->copy;
        for (int unit = 0; visit.ram.size() > 1;) {
            const auto & r = visit.ram.back();
            const bool b = big(r);
            const double less = b ? store.cpu_big : store.cpu_small, more = b ? store.bus_big : store.bus_small;
            if (std::max(cpu - less, bus + more) >= cpu || unit + 1 + b > store.lane_units) break;
            cpu -= less, bus += more;
            const int id = tasks[r.first].id;
            auto * dest = store.lanes + unit * store.unit;
            visit.uploaded = copy.memcpy(dest, r.second.up, cache.bytes(id));
            ++stats.admitted;
            visit.gpu.push_back({r.first, cache.weights_at(id, dest)});
            visit.ram.pop_back();
            unit += 1 + b;
        }
    }
    return visit;
}

void ExpertCache::end(ExpertReaders & readers, std::span<const ExpertTask> tasks, int tokens, ExpertStats & stats) {
    auto & cache = *impl_;
    auto & store = *cache.store;
    store.count(cache.layer_index, tasks, tokens);
    auto & copy = readers.impl_->stream->copy;
    int moved = 0;
    for (const auto & t : tasks) {
        const int k = cache.key(t.id);
        if (moved < 2 && !store.busy(k) && store.promote(copy, k)) ++moved, ++stats.admitted;
    }
    for (const auto & t : tasks) --store.pinned[cache.key(t.id)];
    std::erase_if(store.guesses, [&](int k) { return k / store.experts == cache.layer_index && (--store.pinned[k], true); });
}

size_t ExpertStore::Impl::bytes(Key k) const { return layers[k / experts]->bytes(k % experts); }

ExpertStore::ExpertStore(sycl::queue & queue, size_t unit, size_t device, size_t host, int foreseen)
    : impl_(std::make_unique<Impl>(queue, unit, device, host, foreseen)) {}
ExpertStore::~ExpertStore() = default;
bool ExpertStore::complete() const { return std::ranges::none_of(impl_->where, [](int8_t t) { return t < 0; }); }
size_t ExpertStore::device_bytes() const { return impl_->tiers[Impl::vram].frames.size() * 2 * impl_->unit; }
size_t ExpertStore::host_bytes() const { return impl_->tiers[Impl::ram].frames.size() * 2 * impl_->unit; }

std::vector<void *> ExpertStore::reserve(std::span<const size_t> sizes) {
    auto & s = *impl_;
    auto & tier = s.tiers[Impl::vram];
    const size_t frame = 2 * s.unit, n = tier.frames.size();
    std::vector<size_t> used(tier.chunks.size());
    std::vector<void *> at(sizes.size());
    std::vector<int> order(sizes.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sizes[a] > sizes[b]; });
    for (const int i : order) {
        size_t c = 0;
        const size_t bytes = (sizes[i] + 4095) / 4096 * 4096;
        while (c < used.size() && used[c] + bytes > std::min(tier.per_chunk, n - c * tier.per_chunk) * frame) ++c;
        if (c == used.size()) return {};
        at[i] = tier.chunks[c] + used[c];
        used[c] += bytes;
    }
    s.loan.assign(n, 0);
    for (size_t f = 0; f < n; ++f) s.loan[f] = f % tier.per_chunk * frame < used[f / tier.per_chunk];
    return at;
}

void ExpertStore::lend(sycl::queue & copy) {
    auto & s = *impl_;
    if (s.lent || s.loan.empty()) return;
    s.settle();
    auto & tier = s.tiers[Impl::vram];
    for (size_t f = 0; f < s.loan.size(); ++f) {
        if (!s.loan[f]) continue;
        s.link(Impl::vram, (int) f, false);
        const auto x = std::exchange(tier.frames[f], {-1, -1});
        for (const auto k : x) if (k >= 0) s.where[k] = -1;
        const double worth = s.value(Impl::ram, x[0]) + (Impl::one(x) ? 0.0 : s.value(Impl::ram, x[1]));
        const auto v = s.victim(Impl::ram, true);
        if (v.unit < 0 || v.score >= worth) continue;
        s.link(Impl::ram, v.unit / 2, false);
        auto & y = s.tiers[Impl::ram].frames[v.unit / 2];
        for (const auto k : y) if (k >= 0) s.where[k] = -1;
        y = x;
        for (int h = 1; h >= 0; --h) if (y[h] >= 0) s.where[y[h]] = Impl::ram, s.place[y[h]] = v.unit + h;
        s.link(Impl::ram, v.unit / 2, true);
        copy.memcpy(s.at(Impl::ram, v.unit), s.at(Impl::vram, 2 * (int) f), 2 * s.unit);
    }
    copy.wait_and_throw();
    s.lent = true;
}

void ExpertStore::take_back() {
    auto & s = *impl_;
    if (!std::exchange(s.lent, false)) return;
    for (size_t f = 0; f < s.loan.size(); ++f) if (s.loan[f]) s.link(Impl::vram, (int) f, true);
}

size_t ExpertStore::preload(ExpertReaders & readers) {
    auto & s = *impl_;
    std::vector<int> order(s.score.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return s.score[a] * (s.big(a) ? 1 : 2) > s.score[b] * (s.big(b) ? 1 : 2);
    });
    size_t loaded = 0;
    struct Load { std::future<PackedExpert> ready; const uint8_t * staged; uint8_t * dest; size_t bytes; };
    std::deque<Load> inflight;
    const size_t window = std::max<size_t>(readers.impl_->workers.size() * 2, 1);
    std::vector<uint8_t> staging(window * 2 * s.unit);
    size_t turn = 0;
    const auto finish = [&] {
        auto l = std::move(inflight.front());
        inflight.pop_front();
        l.ready.get();
        if (l.staged) s.queue.memcpy(l.dest, l.staged, l.bytes).wait_and_throw();
    };
    std::array<int, 2> next{}, half{-1, -1};
    try {
        for (const int k : order) {
            const bool big = s.big(k);
            for (const int t : {Impl::vram, Impl::ram}) {
                int unit;
                if (!big && half[t] >= 0) unit = std::exchange(half[t], -1);
                else if (next[t] < (int) s.tiers[t].frames.size()) {
                    unit = 2 * next[t]++;
                    if (!big) half[t] = unit + 1;
                } else continue;
                s.set(t, unit, k);
                if (inflight.size() == window) finish();
                auto * dest = s.at(t, unit);
                auto * to = t == Impl::vram ? staging.data() + turn++ % window * 2 * s.unit : dest;
                inflight.push_back({readers.impl_->submit(ExpertReaders::Impl::Job([c = s.layers[k / s.experts], id = k % s.experts, to] {
                                        c->read_into(id, to);
                                        return PackedExpert{};
                                    })), t == Impl::vram ? to : nullptr, dest, s.bytes(k)});
                if (t == Impl::ram) loaded += s.bytes(k);
                break;
            }
        }
        while (!inflight.empty()) finish();
    } catch (...) {
        for (auto & l : inflight) if (l.ready.valid()) l.ready.wait();
        throw;
    }
    for (const int t : {Impl::ram, Impl::vram})
        for (int f = 0; f < (int) s.tiers[t].frames.size(); ++f) s.link(t, f, true);
    return loaded;
}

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
    if (cache.store) {  // a prompt: placements stay, but its routes count for the decode that follows
        auto & store = *cache.store;
        if (!pool.stream || host_input) throw std::runtime_error("mistral5: the shared expert store needs expert streaming");
        store.settle();
        for (const auto & t : tasks) ++(cache.on_gpu(t.id) ? stats.gpu_hits : cache.in_ram(t.id) ? stats.host_hits : stats.reads);
        store.count(cache.layer_index, tasks, tokens);
        try {
            pool.stream->visit(cache, tasks, run, idle_work);
        } catch (...) {
            pool.stream->reset();
            throw;
        }
        return;
    }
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
    if (impl_->store) return impl_->on_gpu(expert) ? 0 : impl_->in_ram(expert) ? 1 : 2;
    const auto & e = impl_->entries.at(expert);
    return e.slot >= 0 ? 0 : e.hslot >= 0 ? 1 : 2;
}

int ExpertCache::gpu_slots() const {
    if (impl_->store) return 1 << 30;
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
    if (impl_->store) return;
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
