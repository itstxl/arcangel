#pragma once

#include "gguf_file.h"

#include <sycl/sycl.hpp>

#include <chrono>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <functional>
#include <future>
#include <span>
#include <vector>

namespace ink::mistral5 {

struct ExpertTensor {
    const GgufFile * file = nullptr;
    const GgufTensor * tensor = nullptr;
    int first = 0;  // the expert id of the tensor's first expert (a single-file hybrid's cold tensor: the hot count)
};

// Device pointers (an expert on the GPU) or pinned host pointers (read by the GPU over PCIe, zero-copy).
struct ExpertWeights {
    const uint8_t * up;
    const uint8_t * down;
    uint32_t up_type;
    uint32_t down_type;
};

struct ExpertTask {
    int id, start, count;
};

struct ExpertStats {
    uint64_t gpu_hits = 0, host_hits = 0, reads = 0, cpu = 0, zero_copy = 0, admitted = 0, skipped = 0, prefetched = 0;
    uint64_t guessed = 0, early = 0;  // experts copied to the GPU ahead of their layer, and those it used
    // Streamed prompt visits: their wall time, the time in them without a queued kernel / upload / read, and bytes moved.
    double stream_ms = 0, gpu_idle_ms = 0, copy_idle_ms = 0, read_idle_ms = 0;
    uint64_t read_bytes = 0, upload_bytes = 0;
    double get_ms = 0, cpu_wait_ms = 0, read_wait_ms = 0, sync_ms = 0;
    uint64_t syncs = 0, demoted = 0;  // host time fetching weights (SSD waits, copies, uploads) and waiting for CPU experts
};

struct ExpertPolicy {
    bool zero_copy = false;  // run experts that are not hot from pinned RAM instead of uploading them (measured slower)
    unsigned admit_hits = 3;
    unsigned release_hits = 0;  // > 0: a GPU expert this hot frees its RAM slot (copied back if evicted)  // decayed routing count above which an expert is uploaded to the GPU cache
    bool cpu_mxfp4 = true;  // hybrid only
};

struct ExpertStream;

// Shared by all layers of one engine. Only the inference thread touches cache ownership.
class ExpertReaders {
public:
    static constexpr int stream_tokens = 32;  // prompts from here on stream their experts
    ExpertReaders(int threads, bool gpu_pack, ExpertPolicy policy = {});
    ~ExpertReaders();
    // The caller waited for the whole queue: every host slot the GPU read so far may be reused.
    void drained();
    // Shared staging buffers for pipelined native expert uploads during long prompts.
    void stream_buffers(sycl::queue * copy, uint8_t * device, size_t bytes, uint8_t * host, size_t host_bytes, size_t banks);
    // A long prompt's coming visits in order, so weights can load layers ahead (pump: whenever the host would wait).
    void expect(class ExpertCache & cache, int tokens, ExpertStats & stats);
    bool pump();
    void stream_reset();
    // Uploads on a second queue (nullptr: the cache's queue). The caller orders the kernels that read them after it.
    void copy_queue(sycl::queue * queue);
    // Diagnostics: collect the upload events (nullptr: off).
    void trace_uploads(std::vector<sycl::event> * events);
    std::chrono::steady_clock::time_point first_upload() const;
private:
    friend class ExpertCache;
    friend class ExpertStore;
    friend struct ExpertStream;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Each layer owns a fixed share of the GPU and host budgets. Expert precision is selected at load time; moving a
// weight between tiers leaves its precision unchanged. A profiled IQ2 preload uses disjoint GPU and pinned RAM
// slots. Streaming a prompt through temporary banks leaves those placements intact.
class ExpertCache {
public:
    // A layer of a shared store: no slots of its own.
    ExpertCache(sycl::queue & queue, ExpertTensor up, ExpertTensor down, std::span<const uint64_t> profile, int hot_count,
                ExpertTensor cold_up, ExpertTensor cold_down, int routes, class ExpertStore & store);
    bool stored() const;
    uint32_t stored_down(uint32_t type) const;  // the format down matrices of a GGUF type are kept in
    ExpertCache(sycl::queue & queue, ExpertTensor up, ExpertTensor down, size_t device_bytes, size_t host_bytes,
                std::span<const uint64_t> profile, int hot_count, bool mixed, ExpertTensor cold_up = {},
                ExpertTensor cold_down = {}, size_t native_host_bytes = SIZE_MAX, int routes = 1);
    ~ExpertCache();

    // Tasks are distinct and visited by residency tier. When the final argument to run is true,
    // enqueue all outstanding kernels before returning so the weights can be reused.
    void visit(ExpertReaders & readers, std::span<const ExpertTask> tasks, int tokens, bool protect,
               const float * host_input, const int32_t * input_rows, const int32_t * output_rows,
               float * host_output, float * device_output, ExpertStats & stats,
               const std::function<void(const ExpertTask &, ExpertWeights, bool)> & run,
               int cpu_max = 0, std::vector<std::pair<size_t, ExpertWeights>> * cpu_claims = nullptr,
               const std::function<void()> & before_read_wait = {}, const std::function<bool()> & idle_work = {},
               const std::function<void()> & launch = {});
    // idle_work: a prompt chunk's streamed visit calls it whenever the GPU would wait for weights. It submits a step
    // of work that does not depend on the experts, or returns false when none is left.
    // launch: submits every expert handed to run so far. With it, a visit that is not streamed lets run hold experts
    // back to launch them together (its last argument is then false), and calls launch before their weights change.
    // With cpu_max > 0, visit hands up to cpu_max RAM-resident (not GPU) tasks to the caller instead of running them:
    // (task index, pinned host weights), the coldest first. They stay pinned in RAM until release_cpu.
    void release_cpu(std::span<const int> experts);

    // Decode on a shared store. begin sorts the tasks by where their weights are and starts the SSD reads; the caller
    // runs `gpu` on the GPU and the others on the CPU, a read once its future is ready. After the last CPU job, end
    // counts the routes and swaps experts between VRAM and RAM behind the caller's back.
    struct Visit {
        struct Read { size_t task; ExpertWeights weights; std::shared_future<void> ready; };
        std::vector<std::pair<size_t, ExpertWeights>> gpu, ram;
        std::vector<Read> reads;
        std::optional<sycl::event> uploaded;  // `gpu` weights that are still on their way
    };
    // Start reading experts a later visit probably routes to.
    void expect(ExpertReaders & readers, std::span<const int> experts, int tokens);
    // Start reading those on the SSD, as long as fewer than `most` reads are on their way.
    void fetch(ExpertReaders & readers, std::span<const int> experts, int most);
    // Copy these RAM experts of one of the first layers to VRAM for its next visit; returns how many are on their way.
    int foresee(ExpertReaders & readers, std::span<const int> experts, int most);
    Visit begin(ExpertReaders & readers, std::span<const ExpertTask> tasks, ExpertStats & stats);
    void end(ExpertReaders & readers, std::span<const ExpertTask> tasks, int tokens, ExpertStats & stats);
    void prefetch(std::span<const int32_t> experts);
    // GPU slots of the smallest pool: a visit with at most this many experts keeps them all resident until it returns.
    int gpu_slots() const;
    // Where expert e is now: 0 GPU, 1 pinned RAM, 2 neither (an SSD read).
    int tier(int expert) const;
    // Fill GPU (profiled IQ2 and hybrids) and RAM from SSD, most routed first. Returns pinned RAM bytes.
    size_t preload(ExpertReaders & readers);
    size_t device_bytes() const;
    size_t host_bytes() const;
    size_t host_slots() const;  // experts the RAM tier can hold

private:
    friend class ExpertReaders;
    friend class ExpertStore;
    friend struct ExpertStream;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One cache of experts for every layer, in two tiers (VRAM and pinned RAM) that never hold the same expert twice.
// Memory comes in frames of two units: a hybrid's MXFP4 expert fills a frame, a 2-bit one a unit where it fits.
// Experts are scored by their routes, halved every few hundred tokens; the lowest score a byte leaves first.
class ExpertStore {
public:
    ExpertStore(sycl::queue & queue, size_t unit, size_t device_bytes, size_t host_bytes, int foreseen = 0);
    ~ExpertStore();
    // After every layer was added: place experts by their profiles, most routed in VRAM. Returns the bytes in RAM.
    size_t preload(ExpertReaders & readers);
    // Plan buffers of these sizes inside the VRAM tier (once, before preload); empty: they do not fit. They may be used
    // between lend, which moves the experts there to RAM in place of its least routed ones, and take_back.
    std::vector<void *> reserve(std::span<const size_t> sizes);
    void lend(sycl::queue & copy);
    void take_back();
    bool complete() const;  // no expert is on the SSD alone
    size_t device_bytes() const;
    size_t host_bytes() const;

private:
    friend class ExpertCache;
    friend struct ExpertStream;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void quantize_mxfp4_q2(const uint8_t * source, uint8_t * target, size_t elements);

}
