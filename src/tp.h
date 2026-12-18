// Tensor parallel across two cards (experimental, docs/tensor_parallel.md): the link between the shards' engines.
//
// Every layer visit has two exchanges, after wo and after the expert downs: each shard holds a partial sum of n
// floats (per token), and afterwards both hold p0 + p1, added in shard order so the replicated state stays
// bit-identical on both cards (both must then pick the same experts).
//
// An exchange: each shard copies its partial to where the other reads it (the other card's memory with
// peer-to-peer access, else pinned host memory), then adds the other's. No event of one card is ever waited on by
// the other card's queue: a shard's host thread waits for its OWN copy (put), publishes it, and launches its next
// work once the other shard has published too (take). (A GPU waiting on the other card's event page-faulted on two
// Arc Pro B70s without peer-to-peer.) The decode command graph is recorded in segments that end at the exchanges,
// one graph launch per segment.
// (A kernel spinning on a flag in host memory was tried first: on this driver its loads of host memory never
// saw the other side's writes reliably. tests/test_link.cpp has the measurements.)
#pragma once

#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace ink {

struct TpLink {
    static constexpr int N = 2;  // shards
    size_t max_floats = 0;       // the biggest exchange (a prompt chunk: prompt_chunk x D)

    // per shard s and ping-pong half: where s copies its partial, and where it reads the other's
    bool p2p = false;
    float * wr[N][2] = {};
    const float * rd[N][2] = {};

    // shard s has published its n-th exchange copy. A shard runs at most one exchange ahead of the other.
    std::atomic<uint64_t> published[N] = {0, 0};
    std::atomic<bool> abort{false};  // a shard failed: stop waiting

    // INK_TP_TIME=1: where each shard's host thread waits (TpEngine prints it); INK_TP_SPIN=1: put polls its event
    // instead of a blocking wait (lower wake-up latency, one busy core a shard)
    const bool timing = std::getenv("INK_TP_TIME") != nullptr;
    const bool spin = std::getenv("INK_TP_SPIN") && std::string(std::getenv("INK_TP_SPIN")) != "0";
    double own_ms[N] = {}, peer_ms[N] = {};  // waiting for this shard's own GPU / for the other shard
    uint64_t n_take[N] = {};

    // shard s's n-th copy (event e, on s's own queue): wait for it on the host, then publish it
    void put(int s, uint64_t n, const sycl::event & e) {
        const auto t0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (spin) {
            using st = sycl::info::event_command_status;
            for (int k = 0; k < 200000 && e.get_info<sycl::info::event::command_execution_status>() != st::complete; ++k)
                __builtin_ia32_pause();
        }
        sycl::event(e).wait();
        if (timing) own_ms[s] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        published[s].store(n + 1, std::memory_order_release);
        published[s].notify_all();
    }
    // wait until shard s has published its n-th copy
    void take(int s, uint64_t n) {
        const auto t0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (uint64_t k = 0;; ++k) {
            const uint64_t v = published[s].load(std::memory_order_acquire);
            if (v > n) break;
            if (abort.load(std::memory_order_relaxed)) throw std::runtime_error("tensor parallel: the other shard failed");
            // sleep only while the value is still the one just checked: a fresh load here could already be n + 1,
            // published (and notified) in between, and the wait would then sleep until the next publish, which after
            // an operation's last exchange never comes (a hang with both shards asleep)
            if (k > 4096) published[s].wait(v, std::memory_order_acquire);
            else __builtin_ia32_pause();
        }
        if (abort.load(std::memory_order_relaxed)) throw std::runtime_error("tensor parallel: the other shard failed");
        if (timing) {  // the waiting shard is the other one
            peer_ms[1 - s] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++n_take[1 - s];
        }
    }
    void fail() {
        abort.store(true);
        for (auto & p : published) {
            p.fetch_add(1ull << 62);  // wake a waiter, which then sees abort
            p.notify_all();
        }
    }
};

}  // namespace ink
