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
// Arc Pro B70s without peer-to-peer; GRIMOIRE's two-card Inkling engine works this way on such boards.) The decode
// command graph is recorded in segments that end at the exchanges, one graph launch per segment.
// (A kernel spinning on a flag in host memory was tried first: on this driver its loads of host memory never
// saw the other side's writes reliably. tests/test_link.cpp has the measurements.)
#pragma once

#include <sycl/sycl.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>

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

    // shard s's n-th copy (event e, on s's own queue): wait for it on the host, then publish it
    void put(int s, uint64_t n, const sycl::event & e) {
        sycl::event(e).wait();
        published[s].store(n + 1, std::memory_order_release);
        published[s].notify_all();
    }
    // wait until shard s has published its n-th copy
    void take(int s, uint64_t n) {
        for (uint64_t k = 0; published[s].load(std::memory_order_acquire) <= n; ++k) {
            if (abort.load(std::memory_order_relaxed)) throw std::runtime_error("tensor parallel: the other shard failed");
            if (k > 4096) published[s].wait(published[s].load(std::memory_order_acquire), std::memory_order_acquire);
            else __builtin_ia32_pause();
        }
        if (abort.load(std::memory_order_relaxed)) throw std::runtime_error("tensor parallel: the other shard failed");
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
