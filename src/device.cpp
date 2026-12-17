#include "device.h"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// the two Level Zero calls the engine makes directly, looked up at run time in the loader the SYCL runtime already
// uses (linking -lze_loader needs the unversioned libze_loader.so, which runtime-only installs such as the Docker
// image do not have; no Level Zero headers either: the C ABI is stable)
struct ink_ze_host_mem_alloc_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x16
    const void * pNext;
    uint32_t flags;
};
using ze_alloc_host_fn = int (*)(ze_context_handle_t, const ink_ze_host_mem_alloc_desc *, size_t, size_t, void **);
using ze_free_fn = int (*)(ze_context_handle_t, void *);

static void * ze_sym(const char * name) {
    static void * lib = [] {
        void * h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
        return h ? h : dlopen("libze_loader.so.1", RTLD_NOW);
    }();
    return lib ? dlsym(lib, name) : nullptr;
}

namespace ink {

void * host_alloc_uncached(const sycl::context & ctx, size_t bytes, unsigned flags) {
    static const auto alloc = (ze_alloc_host_fn) ze_sym("zeMemAllocHost");
    if (!alloc) return sycl::malloc_host(bytes, ctx);  // no loader symbol: ordinary pinned memory
    const ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
    const ink_ze_host_mem_alloc_desc desc{0x16, nullptr, flags};
    void * p = nullptr;
    const int r = alloc(zc, &desc, bytes, 64, &p);
    if (r != 0 || !p) throw std::runtime_error("zeMemAllocHost failed (" + std::to_string(r) + ")");
    return p;
}

void host_free_raw(const sycl::context & ctx, void * p) {
    if (!p) return;
    static const auto alloc = (ze_alloc_host_fn) ze_sym("zeMemAllocHost");
    static const auto release = (ze_free_fn) ze_sym("zeMemFree");
    if (!alloc || !release) sycl::free(p, ctx);  // it came from sycl::malloc_host
    else release(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx), p);
}

void host_import(const sycl::context & ctx, void * p, size_t bytes) {
    static const auto alloc = (ze_alloc_host_fn) ze_sym("zeMemAllocHost");
    if (!alloc) throw std::runtime_error("shared host memory: no Level Zero loader");
    struct {
        uint32_t stype;  // ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC = 0x00020037
        const void * pNext;
        void * mem;
        uint64_t size;
    } sm{0x00020037, nullptr, p, bytes};
    const ink_ze_host_mem_alloc_desc desc{0x16, &sm, 0};
    void * got = nullptr;
    const int r = alloc(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx), &desc, bytes, 4096, &got);
    if (r != 0) throw std::runtime_error("shared host memory: the driver cannot import it (zeMemAllocHost: " + std::to_string(r) + ")");
    if (got != p) {  // a driver without the extension ignores the descriptor and allocates new memory
        host_free_raw(ctx, got);
        throw std::runtime_error("shared host memory: not supported by this driver");
    }
}

namespace {
std::mutex large_mutex;
std::map<const uint8_t *, size_t> large;  // host_alloc_large's own mappings
}  // namespace

uint8_t * host_alloc_large(const sycl::queue & q, size_t bytes) {
    static const char * own = getenv("ARCANGEL_HOST_PAGES");
    constexpr size_t page = size_t{2} << 20;
    if ((own && atoi(own) == 0) || q.get_backend() != sycl::backend::ext_oneapi_level_zero)
        return sycl::malloc_host<uint8_t>(bytes, q);
    bytes = (bytes + page - 1) / page * page;
    // Aligned, so that huge pages back all of it: the driver maps those with single entries.
    void * map = mmap(nullptr, bytes + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (map == MAP_FAILED) return nullptr;
    auto * start = (uint8_t *) map, * p = (uint8_t *) (((uintptr_t) map + page - 1) / page * page);
    if (p > start) munmap(start, p - start);
    if (start + page > p) munmap(p + bytes, start + page - p);
    madvise(p, bytes, MADV_HUGEPAGE);
    madvise(p, bytes, MADV_DONTFORK);
    if (madvise(p, bytes, MADV_POPULATE_WRITE) != 0 && errno != EINVAL) {  // EINVAL: before Linux 5.14
        munmap(p, bytes);
        return nullptr;
    }
    try {
        sycl::ext::oneapi::experimental::prepare_for_device_copy(p, bytes, q);
    } catch (const sycl::exception &) {
        munmap(p, bytes);
        return sycl::malloc_host<uint8_t>(bytes, q);
    }
    std::lock_guard lock(large_mutex);
    large[p] = bytes;
    return p;
}

void host_free_large(const sycl::queue & q, uint8_t * p) {
    if (!p) return;
    size_t bytes = 0;
    {
        std::lock_guard lock(large_mutex);
        if (const auto it = large.find(p); it != large.end()) bytes = it->second, large.erase(it);
    }
    if (!bytes) return sycl::free(p, q);
    try {
        sycl::ext::oneapi::experimental::release_from_device_copy(p, q);
    } catch (const sycl::exception &) {
    }
    munmap(p, bytes);
}

namespace {
struct ink_ze_event_pool_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_EVENT_POOL_DESC = 0x10
    const void * pNext;
    uint32_t flags;  // ZE_EVENT_POOL_FLAG_HOST_VISIBLE = 1
    uint32_t count;
};
struct ink_ze_event_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_EVENT_DESC = 0x11
    const void * pNext;
    uint32_t index;
    uint32_t signal, wait;  // ZE_EVENT_SCOPE_FLAG_HOST = 4
};
using ze_pool_create_fn = int (*)(ze_context_handle_t, const ink_ze_event_pool_desc *, uint32_t, ze_device_handle_t *, void **);
using ze_pool_destroy_fn = int (*)(void *);
using ze_event_create_fn = int (*)(void *, const ink_ze_event_desc *, void **);
using ze_event_fn = int (*)(void *);
}  // namespace

HostEvents::HostEvents(const sycl::queue & q, int n) : ctx_(q.get_context()) {
    static const auto pool_create = (ze_pool_create_fn) ze_sym("zeEventPoolCreate");
    static const auto ev_create = (ze_event_create_fn) ze_sym("zeEventCreate");
    if (!pool_create || !ev_create || !ze_sym("zeEventHostSignal") || !ze_sym("zeEventHostReset") ||
        q.get_backend() != sycl::backend::ext_oneapi_level_zero)
        return;
    const ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx_);
    ze_device_handle_t zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    const ink_ze_event_pool_desc pd{0x10, nullptr, 1, (uint32_t) n};
    void * pool = nullptr;
    if (pool_create(zc, &pd, 1, &zd, &pool) != 0 || !pool) return;
    for (int i = 0; i < n; ++i) {
        const ink_ze_event_desc ed{0x11, nullptr, (uint32_t) i, 4, 4};
        void * e = nullptr;
        if (ev_create(pool, &ed, &e) != 0 || !e) {
            static const auto ev_destroy = (ze_event_fn) ze_sym("zeEventDestroy");
            for (void * x : ev_) if (ev_destroy) ev_destroy(x);
            ev_.clear();
            if (auto pdes = (ze_pool_destroy_fn) ze_sym("zeEventPoolDestroy")) pdes(pool);
            return;
        }
        ev_.push_back(e);
    }
    pool_ = pool;
}

HostEvents::~HostEvents() {
    if (!pool_) return;
    static const auto ev_destroy = (ze_event_fn) ze_sym("zeEventDestroy");
    static const auto pool_destroy = (ze_pool_destroy_fn) ze_sym("zeEventPoolDestroy");
    for (void * e : ev_) if (ev_destroy) ev_destroy(e);
    if (pool_destroy) pool_destroy(pool_);
}

sycl::event HostEvents::arm(int i) {
    static const auto reset = (ze_event_fn) ze_sym("zeEventHostReset");
    reset(ev_[i]);
    return sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
        {(ze_event_handle_t) ev_[i], sycl::ext::oneapi::level_zero::ownership::keep}, ctx_);
}

void HostEvents::signal(int i) {
    static const auto sig = (ze_event_fn) ze_sym("zeEventHostSignal");
    sig(ev_[i]);
}

namespace {
struct ink_ze_export_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC = 0x18
    const void * pNext;
    uint32_t flags;  // ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF = 2
};
struct ink_ze_device_mem_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = 0x15
    const void * pNext;
    uint32_t flags, ordinal;
};
struct ink_ze_export_fd {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD = 0x1a
    const void * pNext;
    uint32_t flags;
    int fd;
};
struct ink_ze_mem_props {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES = 0x17
    void * pNext;
    uint32_t type;
    uint64_t id, page_size;
};
using ze_alloc_device_fn = int (*)(ze_context_handle_t, const ink_ze_device_mem_desc *, size_t, size_t, ze_device_handle_t, void **);
using ze_mem_props_fn = int (*)(ze_context_handle_t, const void *, ink_ze_mem_props *, ze_device_handle_t *);
}  // namespace

HostWindow::HostWindow(const sycl::queue & q, size_t bytes) : ctx_(q.get_context()), bytes_((bytes + 65535) / 65536 * 65536) {
    static const auto alloc = (ze_alloc_device_fn) ze_sym("zeMemAllocDevice");
    static const auto props = (ze_mem_props_fn) ze_sym("zeMemGetAllocProperties");
    static const auto release = (ze_free_fn) ze_sym("zeMemFree");
    const char * off = getenv("ARCANGEL_HOST_WINDOW");
    if (alloc && props && release && !(off && atoi(off) == 0) && q.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        const ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx_);
        const ink_ze_export_desc ex{0x18, nullptr, 2};
        const ink_ze_device_mem_desc desc{0x15, &ex, 0, 0};
        void * p = nullptr;
        if (alloc(zc, &desc, bytes_, 65536, sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device()), &p) == 0 && p) {
            ink_ze_export_fd fd{0x1a, nullptr, 2, -1};
            ink_ze_mem_props pr{0x17, &fd, 0, 0, 0};
            if (props(zc, p, &pr, nullptr) == 0 && fd.fd >= 0) {
                void * m = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd.fd, 0);
                close(fd.fd);
                if (m != MAP_FAILED) {
                    cpu_ = (char *) m;
                    gpu_ = (char *) p;
                    return;
                }
            }
            release(zc, p);
        }
    }
    cpu_ = gpu_ = sycl::malloc_host<char>(bytes_, ctx_);
    if (!cpu_) throw std::runtime_error("cannot allocate pinned memory");
}

HostWindow::~HostWindow() {
    if (!mapped()) {
        sycl::free(cpu_, ctx_);
        return;
    }
    munmap(cpu_, bytes_);
    static const auto release = (ze_free_fn) ze_sym("zeMemFree");
    release(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx_), gpu_);
}

void HostWindow::flush() {
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

namespace {
struct ink_ze_queue_group {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6
    void * pNext;
    uint32_t flags;  // compute 1, copy 2
    size_t max_fill_pattern;
    uint32_t queues;
};
struct ink_ze_queue_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0xe
    const void * pNext;
    uint32_t ordinal, index, flags, mode, priority;  // in order 2; asynchronous 2; normal 0
};
}  // namespace

std::optional<sycl::queue> make_copy_queue(const sycl::queue & q) {
    using groups_fn = int (*)(ze_device_handle_t, uint32_t *, ink_ze_queue_group *);
    using create_fn = int (*)(ze_context_handle_t, ze_device_handle_t, const ink_ze_queue_desc *, ze_command_list_handle_t *);
    static const auto groups = (groups_fn) ze_sym("zeDeviceGetCommandQueueGroupProperties");
    static const auto create = (create_fn) ze_sym("zeCommandListCreateImmediate");
    if (!groups || !create || q.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
    const auto context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    const auto device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    uint32_t n = 0;
    if (groups(device, &n, nullptr) != 0) return {};
    std::vector<ink_ze_queue_group> found(n, {0x6, nullptr, 0, 0, 0});
    if (groups(device, &n, found.data()) != 0) return {};
    for (uint32_t i = 0; i < n; ++i) {
        if ((found[i].flags & 3) != 2 || !found[i].queues) continue;
        const ink_ze_queue_desc desc{0xe, nullptr, i, 0, 2, 2, 0};
        ze_command_list_handle_t list = nullptr;
        if (create(context, device, &desc, &list) != 0 || !list) return {};
        return sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
            {list, q.get_device(), sycl::ext::oneapi::level_zero::ownership::transfer, {sycl::property::queue::in_order{}}},
            q.get_context());
    }
    return {};
}

std::vector<sycl::device> level_zero_gpus() {
    // must be set before the runtime initialises Level Zero
    setenv("ZES_ENABLE_SYSMAN", "1", 0);
    std::vector<sycl::device> gpus;
    for (const auto & dev : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(dev);
    if (gpus.empty()) throw std::runtime_error("no Level Zero GPU found (is intel-compute-runtime installed?)");
    return gpus;
}

std::vector<int> tp_pick_devices() {
    const std::vector<sycl::device> gpus = level_zero_gpus();
    // Only discrete cards when there are any. An integrated GPU's global memory is the system's RAM (host unified),
    // so "the two with the most memory" would rank it above any card and split the model across iGPU + card; and the
    // engine is not built for desktop iGPUs anyway. Integrated GPUs count only on a machine with no card.
    std::vector<int> order;
    for (size_t i = 0; i < gpus.size(); ++i)
        if (!gpus[i].get_info<sycl::info::device::host_unified_memory>()) order.push_back((int) i);
    const bool cards = !order.empty();
    if (!cards)
        for (size_t i = 0; i < gpus.size(); ++i) order.push_back((int) i);
    if (order.size() < 2)
        throw std::runtime_error("tensor parallel needs two " + std::string(cards ? "discrete cards" : "GPUs") + ", Level Zero lists " +
                                 std::to_string(order.size()) + (cards && order.size() < gpus.size() ? " (and an integrated GPU, not used)" : "") +
                                 " (ARCANGEL_TP_DEVS=0,0 runs both halves on one card, a test mode)");
    auto mem = [&](int i) { return gpus[i].get_info<sycl::info::device::global_mem_size>(); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return mem(a) > mem(b); });
    const std::string name = gpus[order[0]].get_info<sycl::info::device::name>();
    for (size_t k = 1; k < order.size(); ++k)
        if (gpus[order[k]].get_info<sycl::info::device::name>() == name) return {order[0], order[k]};
    return {order[0], order[1]};
}

sycl::queue make_queue_in(const sycl::context & ctx, const sycl::device & dev, bool profiling) {
    if (profiling) return sycl::queue(ctx, dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    return sycl::queue(ctx, dev, sycl::property::queue::in_order{});
}

sycl::queue make_queue(bool profiling) {
    // ARCANGEL_DEVICE=n picks the n-th Level Zero GPU; otherwise the one with the most memory (skips an
    // integrated GPU, and picks the Arc card on machines with several).
    const std::vector<sycl::device> gpus = level_zero_gpus();
    size_t pick = 0;
    if (const char * e = getenv("ARCANGEL_DEVICE")) {
        pick = (size_t) atoi(e);
        if (pick >= gpus.size()) throw std::runtime_error("ARCANGEL_DEVICE=" + std::string(e) + ": only " +
                                                          std::to_string(gpus.size()) + " Level Zero GPU(s)");
    } else {
        for (size_t i = 1; i < gpus.size(); ++i) {
            const bool u_i = gpus[i].get_info<sycl::info::device::host_unified_memory>();
            const bool u_p = gpus[pick].get_info<sycl::info::device::host_unified_memory>();
            if (u_p && !u_i) pick = i;  // any discrete card beats the integrated GPU (whose memory is the system's RAM)
            else if (!u_i && !u_p && gpus[i].get_info<sycl::info::device::global_mem_size>() >
                                 gpus[pick].get_info<sycl::info::device::global_mem_size>())
                pick = i;
        }
    }
    const sycl::device & dev = gpus[pick];
    if (getenv("ARCANGEL_QUEUE_PROFILING")) profiling = true;  // timestamps for engine timeline diagnostics
    if (profiling) return sycl::queue(dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    return sycl::queue(dev, sycl::property::queue::in_order{});
}

std::vector<int> auto_prompt_chunks(const sycl::device & dev) {
    const bool big = !dev.get_info<sycl::info::device::host_unified_memory>() &&
                     dev.get_info<sycl::info::device::max_compute_units>() >= 256;  // EUs: 8 a Xe-core
#ifdef INK_MKL
    // the library prompt path: 2048-token chunks, grouped into ~8k-token visit-major groups (FastEngine), read a long
    // prompt as fast as 4096 with half the per-chunk buffers (B580, 8k prompt: ~2,670 tok/s against ~1,000)
    (void) big;
    return {4096, 2048, 1024, 512, 256, 128};  // the chunk search scores each (FastEngine::plan_memory)
#else
    if (big) return {2048, 1024, 512, 256, 128};
    return {1024, 512, 256, 128};
#endif
}

DeviceInfo describe(const sycl::device & dev) {
    DeviceInfo d;
    d.name = dev.get_info<sycl::info::device::name>();
    d.backend = dev.get_backend() == sycl::backend::ext_oneapi_level_zero ? "level_zero" : "other";
    d.total_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    d.max_alloc_bytes = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    d.compute_units = dev.get_info<sycl::info::device::max_compute_units>();
    if (!dev.get_info<sycl::info::device::host_unified_memory>() && dev.has(sycl::aspect::ext_intel_free_memory)) {
        d.free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    }
    for (size_t s : dev.get_info<sycl::info::device::sub_group_sizes>()) {
        d.sub_group_sizes += (d.sub_group_sizes.empty() ? "" : ",") + std::to_string(s);
    }
    return d;
}

}  // namespace ink
