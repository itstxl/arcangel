#include "gguf_file.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <memory>
#ifdef INK_IO_URING
#ifndef _WIN32
#include <liburing.h>
#endif
#endif
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#ifdef _WIN32
#include "compat_win.h"
#else
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace ink {

const TypeInfo * type_info(uint32_t type) {
    // block sizes from ggml/src/ggml-common.h
    static const std::map<uint32_t, TypeInfo> table = {
        {0, {"F32", 1, 4}},        {1, {"F16", 1, 2}},        {6, {"Q5_0", 32, 22}},     {30, {"BF16", 1, 2}},
        {8, {"Q8_0", 32, 34}},     {12, {"Q4_K", 256, 144}},  {13, {"Q5_K", 256, 176}},
        {14, {"Q6_K", 256, 210}},  {16, {"IQ2_XXS", 256, 66}}, {17, {"IQ2_XS", 256, 74}},
        {18, {"IQ3_XXS", 256, 98}}, {19, {"IQ1_S", 256, 50}},  {22, {"IQ2_S", 256, 82}},
        {23, {"IQ4_XS", 256, 136}}, {39, {"MXFP4", 32, 17}},  {40, {"NVFP4", 64, 36}},
        {20, {"IQ4_NL", 32, 18}},   {21, {"IQ3_S", 256, 110}},
        {42, {"Q2_0", 64, 18}},    {10, {"Q2_K", 256, 84}},
    };
    auto it = table.find(type);
    return it == table.end() ? nullptr : &it->second;
}

int64_t GgufValue::as_int() const {
    switch (kind) {
        case U64: return (int64_t) u;
        case I64: return i;
        case F64: return (int64_t) f;
        case BOOL: return b;
        default: throw std::runtime_error("gguf: value is not numeric");
    }
}

double GgufValue::as_float() const {
    switch (kind) {
        case U64: return (double) u;
        case I64: return (double) i;
        case F64: return f;
        case BOOL: return b;
        default: throw std::runtime_error("gguf: value is not numeric");
    }
}

namespace {

struct Cursor {
    const uint8_t * p;
    const uint8_t * end;

    void need(size_t n) const {
        if ((size_t) (end - p) < n) throw std::runtime_error("gguf: truncated file");
    }
    template <typename T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        need(n);
        std::string s((const char *) p, n);
        p += n;
        return s;
    }
};

GgufValue read_value(Cursor & c, uint32_t t) {
    GgufValue v;
    switch (t) {
        case 0: v.kind = GgufValue::U64; v.u = c.read<uint8_t>(); break;
        case 1: v.kind = GgufValue::I64; v.i = c.read<int8_t>(); break;
        case 2: v.kind = GgufValue::U64; v.u = c.read<uint16_t>(); break;
        case 3: v.kind = GgufValue::I64; v.i = c.read<int16_t>(); break;
        case 4: v.kind = GgufValue::U64; v.u = c.read<uint32_t>(); break;
        case 5: v.kind = GgufValue::I64; v.i = c.read<int32_t>(); break;
        case 6: v.kind = GgufValue::F64; v.f = c.read<float>(); break;
        case 7: v.kind = GgufValue::BOOL; v.b = c.read<uint8_t>() != 0; break;
        case 8: v.kind = GgufValue::STRING; v.s = c.str(); break;
        case 9: {
            v.kind = GgufValue::ARRAY;
            const uint32_t et = c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            v.arr.reserve(n);
            for (uint64_t k = 0; k < n; ++k) v.arr.push_back(read_value(c, et));
            break;
        }
        case 10: v.kind = GgufValue::U64; v.u = c.read<uint64_t>(); break;
        case 11: v.kind = GgufValue::I64; v.i = c.read<int64_t>(); break;
        case 12: v.kind = GgufValue::F64; v.f = c.read<double>(); break;
        default: throw std::runtime_error("gguf: unknown value type " + std::to_string(t));
    }
    return v;
}

}  // namespace

GgufFile::GgufFile(const std::string & path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
#ifdef _WIN32
    struct _stat64 st {};
    if (_fstat64(fd, &st) != 0) { ::close(fd); throw std::runtime_error("gguf: cannot stat " + path); }
    size_ = (uint64_t) st.st_size;
#else
    struct stat st {};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("gguf: cannot stat " + path); }
    size_ = (uint64_t) st.st_size;
#endif
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map_ == MAP_FAILED) { map_ = nullptr; ::close(fd); throw std::runtime_error("gguf: mmap failed for " + path); }
    fd_ = fd;

    const uint8_t * base = (const uint8_t *) map_;
    Cursor c{base, base + size_};
    if (c.read<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic");  // "GGUF"
    const uint32_t version = c.read<uint32_t>();
    if (version != 3) throw std::runtime_error("gguf: unsupported version " + std::to_string(version));
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv = c.read<uint64_t>();

    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = c.str();
        const uint32_t t = c.read<uint32_t>();
        meta_[key] = read_value(c, t);
    }

    tensors_.reserve(n_tensors);
    for (uint64_t k = 0; k < n_tensors; ++k) {
        GgufTensor t;
        t.name = c.str();
        t.n_dims = c.read<uint32_t>();
        if (t.n_dims > 4) throw std::runtime_error("gguf: tensor " + t.name + " has more than 4 dims");
        for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t) c.read<uint64_t>();
        t.type = c.read<uint32_t>();
        t.offset = c.read<uint64_t>();
        const TypeInfo * ti = type_info(t.type);
        if (!ti) throw std::runtime_error("gguf: tensor " + t.name + " has unsupported type " + std::to_string(t.type));
        if (t.ne[0] % ti->block_elems) throw std::runtime_error("gguf: tensor " + t.name + " row is not a whole number of blocks");
        t.n_bytes = (uint64_t) (t.n_elements() / ti->block_elems) * ti->block_bytes;
        by_name_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }

    uint64_t align = 32;
    if (auto it = meta_.find("general.alignment"); it != meta_.end()) align = (uint64_t) it->second.as_int();
    const uint64_t header = (uint64_t) (c.p - base);
    const uint64_t data_start = (header + align - 1) / align * align;
    for (auto & t : tensors_) {
        if (data_start + t.offset + t.n_bytes > size_) throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of the file");
        t.data = base + data_start + t.offset;
    }
    const auto * arch = find("general.architecture");
    if (arch && arch->s == "nemochonk") {
        const auto same_file = "/proc/self/fd/" + std::to_string(fd_);
        direct_fd_ = ::open(same_file.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    }
}

GgufFile::~GgufFile() {
    if (map_) munmap(map_, size_);
    if (fd_ >= 0) ::close(fd_);
    if (direct_fd_ >= 0) ::close(direct_fd_);
}

namespace {

bool read_at(int fd, unsigned char * out, size_t bytes, size_t offset) {
    size_t done = 0;
    while (done < bytes) {
        const ssize_t got = pread(fd, out + done, bytes - done, (long long) (offset + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        done += (size_t) got;
    }
    return true;
}

constexpr size_t direct_page = 4096;

bool is_resident(const uint8_t * at, size_t bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(at);
    const size_t offset = addr % direct_page;
    const size_t pages = (bytes + offset + direct_page - 1) / direct_page;
    thread_local std::vector<unsigned char> resident;
    resident.resize(pages);
    if (mincore(reinterpret_cast<void *>(addr - offset), pages * direct_page, resident.data()) != 0) return false;
    return std::all_of(resident.begin(), resident.end(), [](unsigned char page) { return page & 1; });
}


struct ReadBuffer {
    std::unique_ptr<uint8_t, decltype(&std::free)> aligned{nullptr, std::free};
    size_t capacity = 0;
    size_t start = 0, bytes = 0, skip = 0;
    bool complete = false;

    void prepare(size_t offset, size_t n, size_t file_size) {
        complete = false;
        start = offset / direct_page * direct_page;
        skip = offset - start;
        bytes = (n + skip + direct_page - 1) / direct_page * direct_page;
        // Buffered reads cover an unaligned end of file and filesystems that reject direct I/O.
        if (bytes > file_size - start) { bytes = 0; return; }
        if (capacity >= bytes) return;
        auto * p = static_cast<uint8_t *>(std::aligned_alloc(direct_page, bytes));
        if (!p) throw std::bad_alloc();
        aligned.reset(p);
        capacity = bytes;
    }
};

#ifdef INK_IO_URING
struct ReadRing {
    io_uring ring{};
    bool ready = io_uring_queue_init(2, &ring, 0) == 0;
    ~ReadRing() { if (ready) io_uring_queue_exit(&ring); }
};
#endif

}  // namespace

void GgufFile::read(std::span<const Read> requests) {
    thread_local std::array<ReadBuffer, 2> buffers;
    if (requests.size() > buffers.size()) throw std::runtime_error("gguf: too many simultaneous reads");
    std::array<size_t, 2> offsets{};
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto & r = requests[i];
        const auto * base = static_cast<const uint8_t *>(r.file->map_);
        offsets[i] = (size_t) (r.source - base);
        if (offsets[i] > r.file->size_ || r.bytes > r.file->size_ - offsets[i])
            throw std::runtime_error("gguf: read outside file");
        buffers[i].complete = false;
        buffers[i].bytes = 0;
        if (r.file->direct_fd_ >= 0 && !(r.try_page_cache && is_resident(r.source, r.bytes)))
            buffers[i].prepare(offsets[i], r.bytes, r.file->size_);
    }

#ifdef INK_IO_URING
    thread_local ReadRing async;
    if (async.ready) {
        int count = 0;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto & b = buffers[i];
            if (!b.bytes) continue;
            auto * sqe = io_uring_get_sqe(&async.ring);
            if (!sqe) break;
            io_uring_prep_read(sqe, requests[i].file->direct_fd_, b.aligned.get(), b.bytes, b.start);
            io_uring_sqe_set_data64(sqe, i);
            ++count;
        }
        int submitted = count ? io_uring_submit(&async.ring) : 0;
        if (submitted < 0) submitted = 0;
        for (int i = 0; i < submitted; ++i) {
            io_uring_cqe * cqe = nullptr;
            int status;
            do { status = io_uring_wait_cqe(&async.ring, &cqe); } while (status == -EINTR);
            if (status < 0) { submitted = -1; break; }
            auto & b = buffers[io_uring_cqe_get_data64(cqe)];
            b.complete = cqe->res >= 0 && (size_t) cqe->res == b.bytes;
            io_uring_cqe_seen(&async.ring, cqe);
        }
        if (submitted != count) {
            io_uring_queue_exit(&async.ring);
            async.ready = false;
        }
    }
#endif
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto & r = requests[i];
        const auto & b = buffers[i];
        if (b.complete || (b.bytes && read_at(r.file->direct_fd_, b.aligned.get(), b.bytes, b.start))) {
            std::memcpy(r.dest, b.aligned.get() + b.skip, r.bytes);
        } else if (!read_at(r.file->fd_, r.dest, r.bytes, offsets[i])) {
            throw std::runtime_error("gguf: unable to read tensor data");
        }
    }
}

void GgufFile::prefetch(const uint8_t * p, size_t n) const {
    const auto base = static_cast<const uint8_t *>(map_);
    posix_fadvise(fd_, (off_t) (p - base), (off_t) n, POSIX_FADV_WILLNEED);
}

void GgufFile::release(const uint8_t * p, size_t n) const {
    if (!map_ || n == 0) return;
    const uint8_t * base = (const uint8_t *) map_;
    const size_t pg = 4096, off = (size_t) (p - base);
    const size_t a = (off + pg - 1) / pg * pg, b = (off + n) / pg * pg;  // whole pages inside the range only
    if (b <= a) return;
    madvise((void *) (base + a), b - a, MADV_DONTNEED);
    if (fd_ >= 0) posix_fadvise(fd_, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
}

void GgufFile::will_need(const uint8_t * p, size_t n) const {
    if (!map_ || n == 0) return;
    const size_t off = (size_t) (p - (const uint8_t *) map_), a = off / 4096 * 4096;
    madvise((char *) map_ + a, off + n - a, MADV_WILLNEED);
}

const GgufValue * GgufFile::find(const std::string & key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

const GgufValue & GgufFile::get(const std::string & key) const {
    const GgufValue * v = find(key);
    if (!v) throw std::runtime_error("gguf: missing key " + key);
    return *v;
}

const GgufTensor * GgufFile::tensor(const std::string & name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

}  // namespace ink
