// Minimal POSIX-on-Windows shims so the engine builds with MSVC + icx.
// Included only on _WIN32; Linux builds keep the real headers.
#pragma once
#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/types.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#if !defined(_SSIZE_T_DEFINED) && !defined(ssize_t)
typedef intptr_t ssize_t;
#define _SSIZE_T_DEFINED
#endif

// ---- mincore: report pages resident (no page-cache probe on Windows) ----
inline int mincore(void *, size_t length, unsigned char *vec) {
    for (size_t i = 0; i < (length + 4095) / 4096; ++i) vec[i] = 1;
    return 0;
}

// MSVC has no std::aligned_alloc; plain malloc is fine here because O_DIRECT is 0
// on Windows, so the read buffers need no page alignment, and std::free matches.
#define aligned_alloc(align, size) malloc(size)

// ---- CPU feature detection (GCC builtin is not available on Windows) ----
#include <intrin.h>

inline bool ink_cpu_supports(const char *feature) {
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    const bool f16c = (info[2] & (1 << 29)) != 0;
    const unsigned long long xcr0 = osxsave ? _xgetbv(0) : 0;
    const bool ymm = (xcr0 & 6) == 6;
    __cpuidex(info, 7, 0);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    if (std::strcmp(feature, "avx2") == 0) return avx && ymm && avx2;
    if (std::strcmp(feature, "fma") == 0) return avx && ymm && fma;
    if (std::strcmp(feature, "f16c") == 0) return avx && ymm && f16c;
    return false;
}
#define __builtin_cpu_supports(f) ink_cpu_supports(f)

// ---- mmap (read-only file mapping) ----
#define PROT_READ 1
#define MAP_PRIVATE 2
#define MAP_FAILED ((void *) -1)

inline void *mmap(void *, size_t len, int, int, int fd, long long off) {
    intptr_t os = _get_osfhandle(fd);
    if (os == -1) return MAP_FAILED;
    HANDLE m = CreateFileMappingA((HANDLE) os, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) return MAP_FAILED;
    void *p = MapViewOfFile(m, FILE_MAP_READ,
                            (DWORD) ((unsigned long long) off >> 32),
                            (DWORD) ((unsigned long long) off & 0xffffffffu), len);
    CloseHandle(m);
    return p ? p : MAP_FAILED;
}

inline int munmap(void *addr, size_t) {
    return UnmapViewOfFile(addr) ? 0 : -1;
}

// ---- pread ----
inline long long pread(int fd, void *buf, size_t n, long long off) {
    intptr_t os = _get_osfhandle(fd);
    if (os == -1) return -1;
    OVERLAPPED ov{};
    ov.Offset = (DWORD) (unsigned long long) off;
    ov.OffsetHigh = (DWORD) ((unsigned long long) off >> 32);
    DWORD got = 0;
    if (!ReadFile((HANDLE) os, buf, (DWORD) n, &got, &ov)) return -1;
    return (long long) got;
}

// ---- unistd bits ----
inline int close(int fd) { return _close(fd); }

// ---- fadvise / madvise (perf hints: no-ops on Windows) ----
#define POSIX_FADV_DONTNEED 0
#define POSIX_FADV_WILLNEED 1
inline int posix_fadvise(int, long long, long long, int) { return 0; }
#define MADV_RANDOM 0
#define MADV_WILLNEED 1
#define MADV_SEQUENTIAL 2
#define MADV_DONTNEED 3
inline int madvise(void *, size_t, int) { return 0; }

// ---- setenv ----
inline int setenv(const char *name, const char *value, int) {
    return _putenv_s(name, value);
}
inline int unsetenv(const char *name) {
    return _putenv_s(name, "");
}

// ---- dlopen / dlsym ----
#define RTLD_NOW 0
#define RTLD_NOLOAD 0

inline void *dlopen(const char *name, int) {
    // The engine probes the Level Zero loader with its Linux soname.
    const char *win = (std::strcmp(name, "libze_loader.so.1") == 0) ? "ze_loader.dll" : name;
    return (void *) LoadLibraryA(win);
}
inline void *dlsym(void *handle, const char *sym) {
    return (void *) GetProcAddress((HMODULE) handle, sym);
}
inline char *dlerror() {
    static char buf[256];
    std::snprintf(buf, sizeof buf, "win32 error %lu", (unsigned long) GetLastError());
    return buf;
}

#endif  // _WIN32
