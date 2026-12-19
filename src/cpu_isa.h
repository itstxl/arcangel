// The x86 instruction sets of the CPU expert kernels (Qwen4's CpuMoe, Inkling's CpuExperts), best first: AVX-512
// VNNI, AVX-VNNI-INT8, AVX-VNNI, AVX2. Each kernel set is chosen once at start-up from what the CPU has; an
// environment variable (Q4_CPU_ISA, INK_CPU_ISA) can force a lower one, or a higher one the CPU lacks, which logs a
// line and takes the best the CPU has below it.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ink {

enum class CpuIsa : int { AVX2 = 0, AVX_VNNI = 1, AVX_VNNI_INT8 = 2, AVX512 = 3 };
constexpr int CPU_ISA_COUNT = 4;

inline const char * cpu_isa_name(CpuIsa i) {  // for the logs
    static const char * const n[] = {"AVX2", "AVX-VNNI", "AVX-VNNI-INT8", "AVX-512 VNNI"};
    return n[(int) i];
}
inline const char * cpu_isa_key(CpuIsa i) {  // for the environment variables
    static const char * const n[] = {"avx2", "avxvnni", "avxvnniint8", "avx512"};
    return n[(int) i];
}

// what each needs beyond AVX2 / FMA / F16C (the callers check those): AVX-VNNI-INT8 is taken with AVX-VNNI (every CPU
// with it has both; its kernels use either)
inline bool cpu_has(CpuIsa i) {
    switch (i) {
        case CpuIsa::AVX2: return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        case CpuIsa::AVX_VNNI: return cpu_has(CpuIsa::AVX2) && __builtin_cpu_supports("avxvnni");
        case CpuIsa::AVX_VNNI_INT8: return cpu_has(CpuIsa::AVX_VNNI) && __builtin_cpu_supports("avxvnniint8");
        case CpuIsa::AVX512:
            return cpu_has(CpuIsa::AVX2) && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                   __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
    }
    return false;
}

// the best ISA the CPU has, at most `upto`
inline CpuIsa cpu_isa_best(CpuIsa upto = CpuIsa::AVX512) {
    for (int i = (int) upto; i > 0; --i)
        if (cpu_has((CpuIsa) i)) return (CpuIsa) i;
    return CpuIsa::AVX2;
}

// the kernels' ISA: the best the CPU has, or the one the environment variable `env` names (avx2 | avxvnni |
// avxvnniint8 | avx512); one the CPU lacks gives the best it has below it, unknown names the default, each with a log
// line prefixed `who`
inline CpuIsa cpu_isa_pick(const char * env, const char * who) {
    const CpuIsa best = cpu_isa_best();
    const char * v = std::getenv(env);
    if (!v || !*v) return best;
    for (int i = 0; i < CPU_ISA_COUNT; ++i) {
        if (std::strcmp(v, cpu_isa_key((CpuIsa) i))) continue;
        const CpuIsa want = (CpuIsa) i, got = cpu_isa_best(want);
        if (got != want)
            std::fprintf(stderr, "%s: %s=%s but this CPU lacks %s: using %s\n", who, env, v, cpu_isa_name(want), cpu_isa_name(got));
        return got;
    }
    std::fprintf(stderr, "%s: %s=%s not known (avx2, avxvnni, avxvnniint8 or avx512): using %s\n", who, env, v, cpu_isa_name(best));
    return best;
}

}  // namespace ink
