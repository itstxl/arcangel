# Speculative decoding for the offload setup

**Status, 2026-12-01: built (nightly), on by default in the offload setups.** See "Built" and "Tuning" at the end;
the rest of this note is the plan and the prototype it started from.

Status, 2026-11-28: copy drafting and DFlash2 are on by default for full-VRAM setups and switched off with
`INK_OFFLOAD` (the server prints "speculative decoding: off (not supported with expert offloading)"). This note is
what it would take to turn them on for the offload recipes (UD-Q4_K_XL with the experts of some layers in RAM).

## Why it is off

1. **The fast batched check does not run with offloaded experts.** `FastEngine::can_fast_verify` is false when
   `cpu_` is set, so `verify` falls back to the prompt path: 7-9 decode steps per check, more than any drafting
   recovers.
2. **The CPU expert path takes one token.** `cpu_experts()` runs the offloaded layers' routed experts for the
   current token between GPU graph segments (`run_step`: segment, wait, CPU experts while the GPU runs the cached
   experts, next segment). A check of n tokens needs the CPU side for n tokens.
3. **VRAM.** The offload recipe gives what is left to the hot-expert cache (`ARCANGEL_EXPERT_CACHE_MB`, default:
   what is free); the drafter's ~0.3 GiB comes out of it.

## Plan

1. **Segmented check graphs.** Record the VB = 2 / 4 / 8 verify graphs (`build_vgraph`) split at the offloaded
   layers, as `record()` splits the decode graph (`split` / `split_cache`): each segment ends where an offloaded
   layer's routed experts start, and the cached-expert part runs in its own segment while the CPU works.
2. **Batched CPU experts.** `cpu_experts` for n tokens: group the (token, expert) pairs by expert (as the GPU
   `k_vgroup` does), unpack each expert's NVFP4R / Q8_0R rows once and apply them to all its tokens (AVX2 int8 dot
   products against the n quantized activations), add the weighted results per token. Distinct experts among 8
   consecutive tokens are ~51% of 8 separate steps' (opencode routing, PERF.md), so a check of 8 costs ~4x a step's
   CPU work, not 8x.
3. **Copy the hot-expert cache logic** so cached experts of offloaded layers still run on the GPU inside the check.
4. **Then nothing else changes:** `verify_sample` / `commit`, the taps (the verify path already writes them),
   DFlash2 and its policy (it measures the step / check costs per depth range and decides from those).
5. **Measure** with `tools/bench_spec` on the six traces in the offload recipe; drop the `INK_OFFLOAD` switch-off in
   the server only if every trace is at least level.

## Expected

From the offload cost model (`bench/spec_sim.py`: step ~27 ms; a check of 4 ~2.4 steps, of 8 ~3.9) the check costs
relative to a step are close to full VRAM's (2.1 / 3.4), and a 6 ms DFlash2 draft is relatively cheaper (~0.2 steps
against ~0.4). With the same acceptance, roughly +10-20% over the offload setup's 44 tok/s; an estimate until
measured. Biggest risk: the CPU side of a check (step 2) being slower than the model says (memory bandwidth of the
host RAM, not compute, bounds it).

## Prototype result (2026-11-28): parked on a 6-core Zen 3

On the branch `offload-spec-prototype`: `CpuExperts::run_batch` (tokens grouped by expert, each distinct expert's
rows read once, multi-vector AVX2 dots) and `tests/bench_cpu_experts` (real routing from `INK_ROUTE_LOG`, random activations, outputs compared: relative
difference <= 7e-8). Ryzen 5 5600X, DDR4, UD-Q4_K_XL with layers 0-5 and 18-23 in RAM, per offloaded layer:

| Tokens | distinct experts | n one-token calls (6 threads) | batched, 6 threads | batched, 12 threads |
|---|---|---|---|---|
| 1 | 100% | 1.01 ms | 0.95 | 1.05 |
| 2 | 81% | 1.95 | 2.41 | 2.05 |
| 4 | 64% | 3.93 | 4.08 | 3.43 |
| 8 | 49% | 7.92 | 6.95 | 5.77 |

The overlap is real (8 tokens touch 49% of 8 steps' experts), but one token's 1.0 ms per layer reads 36 MB,
~36 GB/s, the DDR4 limit, with the six cores' arithmetic just keeping up: the CPU side is nearly compute-bound
already, so halving the reads moves the limit to the multiply-adds (the same per token in both paths). A check of
4 would cost ~2.2-2.7 decode steps and DFlash2 averages ~2.6 tokens for it: 0.9-1.07x at best. Not built further.

Worth revisiting with a CPU that has more cores, AVX-512 VNNI (int8 dot products in one instruction) or DDR5, or
with a cheaper batched kernel (unsigned activations against the signed 4-bit weights: no per-token sign ops,
~1/3 less arithmetic; safe from int16 saturation for NVFP4's +-12 range, not for Q8_0). Re-run
`bench-cpu-experts` first: the check costs above follow directly from its table.

## Built (2026-11-30)

The prototype's batched kernel was compute-bound because of its structure, not the CPU:

- **Accumulators in registers.** `mdot_*` kept per-token accumulators in an array indexed by a runtime token count,
  which the compiler spills to the stack every step; with the token count a template parameter (1-8) they stay in
  registers. 6 threads, a check of 4: 4.08 -> 3.08 ms per layer.
- **Down projection in row tiles.** Each thread takes 32 output rows and walks the distinct experts in the outer
  loop, so each expert's rows for the tile are one contiguous run (was ~20 scattered 650-byte reads per row):
  -> 2.93 ms. A check of 8: 6.56 -> 4.88 ms.
- **Unsigned activations for NVFP4** (`xu = xq + 128`, the 128 * sum-of-weights correction computed once per block
  and shared by the tokens): no measurable change here, kept (it is free).

`bench-cpu-experts` (Q4_K_XL, layers 0-5 and 18-23 in RAM, real routing), per offloaded layer, 6 threads:

| Tokens | distinct experts | one batched call | x a single token |
|---|---|---|---|
| 1 | 100% | 0.92 ms | 0.96 |
| 2 | 81% | 1.69 | 1.76 |
| 4 | 62% | 2.93 | 3.00 |
| 8 | 46% | 4.88 | 5.06 |

**Engine** (`vvisit`, verify.cpp): on a CPU-expert layer the router's pairs are split on the GPU: experts in the hot
VRAM cache run through the usual grouped verify kernels on the cache's weights (pairs remapped to slots; the slots'
scales in `cslot_gs_` / `cslot_ds_`), the rest go to pinned memory for `CpuExperts::run_batch`, which runs while the
GPU does the cached ones; its sums are added before the convolution. Checks with CPU experts were submitted directly
at first (now as command-graph segments: see Tuning). Checks are at most 8 tokens; longer ones still take the prompt path.

`test-verify` (Q4_K_XL offload, 8k context): a check of 2 / 4 / 8 tokens costs 1.34 / 1.76 / 2.53 decode steps
(full VRAM: 1.46 / 2.10 / 3.32). KL against one token at a time stays within the engine's run-to-run noise (worst
0.003-0.034 over three runs; argmax parity 0-3 near-tie flips, as on the single-card path).

**Server** (B580, the offload recipe: UD-Q4_K_XL, 96k, 4-bit cache; greedy; `bench/sbench.py`):

| Request | speculation off | copy drafting only | copy + DFlash2 |
|---|---|---|---|
| short (prose) | 44.2 tok/s | 45.1 | 46.2 |
| code (new code, 1200 tokens) | 42.8 | 44.7 | 51.9 |
| edit (rewrite a file, ~2300 tokens) | 44.9 | 63.9 | 73.4 |

The hot-expert cache now leaves room for the drafter (`INK_RESERVE_MB`); with DFlash2 it held 8 experts per layer
instead of 13, and the runs above include that cost.

## Tuning (2026-12-01)

`INK_CPU_TIME=1` prints, every 32 checks, where a check's time goes. At the start, a check of ~6 tokens (mostly
DFlash2's 7-token drafts) took 77-82 ms: the CPU's experts 43-47 ms, waiting for the GPU 27 ms (the looped core,
layers 6-17, between the prelude's and the coda's CPU layers: the CPU idles), submitting ~1,000 kernels one by one
8 ms; the hot-expert cache served 14% of the (token, expert) pairs.

1. **The checks feed the hot-expert cache.** Its routing counts came only from plain decode steps, and with
   speculation on most tokens come from checks: the cache went stale. Hits 14% -> 27%; code 51.8 -> 54.9 tok/s,
   edit 73.6 -> 78.7.
2. **Command-graph segments.** A check with CPU experts is recorded per size (2 / 4 / 8) as graph segments cut where
   the host works (`vcut` / `vhost`): wait for the routing, then the CPU's experts while the segment with the GPU's
   experts runs. Host time per check 7.6 -> 2.6 ms.
3. **The GPU takes some uncached experts over PCIe** (`vpcie_pick`). The offloaded experts are pinned host memory the
   GPU can read: an expert costs the GPU ~0.45 ms whatever its token count, the CPU ~0.07 ms per (token, expert) pair.
   The host sorts the uncached experts by how many of the check's tokens use them and gives the GPU the busiest while
   its estimated time stays below the CPU's (on a B580 ~5 experts per layer of ~25). The cost ratio calibrates itself
   (`vadapt`: after the CPU's part, had the GPU's finished? then it takes more, else less), so a slower PCIe link or
   faster RAM moves the split instead of making it a loss; it settles at ~5 here, the best of a hand sweep (3 / 4 /
   4.5 / 5.5 / 6.5 / 9). A fixed rule (experts on >= 2 tokens) was slower than none: the GPU became the long pole.
   CPU experts 41 -> 34-36 ms per check. `INK_VPCIE=0` turns it off.

Result, same three requests (B580, UD-Q4_K_XL offload, 96k, greedy):

| Request | speculation off | before (2026-11-30) | now |
|---|---|---|---|
| short (prose) | 44.2 tok/s | 46.2 | 51.4 |
| code (new code, 1200 tokens) | 42.8 | 51.9 | 59.3 |
| edit (rewrite a file, ~2300 tokens) | 44.9 | 73.4 | 87.0 |

Single runs; the drafts and so the text differ between runs (atomic sums), the code request by +-2 tok/s.
`test-verify`: a check of 2 / 4 / 8 costs 1.46 / 1.84 / 2.70 decode steps at 8k (the test's own routing); KL and
argmax parity within the usual noise.

**Measured and dropped:**

- *Staging the PCIe experts in VRAM* (a gather kernel copying their rows with 16-byte loads, ~14 GB/s in a
  micro-benchmark, against ~9-10 GB/s for the expert kernels reading host memory): no change (69.6 vs 69.1 ms per
  check). A CPU layer of a check reads ~110 MB of experts (CPU and PCIe together) in ~3 ms, ~37 GB/s: the RAM is the
  limit, not the link. It also cost ~70 MB of VRAM.
- *12 CPU threads* (SMT): slower (71.9 vs 69-70 ms).
- *Cache refresh every 64 / 128 tokens, slower decay*: hits 27-28% either way.
- *A cache of recently used experts* (prefetched over PCIe while the GPU runs the core, from the previous check's
  routing), simulated on 3.4k tokens of routing: with the same slots no better than the frequency-ranked cache
  (19.3 vs 19.7 distinct uncached experts per 6-token window in the coda); only more slots help, and VRAM is what
  limits them.
- *Pipelining two half-checks* (one half's core on the GPU while the CPU runs the other's prelude): estimated ~6%;
  halves share fewer experts, so the CPU's part does not halve. Not built.

**At depth** (a 55k-token prompt of the engine's own source, then new code / a function rewritten; spec off vs on):
38.0 -> 47-50 tok/s and 38.7 -> 63-65 tok/s. A check costs more there (84-87 ms for ~6 tokens: the GPU's part grows
with attention, 32 -> 49 ms), and the policy, which measures its costs, still comes out ahead.

**Prompt reading was 25% slower with speculation on** (55k tokens: 135 s against 106 s; 2k: 5.5 s against 4.4 s), and
this was not the drafter: the prompt path streams each offloaded expert tensor into the hot-expert cache's memory
before its XMX kernels, and with the drafter's reserve the cache (9 slots, 598 MiB) is smaller than a layer's
gate-up tensor, which then was read from RAM directly (~8.6 GB/s instead of the copy engine's 14). Now a tensor that
does not fit is staged in expert ranges (`stage_parts` / `stage_range`, prefill.cpp), each run on its own tiles:
107 s and 4.4 s, as without speculation. `test-forward` gives the same numbers either way. This also helped any
offload setup with a small cache, speculation or not.

Where it stands: the CPU's part of a check is bound by the RAM's bandwidth, and the CPU and GPU take turns (prelude
on the CPU, the looped core on the GPU, the coda on the CPU). Faster RAM, a larger hot-expert cache (a shorter
context leaves more VRAM for it), or a lower-bit quant of the offloaded experts would each move it. VRAM is full on a
B580 with the drafter loaded (~380 MiB free with the desktop's ~450 MiB): no room for more cache slots without
giving up the 768 MiB margin that keeps the desktop's swings from running the card out of memory.

