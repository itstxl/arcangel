# Performance notes

## Mistral 5 Nano streaming API (2026-12-30, Arc B580, 31 GiB RAM)

Local release build, 98,304 context, 16-bit target KV, automatic caches, 8,192-token chunks, MTP and copy drafting
enabled, run-ahead off. ComfyUI stopped. Each prompt is a different excerpt of source code after a warm-up.
Rates below divide all prompt tokens by wall time to first streamed text, including HTTP overhead.

| IQ2_XXS tokens | tok/s | Seraph tokens | tok/s |
|---:|---:|---:|---:|
| 132 | 152 | 130 | 97 |
| 2,065 | 1,007 | 2,063 | 702 |
| 7,954 | 1,993 | 7,952 | 1,956 |
| 7,294 | 1,943 | 7,292 | 1,852 |
| 31,888 | 1,485 | 31,886 | 1,454 |

Fresh writing in tok/s (C, Python, Rust, prose, greedy, up to 220 tokens per reply, excluding first token):
IQ2_XXS 56.3, 53.5, 53.9, 43.6 (harmonic mean 51.3), Seraph 43.2, 49.2, 51.4, 41.3 (45.9).
After the two roughly 8K prompts, IQ2_XXS wrote at 38.6 and 46.4 tok/s and Seraph at 36.2 and 37.9.

The earlier Seraph server log on b3ac902 recorded 76.24 s for the same 7,952 tokens and about 15 tok/s on
the four fresh prompts. That run had less free memory, 512-token chunks and MTP off. The comparison includes
the changed defaults and system load. Earlier engine measurements below used different cache sizes and scheduling.
No deliberate VRAM pressure was applied in the December 30 runs.

## Mistral 5 Nano prompts past 16K tokens (2026-12-24, B580)

Same machine, installer settings: 98,304-token capacity, MTP head loaded, 4 GiB of RAM left to the system. One cold prompt
of code per length:

| Prompt tokens | Hybrid 179 | IQ2_XXS |
|---|---|---|
| 100 | 100 tok/s | 146 tok/s |
| 500 | 305-320 | 476 |
| 2,000 | 860-970 | 1,384 |
| 8,192 | 1,855-2,070 | 1,989 |
| 32,768 | 1,485 | 1,614 |

- Attention past 16,384 keys used to fall back to one work-group per query and key: an 8K chunk went from 5 s to 20 s, and
  a 32K prompt read at 640 tok/s (IQ2_XXS). A group of 64 queries, each selecting 2,048 keys, only uses about 10,000-13,000
  different ones there, so these are now gathered for oneMKL. Chunks take 5.3 s at 24K, 6.4 s at 40K and 8.7 s at 90K. A
  90,112-token prompt reads in 74 s.
- After a 20K prompt, the logits match the per-pair kernels (KL 1.5e-6, 1.0e-6 and 1.1e-3 at three positions, same top token).

## Mistral 5 Nano decode: columns, fewer SSD waits and confident drafts (2026-12-24, B580)

Ryzen 5 5600X in the power-saver profile, 31 GiB of DDR4, NVMe at PCIe 3.0 x4, automatic budgets (about 5.3 GiB of experts
in VRAM and 20 GiB in RAM). Four fresh greedy answers (C, Python, Rust, prose), 200-250 tokens each.

| tok/s | Hybrid 179 | IQ2_XXS |
|---|---|---|
| Plain | 55.5 | 69.1 |
| MTP, adaptive up to 4 tokens | 63-66 | 83-87 |

What each step brought, with one MTP token a check, normalised to 73% acceptance (runs vary by about 2%):

| Step | Hybrid 179 | IQ2_XXS |
|---|---|---|
| Start of the day (4-bit dense format, tiled router, MTP fixes) | 46.0 | 74.3 |
| Down matrices by columns: only 12-15% of a hidden vector is non-zero | 49.1 | 77.7 |
| An expert read from the SSD runs in the file's layout and is turned to columns after its layer | 51.5 | |
| Embedding left in the file, 640 MiB of VRAM headroom, shared allocations | 51.7 | |
| Reads ahead of their layer stay pinned until it has run (the next read used to evict them) | 56.7 | |
| Read ahead only the 8 likeliest experts a token | 58.8 | |

- The GPU needs about 455 us a MoE layer. The CPU's experts (about 88 us each for a check of 2) hide behind that up to
  four; a layer waits on the SSD for about 1 ms when a read was not foreseen.
- Tried without a gain: guessing routes 2 or 3 layers ahead for the SSD (42% of its experts found, but the extra reads slow
  the needed ones), evening out misses between layers, splitting reads into chunks (the drive takes 0.75 ms for 1.6 MB
  either way), other replacement policies (replayed on recorded routes, all within 3% of the current one).
- RAM still decides the Hybrid's speed: with 4 GiB instead of 6 left to the system (`ARCANGEL_MISTRAL5_RAM_MB=22134` here)
  the same adaptive drafting went from 63.1 to 71.2 tok/s.
- Quality on 1,920 positions of code and prose, decode path: mean loss 1.658 against 1.668 for the previous commit on
  IQ2_XXS and 1.450 against 1.459 on Hybrid 179 (paired standard error 0.006). Prefill is unchanged (about 2,000 tok/s at 8K).

## Mistral 5 Nano decode: one expert cache, and a GPU queue that runs ahead (2026-12-23, B580)

Ryzen 5 5600X, 31 GiB of DDR4, NVMe at PCIe 3.0 x4, power-saver profile. "Before" is commit `5a821f8`. Fresh code:
`bench/mistral5_decode.py --case fresh --plain-only --tokens 256` (768 tokens), automatic RAM budget (19.6 GiB) unless
stated. Long context: greedy, the last 100 of 150 tokens after a prompt of C++ source, 32,768 context. One run a cell;
five shorter Hybrid runs of the final build agreed within 1%. Other work on the machine slows decode down a lot.

| tok/s | Hybrid 179 before | Hybrid 179 now | IQ2_XXS before | IQ2_XXS now |
|---|---|---|---|---|
| Fresh code | 20.9 | 49.4 | 47.0 | 57.9 |
| After 8K tokens | 14.8 | 44.9 | 30.6 | 49.5 |
| After 24K tokens | 14.2 | 42.9 | 27.3 | 45.8 |
| Fresh code (384 tokens), 9,000 MiB of expert RAM | 14.2 | 23.1 | | |
| Fresh code (384 tokens), 4,096 MiB of expert RAM | 8.8 | 12.7 | | |

- One cache for every layer, exclusive between VRAM and RAM, ordered by recent routes: far fewer SSD reads. The CPU runs
  what is in RAM; swaps go over the copy engine meanwhile.
- The GPU's MXFP4 expert kernel read its 17-byte blocks a byte at a time. Whole dwords and bit arithmetic: 9.5 -> 2.0
  ms/token.
- Prompt buffers for chunks of 512 tokens and more are borrowed from the expert cache: about 1.4 GiB more experts in
  VRAM while decoding (+8%).
- The host queues a whole token; each layer's experts wait on the GPU for an event the routing thread signals (+15%).
- Past the 2,048 attended keys, keys are selected on the GPU for single tokens too, and the value sum works on 16 columns
  at a time (1.14 ms a layer before). 24K prompts: 563 -> 806 tok/s (Hybrid 179), 567 -> 886 (IQ2_XXS).
- Quality against the old build, 256 source tokens decoded one at a time after 8K: mean NLL changed by -0.020 +- 0.035
  (Hybrid 179) and -0.009 +- 0.026 (IQ2_XXS), with the same 108 and 122 correct next tokens.

## Mistral 5 Nano prompt reading: experts streamed across layers (2026-12-23, B580)

Uncached prefill of C++ source, 98,304 context, 14 GiB expert RAM, the `nano-q4.routes` profile, NVMe at PCIe 3.0 x4
(`bench/mistral5_prefill.py`, tok/s: first pass / median of the next two). "Before" is commit `bffcc58`; the 8K Hybrid 179
rows ran twice, the "before" IQ2_XXS rows and Hybrid 4K are two passes.

| Prompt | IQ2_XXS before | IQ2_XXS now | Hybrid 179 before | Hybrid 179 now |
|---|---|---|---|---|
| 4,096 tokens | 1,037 / 1,063 | 1,672 / 1,887 | 830 / 852 | 978 / 1,050 |
| 8,192 tokens | 1,020 / 1,032 | 2,011 / 2,114 | 840 / 850 | 1,651 / 1,737 |

- FP16 XMX kernels run up to 64 experts in a launch. One thread drives SSD reads, uploads and kernels together and loads
  likely experts of the next layers ahead. The mixers and shared FFNs fill the waits for weights.
- An 8,192-token chunk reads each routed expert once, so it needs half the SSD reads per token of two 4,096-token chunks.
- Short prompts (seconds, median of 6 new prompts, before -> now): IQ2_XXS 32 tokens 0.33 -> 0.21, 64 0.47 -> 0.33,
  120 0.67 -> 0.47. Hybrid 179 0.61 -> 0.50, 0.90 -> 0.77, 1.33 -> 1.11. The exception is Hybrid 179 around 200 tokens,
  1.23 -> 1.33: the larger chunk buffers leave about 350 MiB less VRAM for experts.
- Quality against the old build: over 256 source tokens after an 8K prompt the mean NLL changed by -0.015 +- 0.038
  (IQ2_XXS) and -0.007 +- 0.028 (Hybrid 179), with 122 and 108 correct next tokens against 123 and 109. FP16 activations
  replace int8 ones, so generated tokens can differ.
- Decode is unchanged within run-to-run noise.

## Mistral 5 Nano fresh-code decode: kernels, expert skipping and MTP (2026-12-21, B580)

Same benchmark as the next section (`bench/mistral5_decode.py --case fresh --tokens 192 --warmup 64 --context 98304`,
IQ2_XXS, the bundled route profile, 14 GiB of expert RAM, no prompt lookup), separately linked B580 kernels on a shared
desktop. Each row is one 576-token run; repeated runs of a build agreed within about 1%.

| Build | Plain tok/s | MTP tok/s |
| --- | ---: | ---: |
| Start of the day | 41.2 | 35.1 |
| Hyper-connection kernels with 1,024 lanes, latent copy for CPU experts by kernel stores | 44.6 | 36.1 |
| + expert skipping (opt-in, `ARCANGEL_MISTRAL5_SKIP=300`: 30% of the routing weight, at most 4 of 10) | 53.4 | 59.2 |
| Hybrid 179 (128 tokens a prompt): no skipping / skipping / skipping + MTP | 18.1 / 28.1 / 24.7 | |

The default build is the second row (44.6, +8%): the kernel changes are exact, expert skipping and MTP are opt-in.
MTP used the standalone Q8_0 head with a one-expert draft, the 4-bit draft head and the 8-bit MTP KV cache (now the
MTP defaults), one guess per check.

Where the time went, from `unitrace -d` over 600 decoded tokens before these changes (ms a token): 4-bit dense
matrix-vector kernels 6.1 (about 250 GB/s), Q8_0 ones including the head 4.1, uploads of experts 7.9 and copy-backs
of released experts 3.1 on the copy engine, routed-expert kernels 2.3, the fused hyper-connection write-and-read
1.5 (23 us a launch with one 128-lane work-group; 5 us with 1,024 lanes). Skipping every expert that is not on the GPU
(a timing bound, not a usable setting) gave 56 tok/s plain and 69 with MTP: about 18 ms of GPU work a token remains.

Expert skipping is an approximation. Quality checks on IQ2_XXS (`ARCANGEL_MISTRAL5_SKIP`):

| Limit | KL vs Hybrid 179 | top-1 vs Hybrid 179 | top-1 vs no skipping | Python tests passed (of 30) |
| --- | ---: | ---: | ---: | ---: |
| 0 (off) | 0.286 | 88.7% | | 19 |
| 0, CPU experts off (rounding only) | 0.287 | 88.7% | 98.2% | 18 |
| 200 | 0.243 | 89.6% | 94.0% | 20 |
| 300 | 0.246 | 89.2% | 91.7% | 18 |
| 400 | 0.266 | 89.3% | | |

The Hybrid 179 reference is six coding prompts, 256 greedy tokens each, teacher-forced; the "no skipping" column
uses four of them at 192 tokens. The tests are 30 small standard-library Python functions with hidden asserts,
greedy, one attempt each.

On IQ2_XXS the teacher-forced numbers move toward Hybrid 179 and the test count stays within noise, but the stronger
model shows the cost. Hybrid 179 itself, same 30 tests:

| Hybrid 179 | Passed (of 30) |
| --- | ---: |
| No skipping (two runs, identical output) | 26 |
| No skipping, CPU experts off (rounding only) | 26 |
| Skip 100, RAM and SSD experts | 19 |
| Skip 300, RAM and SSD experts | 20 |
| Skip 300, SSD experts only (`SKIP_TIER=2`) | 21 |

So skipping stays off by default, and MTP with it (without skipping MTP is slower). The all-4-bit dense path with a 4-bit head
(`ARCANGEL_MISTRAL5_DENSE4_KEEP=none ARCANGEL_MISTRAL5_HEAD4=1`) was 14% faster but clearly worse: KL 0.317,
top-1 87.1%.

Measured and not kept:
- **MTP alone.** Without skipping a two-token check cost 1.7 times a token at 98,304 context, against a 55% acceptance
  rate, and loading the MTP block left 665 MiB less VRAM for experts. Draft experts 2, 4 and 10, a confidence gate on the
  draft and prompt chunk 2048 were all slower than plain decode.
- **A dense decode kernel that issues a row's loads before its dot products** (unroll 2, 4 and 8, 64-160 work-groups):
  identical output, 1-3% slower than the shared kernel. More work-groups for the shared kernel did not help either.
- **Event waits for reused RAM slots** instead of draining the GPU: no measurable change, kept because it waits less.
- **400 extra empty kernels a token** (10 per layer): no measurable change, so launch count is not what limits decode.
- **`ARCANGEL_MISTRAL5_RELEASE_HITS=0`** (no copy-backs, less RAM): 44.0 against 44.5 tok/s.

## Mistral 5 Nano uncached prefill (2026-12-20, B580)

Compared the installed v1.3.0 library (572fe74) and the optimized B580 release build on the same desktop.
These runs preceded the decode scheduling change below. The table includes the first prompt in each mean. Each run starts with an empty sequence.
Expert weights can stay cached. Tokenization and model loading are outside the timer.

| Model | Prompt tokens | Runs per build | Installed tok/s | Optimized tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| IQ2_XXS | 2,048 | 2 | 581.5 | 786.5 | 1.35× |
| IQ2_XXS | 4,096 | 3 | 534.8 | 1,060.5 | 1.98× |
| IQ2_XXS | 8,192 | 2 | 351.8 | 1,036.7 | 2.95× |
| Hybrid 179 (single file) | 4,096 | 2 | 138.2 | 804.2 | 5.82× |

The context capacity was 98,304, with FP16 KV, 12 GiB of pinned expert RAM and the bundled route profile.
Automatic chunks went from 2,048 on IQ2_XXS and 512 on Hybrid 179 to 4,096 for both. The larger chunks
amortize expert reads and uploads. Smaller prompts gain less. With an explicit 8,192-token chunk, IQ2_XXS
reached 1,214 and 1,203 tok/s on 8,192 tokens, leaving only 2,858 MiB for GPU experts. To repeat the 4,096-token case with the same text,
run the following for each library and GGUF.

```sh
git show 6a7d07f:src/mistral5.cpp > /tmp/nano-prefill-input.cpp
ARCANGEL_MISTRAL5_PROFILE=profiles/nano-q4.routes ARCANGEL_MISTRAL5_RAM_MB=12288 \
  python bench/mistral5_prefill.py "$MODEL" --lib "$LIB" --input /tmp/nano-prefill-input.cpp \
  --context 98304 --tokens 4096 --runs 3
```

Chunking and FP16 projections can change generated tokens. In a separate IQ2_XXS check with CPU experts
disabled, we compared the prediction after prefill and after each of the next 31 actual code tokens
(`--check-steps 31 --save-logits scores.npy`). At 4,096 tokens the builds agreed on 31/32 top tokens,
with mean KL from installed to optimized of 0.047. Mean negative log likelihood of the actual next tokens
went from 1.163 to 1.295. At 8,192 tokens they agreed on 27/32, with mean KL 0.198 and loss
4.529 to 4.520. The first predicted token changed at 8,192. These short samples do not establish
quality equivalence.

The optional sparse-boundary check is sensitive to the build. On the default fixture the installed
library measured KL 0.371 and the experimental JIT build 0.249 (limit 0.03). The prefill release build passed with defaults.
The JIT run passed with `ARCANGEL_MISTRAL5_HALF=0`. In a later comparison with a 4,780 MiB GPU expert
budget, the separately linked Nano kernels passed before the decode changes and measured KL 0.065 after
them (0.275 with CPU experts disabled). The final fully linked release passed the default fixture in the
full test run (35 passed, 2 skipped). The variation remains unresolved. See the sparse attention investigation below.

## Mistral 5 Nano fresh-code decode (2026-12-20, B580)

`bench/mistral5_decode.py --case fresh --tokens 192 --warmup 64 --context 98304` generated 576 tokens
across C, Python and Rust with IQ2_XXS, the bundled route profile, no prompt lookup and no MTP.
Rates use total generated tokens divided by total generation time. Expert counts include prompts and warm-up.

CPU experts now run after the resident uploads have been queued and before waiting for a pending SSD read.
The reader also skips zero-initializing buffers that it completely overwrites. With 3,700 MiB configured
for GPU experts, both JIT builds produced identical text hashes on all three prompts at 12 GiB of expert RAM.

| Setting | SSD expert reads | Decode tok/s |
|---|---:|---:|
| Before overlap, 12 GiB | 4,513 | 35.2 / 32.7 |
| Overlap, 12 GiB | 4,513 | 37.0 |
| Overlap, 14 GiB | 2,569 | 39.3 |

The runs were on a shared desktop with some concurrent compilation. Reordering admissions to read directly
into pinned slots changed the cache contents, raised reads to 5,293 and reached 35.9 tok/s. Splitting GPU
slots by profile instead of evenly measured 37.8 against 38.0 tok/s at 13 GiB. Neither change was retained.

The fully linked B580 release build with 14 GiB of expert RAM and automatic GPU sizing generated
576 tokens in 14.284 seconds (40.32 tok/s overall, 40.14 C, 39.54 Python, 41.34 Rust). This is
24.8 ms per token against the 10 ms needed for 100 tok/s. Reproduce with the following command.

```sh
ARCANGEL_MISTRAL5_PROFILE=profiles/nano-q4.routes ARCANGEL_MISTRAL5_RAM_MB=14336 \
  python bench/mistral5_decode.py "$MODEL" --case fresh --plain-only --tokens 192 --warmup 64 --context 98304
```

With separately linked ahead-of-time Nano kernels, the same workload reached 39.8 tok/s. Reducing context capacity to 8,192 gave 40.1 tok/s. Keeping 98,304 capacity and combining
512-token chunks, 8-bit KV and a 4-bit target head gave 41.1 tok/s. The latter changes precision and
gives up large-chunk prefill, so those settings remain optional. A 15 GiB run hit a GPU timeout under
memory pressure. The automatic RAM reserve remains 6 GiB.

## Mistral 5 Nano IQ2_XXS fresh decode: RAM cache shared by routing spread (2026-12-19, B580)

Release build, 8,192 context, chat server, `bench/mistral5_decode.py --case fresh --tokens 192 --warmup 64`
(C, Python and Rust prompts, copy drafting off, 576 generated tokens). Single runs on the shared desktop.

| Setting | SSD reads | tok/s |
| --- | ---: | ---: |
| 12 GiB RAM, equal share per layer (`ARCANGEL_MISTRAL5_BALANCE=0`) | 7,734 | 33.1 / 35.1 |
| 12 GiB RAM, shared by routing spread (default) | 4,279 | 38.8 / 40.0 (JIT), 40.0 / 40.1 (release) |
| 14 GiB RAM (the automatic budget here: available memory minus 6 GiB) | | 43.5 |
| 16 GiB RAM (1.2 GB left free, some swap-in) | | 45.0 |

The three output hashes matched between equal and shared budgets. Each layer keeps two thirds of its equal share,
then the remaining slots go to whichever layer's next profiled expert avoids the most reads per byte
(`src/mistral5_budget.h`).

Hybrid 179 (UD-Q4_K_XL hot experts, IQ2_XXS cold file, two CPU experts, 14 GiB RAM, same benchmark at 128 tokens a
prompt): the hot and cold RAM pools are sized per layer by the same ranking, each slot at its own size.

| Hybrid 179 | tok/s |
| --- | ---: |
| Equal shares, footprint split (`ARCANGEL_MISTRAL5_BALANCE=0`) | 13.5 (12.9 with CPU experts off) |
| Shared by routing spread | 19.4 (16.8 with CPU experts off) |

With CPU experts off the three outputs matched between the two placements. With them on, the hybrid's text already
varied between identical runs: which RAM hits run on the CPU depends on timing, and CPU and GPU round differently.

Copy drafting on Hybrid 179 (256 tokens, plain then copy on the same prompt):

| Request | Plain | Copy drafting |
| --- | ---: | ---: |
| Rename a class, greedy | 21.7 | **52.1** (207 of 210 kept in 4 checks) |
| Rename a class, temperature 0.7 | 21.2 | 45.9 |
| Add a docstring to every method | 19.0 | 22.7 |
| New C function | 20.8 | 22.1 |
| New C function, temperature 0.7 | 19.9 | 21.7 |

Every installer recipe now enables it.

An automatic RAM reserve of 4 GiB instead of 6 GiB gave IQ2_XXS 15.4 GiB here and 43.4 tok/s (the same as 14 GiB), but
free memory fell to 184 MB and the desktop swapped ~1.6 GB, so the reserve stays at 6 GiB.

Measured and not kept:
- **Prefetching predicted SSD experts.** Applying the router of the layer one or two ahead to the current residual
  and asking the page cache for the guessed SSD-only experts (`posix_fadvise`) without waiting: 35.4 against
  37.2 tok/s.
- **CPU experts:** 0 per layer 37.6, 2 (default) 40.0 / 39.5, 3 39.2, 4 37.5 tok/s.
- **Host submission is off the critical path:** adding a 20 us spin to each of the ~375 decode matrix-vector launches
  per token (7.5 ms of host time) slowed decode by ~0.5 ms a token. Fewer launches from the host would not help.
  The GPU, PCIe uploads and SSD reads set the pace. With `ARCANGEL_MISTRAL5_HOSTPROF=1` the routing thread waits
  6-9 ms a token on expert reads.

Where a fresh token's ~25 ms goes: 24 MoE layers route to 10 experts each, and an expert (IQ2_XXS up plus Q2_K
down) is 1.84 MB. Dense weights (4-bit) and the Q8 head stream ~2.7 GB a token, about 6 ms at the card's 456 GB/s.
The rest is waiting for RAM uploads over PCIe and a handful of SSD reads a token, plus per-layer routing round trips. Taking away the
6-9 ms of read waits would leave roughly 50-55 tok/s for fresh text on this machine.

## Mistral 5 Nano IQ2_XXS decode: copy drafting up to 160 tok/s (2026-12-19, B580)

8,192 context, 16-bit KV, prompt chunk 2048, 12 GiB expert RAM, the `nano-q4.routes` profile, through the chat server
(`bench/mistral5_decode.py`, a 128-token warm-up request first, then plain and copy drafting on the same prompt).
JIT development build, single runs on a shared desktop GPU.

| Request (greedy unless noted) | Plain (tok/s) | Copy drafting (tok/s) | Copied |
| --- | ---: | ---: | --- |
| Rename a class, return the whole file | 38.0 | **160.4** | 283 of 296 tokens in 2 checks |
| Add a docstring to every method | 37.8 | 42.9 | 245 of 380 in 13 checks |
| New C function with explanation | 36.1 | 37.1 | 27 of 500 |
| Rename a class, temperature 0.7 (checks of 8 with full logits, earlier build) | 36.7 | 68.4 | 248 of 296 in 37 checks |
| New code, temperature 0.7 | 36.5 | 37.7 | 15 of 400 |

Changes:
- **Greedy checks pick tokens on the GPU** (`Engine::greedy`, `ink_verify_argmax`, `ink_max_greedy_check`): the head runs in
  tiles of 32 rows and returns only token IDs, so a greedy check can hold up to 511 drafted tokens. The first
  greedy step stops copying 1 MB of logits too.
- **A partly kept long check reruns only the recurrent layers.** A check over 8 tokens keeps each DeltaProduct layer's
  input in pinned host memory. Committing a prefix restores the recurrent states and reruns just those mixers over it.
  The attention and indexer caches already hold the prefix. Keeping 64 of 128 now costs 36 ms instead of 380 ms
  (mean next-step KL 0.003 against the full rerun, the same 40 greedy tokens). `ARCANGEL_MISTRAL5_REPLAY=0` restores
  the old path.
- **Copy check sizes:** long copies start at 16 tokens. The first fully kept check jumps to the limit (511), since a file
  rewrite copies hundreds of tokens at once. After any copy breaks off partway, checks grow 4x at a time instead. Starting
  every copy at 511 had made new code slower, and doubling from 16 got only 92 tok/s on the rewrite.
- **Router:** for decode and checks of up to 8 tokens, one work-group per expert row computes the dot product, the
  sigmoid and the biased selection score in a single kernel.
- **Eviction:** RAM-tier experts loaded from the routing profile are evicted least popular first, and protected hot entries
  are compared by hit count before age.
- **The `nano-xxs` installer enables copy drafting** (`ARCANGEL_SPEC=copy`).

What a check costs on fresh text (greedy, 8k context, IQ2_XXS):

| Tokens in the check | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 30 | 45 | 69 | 120 | 202 | 319 | 513 | 824 |

**Why fresh decode stays near 36 tok/s.** Each token routes to its own experts, and about a quarter of the routed
visits come from RAM or the SSD. Visits per token: ~74% VRAM, ~22% RAM (half computed on the CPU, half uploaded), and
~4% SSD (~12 reads of ~1.4 MB). With the phases serialized (`ARCANGEL_MISTRAL5_PROF=1`), the dense path is ~17 ms per
token (connections 3.8, DeltaProduct 5.9, shared FFN 2.4, head 2.1). Experts take 13–35 ms, and up to 23 ms of that is
waiting on SSD reads. With O_DIRECT, 700 KB random reads on this 90%-full drive top out at 3.4 GB/s (0.5 ms each at
queue depth 1).

A check therefore costs ~12 ms per token even at 16 tokens, and MTP drafting (head from the IQ2_M file) gains at most
~12% (K=1, 0.88 acceptance). More VRAM for experts (chunk 512: +800 MiB) did not change decode speed. A 15 GiB RAM tier
made decode ~10% faster, but it pushed the desktop into swap first. Faster Level Zero submission
(`SYCL_UR_USE_LEVEL_ZERO_V2`, driver in-order lists) made no difference: a microbenchmark puts submission at ~3 us a
launch, ~4 ms of a token's ~1,400 launches.

Later experiments are described below. Fewer launches per layer remain a possible route to faster fresh decode.

## Mistral 5 Nano sampled copies and quantized caches (2026-12-19, B580)

The shared B580 ran IQ2_XXS with 12 GiB expert RAM and the bundled route profile. The measurements are single JIT
runs. The server benchmark used 8,192 context capacity and a 64-token warm-up. With temperature 0.7, the class rename
went from 36.6 tok/s without copy drafting to **116.1 tok/s** with it. Both runs produced the same visible text in
this seed. The earlier 8-token checks reached 68.4 tok/s. Longer checks keep the full logits for sampling, unlike
greedy checks, and can temporarily use over 1 GiB of host memory for 512 rows and replay inputs. With MTP enabled,
preparing the MTP cache in a batched embedding and normalization pass raised the same sampled rewrite from 45.9 to
110.6 tok/s in a pair of runs. Both returned the same visible text. The final AOT release build reached 109.7 tok/s on that sampled
rewrite with MTP enabled, against 35.2 tok/s without copy drafting. Its fresh-code run with MTP reached 32.5 tok/s.

With the IQ2_M MTP block, a separate 4-bit output head covering the first 65,536 token IDs reduced the measured
one-token draft from 8.61 ms to 5.90 ms and improved fresh greedy decode from 40.8 to 42.8 tok/s. A two-token draft
was about 45 tok/s in both runs with the raw-engine prompt. With the server template on a fresh-code prompt, MTP
reached 30.6 / 27.5 / 24.8 tok/s for draft lengths 1 / 2 / 3, compared with roughly 36 tok/s without MTP. MTP now
defaults to one proposal, and can still slow generation. The target retains its original output head. A 700 MiB MTP expert cache reduced
some draft cost but slowed target verification, so it was not retained. The optional 8-bit MTP KV cache produced 31 of the same 32 proposals as FP16 after a 4,100-token prompt,
including the sparse attention path. All acceptance decisions and generated tokens matched. This is a small test.

With 98,304 context capacity, the 8-bit target KV cache using a scale per 32 values gave the expert cache 4,331 MiB
instead of 3,941 MiB in these runs. In four short teacher-forced prompts, the 8-bit and FP16 caches agreed on all 128
top tokens and had mean KL 0.0005. On a 4,096-token prompt, the final-position KL was 0.000064 and the top token
matched. These are limited tests, not a broad quality evaluation. An additional stress
prompt exposed substantial differences between batched prefill and token-at-a-time processing, including with the
existing FP16 cache. At the same final position, one AOT FP16 run had KL 0.08 and a JIT 8-bit run had KL 0.21,
above the test's 0.03 threshold. The earlier FP16 build also failed on this input. To reproduce, run the opt-in
`test_prefill_sparse_boundary` with `ARCANGEL_TEST_NANO_BOUNDARY=tests/fixtures/mistral5_boundary_stress.txt`.

Investigated 2026-12-20 (IQ2_XXS, FP16 KV, prefix 2,048 then up to 250 more tokens). The gap is not a batching
offset. It appears only past the 2,048-key dense limit, where the indexer keeps the top 2,048 keys, and only at some
positions: with CPU experts off, KL against token-at-a-time stepping was 0.011 or less at 15 of the 18 positions in
2,104-2,121, with spikes of 0.66 at position 2,112 and 0.19 at 2,120. Before 2,048 (positions 1,500-1,984) it was 0.002 or less. Dumping
the selected keys at position 2,112 showed the sets already differ in layer 7, where one swapped pair was
1.6e-6 of the top score apart, and layers 17-36 then differ more. In layer 22 more than 65 keys scored exactly 0
after the ReLU, so which of them are kept follows from the index tie-break and from which keys land on zero.
The noise is not specific to batching: two token-at-a-time runs that differ only in CPU-expert rounding
(2 CPU experts against 0) gave KL 0.43 at the same position. Across 83 positions between 2,049 and 2,297, batch against
stepping and CPU-expert noise had similar spreads. On the default fixture the mean KL was 0.118 and 0.118, and the
90th percentile 0.26 and 0.26. On the stress fixture the means were 0.025 and 0.042. Between 13% and 31% of positions exceed
0.03, in both comparisons, so the 0.03 test only holds at its fixed position. Not checked: the sparse path against an
independent implementation past 2,048 tokens.
The 8-bit target cache is experimental and remains off by default. Full 96K prompts are untested.

The existing `ARCANGEL_MISTRAL5_HEAD4=1` option quantizes the target output head and freed about 390 MiB more expert
VRAM at 96K capacity. Against the FP16-KV, Q8-head reference on the same four short prompts it had mean KL 0.0019 and
127/128 top-token agreement. A single fresh-code run with CPU experts off reached 34.1 tok/s. It changes target output,
and this test did not establish a speed gain over the normal configuration, so it remains off by default.

Use `ARCANGEL_MISTRAL5_DRAFT4=1` for the separate MTP draft head, `ARCANGEL_MISTRAL5_MTP_KV8=1` for its 8-bit cache,
and `ARCANGEL_MISTRAL5_KV8=1` for the target's cache. The target cache can change outputs. MTP changes only draft
proposals, which the target verifies. `bench/mistral5_mtp.py` measures plain generation and MTP draft/check timing.
`bench/mistral5_kv_quality.py` compares the two cache modes on teacher-forced tokens.

## Mistral 5 Nano IQ2_XXS prefill on B580 (2026-12-19)

The 12 GB B580 shared the desktop. The engine used 98,304 context capacity, 16-bit KV, a 12 GiB
expert RAM budget and oneMKL. Input was the same code review prompt with the source of
`src/mistral5.cpp` from `6a7d07f`. The benchmark restores the empty sequence before each pass.
Model loading and tokenization are excluded. The first run includes any first-use kernel costs.

| Tokens | 6a7d07f first / second (tok/s) | Optimized JIT first / second (tok/s) | Final-position KL vs 6a7d07f |
| ---: | ---: | ---: | ---: |
| 2,048 | 156 / 164 | 577 / 590 | 0.00471 |
| 4,096 | 131 / 132 | 526 / 538 | 0.00031 |

Both next-token choices matched. These are two positions, not a model-wide quality evaluation.
The original 1,024-token `iqbench/prefill.py` prompt measured 424 / 447 tok/s at 8K capacity.
Prompt length matters because reading a larger chunk amortizes expert transfers. Past position 4,096
the indexer and attention use the sparse gather path. Full-length 96K prompts remain untested.

The `nano-xxs` installer now supplies the existing routing profile. It places different weights
in VRAM and RAM, then streams misses in three banks while resident experts run. Large expert
groups use int8 XMX. The mixer uses subgroup reductions, and the router and tiled attention
use FP32 oneMKL products with a causal or indexer-selected mask.

```sh
git show 6a7d07f:src/mistral5.cpp > /tmp/nano-input.cpp
export ARCANGEL_MISTRAL5_PROFILE="$PWD/profiles/nano-q4.routes" ARCANGEL_MISTRAL5_RAM_MB=12288
python bench/mistral5_prefill.py /path/to/model-IQ2_XXS.gguf --input /tmp/nano-input.cpp --context 98304 --tokens 4096
```

## Mistral 5 Nano hybrid with 179 Q4 experts (2026-12-18, B580)

With a fixed 16 GiB RAM cache, a 44-token prompt and 96 greedy steps, extending CPU offload to
MXFP4 improved fresh decode at 8,192 context from 13.97 / 13.99 / 13.81 to 15.34 / 14.97 / 15.12 tok/s
in three paired runs. At 98,304 capacity one pair rose from 12.94 to 14.02 tok/s on the same short prompt.
The final 8k pair took 1.75 and 1.76 seconds for prefill. Cache sizes differ from the automatic run below.
On a fixed 64-token continuation, CPU offload agreed on 63 top choices with mean KL 0.00049 against the
prior hybrid. Different rounding can change greedy text.

In the last two profiled fresh windows uploads occupied 19–21 ms/token at 8k and 23 ms at 98k.
Expert computation occupied about 14 ms. Profiling adds overhead. Staging up to two RAM experts per
layer from previous-token choices gave 13.66 versus 13.97 tok/s. Using the next router on the current
residual predicted 73.7% of selections but gave 12.73 versus 13.99 tok/s, or 13.50 versus 14.97 with
MXFP4 CPU offload. These implementations waited for speculative copies before the next layer.
Both staging experiments were removed.

Retested the Q4 / IQ2_XXS hybrid on the later build with 4-bit dense weights and two CPU experts per layer.
At 8,192 context and 16-bit KV, a new 44-token coding prompt followed by 256 greedy steps decoded at
16.76 tok/s. A 1,024-token prompt processed at 120.7 tok/s with a 512-token chunk. The expert caches were
about 5.7 GiB in VRAM and 17–18 GiB in pinned RAM. These are single runs.

On the same four teacher-forced coding prompts used in the earlier comparison, mean KL against the saved
Q4 reference was 0.117 and top-1 agreement 87.3%. With Q8 dense weights and CPU experts disabled, they
were 0.106 and 87.7%. The current Q4 path with Q8 dense weights also differed from the saved reference
(mean KL 0.0081 and 96.7% top-1). The earlier hybrid result was 0.055 KL and 90.4% top-1. The reason for
the change has not been isolated, so comparisons across builds need caution.

A temporary server at 98,304 context successfully returned a requested `read` tool call. Its 81-token
prompt and 31-token response ran at 3.21 tok/s on that first request. The server used about 4.5 GiB expert
VRAM and 17.9 GiB pinned expert RAM. Long-context prefill, sustained generation and a complete OpenCode
session have not been tested for this configuration.

Measured on the Arc B580 (20 Xe2 cores, 128 KB shared local memory per core, SIMD16 sub-groups, ~456 GB/s),
oneAPI 2026.0, Unsloth UD-Q2_K_XL. Run-to-run noise is about ±10% on short runs: use >= 32 decode tokens or
>= 2k prompt tokens and repeat before trusting a difference. Correctness gate for every change:
`test-forward MODEL ref/p1 prefill` (and `graph` for decode) must report MATCH with KL in the 0.001-0.002 range.

Development build (kernel work): a JIT build with a shared `inkcore`, one device image per kernel and a persistent
kernel cache rebuilds in ~50 s after a change to one source (~85 s after a shared header) and compiles the changed
kernels on first use in seconds; the release (AOT, static) build takes ~17 min for three test programs, because each
executable re-ran the whole device compile. Same results and speed as the AOT build (test-forward KL identical,
decode 11.97 ms/token). Release numbers still come from the AOT build.

```
cmake -S . -B build-dev -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DINK_MKL=ON \
      -DINK_AOT=OFF -DINK_CORE_SHARED=ON -DCMAKE_CXX_FLAGS="-fsycl-device-code-split=per_kernel"
ninja -C build-dev -j4 bench-decode test-forward test-verify
export SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR=$HOME/.cache/arcangel-dev-jit
```

## Mistral 5 Nano: prefill 35 -> 210 tok/s, decode 39 -> 45 fresh / 50 warm (2026-12-18 late, B580)

IQ2_XXS, `iqbench/bench.py` (fresh = a new prompt, 256 tokens) and `prefill.py` (1024 tokens), engine defaults.
The GPU is shared with the desktop: single runs swing ~±5%.

| Step (cumulative) | Prefill 1024 (tok/s) | Warm / fresh decode (tok/s) |
| --- | ---: | ---: |
| Start (chunk 16, per-token experts in prefill) | 35 | 35.7 / 32.6 |
| Int8 XMX dense GEMM for chunks (`k_xmm8<Q8_0R>`, from 8 tokens: `ARCANGEL_Q8R_XMM_MIN`) | 44 | |
| Prompt chunks of 512 (`ARCANGEL_MISTRAL5_CHUNK`, max 1024) | 75 | |
| Prefill experts: multi-token DP4A per expert (`expert_tokens`), no RAM release while reading a prompt | 203 | |
| Pinned routing buffers (the route read-back no longer blocks the host) | | 36.5 / 33.9 |
| Routing thread: routes read back at layer start, uploads on a copy queue overlap the mixer | | 43.2 / 39.0 |
| Dense Q8_0 -> IQ4_XS at load except latent / gate / alpha / beta / indexer / output projections (`ARCANGEL_MISTRAL5_DENSE4`) | 211 | ~50 / ~41 |
| Fused 4-bit matvec: activation rounding inside the kernel, nibble-pair table in local memory, segments | | ~52 / ~42 |
| CPU computes up to 2 RAM-resident missed experts a layer (`ARCANGEL_MISTRAL5_CPU_EXPERTS`) | | 50.3 / 44.9 |

Quality (teacher-forced KL against UD-Q4_K_XL, `quality/quality.py`, 4 prompts x 128 tokens):

| Dense weights | Mean KL | Median-of-medians | Top-1 |
| --- | ---: | ---: | ---: |
| Q8_0 (`ARCANGEL_MISTRAL5_DENSE4=0`) | 0.551 | 0.116 | 73.2% |
| All 4-bit (`ARCANGEL_MISTRAL5_DENSE4_KEEP=`) | 0.609 | 0.132 | 71.7% |
| 4-bit, q / k / v kept Q8 | 0.611 | 0.149 | 71.9% |
| 4-bit, the small matrices kept Q8 (default) | 0.565 | 0.136 | 74.2% |

CPU experts change no quality (0.608 against 0.609 all 4-bit). `tests.test_mistral5` against llama.cpp's IQ2_XXS
dumps (per-step KL < 0.03) passes with the defaults.

Findings:
- **Decode is bound by dense bytes, then by small kernels.** Running one op twice (same output) measured the
  DeltaProduct q / k / v / gate projections at ~4.3 ms of a 23 ms token (~370 GB/s), the hyper-connection reads at
  ~1 ms, router and latent projection at ~0 (hidden). After 4-bit dense a warm token reads ~3 GB (~7.5 ms) but takes
  ~19-20 ms: ~1,400 kernel launches and ~240 copies a token (counted with `SYCL_UR_TRACE=2`), and the per-layer host
  round trip for routing.
- **IQ4_XSR decode is ALU-bound.** qwen4's per-byte global table lookups gave ~300 GB/s against 383 for Q8_0R; a
  256-entry table of nibble pairs in local memory and 64 persistent work-groups (`ARCANGEL_DENSE_GROUPS`) bring the
  fused kernel to ~320 GB/s at 1 token and ~2x the separate kernels at 2-4 tokens (checks). For Q8_0R the separate
  quantize + matvec stays faster at 1 token, so only 4-bit matrices use the fused kernel (`ARCANGEL_DENSE_FUSED=0`).
- **CPU experts** (`CpuExperts`, AVX2, int8 activations per 32 as the GPU's): ~100 us an expert on 6 threads, ALU-bound
  (the CPU runs in the power-saver profile; SMT threads do not help). The routing thread claims the coldest
  RAM-resident misses of a layer (weight 0 in the GPU's mixture; the result is added in the combine kernel).
  1 / 2 / 4 a layer: 2 is best; 4 puts the CPU on the critical path. The old float path (`ARCANGEL_MISTRAL5_CPU`)
  took ~2 ms an expert.
- **Drafting after these changes** (`spec.py`, copy + MTP head from the IQ2_M file): copy drafting reaches ~68 tok/s
  on a code edit (all 8 drafted tokens accepted), ~50 on new code. MTP still does not pay: a 2-token check costs
  ~32-38 ms against ~22 for a plain step (1.5x; qwen4 is at 1.34x), with 61-66% acceptance. 8-token checks cost
  ~80-100 ms (~4x a step): expert misses grow with the tokens.
- Host diagnostics: `ARCANGEL_MISTRAL5_HOSTPROF=1` (wall, blocked, routing-thread joins, CPU expert time a token),
  `ARCANGEL_MISTRAL5_TIMELINE=1` with `ARCANGEL_QUEUE_PROFILING=1` (per-layer GPU timestamps; profiling makes decode
  ~2x slower, so only relative numbers mean anything), `ARCANGEL_MISTRAL5_PROF=2` (prefill phases),
  `ARCANGEL_MISTRAL5_PREDICT=1+n` (how well layer il's residual predicts layer il + n's experts: exact for n = 0,
  74% for 1, 66% for 2). Switches: `ARCANGEL_MISTRAL5_EARLY_ROUTE`, `ARCANGEL_MISTRAL5_COPY_QUEUE`,
  `ARCANGEL_MISTRAL5_ASYNC_ROUTE` (all default 1), `ARCANGEL_MISTRAL5_DRAFT_VOCAB` (MTP head rows, default 65,536:
  Tekken ids follow merge rank, the first 65,536 cover ~92% of tokens).

Rejected / not yet: SMT threads for the CPU experts; more than 2 CPU experts a layer; the fused kernel for Q8_0R;
keeping q / k / v at Q8 (no quality gained). Next: fewer launches a layer (combine + norm + project_out + add, the
hyper-connection reads and writes), checks that scale (the CPU path for 2-8 token checks, cheaper uploads).

## Mistral 5 Nano: larger quants on 12 GB + 31 GB (2026-12-18 night, B580)

Same bench and quality harness as below (fresh = a new prompt decoded for 256 tokens; KL teacher-forced against
UD-Q4_K_XL on 4 coding prompts x 128 tokens). The MXFP4 experts now run on a DP4A kernel (per-byte nibble pair from
a local-memory table; llama.cpp KL <= 0.0007). Batched decode launches one group per (up, down) format, so hot and
cold experts of a layer write one rank-ordered output through a slot map.

| Weights | Mean KL | Median-of-medians | Top-1 | Fresh / warm / cold (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XXS | 0.55 | 0.12 | 73% | 31.1 / 34.6 / 27 |
| Hybrid, 51 hot experts a layer | 0.22 | 0.029 | 83% | 17.6 / 17.9 / 11.0 |
| Hybrid, 102 hot | 0.13 | 0.016 | 86% | 16.4 / 14.8 / 13.8 |
| Hybrid, 179 hot | 0.055 | 0.005 | 90% | 14.2 / 12.6 / 11.7 |
| UD-Q4_K_XL | 0 | 0 | 100% | 12.3 / 12.5 / 10.2 (6.5 before the MXFP4 kernel) |

Hybrid = `ARCANGEL_MISTRAL5_COLD=<IQ2_XXS.gguf>` with the Q4 as the model and a routing profile
(`ARCANGEL_MISTRAL5_PROFILE`, traced on the Q4 over 8 prompts unrelated to the quality prompts): the most routed
experts of each layer come from the Q4 (MXFP4, 3.4 MB), the rest from IQ2_XXS (1.6 MB); VRAM and RAM split by
footprint. In-sample, 51 / 102 / 179 hot experts covered 49 / 68 / 85% of selections.

Why it tops out near 17: about a third of visits are RAM -> GPU uploads, now of 3.4 MB MXFP4 experts (~14 GB/s),
and with ~19 GB of pinned RAM 1-5% still come from the SSD. Quality per byte is the hybrid's strength (51 hot
experts take 60% of IQ2_XXS's KL gap away for ~3 GB more weights), speed is not.

One GPU job timeout (engine reset, a prefill hung in the routing read-back) happened in the first 102-hot quality
run, with the system at ~200 MB free and swapping. Two reruns of the same case and every other run were clean;
the cause is not known.

## Mistral 5 Nano decode: 9.6 -> 31-33 tok/s (2026-12-18 evening, B580)

31 GiB DDR4, Ryzen 5 5600X, Gen4 NVMe; 8,192 context, 16-bit K/V, MTP off. `iqbench/bench.py`: a 55-token
prompt decoded 64 greedy tokens, decoded again after a restore ("warm"), then a different 44-token prompt decoded
for 256 tokens ("fresh"; the honest number). The 30 tok/s goal is measured on fresh.

| Step (cumulative) | Weights | Fresh / warm decode (tok/s) |
| --- | --- | ---: |
| Start: CPU=4, hot cache, 12 GiB RAM | IQ2_M | ~9 / 9.6 |
| Dense Q8_0 -> Q8_0R planes, DP4A with int8 activations | IQ2_M | ~13 / 14.3 |
| CPU experts off; GPU hits run first; no queue drain on host-slot reuse | IQ2_M | 16.8 / 17.5 |
| Fused q/k/v/gate/alpha/beta and connection + norm | IQ2_M | (+1 ms) |
| Q2_K decoder; switch to AtomicChat IQ2_XXS | IQ2_XXS | 19.1 / 22.3 |
| Batched expert launches (3 a layer instead of 30) | IQ2_XXS | no change (bit-identical) |
| Startup RAM preload + 20 GiB RAM | IQ2_XXS | 25.0 / 26.9 |
| DP4A expert kernel (IQ2_XXS / Q2_K, int8 activations, fused activation) | IQ2_XXS | **33.0 / 35.8** |
| Defaults: auto RAM (16-17 GiB here), release hot GPU experts' RAM slots | IQ2_XXS | **31.1-31.7 / 34.6** |

Server (`iqbench/api2.sh`, defaults, 256-token answers): 33.1 tok/s first request, 33.5 on a different prompt,
36.6 on an exact repeat.

**Quality.** Teacher-forced against UD-Q4_K_XL on 4 coding prompts x 128 tokens (`quality/quality.py`):
IQ2_XXS mean KL 0.55, median-of-medians 0.12, top-1 73%. IQ2_M scores 1.17, 0.37 and 64%. All three files match
llama.cpp's CPU logits in ArcAngel (4 greedy steps, KL <= 0.0006; IQ2_M improved from 0.0014 once the dense
activations were rounded the way llama.cpp's q8_0 dot product rounds them).

What each finding was:
- **Dense matrices ran at ~100 GB/s.** The 34-byte Q8_0 blocks went through the generic float decoder. Repacked into
  aligned int8 rows + f16 scale planes on load, they run on qwen4's DP4A kernel: delta 24.3 -> 7.4 ms a token,
  dense FFN 12.3 -> 3.6, head 8.5 -> 2.2.
- **The CPU expert path stopped paying off** once the GPU got faster. Waiting for 2-bit codebook experts on 6 Zen 3
  cores took ~20 ms a token (ALU-bound: ~50 experts x 6.3M weights).
- **A queue drain hid in host-slot reuse.** Every SSD miss reused an LRU RAM slot whose last-use mark was never seen
  as drained, so it waited for the whole GPU queue. The per-layer routing sync now marks the slots drained.
- **Experts were ordered by id.** One SSD miss stalled the GPU hits queued behind it. Now GPU-resident experts run
  first, then RAM uploads, then SSD reads, which start at the beginning of the layer.
- **Most of the remaining expert time was SSD read waits** (35 a token, ~11%, 20-40 ms). Compulsory misses on a new
  prompt dominate, so the RAM cache is filled at startup.
- **The generic IQ2_XXS kernel ran at ~37 GB/s.** Measured by skipping the uploads (timing only): 12.3 ms of compute
  for ~450 MB a token. The DP4A kernel keeps the codebook in local memory, uses signed-byte DP4A with 8 lanes a row
  on the 768-wide up matrices, quantizes the down input once per expert with the activation fused, and handles the
  Q2_K downs.
- **An inclusive RAM cache wastes the GPU's share.** A fully exclusive one dropped evicted GPU experts back to the
  SSD (12 tok/s). Releasing only hot GPU experts (decayed count >= 3), with copy-back on eviction, cut SSD reads by
  31% at 16 GiB: 29.9 -> 31.1 tok/s fresh. Thresholds 1 / 2 / 4 / 8 gave 28.1 / 30.2 / 30.8 / 30.1.

Measured and rejected: zero-copy reads of rarely routed experts (28.7 vs 29.6 at 16 GiB), MTP (40% acceptance
earlier: slower), 4-bit dense (±3% before these changes; llama.cpp KL up to 0.029).

Simulating the logged routes (`ARCANGEL_MISTRAL5_ROUTES`, 384 tokens) gives per-layer GPU hit rates for
LRU / decayed-LFU / optimal of 71 / 75 / 84% at 90 slots and 83 / 86 / 90% at 160. Capacity mattered more than
policy, which favoured the smaller IQ2_XXS experts (1.6 vs 2.1 MB).

Where a fresh token goes now (profiled, IQ2_XXS, 20 GiB): experts ~12 ms (uploads ~8 of it, SSD ~2.5),
DeltaProduct 6.5, dense FFN / shared expert 3.7, connections 2.5, routing sync 2.2, head 2.1, attention 1.3. Next
candidates: overlapping uploads with the previous layer (needs a routing predictor; qwen4 measured 61% recall),
more VRAM for experts, and fewer host syncs.

## Mistral 5 Nano on a B580 (2026-12-18)

Unsloth UD-Q4_K_XL, 8,192 context, 16-bit KV, 16-token chunks, MTP off, 8 GiB host expert cache,
about 4.2 GiB expert VRAM. The first shard was on NVMe and the smaller 3.6 GiB shard on tmpfs.
The native calibration request used 91 code-review prompt tokens and 8 generated tokens. Mixed mode
kept the 102 most selected experts per routed layer in MXFP4 and packed the remaining 410 into Q2_0
on demand. They accounted for 57% of the mixed run's routed selections, including the repeat.

| Six readers, greedy API | First prompt (38 tokens) | First decode | Exact repeat decode |
| --- | ---: | ---: | ---: |
| Native MXFP4 | 9.76 s | 4.62 tok/s | 5.64 tok/s |
| Mixed, CPU packing | 46.04 s | 0.56 tok/s | 8.20 tok/s |
| Mixed, GPU packing | 8.90 s | 5.09 tok/s | 8.12 tok/s |

The test asked for the output of `print(sum(i*i for i in range(5)))`. All returned 30. Native generated
39 tokens and mixed generated 47 including reasoning. Each first request used a fresh engine. The repeat
reused its prompt and cached experts. This short smoke test does not establish general quality or sustained
throughput. Native finished the first request in 18.21 s and GPU-packed mixed in 18.13 s.

With the expert VRAM budget fixed at 3,072 MiB, six readers reduced prefill from 14.04 s to 8.97 and
9.01 s across two runs. All three GPU-packed runs had identical logits hashes over 32 greedy steps.
CPU and GPU packing chose the same 32 tokens but differed numerically (mean KL 0.00036, peak 0.00252,
CPU as reference). The in-order GPU queue reuses one staging buffer. On the CPU, workers read distinct
experts ahead while the inference thread retains exclusive ownership of cache eviction and GPU submission.
See [Nano setup](docs/mistral5.md) for the runtime switches.

## Where things stand (2026-12-01, Arc B580)

Through the server, temperature 1, 96k context, 4-bit KV. "Default" is the full-VRAM setup as installed: copy
drafting + the DFlash2 draft model (see [DFlash2 drafter](#dflash2-drafter-2026-11-28)).

| | llama.cpp Vulkan + DSpark | full VRAM (Q2_K_XL), default | full VRAM, speculative decoding off | offload (Q4_K_XL), speculative decoding off |
|---|---|---|---|---|
| six coding requests x 2 seeds | | 103 tok/s | 65 tok/s | |
| generation, short context (new code) | 33-38 tok/s | 90 | 67 | 44 |
| generation at 4k / 12k / 30k / 90k (new code) | ~18 at 30k | 75 / 74 / 71 / 52 | 65 / 63 / 58 / 46 | 41 at 30k |
| file rewrites (copy-heavy edits) | | ~140 | 65 | |
| prompt 4k / 16k / 32k / 90k | ~225 at 4k | 984 / 943 / 883 / 705 | (same) | 609 / 590 at 4k / 16k |
| context | 32k (drafter) / 64k | 96k | 96k | 96k |

Offload (Q4_K_XL) with speculative decoding, on by default there since 2026-11-30 (greedy through the server, so not
the same conditions as the table): prose 51.4 tok/s, new code 59.3 (49.6 after a 55k prompt), a file rewrite 87.0
(65.0 after 55k); prompt reading 4.4 s for 2k tokens, 107 s for 55k. See [Offload: speculative
decoding](#offload-speculative-decoding-2026-11-30--12-01).

Arc Pro B70 (a user's report, issue #13, UD-Q4_K_XL, 8-bit KV, nightly 2026-12-02): one card 119.5 tok/s on code,
83.4 on short prose, 1,220 tok/s prompt (512k); two cards (tensor parallel, experimental) 154.8 / 93.0 / 1,680, the
same at 1M. See [Two cards](#two-cards-tensor-parallel-2026-11-30--12-01).

Speculative decoding since this table (greedy, not the same conditions): edits ~265 tok/s, new code ~160, after an
87k prompt 73-86. See [Speculative checks and policy](#speculative-checks-and-policy-2026-12-03-b580).

Other GPUs (contributor reports): Arc Pro B60 51 tok/s full VRAM (Q4_K_XL, 256k), 35 tok/s offload (1M);
Arc 140V (Lunar Lake) 21 tok/s, 226 tok/s prompt (Q4_K_M, 32k). See the README.

## Qwen4-35B-A3B Q4: prompt reading +30%, CPU wait (2026-12-05 evening, B580)

Server, UD-Q4_K_XL, 96k context, 4-bit K/V, nightly 15cb67c against this change on the same day (`bench/sbench.py`
warm; `bench/depth.py` seeds 1 and 2, mean):

| | before | after |
|---|---|---|
| short / code / edit (tok/s) | 82 / 100 / 142 | 83 / 110 / 147 |
| new code after 4k / 30k / 90k | 93 / 86 / 78 | 98 / 89 / 78 |
| prompt reading at 4k / 30k / 90k | 1,045 / 1,075 / 1,074 | 1,348 / 1,424 / 1,436 |
| 2-token check (`bench-qwen4`, code prompt) | 17.1-17.7 ms | 16.4-17.0 ms |

Prompt reading:
- **A copy queue waiting on the compute queue's event** (a barrier: the staging buffer the next layer's experts go
  into was read two layers ago) slowed the next kernel on the compute queue by ~6 ms a layer (Level Zero; whichever
  kernel came next: the hc norm, or DeltaNet when moved). The barrier event is now created before the layer's
  attention is queued and the host waits for it (the MoE waits on the host each layer anyway), then queues the copies
  with no dependency: +10.6% at 4k.
- **4096-token chunks** when lending can hold them (the lent slots carry the scratch, the cache keeps 86-87 slots;
  29 lent instead of 19): +8-9% at 8k / 16k; 8192 only +2% more with 90 MB left. At 2048, streaming the ~188
  uncached experts a layer over PCIe (~14.7 GB a chunk) takes ~1.1 s of a ~1.3 s chunk: the wall was the link.
- **Prompt attention on XMX** (`attend_sx`): the per-query key lists (2052 keys past 2k) rule out tiles shared
  between queries; a query's 8 heads are the 8 rows. Two sub-groups split the 256 dims (partial scores added through
  local memory), K / V rows unpacked 16 dims at a time into f16 rows (B column-major for K, row-major for V), 256
  registers: 1042 -> 790 ms a 4096 chunk in list mode, 288 -> 222 dense; relative error 1e-4 against the scalar kernel.
  One sub-group a pair 880 ms; packed B tiles built by shuffles 1660; 128 registers (spills) 1870.

Where a 4096-token chunk goes now: attention ~0.9 s (per-query K/V gather and unpacking), MoE 0.69, hc 0.42, DeltaNet
0.41, the MTP block's prompt pass ~0.36 (its MoE reads uncached experts, 28 ms a 512 rows). Next: K / V shared
between neighbouring queries (their selected blocks overlap).

Decode (CPU wait): the CPU's experts two rows at a time (gate with up, two down rows: bit-identical, the min / offset
terms kept in their own accumulators; folding them in moved KL 0.0086 -> 0.0105 through routing flips); the deferred
handoff (the add kernel queued behind a host-signaled Level Zero event, `HostEvents`; the next layer's kernels queued
before the CPU computes; the GPU resumes ~4 us after the signal); the router's miss ranking among the misses only,
plain logit loads after the acquire fence, the cache entries loaded at kernel start. The CPU's part is ~95 us a
layer for ~1.9 experts at T=2, ALU-bound (as fast from L3) on a machine in the power-saver profile (no boost); ~1.7 ms
a check stays exposed. Tried: fills on an out-of-order queue (slower), admitting by score against the victim, cache
decay 0.99 (prose +7%, edit -2%), hc down split by stream (bit-exact: 2x slower, the 32-value norm chain; rounded:
-0.14 ms, no end-to-end gain). Any rounding change flips near-tie routing (engine-to-engine KL ~0.01 a step), so
kernels were checked against the old ones on the same input.

## Qwen4-35B-A3B Q4: decode ~2x (2026-12-05, B580)

UD-Q4_K_XL, 96k context, 4-bit K/V; 86 cache slots of 256 (Q2 fits 129). Baseline 2026-12-04: server short / code /
edit 49 / 52 / 68 tok/s, new code after 4k / 30k / 90k 45 / 43 / 39; `bench-qwen4` on the code prompt 22.2 ms a token.

| | before | after |
|---|---|---|
| server, short / code / edit (tok/s) | 49 / 52 / 68 | 81 / 101 / 145 |
| server, new code after 4k / 30k / 90k | 45 / 43 / 39 | 86 / 79 / 76 |
| plain decode, code prompt (`bench-qwen4`) | 22.2 ms | 13.1 ms |
| 2-token check / MTP draft | ~37 ms (4 tokens) / 2.5 ms | 17.5 ms / 1.3 ms |
| Q2 server, short / code / edit; after 4k / 30k / 90k | 83 / 107 / 148; 77 / 73 / 70 | 92 / 118 / 164; 98 / 92 / 83 |

What it took, in the order found:
- **Raw K-quant experts read in scattered loads.** With every expert a hit, a token was still 17.3 ms: the down
  (Q5_K / Q6_K) and gate-up (Q4_K / Q5_K) kernels decoded 32-value blocks with 2- and 4-byte loads. Repacked at load
  into planes (Q4_KE / Q5_KE: 16 nibble bytes a block + high bits + the 16-byte superblock header; Q6_KE: the Q6_KP
  planes per expert matrix; the same bytes): down 4.96 -> 1.03 ms, gate-up 3.2 -> 1.77, all-hit token 12.2 ms.
- **Misses over PCIe in 4-byte loads** ran at ~8 GB/s: 16-byte loads, 20.5 -> 15.3 ms a token.
- **The misses on the CPU.** 10-12% of a token's experts miss (~38 a token, ~140 a 4-token check), and they already
  moved at the link's ~14-16 GB/s; a 4-token check spent 22 ms on them. The CPU reads RAM at ~45 GB/s: the router
  kernel writes the missing experts and the activations to pinned memory and a flag (system-scope fence) the host
  spins on; 6 threads compute them (AVX2, activations int8 per 32 with exact float sums, as the GPU's; per 256 cost
  KL 0.013) while the GPU runs the cached ones; a small kernel adds them. The best-scored miss of each layer is
  admitted and copied in afterwards on a copy engine (computing it on the GPU from PCIe as well was slower, and
  admitting every miss read each one twice). CPU kernels: compile-time token count (accumulators in registers) 1.5x,
  the scales once per superblock.
- **The n-gram table on a 32 GB machine.** 20.4 GB of pinned experts leave little page cache for the 11.5 GB table:
  runs swung 15.7-22.8 ms a token. `MADV_RANDOM` + a `MADV_WILLNEED` for every row's page first: steady.
- **Drafts:** the MTP block's experts device-managed and its MoE on the fused path (0.86 -> 0.37 ms); its head on the
  first 98,304 ids + the control tokens (1.1 -> 0.44 ms, acceptance unchanged): a draft 2.5 -> 1.3 ms.
- **Indexer at depth:** 1.4 / 2.2 ms a token at 30k / 90k. Block scores a sub-group per block (coalesced: 137 -> 39 us
  at 90k), the threshold bisection with each thread's scores in registers (68 -> 30 us), the query on the fused
  matrix-vector kernel (32 -> 19 us). A radix select was slower (one hot histogram bin).
- GPU sampling for Qwen4; the n-gram rows on a helper thread; router top-k a sub-group per token; router input in
  local memory.

Where a 2-token check goes now (17.5 ms): waiting for the CPU's experts ~3.4 (RAM-bound: ~1.8 misses a layer), DeltaNet
qkv 2.5 (bandwidth), cached experts' gate-up 2.5, router 1.7, hc down / up-mix 2.8, head 1.2. A token with every
expert a hit would take 11.5 ms. Short answers lag (1.6x): MTP drafts are accepted 76-79% on prose (95% on code).

Rejected: a kernel waiting on the GPU for the CPU's result (it never sees host or shared-memory writes while it runs;
a copy into device memory on another queue did not land in time), SYCL host tasks (~350 us a layer), graph segments,
prefetching the next layer's predicted expert (misses -20%, but the copies compete with the CPU for RAM: slower),
admitting fewer or more experts a pass, late fills, huge pages for the CPU's reads (2-4%), other CPU thread counts.

## Qwen4-35B-A3B (2026-12-04, B580)

Second model, own engine (`src/qwen4.cpp`, see [docs/qwen4.md](docs/qwen4.md)); nothing here touches Inkling.
UD-Q2_K_XL, experts in pinned system RAM with a hot-expert cache in VRAM (offload by construction: 12.8 GB of experts),
MTP drafting (k = 1) + copy drafting through the server, greedy. Correctness gate: `test-qwen4 MODEL ref30 30` against
llama.cpp CPU dumps (mean KL ~0.012-0.015, same top token except near-ties) and `reflong` (3.9k prompt, indexer).

| | before (2026-12-04 morning) | now | Inkling 2 Mini offload |
|---|---|---|---|
| server, short prose | 47.2 tok/s | 88.7 | 51.4 |
| server, new code (1,200 tokens) | 56.3 | 100.6 | 59.3 |
| server, file edit (copy-heavy) | 85.0 | 143.9 | 87.0 |
| plain decode, 400-token context (`bench-qwen4`) | ~17.2 ms/token (58 tok/s) | 11.8-11.9 ms (84-85 tok/s) | |
| plain decode, 16-token context | 18.4 ms | 10.5 ms | |
| a check of 2 / 3 / 4 tokens | 23 ms (2) | 15.1 / 19.6 / 22.3 ms | |

Server numbers: 32k context, warm (second pass of `bench/sbench.py 8099 short code edit`; the first pass after a
start JITs kernels and faults the n-gram table in).

**The fused decode path** (default; `Q4_FAST=0` restores the per-op path the layer-by-layer reference test hooks):
one pass handles 1-4 tokens (a decode step or a check), positions on the device, ~12 kernels a DeltaNet layer.
What it took, roughly in order of gain:

- Matvecs with the token count as a template parameter (1, 2, 4) and per-shape row splits (2 rows a sub-group, 2-4
  sub-groups a row; the LM head 4 rows a sub-group): 300 -> 390 GB/s on the large matrices.
- Device-managed expert cache: the top-k kernel admits every missed expert into the slot of the lowest-scored expert
  the batch does not use (decayed counts on the device), the gate-up kernel copies it in from host memory while it
  computes. The old refresh every 16 tokens copied ~12 experts a token over PCIe on top of ~20 zero-copy misses;
  admit-on-miss makes the misses the only PCIe traffic (simulated on routing traces: 32 -> 14 transfers a token).
  400-token context 17.15 -> 14.3 ms.
- Planar Q6_K LM head (`Q6_KP`, the file's bytes, 417 MB) instead of Q6_KR (int8, 540 MB): 1.30 -> 1.06 ms.
- Attention over 32-key chunks (was 256: 4 work-groups at 400 keys): 1.14 -> 0.22 ms a token at 400 keys.
- hc pre + hc down in one launch (every work-group normalises and quantizes the whole 8192 input into local memory;
  the residual ping-pongs between two buffers), router + top-k in one launch (the last work-group selects), the
  shared expert and the expert copies inside the gate-up launch, beta/alpha rows inside the qkvz launch.
- `step_argmax` / `verify_argmax` take the argmax on the GPU (the server's greedy path copied 1 MB of logits a token).
- Checks: each distinct expert of the batch decoded once for all its tokens (consecutive tokens share ~45% of their
  experts); sub-group top-k; one-pass admission.
- VRAM margin 640 -> 320 MB (a long prompt uses ~90 MB of it): +8 cache slots.

Limits found:

- Expert decode is ALU-bound (~120 instructions per 32-weight IQ3 block; the same speed with the weights in L2).
- Misses are PCIe-bound: ~13-14 GB/s zero-copy, ~1.25 MB an expert; 5-10% of expert reads miss at 126 slots.
- Each extra token of a check adds ~4 ms (its own experts, misses). Checks of 8 (FT = 8) were slower per token in the
  server than checks of 4, so checks stay at 4.
- The n-gram table (11.5 GB, memory-mapped IQ4_NL) is read on the host every token: ~0.05 ms when cached, **~9.5 ms
  a token when the page cache has dropped it** (31 GB RAM, 12.8 GB of it pinned experts). Seen after many model
  reloads; a long-running server faults it back in, but a cold start decodes slowly for a while.

Tried and slower: SYCL command graphs (0.65 vs 2.85 us a tiny kernel, but kernels that read host memory run slower
inside a graph, so the step was slower overall), expert copies on a second queue, per-lane or signed codebooks in
local memory, more parallel expert kernels (a sub-group per (row, expert)), conv + recurrence in one kernel (16
work-groups, `Q4_DREC2`), predictive expert prefetch (next layer's router on this layer's input: 61% recall, 24% of
the prefetched experts used).

**Prompt reading** (Q2, B580, chunks of 1024; 2026-12-04 evening): 4k 889 -> 1,260 tok/s, 16k 887 -> 1,186.

- MoE "group" was 200 ms of every 1024-token chunk: the routing ids' read-back and the pair tables' upload were
  `q_.memcpy`, which runs on the copy engine behind the next layer's expert prefetch (`cq_`). As small kernels on the
  compute engine (`kcopy`, pinned host memory read / written directly): 31 ms. 16k: 905 -> 1,080 tok/s.
- Indexer scores past 2k tokens (every query x every pooled block, a work-item per pair, O(context) a query): fp32
  oneMKL GEMMs over block ranges of 16k ([64 queries x 4 heads] x 128 . blocks^T) and a relu-sum kernel: 266 -> 17 ms a
  chunk at 16k (more at longer contexts). Same greedy output after a 16k prompt. `Q4_NO_IDX_GEMM` restores the old one.
- The full expert-cache refresh after a prompt (~250 ms, ~2,300 expert copies) only after prompts of >= 1024 tokens
  (`Q4_REFRESH_MIN`); a short follow-up turn leaves the trunk layers to decode's admissions.

- Prompt chunk: 2048 by default when the hot-expert cache keeps >= 64 slots with its larger scratch (~385 KB a chunk
  token), else 1024, else 512 (`--chunk` / `Q4_CHUNK` override). B580 recipes: Q2 96k 8-bit 115 -> 107 slots, Q4 96k
  4-bit 74 -> 69, both at 2048. Server, Q2 recipe, all of the above + 2048 against the morning's 1024: prompt 4k / 30k
  / 90k 913 / 797 / 642 -> 1,328 / 1,298 / 1,258 tok/s (edit TTFT 2.0 -> 1.2 s); decode short / code / edit 81 / 99 /
  132 -> 77 / 96 / 131, new code after 4k / 30k / 90k 74 / 69 / 63 -> 73 / 68 / 67. Q4 recipe (UD-Q4_K_XL, 96k, 4-bit):
  prompt ~713 tok/s at 1024 -> 1,067 / 1,026 / 1,021 at 2048; decode 45 / 47 / 60, new code 41 / 38 / 35.

- Lending: the big prompt scratch (~770 MB at 2048) and the expert staging (~380 MB) sit idle during decode, so they
  live in the last slots of the hot-expert cache: one region holds every layer's lendable slots; a prompt longer than
  128 tokens (16 with raw K-quant experts, which read badly from host memory without staging) empties them and uses
  the region, then gives it back empty (the refresh or decode's admissions refill it). Decode, checks, MTP rows and
  short prompts use a permanent 128-row scratch. B580 at 96k: Q2 8-bit 107 -> 130 slots (24 lent), Q4 4-bit 69 -> 87
  (19 lent). Server: Q2 short / code / edit 77 / 96 / 131 -> 83 / 107 / 148 tok/s, new code after 4k / 30k / 90k 73
  / 68 / 67 -> 77 / 73 / 70, prompt unchanged (1,306 / 1,292 / 1,258); Q4 45 / 47 / 60 -> 49 / 52 / 68, 41 / 38 / 35
  -> 45 / 43 / 39, prompt 1,039 / 1,042 / 1,011. Cache bytes checked after a lent prompt and decode; KL unchanged.

Left at 16k, per 1024-token chunk (~860 ms): MoE ~250 ms (gate-up 122, down 79, shared 21), attention ~260 ms
(`attend_dec` 16 queries a launch: K/V re-read per query; the indexer's per-query lists differ, so a shared-tile
kernel needs care), hc mixers 143, DeltaNet 110.

Context on the B580 (Q2; every token of context comes out of the expert cache, ~52 MB a slot):

| context | 32k | 96k | 128k | 192k | 256k |
|---|---|---|---|---|---|
| cache slots per layer (of 256), f16 K/V | 126 | 95 | 79 | 47 | 16 |
| 8-bit K/V | | 115 | | 89 | 71 |
| 4-bit K/V | | 126 | | 111 | 101 |

The device-managed cache works from 16 slots (misses beyond the free slots read host memory). Server at 96k, f16
(95 slots): short 79.7, code 89.6, edit 121.1 tok/s (32k: 88.7 / 100.6 / 143.9).

**Quantized K/V** (`--kv-bits 8|4`, `Q4_KV`): rows of 256 values with a f16 scale per 32 (8-bit 272 bytes, 4-bit 144,
f16 512). Per token ~13.9 KB (8-bit) / ~8 KB (4-bit) instead of ~24.6 KB: B580 Q2 at 96k 115 / 126 slots instead of
95; server at 96k with 8-bit: 82.3 / 100.3 / 134.3 tok/s. Attention device time is the same in every format (~1.3 ms
a token at 3.8k context, where the indexer's lists are on). Mean KL against llama.cpp (30 steps / 3.9k prompt): f16
0.013 / 0.016, 8-bit 0.015 / 0.016, 4-bit 0.016 / 0.033. Recipes per card (8-bit where it leaves ~100+ slots, 4-bit
where not): [cards-qwen4.tsv](cards-qwen4.tsv).

Measuring: `Q4_KPROF=1` (device time between kernel groups, per step), `Q4_FTEST=1 Q4_FTEST_EXIT=1` (kernel
microbenchmarks), `Q4_HOSTPROF=1` (host submit / wait / n-gram rows), `Q4_VCHECK=T` (checks of T forced tokens against
single steps, with timing), `Q4_DACC=1` (MTP draft accuracy along a fixed greedy sequence: spec acceptance in
`Q4_SPEC` runs depends on the text the run happens to generate). Warm the JIT once after every rebuild.

## Arc Pro B60: 128k coding-agent baseline

Measured at revision `ceb2403` with oneAPI 2026.2 (`bmg_g21` AOT), Inkling-2-Mini UD-Q4_K_XL, full-VRAM weights, and 8-bit KV.
The engine used 2,346 MiB for KV and 281 MiB for prompt buffers with 1,024-token chunks in a 131,072-token context.
One run of `bench/code_context.py`, restoring the empty engine snapshot after warmup, gave these rates (only engine time):

- Cold prefill, 130,048 tokens: **449.2 tok/s**.
- Uncached append, 1,024 tokens after a 129,024-token prefix: **309.6 tok/s**.
- Graph decode, 128 fixed source-code tokens after that prompt: **34.93 tok/s**.

The prompt corpus was the first 35 tracked `src/*.cpp` files from the llama.cpp checkout at `afe77e18fadc2e673c6a6299495a443e17378ce4`, wrapped as source reads.
Use the serving tokenizer verified by `server/tokenizer.sha256`.
The corpus SHA-256 was `494b1c2af5999b544ebaf1b2154ff81255b8dca137acd9b04ff88a448a06f652`.

```fish
set llama ~/llama.cpp
set rev afe77e18fadc2e673c6a6299495a443e17378ce4
begin
    printf 'Review the following source files and propose a focused change with tests.\n'
    for path in (git -C $llama ls-tree -r --name-only -z $rev src | string split0 | string match 'src/*.cpp' | head -n 35)
        printf '\n--- tool: read_file %s ---\n' "$path"
        git -C $llama show "$rev:$path"
    end
end > code-corpus.txt
```

### Packed XMX prefill

Stage `Kᵀ` and `V` in packed XMX operand layout and skip score masking only on full-attention tiles that need neither a causal mask nor relative bias.
KV dequantization still multiplies in float before casting to half, and neither the stored KV layout nor the decode kernel changes.

At 128k, the two-run medians were:

- Cold prefill: **449.2 → 488.0 tok/s (+8.6%)**.
- Uncached append: **309.8 → 347.1 tok/s (+12.1%)**.
- Graph decode: **34.91 → 34.92 tok/s (flat)**.

The repeat also copied out logits after the prefix, append, and final decode token; all three top-1 tokens matched the baseline engine and KL divergence was at most 0.00042.
Both versions used the same amount of VRAM.

On the same corpus with a 4,096-token prompt in an 8,192-token context, the two-run medians were 783.6 → 789.2 tok/s cold prefill, 757.0 → 764.7 tok/s for the append, and 57.78 → 57.82 tok/s graph decode.
Against llama.cpp CPU, the baseline and packed path both matched top-1 at all three checked steps in each of two short runs for each KV precision.
With 8-bit KV, the observed KL range was 0.0053–0.0513 before and 0.0065–0.0468 after.

### Decode bottleneck at 128k

In a separate synthetic profile at position 130,048, full attention took 11.57 ms/token, about 41% of summed kernel time.
Batching the per-head softmax reductions cut full attention to 11.31 ms/token but moved synthetic decode only from 28.88 to 29.07 tok/s; changing the work-group size and moving query quantization out of the attention kernel were slower.
These trials were not kept.

### Register-owned decode at 128k

The full-attention KV8 path for three query heads per KV head loads each V value once per chunk and accumulates all three heads in FP32 registers before reducing eight partials, avoiding local float atomics.
Sliding-window attention, KV4, and other query-to-KV head ratios keep the previous path.

On the same populated 130,048-token coding prompt in a 131,072-token context, graph decode improved from **34.85 to 40.00 tok/s (+14.8%)** over packed XMX prefill alone.
The new rate is the median of three 128-token decode runs restored from the same populated cache (39.99, 40.01, and 40.00 tok/s); the paired control ran once.
Cold prefill stayed at 488.0 tok/s, append at about 347 tok/s, and VRAM usage was unchanged.
At a 4,096-token prompt, the two-run decode median rose from 57.32 to 58.29 tok/s (+1.7%), with prefill and append within 0.1%.
Top-1 matched the control at the prefix, append, and final decode checkpoints at both depths, with KL at most 0.00076.
Against llama.cpp CPU, both KV8 builds matched all three top-1 checks in each of two short graph runs; with KV4 both builds had the same two matches and one mismatch.

In a synthetic kernel profile at 130,048 tokens, full attention dropped from 11.57 to 7.93 ms/token (-31.5%).
Prototypes for blocking K in the cache or scoring Q.K with XMX did not bring full-attention time down further and were not kept.

Prompt-lookup speculation was not enabled: the existing prompt-path verifier took 499 ms for a nine-token batch on a populated 128k-context cache, versus about 274 ms for nine serial steps.
Replaying proposals on one 512-token greedy coding completion indicated that this batch would need to verify in about 94 ms for a 20% overall gain after accounting for misses and rejected proposals.

## Lessons

1. **On this GPU the prompt kernels were limited by shared local memory (SLM), not by arithmetic.** The
   expert kernel decoded only ~85 G values/s (~16 GB/s of weights, ~5 TFLOPS of XMX) regardless of format.
   Switching off decode and XMX (`INK_EXP_SKIP=3`) still left 45% of the time: the plumbing was the cost.
2. **SLM bank conflicts.** Any staging loop where consecutive threads write addresses a multiple of 256 bytes
   apart serialises. Map consecutive threads to consecutive addresses in the *destination* layout:
   - K transposed into SLM for the attention XMX: consecutive threads take consecutive keys. Attention at a
     16k prompt went 9.7 s -> 5.0 s.
   - Weight decode into the XMX B tile (`sB[k][row]`): consecutive threads take consecutive rows
     (`n = item % GR`), not consecutive steps of one row. Projections 1.45 -> 0.89 s, down experts 1.27 ->
     0.97 s at 4k.
3. **SLM occupancy.** 128 KB per Xe-core is shared by the resident work-groups. 56 KB per group means two
   groups per core, too few to hide memory latency. Fixes that paid off:
   - Alias the accumulator buffer onto the weight tile after the k loop (expert kernel 56 -> 40 KB). 2k prompt
     391 -> 462 tok/s.
   - Attention: keep the output accumulators and the Q fragments in registers (`joint_matrix_apply` with
     row/col coordinates rescales the accumulators in place); SLM 64 -> 29 KB.
4. **Do not zero tiles that get overwritten**, and stage activations with vector loads (float4 -> half8).
   Expert gate_up 3.38 -> 2.01 s at 2k.
5. **Give every thread work.** IQ1_S decodes 128 values per step; 128 rows x 1 step left half of the 256
   threads idle. Decoding per 32-value sub-block (`iq1s_part`) gives 512 items: gate_up 2.64 -> 2.04 s at 4k.
6. **Expert tiles should match the tokens per expert.** At 512-token chunks an expert gets ~32 (token,
   expert) pairs on average; 64-pair tiles (GT=64) decode each expert's weights once per chunk instead of
   twice: 713 -> 800 tok/s at 4k even though SLM per group grows to 48 KB.
7. Bigger prompt chunks amortise weight decode: 256 -> 512 is +10-15%, 512 -> 1024 another +7%, but 1024 does
   not fit beside a 64k cache (prompt buffers ~1.9 GB).

8. **Decode experts: the activations, not the weights, were the traffic.** With a sub-group per expert row,
   every (row, expert) re-read the whole activation vector: ~2 GB per token for gate_up against 0.57 GB of
   weights. Fixes, in order of effect (2026-11-24, short-context decode 52.5 -> 62 tok/s):
   - `k_gate_up_r`: 4 rows per sub-group, lanes 0-7 gate / 8-15 up (same activation block), each activation
     block loaded once for the 4 rows. 56 -> 60 tok/s. 2 or 8 rows were slower.
   - `k_down_q8`: down with int8 activations and DP4A (Q2_0: 2-bit fields with activations stored in a matching
     permuted order; NVFP4: SWAR nibble -> int8, no tables), 2 rows per sub-group. -> 61.5 tok/s. 1 or 4 rows
     slower.
   - Balance lanes: split rows into 32-value units (`unit_q8`), so an IQ1_S row (18 steps) no longer leaves
     14 of 16 lanes waiting on 2.
9. **Decode attention:** load V 4 bytes per thread (8 key groups in parallel) instead of 1 byte, K in 16-byte
   loads: 30k decode 42.8 -> 45.9 tok/s. Still ~5 ms per token at 30k for ~0.5 GB, so there is room left.
10. Prompt buffers: gate-up and SITU fused (f16 activations straight from the XMX epilogue) and the expert sum
   done with float atomics into the output: buffers 142k -> 119k floats per token, same speed, slightly lower
   KL. The engine picks the largest prompt chunk that fits (1024 / 512 / 256 / 128) at start-up.

11. **Long-context decode attention (2026-11-25, 90k depth: 30 -> 42.6 tok/s, full attention 14.4 -> 7.7 ms).**
    Measured by switching phases off (`INK_ATT_DBG`: 1 skip scores, 2 skip P.V, 4 skip the partial sums).
    - Scores with DP4A: the query quantised to int8 once per work-group (for the 4-bit cache in [even | odd]
      order per 8 values, matching the nibbles of a K word); 96 DP4A per key instead of 384 FMAs with scalar
      local-memory query loads.
    - Head-major cache layout `[head][token][128]`: a work-group's keys are one contiguous run (was a 64-byte
      row every 512 bytes). 33.2 -> 35.0 tok/s.
    - The combine kernel ran 24 work-groups looping over ~350 chunks: now 8 chunk groups x 128 dims per head.
      1.4 -> 0.1 ms.
    - The P.V partials: per-key-group SLM rows (24-32 KB) cut occupancy, a tree reduction (12 KB + barriers) was
      slower still; local float atomics into one ratio x 128 buffer won, and fewest collisions came from a
      sub-group per (query head, key group): 10.5 -> 7.7 ms.
    - 128-thread work-groups for the sliding-window layers (1.97 -> 1.2 ms), 256 for full attention.
12. **4-bit KV cache** (`--kv-bits 4`, q4_0-style, f16 scale per 32 values, low nibble = even dim): KL vs
    llama.cpp 0.006-0.016 on the hardest step (8-bit: 0.001-0.002), top-1 unchanged; needles at 10/55/95% of
    90k and 4/4 facts of a 60k multi-needle test found. 96k context needs less VRAM than 8-bit at 64k.
14. Depth mix (`k_mix`): runs on only 1-3 work-groups, so its n back-to-back work-group reductions were pure
    latency; all n scores now in one pass (sub-group sums, one local-memory exchange, one barrier): attn/ffn mix
    0.5 -> 0.4 ms per token. The remaining small kernels (~2.5 ms/token over 48 visits) are launch/latency
    bound: kernel fusion is the next lever there.
16. **Decode P.V at depth was latency-bound, not bandwidth-bound** (2026-11-24): at 90k the full-attention
    P.V read V at ~74 GB/s (scores read the same bytes at ~170). A lane read 4 bytes (8 dims) of one key per
    step. Now a sub-group step covers 4 consecutive keys, a lane per (key, 32 dims): 16-byte loads, 256
    contiguous bytes per load instruction, partial sums folded with two sub-group shuffles. Decode 42.3 ->
    45.7 tok/s at 90k, 53.7 -> 56.0 at 30k, +1.7% at 2k.
15. **Prompt attention was limited by the relative-position bias, not by the matrix units** (2026-11-25, EU
    stall sampling): the softmax step read 16 bias values per (row, key) from global memory with distance-
    dependent addresses, and the sliding-window layers bias every key. Each K tile now stages the ~47 distances
    it needs into local memory with coalesced loads: attention -15% (16k: 4.16 -> 3.53 s), 16k prompt
    20.2 -> 19.1 s. Tried and slower: 32-query blocks with 512-thread work-groups (no register cost, but the
    K/V staging was not the limit and bigger groups wait longer at barriers: 4.41 s), 64-key tiles (5.13 s),
    the bias as a small XMX product per tile (3.69 s, and f16 bias), the row's bias weights in a register
    array (spilled: ~10 s). The prompt GEMMs (`k_xmm`, `k_gxmm`) show the decode kernels' pattern: 63-67%
    active, 27-42% of instructions are moves (weights unpacked into the XMX layout).
13. **Prompt buffers 119k -> 72k floats per token**: one pool for buffers with disjoint lifetimes within a
    layer visit (controller temporaries / attention buffers / FFN inputs and expert activations / second
    output), and the depth-mix states in f16. 96k + 4-bit + 1024-token chunks = 1303 MiB; the engine picks
    1024 whenever free VRAM allows (needs ~1.82 GB free after the weights), else 512.

## Tried and rejected

| Change | Result |
|---|---|
| Dense XMX tiles XT=128 (XMT=4) | slower than XT=32 for the projections |
| Transposed expert kernel (weights as the A operand, contiguous 16-byte decode stores) | gate_up -4%, down much slower |
| Expert row tiles GR=64 (more groups per core) | slower than GR=128 |
| Decode attention v2 (sub-group per key), v3 (flash-decoding) | slower than v1 (thread per key, shared GQA heads) |
| `k_down8` decode kernel | no gain (left in) |
| Decode down, float activations, flattened 4 experts per sub-group | slower than k_down8 |
| Decode down q8 split over 2/4 sub-groups per row, or 2 units in flight per lane | slower |
| Staging codebook tables in SLM (`INK_STAGE=1`) | no difference, but it never applied to the R formats (fixed 2026-12-03: gate-up -5-15%) |
| Multi-row dense matrix-vector (Q8_0R/Q6_KR, generic step decoder or specialised) | slower or equal: dense rows are ~365 GB/s already |
| Prompt chunk 1024 at 64k (8-bit KV) | +7% but did not fit before the buffer pool (fits at 96k with 4-bit KV now) |
| Decode attention: 512 / 1024 keys per work-group (several keys per thread) | slower at every depth |
| Decode attention: P.V unrolled 2-4 keys, or 2 keys per sub-group with 16 dims per lane | equal or slower |
| Decode attention: tree reduction of the P.V partials | slower than local atomics |
| SWA decode chunk 128 (vs 64) | slower at every depth |
| SWA decode work-group 64 threads | slower, and broke the output (it writes one dim per thread: now a static_assert) |
| Decode P.V: one sub-group per key group for all 3 query heads (V read once) | equal (the repeats hit the cache) |
| Decode P.V: two 4-key steps in flight per lane | slower (registers) |
| Decode gate-up (IQ2_S, 187 GB/s): codebook lookups replaced by arithmetic (timing only) | no change: not lookup-bound |
| Decode gate-up work-group 64 / 128 / 512 threads (256 default) | no change |
| Speculative decoding on the prompt path (`verify`, kept, off) | 115-150 ms per verify of 1-16 tokens (7-9 decode steps): every expert's weights are decoded; needs small-batch expert kernels |
| llama.cpp SYCL backend, Strata 0.2.19/0.2.20, arcint | slower than llama.cpp Vulkan or cannot run the formats |
| Prefill attention 64-key tiles (KT=64) | 1,757 against 2,158 tok/s: local memory per work-group |
| Prefill attention: XMX operands loaded straight from global memory | 1,850 tok/s |
| Decode gate-up: row-group interleaved layout (one 16-byte load per lane step) | -10% to +12% by format, no net gain |
| Decode gate-up: nibble-packed 32-bit codebook, sign masks from a local-memory table, all 8 sign bits spread at once | slower or equal |
| Decode gate-up: columns split over 3 sub-groups (atomics) | slower |
| Q8_0R dense rows on DP4A | proj 1.59 -> 1.54, wo 0.90 -> 0.87, but the quantise kernels cost more (opt-in: `INK_MVQ8` bit 3) |
| Q6_KR proj on DP4A | 0.75 against 0.70 ms on the float path (opt-in, bit 3) |
| BF16 rows (sinks, conv projections) merged into the dense projection launch | 12.47 against 12.09 ms: the 2-byte BF16 rows finish last |
| wo with two sub-groups per row | within noise |
| Router matvec + top-k in one launch (last work-group does the top-k) | 0.73 against 0.55 ms |
| Top-k by rank counting over local memory | slower than the work-group reductions; one sub-group is faster |
| Decode attention softmax with sub-group reductions (kept) | -2% attention only |

## Decode expert kernels: compute-bound, not memory-bound (2026-11-24, unitrace EU stall sampling)

`unitrace --stall-sampling` (intel/pti-gpu, built from source; needs `sysctl dev.xe.observation_paranoid=0`):

| Kernel | Active | Send / scoreboard stalls |
|---|---|---|
| gate-up IQ2_S (`k_gate_up_r`) | 65% (+12% pipe) | 17% |
| down NVFP4 (`k_down_q8`) | 78% | 9% |
| dense Q8_0 matrix-vector (`k_mv`) | 32% | 61% |

So the experts are limited by instruction throughput, the dense layers by memory. In the gate-up kernel the
dot products (dp4a) are ~3% of the instructions: moves (27-31%), 64-bit per-lane address arithmetic, and the
shifts/masks that build codebook indices are the rest. (An earlier "arithmetic only" experiment read 0.43 ms
because the compiler folded the 4 identical rows into one: misleading.) Kept: codebook entries read as two
32-bit words and scalar 32/16-bit weight loads instead of uint2 / byte-wise loads (interleaved results cost
strided moves): experts 6.25 -> 5.98 ms per token (IQ1_S gate-up 0.63 -> 0.48). Tried and no better: full
unroll, hand-pipelined loads, codebook in SLM, work-group 64-512, and a row per lane with the activations as
uniform loads (`k_gate_up_l`: IQ2_S 1.48 -> 2.04 ms, slower for every format). What is left is the decode
itself: a lossless re-encoding of the codebook formats into something cheaper to expand (e.g. a 4-bit
sign+level code, ~1.6x the bytes) would trade memory for instructions; not tried.

## Speculative decoding: first estimates (2026-11-24, before batched verification; superseded below)

Copy drafting (prompt lookup) on 37 traced opencode requests (16k generated tokens, `ARCANGEL_TRACE` +
`bench/draft_sim.py`): 1.90 / 2.08 / 2.18 tokens per step with 4 / 8 / 16 drafted tokens; tool calls that
repeat code reach 2.5-7.

Why that is not a 2x: in a MoE only the experts the batched tokens share are read once. Distinct experts per
offloaded layer among T consecutive tokens (opencode routing): T=2 82%, 3 73%, 4 66%, 8 51% of the reads of
T separate steps. Only the dense layers and the head (~1/5 of a step) are shared fully. With those costs
(`bench/spec_sim.py`, B580):

| Drafting policy | offload setup | full VRAM |
|---|---|---|
| draft 4 whenever any 2-token match | 0.96x | 0.98x |
| draft 4 when the last 8+ tokens match | 1.16x | 1.17x |
| draft 8 when the last 8+ tokens match | 1.18x | 1.17x |

The gain is on copying stretches (file rewrites, quoted code: ~1.5-2x there), nothing elsewhere. Deferred in
favour of the decode expert kernels (every token). What exists: `FastEngine::verify` + `commit` (batch through
the prompt path, rollback of the convolution history; `test-verify` checks both), but the prompt path costs
7-9 decode steps per verify (XMX tiles; the non-XMX fallback is slower still, 168 ms for 1 token). Building it
needs a batched decode path: per-token buffers and positions, sequential convolution with rollback, expert
kernels grouped by expert (shared experts read once), a batched CPU-expert path, a graph per batch size, and
the drafting / acceptance loop in the server.

### Early-exit self-drafting (2026-11-25, after 2DSD)

2DSD (Kim et al. 2026, "Two-Dimensional Speculative Decoding for Looped Language Models") drafts with a
looped model's own early loop passes plus a trained drafter, and reports 4-5x on Ouro on an H100. Its trained
parts (drafter, shared-KV fine-tune) do not exist for Inkling. The untrained part was measured
(`FastEngine::draft` / `ink_draft`, `bench/early_exit.py`; 6 traced opencode requests, 1.5k tokens):

| Draft | top-1 = full model | acceptance (sampling, p_full of the draft) |
|---|---|---|
| prelude + 1 of 3 loop passes + coda (24 of 48 visits) | 61-75% (75% overall) | 72% |
| prelude + 2 passes + coda (36 visits) | 68-77% (76%) | 72% |

High for a model never trained to exit early, and a second pass adds almost nothing. But with this MoE's
batch costs (shared experts only, see above) a draft-then-verify cycle barely pays: full VRAM 1.18x at best
(one draft token, verify reusing the draft's prelude and first pass), offload 1.0x (the CPU-expert layers are
all in the prelude and coda, so the draft carries their full cost). Plain verify is slower in both setups.
Not built.

## DFlash2 drafter (2026-11-28)

[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) is a block-diffusion drafter
trained for Inkling 2 Mini: 5 sliding-window layers over the target taps [5, 23, 41, 48], grouped dynamic convs
around attention and the MLP, the target's embedding and LM head, and a rank-256 selector that walks one path through
the top-16 candidates of 7 slots (SGLang's `DFlash2DraftModel`). `src/dflash2.cpp` runs it natively, from the BF16
`model.safetensors` rounded to Q4 blocks at load (266 MiB; ~45 MiB of state).

**Method.** `tests/dump_taps` saves a token sequence's taps; a NumPy reference of SGLang's forward pass measured
acceptance on recorded temperature-1 traces (a greedy draft d is kept with p(d), the chance the trace sampled d);
`tools/bench_spec` replays traces through the engine the way the server runs it and reports tok/s. The engine
reproduces the reference (2.88 vs 2.89 tokens per check, new-code trace); a Q4 drafter costs 1-2% acceptance.

**The policy is what makes it pay.** Checks are dear on this card (8 tokens = 3.4 decode steps at 2k, 4.0 at 80k:
batched tokens share only some experts), so checking every draft loses on most text. But the selector's
probability of its pick predicts acceptance well (0.98 at >= 0.99, 0.82 at 0.95-0.99, 0.21 at 0.2-0.4; fitting on
three traces and testing on the other three gave the same speed). Each draft checks 0, 1, 3 or 7 tokens, whichever
gives the most expected tokens per ms, from running averages of the measured step, check and draft costs per context
range. On top: the rest of a draft is reused when the tokens since its anchor all matched it (~15-20% of drafts),
and after a draft not worth checking the next 1, 2, 4 drafts are skipped.

| B580, UD-Q2_K_XL, 4-bit KV | plain | DFlash2, check every draft (7) | DFlash2 + policy |
|---|---|---|---|
| replay, 6 traces (11.9k tokens) | 67.6 | 63 | 84.5 tok/s (+25%), every trace faster |
| server, 6 requests x 2 seeds, 96k context, vs production (copy) 71.6 | | | 87.7 (+22%) with copy matches first |
| server, 87k-token prompt, 300 tokens, vs production 44.9 | | | 45.7 |

Per request type (server, vs copy-only production): new code +27%, explanations +20%, refactors +20%, edits
+31% (copy matches first, DFlash2 otherwise: 126 tok/s), TypeScript +31%, a prose-heavy answer +15%.

**GPU sampling** (`src/sample.cpp`, also for copy drafting and plain decoding): the server copied every checked
position's logits (200k floats) to Python and ran a NumPy softmax per position, up to ~8 ms per check of 8. Now
Gumbel-max over the full vocabulary on the device, acceptance with p(d) and the residual without d (lossless for
point-mass drafts); only token ids cross. Checked statistically (3,000 samples: frequencies within noise of the
softmax, acceptance 1.10% vs p(d) 1.19%, tokens with p < 1e-5 sampled 328 times against 340 expected). Requests
with top_p < 1 or top_k keep the Python path. Lesson: the Gumbel noise must be -log(-log1p(-w)), not
-log(-log(u)): the fast-math log returns 0 for u near 1, the noise becomes +inf, and a random vocabulary token
wins (junk in ~1 of 100 tokens in the first version; caught by reading the answers, not by the top-token test).
Fixing it also raised the server result from 83.8 to 87.7 tok/s (junk tokens derailed drafts).

**Draft cost: ~6 ms** (7 rows): LM head 2.3 ms, the drafter matmuls 1.5, attention 0.6, gate/up 0.6. Findings:
- the first gate/up kernel kept its 8-token accumulators in private memory (1,536 bytes per thread): 466 -> 118 us
  once the weight block is unpacked once per block and the token loop is small enough to unroll
- DSpark's LM-head kernel loads each 32-byte Q4_KR group per 32-block and uses half: a lane per 64-value group
  is 2x less traffic; the head is bound by re-reading the 7 activation rows (~4 GB of cache traffic per draft),
  so a lane per output row (activations broadcast to the sub-group) took it from 2.73 to 2.27 ms
- the same row-per-lane layout for the drafter's own matmuls is 5x slower (strided weight rows defeat coalescing)
- top-16 over 200k: 7 work-groups (0.55 ms) -> two stages over the whole card (0.17 ms)
- prompt chunks that end before the drafter's 2,048-token window are not injected (an 87k prompt reads as fast)

**Rejected:** fp16 XMX for the checks' dense layers (the idea: 8 tokens in one XMX tile instead of 8x the DP4A
work): 52.6 -> 80.9 ms for a check of 8. Converting the 2-8-bit weights to fp16 in local memory costs more than
the DP4A multiply-adds it replaces; tiny matrices (router, loop controls) also spread over 1-2 of 20 cores. Only
int8 XMX (weights stay int8, scales applied per 32-block) could pay.

**Caveat (all speculative modes):** a batched check computes the same model with a different summation order
(KL <= ~0.01 against single steps), so at temperature 0 a near-tie can come out the other way: greedy output with
copy drafting already differs from no speculation within the first few dozen tokens, and DFlash2 checks more often.

On by default for full-VRAM setups (the installer downloads it, pinned by revision and SHA-256; `run.sh` uses it
when the folder is there; `ARCANGEL_DFLASH2=off`, `install.sh --no-dflash2` or `--no-spec-dflash2` turn it off).
The server leaves ~330 MiB free for it while the engine sizes its prompt buffers, and serves without it if it
still does not fit. Measured on the B580 only; the policy measures each card's costs, so on other cards it
should at worst draft rarely.

**Checks at depth (later the same day).** A profile of a check at 80k: full attention 21.2 ms for 2 tokens and
33.8 ms for 8, against 5.8 ms in a decode step. The check's P.V gave each token its own sub-groups with 1-4
dims per lane (1-byte loads); striped by key with a lane per 8 dims (coalesced rows, read once for all query rows)
a check of 1 / 2 / 4 at 80k went from 1.87 / 2.11 / 2.77 to 1.35 / 1.63 / 2.36 decode steps, logits within the old
kernel's own run-to-run spread. The cost averages also got steadier (10% per sample, samples clamped to 0.5-1.5x
the estimate; 25% unclamped let single slow calls steer the policy). Final, server, temperature 1: six coding
requests 88.3 tok/s (copy drafting alone 71.6, plain ~65); generation at depth on a file-heavy new-code task,
default against speculative decoding off: short 79 / 67, 4k 67 / 65, 12k 64 / 63, 30k 63 / 58, 90k 48 / 46.

### Final benchmarks (2026-11-28, B580, server, temperature 1)

**Six coding requests**, two seeds each (`bench/requests`-style prompts at temperature 1: new code ~1,200 tokens,
an edit returning a 150-line file with one function renamed, a B-tree explanation with a class and tests, a
TypeScript LRU cache with tests, a refactor returning a whole file, mutex vs semaphore with C examples; all
contexts under ~2k tokens). Token-weighted over the 12 runs:

| tok/s | new code | edit | B-tree | TypeScript | refactor | explain | all |
|---|---|---|---|---|---|---|---|
| plain decoding | ~65 | ~65 | ~65 | ~65 | ~65 | ~65 | 65 |
| copy drafting only (the previous default) | 65.0 | 96.3 | 64.1 | 67.7 | 70.5 | 64.4 | 71.6 |
| copy + DFlash2 (default) | 86.8 | 119.9 | 75.0 | 92.2 | 85.7 | 75.8 | 88.3 |

The mix is short-context and two of six are copy-heavy rewrites, so 88 is a short-request figure, not a long
agent session's. **At depth** (a context of source files read as tool output, 4k-90k tokens, then a request for
new code: the hardest case for drafting), two seeds each, 500 tokens:

| tok/s | short | 4k | 12k | 30k | 90k |
|---|---|---|---|---|---|
| speculative decoding off | 67.0 | 65.1 | 62.7 | 58.2 | 46.3 |
| default, before the check-attention fix | 76.1 | 64.8 | 69.0 | 56.9 | 45.8 |
| default, final | 78.8 | 66.6 | 64.1 | 62.5 | 47.9 |

Runs vary by ~5% (the sampled text differs): the 4k and 12k gains are within that. Acceptance falls with a
file-heavy context (60-75% of drafted tokens kept, against ~78% on the six requests), and checks cost more.
Prompt reading is the same with and without the drafter (it only takes the last 2,048 tokens of a prompt).

**Prompt reading** (`bench-prefill`, chunks of 1024, two runs each, within 1%): 984 / 943 / 883 / 705 tok/s at
4k / 16k / 32k / 90k, against 918 / - / 835 / 682 before alpha2beta's packed XMX B-tile staging (PR #7: the
GEMM weight tiles staged in the XMX packed layout; logits identical on Q4_K_XL, MATCH on Q2_K_XL).

**HumanEval** (EvalPlus HumanEval+, 164 tasks, EvalPlus's chat instruction, greedy, reasoning effort low, up to
4,096 tokens, through the server; the generated code run in a bubblewrap sandbox without network):

| | HumanEval | HumanEval+ | generation | truncated |
|---|---|---|---|---|
| default (copy + DFlash2) | 94.5% (155) | 90.2% (148) | 92.1 tok/s (128.6k tokens in 23.3 min) | 5 |
| speculative decoding off | 93.3% (153) | 89.6% (147) | 67.2 tok/s (130.9k tokens in 32.5 min) | 7 |

+37% on a standard benchmark, scores equal within the greedy near-tie noise (a batched check sums in another order,
so a few answers differ; neither is more right on average).

**Acceptance study** (NumPy reference of SGLang's DFlash2 on recorded traces, greedy draft scored against the
temperature-1 samples), tokens per check with 7 drafted, full precision / 4-bit drafter:

| trace | DFlash2 | copy drafting (server settings) | copy first, else DFlash2 |
|---|---|---|---|
| new code | 2.92 / 2.89 | 1.03 | 2.91 / 2.89 |
| file edit | 4.50 / 4.42 | 2.56 | 6.22 / 6.19 |
| explanation + code | 3.17 / 3.13 | 1.04 | 3.15 / 3.10 |
| all | 3.56 / 3.50 | 1.39 | 3.90 / 3.86 |

Cut to 1 / 3 / 5 drafted tokens: 1.70 / 2.60 / 3.14 (4-bit). The published H200 figure (4.8 on HumanEval) is for
the BF16 target; this one is a 2-bit quantization the drafter was not trained against.

**Replay** (`tools/bench_spec`, the server's loop on fixed text, six traces, 11.9k tokens): plain 67.6, every
draft checked (7) 63, policy 82.8, + draft reuse 83.5, + back-off 84.5 tok/s (~15-20% of drafts reused, every
trace faster than plain). With the final cost averages 83.9 (25% unclamped averages had dropped it to 82.7).

**Docker:** the container starts the server without run.sh, so it ran without speculative decoding; the server
now reads ARCANGEL_SPEC / ARCANGEL_DFLASH2 from its environment and the installer's Docker route puts the drafter
in the mounted model folder: 85-101 tok/s on a short coding request in the container (67 before).

**Offload setup:** speculation stays off there; a batched CPU-expert prototype showed the CPU half is nearly
compute-bound on a 6-core Zen 3 (a check of 8 = 5.8x a token): see [docs/offload_speculative.md](docs/offload_speculative.md).

**The check's attention, part 2 (2026-11-29).** Local memory sets how many attention work-groups share a core: the
striped P.V's sums allocated for the sliding-window kernel too (where the per-token layout is used) took its check
of 8 from 3.8 to 6.2 ms; now only the full-attention kernel has them, and the sliding-window kernel keeps the
per-token P.V. Checks of 1 / 4 / 8 at 80k: 28.1 / 48.3 / 82.8 ms (per-token layout everywhere: 38.9 / 57.6 / 98.0).
Staging the relative-bias rows of a chunk in local memory (as the prompt attention does) was slower for the same
reason (+2.7 ms a check of 8).

**Rejected: int8 XMX for the check's Q8_0R matmuls.** The weight rows as XMX's A operand (8 x 32 int8 straight
from the value plane), the 8 tokens as B (padded to 16, packed once per input), a dpas per 32-block plus the
per-row / per-token block scales: correct (same KL), but 138 us a call against 33-67 for DP4A, latency-bound even
split-K over 16 sub-groups with the tile staged in local memory. At 8 tokens the DP4A kernel is already near the
memory floor for int8 weights (~50 us for ~20 MB), so XMX can win at most ~25% there; the check's cost is in the
experts (47%: IQ2 decode, not the dot products), the other dense formats and the head (~28%).

**Faster draft and check head (2026-11-29).** Replay (six traces) 86.0 -> 90.6 tok/s:
- the draft, 6.0 -> 4.0 ms: the drafter's LM head with 4 rows a sub-group and coalesced row loads (2.27 -> 1.46 ms),
  its matmuls with 2 rows a sub-group (1.55 -> 1.03 ms; 1 row 1.55, 4 rows 1.1), gate/up with 2 rows (0.59 -> 0.46
  ms); replay 86.0 -> 88.5
- the check's LM head with the same 4-rows layout (2.81 -> 1.79 ms a check of 8), and Q5_K dense weights on the
  DP4A batch path instead of the float path: checks of 4 / 8 from 2.17 / 3.46 to 2.10 / 3.32 decode steps; replay
  88.5 -> 90.6

**Cheaper checks (2026-11-29).** First a ceiling test: the check's IQ2 / IQ1 expert unpacking replaced by a plain
2-bit shift-and-mask of the same bytes (no codebook lookups; wrong values, timing only) took a check of 8 from 49.4
to only 45.8 ms. The codebook decode is ~7% of a check, not the bulk, so a faster unpack (a rewrite
around the native weight format) cannot pay for itself. Per part against a decode step (check of 8 at 2k):

| | step | check of 8 | ratio | from the routing |
|---|---|---|---|---|
| expert gate-up | 3.29 ms | 14.2 | 4.3x | ~4.1x (8 tokens touch ~4.1x a step's experts) |
| expert down | 2.08 | 10.9 | 5.2x | ~4.1x |
| dense projections | 3.10 | 7.6 | 2.4x | ~1-1.3x (read once for 8 tokens) |
| attention output | 1.04 | 2.2 | 2.1x | ~1-1.3x |

Floor for a check of 8 with the step's per-expert efficiency: ~2.3 decode steps. A +40-50% target needs ~1.6,
below what the routing allows on this card. Changes (all reloads of the 8 tokens' activations):
- dense check matmuls (`k_mv_batch_q8r`) with 2 rows a sub-group (4: slower), IQ3_XXS on the int8 path (0.78 ->
  0.25 ms): Q8_0 3.92 -> 2.82, Q6_K 1.87 -> 1.54, attention output 1.89 -> 1.49
- expert gate-up and down with 4 rows a sub-group (2 / 2: 47.1 ms, 4 / 4: 44.7, 8 / 4: 46.0), the rows' blocks
  decoded first and each token's activations loaded once for all of them, up to 8 tokens an expert tile (was 4:
  a popular expert was unpacked twice): down 10.9 -> 8.1
- the loop-control update (`k_vctl_up`) with a lane per (row, token) instead of 16 sub-group reductions a row:
  0.76 -> 0.31 ms

Checks of 2 / 4 / 8: 22.3 / 31.2 / 49.4 -> 21.6 / 28.5 / 41.2 ms (1.47 / 1.93 / 2.79 decode steps); at 80k
48.3 / 82.8 -> 44.5 / 72.9 ms for 4 / 8. Replay (six traces): 90.6 -> 96.3 tok/s (86.0 at the start of the day,
+12%). Server, temperature 1, the same benchmarks as the final ones above (speculative decoding off unchanged:
the decode step did not change):

| tok/s | new code | edit | B-tree | TypeScript | refactor | explain | all |
|---|---|---|---|---|---|---|---|
| default, 2026-11-28 | 86.8 | 119.9 | 75.0 | 92.2 | 85.7 | 75.8 | 88.3 |
| default, cheaper checks | 94.5 | 143.4 | 81.9 | 106.8 | 99.1 | 94.8 | 103.3 (+17%) |

At depth (new code, two seeds, 500 tokens), short / 4k / 12k / 30k / 90k: 78.8 / 66.6 / 64.1 / 62.5 / 47.9 ->
89.8 / 75.4 / 74.3 / 70.7 / 52.0. More than the replay's +12%: some is sampling (the text differs run to run),
some is the policy checking more and longer drafts once checks are cheaper, which a fixed-text replay
understates. Routing measured on the six traces (`tests/route_stats`, `bench/route_stats.py`): a check of 2 / 4
/ 8 touches 12.8 / 19.9 / 30.1 distinct experts a visit (80 / 62 / 47% of separate steps'), half of them for one
token; per expert a check costs about what a step does, so XMX for multi-token experts could save ~10% of the
experts at most. Left alone: the mix kernels (a work-group per token and slot, latency-bound, ~0.3 ms each at most) and a
two-stage draft head (slots 4-7 only when worth it: ~0.6 ms on some drafts, loses the draft reuse).

**Next:** int8 XMX for the LM head (~1.5 ms of the draft) and the check's dense layers; the check's experts and
attention at depth (a check of 8 is still 4.2 steps at 80k); arbitration between copy matches and DFlash2
on refactors (copy proposals of code being changed are kept less often); the Docker route (the drafter folder
is not mounted in the container yet).

## Offload setup (2026-11-24, UD-Q4_K_XL on the B580)

- Placement: the 12 single-pass layers' experts (8.3 GiB) in pinned RAM: half of the expert bytes, a quarter
  of the per-token expert reads (the loop core runs 3x). GPU weights 8.1 GiB, less than Q2_K_XL's 8.5.
- GPU reading the experts over PCIe: ~6-9 GB/s, decode ~11-17 tok/s. CPU computing them (AVX2 int8): 0.53
  GB per token at ~37 GB/s (DDR4 dual channel, 6 threads; 3 threads slower, 12 no faster): 32 tok/s.
- Hot-expert cache: routing in the offloaded layers is skewed (top 8 / 16 / 32 of 128 experts per layer
  serve 29 / 44 / 64% of activations on opencode traffic; a recency cache does worse than frequency). The
  cached chosen experts run on the GPU concurrently with the CPU: CPU 13.9 -> 9.9 ms per token at 8 slots,
  36-37 tok/s. Auto size = free VRAM above 768 MiB (13 slots at 96k).
- Pitfalls found: q.memcpy between two host buffers goes through driver staging (minutes for 8 GiB: use
  memcpy); with vm.swappiness 150 the model file's page cache made the kernel swap the experts out, so the
  GPU's reads stalled (prompt reading > 5 min for 4k tokens): the loader drops copied file pages when
  offloading; a Q8_0 embedding was repacked but read in the file layout (garbage, then a GPU hang).
- Prompt reading: the GPU read each chunk's offloaded experts over PCIe (8.6 GB/s): 368-385 tok/s at 4k. Now
  each offloaded expert tensor is copied into the cache's VRAM by the copy engine (14.1 GB/s) before its
  kernel: 470 tok/s at 4k, 452 at 16k; the cache is refilled after the prompt (~60 ms). (2026-12-01: when the
  cache is smaller than a layer's gate-up tensor, as with the drafter's VRAM set aside, that tensor fell back to
  PCIe reads, 25% slower prompts; it is now staged in expert ranges that fit, each on its own tiles.)

## Offload: speculative decoding (2026-11-30 / 12-01)

Details and every measurement: [docs/offload_speculative.md](docs/offload_speculative.md). B580, UD-Q4_K_XL with
layers 0-5 and 18-23 in RAM, 96k, 4-bit KV, copy drafting + DFlash2, greedy through the server:

| | speculation off | first version (11-30) | now (12-01) |
|---|---|---|---|
| prose | 44.2 tok/s | 46.2 | 51.4 |
| new code (1,200 tokens) | 42.8 | 51.9 | 59.3 |
| file rewrite (~2,300 tokens) | 44.9 | 73.4 | 87.0 |
| new code / rewrite after a 55k prompt | 38.0 / 38.7 | | 49.6 / 65.0 |

- **A check runs the CPU's experts for all its tokens at once** (`CpuExperts::run_batch`: each distinct expert read
  once, token count a template parameter so the accumulators stay in registers, down projection in row tiles). A
  check of 2 / 4 / 8 tokens costs 1.34 / 1.76 / 2.53 decode steps.
- **Where a check's time goes** (`INK_CPU_TIME=1`, ~6 tokens): first 77-82 ms = CPU experts 43-47, the GPU's looped
  core (CPU idle) 27, submitting ~1,000 kernels 8. Now ~69 ms = CPU 34-36, GPU 31-32, host 2.6.
- **The checks feed the hot-expert cache's counts**: before, only plain steps did, and with speculation on most tokens
  come from checks. Hits 14% -> 27%, +6-7%.
- **Command-graph segments** cut where the host works (wait for the routing, run the CPU's experts): host time per
  check 7.6 -> 2.6 ms.
- **The GPU takes the uncached experts most of the check's tokens share, reading them from RAM over PCIe**
  (`vpcie_pick`): an expert costs the GPU ~0.45 ms whatever its token count, the CPU ~0.07 ms per (token, expert) pair.
  The split calibrates itself after each layer (settles at a cost ratio ~5 here). ~+5%.
- **The limit is the RAM.** A CPU layer of a check reads ~110 MB of experts (CPU and PCIe together) in ~3 ms, ~37 GB/s
  on this DDR4: staging the PCIe experts in VRAM first (14 GB/s copies against ~9-10 GB/s kernel reads) changed
  nothing. More cache slots would help, but VRAM is full with the drafter (~380 MiB free with the desktop).
- Dropped: 12 threads (slower), other cache refresh intervals and decays (same hits), a cache of recently used experts
  (simulated: no better than frequency at the same size), pipelining two half-checks (estimated ~6%).

## Two cards: tensor parallel (2026-11-30 / 12-01)

Design and history: [docs/tensor_parallel.md](docs/tensor_parallel.md). Every layer split in half across the cards,
two exchanges per layer visit (96 per token).

- **Only measured with both halves on one B580** (`test-tp`, UD-Q2_K_XL): same answers as one card; decode 23.0 ms
  against 14.9 ms single, checks of 8 56.8 against 39.8 ms, prompt reading 537 against 712 tok/s. With both halves on
  one GPU the work runs one after the other, so these say nothing about two cards' speed.
- **Two Arc Pro B70s (a user, Arrow Lake board, no peer-to-peer):** the first exchange scheme (the GPU waits on the
  other card's event) crashed on the first request; a host-synchronised one served at 151 tok/s with speculative
  decoding. Now one scheme for all: each card's host thread waits for its own copy, the graph segments stay. On the same two
  B70s it ran clean (an hour of live use, ~784k prompt tokens, no faults): ~118-132 tok/s with speculative decoding
  at short context, 85 tok/s over the live hour at up to 98k. Probably near one B70: the 96 exchanges a token go
  through host memory there; a single-card baseline is still to be measured.
- Exchange cost on one B580 (`test-link`): 3.3 us a hop between kernels on two queues, 5.3 us between graph segments.
- **Two Arc Pro B70s, AM4 board, peer-to-peer working** (issue #13, v1.1.0, UD-Q4_K_XL, 8-bit KV, copy drafting
  and DFlash2; temperature 0.6, median of 3 runs in each of two sessions):

  | | one B70, 512k | two B70s, 512k | two B70s, 1M |
  |---|---|---|---|
  | prompt, 7,669 tokens | 1,216 tok/s | 1,683 | 1,683 |
  | short prose, 400 tokens | 76.4 | 86.8 | 78.2 |
  | code, 1,200 tokens | 104.9 | 132.1 | 119.7 |

  No faults over ~1 h, ~12 restarts and a 320k-token prompt (931 tok/s prompt, 48.4 tok/s decode on it, the hidden
  fact recalled). 1M decoding 9-10% slower than 512k was the allocated-context cost below, fixed 2026-12-02.

  Rerun on nightly `ea8fdf5` (the fix and the check graphs; 4 sessions per two-card row, 2 per one-card row):

  | | one B70, 512k | two B70s, 512k | two B70s, 1M |
  |---|---|---|---|
  | prompt, 7,669 tokens | 1,220 tok/s | 1,681 | 1,680 |
  | short prose, 400 tokens | 83.4 (+9%) | 94.1 (+8%) | 93.0 (+19%) |
  | code, 1,200 tokens | 119.5 (+14%) | 154.3 (+17%) | 154.8 (+29%) |

  1M now runs as fast as 512k. Short prose varies a lot between sessions (81-118 tok/s, the reasoning length and so
  the draft acceptance change), so differences under ~5 tok/s are noise; some 1,200-token code answers end at the
  token limit. Both cards at 99% load and ~230 W each during decode.
- **Speculative checks as graph segments (2026-12-02).** With two cards the checks were submitted kernel by kernel,
  so after each of the 96 exchanges the host submitted the next layer's kernels while the GPU waited. They are now
  recorded at load like decode, split at the exchanges (`INK_TP_VGRAPH=0` goes back). On one B580 with both halves
  no change (56.3 -> ~57 ms a check of 8, within noise), as expected: there the waits overlap the other half's work.
- **Where a two-card step goes (`INK_TP_TIME=1`, two B70s with peer-to-peer, 1M, issue #13).** A decode or check
  operation takes ~21.5 ms with 96-97 exchanges: ~92% is each card waiting for its own GPU, ~0.16-0.20 ms waiting for
  the other card, ~1.75 us an exchange (0.8% of the step). The two cards are balanced to < 0.05 ms. So the exchanges
  have nothing left to give; what remains is the GPU work itself (the kernels a token runs), as on one card.
  - Check graphs on (the default) against `INK_TP_VGRAPH=0`: 1.65-1.8 against 3.65-4.4 us an exchange and ~2.4x the
    wait for the other card; code decode at the low end of its range without them. Kept on.
  - `INK_TP_SPIN=1`: no gain, the own-GPU wait ~1 ms longer (two polling threads on a 6-core CPU). Kept off.
  - Long prompt checks (7,669 tokens, 128 exchanges, ~230 ms): shard 1 waits 4.5 ms for shard 0, < 2%.
- **Prompt chunk on two B70s:** 1,024 -> 1,680 tok/s, **2,048 -> 1,755 (+4.5%)**, 4,096 -> 1,715, 8,192 -> 1,660;
  decode unchanged. On a B580 (G21) 2,048 gains nothing (8k prompt 982 -> 975, 32k 867 -> 880 tok/s) and 4,096 does
  not fit at 96k, so the automatic chunk is 2,048 only on chips with >= 32 Xe-cores (`ARCANGEL_CHUNK` sets it).

## KV cache

Selectable: `--kv-bits 8` (int8) or `4` (default in the service, 96k context); layout head-major
`[kv head][token][128]`, one f16 scale per 32 values. The 8-bit notes:
int8 with one f16 scale per 32 values (q8_0-style), every slot. Accuracy vs llama.cpp unchanged (KL within
noise of the f16 cache); decode at 30k improved 38 -> 41 tok/s (half the bytes per key). 64k fits; 32k with an
f16 cache was the limit before. f16 source backup: `src.bak-f16kv/`.

## Prompt GEMMs on oneMKL, decode DP4A and small-kernel fixes (2026-12-03, B580)

UD-Q2_K_XL on one Arc B580. Prefill: `bench-prefill MODEL 8192` with `INK_DQ=64 INK_DQE=1 INK_CHUNK=c`; decode:
`bench-decode MODEL 64 1024 graph [START]`. Correctness: `test-forward ref/p1 graph` MATCH (KL 0.0003-0.0026) and
`prefill-logits` + `tools/logits_kl.py` against the old path (same top token on every row).

**Prefill, 8k prompt: 974 -> 2,476 tok/s** (oneMKL build, now the default when oneMKL is found):

| | chunks of 2048 | chunks of 4096 |
|---|---|---|
| before (chunks of 1024, own XMX kernels) | 974 | |
| oneMKL hgemm on fp16 scratch (weights unpacked per GEMM, experts one at a time) | 2,056 | 2,331 |
| + K/V window unpacked once per chunk for attention | **2,158** | **2,476** |

- Expert fp16 scratch overflowed: raw 2-bit products reach ~1e5 (fp16 max 65,504) and gave all-NaN logits, which a
  speed benchmark does not notice. Inputs are now pre-scaled by expert scale x 256 and divided out after the GEMMs.
- Prompt attention unpacked each cached key once per 16-query block (~65x a key); one fp16 pre-pack per chunk in the
  matrix-unit layout: attention 842 -> 625 ms per 8k prompt (`INK_KVP=0` goes back).
- At 4096 the expert unpack is write-bandwidth bound.

**Decode: 69.7 -> 84 tok/s** (14.34 -> 11.9-12.0 ms/token at short context; 78.7 tok/s at 8k). Speculative checks of
8 tokens 41 -> 28.8 ms (2.8 -> 2.35 decode steps).

| Change | Effect (ms per token unless noted) |
|---|---|
| int8 dot products as `__spirv_SDotKHR` (`INK_SPV_DOT`, needs `-spirv-ext=+SPV_KHR_integer_dot_product`) | gate-up 3.10 -> 2.37, Q2_0 down 0.68 -> 0.37, NVFP4 down 1.04 -> 0.88; bit-identical |
| codebook staged in local memory for gate-up (`grid64()` now knows the R formats) | ~1 tok/s |
| LM head on DP4A by default (`INK_MVQ8` bit 2) | 0.99 -> 0.60 (435 GB/s) |
| depth mix with a compile-time state count | three mixes 0.90 -> 0.59 |
| MXFP4 (blk.20 down) converted exactly to NVFP4R at load | 0.23 -> ~0.035 |
| IQ3_XXS dense rows (blk.20-22 attn_q) on DP4A | 0.23 -> 0.14 |
| fused: FFN input int8 copy in mix / norm, down activations in the gate-up epilogue, attention sinks in qkv_post (`INK_FUSE=0`) | ~0.08 |

What made the difference, and the traps:

- **`sycl::ext::oneapi::dot_acc(int32, int32, int32)` is byte-wise C++.** IGC recognises the dp4a but adds four byte
  moves per operand: 128 of the gate-up loop's 277 moves. The SPIR-V builtin keeps the operands packed (62 -> 27
  instructions in a 4-dot test). Every DP4A kernel (decode, checks, drafter) uses the one `dp4a` helper.
- **`INK_STAGE` never worked for decode**: `grid64()` listed the GGUF formats, not the repacked R ones the kernels
  use, so nothing was staged; the "no difference" row below measured nothing. With it fixed, local-memory codebooks
  help gate-up 5-15% (but cost IQ1_S's 16 KB per work-group in some kernels; they now allocate it only when staging).
- **Decode gate-up is ALU-bound, not lookup- or memory-bound.** Microbenchmark (8 experts x 2304 rows, random
  weights): the same loads without arithmetic run at 430-450 GB/s; without the codebook lookups only 15-25% faster.
  After the dot fix, sign-mask building is ~60% of the remaining instructions.
- **Runtime-indexed register arrays go to scratch**: `k_mix` with `sc[13]` indexed by a runtime count took 8-12 us a
  call against 4-6 with the count as a template parameter.
- Profile-mode times of small kernels are distorted (events, no graph): a fused router looked 0.18 ms slower there and
  attention chunk sizes looked very different while graph time did not move. Decide on graph-mode wall time,
  alternating A/B runs in one session (the card drifts ~1.5% over hours of tests).
- Kernel launches are cheap in a graph (0.7-1.1 us for a tiny kernel); the small per-visit kernels cost 3-8 us each
  from chains of dependent loads and reductions inside them.
- Attention at 8k (graph mode, `INK_ATT_DBG`): scores 0.52 ms and P.V 0.62 ms a token, 0.54 ms even at position 0:
  mostly a fixed chain per visit, not bandwidth (the next target).

## Speculative checks and policy (2026-12-03, B580)

Aim: double decode with speculative decoding on. UD-Q2_K_XL, 96k context, 4-bit KV. Server at temperature 0
(`bench/sbench.py`); replays with `bench-spec MODEL TRACE N_PROMPT --mode both --ck 7 --ck-long 15 --dflash2 DIR`,
which runs the server's loop in C++ on recorded token traces (a greedy trace keeps a draft token only if it matches).
Correctness: `test-forward` MATCH, and checks of 8 / 16 give the step path's argmax on 168/168 and 335/336 tokens
of a real greedy trace.

| | before | after |
|---|---|---|
| server: edit (copy-heavy) | 227 tok/s | 258-268 |
| server: new code / short prose | 139-154 / 132-141 | 142-161 / 142-144 |
| server: after an 87k prompt | 63-72 | 73-86 |
| replay: code / prose | 141 / 131 | ~170 / ~154 |
| check of 8 at 2k / at 80k | 27.8 / 48.8 ms | 26.3 / 39.0 ms |
| decode step at 80k | 16.5 ms | 15.4 ms |

| Change | Effect |
|---|---|
| DFlash2 check-size policy: cost defaults re-measured (a check of 8 was priced at 53 ms, it costs ~27; a size it never picked was never re-measured), unmeasured sizes scale with the measured step, acceptance per confidence bin learned while serving | code replay 144 -> 173 tok/s (checks of 8 picked half the time instead of never) |
| 16-token checks on the fast path (were the prompt path: 268 ms for 12 tokens, 24+ failed) | 42 ms a check of 16 (2.64 ms a token vs 3.3 for 8) |
| copy drafts 7 -> 15 tokens after one kept whole (server, `--ck-long`) | edit replay 233 -> 266 |
| `k_vattn_x`: a check's full attention on XMX (fp16 K/V tiles, online softmax, next tile's raw K/V prefetched into registers, Q staged in the tile's space) | 80k, check of 8: 22.3 -> 12.4 ms of attention |
| striped P.V without local float atomics (stripes added in turn, a barrier apart) | 80k, check of 8: 25.8 -> 22.3 ms |
| sliding-window checks: V rows copied to local memory by the thread scoring the key | check of 4: 1.71 -> 1.29 ms |
| decode attention, 4-bit cache: each V row read once for the three query heads (16 key stripes, 8 dims a lane) | 80k: 4.6 -> 3.4 ms a step |
| LM head of checks of 4 / 8 on XMX (lane per row unpacks into an int8 B tile in local memory, activations as A tiles) | check of 8: 1.23 -> 0.80 ms |

Limits found (why 2x did not happen):

- **Plain decode cannot double**: ~2.9 GB of weights a token (the core's 12 layers run three passes: 48 visits) at
  456 GB/s is a 6.4 ms floor; a step is 12 ms.
- **A check of 8 has a ~14 ms memory floor** and costs ~26: 3.8x a step's expert bytes (30 distinct experts a visit
  for 8 consecutive tokens, `route-stats`), dense weights once, ~6 ms of small per-visit kernels. The checks'
  gate-up runs its base path at ~354 GB/s (~78%); its per-token dot products are 27% of it at 8 tokens.
- **The drafter has no fine-tuning headroom against the quantized target**: with fixed 7-token drafts DFlash2 is
  accepted as often against UD-Q4_K_XL as against UD-Q2_K_XL (code 63% / 61%, prose 38% / 41%). With today's
  acceptance even ideal kernels give ~280 tok/s on code.

Tried and rejected:

- XMX dense matvecs for checks (lane per row): dense jobs have ~10k rows a visit, so ~40 work-groups each walking
  long rows; slower than the dp4a kernel everywhere (`wo`, check of 4: 0.96 -> 1.55 ms).
- XMX attention for checks of 2 / 4 (its cost hardly depends on the rows: 12-13 ms at 80k vs 7.3 / 10.0); 64-key
  tiles (more prefetch registers: 29 ms); 1024-key chunks (no faster, too few work-groups at short context);
  fewer than 32 query rows per tile gave wrong results for checks of 2-4 (not understood).
- XMX head for checks of 2 (0.73 vs 0.61 ms) and 16 (3.1 vs 2.4 with 2 rows a sub-group); for DFlash2 drafts it is
  a wash (2.6-2.7 ms a draft either way).
- Top-k and expert grouping fused in one work-group: 0.69 vs 0.62 ms a check of 8 (both kernels are latency-bound
  inside). Capped grid for the checks' gate-up (no gain: the codebook staging was not the cost). The large register
  file for the JIT (`-ze-opt-large-register-file`): everything slower.

Traps: the dev build JIT-compiles a changed kernel on its first use, inside a timed replay (a 170 tok/s run read
105); warm up after each rebuild. `bench-spec` needs the server's `INK_RESERVE_MB=330` while the engine plans, or
the prompt scratch takes the drafter's VRAM (it now sets it itself).

## Long prompts (2026-12-04, B580)

UD-Q2_K_XL, 96k context, 4-bit KV, an 86k-token prompt through the C API as the server runs it (DFlash2 loaded,
330 MB reserved for it while the engine plans): 109.7 s -> 83.3 s -> **65.9 s** (784 -> 1,305 tok/s). Correctness:
`test-forward` MATCH; 40k-prompt logits against the previous code, same top token on every row.

- **Drafter taps turned off the visit-major path for the whole prompt** (`prefill_vmajor` returned early with taps on),
  while DFlash2 only reads the last window + 64 tokens. The whole chunks before those now run visit-major without
  taps (`enable_taps` takes the horizon): 109.7 -> 83.3 s, the same as without the drafter.
- **Attention was 41 of the 83 s.** Past the packed window (16k keys) every 16-query block unpacked every key from the
  cache (64 times a key in a 1024-token chunk); at 32k the old kernel's time split softmax 29%, staging 27%, P.V
  21%, QK 11% (`INK_ATT_SKIP`). New kernel for those key ranges (`FA2` in `prefill.cpp`): a sub-group owns 8 query
  rows from start to end (softmax in registers on the S accumulators, sub-group reductions, only the f16 P through
  local memory), 40 query tokens a work-group, double-buffered 32-key tiles straight from the 4-bit cache with one
  barrier a tile: attention at 32k 6.45 -> 5.67 s, at 86k 41.3 -> 29.8 s. Up to 16k keys the old kernel on the packed
  window stays faster (16k prompt 1.84 vs 2.01 s), so each chunk takes the kernel for its key range.

Then, with the server's real VRAM (the drafter loaded, 96k context; `bench-prefill` without a drafter reserve
overstated it):

| | 8k | 32k | 86k |
|---|---|---|---|
| chunk score picked 256 x 7 | 1,214 tok/s | 1,354 | 1,094 |
| time-per-token score (512 x 3), the new kernel for every key range (512 x 4) | 1,546 | 1,613 | 1,318 |
| one 384 MB margin, the server reserving the drafter's 360 MB (512 x 5) | 1,554 | 1,676 | 1,361 |
| drafter taps for the last 1,088 tokens (was 2,112) | 1,692 | 1,698 | 1,367 |
| the tail chunks read visit-major with their taps (tap buffers for 3 chunks: 57 MB, reserve 360 -> 420 MB) | **1,873** | **1,743** | **1,379** |

At 64k / 48k context (KV 666 / 522 MB) the same setup reads 8k prompts at 2,054 / 2,062 tok/s (1024-token chunks);
with a small context and no drafter 2,498 (1024 x 8) to 2,580 (4096, `INK_FA2=1`). Lowest free VRAM through a server
run: 297 MB. What is still unplanned: each check size's command graph (~27 MB each, ~110 MB for 2 / 4 / 8 / 16) and
~58 MB of the prompt path's runtime allocations, inside the margin. The plan matches the engine's allocations within
~10 MB (its decode allowance was 64 MB for ~7 MB allocated).

- The new kernel everywhere instead of the old one on the packed window up to 16k keys: 8k prompt 2,112 -> 2,052 tok/s,
  16k 2,022 -> 1,997, for 67 MB at 1024-token chunks. The bias table stays: without it 8-19% slower.
- Margins: the engine kept 512 MB + the reserve, the drafter another 512 MB after its state. A server run's lowest
  free VRAM was 453 MB; with one 384 MB margin 352-368 MB (three runs, the drafter loading each time). About 200 MB
  of the margin goes to allocations after start-up (check graphs, library workspaces).
- Drafter horizon: a 29k-token code prompt + 800 greedy tokens keeps 65-69% of drafted tokens with 64 to 2,112
  prompt tokens of features; a 2k-token file edit 270-273 tok/s at 1,088 and 2,112, 263-265 at 576.
- Lending the drafter's weight VRAM to the prompt path during the chunks before the horizon (restored from a host copy
  in ~25 ms): no gain, the engine's own plan already allowed larger groups than the 265 MB held.

Tried and rejected:

- Packing the whole key range in 16k segments (state carried between segments): 86k attention 41 -> 74 s. The packed
  window is f16, 4x the 4-bit cache, and a 67 MB segment does not stay in the 18 MB L2, so each of the 64 query
  blocks re-read it from memory.
- In the new kernel: two row tiles a sub-group (15.5 s at 32k, spills), 128 registers (10.9 s), 64-key tiles (one
  work-group a core for local memory). First version: scalar f16 stores staging V and precise `exp` cost 3.08 vs 2.01 s
  at 16k.
- KV cache in system RAM (asked): decode reads the full-attention K/V every token (~740 MB at 80k): ~57 ms over PCIe
  4.0 x8 against ~1.6 ms from VRAM.

## Decode cost of the allocated context (2026-12-02)

Decode and check attention split the keys into 256-key slices, a work-group per slice. The command graph is recorded
once, so the grid covers the whole allocated cache, not the filled part: empty slices returned early but still wrote
a placeholder partial each (a check wrote one per token in it), and the combine kernel read every slice. So the cost
grew with `--n-ctx`, not with the conversation. Now empty slices write nothing and the combine stops at the last
filled slice (bit-identical: the skipped partials were the ones that contributed nothing).

| B580, UD-Q2_K_XL, 1,500-token prompt (`test-verify`) | 8k context | 96k context |
|---|---|---|
| decode step, before / after | 15.0 / 14.7 ms | 15.3 / 14.8 ms |
| check of 8 tokens, before / after | 40.3 / 39.8 ms | 41.7 / 39.6 ms |

The cost was linear in the allocated context, so it mattered most on the 24-32 GB cards' 512k-1M setups: on two Arc
Pro B70s, 1M decoded 9-10% slower than 512k (issue #13).

## Decode profile (reference points, 2026-11-24)

Short context, 16 ms per token: experts ~5.9 ms (gate_up IQ2_S 1.5, NVFP4 down 1.3), projections + wo ~3.5
ms (~365 GB/s), head 1.0 ms (Q4_K, 264 GB/s), ~3 ms of small per-visit kernels (mixes, controllers, router,
norm; 48 visits each), attention 1.5 ms at 0 rising to ~6.5 ms at 30k. The whole token reads ~2.7 GB of
weights: 5.9 ms at full bandwidth. Profile with `bench-decode MODEL 32 32768 profile START` (profile timings
of small kernels are distorted; trust graph-mode wall time).

Note: `swa_chunk` / `INK_SWA_CHUNK` has no effect on graph-mode runs (the graph is recorded at construction).

## VRAM headroom

The desktop (Hyprland, quickshell, Chromium) holds ~1 GB of VRAM and it moves: after the weights load, free
VRAM has measured 1.8-2.2 GB. 64k context needs ~1.3-1.5 GB plus the 512 MiB margin, so start-up at 64k can
fail when the desktop is busy (the planner refuses rather than spill).

## Lunar Lake iGPU (Arc 140V / lnl_m) and UD-Q4_K_M optimizations (2026-11-26)

Measured on an Intel Core Ultra 7 258V (Arc 140V iGPU, 8 Xe2 cores, 128-bit LPDDR5X-8533, 30.88 GiB OS-visible UMA), oneAPI 2026.0, Unsloth `UD-Q4_K_M` (32k context). Sustained GPU read bandwidth on `Q8_0R` dense kernels is **103-106 GB/s** (`proj:Q8_0R` 9.78 ms, `head:Q8_0R` 4.64 ms, `wo:Q8_0R` 3.62 ms). `UD-Q4_K_M` reads **3.95 GB** of active weights per decoded token (~37.2 ms / 26.9 tok/s bandwidth ceiling).

All kernel/numeric changes were verified against pre-edit `libinkling.so` logits on a 16-token prefill + 8 greedy decode steps (`prefill` KL `0.000000`, decode steps KL `0.000016-0.001493`, 9/9 top-1 token matches, and `ink_step_argmax` matching `np.argmax`).

### Summary of changes

- **UMA memory handling (`src/device.cpp`, `src/model.cpp`):** On `host_unified_memory` devices, Level Zero's `ext_intel_free_memory` reports raw Linux `MemFree` (ignoring reclaimable file page cache and the TTM shrinker pool), causing `Model::check_fits` to reject loads falsely; skipping `free_memory` on UMA falls back to `total_bytes`. Enabling `g_release_on` on UMA drops mmap'd GGUF page cache (`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`) after GPU upload so unified memory does not hold a duplicate ~16 GB copy. CPU expert offloading (`INK_OFFLOAD`) is not used on UMA because CPU and GPU share the same LPDDR5X bus and package TDP.
- **`gate_up:NVFP4R` DP4A + `INK_GUR=2` (`src/fast.cpp`, `CMakeLists.txt`):** Added `q::NVFP4R` to `has_q8()` and `k_gate_up_r` using `fp4x4()` + `dot_acc` (`dp4a`) with 4-row activation reuse (`18.08 -> 12.60 ms` at `INK_GUR=4`, `-> 12.13 ms` at `INK_GUR=2`). `CMakeLists.txt` sets `-DINK_GUR=2` only when `INK_AOT_TARGETS STREQUAL "lnl_m"`, keeping `INK_GUR=4` on discrete Battlemage.
- **`down:NVFP4R` (`8.66 -> 7.51 ms`, `src/quant.h`, `src/fast.cpp`):** Replaced `sycl::ldexp` in `q::ue4m3()` with bit-identical IEEE-754 bit-cast math, simplified `fp4x4()` byte-wise negation, shared `nvfp4_q8_dot()`, and hoisted `int4` activation loads out of the row loop in `k_down_q8()`. (`INK_DR=4` tested slower at `8.75 ms`, so `INK_DR=2` was kept.)
- **`Q5_K` -> `Q5_KR` repacking + DP4A (`2.64 -> 1.43 ms`, `1.33 ms` at `INK_GUR=2`, `src/quant.h`, `src/model.cpp`, `src/kernels.h`, `src/fast.cpp`):** Added planar `Q5_KR` repacking (16 B low nibbles, 8 B `[qh u32, sc, m]`, 4 B `d`/`dmin`), `lane_dot`/`step_decode`, and `unit_q8x` DP4A; also sped up 2048-token prefill from `174.8` to `198.2 tok/s` (`chunk=256`).
- **Server latency (`14.94 -> 20.81 tok/s` live greedy, `src/fast.*`, `src/capi.cpp`, `server/inkling_server.py`):** Added 2-stage GPU `k_argmax` (`step_argmax` / `ink_step_argmax`) transferring 4 bytes instead of 804 KB of logits on greedy (`temperature <= 0`) decoding, replaced O(N^2) full-block `OutputParser._flush()` detokenization with O(1) incremental anchor-window decoding, and skipped the extra final `step()` when hitting `max_new` or `n_ctx`.

| Benchmark (`UD-Q4_K_M`, 32k ctx, Arc 140V) | Before | After |
|---|---|---|
| Decode (`graph`, 8-bit KV, pos 0) | 17.90 tok/s (55.87 ms) | **21.08 tok/s (47.44 ms)** |
| Decode (`graph`, 4-bit KV, pos 0) | 17.91 tok/s (55.84 ms) | **21.10 tok/s (47.40 ms)** |
| Decode (`graph`, 8-bit / 4-bit KV, pos 16000, `INK_GUR=4`) | 16.04 / 16.31 tok/s | **18.33 / 18.56 tok/s** |
| Prefill (2048 tokens, `chunk=256` / `512`, `INK_GUR=4`) | 174.8 tok/s (`chunk=256`) | **198.2 / 225.8 tok/s** |
| Live server (`--chunk 512 --kv-bits 8`, greedy 512 tok) | 14.94 tok/s (mean) | **20.81 tok/s** (24.61 s) |

## Unpacking cost and NVFP4 decode (2026-11-30, B580)

Bandwidth each decode kernel reaches (UD-Q2_K_XL, pos 1000; peak 456 GB/s): Q8_0 340-390 GB/s; NVFP4 268; the
codebook and 2-bit formats 135-206 (IQ1_S 135, IQ2_XXS 164, IQ2_XS 171, Q2_0 178, IQ2_S 206). The low-bit expert
formats are limited by unpacking (codebook gathers, bit shuffling), not memory. UD-Q4_K_XL and UD-Q4_K_M keep the
model's own NVFP4 experts in layers 0-19 (Q8_0 / Q5_K in 20-23), so on every Q4 recipe NVFP4 is most of the bytes.

- **NVFP4: 8 codes per word (`fp4x8`).** The magnitudes of all 8 nibbles of a word are computed at once (they fit
  in a nibble: <= 12), then split into two words of int8 and signed per byte as `(v ^ m) + (m & 1)`, which needs no
  negative zeros: the repack (model.cpp) rewrites code 8 as 0. Exact against the old decode and the E2M1 table on
  all 2^32 words. Q4_K_XL offload recipe (layers 6-17 on the GPU): gate_up 2.79 -> 2.65 ms (308 -> 325 GB/s), down
  1.58 -> 1.37 ms (271 -> 315 GB/s). With the conversion removed entirely (`INK_NVFP4_LIGHT`, wrong values, a
  ceiling measurement) the kernels reach ~350 GB/s, so the rest of the gap to Q8_0 is kernel structure.
- **IQ2_XXS / IQ2_XS signs computed (`ksign8`)**: the 8th sign bit is the parity of the 7 stored ones, one popcount
  instead of a table gather per 8 values. IQ2_XXS 0.87 -> 0.81 ms, IQ2_XS 0.43 -> 0.40 ms.
- End to end (graph decode, 32k context, against main built the same day): UD-Q2_K_XL 15.16 -> 14.95 ms/token at
  pos 1000 (66.0 -> 66.9 tok/s), 16.76 -> 16.57 at pos 30000; UD-Q4_K_XL offload 20.5 -> 20.1 ms/token.
- Tried, slower: down with 4 rows per sub-group (`INK_DR=4`, 1.37 -> 1.60 ms), gate_up with 8 (`INK_GUR=8`, 2.65 ->
  3.22 ms), explicit software pipelining of the NVFP4 gate_up loads (2.65 -> 2.93 ms).
- Removing unpacking from the Q2 recipes would mean expanding the codebooks: lossless 3-bit (2-bit level + sign)
  costs +0.9 GiB for the loop-core layers alone, which a B580 at 96k does not have, and the IQ2 grid levels
  (8, 25, 43, 62) are not evenly spaced, so a small decode step would remain.

## Dense Q4_KR / Q6_KR matvecs on DP4A (2026-12-01, Arc 140V)

Measured on `Inkling-2-Mini-Uncensored-Q4_K_M.gguf` (dense `proj` / `wo` in `Q4_KR` and LM `head` in `Q6_KR`, unlike Unsloth `UD-Q4_K_M` which uses `Q8_0R`). The dense per-token projections are ALU-bound, not bandwidth-bound: `proj:Q4_KR` ran at ~67 GB/s
against the ~106 GB/s sustained read ceiling because every 32 values cost 16 nibble extracts and 16
`fma`. Quantising the matvec input to int8 (one `f16`-free float scale per 32 values, llama.cpp q8_1
style) and running the weights through `dot_acc` (`dp4a`) removes that: the nibble extraction happens
once per 4 values, and the sub-block minimum is folded into a per-block sum instead of 32 multiplies.

| Kernel (per decoded token) | float path | DP4A int8 |
|---|---|---|
| `proj:Q4_KR` | 7.22 ms | **5.57 ms** (1.30x) |
| `wo:Q4_KR` | 2.71 ms | **2.21 ms** (1.22x) |
| `head:Q6_KR` (`INK_MVQ8=7` only) | 4.67 ms | 4.65 ms (no gain: already read-bound) |
| Graph decode, pos 0, 4-bit KV (`INK_MVQ8=3`) | 44.18 ms, 22.64 tok/s | **42.45 ms, 23.56 tok/s** |

Verified against the same build with the path disabled: a 300-token prompt and 8 greedy decode steps
through `libinkling.so` gave 8/8 decode top-1 matches (9/9 with prefill), KL 3.3e-3 mean / 1.05e-2 max
(`INK_MVQ8=3` vs `0`, the usual range for a quantised path), while broken intermediate versions were
KL 4-10 with 0-1/8 matches - always gate on logits, not on wall time.

What made it work, and the traps:

- **Sub-group coalescing is what pays.** One lane per 32-byte group (64 values, both nibble halves)
  measured *slower* (6.37 ms): each lane then streams 32
  contiguous bytes, so every load instruction strides 32 B across the sub-group. Lanes taking
  consecutive 16-byte blocks (half a group: 16 values of chunk `2g`, 16 of chunk `2g+1`) make each
  load one contiguous 256-byte run and reach 5.57 ms. The `cols % 64 == 0` requirement comes from the
  pair of chunks in a group.
- **The min correction needs the right sum.** `Q4_K` weights are `d*sc*q - dmin*m`, so the second
  term is `-dmin*m*sum(x)`. `k_quant_x` stores `sum(x)` per 32 values; `k_quant_act` (the expert
  down path) stores the integer sum of the quantised values instead, and each consumer matches its own
  quantiser. Feeding the dense path `k_quant_act` sums subtracts the minimum ~127x too strongly
  (KL 10). A lane that covers only half a block must also form its own half sum (`dp4a` with
  `0x01010101`) and scale it by the block's activation scale, rather than reusing the block sum.
- **Not every dense input is `D` wide.** `wo` reads the whole attention output (`n_head * head_dim` =
  3072, not 2304); quantising only `D` values left the tail of the matrix multiplying stale memory
  and was the single largest error in the first working-looking version.
- `INK_MVQ8` is a bitmask for A/B testing: bit 0 `proj`, 1 `wo`, 2 `head` (default `3`, `proj` + `wo`; bit 2 is off by default since `head:Q6_KR` is read-bound; `0` = float path). Bits isolate a bad kernel in minutes instead of bisecting builds.

Remaining on the table: `down:Q8_0R` (4.41 ms) has no DP4A path yet - `has_down_q8()` covers
`NVFP4R` / `Q2_0R` / `Q5_0R` only, and `Q8_0R` is the easiest case (already int8 values, one `f16`
scale per 32). `gate_up` (12.64 ms) and `down:Q5_0R` (4.97 ms) are on it already.
