# Benchmarks

Measured results per card. How the speed was reached, and what did not work: [PERF.md](../PERF.md).

## Arc B580 (12 GB), full VRAM

UD-Q2_K_XL, 96k context, 4-bit K/V cache, the default setup (with speculative decoding). Measured 2026-12-04 on
the nightly build through the server at temperature 1, two seeds each; llama.cpp (Vulkan, with its DSpark draft
model) on the same card with the same model.

| Generation | ArcAngel | llama.cpp |
|---|---|---|
| new code, short context (1,200 tokens) | **141 tok/s** | 33-38 tok/s |
| rewriting a 150-line file (2,500 tokens) | **251** | |
| short prose answer | **121** | |
| new code after 4k of source files (500 tokens) | **107** | |
| after 30k | **96** | ~18 |
| after 90k | **93** | does not fit |

Greedy (temperature 0), a single-file C++ library with tests, 4,096 tokens: **153** tok/s with no context, **129**
after 30k of source files, **91** after 90k. Temperature-1 runs vary by up to ~15% with the sampled text (how much
of it the drafter guesses).

| Prompt reading | ArcAngel | llama.cpp |
|---|---|---|
| 4k tokens | **1,843 tok/s** | ~225 tok/s |
| 16k | **1,882** | |
| 32k | **1,741** | |
| 90k | **1,356** (66 s) | does not fit |

Prompt reading in the server's setup (the DFlash2 drafter loaded, 96k of KV cache): the prompt path's scratch is what
VRAM is left. With more room (a small context, no drafter) an 8k prompt reads at ~2,500 tok/s.

**Speculative decoding** (on by default) guesses several tokens ahead and checks them in
one batch: the output is the same, only faster. Copy drafting repeats text from the conversation (file rewrites,
quoted code in edits), and the [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) draft model, a
small drafter trained for Inkling 2 Mini, guesses new text; a draft is only checked as far as its own confidence
says will pay, so the gain is largest on short contexts and edits, and smaller deep in a long one. DFlash2 takes
0.3 GB of VRAM (a 1 GB download); `ARCANGEL_DFLASH2=off` or `install.sh --no-dflash2` leaves it out. All
measurements, with and without each part: [PERF.md](../PERF.md#where-things-stand-2026-12-01-arc-b580).

## Arc B580, offload

UD-Q4_K_XL, 96k context, 4-bit cache, Ryzen 5 5600X with 32 GB of DDR4.

| | Offload (Q4_K_XL) | Full VRAM (Q2_K_XL), default, for comparison |
|---|---|---|
| Generation, short context | 44 tok/s | 141 tok/s |
| Generation at 30k | 41 tok/s | 96 tok/s |
| Prompt reading, 4k / 16k | 609 / 590 tok/s | 1,843 / 1,882 tok/s |
| Weights on the GPU / in RAM | 8.1 / 8.3 GiB | 8.5 / 0 GiB |

The CPU half reads the offloaded experts at what dual-channel DDR4 delivers (~37 GB/s); faster RAM (DDR5)
speeds it up directly. On replayed real opencode traffic generation is a few tok/s lower than in the
benchmark, because the cache of frequently used experts hits less often.

**Speculative decoding with offloading** (nightly, on by default; `ARCANGEL_OFFLOAD_SPEC=0` turns it off): a check runs
the CPU's experts for all its tokens at once, next to the cached ones on the GPU, so a check of 4 tokens costs ~1.8
decode steps. Copy drafting and DFlash2 as in the full-VRAM setups, measured through the server at temperature 0:

| | speculation off | copy drafting + DFlash2 |
|---|---|---|
| Short answer (prose) | 44.2 tok/s | 51.4 tok/s |
| New code (1,200 tokens) | 42.8 | 59.3 |
| Rewriting a file (2,300 tokens) | 44.9 | 87.0 |

On a B580 that also drives the desktop (~9.3 GiB free; Ryzen 9 3900X, 62 GB of DDR4), layers 0-8 and 16-23
offloaded (17 layers' experts on the CPU, 5 cached experts a layer), copy drafting + DFlash2, temperature 1, measured
2026-12-15 on nightly `2b55af5`: new code 38-40 tok/s, a file rewrite 54-55, short prose 36-38; new code after 4k / 30k
/ 90k of source files 31-33 / 34-39 / 30-32 tok/s; prompts read at 847-877 / 828-838 / 781 tok/s (90k in 115 s); the 4
facts hidden in a 60k-token prompt all found.

## Arc Pro B50 (16 GB)

UD-Q2_K_XL, 96k context, 4-bit K/V cache, copy drafting + DFlash2 (the default setup), Ryzen 9 3900X with 62 GB of
DDR4, through the server at temperature 1 (two seeds each), measured 2026-12-15 on nightly `2b55af5`:

| Generation | ArcAngel |
|---|---|
| new code, short context (1,200 tokens) | **93-97 tok/s** |
| rewriting a 150-line file (2,400 tokens) | **154-158** |
| short prose answer | **85-88** |
| new code after 4k of source files (500 tokens) | **60-72** |
| after 30k | **57** |
| after 90k | **45-47** |

| Prompt reading | ArcAngel |
|---|---|
| 4k tokens | **1,117-1,165 tok/s** |
| 30k | **1,139-1,146** |
| 90k | **907** (99 s) |

A repeated 87k-token conversation answers in 0.5-1.1 s (89 s the first time), and the 4 facts hidden in a 60k-token
prompt are all found. Two users at once: 58 tok/s in total, four: 61.

## Arc B580 + Arc Pro B50, two cards (experimental)

`ARCANGEL_TP=2`, UD-Q2_K_XL split across both cards peer-to-peer (4.7 + 4.4 GiB of weights; the B580 also drives the
desktop), the same settings, machine and nightly as the B50 above:

| | Arc Pro B50 alone | B580 + B50 |
|---|---|---|
| New code (1,200 tokens) | 93-97 tok/s | **119-133** |
| Rewriting a file | 154-158 | **228** |
| Short prose | 85-88 | **110-124** |
| New code after 4k / 30k / 90k | 60-72 / 57 / 45-47 | **79-84 / 75-86 / 60-72** |
| Prompt reading 4k / 30k / 90k | 1,140 / 1,143 / 907 | **1,370 / 1,385 / 1,203** |

On this pair the server could stall after a few dozen requests (a lost wakeup between the two cards, fixed by
[#31](https://github.com/itstxl/arcangel/pull/31)). UD-Q4_K_XL does not fit half and half here (the B580's half needs
more than the ~9.3 GiB the desktop leaves).

## Arc Pro B60 (24 GB)

Reported by [@marcellbaan](https://github.com/marcellbaan) (Debian 13, through the Docker image):

| Recipe | Result |
|---|---|
| full VRAM: Q4_K_XL, 256k, 8-bit | 51 tok/s generation, 44 at 30k, 864 tok/s prompt at 4k; long-context recall tests pass |
| offload: Q4_K_XL, 1M, 4-bit | 35 tok/s generation; a fact hidden in a 300k-token prompt found |

## Arc Pro B70 (32 GB)

Reported by [@iwillnotbecomeu](https://github.com/iwillnotbecomeu) (Ubuntu 26.04 VM with the card passed through,
oneAPI 2026.2.1), full-VRAM recipe: UD-Q4_K_XL, 512k context, 8-bit cache, at commit 3b3b202 (before the
latest kernel speed-ups):

| | Result |
|---|---|
| Load / VRAM | 18.4 s / 25.9 GiB |
| Short coding prompt | **64.9 tok/s** generation |
| 72k-token prompt | **970 tok/s** prompt reading, **50.8 tok/s** generation |

Prompts up to ~72k tokens were run; the 512k context loads but has not been filled.

Reported by [@budkovsky](https://github.com/budkovsky) (issue #13; Ryzen 5 5600X, Ubuntu 26.04, native install),
UD-Q4_K_XL, 8-bit cache, copy drafting + DFlash2, temperature 0.6, median of 3 runs over 2-4 sessions, nightly
2026-12-02 (`ea8fdf5`):

| | One B70, 512k | Two B70s, 512k | Two B70s, 1M |
|---|---|---|---|
| Code answer (1,200 tokens) | **119.5 tok/s** | **154.3 tok/s** | **154.8 tok/s** |
| Short prose (400 tokens) | 83.4 tok/s | 94.1 tok/s | 93.0 tok/s |
| Prompt reading, 7,669 tokens | 1,220 tok/s | 1,681 tok/s | 1,680 tok/s |
| Load (warm / cold cache) | 23 s | 32 s | 32 s / 93 s |

Two cards (experimental, `ARCANGEL_TP=2`) ran peer-to-peer on that AM4 board with no faults; a 320k-token prompt was
read at 931 tok/s and the fact hidden in it recalled. With a prompt chunk of 2048 (the default on the B70 from the
next nightly) two cards read prompts at 1,755 tok/s.

## Arc 140V (Lunar Lake)

Reported by [@alpha2beta](https://github.com/alpha2beta) (Core Ultra 7 258V, 32 GB LPDDR5X-8533), UD-Q4_K_M,
32k context:

| | ArcAngel | llama.cpp (Vulkan + DSpark) |
|---|---|---|
| Generation, short context / at 16k | **21 / 18.5 tok/s** | ~12 tok/s |
| Prompt reading, 2k | **226 tok/s** | 46-49 tok/s |
| Code edit with DSpark (K=3) | **23.4 tok/s** (1.21x) | |
| Refactor with copy drafting, 128k context | **29.6 tok/s** (98% of drafts accepted) | |
| HumanEval (164 tasks) | 91.5% base / 88.4% plus | |

On the slower integrated GPU the DSpark draft model pays off; on discrete cards copy drafting does.
Details: [docs/arcangel_spec_decode.md](arcangel_spec_decode.md).

## Qwen4-35B-A3B

UD-Q2_K_XL, 96k context, 8-bit K/V cache, `--spec-copy`, Ryzen 9 3900X with 62 GB of DDR4, through the
server at temperature 1 (two seeds each), measured 2026-12-15 on nightly `2b55af5`. The experts the card's VRAM does
not hold are read from system RAM (the hot-expert cache: 88-93 of 256 a layer on the B580, 218-223 on the B50):

| | Arc B580 (desktop on it) | Arc Pro B50 | B580 + B50, `ARCANGEL_TP=2` |
|---|---|---|---|
| New code (1,200 tokens) | 71-74 tok/s | 80 | **110-111** |
| Rewriting a file | 89 | **122** | 149 |
| Short prose | 62 | 72 | **94** |
| New code after 4k / 30k / 90k | 66-68 / 56-65 / 62-65 | 74-77 / 71-72 / 62-75 | **92-93 / 87-91 / 86-91** |
| Prompt reading 4k / 30k / 90k | 1,279-1,297 / 1,450-1,475 / 1,542-1,551 | 1,072-1,087 / 1,078-1,086 / 1,054-1,060 | 1,262-1,297 / 1,442-1,447 / 1,418-1,424 |
| Two / four users at once (total) | 52 / 56 tok/s | 67 / 68 | 76 / 80 |

The 4 facts hidden in a 60k-token prompt are found on every setup. A repeated 74k-token conversation answers in
0.4-1.3 s (44-69 s the first time).

## Accuracy

Every change is checked against llama.cpp's CPU output for the same model: the engine predicts the same top
token on every step tested, with a KL divergence of 0.001-0.002 using the 8-bit K/V cache and 0.006-0.016
using the 4-bit one. With the 4-bit cache it finds facts hidden at 10%, 55% and 95% of a 90k-token prompt,
and 4 of 4 facts in a 60k multi-fact test. Speculative decoding does not change the output distribution:
HumanEval / HumanEval+ (EvalPlus, 164 tasks, greedy, reasoning effort low, B580 with Q2_K_XL) score 94.5% /
90.2% with the default setup at 92 tok/s, and 93.3% / 89.6% with speculative decoding off at 67 tok/s.

How the speed was reached, including everything that was tried and did not work: [PERF.md](../PERF.md).
