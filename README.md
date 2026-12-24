<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/arcangel-banner-dark.png">
    <img src="docs/brand/arcangel-banner-light.png" alt="ArcAngel, an open-source project by Enpora" width="860">
  </picture>
</p>

<h3 align="center">Fast local AI for Intel Arc GPUs.</h3>
<p align="center">An inference engine built for Intel Xe2, running on your own machine.</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#models">Models</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/itstxl/arcangel/releases/latest"><img alt="release" src="https://img.shields.io/github/v/release/itstxl/arcangel?label=release&labelColor=08080c&color=e2d9cb"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/github/license/itstxl/arcangel?labelColor=08080c&color=e2d9cb"></a>
  <a href="docs/docker.md"><img alt="docker" src="https://img.shields.io/badge/docker-ghcr.io-e2d9cb?labelColor=08080c"></a>
  <a href="https://enpora.ai"><img alt="by Enpora" src="https://img.shields.io/badge/by-Enpora-e2d9cb?labelColor=08080c"></a>
</p>

**Free, open source, and fully local.** ArcAngel runs
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), strong coding models, on Intel Xe2 GPUs: the Arc B570 and
B580, the Arc Pro B50, B60 and B70, and the Arc 130V and 140V in Lunar Lake laptops. Discrete Battlemage cards also support the [Mistral 5 Nano](#mistral-5-nano) and [Dory 2.0](#dory-20) text previews. ArcAngel serves an OpenAI-compatible
API that [opencode](https://opencode.ai) and other coding agents use directly.

- **Fast.** Kernels tuned to each model. On an Arc B580: ~135 tok/s writing new code with Inkling 2 Mini, ~118 with
  Qwen4-35B-A3B; 4-7x llama.cpp's generation speed on the same card, and 4-7x its prompt speed.
- **Long context.** 96k tokens on a 12 GB card; up to 1M on the Pro cards.
- **Recipes per card.** Each model gets a recipe for each card's memory: everything in VRAM for speed, or experts in
  system RAM for a better quantization or more context.
- **One command.** The installer detects the card, picks the model and sets up the server and opencode,
  natively or in Docker.

## Install

```sh
git clone https://github.com/itstxl/arcangel && cd arcangel
./install.sh
```

It detects your card and asks which model and setup you want. After confirmation it installs the GPU runtime if needed,
downloads the model, builds the engine for your card and starts the `arcangel` service. Then select the model in opencode.

Options, Omarchy bar widget and requirements: [docs/install.md](docs/install.md). Containers:
[docs/docker.md](docs/docker.md) (`ghcr.io/itstxl/arcangel`).

## Models

One install per model: `./install.sh` asks which (`--model inkling`, `--model qwen4`, `--model mistral5`, or `--model dory2` choose directly). Each card
has its own recipes (quantization, context, K/V cache); the installer picks them for the detected card. Numbers below:
Arc B580 (12 GB), the default recipe, through the server, measured 2026-12-04 (v1.2). Short answer, new code and
file rewrite: [bench/requests](bench/requests) at temperature 0; new code after source files as context: 500 tokens
at temperature 1, mean of two seeds.

### <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="" width="24" height="24"> Inkling 2 Mini

**by Thinking Machines Lab** · `./install.sh` · API model `inkling-2-mini`

A mixture of experts (128 experts, 8 per token) built for coding agents. Everything in VRAM by default, with copy
drafting and the [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) draft model; ~135 tok/s new code,
~270 rewriting a file, prompt reading up to ~2,500 tok/s on a B580.

<details>
<summary><b>Performance and recipes</b></summary>

UD-Q2_K_XL, 96k context, 4-bit K/V cache. llama.cpp (Vulkan, with its DSpark draft model) on the same card and model.

| | ArcAngel | llama.cpp |
|---|---|---|
| Short answer (prose) | **140 tok/s** | |
| New code, short context (1,200 tokens) | **135 tok/s** | 33-38 tok/s |
| Rewriting a file (2,400 tokens) | **272 tok/s** | |
| New code after 4k / 30k / 90k of source files | **117 / 95 / 78 tok/s** | ~18 at 30k / does not fit at 90k |
| Prompt reading at 4k / 30k / 90k | **1,616 / 1,614 / 1,268 tok/s** | ~225 at 4k / does not fit at 90k |

Prompt reading uses what VRAM is left after the weights, the K/V cache and the drafter: with more room (a smaller
context, no drafter, or a larger card) it reaches ~2,500 tok/s.

Speculative decoding (copy drafting and DFlash2) is on by default and leaves the output unchanged: HumanEval /
HumanEval+ score 94.5% / 90.2% with it. Offload setup, other cards and the accuracy checks:
[docs/benchmarks.md](docs/benchmarks.md).

| GPU | Memory | Full VRAM | Offload | Tested |
|---|---|---|---|---|
| Arc B570 | 10 GB | UD-IQ1_S, 32k | UD-Q4_K_XL, 32k | not yet |
| **Arc B580** | 12 GB | UD-Q2_K_XL, 96k | UD-Q4_K_XL, 96k | both |
| Arc Pro B50 | 16 GB | UD-Q2_K_XL, 256k | UD-Q4_K_XL, 256k | not yet |
| **Arc Pro B60** | 24 GB | UD-Q4_K_XL, 256k | UD-Q4_K_XL, 1M | both |
| **Arc Pro B70** | 32 GB | UD-Q4_K_XL, 512k | UD-Q4_K_XL, 1M | full VRAM |
| **Arc 140V** (Lunar Lake) | 32 GB shared | UD-Q4_K_M, 32k | UD-Q2_K_XL, 96k | full VRAM |
| Arc 130V (Lunar Lake) | 32 GB shared | UD-Q4_K_M, 32k | UD-Q2_K_XL, 96k | not yet |
| Arc 130V / 140V (Lunar Lake) | 16 GB shared | UD-Q2_K_XL, 32k | UD-IQ1_S, 64k | not yet |

For independent results on the B60, B70 and Lunar Lake, see [community-reported performance](docs/benchmarks.md#arc-pro-b60-24-gb).

**Offload** keeps the experts of the 12 layers that run once per token in system RAM and computes them on the
CPU alongside the GPU (needs ~32 GB of RAM); on Lunar Lake, whose GPU shares the system's memory, it is a smaller
quant with more context instead. Two of the same card can split the model between them
(experimental). Recipes: [cards.tsv](cards.tsv).

</details>

### <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="" width="24" height="24"> Qwen4-35B-A3B

**by Qwen** · `./install.sh --model qwen4` · API model `qwen4-35b-a3b`

A mixture of experts (256 experts, 8 per token, 3B active) with hybrid attention (Gated DeltaNet + sparse attention)
and a built-in MTP block, which ArcAngel uses for drafting. Its experts stay in pinned system RAM with a hot-expert
cache on the card (the experts it misses computed by the CPU), so every card runs both recipes; ~118 tok/s new code
on a B580. With the model's `mmproj` file it reads images too ([docs/vision.md](docs/vision.md)).

<details>
<summary><b>Performance and recipes</b></summary>

96k context, MTP drafting + copy drafting. Q2: UD-Q2_K_XL, 8-bit K/V cache; Q4: UD-Q4_K_XL, 4-bit K/V cache (on a
12 GB card ~86 of its 256 experts a layer fit the card's cache; the CPU computes the ones a token misses, from system
RAM, so Q4 runs at ~90% of Q2's speed; larger cards keep more of them).

| | Q2 | Q4 | llama.cpp, Q2 |
|---|---|---|---|
| Short answer (prose) | **92 tok/s** | 83 tok/s | 23 tok/s |
| New code, short context (1,200 tokens) | **118 tok/s** | 110 tok/s | 23 tok/s |
| Rewriting a file (1,600 tokens) | **164 tok/s** | 147 tok/s | 23 tok/s |
| New code after 4k / 30k / 90k of source files | **98 / 92 / 83 tok/s** | 98 / 89 / 78 tok/s | 22 at 4k / 1.8 at 30k |
| Prompt reading at 4k / 30k / 90k | 1,296 / 1,302 / 1,276 tok/s | **1,348 / 1,424 / 1,436 tok/s** | 307 at 4k / 38 at 30k |

Q4 column measured 2026-12-05 (`bench/sbench.py`, then `bench/depth.py PORT 4000|30000|90000 SEED` for seeds 1
and 2); the Q2 column 2026-12-05 with the earlier depth script.

llama.cpp: Vulkan, the same quant, context and 8-bit K/V cache, the experts of 16 layers in system RAM (the least
that loads; it slows down sharply past ~14k tokens there), no drafting (its server does not use Qwen4's MTP block).
UD-Q3_K_XL is not an installer recipe yet; with `Q4_CPU_IQ=1` the CPU computes its misses too (`IQ3_S` / `IQ4_XS`): on one
B580 with 32 GB single-channel DDR5 (Core Ultra 5 250K Plus, 96k context, 8-bit K/V, 104 of 256 experts cached, ~20 GB
RAM used) 65 tok/s short answer, 73 new code, 81 file rewrite, against 57 / 63 for Q4 on the same machine.

| GPU | Memory | Q2 (`--setup q2`) | Q4 (`--setup q4`) | Tested |
|---|---|---|---|---|
| Arc B570 | 10 GB | UD-Q2_K_XL, 64k, 4-bit K/V | UD-Q4_K_XL, 32k, 4-bit | not yet |
| **Arc B580** | 12 GB | UD-Q2_K_XL, 96k, 8-bit | UD-Q4_K_XL, 96k, 4-bit | both |
| Arc Pro B50 | 16 GB | UD-Q2_K_XL, 384k, 8-bit | UD-Q4_K_XL, 192k, 8-bit | not yet |
| Arc Pro B60 | 24 GB | UD-Q2_K_XL, 1M, 8-bit | UD-Q4_K_XL, 768k, 8-bit | not yet |
| Arc Pro B70 | 32 GB | UD-Q2_K_XL, 1M, 8-bit | UD-Q4_K_XL, 1M, 8-bit | not yet |

System RAM for the experts and the n-gram table: 32 GB for Q2, 48 GB recommended for Q4. Each recipe uses an 8-bit
K/V cache where the card can spare the memory and 4-bit where it cannot (the cache of experts gets the rest). Lunar
Lake has no Qwen4 recipe yet. Two of the same card can split either recipe between them (`--dual`, experimental:
each card caches twice the experts; estimated ~1.3x decoding and ~1.5x prompt reading, not yet measured on two cards). Recipes: [cards-qwen4.tsv](cards-qwen4.tsv); details: [docs/qwen4.md](docs/qwen4.md).

</details>


### <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/634c17653d11eaedd88b314d/9OgyfKstSZtbmsmuG8MbU.png" alt="" width="24" height="24"> Mistral 5 Nano

**by Mistral AI** · `./install.sh --model mistral5` · API model `mistral-5-nano`

A 95B-parameter mixture of experts (512 experts, 10 per token, ~7B active) with hybrid attention (Gated DeltaProduct
and sparse attention); text preview. ArcAngel caches experts on the card and in system RAM and reads the rest from
SSD, with the CPU computing some of the misses; on a B580, IQ2_XXS measured ~43.5 tok/s on fresh code and
526–538 tok/s reading a 4,096-token prompt in separate tests.

<details>
<summary><b>Performance and recipes</b></summary>

Arc B580 (12 GB), 31 GiB of system RAM. IQ2_XXS for speed; [ArcAngel Seraph](https://huggingface.co/Enpora/NemoChonk-Nano-95B-A7B-ArcAngel-Seraph-Intel-Arc-GGUF) for quality: the 179 most-routed experts per
layer at Q4 and IQ2_XXS for the rest, with CPU offload on by default.

| | IQ2_XXS (`--setup nano-xxs`) | Seraph (`--setup nano-hybrid`) |
|---|---|---|
| Model files | 27.0 GiB | 34.9 GiB (Seraph single-file hybrid) |
| Prompt reading (1,024 tokens) | **424–447 tok/s** | 121 tok/s |
| Prompt reading (4,096 tokens) | **526–538 tok/s** | not measured |
| Fresh-code decode (three prompts) | **43.5 tok/s** | 19.4 tok/s |
| Decoding, warm cache (earlier test) | **50 tok/s** | |

**Seraph coding quality:** on EvalPlus HumanEval, Seraph matched Q4 on the extended tests while its single model file
is 70.2% of Q4's size. These are 164 Python tasks, not a measure of every coding workload.

| Model | Model file size | HumanEval pass@1 | HumanEval+ pass@1 |
|---|---:|---:|---:|
| [ArcAngel Seraph](https://huggingface.co/Enpora/NemoChonk-Nano-95B-A7B-ArcAngel-Seraph-Intel-Arc-GGUF) | 34.9 GiB | 95.7% | 90.9% |
| Unsloth UD-Q4_K_XL | 49.7 GiB | 95.1% | 90.9% |

Both used greedy decoding, low reasoning effort, 8,192 context and a 6,144-token output cap; four Seraph responses
and three Q4 responses reached the cap. One task is 0.61 percentage points, so the base-score difference is small.

The IQ2_XXS prefill measurements used the engine benchmark, 8K context for 1,024 tokens and 96K context with a
12 GiB expert RAM cache for 4,096 tokens. Fresh-code decode used the chat server at 8K context with copy drafting off
and approximately 14 GiB of expert RAM; it averaged C, Python and Rust prompts (192 tokens per prompt for IQ2_XXS,
128 for Seraph). On a separate copy-heavy sampled rewrite, IQ2_XXS reached 110 tok/s with copy drafting and MTP
enabled; this is not a fresh-code result. Measurements are separate runs on a shared B580.

The earlier hybrid prefill measurement used 8K context capacity and automatic cache sizing. In a separate short-prompt test at the B580
default 96K capacity, with a fixed 16 GiB expert RAM cache, MXFP4 CPU offload raised hybrid decoding from 12.9 to
14.0 tok/s. Full-length 96K prompts are untested. Quality checks and profiles: [PERF.md](PERF.md).

| GPU | Memory | Default | Quality | Context | Tested |
|---|---|---|---|---|---|
| Arc B570 | 10 GB | IQ2_XXS | ArcAngel Seraph | 8k | not yet |
| **Arc B580** | 12 GB | IQ2_XXS | ArcAngel Seraph | 96k | both |
| Arc Pro B50 | 16 GB | IQ2_XXS | Q4 (`--setup nano-q4`) | 96k | not yet |
| Arc Pro B60 | 24 GB | Q4 | Q4 | 96k | not yet |
| Arc Pro B70 | 32 GB | Q4 | Q4 | 96k | not yet |

Every recipe uses a 16-bit K/V cache; context is capacity, not a tested prompt length. `--setup nano-xxs` is the
speed option on every card. The installer downloads the model files a recipe needs. Recipes:
[cards-mistral5.tsv](cards-mistral5.tsv); details: [docs/mistral5.md](docs/mistral5.md).

</details>

### Dory 2.0

**by NVIDIA** · `./install.sh --model dory2` · API model `dory-2.0-4b`

[Nemotron-Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4), a small dense model that runs
its middle layers 1 to 4 times a token (`--loops`, default 2, or `"loops"` in a request: more is slower and better); text
preview. All in VRAM: 2.5 GiB of weights and 4.0 GiB of K/V for 128k of context (2.4 with `--max-loops 2`). On an Arc Pro B50, 2 loops: 38 tok/s, reading prompts at ~1,260 tok/s;
other cards are not tested yet. Details: [docs/dory2.md](docs/dory2.md).

## Usage

```sh
systemctl --user start arcangel     # or in the foreground: server/run.sh
journalctl --user -u arcangel -f    # logs
```

The API is at `http://127.0.0.1:8082/v1` (model `inkling-2-mini`, `qwen4-35b-a3b`, `mistral-5-nano`, or `dory-2.0-4b`; localhost only). Settings, conversation
caching and two cards: [docs/usage.md](docs/usage.md).

## How it works

Inkling 2 Mini is a mixture of experts (128 experts, 8 per token) whose 24 layers run as 48 visits; Qwen4-35B-A3B
has its own engine (hybrid attention, hyper-connections, experts streamed from system RAM). ArcAngel is SYCL C++ on
Level Zero, with kernels tuned to each model it runs:

- **Per-format kernels** for every weight format in the model's quantizations, bit-exact with ggml, repacked
  at load into GPU-friendly layouts.
- **Prompt reading** on the XMX matrix units; **generation** as a recorded SYCL graph with int8 experts and
  attention; an 8- or 4-bit K/V cache.
- **Expert offloading** with AVX2 CPU kernels beside the GPU and a VRAM cache of the most-used experts.
- **Speculative decoding** with batched verification, copy drafting and the DFlash2 draft model, sampling on
  the GPU.

## Documentation

- [Install](docs/install.md), [Docker](docs/docker.md) and [Usage](docs/usage.md): setting up and running it
- [Benchmarks](docs/benchmarks.md) and [PERF.md](PERF.md): results per card, and how the speed was reached
- [SPEC.md](SPEC.md) and [Development](docs/development.md): the forward pass, building and testing
- [CHANGELOG.md](CHANGELOG.md): releases, stable (`main`, tagged `vX.Y.Z`) and nightly (`nightly`)

## Contributors

[@itstxl](https://github.com/itstxl) (engine, installer, recipes) ·
[@vvoland](https://github.com/vvoland) (Docker and Compose, template sandbox) ·
[@alpha2beta](https://github.com/alpha2beta) (Lunar Lake, kernels, speculative decoding) ·
[@marcellbaan](https://github.com/marcellbaan) (first Docker image, Arc Pro B60) ·
[@prg3](https://github.com/prg3) (multi-GPU device selection) ·
[@ndragon798](https://github.com/ndragon798) (tensor parallel fixes, Prometheus metrics, Qwen4 and CPU-expert kernels, faster builds, Arc Pro B50 benchmarks) ·
[@mosche-ai](https://github.com/mosche-ai) (AVX2 CPU-expert kernels)

<br>

<p align="center">
  <a href="https://enpora.ai"><img src="docs/brand/enpora.png" alt="Enpora" width="44"></a>
</p>
<p align="center">
  <sub>ArcAngel is an open-source project by <a href="https://enpora.ai">Enpora</a>.</sub><br>
  <sub><a href="LICENSE">MIT license</a> · the model and tokenizer are Apache-2.0, downloaded, not included (<a href="NOTICE">NOTICE</a>)</sub>
</p>
