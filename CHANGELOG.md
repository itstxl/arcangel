# Changelog

ArcAngel has two release channels:

- **Stable**: the `main` branch, tagged `vX.Y.Z` at each release. Tested on real cards before it is tagged. Docker:
  `ghcr.io/itstxl/arcangel:latest` (also `:stable` and `:vX.Y.Z`).
- **Nightly**: the `nightly` branch. Changes land there first, some of them marked experimental, and move to a
  stable release once they have been tested. Docker: `ghcr.io/itstxl/arcangel:nightly`. The rolling
  [nightly pre-release](https://github.com/itstxl/arcangel/releases/tag/nightly-build) lists what it has that the
  last stable release does not.

A release is published only once its Docker image has built: if a build fails, the nightly pre-release stays on the
last commit that built. Every push and pull request also gets a quick build and the CPU-only tests (ci.yml).

The server reports its version at start-up and in `GET /health` and `GET /stats`.

## Unreleased (nightly)

- **Two cards (experimental)**: `ARCANGEL_TP=2` splits the model across two Xe2 cards (tensor parallel), and the
  installer offers it with two of the same card (`--setup dual`; on two B580s, UD-Q4_K_XL with a 192k context).
  Checked with both halves on one B580, not yet on two cards. See docs/tensor_parallel.md.
- Two cards: the device pick no longer takes an integrated GPU (its memory is the system's RAM, so it outranked any
  card; this also hit single-card machines with an iGPU enabled) (thanks [prg3](https://github.com/prg3), PR #10).
- Two cards: one way to exchange, and no GPU waits on the other card any more (each card's host thread waits for
  its own copy, as in GRIMOIRE's two-card engine). The GPU-side waits crashed on two Arc Pro B70s without
  peer-to-peer; `ARCANGEL_TP_MODE` (event / host) is gone. Not yet run on two cards.
- **Faster unpacking**: NVFP4 experts (most of every Q4 recipe) and IQ2_XXS / IQ2_XS: UD-Q2_K_XL +1.3%, the
  UD-Q4_K_XL offload recipe +2% on a B580; more on the full-VRAM Q4 cards (not measured here).
- **Speculative decoding with offloading**: copy drafting and DFlash2 now run in the offload setups too. A check runs
  the CPU's experts for all its tokens at once (each distinct expert read once; a new batched AVX2 kernel), next to the
  cached experts on the GPU; the GPU also takes the uncached experts most of a check's tokens share, reading them from
  RAM over PCIe (the split calibrates itself); checks run as command-graph segments; and they feed the hot-expert
  cache's counts. B580, UD-Q4_K_XL offload: +16% prose, +39% new code, +94% rewriting a file.
  `ARCANGEL_OFFLOAD_SPEC=0` turns it off.
- **Longer answers**: the default output limit is 32768 tokens (was 8192), in the server and the installer's
  opencode settings.
- Releases: the nightly pre-release and stable releases are published only after their image builds; a quick CI
  build and the CPU-only tests run on every push and pull request (the server tests' mocks updated to pass again).
- Fix: with expert offloading and a small hot-expert cache (the offload recipes with a drafter, or cards with little
  VRAM to spare), the prompt path read the largest expert tensors straight from RAM because they did not fit its
  staging area; it now stages them in expert ranges. Prompt reading 25% faster there (B580 offload recipe with
  speculation: 55k tokens in 107 s, was 135 s).
- Fix: the prompt path saved part of the K/V convolution history from the wrong place whenever K and V were not
  contiguous (only with tensor parallel; single-card results were unaffected).

## v1.0.0

The first stable release: everything on `main` as of 2026-11-30.

**Engine.** A SYCL engine written for Inkling 2 Mini on Intel Xe2 (Arc B570, B580, Pro B50, Pro B60, Pro B70 and
Lunar Lake's Arc 140V), compiled ahead of time for each chip.
- Decode as one SYCL command graph per token, expert routing on the GPU, fused kernels for every weight format in
  Unsloth's UD quants (IQ1_S to Q8_0, NVFP4, MXFP4, BF16).
- Prompt reading on the XMX units (flash attention and expert GEMMs), up to 1,024-token chunks.
- 8-bit or 4-bit K/V cache; contexts up to 96k on a B580 and several hundred thousand tokens on the 24-32 GB cards.
- Expert offloading: the routed experts of chosen layers in pinned system RAM, computed by the CPU during decode,
  with a hot-expert cache in VRAM.
- Speculative decoding: copy drafting and the DFlash2 draft model (on by default in the full-VRAM setups), batched
  verification, GPU sampling; DSpark as an option.
- Checked against llama.cpp's CPU output layer by layer (`test-forward`).

**Server.** OpenAI-compatible API (`/v1/chat/completions` with streaming, reasoning as `reasoning_content`, tool
calls; `/v1/models`, `/health`, `/stats`, `/tokenize`), sandboxed and checksummed chat templates, the current
conversation kept on the GPU and two more stashed in system RAM.

**Install.** `install.sh` detects the card and offers two recipes per card (full VRAM, or offload), natively or in
Docker (`ghcr.io/itstxl/arcangel`, built by GitHub Actions with a build-provenance attestation), and can add the
model to opencode. An Omarchy bar widget lives in [omarchy-arcangel](https://github.com/itstxl/omarchy-arcangel).

**Speed on an Arc B580** (UD-Q2_K_XL, 96k context, default setup): 103 tok/s on short coding requests, 75 / 74 /
71 / 52 tok/s with 4k / 12k / 30k / 90k of context; prompt reading 984 tok/s at 4k, 705 tok/s at 90k. Other cards
and the measurements behind these numbers: README.md and PERF.md.

Thanks to [vvoland](https://github.com/vvoland) (Docker and Compose packaging, the template sandbox and checksums,
model info), [alpha2beta](https://github.com/alpha2beta) (Lunar Lake support, NVFP4 and Q5_K kernels, GPU argmax,
the incremental output parser, speculative decoding) and [marcellbaan](https://github.com/marcellbaan) (the first
Docker image, the Arc Pro B60 measurements).
