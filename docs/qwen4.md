# Qwen4-35B-A3B in ArcAngel (work in progress)

A second model, with its own engine: nothing here changes how Inkling 2 Mini runs. The model code shares only the
GGUF reader, the device layer, the quant formats and the offload machinery with the Inkling engine.

Files: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q2_K_XL/` (2 shards: `-00001-of-00002.gguf` 16.2 GB holds the model,
`-00002-of-00002.gguf` 11.5 GB only the n-gram table `per_layer_token_embd.weight` in IQ4_NL; the MTP block is in the
first shard). Reference: llama.cpp `74e7f44` ("model: qwen4", ggml-org/llama.cpp#33626), `src/models/qwen4exp.cpp`,
built CPU-only in `~/.local/src/llama.cpp-qwen4/build-cpu`.

## Architecture (from the GGUF and the reference)

- `qwen4exp`, 41 blocks: 40 trunk layers + 1 MTP block (`nextn_predict_layers = 1`). n_embd 2048, vocab 248,320.
- Layer il is linear attention (Gated DeltaNet) unless (il + 1) % 4 == 0: 30 DeltaNet, 10 "Qwen Sparse Attention"
  (QSA) layers (3, 7, ..., 39; the MTP block is QSA too).
- **Hyper-connections** instead of a residual stream: `hc = 4` copies of the 2048 residual ([n_embd, 4] per token),
  rank 256. Before each mixer (attention, then FFN):
  `xn = rmsnorm_per_stream(x) * hc_norm` (weights [n_embd, 4], already 1 + w), flattened to 8192;
  `[lo | inject] = (hc_down_inject . xn) / 4` (260 rows: 256 lo + 4 inject); `gate = hc_up . silu(lo)` (8192);
  `mixed = mean over the 4 streams of xn * sigmoid(gate)`; the block runs on `mixed`.
  After it: `x_s += block_out * 2 * sigmoid(inject_s)` for each stream s.
  Embedding: the 4 streams start as copies of the token embedding. Output: the same mixer with `output_hc_*`
  (no inject) is the final norm, then `output.weight` (Q6_K, 248,320 rows).
- **N-gram embedding (PLE)** at layer `ple.layers = [1]` (before its attention mixer): 16 heads (8 bigram, 8
  trigram); each head's row = `hash % head_vocab_sizes[h] + head_offsets[h]` with `hash = XOR_j tok[p - j] *
  layer_multipliers[j]` (uint64), EOS (248044) or a missing predecessor cuts the window (reads as EOS). Rows are
  128 wide (table [128, 160M], IQ4_NL), concatenated to 2048. Then `key = ple_key . e` (8192), `value = ple_value . e`
  (2048), per-stream rmsnorm of key and of the hidden (query), `s = sum(key * query) / sqrt(2048)` per stream,
  `gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, `gated = value * gate` (per stream), `conv = silu(depthwise causal
  conv over time, kernel 4, dilation 3, of rmsnorm_per_stream(gated) * ple_norm_conv)` (8192 channels, history kept
  per sequence), `x += gated + conv`.
- **Gated DeltaNet** (30 layers): `qkvz = attn_qkv_gate . x` (12288: q 16x128, k 16x128, v 32x128, then z 32x128);
  `[beta | alpha] = ssm_beta_alpha . x` (32 + 32); 4-tap causal conv (`ssm_conv1d`, history 3) + silu over the 8192
  q|k|v channels; q, k L2-normalised per head (`rms_norm(eps / 128) / sqrt(128)`); `beta = sigmoid(beta)`,
  `g = softplus(alpha + ssm_dt) * ssm_a` (ssm_a = -exp(A_log)); per value head h (key head h % 16), state S 128x128:
  `S *= exp(g); delta = beta * (v - S^T k); S += k (x) delta; o = S^T q / sqrt(128)`; then
  `rmsnorm(o) * ssm_norm * sigmoid(z)` per head, `ssm_out` (4096 -> 2048).
- **QSA** (10 layers): `wq` gives [q | gate] interleaved per head (16 heads x 256 x 2); q, k per-head rmsnorm
  (`attn_q_norm`, `attn_k_norm`); 2 KV heads of 256; interleaved M-RoPE on 64 of the 256 dims (sections 11, 11, 10;
  base 1e7; text: all position components equal); scale 1/16; attention over the cells the indexer keeps; output
  `* sigmoid(gate)`, `wo`.
  Indexer: `k_raw = index_k_proj . x` (128, no norm, cached); blocks of 4 consecutive cells pooled (mean of the raw
  keys, then rmsnorm `index_k_norm`, then RoPE at the block's first position); `q_idx = rope(rmsnorm(index_q_proj . x
  per 4 heads))`; block score = `sum_heads relu(q_h . k_pool) / sqrt(128)` (the "lightning indexer" with unit
  weights); keep the top `2048 / 4 = 512` blocks plus the incomplete tail block. Up to 2048 + 3 cells per query.
- **MoE**: 256 experts, top 8 by softmax, weights renormalised; expert width 512 (gate/up IQ3_XXS, down IQ3_S or
  IQ4_XS); a shared expert (512 wide, Q5_K) gated by `sigmoid(ffn_gate_inp_shexp . x)`.
- **MTP**: `h = rmsnorm_per_stream(trunk residual) * hnorm`, `e = rmsnorm(tok_embd(next token)) * enorm`
  broadcast to the 4 streams, `x = eh_proj . [e ; h]` per stream, one QSA block with its MoE, `nextn.hc_head_*` mixer,
  shared `output.weight`. Its residual feeds the next draft step.

Sizes (UD-Q2_K_XL): experts ~12.8 GB (40 layers x ~320 MB), dense + mixers ~2.2 GB, LM head 0.42 GB, embedding
0.29 GB (IQ4_NL). Per token ~1.2-1.5 GB. On a 12 GB B580 the experts are partly in system RAM (offload).
KV: 10 QSA layers x 2 heads x 256 x (K + V): ~1 GB at 96k with 8 bits; DeltaNet state 30 x 32 x 128 x 128 f32 = 63 MB.

## Plan

1. Formats: IQ3_S and IQ4_NL decode (quant.h, tables); two-shard loading; the n-gram table stays memory-mapped.
2. Reference dumps from llama.cpp (CPU) per layer for a fixed prompt.
3. First engine (`src/qwen4/`): a straightforward GPU forward, matched against the dumps layer by layer.
4. Offload (experts in RAM, hot-expert cache), decode command graphs, then specialised kernels.
5. Prompt path (chunked DeltaNet, QSA with the indexer).
6. MTP drafting through the server's speculative loop.
7. Server / C API: the architecture picks the engine.

## Install and recipes (2026-12-04)

`./install.sh --model qwen4 [--card ID] [--setup q2|q4]` (`--model qwen4 --list-cards` shows the table). The recipes
are in [cards-qwen4.tsv](../cards-qwen4.tsv) (card detection and chips still come from cards.tsv). The installer
downloads both files of the quant from `unsloth/Qwen4-35B-A3B-GGUF/UD-<quant>/` (the second, the 11.5 GB n-gram table,
is byte-identical across quants: an existing copy is reflinked or hard-linked instead), leaves `ARCANGEL_ASSETS`
unset (the server builds the tokenizer and template from the GGUF), turns DFlash2 off (MTP drafting instead) and, in
Docker, builds the image from the checkout and sets `XDG_CACHE_HOME=/tmp` for the generated assets.

Sizing: the fused path (decode, checks of up to 4 tokens) is the default (`Q4_FAST=0`: the per-op path). Every token
of context costs VRAM taken from the hot-expert cache (52 MB a slot with Q2, 82 MB with Q4): K/V rows of the 11
attention layers (including the MTP block) plus the pooled indexer keys, ~24.6 KB with f16 K/V, ~13.9 KB with 8-bit,
~8 KB with 4-bit (`--kv-bits`, `Q4_KV=16|8|4`; rows of 256 with a f16 scale per 32 values). B580 Q2 at 96k: 95 slots
f16, 115 8-bit, 126 4-bit (measured; 126 at 32k f16). Through the server at 96k: f16 79.7 / 89.6 / 121.1 tok/s (short /
code / edit), 8-bit 82.3 / 100.3 / 134.3; 32k f16 88.7 / 100.6 / 143.9. Attention costs the same in every format
(~1.3 ms a token at 3.8k). Accuracy (mean KL against llama.cpp, 30 steps / 3.9k prompt): f16 0.013 / 0.016, 8-bit
0.015 / 0.016, 4-bit 0.016 / 0.033. The recipes use 8-bit where the card keeps ~100+ slots with it, 4-bit where not.
The device-managed cache works from 16 slots (misses beyond the free slots read host memory directly). Performance notes:
[PERF.md](../PERF.md#qwen4-35b-a3b-2026-12-04-b580).

UD-Q4_K_XL formats: experts Q4_K / Q5_K (gate, up), Q5_K / Q6_K (down), read raw from pinned memory; dense Q8_0
(Q8_0R), shared expert Q8_0, MTP block Q5_K, head Q6_K (Q6_KP).

## CPU experts (the hot-expert cache's misses)

The experts a pass misses in the VRAM cache can be computed by the CPU from the pinned host copies
(`src/qwen4_cpu.cpp`), int8 activations as the GPU's. With K-quant experts (UD-Q4_K_XL) it does so by default. With
IQ experts (UD-Q2_K_XL's IQ3_XXS / IQ4_XS, UD-Q3_K_XL's IQ3_S / IQ4_XS) the GPU reads them from system RAM over PCIe
unless `Q4_CPU_IQ=1`. On a B580 with a 6-core Ryzen 5 5600X (Q2 at 96k, ~115 of 256 experts cached) the CPU path was
2-7% slower without drafting (new code 82 vs 85 tok/s, short answer 71 vs 78) and about even with copy + MTP
drafting. A CPU with more cores may gain (Arc Pro B50 + Ryzen 9 3900X, 256k: +4%).

The start-up log (at the first request) says which path a model takes, with the thread count and the instruction set:
`qwen4: cache misses computed on the CPU (12 threads, AVX2)`; when the CPU does not compute them (`Q4_NO_CPU`, IQ
experts without `Q4_CPU_IQ=1`, a CPU without AVX2 / FMA / F16C, other expert formats) it says why.

- `Q4_CPU_THREADS=N`: threads (default: the physical cores, hardware threads / 2).
- `Q4_NO_CPU=1`: the misses read by the GPU over PCIe instead.
- `Q4_CPU_IQ=1`: the CPU computes the IQ formats' misses too (UD-Q2_K_XL, UD-Q3_K_XL).
- `Q4_CPU_ISA=avx2|avxvnni|avxvnniint8|avx512` (experimental): the kernels' instruction set. By default the best the
  CPU has, in this order:
  - `avx512`, AVX-512 VNNI: two 32-value blocks a 512-bit vector, `vpdpbusd` dot products; CPUs with AVX-512 F, BW,
    VL and VNNI (AMD Zen 4 / Zen 5, Intel Ice Lake, Sapphire Rapids and later Xeons);
  - `avxvnniint8`, AVX-VNNI-INT8: the AVX2 kernels with `vpdpbssd` (signed x signed) for IQ3_XXS / IQ3_S / IQ4_XS,
    no sign trick on each token's activations (Intel Arrow Lake, Lunar Lake and later);
  - `avxvnni`, AVX-VNNI: the AVX2 kernels with the 256-bit `vpdpbusd` for IQ3_XXS / IQ3_S / IQ4_XS (Intel Alder Lake
    and later, AMD Zen 5);
  - `avx2`: everything else.

  The K-quant kernels (Q4_K / Q5_K / Q6_K) are the same in the three 256-bit sets: their block scale needs the int16
  multiply-add anyway, so `vpdpbusd` would save nothing there. An ISA the CPU lacks falls back to the best it has below
  that one, with a log line. The integer sums are the AVX2 ones in every set, so the outputs differ only in float
  summation order.

**AVX-512 needs testers.** These kernels are experimental. They were checked under Intel SDE (emulated Alder Lake,
Arrow Lake and Sapphire Rapids), where every layer matches the AVX2 results. On testers' Intel CPUs (AVX-VNNI, and
Arrow Lake's AVX-VNNI-INT8) every layer matched too, and decode was about 1-1.5% faster on 6-core parts. AVX-512 speed,
and the gain with more cores or more offloading, have not been measured. If your CPU has one of these sets, please
open an issue with:

1. the start-up log line (`qwen4: cache misses computed on the CPU (... AVX-VNNI)`, or `AVX-VNNI-INT8`, `AVX-512 VNNI`);
2. the output of `build/test-qwen4-cpu MODEL-00001-of-00002.gguf` (it checks every layer with each ISA the CPU has:
   `[AVX2]`, `[AVX-VNNI]`, ... lines);
3. decode tok/s with `Q4_CPU_ISA=avx2` against the default, same prompt and settings (and your CPU, card, quant).
   With UD-Q2_K_XL or UD-Q3_K_XL, set `Q4_CPU_IQ=1`: without it these models do not use the CPU kernels.

## Status (2026-12-05, overnight work)

Engine (`src/qwen4.{h,cpp}`, separate from the Inkling engines; Inkling unchanged: test-forward MATCH, 84.5 tok/s):
- Decode: dense weights repacked (Q8_0R / Q4_KR / Q5_KR / Q6_KR via `load_weight`, lossless) and read with int8
  (DP4A) kernels; experts (IQ3_XXS / IQ3_S / IQ4_XS, MTP Q4_K) in pinned host memory with a per-layer hot-expert
  cache in VRAM (top-used experts, refreshed every 16 tokens), misses staged by DMA. ~44 tok/s at short context,
  ~40 at 2-4k (split-K GQA attention).
- QSA indexer (raw keys, pooled blocks, top 512 blocks + tail) beyond 2051 tokens; checked against llama.cpp at 3.9k.
- Prompt: batched path (chunks of Q4_CHUNK, default 512; 2048 measured best): oneMKL GEMMs for the dense weights
  (dequantised to f16 / bf16 for BF16), int8 XMX for the experts (grouped per expert, next layer's uncached
  experts streamed on a copy queue while this layer runs), parallel host n-gram rows read one chunk ahead,
  staged DeltaNet recurrence. ~1360-1500 tok/s at 4k (chunk 2048).
- MTP drafting: MTP block over the prompt (its KV), greedy drafts, verify with per-token DeltaNet / conv / PLE
  snapshots, commit(keep). k=1: 83% acceptance, ~52 tok/s vs ~38 plain at 1k context.
- Accuracy vs llama.cpp (CPU, same GGUF): 30 decode steps mean KL ~0.013, same top token except near-ties; 3.9k
  context ~0.016.

Tools: `bench-qwen4 MODEL N_DECODE N_PROMPT` (env: Q4_CHUNK, Q4_PROF, Q4_PROF2, Q4_SPEC=k with Q4_PROMPT_TOKENS),
`test-qwen4 MODEL REF_DIR N` (Q4_BATCH=1: batched prompt).

## Status (2026-12-04)

Done:
- Model downloaded: `~/.local/share/llama.cpp/models/Qwen4-35B-A3B/` (both UD-Q2_K_XL shards).
- IQ3_S and IQ4_NL formats (quant.h decode32f, quant_tables.h iq3s_grid, gguf_file type_info): `test-dequant` on
  shard 1 matches ggml bit for bit for every format the model uses. Inkling unchanged (test-forward MATCH, 84.6 tok/s).
- llama.cpp reference at the Qwen4 merge commit, CPU-only build: `~/.local/src/llama.cpp-qwen4/build-cpu`.
  `build-q4ref/` (ArcAngel with INK_LLAMA_TESTS against it) has `test-dequant` and `ref-dump`.
- Reference dump (`ref-dump MODEL OUT_DIR "prompt" N [--only ...]` from `build-q4ref/`): prompt "The quick brown fox jumps
  over the lazy dog. In 1969, Apollo 11 landed on the Moon, and Neil Armstrong said", 30 tokens, 3 greedy steps
  (next 11, 328, 4639, 579). Tensor names: hc_init, hc_norm-L, hc_gate-L, hc_mixed-L, hc_inject-L, hc_combine-L,
  ple_*-1, linear_attn_qkvz-L, conv_output_silu-L, q/k/v_conv_predelta-L, gate-L, beta_sigmoid-L, attn_output-L,
  final_output-L, linear_attn_out-L, Qcur/Kcur/Vcur-L, indexer_*-L, attn_pregate-L, ffn_moe_*-L, ffn_shexp_gated-L,
  ffn_out-L, l_last-L, h_nextn, result_norm, result_output.

Facts checked in the reference source:
- RoPE for text = NeoX rotation of the first 64 dims (pairs i, i + 32), theta = pos * 1e7^(-2i/64); the rest passes
  through. Same for the indexer's 128-dim q and pooled keys.
- DeltaNet value head h uses key head h % 16 (not h / 2).
- Up to 2048 + 3 context tokens the indexer keeps every cell: QSA = dense causal attention there.
- CpuExperts only handles NVFP4R / Q8_0R: Qwen4's IQ3_XXS / IQ3_S / IQ4_XS experts need new CPU (or GPU) code.

Next: `src/qwen4.{h,cpp}` engine (dense weights on the GPU in their file formats, experts computed on the CPU from
the mapping for the first, correctness-only version; n-gram rows hashed and decoded on the host), a test comparing
each layer with the dump, then offload / speed work and MTP.

Two cards (tensor parallel, experimental): [tensor_parallel.md](tensor_parallel.md#qwen4-35b-a3b-2026-12-05).
