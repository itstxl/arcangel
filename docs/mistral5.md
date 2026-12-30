# Mistral 5 Nano

ArcAngel serves the text model on a single discrete Intel Arc Battlemage card. It reads the `nemochonk` GGUF layout, including split GGUFs. The engine implements Gated DeltaProduct, token-level sparse attention, the three residual streams and latent MoE. The API model ID is `mistral-5-nano`.

| Recipe | Weight files | Download |
| --- | --- | ---: |
| `nano-xxs` | AtomicChat IQ2_XXS: IQ2_XXS and Q2_K experts, Q8_0 dense weights, plus Unsloth's Q8_0 MTP file | 30.3 GiB |
| `nano-hybrid` | Seraph: single-file hybrid, with CPU offload, plus the same MTP file | 38.2 GiB |
| `nano-q2` | ggml-org IQ2_M, with an embedded MTP head | 34.5 GiB |
| `nano-q4` | Unsloth UD-Q4_K_XL in two shards, with MXFP4 routed experts | 49.7 GiB |
| `nano-q4 --mtp` | The same two shards plus Unsloth's Q8_0 MTP file | 53.0 GiB |

[AtomicChat model files](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/main), [ggml-org model files](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/main), [Unsloth model files](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/main).

```sh
./install.sh --model mistral5 --setup nano-xxs
./install.sh --model mistral5 --setup nano-hybrid
./install.sh --model mistral5 --list-cards
```

The installer offers speed and quality choices. Press Enter or use `-y` for the card default. Explicit `--setup` and `--ctx` override the recommendations.

| Card | Default | Quality option | Context capacity |
| --- | --- | --- | ---: |
| B570 (10 GB) | IQ2_XXS | ArcAngel Seraph | 8,192 |
| B580 (12 GB) | IQ2_XXS | ArcAngel Seraph | 98,304 |
| Pro B50 (16 GB) | IQ2_XXS | Full Q4 | 98,304 |
| Pro B60 / B70 (24 / 32 GB) | Full Q4 | Full Q4 | 98,304 |

Only the B580 has been tested. The 98,304-token setting was checked with short requests. Other cards are estimates based on VRAM. The B570 keeps a smaller context to leave room for expert staging. The Pro cards have more room for Q4 experts, though even the B70 still needs host memory and SSD backing. Choose `nano-xxs` on any card to reduce disk and RAM pressure.

Hybrid 179 runs up to two RAM-resident expert misses per layer on the CPU during decode. The installer uses the single-file Seraph hybrid and its embedded routing profile. The installer downloads [ArcAngel Seraph](https://huggingface.co/Enpora/NemoChonk-Nano-95B-A7B-ArcAngel-Seraph-Intel-Arc-GGUF), or reuses an existing local file.

IQ2_XXS is smaller and closer to the Q4 model than IQ2_M in our coding sample. Teacher-forced on 4 coding prompts (512 positions) against UD-Q4_K_XL, it scores a mean KL of 0.55 with 73% top-1 agreement; IQ2_M scores 1.17 and 64%. See the [README](../README.md#mistral-5-nano) for streaming API throughput on the B580. The IQ2_XXS and Seraph recipes also draft with the MTP head; `--no-mtp` skips it and its 3.29 GiB download. With a local split model, pass its first shard via `--model /path/to/NemoChonk-Nano-…-00001-of-00002.gguf`. The installer builds the current checkout when using Docker. Nano uses 16-bit K/V.

## Expert memory

Dense weights and inference buffers live on the GPU. When the driver reports free VRAM, the automatic expert budget sets aside 2 GiB for the desktop plus the streaming buffers (normally 256 MiB). Startup fails if this leaves less than 256 MiB for experts. Close other GPU applications or reduce context size. An explicit GPU cache budget bypasses this check. The reserve is calculated once at startup and cannot prevent driver resets if another application fills the card later. Avoid running other large GPU workloads alongside Nano on a display GPU. The embedding table and the exact Q8_0 rows of the output head stay in the GGUF: the kernel's file cache holds the parts in use and can drop them when memory runs short. On Level Zero the shared expert cache requests transparent huge pages in system RAM and registers them for GPU copies. If registration fails it falls back to pinned host memory. Set `ARCANGEL_HOST_PAGES=0` to use the pinned allocator directly. By default it is sized to hold every expert, but leaves 4 GiB of the memory available at startup to the rest of the system. At startup the engine fills it from the GGUF, the most-routed experts first when a profile is set (about 7 s for 20 GiB; `ARCANGEL_MISTRAL5_PRELOAD=0` skips this). Experts that fit in neither cache are fetched from the GGUF when routed. Aligned direct reads avoid filling the kernel page cache. A build with liburing can queue both expert projections together and falls back to pread when the filesystem or runtime requires it. Cold prefill can involve many SSD reads.

The `nano-xxs` installer sets `ARCANGEL_MISTRAL5_PROFILE` to the bundled `profiles/nano-q4.routes`. On IQ2_XXS the profile ranks experts for placement and prefetching. The model still routes each token and uses the original IQ2_XXS and Q2_K weights. Startup fills VRAM with the most frequently routed experts, then fills pinned RAM with the next most frequent ones. With a routing profile, IQ2_XXS and Hybrid 179 stream experts for chunks of at least 32 tokens. The reader threads stage likely experts for upcoming layers while the GPU processes the current layer. Actual routes determine which experts run. The default staging area uses eight banks sharing 256 MiB of VRAM and a separate 128 MiB of pinned host memory. These allocations are additional to the expert caches. The settings are `ARCANGEL_MISTRAL5_STREAM_BANKS`, `ARCANGEL_MISTRAL5_STREAM_MB` and `ARCANGEL_MISTRAL5_STREAM_HOST_MB`. Each bank and the host staging area must hold at least one complete expert. Set `ARCANGEL_MISTRAL5_STREAM=0` to disable streaming. Disabling preloading or the copy queue also disables streaming.

To benchmark an existing installation, use the Python environment that runs the server. Stop other inference workloads on the card first. The benchmark restores the empty sequence before every run and excludes tokenization and model loading. Expert weights may stay warm.

```sh
export ARCANGEL_MISTRAL5_PROFILE="$PWD/profiles/nano-q4.routes"
python bench/mistral5_prefill.py /path/to/model-IQ2_XXS.gguf --context 98304 --tokens 4096
```

Set `ARCANGEL_MISTRAL5_GPU_MB` and `ARCANGEL_MISTRAL5_RAM_MB` to tune the cache budgets in MiB. With IQ2_XXS on a B580, fresh-prompt decode reached 33 tok/s with a 20 GiB RAM cache, 30-31 with 16 GiB and 25 with 12 GiB. A GPU expert with a decayed routing count of at least `ARCANGEL_MISTRAL5_RELEASE_HITS` (default 3; 0 disables) gives its RAM slot to another expert, and is copied back to RAM if it is evicted later. The GPU allocates at least one slot per format and layer to stage misses. A zero RAM budget disables the host cache. Adjust the context if the dense weights and K/V cache leave inadequate VRAM.

The engine schedules reads for distinct routed experts ahead of GPU execution. `ARCANGEL_MISTRAL5_READERS` defaults to half the available hardware threads, capped at six. Set it to zero to read synchronously. Streaming reads ahead up to 160 experts when workers are enabled. Otherwise up to two packed input experts per reader can be in flight, in addition to the RAM cache and per-thread I/O buffers. With mixed precision enabled, the GPU converts pairs of MXFP4 projections in a shared staging buffer. Set `ARCANGEL_MISTRAL5_GPU_PACK=0` to use CPU conversion instead. Experts with only one MXFP4 projection always use CPU conversion.

Dense Q8_0 matrices are repacked at load and multiplied with int8 activations (DP4A); `ARCANGEL_MISTRAL5_Q8R=0` restores the float path. During decode, all of a layer's routed experts run in one launch per projection. IQ2_XXS and Q2_K experts use int8 activations (`ARCANGEL_MISTRAL5_DP4A_EXPERTS=0` and `ARCANGEL_MISTRAL5_BATCH_EXPERTS=0` turn these off). Rounding activations to int8 per 32 values matches llama.cpp's own dot products: KL against llama.cpp stays at or below 0.0006 for IQ2_XXS, IQ2_M and UD-Q4_K_XL. `ARCANGEL_MISTRAL5_PROF=1` prints where decode time goes every 32 tokens (`=3`: per check of 2-8 tokens). It waits for the GPU after every phase, so it slows decode down.

Dense Q8_0 matrices are requantized to linear 4-bit codes with a signed scale per 16 values at load (`ARCANGEL_MISTRAL5_DENSE4`, default 2; 0 keeps Q8_0, 1 is the older IQ4_NL path on a slow kernel). They run on a fused quantize-and-multiply kernel for up to 8 tokens and int8 XMX above. Shapes that do not fit its tiles use IQ4_XS. `ARCANGEL_MISTRAL5_DENSE4_KEEP` lists name fragments that stay Q8_0 (default `latent,ssm_alpha,ssm_beta,indexer,attn_gate,attn_output`; empty: everything 4-bit). Against UD-Q4_K_XL the default costs 0.014 mean KL (0.551 -> 0.565) for ~+15% decode and ~1.4 GiB more VRAM for experts; PERF.md has the table. The GPU multiplies a 4-bit copy of a Q8_0 output head, and the CPU scores the best tokens again (up to 64, within 10 logits of the top one; 3 for greedy) with the exact Q8_0 rows. `ARCANGEL_MISTRAL5_HEAD4=0` keeps the Q8_0 head on the GPU instead (about 0.5 GiB).

Decode can skip light experts that are not on the GPU (experimental, off by default). With `ARCANGEL_MISTRAL5_SKIP=300`, for each token and MoE layer the lightest routed experts that would come from RAM or the SSD are dropped while together they carry less than 30% of the token's routing weight, at most 4 of the 10 (`ARCANGEL_MISTRAL5_SKIP_MAX`), and the remaining weights are renormalized. `ARCANGEL_MISTRAL5_SKIP_TIER=2` limits skipping to SSD reads. Prompt processing and checks of more than 8 tokens route every expert. This is an approximation that changes generated tokens. On the B580 it raised IQ2_XXS fresh-code decode from 44.6 to 53.4 tok/s and Hybrid 179 from 18.1 to 28.1, but Hybrid 179 passed 20 of 30 small Python tasks with hidden tests instead of 26 (21 with SSD-only skipping). IQ2_XXS scored within noise (18-20 against 19). See PERF.md for the measurements.

**Shared expert cache.** With a routing profile, CPU experts on, and formats the CPU supports (IQ2_XXS, Q2_K, MXFP4), all layers share one cache. An expert is in VRAM or in RAM, never both. The GPU runs the ones in VRAM and the CPU the ones in RAM, and an expert on the SSD is read into RAM first. Experts are ranked by their routes, halved every 200 tokens, and swap places as the ranking changes. `ARCANGEL_MISTRAL5_STORE=0` restores a fixed share per layer; the three settings below only matter with the shared cache:

- `ARCANGEL_MISTRAL5_AHEAD=1` queues the entire token. This is experimental and off by default. Under VRAM pressure the GPU can wait for a host submission blocked by eviction, risking a driver reset.
- `ARCANGEL_MISTRAL5_LEND=0`: buffers for long prompt chunks keep their own VRAM instead of borrowing it from the cache.
- `ARCANGEL_MISTRAL5_READ_AHEAD=0`: no early SSD reads for the experts the next layer probably needs.

Hybrid 179 depends on RAM: 49 tok/s with the automatic budget on a 31 GiB machine, 23 with 9,000 MiB and 13 with 4,096 MiB.

With the shared cache, `ARCANGEL_MISTRAL5_CPU_EXPERTS` only turns CPU experts on or off, and `ARCANGEL_MISTRAL5_RELEASE_HITS` has no effect. Without it:

`ARCANGEL_MISTRAL5_CPU_EXPERTS=N` (default 2, 0 disables) lets the CPU compute up to N of a MoE layer's RAM-resident missed experts during decode and checks (AVX2, int8 activations; IQ2_XXS pairs and hybrid MXFP4 pairs only) while the GPU runs the mixer, instead of uploading them. Set `ARCANGEL_MISTRAL5_CPU_MXFP4=0` to disable only the hybrid MXFP4 path. `ARCANGEL_MISTRAL5_CPU_THREADS` sets its threads (default: the physical cores).

For IQ2_XXS and Hybrid 179 the automatic prompt chunk depends on free VRAM after loading dense weights and the KV cache. With at least 5.5 GiB free it uses 8,192 tokens when expert streaming is on and 4,096 when it is off, 2,048 with at least 4 GiB and 512 otherwise. A streamed chunk reads each routed expert once, so a larger chunk needs fewer SSD reads per token. Chunks above `ARCANGEL_MISTRAL5_PART` (default 4,096) run their mixers and shared FFNs in parts, which leaves more VRAM for experts. Other formats default to 512. Set `ARCANGEL_MISTRAL5_CHUNK` or pass `--chunk` to override it (maximum 16,384 with streaming, 8,192 without). Larger chunks leave less VRAM for experts and can slow decode.

With oneMKL, IQ2_XXS and Hybrid 179 use FP16 inputs and weights with FP32 accumulation for eligible dense projections in chunks of at least 512 tokens. Set `ARCANGEL_MISTRAL5_HALF=0` to retain the previous dense projection math. Chunks of at least 64 tokens score attention keys with oneMKL, in a workspace of up to 16,384 keys. In longer contexts each group of 64 queries gathers the keys that any of them selected, and visits them in several windows if they do not fit. `ARCANGEL_MISTRAL5_GEMM_LIMIT` lowers the workspace size (zero disables the path). Chunk boundaries and rounding can change logits and generated tokens. Use `--save-logits scores.npy --check-steps 31` with the prefill benchmark to check 32 next-token distributions against another build on the same input. The extra steps run outside the timer.

`ARCANGEL_MISTRAL5_CPU=N` runs RAM-cached experts on the CPU (AVX2) for forward calls of up to N tokens (0 to 8, default 0) instead of uploading them to the GPU. Only experts routed for a single token in that call run on the CPU, because an upload pays off when tokens share an expert. Only IQ2_S, IQ3_S and IQ2_XXS experts are supported; other formats stay on the GPU. Since the GPU kernels became faster, the CPU path is slower than uploading (14 vs 17.5 tok/s on IQ2_M), so it is off by default. `ARCANGEL_MISTRAL5_HOT_CACHE` (default 1) makes the GPU cache evict by routing frequency (halved every 64 tokens) rather than recency. `ARCANGEL_MISTRAL5_ZERO_COPY=1` makes the GPU read rarely routed experts directly from RAM instead of uploading them; it measured slower. Set `ARCANGEL_MISTRAL5_STATS=1` to log GPU, RAM, SSD and CPU expert visits per request.

Before the decode work in PERF.md, the IQ2_M API smoke test on a B580 with 31 GiB of system RAM used about 4.2 GiB of expert VRAM and an 8 GiB expert RAM cap. One 91-token coding prompt took 17.5 seconds to read from a cold cache. Its short greedy decode ran at 6 tok/s, and the exact prompt repeat ran at 20 tok/s with the prompt cached. Across the 101 token positions routed during both requests, the most-used half of the experts in each layer accounted for 98% of selections. This was one short workload.

## Mixed precision and routing calibration

**Hybrid quality.** `ARCANGEL_MISTRAL5_COLD=/path/to/IQ2_XXS.gguf`, with UD-Q4_K_XL as the model and a routing profile (`ARCANGEL_MISTRAL5_PROFILE`; `profiles/nano-q4.routes` was traced on the Q4 over 8 prompts), reads each layer's `ARCANGEL_MISTRAL5_HOT_EXPERTS` most routed experts (default 51 with a cold file) from the Q4 file and the rest from IQ2_XXS. With 51 / 102 / 179 hot experts, mean KL against the Q4 was 0.22 / 0.13 / 0.055 (IQ2_XXS alone: 0.55), at 17.6 / 16.4 / 14.2 tok/s on a B580 with 31 GiB of RAM (IQ2_XXS alone: 31). Uploading the larger Q4 experts limits the speed. The Q4 alone now decodes at 12 tok/s.

On the later build with the default 4-bit dense weights, the 179-expert setting reached 16.8 tok/s on a fresh 44-token prompt followed by 256 greedy steps at 8,192 context. A 1,024-token prompt processed at 121 tok/s. On the same four teacher-forced coding prompts used above, its mean KL against the saved Q4 reference was 0.117 and top-1 agreement was 87.3%. With dense weights left at Q8 and CPU experts off, it scored 0.106 and 87.7%. The current full-Q4 path also differs from the older saved reference (mean KL 0.008), so the older and newer quality numbers are not directly comparable. These are small tests, not an evaluation of complete coding tasks.

The legacy two-file hybrid can be configured with these settings in `arcangel.env`. Paths may be quoted for the shell. `ARCANGEL_MODEL` points to the first Unsloth shard, and the second shard must be beside it.

```sh
ARCANGEL_MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
ARCANGEL_MISTRAL5_COLD=/path/to/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf
ARCANGEL_MISTRAL5_PROFILE=/path/to/arcangel/profiles/nano-q4.routes
ARCANGEL_MISTRAL5_HOT_EXPERTS=179
ARCANGEL_MISTRAL5_CPU_EXPERTS=2
ARCANGEL_MISTRAL5_CPU_MXFP4=1
```

**Single-file hybrid.** `tools/mistral5_hybrid_gguf.py` writes the same 179-expert hybrid as one 34.9 GiB GGUF (the two source downloads total 76.6 GiB). It copies the quantized bytes unchanged. Each MoE layer's experts are renumbered so the hot ones come first: the hot experts go in `ffn_{up,down}_exps.weight` (Q4) and the rest in `ffn_{up,down}_exps_cold.weight` (IQ2_XXS). The router rows and bias are permuted to match, and the routing profile is stored in the file. Only ArcAngel reads this layout. Load it as the model with no `ARCANGEL_MISTRAL5_COLD` or `ARCANGEL_MISTRAL5_PROFILE`: the engine uses the stored profile, and renumbers a profile given in the original numbering. On the B580, with CPU experts off, it produced the same text as the two-file setup at the same speed (16.76 / 16.75 tok/s).

```sh
pip install gguf   # or put llama.cpp's gguf-py on PYTHONPATH
python tools/mistral5_hybrid_gguf.py /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    /path/to/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf profiles/nano-q4.routes \
    /path/to/NemoChonk-Nano-95B-A7B-Preview-ArcAngel-Hybrid179.gguf
```

Use weights from the same model checkpoint. The supplied profile is a starting point, and a trace from representative prompts can improve its choice of experts. The installer offers `nano-q4` for the full Q4 model. The Compose image includes the profile at `/opt/arcangel/profiles/nano-q4.routes` and reads both models from `/models/`.

Full Q4 is a quality option on larger cards via `--setup nano-q4`. Its GGUF files total 49.7 GiB, and runtime buffers and context consume additional memory. VRAM, RAM and SSD needs depend on the chosen context and cache settings. Large-card performance has not been measured here.

`ARCANGEL_MISTRAL5_MIXED=1` converts cold MXFP4 experts to Q2_0 on first use and caches the converted weights. With no profile, every MXFP4 expert is eligible for conversion. IQ2_M's already-quantized trunk retains its GGUF precision. The original files remain the source for SSD misses. If a converted expert is evicted from both caches, the engine reconverts it on its next use.

To preserve frequently used experts in MXFP4, start the server with native weights and set `ARCANGEL_MISTRAL5_TRACE=/absolute/path/nano.routes`. Send representative prompts and generation requests. The trace records how often each expert was selected in each layer. Restart with `ARCANGEL_MISTRAL5_MIXED=1` and `ARCANGEL_MISTRAL5_PROFILE=/absolute/path/nano.routes`. The most frequently routed fifth of each layer stays in MXFP4 by default. Set `ARCANGEL_MISTRAL5_HOT_EXPERTS` to choose a different count per layer. Prefix reuse skips routing for the reused tokens. Use the Q4 recipe for a trace specific to Unsloth's weights.

Native installations can set these values in `arcangel.env`. For Docker, set them in the Compose environment and use paths visible to the container. The default model mount is read-only, so a trace needs a writable destination such as `/tmp` or a writable volume.

Set `ARCANGEL_MTP=1` to use an embedded head, or `ARCANGEL_MISTRAL5_MTP` to point to a standalone GGUF. Drafting checks stay on the target model and preserve the committed recurrent state when a draft is rejected. The draft length follows the drafter's confidence, up to `ARCANGEL_MTP_K` tokens (default 4): the first token is dropped below 55%, another follows only above 90%, and those need 75%. `ARCANGEL_MISTRAL5_DRAFT_SURE=0` always drafts the full length. The installer downloads the standalone Q8_0 head (3.29 GiB). The installer turns MTP on for `nano-xxs` and `nano-hybrid` (`--no-mtp` leaves it off) and leaves it off for `nano-q2` and `nano-q4`, where it has not been measured since. In earlier B580 engine tests with run-ahead enabled, Hybrid 179 went from 55 to 63-66 tok/s and IQ2_XXS from 69 to 83-87 (PERF.md).

By default, MTP guesses use a separate 4-bit output head over the first 65,536 token IDs when the source head is Q8_0 (`ARCANGEL_MISTRAL5_DRAFT4=0` turns it off, `ARCANGEL_MISTRAL5_DRAFT_VOCAB` sets the rows). They also store the MTP block's keys, values and index keys in 8-bit form (`ARCANGEL_MISTRAL5_MTP_KV8=0` keeps FP16), and route the MTP block to four experts (`ARCANGEL_MISTRAL5_MTP_EXPERTS`, 0 for the shared expert only, up to 10). These settings affect only draft proposals, which the target checks. The target's KV cache keeps its precision. Set `ARCANGEL_MISTRAL5_KV8=1` to use an 8-bit KV cache for the target too. This can change output and should be evaluated for the intended workload. The server logs the target cache precision and the engine logs the number of 8-bit attention layers.

Every installer recipe enables copy drafting (`ARCANGEL_SPEC=copy`). It drafts only when the reply repeats the prompt, and with MTP on both drafters run. On the B580, Hybrid 179 went from 21.7 to 52.1 tok/s returning a renamed class (45.9 at temperature 0.7), and stayed slightly ahead on new code (20.8 to 22.1). Greedy and sampled checks can verify up to 511 copied tokens at a time when the prompt chunk permits it. Long sampled checks can temporarily consume over 1 GiB of host memory. Copy drafting helps most when answers contain long passages from the prompt. Use `ARCANGEL_SPEC=` to disable it. Run `python bench/mistral5_decode.py /path/to/model.gguf` to compare copy drafting and plain generation through the server, or `python bench/mistral5_mtp.py /path/to/model.gguf /path/to/mtp.gguf` to compare MTP draft lengths. Use `bench/mistral5_kv_quality.py` in `ref` and `cmp` modes to compare cache precision on teacher-forced tokens.

The preview supports reasoning and tool calls through the text API. ArcAngel supplies the tool formatting for the text-only AtomicChat template. The Q4 and IQ2_M recipes use the tool templates in their GGUF files. Vision and tensor parallelism are outside this preview. Mixed precision changes model outputs and needs evaluation on the intended workload. The model weights carry the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/LICENSE.md).
