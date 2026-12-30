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

- **Mistral 5 Nano throughput on the B580.** The streaming API writes **45.9 tok/s on Seraph** and **51.3 tok/s
  on IQ2_XXS**. Both read roughly 8K tokens in four seconds and 32K in 22 seconds. On the previous nightly,
  Seraph wrote about 15 tok/s and took 76 seconds for the same 7,952-token prompt on a busier desktop.
  Shared expert caching, streamed uploads, faster sparse attention past 16K and adaptive MTP drafts contribute.
- Nano budgets 2 GiB for the desktop in addition to streaming buffers and uses registered host memory for the
  shared expert cache on Level Zero. GPU run-ahead is opt-in. Avoid concurrent workloads that fill VRAM on a
  display GPU. Extreme memory pressure can still cause driver resets. See [Nano tuning](docs/mistral5.md).
- **`docker stop` ends the server at once.** It took Docker's whole grace period and then killed the server: in a container
  the server is process 1, for which the kernel ignores a SIGTERM without a handler. Also while the model loads.
- **Qwen4: IsValorum's VAL-APEX MiniPlus V3 tensor formats run** (#51). `token_embd.weight` may be any format the
  engine has a kernel for (it was read as IQ4_NL only: `qwen4: embedding format` at the first prompt), decode takes a
  BF16 `ssm_beta_alpha`, and `attn_q` / `attn_k` / `attn_v` may each have their own format.
- **Mistral 5 Nano: RAM that fits every expert now holds every expert** (#58). Seraph's automatic budget left 58 of its
  14,336 experts to the SSD, all in its two layers with larger cold experts. The start-up log says how many are covered.
- **Qwen4 on integrated GPUs: prompt chunk 2,048 instead of 512** (#56). They report no free memory, which the automatic
  choice read as a full card. Arc 140V, UD-Q2_K_XL, 32k prompt, as reported: 406 tok/s instead of 263.
- **A request no longer waits for another one's whole prompt.** A card serves one request at a time, so an agent's
  short request used to wait while another agent's long prompt was read (tens of seconds at long context). Now a
  prompt still being read after a second (`ARCANGEL_PROMPT_PAUSE_SECONDS`, `--prompt-pause-seconds`; `0` turns it
  off) pauses between two chunks when a newly arrived request is waiting: its state so far goes to the RAM stash,
  the waiting request runs, and the prompt goes on from where it stopped on the same card. Up to four pauses a
  request; paused prompts do not pause for each other; the expert cache is refreshed once per prompt, not per
  piece (`ink_defer_refresh`). Metric: `prompt_pauses_total`.
- **Qwen4: session cache on disk.** `ARCANGEL_SESSION_CACHE=/folder` (`--session-cache`) saves long
  conversations' engine state (20,000+ tokens; ~13.4 KB a token), so they continue in about a second instead of
  being read again (minutes at long context) after a restart, a sleep, or when more conversations are in use than
  the RAM stash keeps. Saves append only what is new: when the server switches away, before a sleep, on SIGTERM or Ctrl+C,
  and every 16k new tokens. Capped at `ARCANGEL_SESSION_CACHE_GB` (50), least recently used first. Saved state
  is used only by the same model, K/V setting and engine build. C API: `ink_kv_layout`, `ink_rows_read` /
  `ink_rows_write`, `ink_state_save` / `ink_state_load`. Metrics for both caches: `prompt_reused_tokens_total`
  by source (`live`, `stash`, `disk`), the RAM stashes per card (bytes against the budget, stashes, switches back,
  drops by reason, restore time) and the session cache's saves, loads, misses, evictions and errors.
- **A long prompt whose last part changed no longer reads everything again** when an older stash or the session cache
  holds a copy that ends before the change (a 160k-token conversation: ~165 s). The server compared how many tokens
  each copy shares, and the live conversation always shared the most, though its state cannot be rewound. The RAM
  stash now keeps up to six copies (was three; `ARCANGEL_STASH_RAM_GB` still caps it) and, when full, drops a
  conversation's copies older than its last two first. The session cache keeps the states of a conversation's last
  two saves (~65 MB more each), and no longer writes a whole second copy (~2 GB at 160k tokens) when an agent forks a
  conversation for one reply. New metric
  `prompt_reread_tokens_total`; `stash_drops_total` has `reason="outdated"`.
- **Qwen4: a stashed conversation keeps the reply written after its prompt.** Switching away kept the conversation
  only up to its last prompt's end, so the next turn read the model's own reply again (agents taking turns on a card:
  ~10 s after a 9,236-token reply). A stash now holds the conversation up to the reply's end, with the state at the
  prompt's end beside it for a reply that comes back changed. Replies under 128 tokens are still left out; a kept one
  costs its tokens and ~65 MB for the second state, both counted in `ARCANGEL_STASH_RAM_GB`.
- **Sleep when idle:** `ARCANGEL_SLEEP_IDLE_SECONDS` (`--sleep-idle-seconds`), like llama.cpp's flag. After that
  many seconds without a chat completion the engines close, giving the card's VRAM (and pinned host RAM) back. The
  next chat completion loads the model again first (a 503 if it cannot). `/health`, `/stats`, `/metrics`,
  `/v1/models` and `/tokenize` answer without waking it. Off by default. The log warns when Qwen4's expert cache comes
  back clearly smaller after a wake (less VRAM free), which slows decoding.
- **Metrics by card:** with several cards (`ARCANGEL_DEVICES`), the per-request metrics and the engine gauges carry a
  `device` label (the card that ran the request), so Grafana can show each card's speed, requests and context. The
  gauges were summed over the cards before (`context_size_tokens` read 360448 for 256k + 96k), and
  `stashed_conversations` counted only the first card's. One engine: unchanged unless `ARCANGEL_DEVICE` is set.
- **Qwen4 on two cards, two requests at once (EXPERIMENTAL):** `ARCANGEL_DEVICES=1,0` (`--devices`) runs one engine on
  each listed card in one process, each with its own context (`ARCANGEL_CTX=262144,98304`), K/V cache and
  conversations; a request goes to the card holding its conversation. The engines share one pinned host copy of the
  experts and one mapping of the n-gram table (C API `ink_open_shared`) where two servers would each pin their own.
  Qwen4 UD-Q2_K_XL on a Pro B50 + B580: 13.6 GiB of host RAM instead of 26.6 GiB for two servers, same speed.
- **Stashing when two conversations share a long start:** a conversation is now stashed whenever switching would lose
  1,024+ of its tokens. Before, two agent sessions with the same long system prompt never stashed each other. The log
  now says when a conversation is stashed, switched back to (with the restore time) or dropped.
- **Qwen4: conversation stashes.** Switching between two long conversations no longer re-reads the other one from
  scratch (a 160k-token conversation: ~160 s on a B50). As with Inkling, the server keeps up to three conversations in
  host RAM: their K/V rows, the indexer's pooled keys and the recurrent state (C API `ink_stash`; ~13.4 KB a token
  with 8-bit K/V, `--stash-ram-gb` / `ARCANGEL_STASH_RAM_GB` sets the budget).
- **Mistral 5 Nano: conversation stashes** too (10 KB a token). Its experts are pinned in most of the RAM, so the default
  budget is at most half of what is left once it has loaded.
- **A prompt that fails to read no longer breaks the requests after it:** the server goes back to an empty conversation.
- **The session cache keeps conversations with images too** (`--mmproj`, #60). Their files also hold the images' ids,
  each conversation's rotary offset and the positions of its last unfinished block, and which projector read the
  images: another image in the same place, or another projector, never matches. Text conversations' files are as
  before. C API: `ink_state_rope`, `ink_state_set_rope`.
- **Qwen4 reads images.** `--mmproj mmproj-*.gguf` (or `ARCANGEL_MMPROJ`) loads Qwen4's image projector
  (`qwen3vl_merger`) and `/v1/chat/completions` then takes `image_url` parts with base64 `data:` URLs, several per
  request. Images are encoded on the card in memory borrowed from the expert cache for that moment (or on the CPU); follow-up turns do not encode them
  again. Without the option nothing changes. See [docs/vision.md](docs/vision.md) (#50, #53, by ndragon798).
- The installer turns the MTP head on for `nano-xxs` and `nano-hybrid` (3.29 GiB more to download, `--no-mtp` to skip it). Nano's expert RAM cache now leaves 4 GiB available to the system instead of 6.
- Fixed a crash with Hybrid 179 and an MTP head, and a hang with MTP while the GPU queue ran ahead.
- Experimental Nano expert skipping (`ARCANGEL_MISTRAL5_SKIP`, off by default): decode drops light routed experts that are not on the GPU. IQ2_XXS reached 53 tok/s plain and 59 with MTP, Hybrid 179 28 instead of 18, but Hybrid 179 passed 20 of 30 Python tests instead of 26. See [Nano tuning](docs/mistral5.md).
- `./install.sh --setup nano-xxs --mtp` downloads the standalone MTP head (3.29 GiB). MTP drafts now default to a 4-bit draft head, an 8-bit MTP KV cache and four routed experts.
- Nano can compute RAM-resident experts on the CPU while waiting for other experts to load from disk during decode.
- Faster Mistral 5 Nano prefill on IQ2_XXS and Hybrid 179. The engine groups expert work, overlaps weight transfers and selects sparse attention keys on the GPU. Larger automatic chunks and FP16 dense projections can change generated tokens. See [Nano tuning](docs/mistral5.md) for controls.

## v1.3.0

Released 2026-12-20.

- **Mistral 5 Nano (NemoChonk) on Intel Arc.** ArcAngel now serves the 95B-parameter, ~7B-active text preview on
  discrete Arc GPUs with expert caching across VRAM, system RAM and SSD. Install with
  `./install.sh --model mistral5`. Only the B580 has been tested for Nano; other card recipes are estimates.
- **ArcAngel Seraph: Q4-level coding scores in 30% less space.** Seraph is our own single-file build of Mistral 5
  Nano. For each layer it keeps the 179 most-routed experts (of 512) from Unsloth's UD-Q4_K_XL and takes the rest
  from IQ2_XXS, using routing statistics we measured. At 34.9 GiB it is 29.8% smaller than the 49.7 GiB Q4 quant.
  On 164 EvalPlus HumanEval tasks it scored 95.7% base / 90.9% plus and Q4 scored 95.1% / 90.9% (greedy decoding,
  low reasoning, 8K context, 6,144-token output cap; four Seraph and three Q4 answers reached the cap). Outputs are
  not identical to Q4 (87% top-1 token agreement), and one task is 0.61 percentage points, so this is not evidence of
  a general quality advantage. [Download it on Hugging Face](https://huggingface.co/Enpora/NemoChonk-Nano-95B-A7B-ArcAngel-Seraph-Intel-Arc-GGUF)
  or install with `--setup nano-hybrid`.
- **Nano IQ2_XXS: faster prompt reading and fresh code.** On a shared B580, a 4,096-token code prompt read at
  526–538 tok/s at 96K capacity; a 1,024-token prompt read at 424–447 tok/s at 8K. On three fresh-code server
  prompts, decode averaged 43.5 tok/s with the automatic ~14 GiB expert RAM cache and copy drafting off. These
  are separate measurements; context, RAM, prompt length and hardware affect throughput.
- **Nano IQ2_XXS: copy drafting is on, and greedy copies are checked up to 511 tokens at a time.** Greedy checks pick
  tokens on the GPU. A partly kept check reruns only the recurrent layers. On the B580 (IQ2_XXS), returning a
  renamed class went from 38 to 160 tok/s greedy, or 37 to 116 tok/s at temperature 0.7. Fresh code remains near 37.
  Optional 4-bit MTP output and 8-bit K/V caches reduce draft cost or memory use. The target's 8-bit cache changes
  model outputs and is experimental.
- **Nano IQ2_XXS: the RAM expert cache is shared out by how widely each layer routes.** With a routing profile, layers
  that spread their routes over many experts get more RAM slots than layers with a few hot ones (each keeps two thirds
  of an equal share). With a 12 GiB cache on the B580 this cut SSD reads on three fresh-code prompts from 7,734 to
  4,279 and raised decode from 33-35 to 39-40 tok/s, with unchanged output. Hybrid 179 sizes its hot (Q4) and cold
  (IQ2_XXS) RAM pools the same way: fresh code 13.5 -> 19.4 tok/s with a 14 GiB cache. `ARCANGEL_MISTRAL5_BALANCE=0`
  restores equal shares.
- **ArcAngel Seraph as one GGUF.** `tools/mistral5_hybrid_gguf.py` combines the hot Q4 and cold IQ2_XXS experts into
  a single 34.9 GiB file, down from 76.6 GiB of downloads, with the quantized bytes copied unchanged. The engine reads
  its layout directly, using the routing profile stored in the file. Same output and speed as the two-file setup.
- **Nano Q4: RAM sharing by routing spread** applies too when a routing profile is set (fresh code 12.3 -> 13.1 tok/s,
  same output).
- **Copy drafting is on for every installer recipe**, Nano included. On Seraph a renamed class went from 21.7 to
  52.1 tok/s greedy and 21.2 to 45.9 at temperature 0.7; new code 20.8 -> 22.1. `ARCANGEL_SPEC=` turns it off.

- **Benchmark fix:** `bench/depth.py` now requests `reasoning_effort=none`, which avoids an HTTP 500 from
  Inkling’s template and is also accepted by Qwen4.

- **Qwen4: a restored snapshot keeps the indexer's keys of the unfinished block.** The indexer pools each 4-token
  block's raw keys when the block completes, from a ring that holds about one prompt chunk. A snapshot taken mid-block
  (the prompt snapshot, at the prompt's end) did not keep them: after a reply longer than the ring, restoring the
  snapshot and continuing pooled that block from other tokens' keys, a slightly wrong key in the indexer's selection
  past 2k tokens. Snapshots now keep those up to 3 rows per attention layer.
- **Qwen4: GGUFs with a BF16 PLE conv kernel load correctly** (#41). `ple_conv1d.weight` was read as F16 or F32
  only: a BF16 copy (some community quants, e.g. VAL-APEX) was read as F32, garbage weights read past the tensor.
- **Builds ~6x faster:** the GPU code is compiled per kernel by up to 8 `ocloc` processes at once (`INK_DEVICE_SPLIT`,
  `INK_LINK_JOBS`): the engine's compile step 1,680 -> 258 s on 24 threads, same load time and speed.
- **Docker / installer: `tokenizers` pinned below 1.0.** tokenizers 1.0 dropped `Tokenizer.token_to_id`, which the
  server uses (Qwen4's stop token, the tool-call parser), so a freshly built image or install crashed at start-up
  (`AttributeError: 'tokenizers.Tokenizer' object has no attribute 'token_to_id'`).
- **Tensor parallel: fixed a hang.** A card waiting for the other card's half of an exchange could go to sleep just
  after that half arrived and then wait for the next one, which after an operation's last exchange never comes: the
  request stalled for good with both cards idle and nothing in the log. It struck within a few to ~30 requests on a
  B580 + Arc Pro B50 pair (cards of different speed wait on each other more often). Qwen4's two-card mode shares the
  code.
- **Tensor parallel: uneven expert splits (Inkling).** When half of the experts does not leave a card room for its
  engine (two different cards, or one that also drives the desktop), more of them go to the other card, in steps of
  64 of the 1152-wide expert layer, as few as are needed. `ARCANGEL_TP_SPLIT=n` sets the first card's width by hand.
  The log line shows the split (`expert width 640 + 512`). Inkling UD-Q4_K_XL now runs on a B580 (with the desktop
  on it) + Arc Pro B50 at 96k context: 704 + 448, 95-102 tok/s on code, 181 on a file rewrite.
- **Tensor parallel: the drafter's VRAM reserve only on the lead card.** The room the server keeps free for DFlash2
  while the engine sizes itself was also kept on the second card, where the drafter never runs (420 MiB). That was
  the difference for Inkling UD-Q4_K_XL at 32k context on a B580 (with the desktop on it) + Arc Pro B50.
- **Inkling expert offloading: AVX2 kernels for Q4_K, Q5_K and Q5_0 experts (#19)**, for files whose offloaded
  experts use them (the shipped UD-Q4_K_XL's are NVFP4 and Q8_0, which the CPU already computed).
- **Inkling expert offloading with UD-Q2_K_XL: the CPU computes the offloaded experts.** The CPU kernels read none of
  UD-Q2_K_XL's expert formats, so every offloaded layer was read by the GPU over PCIe on every token, without the
  hot-expert cache. They now read Q2_0, IQ2_S, IQ2_XXS, IQ2_XS and IQ1_S too, decoded in AVX2 registers: on an Arc
  Pro B50 with `INK_OFFLOAD=once` and a B580-sized expert cache, 67-73 tok/s on new code (32-38 over PCIe), 98 on a
  file rewrite (64-65), 57-62 on short answers (35-36).
  Offloaded layers the CPU still cannot compute are named in the log. `test-cpu-experts` checks the CPU's output
  against the weights decoded from the file. Note: UD-Q2_K_XL can fail `bench/longctx.py multi` (60k tokens), with
  or without offloading and on either card: at greedy decoding its reasoning can turn to reciting the filler and
  never answer. Which runs fall into it is decided by near ties (top-two gaps under 0.1 logits) and small run-to-run
  differences; it is the model's behaviour, not a wrong result (replaying a failing run's tokens through plain
  decoding differs only at near ties, and a B50 without offload recites the same way once on that path).
- **Qwen4 UD-Q3_K_XL: the CPU can compute the hot-expert cache's misses (#18, with `Q4_CPU_IQ=1`).** AVX2 kernels
  for its IQ3_S and IQ4_XS experts (mean KL against llama.cpp 0.0077, GPU-only 0.0071). On a B580 with 32 GB single-channel DDR5 (Core Ultra 5
  250K Plus, 96k context, 8-bit K/V): 65 tok/s short answer, 73 new code, 81 file rewrite. UD-Q3_K_XL is not an
  installer recipe yet. Also: a CPU gate / up format other than Q4_K / Q5_K takes the per-row kernel.
- **Qwen4 UD-Q2_K_XL: the CPU can compute the hot-expert cache's misses, with `Q4_CPU_IQ=1`.** Its gate and up
  experts are IQ3_XXS, which the CPU kernels did not read; they now do (IQ3_S and IQ4_XS down were added in #18). It is
  off by default: on a B580 with a 6-core Ryzen 5 5600X (96k context, 8-bit K/V, ~115 of 256 experts cached) it was
  2-7% slower than the GPU reading the misses over PCIe without drafting (new code 82 vs 85 tok/s, short answer 71 vs
  78) and about even with copy + MTP drafting; on an Arc Pro B50 with a 12-core Ryzen 9 3900X (256k, 165 cached) it
  was ~4% faster after an 80k-90k prompt. The
  start-up log (at the first request) now says why the CPU does not compute the misses (`Q4_NO_CPU`, IQ formats
  without `Q4_CPU_IQ=1`, a CPU without AVX2 / FMA / F16C, or a layer with formats it cannot read).
  `test-qwen4-cpu` checks the CPU kernels against the file's weights. The K-quant files (UD-Q4_K_XL) still compute
  their misses on the CPU by default, as since v1.2.1.
- **Qwen4: copy drafting with `--spec-draft-k` 4 to 7 no longer fails:** Qwen4 checks at most `spec_max` tokens (4 by
  default). Copy drafts grown after a fully kept one were already capped there (#21), but the first copy draft took
  `--spec-draft-k` as given, so with 4 or more a check ran past the limit and the request failed with HTTP 500
  ("qwen4 engine: verify batch larger than spec_max()"). It is now capped the same way.
- **Inkling: a long prompt is served from the cache again after its own follow-up (#14):** in `bench/sbench.py`'s
  `long` / `follow` pair, `long` was read in full on every pass (74k-87k tokens, 76-92 s) though the follow-up was
  cached: `long` is a strict prefix of the follow-up the engine held, and a snapshot cannot be rewound, so only a
  request at least one token past a snapshot could use it (its first token needs logits, which snapshots do not
  hold). The server now keeps the logits beside the prompt snapshot and each stashed conversation, so a request that
  is exactly a snapshotted prompt (a retried request, or `long` from its stash) reads nothing, and a stashed prompt
  that matches the request exactly wins over the longer live conversation. Up to 3 conversations are stashed (was
  2; the host RAM budget, `--stash-ram-gb`, still applies), so `long`, its follow-up and an edited file all stay
  cached between short requests. Qwen4 has no conversation stashes yet, so there only an exact repeat of the last
  prompt reads nothing; `long` after its follow-up is still read in full (#24).
- **Inkling engine: prompt scratch buffers freed once on close:** buffers the prompt path grows after start-up (dequant
  scratch, bias table, attention K/V packing, expert scratch and offsets) were allocated outside the engine's list of
  allocations: a grown buffer leaked on `ink_close`, and the planned one it replaced was freed a second time. One
  helper (`FastEngine::regrow`) now swaps the entry in that list, so the destructor frees each buffer exactly once.
- **The server now exits on a dead tensor-parallel engine:** a failed shard breaks the engine for good ("a shard
  failed earlier; restart the engine"), but the process kept serving `GET /health` 200 and 500ing every request, so
  a supervisor with `Restart=on-failure` never saw a failure -- the slot sat dead until someone noticed. The engine
  now exposes its state over the C API (`ink_alive()`: 1 serving, 0 broken, both TP engines), `/health` answers 503
  once an engine is broken, and the first request to hit one exits 70 after reporting the error, so systemd / an init
  container restarts it (docs/tensor_parallel.md).

- Fix: with expert offloading (`ARCANGEL_OFFLOAD` / `INK_OFFLOAD`, Inkling 2 Mini) and speculative decoding, a request
  could fail with HTTP 500 "cpu experts: at most 8 tokens per batch" once a copy draft was kept whole: the next check
  was allowed 16 tokens, and the CPU expert kernel takes 8. The engine now reports 8 as its longest check with CPU
  experts (`ink_max_check`), and longer checks take the prompt path instead of failing. Without offloading checks stay
  16 tokens. Since 2861fc4 (16-token checks).


- **Prometheus metrics**: `GET /metrics` (on the API port) has throughput (tokens and the time spent reading prompts
  and generating, so decode and prefill tok/s and the prompt-cache hit rate), histograms of queue wait, time to first
  token, prefill and request duration, per-request speeds and sizes, requests by finish reason, HTTP responses,
  speculative decoding's drafted and kept tokens, and gauges for running and queued requests, context in use and
  stashed conversations. `ARCANGEL_METRICS_PORT` (`--metrics-port`) adds a listener that serves only `/metrics` and
  `/health`, for a Prometheus on another machine while the API, which has no authentication, stays on localhost.
  No new dependency. See docs/usage.md, Monitoring.
- **Qwen4-35B-A3B Q4: prompt reading +29-34%** (B580, server): 1,045 / 1,075 / 1,074 -> 1,348 / 1,424 / 1,436 tok/s
  at 4k / 30k / 90k. The next layer's experts now stream in without a copy queue waiting on the compute queue (that
  wait slowed the next kernel ~6 ms a layer); 4096-token prompt chunks when the lent cache slots hold them (half the
  PCIe expert traffic a token, the cache keeps its size); prompt attention on the matrix units for the 4- and 8-bit
  K/V caches (`attend_sx`, 24% faster than the scalar kernel).
- **Qwen4 Q4 decode a few % faster:** new code 100 -> 110 tok/s, edit 142 -> 147, after 4k / 30k 93 / 86 -> 98 / 89.
  The CPU computes its missed experts two rows at a time (same results bit for bit), the GPU queues the next layer
  before the CPU's part is done (a Level Zero event the host signals), cheaper cache bookkeeping in the router.
- **Qwen4 on two cards (EXPERIMENTAL):** `ARCANGEL_TP=2` now splits Qwen4-35B-A3B across two cards as it does
  Inkling (each card holds half of every layer's heads and expert width, and caches twice the experts). Installer:
  `./install.sh --model qwen4 --setup q2|q4 --dual`, or offered when it finds two of the same card. Checked with both
  halves on one B580 (same accuracy as one card); estimated ~1.3x decoding and ~1.5x prompt reading on two B580s, not
  yet measured on real cards: reports welcome. Design: docs/tensor_parallel.md.
- `bench/depth.py`: the long-context benchmark behind the README's depth rows. `test-qwen4`: `Q4_LG_SAVE` /
  `Q4_LG_CMP` compare two engine runs' logits.

## v1.2.1

Released 2026-12-05.

- **Qwen4-35B-A3B Q4 decode ~2x** (B580, UD-Q4_K_XL, 96k context, server): short 49 -> 81 tok/s, new code 52 -> 101,
  a file rewrite 68 -> 145, new code after 4k / 30k / 90k 45 / 43 / 39 -> 86 / 79 / 76. Q2 faster too: 83 / 107 /
  148 -> 92 / 118 / 164, after 4k / 30k / 90k 77 / 73 / 70 -> 98 / 92 / 83. Same accuracy (mean KL against llama.cpp
  0.0086 for Q4, 0.013 for Q2).
  - The Q4_K / Q5_K / Q6_K experts repacked at load into planes (lossless, the same bytes): the expert kernels 3-5x
    faster, and misses read over PCIe in 16-byte loads.
  - The experts a token misses in the card's cache are computed by the CPU (AVX2, from the pinned system RAM, which it
    reads ~3x faster than the GPU over PCIe) while the GPU runs the cached ones; the best-scored miss of each layer is
    copied into the cache afterwards on a copy engine. `Q4_NO_CPU=1` turns it off.
  - The MTP block's experts are managed on the device too and its drafts take the fused MoE; the draft's head scores
    the first 98,304 ids and the chat's control tokens (99.8% of code and prose tokens): a draft 2.5 -> 1.3 ms.
  - Long context: the indexer's block scores a sub-group per block, its top-k with the scores in registers, its query
    on the fused kernel: decode after 90k 15.3 -> 13.5 ms a token.
  - Sampling (temperature > 0) on the GPU for Qwen4, as for Inkling: no logits copied to the server.
  - The n-gram table is read with `MADV_RANDOM` and every row's page requested before decoding (removes the 30%
    swings on 32 GB machines, where the table does not stay in the page cache), on a helper thread with the pass.
- `docker compose up --build --watch arcangel` rebuilds and restarts the server when image inputs change.
- Docker builds retry failed GPU package index downloads and stop instead of falling back to Ubuntu 24.04's older GPU compiler.
- Reduced the serving Docker image size by shipping only the oneAPI libraries needed at runtime, including both Level Zero adapters, and leaving the compiler packages in the build stage.

## v1.2.0

Released 2026-12-04.

**Qwen4-35B-A3B joins Inkling 2 Mini, and Inkling 2 Mini is much faster.** Arc B580 (12 GB), the default recipes,
through the server; llama.cpp (Vulkan) on the same card, model and quant.

Qwen4-35B-A3B (UD-Q2_K_XL, 96k context, 8-bit K/V; llama.cpp with its experts of 16 layers in system RAM, the least
that loads, no drafting):

| | ArcAngel v1.2 | llama.cpp |
|---|---|---|
| Short answer | **83 tok/s** | 23 tok/s (3.5x) |
| New code | **107 tok/s** | 23 tok/s (4.6x) |
| Rewriting a file | **148 tok/s** | 23 tok/s (6.5x) |
| New code after 4k / 30k / 90k of source | **77 / 73 / 70 tok/s** | 22 at 4k; 1.8 at 30k |
| Prompt reading at 4k / 30k / 90k | **1,306 / 1,292 / 1,258 tok/s** | 307 at 4k; 38 at 30k |

Inkling 2 Mini (UD-Q2_K_XL, 96k context, 4-bit K/V, DFlash2; llama.cpp with its DSpark draft model):

| | v1.1 | ArcAngel v1.2 | llama.cpp |
|---|---|---|---|
| New code | ~90 tok/s | **135 tok/s** | 33-38 tok/s (~3.8x) |
| Rewriting a file | ~140 tok/s | **272 tok/s** | |
| New code after 4k / 30k / 90k of source | 75 / 71 / 52 | **117 / 95 / 78 tok/s** | ~18 at 30k (5.3x); 90k does not fit |
| Prompt reading at 4k / 90k (drafter loaded) | 984 / 705 | **1,616 / 1,268 tok/s** | ~225 at 4k (7.2x); 90k does not fit |
| Prompt reading, peak (8k, more free VRAM) | ~1,000 | **~2,500 tok/s** | |

- **Qwen4-35B-A3B** (Qwen), a second model with its own engine: 256 experts (8 a token, 3B active), Gated DeltaNet
  and sparse attention, a built-in MTP block that ArcAngel drafts with. `./install.sh --model qwen4`, API model
  `qwen4-35b-a3b`, natively or in Docker. `./install.sh` asks which model to install (on cards with a Qwen4 recipe;
  `-y` keeps Inkling 2 Mini).
  - The experts live in pinned system RAM with a hot-expert cache on the card that the GPU manages itself (admitted
    on a miss, copied inside the expert kernel), so every card runs both recipes: **Q2** (UD-Q2_K_XL, the fastest)
    and **Q4** (UD-Q4_K_XL, better quality; B580: 49 / 52 / 68 tok/s short / code / edit, ~1,040 tok/s prompts).
    96k context on the B580, 64k on the B570, up to 1M on the Pro cards (cards-qwen4.tsv). The B580 recipes are
    tested; the rest are sized from each card's memory.
  - A fused decode path (several layers' small steps in one kernel, token counts fixed at compile time, the LM head
    in a planar Q6_K layout), GPU argmax, and MTP plus copy drafting checked four tokens at a time.
  - 8-bit or 4-bit K/V cache (`--kv-bits`): 8-bit where the card can spare it, 4-bit where it cannot. Accuracy
    against llama.cpp (mean KL): Q2 0.013, Q4 0.009; the quantized caches within ~0.003.
  - Long prompts borrow the cache's last slots for their scratch while they run, so the cache is larger for decode;
    prompt chunks of 2048 tokens where the cache holds 64+ experts a layer; the indexer's scoring on oneMKL.
  - Needs 32 GB of system RAM for Q2 and 48 GB for Q4 (the 11.5 GB n-gram table shared by both wants to stay in the
    page cache). Lunar Lake has no Qwen4 recipe yet.
- **Inkling 2 Mini: prompt reading up to ~2,500 tok/s**, from ~1,000 in v1.1 (B580, an 8k prompt): the prompt path's
  matrix multiplies on the matrix units through oneMKL, experts grouped across chunks, a new attention kernel, and
  every prompt buffer planned at start-up. In the server's default setup (96k context with the DFlash2 drafter
  loaded) 4k prompts read at 1,616 tok/s (984 in v1.1) and 90k at 1,268 (705); with more VRAM free (a smaller
  context, no drafter, or a larger card) it reaches ~2,500. Details below.
- **Inkling 2 Mini: generation ~1.5x faster**: new code ~90 -> 135 tok/s, a file rewrite ~140 -> 272, new code
  after 90k of source 52 -> 78. Plain decode is ~20% faster (int8 dot products on the packed instruction) and
  speculative decoding gains more (a learned check policy, 16-token checks, attention and the LM head of checks on
  the matrix units). Details below.
- README, installer, server and the repository description describe the engine, not one model; the README lists each
  model with its performance and recipes.

Everything since v1.1.0, in detail:

- **Speculative decoding faster** (B580, UD-Q2_K_XL, server at temperature 0): edits 227 -> ~265 tok/s, code
  ~150 -> ~160, an 87k-token prompt 63-72 -> 73-86; replayed greedy traces: code 141 -> ~170, prose 131 -> ~154.
  - The DFlash2 check-size policy learns how often its confidence bins are accepted while serving (the fitted
    table is the prior), and its step / check costs are today's: the old defaults priced a check of 8 at 53 ms
    (now ~27), so it almost never drafted 7 tokens.
  - Checks of up to 16 tokens on the fast path (longer ones took the prompt path: 270+ ms for 12). A copy draft that
    was kept whole earns a 15-token draft next (`ink_max_check` tells the server the limit).
  - A check's full attention on the matrix units for checks of 8 and 16 (80k context: a check of 8 49 -> 39 ms),
    the 16-token checks also for the sliding-window layers, with chunks that grow with depth so their partials fit
    in the prompt pool. Sliding-window checks read V from local memory; the striped P.V no longer uses local float
    atomics.
  - Decode attention with the 4-bit cache reads each V row once for the three query heads (80k: 4.6 -> 3.4 ms a
    step).
  - The LM head of checks of 4 and 8, and of DFlash2 drafts, on the matrix units (check of 8: 1.23 -> 0.80 ms).
  - The check buffers are part of the start-up memory plan.
- **Prompt reading with the drafter loaded faster** (B580, UD-Q2_K_XL, 96k context, the server's setup; v1.1 read
  4k / 90k prompts at 984 / 705 tok/s): 8k 1,214 -> 1,873 tok/s, 32k 1,354 -> 1,743, 86k 784 -> 1,379 (110 -> 62 s).
  With a small context and no drafter 8k prompts still read at ~2,500 (1024-token chunks in groups of 8).
  - Prompt attention runs a new kernel where each sub-group owns its 8 query rows end to end: the softmax in registers
    on the matrix units' results, 40 query tokens per work-group instead of 16 (each key read and unpacked from the
    4-bit cache 2.5x less often), double-buffered K/V tiles. An 86k prompt's attention 41 -> 30 s. It no longer needs
    the packed fp16 key window (67 MB at 1024-token chunks: room for larger groups). `INK_FA2=1` uses it only past
    16k keys, `INK_FA2=0` not at all.
  - The automatic prompt chunk is chosen by a time-per-token model fitted to measurements; the previous score picked
    256-token chunks whenever a little more VRAM was free (1,214 tok/s at 8k against 1,546 for 512).
  - One VRAM safety margin, 384 MB (`INK_MARGIN_MB`), for the engine's plan and every load check: the engine kept
    512 MB and the drafter another 512 MB of its own, so the drafter's load could fail on a desktop's normal swings.
    The server reserves exactly the drafter's needs (360 MB) while the engine plans. Lowest free VRAM through a
    server run: 352 MB (was 453).
  - The drafter gets the features of the prompt's last 1,088 tokens (was 2,112, `INK_TAP_HORIZON`): the chunks
    before them read grouped. Drafting is as good (code after a 29k prompt, a file edit), an 8k prompt 9% faster.
  - The prompt's last chunks, which feed the drafter, are read grouped too (the drafter's features of a group
    collected side by side, the drafter fed once the group is done): an 8k prompt 1,692 -> 1,873 tok/s.
  - The memory plan's allowance for decode buffers is 16 MB (64 before; ~7 MB are allocated).
- **Long prompts with DFlash2 ~25% faster**: loading the drafter turned off the grouped (visit-major) prompt path for
  the whole prompt, though the drafter only needs the last ~2k tokens' features. The chunks before them now take the
  grouped path (B580, 96k context, an 86k prompt: 110 -> 83 s).
- Docker: apt retries downloads (a Launchpad PPA outage failed the nightly image build with exit code 100).

- Fix: on two cards, DFlash2 no longer fails to load at large contexts (192k on two B580s, issue #15). The
  speculative checks' command graphs, and the check buffers they need, were built when the engine loaded, before
  the drafter, in VRAM the start-up planning did not count. They are now built before the first check, after the
  drafter; if they no longer fit, checks are submitted directly (as `INK_TP_VGRAPH=0` does).
- Fix: the release image did not build since the int8 dot-product change (the SPIR-V extension flag needs a target
  per device when the build compiles for several).
- **Prompt reading ~2.5x faster** (B580, UD-Q2_K_XL, an 8k prompt in `bench-prefill`: ~1,000 -> ~2,500 tok/s; ~2,700
  with more free VRAM). The prompt path's matrix multiplies now go through oneMKL's SYCL BLAS: weights unpacked to
  fp16 and multiplied on the matrix units by the library, experts one at a time. Chunks of 2048 tokens run each
  layer's experts for a group of chunks together (twice the tokens per expert, weights unpacked once a group); the
  group size follows the free VRAM. On by default when oneMKL is found at build time: the installer offers to
  install it (`intel-oneapi-mkl-sycl` on Arch, `intel-oneapi-mkl-sycl-devel` from Intel's repository on
  Debian/Ubuntu/Fedora, ~2 GB on disk); without it ArcAngel builds as before. `-DINK_MKL=OFF` builds without it;
  `INK_DQ=0` / `INK_DQE=0` / `INK_VGROUP=1` turn its parts off at run time. The Docker image includes it (the
  four libraries ArcAngel loads, 176 MB): same prompt speed as a native build (B580, 8k prompt: 2,483 tok/s).
  Server defaults (96k context, 4-bit KV): 1,038 -> 2,048 tok/s.
- **Prompt memory planned at start-up**: every prompt buffer (including the attention bias table and packed K/V
  window, which were allocated on the first prompt and never counted) is sized and allocated when the engine
  starts, so a setup that loads runs every prompt at the same speed and cannot run out of VRAM mid-request. The
  automatic prompt chunk prefers a smaller chunk with oneMKL over a larger one without it; `INK_MEM=1` prints
  the plan. On two cards no visit-major memory is planned (it does not run there).
- **Offload: prompt reading ~3.3x faster** (B580, UD-Q4_K_XL with the single-pass layers' experts in system RAM,
  96k context: 8k prompt 653 -> 2,144 tok/s). The offloaded experts now go through the oneMKL path too, read by
  its unpack kernels straight from system RAM, once per group of chunks. The group's scratch shares the hot-expert
  cache's VRAM while a prompt is read (the cache is refilled after it, as before), so the cache keeps 13 experts a
  layer of the 16 it had (the rest goes to the prompt buffers every prompt needs).
- **Decode ~20% faster** (B580, UD-Q2_K_XL: 69.7 -> 84 tok/s at short context, 78.7 at 8k) and **speculative
  checks ~30% cheaper** (8 tokens 41 -> 29 ms): int8 dot products now compile to the packed instruction (the SYCL
  helper they used unpacked every operand byte by byte), the codebook tables are staged in local memory for the
  expert gate-up, the LM head and IQ3_XXS rows run on int8, the MXFP4 layer is converted exactly to NVFP4 at load,
  and the depth mix, top-k and a few small steps were rewritten or fused. Same results (llama.cpp reference KL
  unchanged).
- **Arc 130V (Lunar Lake)**, and Lunar Lake laptops with 16 GB: the 130V and 140V share a PCI ID and both come
  with 16 or 32 GB of memory, so the installer picks the recipe by memory (16 GB: UD-Q2_K_XL at 32k, or UD-IQ1_S at
  64k) and names the GPU from the CPU (Core Ultra 5 2xxV: 130V). Same build as the 140V (`lnl_m`); not yet run on
  a 130V or a 16 GB machine.
- **Decode no longer slows down with the context size you allocate**: attention launched work for every 256-key
  slice of the whole cache, not just the filled part (the command graph is recorded once), and the step that
  combines the slices read them all. Empty slices now write nothing and the combine stops at the last token.
  B580, 96k context: decode step 15.3 -> 14.8 ms and a check of 8 tokens 41.7 -> 39.6 ms, now the same as at 8k.
  Arc Pro B70 at 512k (issue #13): code 104.9 -> 119.5 tok/s on one card; two cards 132.1 -> 154.3 at 512k and
  119.7 -> 154.8 at 1M (1M was 9-10% slower than 512k; now the same).
- Two cards: speculative checks run as recorded command-graph segments between the exchanges, like decode
  (they were submitted kernel by kernel); `INK_TP_VGRAPH=0` goes back. `INK_TP_TIME=1` prints where a step's time
  goes (each card's GPU, waiting for the other card), and `INK_TP_SPIN=1` polls instead of sleeping. On two B70s
  (issue #13) the graphed checks halve the exchange cost (~1.75 us an exchange, 0.8% of a step); spinning gains
  nothing there and stays off.
- Prompt chunk 2048 by default on big chips (>= 32 Xe-cores, the Pro B70): +4.5% prompt reading on two B70s; the
  other cards keep 1024 (no gain on a B580). `ARCANGEL_CHUNK` in arcangel.env sets it (issue #13).
- Fix: `ARCANGEL_DEVICE` in arcangel.env was ignored (`server/run.sh` did not export it) (issue #13).
- Installer: with `--no-deps`, missing packages now come with the command that installs them (e.g. Ubuntu 26.04
  without `python3-venv`); Ninja is suggested when missing. Ubuntu 26.04 added to the tested list (issue #13).

## v1.1.0

Released 2026-12-01.

- **Two cards (experimental)**: `ARCANGEL_TP=2` splits the model across two Xe2 cards (tensor parallel), and the
  installer offers it with two of the same card (`--setup dual`; on two B580s, UD-Q4_K_XL with a 192k context).
  Run on two Arc Pro B70s (no peer-to-peer, exchanges through host memory): ~120-130 tok/s, an hour of live use
  with no faults. See docs/tensor_parallel.md.
- Two cards: the device pick no longer takes an integrated GPU (its memory is the system's RAM, so it outranked any
  card; this also hit single-card machines with an iGPU enabled) (thanks [prg3](https://github.com/prg3), PR #10).
- Two cards: one way to exchange, and no GPU waits on the other card any more (each card's host thread waits for
  its own copy). The GPU-side waits crashed on two Arc Pro B70s without
  peer-to-peer; `ARCANGEL_TP_MODE` (event / host) is gone.
- **Faster unpacking**: NVFP4 experts (most of every Q4 recipe) and IQ2_XXS / IQ2_XS: UD-Q2_K_XL +1.3%, the
  UD-Q4_K_XL offload recipe +2% on a B580; more on the full-VRAM Q4 cards (not measured here).
- **Speculative decoding with offloading**: copy drafting and DFlash2 now run in the offload setups too. A check runs
  the CPU's experts for all its tokens at once (each distinct expert read once; a new batched AVX2 kernel), next to the
  cached experts on the GPU; the GPU also takes the uncached experts most of a check's tokens share, reading them from
  RAM over PCIe (the split calibrates itself); checks run as command-graph segments; and they feed the hot-expert
  cache's counts. B580, UD-Q4_K_XL offload: +16% prose, +39% new code, +94% rewriting a file.
  `ARCANGEL_OFFLOAD_SPEC=0` turns it off.
- **Dense Q4_K / Q6_K layers on DP4A**: GGUFs that store the attention projections, wo or the LM head in Q4_K or
  Q6_K (some community quants; the Unsloth UD quants use Q8_0 there and are unchanged) run those matvecs on int8
  activations: 1.2-1.3x on those kernels, +4% decode on an Arc 140V. `INK_MVQ8` (bitmask: 1 proj, 2 wo, 4 head;
  default 3, 0 = off) (thanks [alpha2beta](https://github.com/alpha2beta), PR #12).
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
