# Tensor parallel across two cards (experimental)

Status: experimental, 2026-12-02. Built and checked with both shards on one B580, and run by users on two Arc Pro B70s on two boards (PR #10 without peer-to-peer, issue #13 with it): 154 tok/s on code, no faults. A Reddit user reported a private two-card version
(2x B580 on Windows, UD-Q4_K_M at 204,800 context, ~94 tok/s short and ~77 at 100k). Their code is not
published, so this is our own design. It is built to be checked on one card: both halves of the split run
on the same GPU and must reproduce the single-card output.

## Goal

- Run one model across two Xe2 cards: half the weight bytes and half the KV cache per card. A Q4 model fits
  without offload, and contexts are about twice as long as on one card.
- Faster decode. Each card reads about half the weights per token, minus the cost of the exchanges. Expect
  about 1.4-1.5x, not 2x: each card still runs all ~580 kernels per token (a fixed cost that halving the work
  does not shrink), plus ~0.7 ms of exchanges at ~7.5 us each. Prompt reading gains more (close to 2x): it is
  compute-bound and the exchanges are spread over whole chunks.
- Keep speculative decoding. On coding work it is worth more than the second card (one B580 with copy drafting
  and DFlash2: 80-95 tok/s; the reported two cards without it: ~94), so TP without it would add capacity but
  little speed. It is part of v1, not a later step.
- Off by default, behind `ARCANGEL_TP=2` and `ARCANGEL_TP_DEVS=a,b`, and marked experimental in the README and
  in the server log line.
- Expected memory per card for UD-Q2_K_XL: weights 4.7 GB (shard 0, with the LM head) and 4.4 GB (shard 1),
  against 8.7 GB on one card; the KV cache halves as well.

## The split

Everything before an exchange is computed on each card for its own part; everything after it is the same on
both cards (replicated, computed redundantly: it is small).

| Part | Card 0 | Card 1 | Notes |
|---|---|---|---|
| Q heads (wq, q_clip, rel, sink_proj, gate rows) | 0-11 | 12-23 | per head; `rel` is 16 rows per head, sink 1, gate 128 |
| KV heads (wk, wv, k_conv/v_conv channels, k/v_conv_proj, cache) | 0-3 | 4-7 | GQA 3: Q heads 3k..3k+2 use KV head k, so the halves line up |
| wo (input columns) | 0-1535 | 1536-3071 | output: a partial D vector -> **exchange 1** (sum) |
| attn_post_conv, residual, depth mix, controllers, norms | full | full | replicated, after exchange 1 |
| router (gate_inp, probs_b), top-8, weights | full | full | replicated: both cards pick the same experts |
| expert gate_up (gate rows and the matching up rows) | n_ff 0-511 | n_ff 512-1151 | split points at multiples of 256 (K-quant superblocks) |
| expert down (input columns) | 0-511 | 512-1151 | output: a partial D vector -> **exchange 2** (sum) |
| ffn_post_conv, residual | full | full | replicated, after exchange 2 |
| embedding, output norm, LM head | full | - | v1: card 0 only (0.28 GB); a vocab split is a later step |

Two exchanges per layer visit, 48 visits: 96 sums of 2,304 floats (9 KiB) per token. Full-attention and
sliding-window caches split by KV head, so each card holds half of every slot. Convolution histories: the K/V
channels split with their heads; the attention-out and FFN-out channels are replicated.

Weights are sliced at load time, from the GGUF bytes, before repacking: rows (`ne[1]`, per expert for the 3-D
expert tensors) are a byte range; input columns (`ne[0]`, for wo and down) are a byte range inside each row at a
block boundary. The repacked layouts are then built per card from the sliced tensor, so no kernel changes for
the matrix-vector paths. The uneven expert split (512 / 640) costs card 1 about 25% more expert time than card 0
per token; an even 576 / 576 split is used instead when every down tensor's block size divides 576 (checked per
file at load; likely for UD-Q2_K_XL, whose downs are Q2_0 / NVFP4 / MXFP4, to be confirmed in step 1).

Uneven splits (2026-12-15): a shard's expert width can be any multiple of the split unit (64, or a larger expert-down
block), `Shard::ff0` / `ff_n`. The sum after exchange 2 does not care how the width is divided. `TpEngine` keeps the
even split unless a mixed pair leaves one card without room for its engine (an estimate from the context and K/V
bits, plus the margin and 0.5 GiB of slack, and the drafter's reserve on shard 0). Then it moves one unit at a time
to the card with more room, as few as make both fit. `ARCANGEL_TP_SPLIT=n` sets shard 0's width.
Checked by `test-shard` (an uneven split's parts put back together are the original bytes) and `test-tp`.

## Exchanges

Each shard copies its partial sum to where the other reads it: the other card's memory when the two cards have
peer-to-peer access (`ARCANGEL_TP_P2P=0` turns it off), otherwise pinned, uncached host memory. Then it adds the
other's, in shard order (p0 + p1 on both cards, so the replicated state stays bit-identical and both cards route to
the same experts). Ping-pong halves keep a card that runs ahead from overwriting a buffer the other is still reading.

Waiting for the other card (`src/tp.h`): no event of one card is ever waited on by the other card's queue. A
shard's host thread waits for its own copy, publishes it in a small mailbox, and launches its next work once the
other shard has published too. The decode command graph is recorded in ~97 segments that end at the exchanges, one
graph launch per segment; the producing kernels (wo, the expert downs) write the partial straight to where the other
card reads it, and the kernel after the exchange adds it, so an exchange costs no extra commands.

Speculative checks (2, 4 or 8 tokens) run the same way since 2026-12-02: each check size is recorded at load, one shard
after the other, as graph segments that end at the exchanges (before, a check was submitted kernel by kernel, so
after every hand-off the host had to submit the next layer's kernels one at a time while the GPU waited).
`INK_TP_VGRAPH=0` goes back to direct submission. (Recording both shards' check graphs at the same moment, on first
use, once gave wrong logits on one B580; recording at load avoids that.)

Measuring on two cards: `INK_TP_TIME=1` prints, every 64 decode steps or checks, the time an operation takes, how
long each card's host thread waited for its own GPU and for the other card, and the wait per exchange.
`INK_TP_SPIN=1` makes a card's host thread poll its GPU's event instead of sleeping on it (less wake-up latency, one
busy CPU core a card). On one card both halves share the GPU, so neither shows there what it does on two.

On two Arc Pro B70s with peer-to-peer (issue #13, 2026-12-02): an exchange costs ~1.75 us, 0.8% of a ~21.5 ms step;
~92% of the step is each card's own GPU work, and the cards are balanced. The check graphs halve the exchange cost
(`INK_TP_VGRAPH=0`: 3.65-4.4 us, 2.4x the wait for the other card), and `INK_TP_SPIN=1` gains nothing there (the
own-GPU wait grows ~1 ms on a 6-core CPU), so it stays off. Further two-card speed has to come from the GPU work per
token, not the exchanges.

History (2026-12-01). The first version made the GPU wait instead: the add was submitted depending on the other
card's copy event, and nothing waited on the host (3.3-5.3 us a hop on one B580). On two Arc Pro B70s on an Arrow
Lake board (PR #10; xe refuses peer-to-peer between the slots, different root ports) it crashed on the first request:
copy / compute engine page faults on both cards (CAT errors), a Level Zero abort, with and without speculative
decoding. The likely cause: with the default (v2) Level Zero adapter an in-order queue's events are the driver's
counter-based events, so a GPU waiting on the other card's event reads that card's memory, which without
peer-to-peer is not mapped. A host-synchronised fallback (wait for the queue, a barrier, no graphs) served fine there,
151 tok/s with speculative decoding; it and the GPU-side waits are gone now, the scheme above replacing both.
`test-tp` on one B580 (both shards, 1,500-token prompt, two runs each): all three matched the single-card engine
within its noise (decode 23.0 / 22.4 / 21.3 ms: with both shards on one GPU the work runs one after the other in
every case, so these timings do not rank them for two cards). Ruled out on the way: the classic adapter
(`SYCL_UR_USE_LEVEL_ZERO_V2=0`) loses the device on this engine even on one card (a weight upload from file-backed
memory faults on the copy engine), and the driver's `InOrderDuplicatedCounterStorageEnabled` key hangs. On the two
B70s it then ran clean: ~118-132 tok/s with speculative decoding at short context, an hour of live use with no faults.

- **Tried and dropped: a kernel spinning on a flag in host memory.** On this driver (compute-runtime 26.35, xe) a
  kernel's polls of host memory did not reliably see the CPU's or the other device's writes (plain atomic loads and
  read-modify-writes each failed in some runs), and a GPU -> CPU -> GPU round trip took ~30 ms because the GPU's
  stores reached host memory late.

## Scope of v1

- Decode (`step`), prompt chunks (`prefill`) and snapshots / stash (each card saves its own half).
- Linux only.
- Speculative decoding: copy drafting and DFlash2. Only the target's verify pass is split (`vvisit` for
  batches of 2, 4 and 8, `verify_prefill` through `bvisit` for longer drafts), with the same slices and the
  same two exchanges per visit, each now a batch of VB vectors. The drafters need no split: copy drafting runs
  on the host, and DFlash2 reads the target's embedding and LM head (card 0) and four hidden-state taps from the
  residual stream, which card 0 holds in full after each exchange. So DFlash2 runs on card 0. `commit` and
  `verify_sample` run on both cards (each keeps its own convolution history); logits come from card 0.
- DSpark (opt-in) is left out with TP for now.
- No CPU expert offload with TP.
- A failed shard breaks the engine for good (the two are out of step): every later call throws
  "a shard failed earlier; restart the engine". The server treats that as fatal: `GET /health` answers
  503 from then on, and the first request to hit the broken engine exits with status 70 so a supervisor
  (`Restart=on-failure` in the bundled service file, an init container, ...) restarts it. The engine
  exposes it over the C API as `ink_alive()` (1 serving, 0 broken), which older `.so` pairs with older
  servers simply do not call.

## How it is checked

1. Same-card test mode against the single-card engine on the B580: `test-forward` against `ref/p1` (top-1 and
   KL, as every engine change is checked), plus a long-prompt needle test. `test-tp` runs one script (prompt,
   greedy steps, verify of 2/4/8/12 with commit, snapshot restore, sampled steps) on the single-card engine and on
   the split one and compares every logit row. The single-card engine is not bit-reproducible (float atomics in
   attention and the experts): against itself it measured max KL 2.5e-2 over that script (`TP_SELF=1`) with a
   1,500-token prompt and 7.6e-2 with 4,096 tokens, so the split must stay within 1e-1. Both engines decode the
   single-card engine's tokens, and a different top-1 is accepted as a near tie when the two tokens are within 0.1
   logits on both (a tie that flips the other way on the other card is not an error).
2. Unit test of the weight slicing: a sliced matrix-vector product summed over the halves equals the unsliced
   one for every weight format the model files use (`tests/format_test.sh` style, on GGUF retypes).
3. Two-card speed and stability: by a tester with two cards, reported in an issue before the README calls it
   anything but experimental.

## Order of work

1. Weight slicing in `Model` (a shard index and a split table), with its unit test.
2. FastEngine with a shard: head and width counts from the split, exchange points in `visit` and `bvisit`,
   LM head on shard 0. Same-card test mode, graphs off first, then on.
3. The verify path with a shard: exchange points in `vvisit`, `commit` on both shards, `test-verify` in
   same-card test mode.
4. `TpEngine` in front of two FastEngines (step, prefill, verify, commit, snapshots); capi and the server use it
   when `ARCANGEL_TP=2`, with copy drafting and DFlash2 on card 0.
5. Two-card exchange through pinned host memory with flags and a timeout.
6. Installer and README: an experimental two-card setup row, off by default.

## Qwen4-35B-A3B (2026-12-05)

The same switch (`ARCANGEL_TP=2`, `ARCANGEL_TP_DEVS`) runs Qwen4 across two cards: `qwen4::TpPair`
(`src/qwen4_tp.{h,cpp}`) drives two `qwen4::Engine`s, one per shard, in lockstep (shard 1 on a worker thread), over
the same `TpLink` exchanges as above. The installer's `--dual` (with `--setup q2` or `q4`) writes it.

| Part | Card c (of 2) | Notes |
|---|---|---|
| DeltaNet `attn_qkv_gate`, `ssm_conv1d` | key heads 8c..8c+7, value heads 8c.. and 16+8c.. | value head h reads key head h % 16, so the pairs stay on one card |
| `ssm_dt`, `ssm_a`, `ssm_beta_alpha` | those value heads | |
| `ssm_out` | its input columns of those heads | -> exchange 1 |
| QSA `attn_q` / `attn_k`, `attn_v` | query heads 8c..8c+7 / KV head c | 8 query heads a KV head |
| `attn_output` | input columns 2048c.. | -> exchange 1 |
| experts, shared expert: gate, up | FF rows 256c.. | one K-quant superblock |
| experts, shared expert: down | input columns 256c.. | -> exchange 2 |
| hyper-connections, router, norms, indexer, PLE, embedding, LM head, MTP `eh_proj` | full | replicated |

The weights are sliced at load from the GGUF bytes, before repacking, so the kernels are the single-card ones with
the shard's head and FF counts (`Hp` holds them). Both cards run the head, so both pick the same tokens (greedy, GPU
sampling, MTP drafts) with no token hand-off. Each card's hot-expert cache holds half of every expert, so it holds
about twice the experts; a cache miss is computed by the CPU for that card's half (3 threads a card). The exchange
after the MoE needs the CPU's part first, so the deferred CPU hand-off is off.

Checked with both halves on one B580 (`Q4_TP=0,0` in `test-qwen4` / `bench-qwen4`): mean KL against llama.cpp over 30
decode steps 0.0091 (one card 0.0086); a prompt through the batched path matches the single-card engine to KL 5e-5;
later steps differ from it by 0.0086 a step, the routing flips of a changed summation order (single-card kernel
swaps give 0.003-0.005).

Expected speed (one half alone on a B580, `bench-qwen4` with `Q4_SHARD=0/2`, all experts cached): a 2-token check
13.0 -> 10.2 ms of kernel time; about 5 ms of it is work both cards repeat (hyper-connection mixing 2.6, head 1.2,
router 0.9: small, latency-bound kernels). With the misses mostly gone (16.4 ms a real check now) and the exchanges,
~12 ms: ~1.3x decoding. Prompts: 1,432 -> 2,306 tok/s for one half at 8k, ~1.5x after the exchanges (a 4096-token
chunk exchanges 32 MB twice a layer). Splitting the head's vocabulary would save ~0.6 ms a check but needs three more
exchanges for sampling. Not yet measured on two cards.
