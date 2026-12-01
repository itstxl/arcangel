# Tensor parallel across two cards (experimental)

Status: in progress, 2026-11-30. Steps 1-4 are built and checked with both shards on one B580; the two-card path needs a tester with two cards. A Reddit user reported a private two-card version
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

## Exchanges

Each shard copies its partial sum to where the other reads it: the other card's memory when the two cards have
peer-to-peer access (`ARCANGEL_TP_P2P=0` turns it off), otherwise pinned, uncached host memory. Then it adds the
other's, in shard order (p0 + p1 on both cards, so the replicated state stays bit-identical and both cards route to
the same experts). Ping-pong halves keep a card that runs ahead from overwriting a buffer the other is still reading.

Waiting for the other card (`src/tp.h`): no event of one card is ever waited on by the other card's queue. A
shard's host thread waits for its own copy, publishes it in a small mailbox, and launches its next work once the
other shard has published too. The decode command graph is recorded in ~97 segments that end at the exchanges, one
graph launch per segment; the producing kernels (wo, the expert downs) write the partial straight to where the other
card reads it, and the kernel after the exchange adds it, so an exchange costs no extra commands. This is how
GRIMOIRE's two-card Inkling engine works on B70s without peer-to-peer (`tools/inkling2_gpu.cpp`: launch a segment,
wait for its own event, meet the other card's host thread, launch the next); its two-card decode step is ~24 ms
against ~30 on one B70.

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
memory faults on the copy engine), and the driver's `InOrderDuplicatedCounterStorageEnabled` key hangs. Not yet run
on two cards.

- **Tried and dropped: a kernel spinning on a flag in host memory.** On this driver (compute-runtime 26.35, xe) a
  kernel's polls of host memory did not reliably see the CPU's or the other device's writes (plain atomic loads and
  read-modify-writes each failed in some runs), and a GPU -> CPU -> GPU round trip took ~30 ms because the GPU's
  stores reached host memory late. (GRIMOIRE saw the same: its device-side poll hung an engine.)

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

## How it is checked

1. Same-card test mode against the single-card engine on the B580: `test-forward` against `ref/p1` (top-1 and
   KL, as every engine change is checked), plus a long-prompt needle test. `test-tp` runs one script (prompt,
   greedy steps, verify of 2/4/8/12 with commit, snapshot restore, sampled steps) on the single-card engine and on
   the split one and compares every logit row. The single-card engine is not bit-reproducible (float atomics in
   attention and the experts): against itself it measured max KL 2.5e-2 over that script (`TP_SELF=1`), so the
   split must stay within that, with the same top-1 everywhere.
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
