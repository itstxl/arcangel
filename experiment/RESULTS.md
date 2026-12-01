# Dual-TP experiment results (2026-12-01)

Machine: Arrow Lake + 2x Intel Arc Pro B70 (PCIe 04:00.0, 09:00.0), kernel 7.3.5-zabbly+.
xe rejects P2P between the two B70s: "do not share an upstream bridge or whitelisted
host bridge" — so ArcAngel's TP exchange falls back to host memory.

Window: `dual-tp-window2.sh` (run of 2026-12-01 00:11-00:18 CST, all phases sequential,
cards verified free >20 GiB before each phase; LLM stopped/restarted around it).

## Results

| Phase | Config | Result |
|---|---|---|
| A1 | TP=2 EVENT, spec + DFlash2 on | Crashed on first request |
| A2 | TP=2 EVENT, spec + DFlash2 off | Crashed on first request (identical) |
| A3 | TP=2 EVENT, TP_DEVS=0,0 (one card) | OOM: 1M ctx does not fit one 32 GiB card |
| B  | TP=2 HOST, spec + DFlash2 on | **Works**: 16 tok req ok, 256 tok @ 151 tok/s, spec 182/205 accepted |

The EVENT-mode crash is identical with and without speculative decoding / DFlash2,
so the fault is in the TP exchange path itself.

## Evidence (dmesg, aligned to phase timeline)

- At A1's and A2's first request, BOTH cards log:
  `Tile0: GT0: Engine memory CAT error [18]: class=bcs|ccs, guc_id=10`
  (bcs/ccs = blit/copy engines) plus
  `Fault response: Unsuccessful -ENOENT / -EINVAL`, FaultLevel 4,
  faulted VAs like 0x0000b8e5c6ae0000 (card 04) / 0x0000c71e386e0000 (card 09).
  Two distinct ASID pairs across the two phases = two fresh engine generations.
- The SYCL runtime then dies in both cases:
  `Abort was called at 3748 line in file: ./level_zero/core/source/cmdlist/cmdlist_hw.inl`
  (core dumped).
- P2P rejection x6 per engine start (A2 and B startups).
- Zero GPU faults during the HOST-mode phase, which handled real requests cleanly.

## Interpretation

ArcAngel's EVENT TP exchange (even in its host-memory fallback form, per the engine
describe line "event (through host memory) exchanges") faults on the first real
request: the copy engines DMA into host exchange buffers and hit CAT (command
address translation) errors; xe fails the contexts and the level-zero runtime
aborts. HOST mode ("host-synchronised exchanges", direct submit + host barriers)
is stable and fast (15151 tok/s decode with spec on 2x B70).

Single-card TP (TP_DEVS=0,0) is not viable at 1M ctx: both shards' weights
(17.4 GiB) + per-engine caches exceed 32 GiB.

## Consequences / options

1. Run the ArcAngel service dual-GPU with `ARCANGEL_TP_MODE=host` — works today.
2. EVENT mode needs an upstream ArcAngel (or SYCL/xe) fix for the exchange path.
3. P2P between the two B70s is refused by this xe; newer xe/kernel may whitelist
   the board's root ports — worth testing if it lands (P2P would remove the host
   bounce from the exchange, though HOST mode already works without it).

Note: the b70 LLM and ArcAngel dual-TP cannot run at the same time (both need
both B70s; LLM alone uses 59.6/64 GiB). Use the window script to swap.

Logs: /tmp/arcangel-experiment2.log, /tmp/arcangel-w2-{A1,A2,A3,B}.log, /tmp/b70-restart-trap.log
