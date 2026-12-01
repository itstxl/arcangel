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

---

## Benchmarks (2026-12-01 00:44 window, partial — see incident note)

Planned ladders (1-card B1, 2-card 65k B2, 2-card 1M-production B3) did not
complete cleanly (script exited early; see incident below), but the B1 phase
produced a strong real-world datapoint: while the b70 LLM was stopped, ArcAngel
single-card (TP=0) on 8081 was probed by a live agent client (the port's usual
resident) and **served ~40 minutes of real 44k–53k-context tool-calling
conversations without a crash**:

- Long-context decode: **71–140 tok/s** across ~20 requests (44k–52k prompt
  context, 8-bit KV, spec on: e.g. 355/423, 283/560, 216/402 drafted tokens
  kept — 54–88% acceptance).
- Fresh 23,111-token prefill: **19.30 s ≈ 1,198 tok/s**; cached-prompt
  increments: 536 new tok in 0.77 s (≈696 tok/s), 681 new in 0.89 s (≈765 tok/s).
- Small fresh prompts: 16 tok at 94–163 tok/s (cold, single card).

Combined with the v2 window's B phase (2-card HOST, production config):
256 tok @ **151 tok/s**, spec 182/205 accepted (89%).

Interim numbers (pending clean re-run tomorrow for the full ladders):

| config | decode tok/s | prefill tok/s (fresh) | spec acceptance |
|---|---|---|---|
| 1 card, 44–53k ctx, live agent traffic | 71–140 | ~1,198 (23k prompt) | 54–88% |
| 2 cards HOST, 1M ctx, 256-tok request | 151 | (0.185 s / 24 tok ≈ 130, tiny) | 89% (182/205) |

### Incident: bench window exited early (rc=1 during B1 warmup)

- The window ran from my tool call with a 40-minute foreground timeout; the
  script died right after B1 warmup with rc=1 and its EXIT trap's LLM restart
  was blocked because the orphaned ArcAngel B1 python (PID 1847206) still held
  the GPU. Killed manually, LLM restarted by hand (~7 min), all healthy.
- The outer 40-minute tool timeout is the prime suspect for killing the
  window (signal order produced rc=1). Tomorrow: launch the script detached
  (`nohup ... &` + setsid), poll from separate short calls.
- B2/B3 never ran; phase logs empty.

### Bench script fixes queued for tomorrow

- Run detached so tool-call timeouts can't kill the window.
- Mark benchmark prompts with a distinctive token (BENCHMARKER) so they are
  findable in the server log even if live traffic interleaves.
- Log curl HTTP codes per request; treat connection failure as phase failure.

---

## Production cutover: vLLM -> ArcAngel (Dec 2026, live)

Goal: switch the production backend (2x Qwen3.8-27B vLLM, ports 8081+8082) to ArcAngel/Inkling on both GPUs,
with the ability to flip back and forth.

### What was set up
- Repo: `experiment/flip.sh` (one-command switcher, idempotent, persists boot state, rollback to vLLM)
  and `experiment/arcangel-slot/` (unit template + per-port env configs).
- Service: static `arcangel.service` (TP=2, both B70s, port 8082, 1M ctx, 8-bit KV, spec + DFlash2)
  - was already enabled; enabled + started during the flip.
- Boot default: ArcAngel (arcangel.service enabled). vLLM never auto-starts (`restart=no` containers).
  Flip state persists: each flip re-enables/disables arcangel accordingly.
- 2-slot mode available via `flip.sh arcangel-slots` (2x TP=1, ports 8081+8082) for parallel sessions.

### Flip as executed (2026-12-01 13:54)
```
stop vLLM (b70 stop --all)  -> cards free (32614 MiB each)
enable --now arcangel.service -> up in ~30 s, health OK
```
Post-flip: 8081 free; 8082 serving `inkling-2-mini` at 1048576 context (direct completion OK).

### Caveat (b70-launcher gateway)
The local 7570 gateway routes via a model registry that only knows vLLM engines (route `gw/pi/8082`);
after the flip it reports `No ready model on port 8082. Start it in B70 Launcher first.`
Everything else is unaffected: the caddy-fronted public routes (llm-gpu1.greidan.us -> 8082,
llm-gpu0.greidan.us -> 8081) serve ArcAngel unchanged (OpenAI-compatible), and the launcher
registry does NOT know about ArcAngel - by design, since ArcAngel is not a launcher engine.

### Tunables (context per session / parallel sessions)
| Knob | Scope | Effect |
|---|---|---|
| `ARCANGEL_CTX` / `--n-ctx` | per engine instance | total context (prompt+completion); per-slot in the 2-slot mode |
| `ARCANGEL_KV_BITS` (8\|4) | per engine instance | 8 = ~16.6 GiB VRAM per 1M tokens (fits one B70); 4 doubles max context per GiB |
| `--max-tokens` (default 32768) | per request | default completion cap (overridable per-request via max_tokens) |
| `ARCANGEL_STASH_RAM_GB` | per engine instance | host RAM for stashed conversations (default: 1/4 RAM = 16 GiB here) |
| server concurrency | per instance | 1 request at a time (serialized); /stats `busy` shows it |
| number of parallel sessions | per machine | number of ArcAngel server instances: 1 (TP=2) or 2 (2x TP=1, one card each) |

One TP=2 server = 1 session at full speed (~118-157 tok/s measured). 2x TP=1 = 2 sessions,
smaller per-stream. Both modes serve 1M context on this hardware. To run 2 full-TP streams,
that would need 2x TP=2 instances (~20 GiB per card) and contention - not recommended as default.
