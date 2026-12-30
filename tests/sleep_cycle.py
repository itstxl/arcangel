#!/usr/bin/env python3
"""Real-card check for --sleep-idle-seconds: open the engine, read a prompt, close it (what a sleep does), N times.
The card's free VRAM just after each reopen must stay the same every round (a few MiB of drift at most); if it falls,
ink_close leaks and a server that sleeps loses VRAM at every sleep.

    PYTHONPATH=server python tests/sleep_cycle.py --model M.gguf [--n-ctx 32768] [--rounds 10] [--prompt 3000]
                                                  [--spec-dflash2 DIR] [--devices 0,1]

Needs the card(s) to itself: stop the ArcAngel service first. The Qwen4 engine sizes its expert cache to the free VRAM,
which would hide a leak (fewer cache slots, same free VRAM): the cache is fixed at Q4_CACHE_SLOTS (default here 128).
--auto-cache leaves the sizing to the engine, as the server does, and checks that every reopen gets about the same cache as
the first open (Qwen4). Run it with the server's --n-ctx and --kv-bits: a cache that barely fits is the case that breaks.
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import inkling_server as srv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=str(REPO / "build" / "libinkling.so"))
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--prompt", type=int, default=3000, help="prompt tokens read each round (grows the prompt scratch)")
    ap.add_argument("--spec-dflash2", default=None)
    ap.add_argument("--devices", default=None, help="Qwen4 on several cards (ink_open_shared), e.g. 0,1")
    ap.add_argument("--auto-cache", action="store_true", help="Qwen4: check the automatic cache size instead of free VRAM")
    a = ap.parse_args()
    if a.auto_cache:
        os.environ.pop("Q4_CACHE_SLOTS", None)
    else:
        os.environ.setdefault("Q4_CACHE_SLOTS", "128")  # a fixed cache: a leak then shows as less free VRAM
    devices = [int(d) for d in a.devices.split(",")] if a.devices else []
    t0 = time.time()
    if devices:
        engines = srv.open_shared_engines(a.lib, a.model, devices, [a.n_ctx] * len(devices), 0,
                                          [a.kv_bits] * len(devices), 1.0)
    else:
        engines = [srv.Engine(a.lib, a.model, a.n_ctx, 0, a.kv_bits, 1.0, dflash2_dir=a.spec_dflash2)]
    toks = [(i * 7919) % 20000 + 1000 for i in range(min(a.prompt, a.n_ctx - 1))]
    # round 0 is a warm-up: its prompt is the first to run, and the GPU code its kernels need is loaded then and kept
    # for the process (per-kernel device code, INK_DEVICE_SPLIT; ~65-250 MiB on a B50), whatever the engines do after.
    # Drift is measured from round 1.
    first = None
    slots = []  # each round's experts per layer, one a card
    for r in range(max(a.rounds, 3)):
        if r:
            t0 = time.time()
            if devices:
                srv.reopen_shared_engines(a.lib, engines)
            else:
                engines[0].attach(engines[0].open_handle())
        t_open = time.time() - t0
        free = [e.free_mb() for e in engines]
        slots.append([e.cache_slots() for e in engines])
        if None in slots[-1] and a.auto_cache:
            sys.exit("--auto-cache needs a Qwen4 model and a library with ink_cache_slots")
        if r == 1:
            first = free
        for e in engines:
            e.load_prompt(toks)
        for e in engines:
            e.release()
        drift = ", ".join(f"{f - f0:+d}" for f, f0 in zip(free, first)) if first else "warm-up"
        print(f"round {r}: open {t_open:.1f} s, free after open {free} MiB (drift {drift}), cache slots {slots[-1]}", flush=True)
    if a.auto_cache:
        shrank = any(s < 0.9 * s0 for row in slots for s, s0 in zip(row, slots[0]))
        print("SHRANK: a reopened engine got a much smaller expert cache" if shrank else "ok: the cache keeps its size")
        sys.exit(1 if shrank else 0)
    worst = min(f - f0 for f, f0 in zip(free, first))
    print("ok: no leak" if worst >= -16 else f"LEAK: {-worst} MiB lost over {max(a.rounds, 3) - 2} close/reopen cycles")
    sys.exit(0 if worst >= -16 else 1)


if __name__ == "__main__":
    main()
