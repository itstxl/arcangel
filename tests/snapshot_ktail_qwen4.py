#!/usr/bin/env python3
"""Real-card check: a restored Qwen4 prompt snapshot continues like the uninterrupted run.

    ARCANGEL_DEVICE=1 PYTHONPATH=server python tests/snapshot_ktail_qwen4.py --model Qwen4-...-00001-of-00002.gguf

The prompt A is random filler (past the indexer's 2048 tokens, so block selection is on) ending in 3 needle tokens
that fill 3 of the last block's 4 positions: the block is unfinished when the prompt snapshot is taken. A reply
longer than the indexer's raw-key ring (chunk 64: a 72-token ring) then overwrites those positions' raw keys, and
the snapshot is restored, as the server does when the next request diverges after the prompt. The block completes
during the next prefill (1500 more filler tokens, then the first needle token again).

The next-token distribution after that prefill is compared (KL) with the uninterrupted run, and the uninterrupted
run is repeated to measure the engine's own run-to-run noise. Passes when the restored run is within twice that
noise (or 0.02). On a Pro B50 with the fix: 0.0021 vs noise 0.0024 (mean of 4 seeds); without the snapshot keeping
the unfinished block's keys it was 0.0244.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import numpy as np  # noqa: E402

import inkling_server as srv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=str(REPO / "build" / "libinkling.so"))
    ap.add_argument("--n-ctx", type=int, default=16384)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--reply", type=int, default=160)
    ap.add_argument("--filler", type=int, default=6000)
    ap.add_argument("--gap", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    assert a.filler % 4 == 0  # A = filler + 3 needle tokens: 3 of the last block's 4 positions
    ring = (max(a.chunk, 16) + 8 + 3) // 4 * 4
    assert a.reply > ring, f"the reply ({a.reply}) must overwrite the {ring}-position ring"

    e = srv.Engine(a.lib, a.model, a.n_ctx, a.chunk, a.kv_bits, 4.0)
    L = e.lib
    assert e.arch == 1, "a Qwen4 GGUF"
    ZERO, PA = e.SNAP_ZERO, 1
    print(f"chunk {a.chunk} (raw-key ring {ring}), reply {a.reply}, prompt {a.filler + 3}, then {a.gap + 1}",
          flush=True)

    def dist():
        x = e.logits.astype(np.float64)
        x = np.exp(x - x.max())
        return x / x.sum()

    def kl(p, q):
        return float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30))))

    def run(A, Q, detour):
        e.check(L.ink_restore(e.h, ZERO))
        e.prefill(A, 0)
        if detour:
            e.check(L.ink_save(e.h, PA, len(A)))
            tok, pos = int(e.logits.argmax()), len(A)
            for _ in range(a.reply):  # the reply: moves the raw-key ring on past the needle
                tok = e.step_argmax(tok, pos)
                pos += 1
            got = e.check(L.ink_restore(e.h, PA))
            assert got == len(A), f"restore returned {got}, expected {len(A)}"
        e.prefill(Q, len(A))
        return dist()

    rows = []
    for s in range(a.seeds):
        rng = np.random.default_rng(100 + s)
        X, Z1, Z2 = (int(t) for t in rng.choice(np.arange(1000, 31000), 3, replace=False))
        pool = np.setdiff1d(np.arange(1000, 31000), [X, Z1, Z2])
        F = [int(t) for t in rng.choice(pool, a.filler)]
        G = [int(t) for t in rng.choice(pool, a.gap)]
        A, Q = F + [X, Z1, Z2], G + [X]
        ref = run(A, Q, False)
        k = {"restored": kl(ref, run(A, Q, True)), "noise": kl(ref, run(A, Q, False))}
        rows.append(k)
        print(f"seed {s}: KL vs the uninterrupted run: restored {k['restored']:.4f}, noise {k['noise']:.4f}",
              flush=True)

    m = {n: float(np.mean([r[n] for r in rows])) for n in ("restored", "noise")}
    print(f"mean KL: restored {m['restored']:.4f}, noise {m['noise']:.4f}")
    ok = m["restored"] <= max(2 * m["noise"], 0.02)
    print("ok: the restored snapshot continues like the uninterrupted run" if ok else
          "FAIL: the restored snapshot differs from the uninterrupted run by more than the engine's noise")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
