#!/usr/bin/env python3
"""Real-card check: a Qwen4 prompt with an image gives llama.cpp's logits.

    ARCANGEL_DEVICE=1 PYTHONPATH=server python tests/images_qwen4.py --model Qwen4-...-00001-of-00002.gguf \
        --mmproj mmproj-....gguf --ref DIR --size 640x448

DIR holds a dump of llama.cpp run on the CPU on the same prompt and pixels: tokens.txt (one id a line, -1 for an
image token), embd.bin (its image rows, f32), gen.txt (its greedy tokens), logits.bin (f32 [steps + 1][vocab]: after the
prompt, then after each greedy token), and WxH.raw (the RGB pixels) beside DIR.

Checked, each as the KL of the next-token distribution from the reference's:
  - the prompt with the reference's image rows, then its greedy tokens one at a time and as speculative checks
  - the same with this repository's encoder
  - restored from a snapshot taken after the image, once a text prompt has overwritten the cache
  - saved to a session cache on disk, the card's memory overwritten, and loaded from a fresh scan of the folder
Then, for comparison and without a verdict, wrong rotary positions for the image (counting up as text does; rows and
columns swapped). They are further off on average, but not in every run: the encoder's rows carry the layout too, and
the engine's own noise from run to run is of the same order. tests/test_images.py checks the positions themselves.
The reference is used up to the end of its answer (<|im_end|>).
"""
import argparse
import ctypes
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))

import numpy as np  # noqa: E402

import images  # noqa: E402
import inkling_server as srv  # noqa: E402
import session_cache as sc  # noqa: E402

PAD, IM_END = 248056, 248046


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--ref", required=True, nargs="+", help="reference directories")
    ap.add_argument("--size", required=True, nargs="+", help="WxH of each one's image")
    ap.add_argument("--lib", default=str(REPO / "build" / "libinkling.so"))
    ap.add_argument("--n-ctx", type=int, default=16384)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--max-kl", type=float, default=0.05, help="the largest mean KL that passes")
    a = ap.parse_args()

    enc = images.Encoder(ctypes.CDLL(a.lib), a.mmproj, 4096)
    e = srv.Engine(a.lib, a.model, a.n_ctx, a.chunk, a.kv_bits, 4.0)
    e.image_id = PAD
    e.enable_images(enc)
    own_rows = enc.rows
    e.layout = e.session_layout()
    identity = {"layout": e.layout[:7]}

    def dist(x):
        x = np.asarray(x, dtype=np.float64)
        x = np.exp(x - x.max())
        return x / x.sum()

    failed = False
    for ref, size in zip(a.ref, a.size):
        ref = Path(ref)
        w, h = map(int, size.split("x"))
        ids = [int(t) for t in (ref / "tokens.txt").read_text().split()]
        gen = [int(t) for t in (ref / "gen.txt").read_text().split()]
        logits = np.fromfile(ref / "logits.bin", dtype=np.float32).reshape(len(gen), -1)
        gen = gen[:gen.index(IM_END) + 1] if IM_END in gen else gen
        logits = logits[:len(gen)]
        rgb = np.fromfile(ref.parent / f"{size}.raw", dtype=np.uint8).reshape(h, w, 3)
        ref_rows = np.fromfile(ref / "embd.bin", dtype=np.float32).reshape(-1, enc.n_embd)
        im = images.Image(rgb, enc.side)
        at = ids.index(-1)
        assert ids.count(-1) == im.n == len(ref_rows)
        toks = [im.id if t == -1 else t for t in ids]
        layout = images.Layout(len(toks), [(at, im)])
        naive = images.Layout(len(toks), [(at, im)])
        naive.rope = np.repeat(np.arange(len(toks), dtype=np.int32)[:, None], 3, axis=1)
        naive.next = len(toks)
        swapped = images.Layout(len(toks), [(at, im)])
        swapped.rope = swapped.rope[:, [0, 2, 1]]
        print(f"{ref.name}: {len(toks)} tokens, image {im.gw} x {im.gh}", flush=True)

        def kls(rows):  # rows: [k][vocab] after the prompt and the first greedy tokens
            out, top = [], 0
            for r, x in zip(logits, rows):
                p, q = dist(r[:e.n_vocab]), dist(x)
                out.append(float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)))))
                top += int(p.argmax() == q.argmax())
            return np.array(out), top

        def steps():
            rows = [e.logits.copy()]
            for k, t in enumerate(gen[:-1]):
                e.step(t, len(toks) + k)
                rows.append(e.logits.copy())
            return rows

        def checks():  # the same tokens as speculative checks of 3, one of them partly kept
            rows, k = [e.logits.copy()], 0
            while k < len(gen) - 1:
                b = gen[k:min(k + 3, len(gen) - 1)]
                keep = 1 if k == 3 else len(b)
                rows += list(e.verify(b, len(toks) + k)[:keep].copy())
                e.commit(keep)
                k += keep
            return rows

        def read(lay, rows):
            enc.rows = (lambda _im, _engine: ref_rows) if rows == "ref" else own_rows
            e.check(e.lib.ink_restore(e.h, e.SNAP_ZERO))
            e.prefill_images(toks, 0, lay)

        def report(name, rows, control=False):
            nonlocal failed
            k, top = kls(rows)
            ok = control or k.mean() < a.max_kl
            failed |= not ok
            print(f"  {name:44s} KL prompt {k[0]:.4f}, mean {k.mean():.4f}, max {k.max():.4f}; top token {top}/{len(k)}  "
                  f"{'' if control else 'ok' if ok else 'FAIL'}", flush=True)

        read(layout, "ref")
        report("reference rows, token by token", steps())
        read(layout, "ref")
        e.check(e.lib.ink_save(e.h, 1, len(toks)))
        first = e.logits.copy()
        report("reference rows, speculative checks", checks())
        read(layout, "own")
        report("own encoder", steps())
        # a later turn that diverges after the image's prompt: K/V below it is intact, everything past it is not
        e.check(e.lib.ink_restore(e.h, 1))
        e.prefill(list(range(1000, 1700)), len(toks))
        e.check(e.lib.ink_restore(e.h, 1))
        e.logits[:] = first
        report("restored after another continuation", steps())
        with tempfile.TemporaryDirectory() as tmp:
            read(layout, "ref")
            e.check(e.lib.ink_save(e.h, e.SNAP_PROMPT, len(toks)))
            first = e.logits.copy()
            t64 = srv.disk_tokens(toks)
            sc.SessionCache(tmp, 1 << 40, 1, identity).save(e, t64)

            def from_disk(rope=True):
                e.check(e.lib.ink_restore(e.h, e.SNAP_ZERO))
                e.prefill([1000 + 7 * i % 9000 for i in range(len(toks) + 300)], 0)  # other rows, keys and positions
                cache = sc.SessionCache(tmp, 1 << 40, 1, identity)
                x = cache.lookup(np.append(t64, 5), 1 << 30)
                if not rope:
                    x.rope = None
                cache.load(x, e, e.SNAP_DISK)
                assert e.check(e.lib.ink_restore(e.h, e.SNAP_DISK)) == len(toks)
                e.logits[:] = first
                return steps()

            def positions(n):  # the engine's own after n tokens, against the layout's: the scores hardly notice a wrong one
                e.check(e.lib.ink_save(e.h, e.SNAP_PROMPT, n))
                want = [layout.next - len(toks)]
                for p in range(n - n % e.layout[4], n):
                    want += layout.rope[p].tolist() if p < len(toks) else [p + want[0]] * 3
                return e.state_rope() == want

            report("loaded from disk", from_disk())
            ok = positions(len(toks) + len(gen) - 1)
            from_disk_only = e.check(e.lib.ink_restore(e.h, e.SNAP_DISK))
            ok = positions(from_disk_only) and ok
            for k, t in enumerate(gen[:5]):  # across the end of the unfinished block
                e.step(t, len(toks) + k)
                ok = positions(len(toks) + k + 1) and ok
            print(f"  {'rotary positions after loading':44s} {'exact  ok' if ok else 'FAIL'}", flush=True)
            failed |= not ok
            report("wrong on purpose: loaded without positions", from_disk(False), control=True)
            e.check(e.lib.ink_restore(e.h, e.SNAP_DISK))
            if positions(len(toks)):
                failed = True
                print("  FAIL: the position check does not notice missing positions", flush=True)
        for name, lay in (("text positions", naive), ("rows and columns swapped", swapped)):
            read(lay, "ref")
            report(f"wrong on purpose: {name}", steps(), control=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
