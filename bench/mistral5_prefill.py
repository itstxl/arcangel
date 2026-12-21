"""Measure uncached Nano prefill, excluding model loading and tokenization."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.inkling_server import Engine, Tokenizer, gguf_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libinkling.so")
    parser.add_argument("--input", type=Path, default=ROOT / "src/mistral5.cpp")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--save-logits", type=Path)
    parser.add_argument("--check-steps", type=int, default=0,
                        help="append teacher-forced logits after timing, using subsequent input tokens")
    args = parser.parse_args()
    if args.check_steps < 0 or args.tokens + args.check_steps > args.context or (args.check_steps and not args.save_logits):
        parser.error("check steps require --save-logits and enough context")
    if not 0 < args.tokens <= args.context or args.runs < 1 or args.chunk < 0:
        parser.error("require 0 < tokens <= context, runs >= 1 and chunk >= 0")
    path = str(args.model.resolve())
    tok = Tokenizer.from_file(str(gguf_assets(path, "mistral5") / "tokenizer.json"))
    text = "<s>[INST]Review this code for bugs.\n" + args.input.read_text()
    all_ids = tok.encode(text, add_special_tokens=False).ids
    if len(all_ids) < args.tokens + args.check_steps:
        parser.error(f"input has only {len(all_ids)} tokens")
    ids = all_ids[:args.tokens]
    engine = Engine(args.lib.resolve(), path, args.context, args.chunk, kv_bits=16)
    if engine.arch != 2:
        parser.error("expected a Nano GGUF")
    print(f"{len(ids)} tokens, context {args.context}, chunk {engine.chunk}", flush=True)
    for run in range(args.runs):
        # Restore only the empty sequence. The expert weight cache can warm up.
        engine.check(engine.lib.ink_restore(engine.h, engine.SNAP_ZERO))
        start = time.perf_counter()
        engine.prefill(ids, 0)
        elapsed = time.perf_counter() - start
        if not np.isfinite(engine.logits).all():
            raise RuntimeError("non-finite logits")
        print(f"run {run + 1}  {elapsed:.3f} s  {len(ids) / elapsed:.1f} tok/s  "
              f"top token {engine.logits.argmax()}", flush=True)
        if args.save_logits and run == 0:
            if args.check_steps:
                rows = [engine.logits.copy()]
                for pos in range(args.tokens, args.tokens + args.check_steps):
                    engine.step(all_ids[pos], pos)
                    rows.append(engine.logits.copy())
                if not np.isfinite(rows).all():
                    raise RuntimeError("non-finite teacher-forced logits")
                np.save(args.save_logits, np.stack(rows))
            else:
                np.save(args.save_logits, engine.logits)


if __name__ == "__main__":
    main()
