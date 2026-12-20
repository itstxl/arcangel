"""Measure Nano MTP drafting and verification on fresh greedy text."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.inkling_server import Engine, Tokenizer, gguf_assets, verify_accept_greedy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("head", type=Path, help="GGUF containing a compatible MTP block")
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libinkling.so")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    os.environ["ARCANGEL_MISTRAL5_MTP"] = str(args.head.resolve())
    model = str(args.model.resolve())
    tokenizer = Tokenizer.from_file(str(gguf_assets(model, "mistral5") / "tokenizer.json"))
    engine = Engine(args.lib.resolve(), model, args.context, args.chunk, kv_bits=16)
    if not engine.has_mtp:
        raise RuntimeError("the model did not load its MTP block")
    prompt = ('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
              '[INST]Write a C function that parses a dotted IPv4 address string into a uint32_t, '
              'rejecting malformed input. Explain the edge cases briefly.[/INST][THINK][/THINK]')
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    reference = None
    for k in (0, 1, 2, 3):
        engine.check(engine.lib.ink_restore(engine.h, engine.SNAP_ZERO))
        engine.prefill(ids, 0)
        token = int(engine.logits.argmax())
        pos = len(ids)
        result = [token]
        drafted = accepted = checks = 0
        draft_s = verify_s = commit_s = 0.0
        started = time.perf_counter()
        while len(result) < args.tokens:
            if not k:
                token = engine.step_argmax(token, pos)
                result.append(token)
                pos += 1
                continue
            before = time.perf_counter()
            proposals = engine.mtp_draft(token, pos, k)
            after_draft = time.perf_counter()
            predictions = engine.verify_argmax([token, *proposals], pos)
            after_verify = time.perf_counter()
            kept, token = verify_accept_greedy(proposals, predictions)
            engine.commit(kept + 1)
            after_commit = time.perf_counter()
            draft_s += after_draft - before
            verify_s += after_verify - after_draft
            commit_s += after_commit - after_verify
            drafted += len(proposals)
            accepted += kept
            checks += 1
            result.extend(proposals[:kept] + [token])
            pos += kept + 1
        elapsed = time.perf_counter() - started
        if reference is None:
            reference = result
        print(f"k={k}  {(len(result) - 1) / elapsed:.2f} tok/s  accepted={accepted}/{drafted}  "
              f"draft/check/commit ms={1000*draft_s/max(checks, 1):.2f}/"
              f"{1000*verify_s/max(checks, 1):.2f}/{1000*commit_s/max(checks, 1):.2f}  "
              f"same tokens={result[:args.tokens] == reference[:args.tokens]}", flush=True)


if __name__ == "__main__":
    main()
