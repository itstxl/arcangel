# Teacher-forced quality check against a reference model.
# Run ref with ARCANGEL_MISTRAL5_KV8=0, then cmp with ARCANGEL_MISTRAL5_KV8=1.
# Reference tokens and log-probabilities are stored in the directory supplied on the command line.
import argparse
from pathlib import Path
import json, time, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.inkling_server import Engine, Tokenizer, gguf_assets

parser = argparse.ArgumentParser(description="Compare FP16 and experimental 8-bit Nano KV caches on teacher-forced tokens.")
parser.add_argument("mode", choices=["ref", "cmp"])
parser.add_argument("model", type=Path)
parser.add_argument("out", type=Path, help="directory for reference tokens and log probabilities")
parser.add_argument("--lib", type=Path, default=ROOT / "build/libinkling.so")
parser.add_argument("--steps", type=int, default=32)
args = parser.parse_args()
mode, model, out, steps = args.mode, str(args.model.resolve()), args.out, args.steps
out.mkdir(parents=True, exist_ok=True)
prompts = [
    "Review this Python function and propose a minimal fix: def merge(items, cache={}):\n    for item in items:\n        cache[item.get('id')] = item\n    return list(cache.values())",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain why this JavaScript prints 3 three times and fix it: for (var i = 0; i < 3; i++) setTimeout(() => console.log(i));",
    "Write a bash one-liner that prints the 5 largest files under the current directory, sizes human-readable.",
]
def wrap(p):
    return '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]' + p + '[/INST]'
def logsoftmax(x):
    x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())

tok = Tokenizer.from_file(str(gguf_assets(model, "mistral5") / "tokenizer.json"))
engine = Engine(args.lib.resolve(), model, 4096, 16, kv_bits=16)
results = []
for k, p in enumerate(prompts):
    engine.check(engine.lib.ink_restore(engine.h, engine.SNAP_ZERO))
    ids = tok.encode(wrap(p), add_special_tokens=False).ids
    t0 = time.monotonic()
    engine.prefill(ids, 0)
    if mode == "ref":
        toks, lps = [], []
        for i in range(steps):
            lp = logsoftmax(engine.logits); lps.append(lp.astype(np.float16))
            t = int(np.argmax(lp)); toks.append(t)
            engine.step(t, len(ids) + i)
        np.save(out / f"ref{k}_logp.npy", np.stack(lps)); (out / f"ref{k}_tokens.json").write_text(json.dumps(toks))
        print(f"prompt {k}: {steps} tokens in {time.monotonic()-t0:.1f}s:", repr(tok.decode(toks, skip_special_tokens=False)[:120]), flush=True)
    else:
        ref = np.load(out / f"ref{k}_logp.npy").astype(np.float64); toks = json.loads((out / f"ref{k}_tokens.json").read_text())
        kls, agree = [], 0
        for i, t in enumerate(toks):
            lq = logsoftmax(engine.logits); lr = ref[i]; pr = np.exp(lr)
            kls.append(float(np.sum(pr * (lr - lq)))); agree += int(np.argmax(lq) == t)
            engine.step(t, len(ids) + i)
        kls = np.array(kls)
        results.append((kls.mean(), np.median(kls), kls.max(), agree / len(toks)))
        print(f"prompt {k}: mean KL {kls.mean():.4f}  median {np.median(kls):.4f}  max {kls.max():.3f}  top-1 {agree}/{len(toks)}", flush=True)
if results:
    r = np.array(results)
    print(f"ALL: mean KL {r[:,0].mean():.4f}  median-of-medians {np.median(r[:,1]):.4f}  worst {r[:,2].max():.3f}  top-1 {100*r[:,3].mean():.1f}%", flush=True)
