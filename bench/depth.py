#!/usr/bin/env python3
"""depth.py PORT CTX_TOKENS SEED [TEMP] [MAX_TOKENS]: this repository's source files as context (~CTX_TOKENS tokens,
0: none, the file order shuffled by SEED so no two runs share a cached prefix), then a request for new code.

Prints the server's own timings: prompt tokens processed and the prompt reading rate, then the generation rate.
The README's "New code after 4k / 30k / 90k of source files" and "Prompt reading at ..." rows: CTX 4000 / 30000 /
90000, seeds 1 and 2, temperature 1, the mean of the two.
"""
import json, random, sys, urllib.request
from pathlib import Path

port, target, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
temp = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
maxtok = int(sys.argv[5]) if len(sys.argv) > 5 else 500

root = Path(__file__).resolve().parent.parent
files = sorted(p for d in ("src", "tools", "tests", "server") for p in (root / d).rglob("*")
               if p.suffix in (".cpp", ".h", ".py") and p.is_file())
random.Random(seed).shuffle(files)
def ntok(text):  # the server's tokenizer
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", json.dumps({"prompt": text}).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["count"]

ctx = ""
if target > 0:
    for p in files:  # whole files until past the target, then cut to it (bisection on characters)
        ctx += f"// ===== {p.relative_to(root)} =====\n" + p.read_text(errors="replace") + "\n"
        if len(ctx) > 2 * target and ntok(ctx) >= target:
            break
    lo, hi = 0, len(ctx)
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if ntok(ctx[:mid]) <= target: lo = mid
        else: hi = mid
    ctx = ctx[:lo]
ask = ("\n\nUsing the code above as context where it helps, write a C++17 function that merges k sorted vectors of "
       "integers into one sorted vector in O(n log k), with a short doc comment and three unit tests using assert. "
       "Code only.")
body = {"messages": [{"role": "user", "content": ctx + ask}], "temperature": temp, "max_tokens": maxtok,
        "seed": seed, "chat_template_kwargs": {"reasoning_effort": "none"}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
t = r.get("timings", {})
pp = t.get("prompt_processed", t.get("prompt_tokens", 0))
ps = t.get("prompt_s", 0.0)
print(f"ctx {target:6d} seed {seed}: prompt {t.get('prompt_tokens')} ({pp} processed) in {ps:.2f} s = "
      f"{pp / ps if ps else 0:7.1f} tok/s | gen {r['usage']['completion_tokens']} tokens at {t.get('gen_tok_s')} tok/s",
      flush=True)
