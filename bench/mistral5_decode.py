"""Benchmark fresh code without prompt lookup, or compare plain and copy-assisted Nano generation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.inkling_server import Server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--lib", type=Path, default=ROOT / "build/libinkling.so")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--case", choices=["edit", "docs", "new", "fresh", "both"], default="both")
    parser.add_argument("--effort", default="none", choices=["none", "low", "high", "max"])
    parser.add_argument("--plain-only", action="store_true", help="disable prompt lookup for every request")
    parser.add_argument("--copy-first", action="store_true")
    parser.add_argument("--min-match", type=int, default=8, help="minimum prompt-copy match length")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=128, help="plain tokens generated first, so neither run starts cold")
    opts = parser.parse_args()
    args = SimpleNamespace(model=str(opts.model.resolve()), lib=opts.lib.resolve(), n_ctx=opts.context, kv_bits=16,
                           chunk=0, name="mistral-5-nano", assets=None, stash_ram_gb=None, spec_copy=False,
                           temperature=0, reasoning_effort=opts.effort, spec_min_match=opts.min_match)
    server = Server(args)
    source = (ROOT / "server/inkling_server.py").read_text().split("class PromptLookupDrafter:")[1].split("class OutputParser:")[0]
    prompts = {
        "edit": "Rename the class PromptLookupDrafter to CopyDrafter. Return only the complete Python code, "
                "preserving every other line and all formatting.\n\nclass PromptLookupDrafter:" + source,
        "docs": "Add a one-line docstring to every method of this Python class. Return only the complete class, "
                "otherwise unchanged.\n\nclass PromptLookupDrafter:" + source,
        "new": "Write a C function that parses a dotted IPv4 address string into a uint32_t, rejecting malformed "
               "input. Explain the edge cases briefly.",
    }
    if opts.case == "fresh":
        prompts = {
            "new": prompts["new"],
            "python": "Implement a bounded LRU cache in Python with expiration and a test using a fake clock.",
            "rust": "Write a Rust iterator that merges two sorted streams lazily and include unit tests.",
        }
    if opts.warmup:
        server.generate({"messages": [{"role": "user", "content": "Explain how a hash map handles collisions."}],
                         "max_tokens": opts.warmup, "temperature": 0}, lambda kind, text: None)
    total_tokens = 0
    total_seconds = 0.0
    for case, prompt in prompts.items():
        if opts.case not in ("both", "fresh", case):
            continue
        responses = []
        modes = (False,) if opts.plain_only or opts.case == "fresh" else (opts.copy_first, not opts.copy_first)
        for copy in modes:
            args.spec_copy = copy
            print(f"{case}  copy={copy}  effort={opts.effort}", flush=True)
            chunks = []
            result = server.generate({"messages": [{"role": "user", "content": prompt}],
                                      "max_tokens": opts.tokens, "temperature": opts.temperature, "seed": 1},
                                     lambda kind, text: chunks.append((kind, text)))
            print("content characters", sum(len(v) for k, v in chunks if k == "content" and isinstance(v, str)),
                  "reasoning characters", sum(len(v) for k, v in chunks if k == "reasoning" and isinstance(v, str)))
            responses.append((result["finish"], result["timing"]["completion_tokens"],
                              "".join(v if isinstance(v, str) else json.dumps(v, sort_keys=True) for _, v in chunks)))
            if len(modes) == 1:
                total_tokens += result["timing"]["completion_tokens"]
                total_seconds += result["timing"]["gen_s"]
                print("output sha256", hashlib.sha256(responses[-1][2].encode()).hexdigest())
        if len(responses) == 2:
            print(f"{case} same generated text and length: {responses[0] == responses[1]}", flush=True)
    if total_seconds:
        print(f"copy=False, {total_tokens} tokens in {total_seconds:.3f} s, {total_tokens / total_seconds:.2f} tok/s")


if __name__ == "__main__":
    main()
