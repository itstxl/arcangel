#!/usr/bin/env python3
"""Generate HumanEval+ answers from a running ArcAngel server, for EvalPlus to score.

usage: humaneval_server.py OUT.jsonl [--url http://127.0.0.1:8082] [--effort low] [--max-tokens 2048]

Sends each of the 164 tasks as one chat request (greedy), with the EvalPlus chat instruction, and appends
{"task_id", "solution", ...} lines to OUT.jsonl. Rerunning skips tasks already in the file. Score with EvalPlus
(in an environment with `pip install evalplus`):

    evalplus.sanitize --samples OUT.jsonl
    evalplus.evaluate humaneval --samples OUT-sanitized.jsonl

Needs evalplus too (for the task list).
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from evalplus.data import get_human_eval_plus

INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    # Nano's GGUF templates (Q4, hybrid) treat "none" as "low"; low is comparable across every recipe.
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()
    done = set()
    if args.out.exists():
        done = {json.loads(line)["task_id"] for line in args.out.read_text().splitlines() if line.strip()}
    problems = get_human_eval_plus()
    tokens = seconds = 0.0
    for task_id, problem in problems.items():
        if task_id in done:
            continue
        body = {"messages": [{"role": "user", "content": f"{INSTRUCTION}\n```python\n{problem['prompt'].strip()}\n```"}],
                "temperature": 0, "max_tokens": args.max_tokens, "reasoning_effort": args.effort, "stream": False}
        req = urllib.request.Request(args.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                reply = json.load(r)
        except urllib.error.HTTPError as e:
            print(f"{task_id}: HTTP {e.code}: {e.read()[:500]!r}", flush=True)
            raise
        dt = time.time() - t0
        choice = reply["choices"][0]
        n = reply.get("usage", {}).get("completion_tokens", 0)
        tokens += n
        seconds += dt
        with args.out.open("a") as f:
            f.write(json.dumps({"task_id": task_id, "solution": choice["message"].get("content") or "",
                                "finish_reason": choice.get("finish_reason"), "completion_tokens": n,
                                "seconds": round(dt, 2)}) + "\n")
        print(f"{task_id}: {n} tokens in {dt:.1f} s, {choice.get('finish_reason')}"
              f" (running {tokens / max(seconds, 1e-9):.1f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
