# Nemotron-Labs Dory 2.0 4B

NVIDIA's [Nemotron-Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) is a small dense
text model (license: OpenMDW 1.1) whose middle layers run several times for each token. It lives entirely in VRAM, on one card.

```bash
./install.sh --model dory2              # 2 loops; --loops 1 to 4
```

The API model name is `dory-2.0-4b`.

## The model

A token passes 14 input layers, then the same 24 layers 1 to 4 times, then 14 output layers. The layers are Gated
DeltaProduct (a recurrent state of fixed size, 23 layers), attention without position encoding (6) and MLPs. Each pass
through the middle layers is told which loop it is and how many there are, so the loop count is a setting, not a property of
the file: more loops cost more time per token and give better answers.

| Loops | Layer visits a token | Recurrent state | K/V caches |
|---|---|---|---|
| 1 | 52 | 23 | 6 |
| 2 (default) | 76 | 34 | 9 |
| 4 | 124 | 56 | 15 |

## Settings

| Option | Variable | Meaning |
|---|---|---|
| `--loops N` | `ARCANGEL_DORY_LOOPS` | loops for requests that do not set their own, 1 to 4 (default 2) |
| `--max-loops N` | `ARCANGEL_DORY_MAX_LOOPS` | the most loops a request may ask for. It sizes the K/V cache; default: as many as fit, up to 4 |
| `--kv-bits 8\|16` | `ARCANGEL_KV_BITS` | K/V cache precision (default 8) |
| `--n-ctx N` | `ARCANGEL_CTX` | context length |
| | `ARCANGEL_DORY_KV` | `per_loop` (default): every loop has its own K/V cache. `last_loop`: the loops share one, which saves memory; see below |

`last_loop` is NVIDIA's memory-saving mode. Later loops overwrite the K/V rows of earlier ones, so what a token sees depends
on how the prompt was cut into chunks, and results change slightly with the chunk size. That is a property of the mode, not
of this engine.

A request sets its own loop count with `"loops": 4` (or in `chat_template_kwargs`), 1 to the limit; `timings.loops` in the
answer says what ran. A conversation read with one count cannot be continued with another: the prompt is read again. Each
count's copy is a conversation of its own in the RAM stash (which keeps the last three long ones), so going back to a recent
one reads nothing again.

Reasoning: `reasoning_effort` `none`, `off` or `minimal` turns thinking off; `low` and `medium` think with the model's
"efficient" hint; anything higher thinks without it. `chat_template_kwargs` takes the template's own `enable_thinking`,
`medium_effort` and `truncate_history_thinking`. Tool calls work through the usual `tools` field. Images are not supported.

## Files

- **NVFP4** (recommended, 3.55 GB): `tools/dory2_gguf.py` packs NVIDIA's NVFP4 checkpoint into one GGUF; `install.sh`
  does this. Its 4-bit weights are copied bit for bit. Its 8-bit floats (MXFP8) become Q8_0, a relative error of 0.6%.
- **BF16** (8.2 GB): NVIDIA's [GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) as published:
  `./install.sh --model /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`.

The embedding table (0.8 GB) stays in the mapped file: a token reads one row of it.

## Measured

Arc Pro B50 (16 GB, 224 GB/s), 2026-12-24, NVFP4, 8-bit K/V. Prompt of 2,000 tokens, then 100 tokens decoded one at a time:

| Loops | Prompt reading | Decoding | Perplexity NVFP4 | Perplexity BF16 |
|---|---|---|---|---|
| 1 | 1,871 tok/s | 55.1 tok/s | 8.08 | 8.15 |
| 2 (default) | 1,262 tok/s | 38.1 tok/s | 7.51 | 7.58 |
| 4 | 773 tok/s | 23.5 tok/s | 7.22 | 7.29 |

Perplexity (lower is better) is over 4,096 tokens of this repository's documents and source, 1,024 from each of four files:
enough to compare settings with each other, not a benchmark of the model. At 2 loops, 8-bit and 16-bit K/V give the same
result (7.509 and 7.511).

After a prompt of 32,000 tokens (892 tok/s) it decodes at 25.1 tok/s: attention reads the whole cache for every token. With
copy drafting a request to repeat a 1,100-token source file with one rename ran at 186 tok/s. BF16 at 2 loops: 16.1 tok/s.

Memory: 2.5 GiB of weights, and 8-bit K/V for the most loops a request may ask for: 32 KiB per token at 4 (4.0 GiB for
128k), 19 KiB with `--max-loops 2` (2.4 GiB). Without the option the limit drops by itself when the K/V would not fit.

Not measured yet: the B580 and other cards, prompts longer than 32,000 tokens.

## Checks

Against NVIDIA's llama.cpp branch (c7a2009) on the CPU, same GGUF, BF16: the residual after every layer visit at 1, 2 and
4 loops and in `last_loop` mode is within about 1% (relative), and the logits' KL divergence is at most 2e-4, also after a
prompt of 1,986 tokens. The NVFP4 file from `tools/dory2_gguf.py` gives llama.cpp and this engine the same next tokens (KL at
most 3e-4). Prompts in pieces of 200, 37, 7 and 1, partly kept drafts, snapshots and stashes agree with one plain run.

```bash
INK_REF_LOOPS=2 build/ref-dump MODEL.gguf ref/k2 "The capital of France is" 2 --only l_out,result_norm   # CPU, llama.cpp
ARCANGEL_DORY_LOOPS=2 build/test-dory2 ref MODEL.gguf ref/k2
build/test-dory2 self MODEL.gguf TOKENS.txt
build/test-dory2 loops MODEL.gguf TOKENS.txt   # switching loop counts against an engine opened for each
build/test-dory2 bench MODEL.gguf TOKENS.txt 2000 100
DORY2_GGUF=MODEL.gguf DORY2_HF=CHECKPOINT_DIR python -m pytest tests/test_dory2.py
```

## Not there yet

- Drafting with fewer loops and checking with more.
- Two cards.
