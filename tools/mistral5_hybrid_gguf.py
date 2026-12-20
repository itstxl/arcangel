#!/usr/bin/env python3
"""Build a single-file Nano hybrid GGUF from the Q4 and IQ2_XXS GGUFs.

usage: mistral5_hybrid_gguf.py Q4_SHARD_1.gguf IQ2_XXS.gguf PROFILE.routes OUT.gguf [--hot 179]

Each MoE layer keeps its `--hot` most routed experts (by the routing profile) from the Q4 file and the rest from
the IQ2_XXS file. The quantized bytes are copied unchanged. Every other tensor comes from the Q4 file.

A GGUF tensor has a single type, so each layer's experts are renumbered: the hot ones become experts 0..hot-1, in
`ffn_{up,down}_exps.weight`, and the cold ones follow in `ffn_{up,down}_exps_cold.weight`. The router rows
(`ffn_gate_inp`) and router bias (`exp_probs_b`) are permuted to match, so routing selects the same experts with
the same weights. The file records:

  arcangel.hybrid.hot_experts         the hot count
  arcangel.hybrid.expert_ids.<layer>  the original expert id at each new position
  arcangel.routes.<layer>             the routing profile in the new numbering (the engine's default profile)

Only ArcAngel reads this layout. Needs gguf-py (llama.cpp's gguf-py directory on PYTHONPATH, or `pip install gguf`).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import gguf

EXPERT_TENSORS = ("ffn_up_exps.weight", "ffn_down_exps.weight")
PERMUTED = ("ffn_gate_inp.weight", "exp_probs_b.bias")


def shards(first: Path) -> list[Path]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", str(first))
    if not m:
        return [first]
    return [Path(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)]


def load_profile(path: Path) -> dict[int, list[int]]:
    words = path.read_text().split()
    if words[0] != "nemochonk-routing-v1":
        raise SystemExit(f"{path}: not a nemochonk routing profile")
    return {"layers": int(words[1]), "experts": int(words[2]), "counts": [int(w) for w in words[3:]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("q4", type=Path, help="first shard of the Q4 GGUF (hot experts, all other tensors)")
    ap.add_argument("cold", type=Path, help="IQ2_XXS GGUF (cold experts)")
    ap.add_argument("profile", type=Path, help="routing profile, e.g. profiles/nano-q4.routes")
    ap.add_argument("out", type=Path)
    ap.add_argument("--hot", type=int, default=179)
    ap.add_argument("--name", default="NemoChonk-Nano-95B-A7B-Preview ArcAngel Hybrid 179")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")

    readers = [gguf.GGUFReader(p) for p in shards(args.q4)]
    cold = gguf.GGUFReader(args.cold)
    tensors = {t.name: t for r in readers for t in r.tensors}
    cold_tensors = {t.name: t for t in cold.tensors}
    meta = readers[0].fields
    arch = bytes(meta["general.architecture"].parts[-1]).decode()
    n_experts = int(meta[f"{arch}.expert_count"].contents())
    n_layers = int(meta[f"{arch}.block_count"].contents())
    hot = args.hot
    if not 0 < hot < n_experts:
        raise SystemExit(f"--hot must be between 1 and {n_experts - 1}")

    # The profile lists 512 counts for each layer that has routed experts, in layer order.
    prof = load_profile(args.profile)
    if prof["experts"] != n_experts or prof["layers"] < n_layers:
        raise SystemExit(f"{args.profile} does not match the model")
    moe = [il for il in range(n_layers) if f"blk.{il}.ffn_up_exps.weight" in tensors]
    counts = prof["counts"]
    if len(counts) < len(moe) * n_experts:
        raise SystemExit(f"{args.profile} is truncated")
    order = {}
    for k, il in enumerate(moe):
        c = counts[k * n_experts:(k + 1) * n_experts]
        # The engine's ranking: most routed first, ties by expert id.
        order[il] = sorted(range(n_experts), key=lambda e: (-c[e], e))
        for name in EXPERT_TENSORS:
            src, cs = tensors[f"blk.{il}.{name}"], cold_tensors.get(f"blk.{il}.{name}")
            if cs is None or list(cs.shape) != list(src.shape):
                raise SystemExit(f"blk.{il}.{name}: the IQ2_XXS file does not match the Q4 file")

    writer = gguf.GGUFWriter(args.out, arch)
    for field in meta.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF.") or field.name.startswith("split."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = args.name if field.name == "general.name" else field.contents()
        writer.add_key_value(field.name, value, val_type, sub_type=sub_type)
    writer.add_key_value("arcangel.hybrid.hot_experts", hot, gguf.GGUFValueType.UINT32)
    for k, il in enumerate(moe):
        c = counts[k * n_experts:(k + 1) * n_experts]
        writer.add_key_value(f"arcangel.hybrid.expert_ids.{il}", order[il], gguf.GGUFValueType.ARRAY,
                             sub_type=gguf.GGUFValueType.UINT32)
        writer.add_key_value(f"arcangel.routes.{il}", [c[e] for e in order[il]], gguf.GGUFValueType.ARRAY,
                             sub_type=gguf.GGUFValueType.UINT32)

    # (output name, source tensor, expert ids to copy in order, or None for the whole tensor)
    plan = []
    for t in (t for r in readers for t in r.tensors):
        m = re.match(r"blk\.(\d+)\.(.+)$", t.name)
        il, base = (int(m.group(1)), m.group(2)) if m else (-1, t.name)
        if il in order and base in EXPERT_TENSORS:
            plan.append((t.name, t, order[il][:hot]))
            plan.append((t.name.replace("_exps.weight", "_exps_cold.weight"), cold_tensors[t.name], order[il][hot:]))
        elif il in order and base in PERMUTED:
            plan.append((t.name, t, order[il]))
        else:
            plan.append((t.name, t, None))
    def resized(t, ids):
        # numpy order: the outermost axis that is not 1 counts experts (router rows, the bias's only axis).
        shape = list(t.data.shape)
        if ids is not None:
            axis = next(i for i, n in enumerate(shape) if n != 1)
            if shape[axis] != n_experts:
                raise SystemExit(f"{t.name}: no expert axis in {shape}")
            shape[axis] = len(ids)
        return shape

    for name, t, ids in plan:
        shape = resized(t, ids)
        nbytes = t.data.nbytes // n_experts * len(ids) if ids is not None else t.data.nbytes
        writer.add_tensor_info(name, shape, t.data.dtype, nbytes, t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    out = writer.fout[0]
    total = sum(t.data.nbytes // n_experts * len(ids) if ids is not None else t.data.nbytes for _, t, ids in plan)
    done = 0
    for name, t, ids in plan:
        info = writer.tensors[0].pop(name)
        writer.write_padding(out, out.tell())
        if ids is None:
            t.data.tofile(out)
            n = t.data.nbytes
        else:
            # Slices along the outermost axis (experts, or router rows): one expert's bytes at a time.
            n = 0
            rows = t.data.reshape(n_experts, -1)
            for e in ids:
                row = np.ascontiguousarray(rows[e])
                row.tofile(out)
                n += row.nbytes
        assert n == info.nbytes, name
        writer.write_padding(out, n)
        done += n
        print(f"\r{done / 2**30:6.1f} / {total / 2**30:.1f} GiB", end="", file=sys.stderr, flush=True)
    writer.close()
    print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
