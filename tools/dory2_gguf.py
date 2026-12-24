#!/usr/bin/env python3
"""Pack NVIDIA's Nemotron-Labs Dory 2.0 NVFP4 checkpoint into one GGUF for ArcAngel.

usage: dory2_gguf.py CHECKPOINT_DIR META.gguf OUT.gguf

CHECKPOINT_DIR  the folder of nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 (*.safetensors)
META.gguf       NVIDIA's own BF16 GGUF, for the model's settings, tokenizer and chat template. Only its header is
                read: the first 32 MB of the file are enough (curl -r 0-33554431).

The checkpoint holds three kinds of weights:
  NVFP4   4-bit floats, a scale per 16 weights and one for the matrix. Copied bit for bit into ggml's NVFP4 blocks;
          the matrix scale goes into NAME.scale, as llama.cpp stores it.
  MXFP8   8-bit floats with a power-of-two scale per 32 weights. Rewritten as Q8_0 (8-bit integers, a scale per 32).
  BF16    kept; vectors and convolutions become F32.

Needs numpy.
"""
import argparse
import json
import os
import re
import struct
from pathlib import Path

import numpy as np

F32, Q8_0, BF16, NVFP4 = 0, 8, 30, 40  # ggml type numbers
ALIGN = 32
FILE_TYPE_KEY = "general.file_type"
FILE_TYPE = 39  # llama.cpp's MOSTLY_NVFP4
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

GLOBAL = {
    "model.embed_tokens": "token_embd", "lm_head": "output", "model.norm_f": "output_norm",
    "model.loop_conditioner.mlp.0": "loop_cond_up", "model.loop_conditioner.mlp.2": "loop_cond_down",
    "model.loop_seam.entry_norm": "loop_entry_norm", "model.loop_seam.entry_gamma": "loop_entry_gamma",
    "model.loop_seam.entry_beta": "loop_entry_beta", "model.loop_seam.exit_gate": "loop_exit_gate",
    "model.loop_seam.input_mix": "loop_input_mix", "model.state_update.proj": "state_update",
}
BLOCK = {
    "norm": "attn_norm", "mixer.q_proj": "attn_q", "mixer.k_proj": "attn_k", "mixer.v_proj": "attn_v",
    "mixer.o_proj": "attn_output", "mixer.z_proj": "attn_gate", "mixer.a_proj": "ssm_alpha", "mixer.b_proj": "ssm_beta",
    "mixer.conv1d": "ssm_conv1d", "mixer.norm": "ssm_norm", "mixer.out_proj": "ssm_out", "mixer.up_proj": "ffn_up",
    "mixer.down_proj": "ffn_down", "loop_conditioning.gamma_head": "loop_gamma", "loop_conditioning.beta_head": "loop_beta",
    "loop_conditioning.gate_head": "loop_gate", "loop_conditioning.adapter_gate": "loop_adapter_gate",
    "loop_conditioning.up_proj": "loop_adapter_up", "loop_conditioning.down_proj": "loop_adapter_down",
}


def gguf_name(name):
    if name == "model.state_update.base_alpha_raw":
        return "state_alpha.weight"
    m = re.fullmatch(r"model\.layers\.(\d+)\.mixer\.(A_log|dt_bias)", name)
    if m:
        return f"blk.{m[1]}." + ("ssm_a" if m[2] == "A_log" else "ssm_dt.bias")
    stem, kind = name.rsplit(".", 1)
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", stem)
    if m and m[2] in BLOCK:
        return f"blk.{m[1]}.{BLOCK[m[2]]}.{kind}"
    if stem in GLOBAL:
        return f"{GLOBAL[stem]}.{kind}"
    raise SystemExit(f"unknown tensor {name}")


def read_meta(path):
    """The GGUF's metadata as [(key, raw bytes of the whole entry)]."""
    with open(path, "rb") as f:
        def take(n):
            b = f.read(n)
            if len(b) != n:
                raise SystemExit(f"{path}: the metadata is cut off; take a longer piece of the file")
            return b

        def skip(t):
            if t == 8:
                take(struct.unpack("<Q", take(8))[0])
            elif t == 9:
                at, n = struct.unpack("<IQ", take(12))
                if at in SIZES:
                    take(SIZES[at] * n)
                else:
                    for _ in range(n):
                        skip(at)
            else:
                take(SIZES[t])

        if take(4) != b"GGUF" or struct.unpack("<I", take(4))[0] != 3:
            raise SystemExit(f"{path}: not a GGUF v3 file")
        _, n_kv = struct.unpack("<QQ", take(16))
        out = []
        for _ in range(n_kv):
            start = f.tell()
            key = take(struct.unpack("<Q", take(8))[0]).decode()
            kind, = struct.unpack("<I", take(4))
            skip(kind)
            end = f.tell()
            f.seek(start)
            entry = take(end - start)
            if key == "general.architecture" and not entry.endswith(b"dory2"):
                raise SystemExit(f"{path}: not a Dory 2.0 GGUF")
            if key == "general.alignment":
                continue
            out.append((key, entry))
        return out


def open_checkpoint(folder):
    """name -> (dtype, shape, memory-mapped bytes)"""
    out = {}
    for path in sorted(folder.glob("*.safetensors")):
        with open(path, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            head = json.loads(f.read(n))
        data = np.memmap(path, np.uint8, "r", offset=8 + n)
        for name, t in head.items():
            if name != "__metadata__":
                a, b = t["data_offsets"]
                out[name] = (t["dtype"], t["shape"], data[a:b])
    if not out:
        raise SystemExit(f"{folder}: no *.safetensors")
    return out


def bf16(raw):
    return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)


def pack_nvfp4(weight, scale, rows, cols):
    """Values 2i and 2i+1 share a byte in the checkpoint; ggml puts values i and i+8 of each 16 together."""
    n = cols // 16
    w = weight.reshape(rows, n, 8)
    v = np.stack([w & 15, w >> 4], axis=-1).reshape(rows, n, 16)
    q = (v[..., :8] | (v[..., 8:] << 4)).reshape(rows, n // 4, 32)
    s = scale.reshape(rows, n // 4, 4)
    if (s & 0x80).any() or ((s & 0x7F) == 0x7F).any():
        raise SystemExit("negative or NaN NVFP4 scale")
    return np.concatenate([s, q], axis=-1).tobytes()


def e4m3_table():
    b = np.arange(256)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0 ** (e - 7.0))
    v[(b & 0x7F) == 0x7F] = np.nan
    return np.where(b & 0x80, -v, v).astype(np.float32)


E4M3 = e4m3_table()


def pack_q8(weight, scale, rows, cols):
    """MXFP8 -> Q8_0, a slice of rows at a time. Returns the bytes and the summed squares of (error, weights)."""
    out, err, total = [], 0.0, 0.0
    for r in range(0, rows, 4096):
        n = min(4096, rows - r)
        w = E4M3[weight[r * cols:(r + n) * cols]].reshape(-1, 32)
        w = np.ldexp(w, scale[r * cols // 32:(r + n) * cols // 32].astype(np.int32)[:, None] - 127)
        if not np.isfinite(w).all():
            raise SystemExit("NaN in an MXFP8 weight")
        d = (np.abs(w).max(axis=1) / 127).astype("<f2")
        f = d.astype(np.float32)
        q = np.clip(np.rint(w * np.divide(1, f, out=np.zeros_like(f), where=f > 0)[:, None]), -127, 127).astype(np.int8)
        err += float(((q * f[:, None] - w).astype(np.float64) ** 2).sum())
        total += float((w.astype(np.float64) ** 2).sum())
        out.append(np.concatenate([d[:, None].view(np.uint8), q.view(np.uint8)], axis=1).tobytes())
    return b"".join(out), err, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("meta", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    ck = open_checkpoint(args.checkpoint)
    kv = [e for k, e in read_meta(args.meta) if k != FILE_TYPE_KEY]
    kv.append(struct.pack("<Q", len(FILE_TYPE_KEY)) + FILE_TYPE_KEY.encode() + struct.pack("<II", 4, FILE_TYPE))

    # plan: (name, ne, type, bytes, producer)
    plan, used, counts, loss = [], set(), {}, [0.0, 0.0]
    for name, (dtype, shape, raw) in ck.items():
        if name.endswith(("weight_scale", "weight_scale_2")):
            continue
        used.add(name)
        new = gguf_name(name)
        if dtype == "BF16":
            ne = [n for n in reversed(shape) if n != 1] or [1]
            if len(ne) == 1 or new.endswith("ssm_conv1d.weight"):
                neg_exp = new.endswith("ssm_a")
                plan.append((new, ne, F32, 4 * int(np.prod(ne)),
                             lambda raw=raw, neg_exp=neg_exp: (-np.exp(bf16(raw)) if neg_exp else bf16(raw)).tobytes()))
            else:
                plan.append((new, ne, BF16, len(raw), raw.tobytes))
        elif dtype in ("U8", "F8_E4M3"):
            four = dtype == "U8"
            rows, cols = shape[0], shape[1] * (2 if four else 1)
            sd, ss, scale = ck[name + "_scale"]
            used.add(name + "_scale")
            if (sd, ss) != (("F8_E4M3", [rows, cols // 16]) if four else ("U8", [rows, cols // 32])) or cols % 64:
                raise SystemExit(f"{name}: unexpected scales {sd} {ss}")
            if four:
                plan.append((new, [cols, rows], NVFP4, rows * cols // 64 * 36,
                             lambda a=(raw, scale, rows, cols): pack_nvfp4(*a)))
                d2, _, s2 = ck[name + "_scale_2"]
                used.add(name + "_scale_2")
                if d2 != "F32" or len(s2) != 4:
                    raise SystemExit(f"{name}: unexpected matrix scale")
                plan.append((new.removesuffix("weight") + "scale", [1], F32, 4, s2.tobytes))
            else:
                def q8(a=(raw, scale, rows, cols)):
                    data, err, total = pack_q8(*a)
                    loss[0] += err
                    loss[1] += total
                    return data
                plan.append((new, [cols, rows], Q8_0, rows * cols // 32 * 34, q8))
        else:
            raise SystemExit(f"{name}: unsupported type {dtype}")
        counts[plan[-1][2] if dtype != "U8" else NVFP4] = counts.get(plan[-1][2] if dtype != "U8" else NVFP4, 0) + 1
    if used != set(ck):
        raise SystemExit(f"left over: {sorted(set(ck) - used)[:5]}")

    head = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(kv)) + b"".join(kv)
    offset = 0
    for name, ne, kind, size, _ in plan:
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        head += struct.pack("<IQ", kind, offset)
        offset += -(-size // ALIGN) * ALIGN
    tmp = args.out.with_name(args.out.name + ".part")
    with open(tmp, "wb") as f:
        f.write(head + bytes(-len(head) % ALIGN))
        for name, _, _, size, make in plan:
            data = make()
            if len(data) != size:
                raise SystemExit(f"{name}: {len(data)} bytes instead of {size}")
            f.write(data + bytes(-size % ALIGN))
    os.replace(tmp, args.out)
    names = {F32: "F32", Q8_0: "MXFP8 -> Q8_0", BF16: "BF16", NVFP4: "NVFP4"}
    print(f"{args.out}: {args.out.stat().st_size / 1e9:.2f} GB, " + ", ".join(f"{n} {names[t]}" for t, n in sorted(counts.items())))
    if loss[1]:
        print(f"MXFP8 -> Q8_0 relative error: {(loss[0] / loss[1]) ** 0.5:.2e}")


if __name__ == "__main__":
    main()
