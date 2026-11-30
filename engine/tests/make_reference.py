"""Генерация эталонных логитов для engine/tests/test_parity.

Реализует ровно ту же арифметику, что C-движок:
- Q4_0 веса, Q8_0 активации, целочисленный dot по блокам 32;
- low nibbles -> q[0..15], high nibbles -> q[16..31];
- RMSNorm, interleaved RoPE, GQA, SwiGLU — в float32;
- tied Q8_0 эмбеддинг на выходе.

Формат ref-файла (little-endian):
  8   bytes  b"NKIREF1\\0"
  u32 version=1
  u32 prompt_len
  u32 n_tokens
  u32 vocab
  u32 d_model
  u32 n_layers
  prompt_len bytes (UTF-8)
  n_tokens * u32
  vocab * f32

Пример:
    python engine/tests/make_reference.py \
        --bin export/out/noki-26m.bin \
        --out engine/tests/ref.bin
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export.bin_format import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    dequantize,
    read_container,
    read_tensor_raw,
    tokenizer_encode,
)

DEFAULT_PROMPT = "Привет, Ноки! Ты правда заперт в кнопочной Nokia? >_<"


def load_q4(entry, raw):
    rows, ne0 = entry["dims"][1], entry["dims"][0]
    nb = ne0 // 32
    dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    arr = np.frombuffer(raw, dtype=dt).reshape(rows, nb)
    d = arr["d"].astype(np.float32)
    qs = arr["qs"]
    q = np.empty((rows, nb, 32), dtype=np.int8)
    q[:, :, :16] = (qs & 0x0F).astype(np.int16) - 8
    q[:, :, 16:] = (qs >> 4).astype(np.int16) - 8
    return {"q": q, "d": d, "ne0": ne0, "rows": rows}


def load_q8(entry, raw):
    rows, ne0 = entry["dims"][1], entry["dims"][0]
    nb = ne0 // 32
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    arr = np.frombuffer(raw, dtype=dt).reshape(rows, nb)
    d = arr["d"].astype(np.float32)
    q = arr["qs"].copy()
    return {"q": q, "d": d, "ne0": ne0, "rows": rows}


def load_tensors(path):
    header, entries, tokenizer = read_container(path)
    tensors = {}
    for entry in entries:
        raw = read_tensor_raw(path, entry)
        name = entry["name"]
        if entry["dtype"] == DTYPE_Q4_0:
            tensors[name] = load_q4(entry, raw)
        elif entry["dtype"] == DTYPE_Q8_0:
            tensors[name] = load_q8(entry, raw)
        elif entry["dtype"] == DTYPE_F32:
            tensors[name] = {
                "f32": dequantize(raw, DTYPE_F32, entry["dims"]).astype(np.float32),
                "ne0": entry["dims"][0],
                "rows": entry["dims"][1] if len(entry["dims"]) == 2 else 1,
            }
        else:
            raise ValueError(f"Неподдерживаемый dtype: {entry['dtype']}")
    return header, tokenizer, tensors


def quant_act_q8(x):
    x = np.asarray(x, dtype=np.float32)
    nb = x.size // 32
    blocks = x.reshape(nb, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scale = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    inv = np.float32(1.0) / scale
    q = np.rint(blocks * inv[:, None]).clip(-127.0, 127.0).astype(np.int8)
    stored = np.where(amax > 0.0, scale, np.float32(0.0)).astype(np.float32)
    return q, stored


def matmul_q4(t, x):
    qx, sx = quant_act_q8(x)
    dot = np.einsum("onk,nk->on", t["q"], qx, dtype=np.int32, optimize=True)
    out = np.zeros(t["rows"], dtype=np.float32)
    nb = dot.shape[1]
    for b in range(nb):
        contrib = dot[:, b].astype(np.float32) * t["d"][:, b]
        out += contrib * sx[b]
    return out.astype(np.float32)


def matmul_q8(t, x):
    qx, sx = quant_act_q8(x)
    dot = np.einsum("onk,nk->on", t["q"], qx, dtype=np.int32, optimize=True)
    out = np.zeros(t["rows"], dtype=np.float32)
    nb = dot.shape[1]
    for b in range(nb):
        contrib = dot[:, b].astype(np.float32) * t["d"][:, b]
        out += contrib * sx[b]
    return out.astype(np.float32)


def embedding_row(t, token):
    q = t["q"][token].astype(np.float32)
    d = t["d"][token]
    return (q * d[:, None]).reshape(-1).astype(np.float32)


def rmsnorm(x, weight, eps):
    x = np.asarray(x, dtype=np.float32)
    acc = np.float32(0.0)
    for v in x:
        acc += v * v
    var = acc / np.float32(x.size)
    scale = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return (x * scale * weight).astype(np.float32)


def rope_tables(max_seq, head_dim, theta):
    half = head_dim // 2
    idx = np.arange(0, head_dim, 2, dtype=np.float32)
    freqs = np.power(np.float32(theta), -idx / np.float32(head_dim)).astype(np.float32)
    pos = np.arange(max_seq, dtype=np.float32)
    angles = (pos[:, None] * freqs[None, :]).astype(np.float32)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(vec, n_heads, head_dim, pos, cos, sin):
    half = head_dim // 2
    for h in range(n_heads):
        off = h * head_dim
        v = vec[off : off + head_dim].copy().reshape(half, 2)
        a = v[:, 0].copy()
        b = v[:, 1].copy()
        c = cos[pos]
        s = sin[pos]
        v[:, 0] = a * c - b * s
        v[:, 1] = a * s + b * c
        vec[off : off + head_dim] = v.reshape(-1)


def forward(header, tensors, ids):
    d = int(header["d_model"])
    nl = int(header["n_layers"])
    nh = int(header["n_heads"])
    nkv = int(header["n_kv_heads"])
    hd = int(header["head_dim"])
    ffn = int(header["ffn_hidden"])
    vocab = int(header["vocab_size"])
    kv_dim = nkv * hd
    rep = nh // nkv
    max_seq = int(header["max_seq_len"])
    eps = float(header["rms_eps"])
    theta = float(header["rope_theta"])
    cos, sin = rope_tables(max_seq, hd, theta)
    scale_att = np.float32(1.0 / np.sqrt(np.float32(hd)))
    k_layers = [[] for _ in range(nl)]
    v_layers = [[] for _ in range(nl)]
    logits = None

    for pos, token in enumerate(ids):
        x = embedding_row(tensors["token_embd.weight"], token)
        for l in range(nl):
            p = f"blk.{l}."
            xb = rmsnorm(x, tensors[p + "attn_norm.weight"]["f32"], eps)
            q = matmul_q4(tensors[p + "wq.weight"], xb)
            k = matmul_q4(tensors[p + "wk.weight"], xb)
            v = matmul_q4(tensors[p + "wv.weight"], xb)
            apply_rope(q, nh, hd, pos, cos, sin)
            apply_rope(k, nkv, hd, pos, cos, sin)
            k_layers[l].append(k.astype(np.float32).copy())
            v_layers[l].append(v.astype(np.float32).copy())
            K = np.stack(k_layers[l], axis=0)
            V = np.stack(v_layers[l], axis=0)
            att = np.zeros(d, dtype=np.float32)
            for h in range(nh):
                kh = h // rep
                qh = q[h * hd : (h + 1) * hd]
                scores = (K[:, kh * hd : (kh + 1) * hd] @ qh).astype(np.float32) * scale_att
                scores -= np.max(scores)
                w = np.exp(scores).astype(np.float32)
                w /= np.sum(w, dtype=np.float32)
                att[h * hd : (h + 1) * hd] = (
                    w @ V[:, kh * hd : (kh + 1) * hd]
                ).astype(np.float32)
            x = (x + matmul_q4(tensors[p + "wo.weight"], att)).astype(np.float32)
            xb = rmsnorm(x, tensors[p + "ffn_norm.weight"]["f32"], eps)
            h1 = matmul_q4(tensors[p + "w1.weight"], xb)
            h3 = matmul_q4(tensors[p + "w3.weight"], xb)
            silu = (h1 / (np.float32(1.0) + np.exp(-h1))).astype(np.float32)
            h = (silu * h3).astype(np.float32)
            x = (x + matmul_q4(tensors[p + "w2.weight"], h)).astype(np.float32)
        xb = rmsnorm(x, tensors["final_norm.weight"]["f32"], eps)
        logits = matmul_q8(tensors["token_embd.weight"], xb).astype(np.float32)
    if logits is None:
        raise ValueError("Пустой prompt")
    return logits


def main():
    parser = argparse.ArgumentParser(description="Reference logits для parity-теста")
    parser.add_argument("--bin", type=Path, default=ROOT / "export" / "out" / "noki-26m.bin")
    parser.add_argument("--out", type=Path, default=ROOT / "engine" / "tests" / "ref.bin")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    args = parser.parse_args()

    header, tokenizer, tensors = load_tensors(args.bin)
    prompt_bytes = args.prompt.encode("utf-8")
    text_ids = tokenizer_encode(tokenizer, args.prompt)
    ids = [0, 2] + text_ids + [1, 3]
    if len(ids) > int(header["max_seq_len"]):
        raise SystemExit("Prompt длиннее контекста")
    print(f"prompt tokens: {len(text_ids)}, full ids: {len(ids)}")
    print("ids:", ids)

    logits = forward(header, tensors, ids)
    if logits.shape[0] != int(header["vocab_size"]):
        raise SystemExit("Неверная размерность логитов")
    if not np.all(np.isfinite(logits)):
        raise SystemExit("Логиты содержат NaN/Inf")
    top = np.argsort(-logits)[:10].tolist()
    print("top10:", [(int(i), float(logits[i])) for i in top])
    print(f"logits range: [{float(logits.min()):.4f}, {float(logits.max()):.4f}]")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"NKIREF1\x00")
        f.write(
            struct.pack(
                "<6I",
                1,
                len(prompt_bytes),
                len(ids),
                int(header["vocab_size"]),
                int(header["d_model"]),
                int(header["n_layers"]),
            )
        )
        f.write(prompt_bytes)
        f.write(struct.pack(f"<{len(ids)}I", *ids))
        f.write(logits.astype("<f4").tobytes())
    print(f"written: {args.out} ({args.out.stat().st_size} B)")


if __name__ == "__main__":
    main()
