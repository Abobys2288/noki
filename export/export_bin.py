"""Экспорт PyTorch-чекпоинта в .bin формата SLM4 (Q4_0 или BitNet TQ2)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export.bin_format import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    DTYPE_TQ2,
    ENTRY_SIZE,
    ENTRY_STRUCT,
    HEADER_SIZE,
    HEADER_STRUCT,
    MAGIC,
    TOKENIZER_HEADER,
    TOKENIZER_MAGIC,
    TOKENIZER_VERSION,
    VERSION,
    align_up,
    format_bytes,
    read_container,
)
from tokenizer.byte_bpe import ByteBPE


def quantize_q4_0(weight):
    w = np.ascontiguousarray(weight, dtype=np.float32)
    out_dim, in_dim = w.shape
    if in_dim % 32 != 0:
        raise ValueError(f"Q4_0: in_dim={in_dim} не кратно 32")
    blocks_per_row = in_dim // 32
    x = w.reshape(out_dim, blocks_per_row, 32)
    amax = np.max(np.abs(x), axis=2)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
    q = np.rint(x / scale[..., None])
    q = np.clip(q, -8.0, 7.0).astype(np.int8)
    stored_scale = np.where(amax > 0, scale, 0.0).astype("<f2")
    scale_bytes = np.ascontiguousarray(stored_scale).view(np.uint8).reshape(out_dim, blocks_per_row, 2)
    nib = (q.astype(np.int16) + 8).astype(np.uint8)
    packed = nib[:, :, :16] | (nib[:, :, 16:] << 4)
    blocks = np.empty((out_dim, blocks_per_row, 18), dtype=np.uint8)
    blocks[:, :, 0:2] = scale_bytes
    blocks[:, :, 2:18] = packed
    return blocks.tobytes()


def quantize_q8_0(weight):
    w = np.ascontiguousarray(weight, dtype=np.float32)
    out_dim, in_dim = w.shape
    if in_dim % 32 != 0:
        raise ValueError(f"Q8_0: in_dim={in_dim} не кратно 32")
    blocks_per_row = in_dim // 32
    x = w.reshape(out_dim, blocks_per_row, 32)
    amax = np.max(np.abs(x), axis=2)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.rint(x / scale[..., None])
    q = np.clip(q, -127.0, 127.0).astype(np.int8)
    stored_scale = np.where(amax > 0, scale, 0.0).astype("<f2")
    scale_bytes = np.ascontiguousarray(stored_scale).view(np.uint8).reshape(out_dim, blocks_per_row, 2)
    q_bytes = np.ascontiguousarray(q).view(np.uint8)
    blocks = np.empty((out_dim, blocks_per_row, 34), dtype=np.uint8)
    blocks[:, :, 0:2] = scale_bytes
    blocks[:, :, 2:34] = q_bytes
    return blocks.tobytes()


def quantize_tq2(weight):
    w = np.ascontiguousarray(weight, dtype=np.float32)
    out_dim, in_dim = w.shape
    if in_dim % 32 != 0:
        raise ValueError(f"TQ2: in_dim={in_dim} не кратно 32")
    blocks_per_row = in_dim // 32
    x = w.reshape(out_dim, blocks_per_row, 32)
    scale = np.mean(np.abs(x), axis=2)
    safe_scale = np.where(scale > 1e-5, scale, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / safe_scale[..., None]), -1.0, 1.0).astype(np.int8)
    stored_scale = np.where(scale > 1e-5, scale, 0.0).astype("<f2")
    scale_bytes = np.ascontiguousarray(stored_scale).view(np.uint8).reshape(out_dim, blocks_per_row, 2)
    code = (q + 1).astype(np.uint8)
    packed = (
        code[:, :, 0:8]
        | (code[:, :, 8:16] << 2)
        | (code[:, :, 16:24] << 4)
        | (code[:, :, 24:32] << 6)
    )
    blocks = np.empty((out_dim, blocks_per_row, 10), dtype=np.uint8)
    blocks[:, :, 0:2] = scale_bytes
    blocks[:, :, 2:10] = packed
    return blocks.tobytes()


def encode_f32(tensor):
    return np.ascontiguousarray(tensor, dtype="<f4").tobytes()


def build_tokenizer_blob(tokenizer):
    tokens = tokenizer.token_bytes
    merges = tokenizer.merges
    n_tokens = len(tokens)
    n_merges = len(merges)
    if n_tokens != 4096:
        raise ValueError(f"Ожидается 4096 токенов, получено {n_tokens}")
    offsets = [0]
    total = 0
    for token in tokens:
        total += len(token)
        offsets.append(total)
    strings_blob = b"".join(tokens)
    offsets_bytes = (n_tokens + 1) * 4
    merges_bytes = n_merges * 8
    head = TOKENIZER_HEADER.pack(
        TOKENIZER_MAGIC,
        TOKENIZER_VERSION,
        n_tokens,
        n_merges,
        offsets_bytes,
        len(strings_blob),
        merges_bytes,
        1,
    )
    body = np.asarray(offsets, dtype="<u4").tobytes() + strings_blob
    merge_flat = []
    for left, right in merges:
        merge_flat.append(int(left))
        merge_flat.append(int(right))
    body += np.asarray(merge_flat, dtype="<u4").tobytes()
    return head + body


def tensor_plan(cfg):
    w_dtype = DTYPE_TQ2 if cfg.bitnet else DTYPE_Q4_0
    plan = [
        ("token_embd.weight", "tok_emb.weight", DTYPE_Q8_0),
    ]
    for i in range(cfg.n_layers):
        plan.append((f"blk.{i}.attn_norm.weight", f"blocks.{i}.attn_norm.weight", DTYPE_F32))
        if cfg.short_conv:
            plan.append((f"blk.{i}.attn_conv.weight", f"blocks.{i}.attn_conv.weight", DTYPE_F32))
        if cfg.qk_norm:
            plan.append((f"blk.{i}.q_norm.weight", f"blocks.{i}.attn.q_norm.weight", DTYPE_F32))
            plan.append((f"blk.{i}.k_norm.weight", f"blocks.{i}.attn.k_norm.weight", DTYPE_F32))
        if cfg.sub_ln:
            plan.append((f"blk.{i}.attn_sub_norm.weight", f"blocks.{i}.attn.sub_norm.weight", DTYPE_F32))
            plan.append((f"blk.{i}.ffn_sub_norm.weight", f"blocks.{i}.ffn.sub_norm.weight", DTYPE_F32))
        if cfg.v_resid:
            plan.append((f"blk.{i}.v_resid_lambda", f"blocks.{i}.attn.v_resid_lambda", DTYPE_F32))
        plan.extend(
            [
                (f"blk.{i}.wq.weight", f"blocks.{i}.attn.wq.weight", w_dtype),
                (f"blk.{i}.wk.weight", f"blocks.{i}.attn.wk.weight", w_dtype),
                (f"blk.{i}.wv.weight", f"blocks.{i}.attn.wv.weight", w_dtype),
                (f"blk.{i}.wo.weight", f"blocks.{i}.attn.wo.weight", w_dtype),
                (f"blk.{i}.ffn_norm.weight", f"blocks.{i}.ffn_norm.weight", DTYPE_F32),
                (f"blk.{i}.w1.weight", f"blocks.{i}.ffn.w1.weight", w_dtype),
                (f"blk.{i}.w3.weight", f"blocks.{i}.ffn.w3.weight", w_dtype),
                (f"blk.{i}.w2.weight", f"blocks.{i}.ffn.w2.weight", w_dtype),
            ]
        )
    plan.append(("final_norm.weight", "norm.weight", DTYPE_F32))
    return plan


def pack_tensor(name, tensor, dtype):
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = np.ascontiguousarray(arr[:, 0, :].T)
    if arr.ndim == 1:
        if dtype != DTYPE_F32:
            raise ValueError(f"{name}: 1D-тензор должен быть F32")
        data = encode_f32(arr)
        dims = [int(arr.shape[0])]
    elif arr.ndim == 2:
        if dtype == DTYPE_Q4_0:
            if arr.shape[1] % 32:
                raise ValueError(f"{name}: in_dim не кратно 32")
            data = quantize_q4_0(arr)
        elif dtype == DTYPE_Q8_0:
            if arr.shape[1] % 32:
                raise ValueError(f"{name}: in_dim не кратно 32")
            data = quantize_q8_0(arr)
        elif dtype == DTYPE_TQ2:
            if arr.shape[1] % 32:
                raise ValueError(f"{name}: in_dim не кратно 32")
            data = quantize_tq2(arr)
        elif dtype == DTYPE_F32:
            data = encode_f32(arr)
        else:
            raise ValueError(f"{name}: неподдерживаемый dtype {dtype}")
        dims = [int(arr.shape[1]), int(arr.shape[0])]
    else:
        raise ValueError(f"{name}: неожиданная размерность {arr.shape}")
    return dims, data


def parse_args():
    parser = argparse.ArgumentParser(description="Экспорт чекпоинта Ноки в SLM4 .bin")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "train" / "out" / "best.pt")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "out" / "bpe.model.json")
    parser.add_argument("--out", type=Path, default=ROOT / "export" / "out" / "noki-26m.bin")
    parser.add_argument("--manifest", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise SystemExit(f"Нет чекпоинта: {args.checkpoint}")
    tokenizer = ByteBPE(args.tokenizer, validate=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    from train.model import ModelConfig, LlamaModel

    cfg = ModelConfig.from_dict(checkpoint["config"]).validate()
    if cfg.vocab_size != tokenizer.vocab_size:
        raise SystemExit(
            f"vocab модели {cfg.vocab_size} != vocab токенизатора {tokenizer.vocab_size}"
        )
    model = LlamaModel(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    state = model.state_dict()
    plan = tensor_plan(cfg)
    if (
        not cfg.short_conv
        and not cfg.qk_norm
        and not cfg.sub_ln
        and not cfg.v_resid
        and not cfg.bitnet
        and cfg.n_layers == 12
        and len(plan) != 110
    ):
        raise SystemExit(f"Ожидалось 110 тензоров, получено {len(plan)}")

    packed = []
    total_params = 0
    for bin_name, torch_name, dtype in plan:
        if torch_name not in state:
            raise SystemExit(f"В чекпоинте нет тензора {torch_name}")
        tensor = state[torch_name]
        total_params += tensor.numel()
        dims, data = pack_tensor(bin_name, tensor, dtype)
        packed.append({"name": bin_name, "dtype": dtype, "dims": dims, "data": data})

    tok_blob = build_tokenizer_blob(tokenizer)
    n_tensors = len(packed)
    dir_offset = HEADER_SIZE
    tok_offset = dir_offset + n_tensors * ENTRY_SIZE
    data_offset = align_up(tok_offset + len(tok_blob), 4096)

    cursor = data_offset
    for item in packed:
        cursor = align_up(cursor, 64)
        item["offset"] = cursor
        cursor += len(item["data"])
    file_size = cursor

    flags = 0
    flags |= 1  # tied embeddings
    flags |= 2  # byte-level BPE
    if cfg.qk_norm:
        flags |= 4
    if cfg.short_conv:
        flags |= 8
    if cfg.sub_ln:
        flags |= 16
    if cfg.v_resid:
        flags |= 32

    header_args = (
        MAGIC,
        VERSION,
        flags,
        1,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.ffn_hidden,
        cfg.max_seq_len,
        float(cfg.rope_theta),
        float(cfg.rms_eps),
        cfg.bos_id,
        cfg.eos_id,
        cfg.user_id,
        cfg.bot_id,
        tok_offset,
        len(tok_blob),
        dir_offset,
        n_tensors,
        0,
        data_offset,
        file_size,
        b"\x00" * 8,
    )
    header = HEADER_STRUCT.pack(*header_args)
    assert len(header) == HEADER_SIZE

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        dir_bytes = bytearray()
        for item in packed:
            name_bytes = item["name"].encode("ascii")
            if len(name_bytes) >= 32:
                raise SystemExit(f"Слишком длинное имя тензора: {item['name']}")
            dims = item["dims"] + [0] * (4 - len(item["dims"]))
            dir_bytes += ENTRY_STRUCT.pack(
                name_bytes,
                item["dtype"],
                len(item["dims"]),
                0,
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                item["offset"],
                len(item["data"]),
            )
        if len(dir_bytes) != n_tensors * ENTRY_SIZE:
            raise SystemExit("Ошибка размера каталога")
        f.write(dir_bytes)
        if f.tell() != tok_offset:
            raise SystemExit("Смещение токенизатора не совпало")
        f.write(tok_blob)
        if f.tell() > data_offset:
            raise SystemExit("Token blob перекрывает данные")
        f.write(b"\x00" * (data_offset - f.tell()))
        for item in packed:
            if f.tell() > item["offset"]:
                raise SystemExit(f"Перекрытие тензора {item['name']}")
            f.write(b"\x00" * (item["offset"] - f.tell()))
            f.write(item["data"])
        if f.tell() != file_size:
            raise SystemExit("Итоговый размер не совпал с расчётом")
    tmp.replace(args.out)

    header_check, entries, tok_check = read_container(args.out)
    if header_check["tensor_count"] != n_tensors:
        raise SystemExit("Проверка контейнера не прошла")
    if tok_check["n_tokens"] != 4096:
        raise SystemExit("Проверка токенизатора не прошла")

    manifest = {
        "file": str(args.out),
        "file_size": args.out.stat().st_size,
        "file_size_human": format_bytes(args.out.stat().st_size),
        "params": total_params,
        "tensors": [
            {
                "name": item["name"],
                "dtype": item["dtype"],
                "dims": item["dims"],
                "offset": item["offset"],
                "nbytes": len(item["data"]),
            }
            for item in packed
        ],
        "config": checkpoint["config"],
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
    }
    manifest_path = args.manifest or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tq2_bytes = sum(len(item["data"]) for item in packed if item["dtype"] == DTYPE_TQ2)
    q4_bytes = sum(len(item["data"]) for item in packed if item["dtype"] == DTYPE_Q4_0)
    q8_bytes = sum(len(item["data"]) for item in packed if item["dtype"] == DTYPE_Q8_0)
    f32_bytes = sum(len(item["data"]) for item in packed if item["dtype"] == DTYPE_F32)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "file_size": args.out.stat().st_size,
                "file_size_human": format_bytes(args.out.stat().st_size),
                "tensors": n_tensors,
                "params": total_params,
                "tq2_bytes": tq2_bytes,
                "q4_bytes": q4_bytes,
                "q8_bytes": q8_bytes,
                "f32_bytes": f32_bytes,
                "data_offset": data_offset,
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()