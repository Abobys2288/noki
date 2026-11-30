"""Чтение бинарного формата SLM4 на Python (F32, F16, Q4_0, Q8_0, TQ2)."""

import struct
from pathlib import Path

import numpy as np

MAGIC = b"SLM4"
VERSION = 1
HEADER_SIZE = 128
ENTRY_SIZE = 64
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q4_0 = 2
DTYPE_Q8_0 = 3
DTYPE_TQ2 = 4
DTYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q8_0", 4: "TQ2"}

HEADER_STRUCT = struct.Struct("<4s11I2f4I3Q2I2Q8s")
ENTRY_STRUCT = struct.Struct("<32sBBH4IQI")
TOKENIZER_HEADER = struct.Struct("<4s7I")
TOKENIZER_MAGIC = b"TKN1"
TOKENIZER_VERSION = 1


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def read_header(f):
    raw = f.read(HEADER_SIZE)
    if len(raw) != HEADER_SIZE:
        raise ValueError("Файл короче заголовка")
    values = HEADER_STRUCT.unpack(raw)
    names = [
        "magic",
        "version",
        "flags",
        "model_type",
        "vocab_size",
        "d_model",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "head_dim",
        "ffn_hidden",
        "max_seq_len",
        "rope_theta",
        "rms_eps",
        "bos_id",
        "eos_id",
        "user_id",
        "bot_id",
        "tok_offset",
        "tok_size",
        "dir_offset",
        "tensor_count",
        "reserved0",
        "data_offset",
        "file_size",
        "reserved1",
    ]
    header = dict(zip(names, values))
    if header["magic"] != MAGIC:
        raise ValueError(f"Неверная сигнатура: {header['magic']!r}")
    if header["version"] != VERSION:
        raise ValueError(f"Неподдерживаемая версия: {header['version']}")
    return header


def read_directory(f, header):
    f.seek(header["dir_offset"])
    entries = []
    for _ in range(header["tensor_count"]):
        raw = f.read(ENTRY_SIZE)
        if len(raw) != ENTRY_SIZE:
            raise ValueError("Обрезан каталог тензоров")
        name, dtype, ndims, _pad, d0, d1, d2, d3, offset, nbytes = ENTRY_STRUCT.unpack(raw)
        name = name.split(b"\x00", 1)[0].decode("ascii")
        dims = [d0, d1, d2, d3][:ndims]
        entries.append(
            {
                "name": name,
                "dtype": dtype,
                "dtype_name": DTYPE_NAMES.get(dtype, f"UNKNOWN_{dtype}"),
                "ndims": ndims,
                "dims": dims,
                "offset": offset,
                "nbytes": nbytes,
            }
        )
    return entries


def expected_nbytes(dtype, dims):
    if len(dims) == 1:
        ne0, rows = dims[0], 1
    elif len(dims) == 2:
        ne0, rows = dims
    else:
        raise ValueError(f"Неподдерживаемое число измерений: {dims}")
    if dtype == DTYPE_F32:
        return ne0 * rows * 4
    if dtype == DTYPE_F16:
        return ne0 * rows * 2
    if dtype == DTYPE_Q4_0:
        if ne0 % 32:
            raise ValueError("Q4_0 ne0 не кратно 32")
        return rows * (ne0 // 32) * 18
    if dtype == DTYPE_Q8_0:
        if ne0 % 32:
            raise ValueError("Q8_0 ne0 не кратно 32")
        return rows * (ne0 // 32) * 34
    if dtype == DTYPE_TQ2:
        if ne0 % 32:
            raise ValueError("TQ2 ne0 не кратно 32")
        return rows * (ne0 // 32) * 10
    raise ValueError(f"Неизвестный dtype: {dtype}")


def read_tokenizer(f, header):
    f.seek(header["tok_offset"])
    raw = f.read(header["tok_size"])
    if len(raw) != header["tok_size"]:
        raise ValueError("Обрезан tokenizer blob")
    head = TOKENIZER_HEADER.unpack_from(raw, 0)
    magic, version, n_tokens, n_merges, offsets_bytes, strings_bytes, merges_bytes, flags = head
    if magic != TOKENIZER_MAGIC:
        raise ValueError(f"Неверная сигнатура токенизатора: {magic!r}")
    if version != TOKENIZER_VERSION:
        raise ValueError(f"Неверная версия токенизатора: {version}")
    if offsets_bytes != (n_tokens + 1) * 4:
        raise ValueError("offsets_bytes не совпадает с n_tokens")
    if merges_bytes != n_merges * 8:
        raise ValueError("merges_bytes не совпадает с n_merges")
    base = TOKENIZER_HEADER.size
    offsets = list(struct.unpack_from(f"<{n_tokens + 1}I", raw, base))
    strings_start = base + offsets_bytes
    strings_end = strings_start + strings_bytes
    merges_start = strings_end
    merges_end = merges_start + merges_bytes
    if merges_end > len(raw):
        raise ValueError("tokenizer blob обрезан")
    strings_blob = raw[strings_start:strings_end]
    if offsets[0] != 0 or offsets[-1] != strings_bytes:
        raise ValueError("Некорректные token_offsets")
    tokens = [strings_blob[offsets[i] : offsets[i + 1]] for i in range(n_tokens)]
    flat = struct.unpack_from(f"<{n_merges * 2}I", raw, merges_start)
    merges = [(flat[2 * i], flat[2 * i + 1]) for i in range(n_merges)]
    return {
        "n_tokens": n_tokens,
        "n_merges": n_merges,
        "flags": flags,
        "tokens": tokens,
        "merges": merges,
    }


def read_container(path):
    path = Path(path)
    with open(path, "rb") as f:
        header = read_header(f)
        entries = read_directory(f, header)
        tokenizer = read_tokenizer(f, header)
        for entry in entries:
            expected = expected_nbytes(entry["dtype"], entry["dims"])
            if expected != entry["nbytes"]:
                raise ValueError(
                    f"{entry['name']}: nbytes={entry['nbytes']}, ожидалось {expected}"
                )
            if entry["offset"] % 64 != 0:
                raise ValueError(f"{entry['name']}: offset не выровнен на 64")
            if entry["offset"] + entry["nbytes"] > header["file_size"]:
                raise ValueError(f"{entry['name']}: выход за пределы файла")
        if path.stat().st_size != header["file_size"]:
            raise ValueError("file_size не совпадает с размером файла")
    return header, entries, tokenizer


def read_tensor_raw(path, entry):
    with open(path, "rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["nbytes"])
    if len(raw) != entry["nbytes"]:
        raise ValueError(f"Обрезан тензор {entry['name']}")
    return raw


def dequantize(raw, dtype, dims):
    if len(dims) == 1:
        ne0, rows = dims[0], 1
        out_shape = (ne0,)
    elif len(dims) == 2:
        ne0, rows = dims
        out_shape = (rows, ne0)
    else:
        raise ValueError(f"Неподдерживаемое число измерений: {dims}")
    if dtype == DTYPE_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(out_shape).copy()
    if dtype == DTYPE_F16:
        return np.frombuffer(raw, dtype="<f2").reshape(out_shape).astype(np.float32)
    if dtype == DTYPE_Q4_0:
        blocks_per_row = ne0 // 32
        block_dtype = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
        arr = np.frombuffer(raw, dtype=block_dtype)
        if arr.size != rows * blocks_per_row:
            raise ValueError("Q4_0: неверное число блоков")
        arr = arr.reshape(rows, blocks_per_row)
        d = arr["d"].astype(np.float32)
        qs = arr["qs"]
        low = (qs & 0x0F).astype(np.int16) - 8
        high = (qs >> 4).astype(np.int16) - 8
        q = np.concatenate([low, high], axis=2)
        vals = q.astype(np.float32) * d[..., None]
        return vals.reshape(out_shape)
    if dtype == DTYPE_Q8_0:
        blocks_per_row = ne0 // 32
        block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        arr = np.frombuffer(raw, dtype=block_dtype)
        if arr.size != rows * blocks_per_row:
            raise ValueError("Q8_0: неверное число блоков")
        arr = arr.reshape(rows, blocks_per_row)
        d = arr["d"].astype(np.float32)
        q = arr["qs"].astype(np.float32)
        vals = q * d[..., None]
        return vals.reshape(out_shape)
    if dtype == DTYPE_TQ2:
        blocks_per_row = ne0 // 32
        block_dtype = np.dtype([("d", "<f2"), ("qs", "u1", (8,))])
        arr = np.frombuffer(raw, dtype=block_dtype)
        if arr.size != rows * blocks_per_row:
            raise ValueError("TQ2: неверное число блоков")
        arr = arr.reshape(rows, blocks_per_row)
        d = arr["d"].astype(np.float32)
        qs = arr["qs"]
        q0 = (qs & 3).astype(np.int16) - 1
        q1 = ((qs >> 2) & 3).astype(np.int16) - 1
        q2 = ((qs >> 4) & 3).astype(np.int16) - 1
        q3 = (qs >> 6).astype(np.int16) - 1
        q = np.concatenate([q0, q1, q2, q3], axis=2)
        vals = q.astype(np.float32) * d[..., None]
        return vals.reshape(out_shape)
    raise ValueError(f"Неизвестный dtype: {dtype}")


def load_all_tensors(path):
    header, entries, tokenizer = read_container(path)
    tensors = {}
    for entry in entries:
        raw = read_tensor_raw(path, entry)
        tensors[entry["name"]] = dequantize(raw, entry["dtype"], entry["dims"])
    return header, entries, tokenizer, tensors


def tokenizer_encode(tokenizer, text):
    tokens = tokenizer["tokens"]
    merges = tokenizer["merges"]
    base = 4
    if len(tokens) < 260:
        raise ValueError("Слишком маленький словарь")
    ids = [base + b for b in text.encode("utf-8")]
    merge_map = {}
    for rank, (left, right) in enumerate(merges):
        merge_map[(left, right)] = (rank, 260 + rank)
    while len(ids) >= 2:
        best_rank = 1 << 30
        best_pair = None
        best_id = -1
        for i in range(len(ids) - 1):
            found = merge_map.get((ids[i], ids[i + 1]))
            if found is not None and found[0] < best_rank:
                best_rank = found[0]
                best_pair = (ids[i], ids[i + 1])
                best_id = found[1]
        if best_pair is None:
            break
        left, right = best_pair
        out = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == left and ids[i + 1] == right:
                out.append(best_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def tokenizer_decode(tokenizer, ids, skip_special=True):
    tokens = tokenizer["tokens"]
    chunks = []
    for token_id in ids:
        if token_id < 0 or token_id >= len(tokens):
            raise ValueError(f"Некорректный token id: {token_id}")
        if token_id < 4 and skip_special:
            continue
        chunks.append(tokens[token_id])
    return b"".join(chunks).decode("utf-8", errors="replace")


def format_bytes(num):
    if num >= 1024 * 1024:
        return f"{num / (1024 * 1024):.2f} MiB"
    if num >= 1024:
        return f"{num / 1024:.1f} KiB"
    return f"{num} B"