"""Инспектор .bin SLM4: заголовок, каталог тензоров, токенизатор, размеры."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export.bin_format import (
    DTYPE_NAMES,
    format_bytes,
    load_all_tensors,
    read_container,
    read_tensor_raw,
    dequantize,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Инспектор .bin Ноки")
    parser.add_argument("--bin", type=Path, default=ROOT / "export" / "out" / "noki-26m.bin")
    parser.add_argument("--stats", action="store_true", help="Считать min/max/mean после деквантования")
    parser.add_argument("--json", action="store_true", help="Вывести JSON вместо таблицы")
    return parser.parse_args()


def main():
    args = parse_args()
    header, entries, tokenizer = read_container(args.bin)
    file_size = args.bin.stat().st_size
    dtype_bytes = {}
    for entry in entries:
        dtype_bytes[entry["dtype_name"]] = dtype_bytes.get(entry["dtype_name"], 0) + entry["nbytes"]

    report = {
        "file": str(args.bin),
        "file_size": file_size,
        "file_size_human": format_bytes(file_size),
        "header": {k: v for k, v in header.items() if k != "magic"},
        "tensors": entries,
        "dtype_bytes": dtype_bytes,
        "tokenizer": {
            "n_tokens": tokenizer["n_tokens"],
            "n_merges": tokenizer["n_merges"],
            "special_tokens": [
                tokenizer["tokens"][i].decode("utf-8", errors="replace") for i in range(4)
            ],
            "first_merge_pair": tokenizer["merges"][0] if tokenizer["merges"] else None,
        },
    }

    if args.stats:
        stats = []
        for entry in entries:
            raw = read_tensor_raw(args.bin, entry)
            vals = dequantize(raw, entry["dtype"], entry["dims"])
            stats.append(
                {
                    "name": entry["name"],
                    "dtype": entry["dtype_name"],
                    "shape": list(vals.shape),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "mean": float(np.mean(vals)),
                    "abs_mean": float(np.mean(np.abs(vals))),
                }
            )
        report["stats"] = stats

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print(f"Файл: {args.bin}")
    print(f"Размер: {file_size} B ({format_bytes(file_size)})")
    print("Заголовок:")
    for key in (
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
        "data_offset",
        "file_size",
    ):
        print(f"  {key:14s} {header[key]}")
    print(f"  specials       {report['tokenizer']['special_tokens']}")
    print(f"  n_merges       {tokenizer['n_merges']}")
    print(f"Байт по dtype: {dtype_bytes}")
    print(f"{'name':32s} {'dtype':5s} {'dims':16s} {'nbytes':>10s} {'offset':>12s}")
    for entry in entries:
        dims = "x".join(str(d) for d in entry["dims"])
        print(
            f"{entry['name']:32s} {entry['dtype_name']:5s} {dims:16s} "
            f"{entry['nbytes']:10d} {entry['offset']:12d}"
        )
    if args.stats:
        print("\nСтатистика после деквантования:")
        for item in report["stats"]:
            print(
                f"  {item['name']:32s} {item['dtype']:5s} "
                f"min={item['min']:.4f} max={item['max']:.4f} "
                f"mean={item['mean']:.4f} abs_mean={item['abs_mean']:.4f}"
            )


if __name__ == "__main__":
    main()
