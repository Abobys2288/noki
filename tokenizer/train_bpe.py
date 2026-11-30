"""Обучение byte-level BPE ровно на 4096 токенов и экспорт в bpe.model.json.

Схема ID:
  0..3   спецтокены
  4..259 одиночные байты 0x00..0xFF
  260+   merge-токены в порядке обучения

Обучение делает Rust-тренер tokenizers, но итоговый JSON хранит сырые байты
(hex), а не GPT-2 unicode-символы. Совместимость проверяется эталонным
Python-энкодером и сравнением с исходным HF-токенизатором.

Пример:
    python tokenizer/train_bpe.py \
        --input data/out/dialogs_clean.jsonl \
        --output-dir tokenizer/out
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokenizer.byte_bpe import (
    BYTE_TO_CHAR,
    CHAR_TO_BYTE,
    DEFAULT_VOCAB_SIZE,
    FIRST_MERGE_ID,
    SPECIAL_TOKENS,
    ByteBPE,
    build_model_dict,
)


def read_texts(path, max_texts=0):
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for turn in obj["turns"]:
                user = turn["user"].strip()
                bot = turn["bot"].strip()
                if user:
                    texts.append(user)
                if bot:
                    texts.append(bot)
                if max_texts and len(texts) >= max_texts:
                    return texts
    return texts


def hf_token_to_bytes(token, specials):
    if token in specials:
        return token.encode("utf-8")
    out = bytearray()
    for ch in token:
        try:
            out.append(CHAR_TO_BYTE[ch])
        except KeyError as exc:
            raise ValueError(f"HF-токен содержит символ вне byte-level алфавита: {token!r}") from exc
    return bytes(out)


def convert_hf_to_raw(hf_json, vocab_size):
    model = hf_json["model"]
    hf_vocab = model["vocab"]
    hf_merges = model["merges"]
    if len(hf_vocab) != vocab_size:
        raise SystemExit(
            f"HF-токенизатор получил {len(hf_vocab)} токенов вместо {vocab_size}. "
            "Добавьте данных или уменьшите min_frequency."
        )
    specials = set(SPECIAL_TOKENS)
    for name in SPECIAL_TOKENS:
        if name not in hf_vocab:
            raise SystemExit(f"В HF-словаре нет спецтокена {name}")

    # Проверяем, что все 256 байтовых токенов присутствуют.
    for ch in BYTE_TO_CHAR.values():
        if ch not in hf_vocab:
            raise SystemExit("HF-словарь не содержит полный byte-level алфавит")

    raw_to_id = {bytes([b]): 4 + b for b in range(256)}
    token_hex = [None] * vocab_size
    token_hex[0] = SPECIAL_TOKENS[0].encode("utf-8").hex()
    token_hex[1] = SPECIAL_TOKENS[1].encode("utf-8").hex()
    token_hex[2] = SPECIAL_TOKENS[2].encode("utf-8").hex()
    token_hex[3] = SPECIAL_TOKENS[3].encode("utf-8").hex()
    for b in range(256):
        token_hex[4 + b] = bytes([b]).hex()

    merges = []
    next_id = FIRST_MERGE_ID
    if hf_merges and isinstance(hf_merges[0], str):
        parsed_merges = []
        for item in hf_merges:
            parts = item.split(" ")
            if len(parts) != 2:
                raise SystemExit(f"Непонятный merge: {item!r}")
            parsed_merges.append(parts)
    else:
        parsed_merges = hf_merges

    for rank, pair in enumerate(parsed_merges):
        left_str, right_str = pair[0], pair[1]
        left_bytes = hf_token_to_bytes(left_str, specials)
        right_bytes = hf_token_to_bytes(right_str, specials)
        if left_bytes not in raw_to_id:
            raise SystemExit(f"Merge {rank}: левая часть отсутствует в словаре: {left_bytes!r}")
        if right_bytes not in raw_to_id:
            raise SystemExit(f"Merge {rank}: правая часть отсутствует в словаре: {right_bytes!r}")
        left_id = raw_to_id[left_bytes]
        right_id = raw_to_id[right_bytes]
        merged = left_bytes + right_bytes
        if merged in raw_to_id:
            raise SystemExit(
                f"Коллизия: одинаковые байты у разных токенов на merge {rank}: {merged!r}"
            )
        raw_to_id[merged] = next_id
        token_hex[next_id] = merged.hex()
        merges.append([left_id, right_id])
        next_id += 1

    if next_id != vocab_size:
        raise SystemExit(
            f"Получено {next_id - FIRST_MERGE_ID} merge вместо {vocab_size - FIRST_MERGE_ID}"
        )
    if any(h is None for h in token_hex):
        raise SystemExit("Не все token_hex заполнены")
    return token_hex, merges


def verify_against_hf(tokenizer, hf_tokenizer, texts, sample_size=200):
    specials = set(SPECIAL_TOKENS)
    checked = 0
    for text in texts[:sample_size]:
        hf_bytes = b"".join(
            hf_token_to_bytes(tok, specials) for tok in hf_tokenizer.encode(text).tokens
        )
        ours = tokenizer.token_bytes_for
        our_bytes = b"".join(ours(i) for i in tokenizer.encode(text))
        if hf_bytes != our_bytes:
            raise SystemExit(f"Расхождение с HF на тексте: {text[:80]!r}")
        if tokenizer.decode(tokenizer.encode(text)) != text:
            raise SystemExit(f"Roundtrip не совпал: {text[:80]!r}")
        checked += 1
    return checked


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BPE 4096 для Ноки")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "out" / "dialogs_clean.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tokenizer" / "out")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--max-texts", type=int, default=0)
    parser.add_argument("--min-frequency", type=int, default=1)
    parser.add_argument("--check-samples", type=int, default=200)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Нет входного файла: {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    texts = read_texts(args.input, max_texts=args.max_texts)
    if len(texts) < 1000:
        raise SystemExit(
            f"Слишком мало текстов для BPE: {len(texts)}. Нужно хотя бы несколько тысяч реплик."
        )
    total_chars = sum(len(t) for t in texts)
    print(f"Текстов: {len(texts)}, символов: {total_chars}", flush=True)

    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    hf_tokenizer = Tokenizer(models.BPE())
    hf_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=args.min_frequency,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    hf_tokenizer.train_from_iterator(texts, trainer=trainer)
    actual_vocab = hf_tokenizer.get_vocab_size()
    print(f"HF vocab_size: {actual_vocab}", flush=True)
    if actual_vocab != args.vocab_size:
        raise SystemExit(
            f"Не удалось получить ровно {args.vocab_size} токенов (получено {actual_vocab}). "
            "Увеличьте корпус или уменьшите min_frequency."
        )

    hf_json = json.loads(hf_tokenizer.to_str())
    hf_path = args.output_dir / "hf_tokenizer.json"
    hf_path.write_text(json.dumps(hf_json, ensure_ascii=False), encoding="utf-8")

    token_hex, merges = convert_hf_to_raw(hf_json, args.vocab_size)
    model_dict = build_model_dict(token_hex, merges)
    bpe_path = args.output_dir / "bpe.model.json"
    bpe_path.write_text(
        json.dumps(model_dict, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    tokenizer = ByteBPE(bpe_path, validate=True)
    checked = verify_against_hf(tokenizer, hf_tokenizer, texts, sample_size=args.check_samples)
    report = {
        "input": str(args.input),
        "texts": len(texts),
        "chars": total_chars,
        "vocab_size": tokenizer.vocab_size,
        "merges": len(tokenizer.merges),
        "special_ids": tokenizer.special_ids,
        "merged_token_avg_bytes": round(
            sum(len(b) for b in tokenizer.token_bytes[FIRST_MERGE_ID:])
            / max(1, len(tokenizer.merges)),
            2,
        ),
        "checked_against_hf": checked,
        "bpe_model": str(bpe_path),
        "hf_tokenizer": str(hf_path),
    }
    report_path = args.output_dir / "tokenizer_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
