"""Чтение/запись кастомного byte-level BPE и эталонный Python-энкодер.

Формат bpe.model.json полностью совместим с .bin-экспортёром:
- ID 0..3    — <|bos|>, <|eos|>, <|user|>, <|bot|>
- ID 4..259  — одиночные байты 0x00..0xFF (ID = 4 + byte)
- ID 260..   — merge-токены в порядке применения (ID = 260 + rank)
- token_hex[i] — сырые байты токена i (hex), без unicode-маппинга
- merges[i] = [left_id, right_id], результат имеет ID 260+i

Быстрый энкодер (Rust tokenizers) собирается из тех же данных и проверяется
на совпадение с эталонным Python-энкодером.
"""

import json
from pathlib import Path

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|user|>", "<|bot|>"]
SPECIAL_IDS = {name: idx for idx, name in enumerate(SPECIAL_TOKENS)}
BASE_OFFSET = 4
BASE_COUNT = 256
FIRST_MERGE_ID = BASE_OFFSET + BASE_COUNT  # 260
DEFAULT_VOCAB_SIZE = 4096


def bytes_to_unicode():
    """Обратное к GPT-2 byte-to-unicode отображение (байт -> символ)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_CHAR = bytes_to_unicode()
CHAR_TO_BYTE = {v: k for k, v in BYTE_TO_CHAR.items()}


def bytes_to_bytelevel(raw):
    return "".join(BYTE_TO_CHAR[b] for b in raw)


class ByteBPE:
    def __init__(self, path, validate=True):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("format") != "noki-byte-bpe" or data.get("version") != 1:
            raise ValueError(f"Неизвестный формат токенизатора: {self.path}")
        self.vocab_size = int(data["vocab_size"])
        self.specials = list(SPECIAL_TOKENS)
        self.special_ids = dict(SPECIAL_IDS)
        self.token_bytes = [bytes.fromhex(h) for h in data["token_hex"]]
        self.merges = [tuple(int(x) for x in pair) for pair in data["merges"]]
        if len(self.token_bytes) != self.vocab_size:
            raise ValueError("token_hex не совпадает с vocab_size")
        if len(self.merges) != self.vocab_size - FIRST_MERGE_ID:
            raise ValueError("Число merge не совпадает с vocab_size")
        self.merge_map = {}
        for rank, (left, right) in enumerate(self.merges):
            self.merge_map[(left, right)] = (rank, FIRST_MERGE_ID + rank)
        self._fast = None
        if validate:
            self.validate()

    # ------------------------------------------------------------------ encode
    def encode_bytes(self, raw):
        """Эталонный BPE по массиву байтов. Возвращает список ID."""
        ids = [BASE_OFFSET + b for b in raw]
        if len(ids) < 2:
            return ids
        merges = self.merge_map
        while True:
            best_rank = 1 << 30
            best_pair = None
            best_id = -1
            for i in range(len(ids) - 1):
                found = merges.get((ids[i], ids[i + 1]))
                if found is not None and found[0] < best_rank:
                    best_rank = found[0]
                    best_pair = (ids[i], ids[i + 1])
                    best_id = found[1]
            if best_pair is None:
                break
            left, right = best_pair
            out = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == left and ids[i + 1] == right:
                    out.append(best_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
            if len(ids) < 2:
                break
        return ids

    def encode(self, text):
        return self.encode_bytes(text.encode("utf-8"))

    def encode_fast(self, text):
        if self._fast is None:
            self._build_fast()
        return self._fast.encode(text).ids

    def _build_fast(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {}
        for idx, raw in enumerate(self.token_bytes):
            if idx < FIRST_MERGE_ID:
                if idx < BASE_OFFSET:
                    key = self.specials[idx]
                else:
                    key = BYTE_TO_CHAR[idx - BASE_OFFSET]
            else:
                key = bytes_to_bytelevel(raw)
            if key in vocab:
                raise ValueError(f"Коллизия ключа словаря на ID {idx}")
            vocab[key] = idx
        merges = []
        for left, right in self.merges:
            merges.append(
                (
                    self._token_bytelevel_string(left),
                    self._token_bytelevel_string(right),
                )
            )
        tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=False
        )
        self._fast = tok

    def _token_bytelevel_string(self, token_id):
        if token_id < BASE_OFFSET:
            return self.specials[token_id]
        return bytes_to_bytelevel(self.token_bytes[token_id])

    # ------------------------------------------------------------------ decode
    def token_bytes_for(self, token_id):
        return self.token_bytes[token_id]

    def decode(self, ids, skip_special=False):
        chunks = []
        for token_id in ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Некорректный ID токена: {token_id}")
            if token_id < BASE_OFFSET:
                if not skip_special:
                    chunks.append(self.token_bytes[token_id])
                continue
            chunks.append(self.token_bytes[token_id])
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ checks
    def validate(self):
        if self.vocab_size != DEFAULT_VOCAB_SIZE:
            raise ValueError(
                f"Ожидается vocab_size={DEFAULT_VOCAB_SIZE}, получено {self.vocab_size}"
            )
        for idx, name in enumerate(SPECIAL_TOKENS):
            if self.token_bytes[idx] != name.encode("utf-8"):
                raise ValueError(f"Спецтокен {name} повреждён")
        for b in range(256):
            if self.token_bytes[BASE_OFFSET + b] != bytes([b]):
                raise ValueError(f"Байтовый токен {b} повреждён")
        for rank, (left, right) in enumerate(self.merges):
            merged = self.token_bytes[left] + self.token_bytes[right]
            expected = self.token_bytes[FIRST_MERGE_ID + rank]
            if merged != expected:
                raise ValueError(
                    f"Merge {rank}: {left}+{right} не соответствует token_hex"
                )
            if left >= FIRST_MERGE_ID + rank or right >= FIRST_MERGE_ID + rank:
                raise ValueError(f"Merge {rank} ссылается на будущий токен")
        samples = [
            "привет",
            "н-не то чтобы я рад, дурак >_<",
            "o///o что это было?",
            "Экран 240x320, T9 и змейка.",
            "Ёжик, съешь ещё этих мягких французских булок.",
        ]
        for sample in samples:
            ids = self.encode(sample)
            if self.decode(ids) != sample:
                raise ValueError(f"Roundtrip не совпал: {sample!r}")
            fast = self.encode_fast(sample)
            if fast != ids:
                raise ValueError(
                    f"Быстрый энкодер расходится с эталоном на {sample!r}: "
                    f"{fast} != {ids}"
                )
        return True


def build_model_dict(token_hex, merges):
    return {
        "format": "noki-byte-bpe",
        "version": 1,
        "vocab_size": len(token_hex),
        "specials": SPECIAL_TOKENS,
        "special_ids": SPECIAL_IDS,
        "n_merges": len(merges),
        "token_hex": token_hex,
        "merges": [[int(a), int(b)] for a, b in merges],
    }


def load_tokenizer(path, validate=False):
    return ByteBPE(path, validate=validate)
