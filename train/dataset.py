"""Датасеты Ноки: диалоговый SFT (ChatDataset) и плотный претрейн (PretrainBinDataset).

Схема последовательности диалога:
    <|bos|>
    <|user|> ... <|eos|>
    <|bot|>  ... <|eos|>
    ...
"""

import json
import random
import sys
from array import array
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokenizer.byte_bpe import ByteBPE


class PretrainBinDataset(Dataset):
    """Потоковое чтение упакованного uint16-файла токенов без паддинга."""

    def __init__(self, bin_path, max_seq_len):
        self.path = str(bin_path)
        self.max_seq_len = int(max_seq_len)
        file_bytes = Path(bin_path).stat().st_size
        self.n_tokens = file_bytes // 2
        self.n_chunks = max(0, (self.n_tokens - 1) // self.max_seq_len)
        self.skipped = 0
        self._mm = None

    def __len__(self):
        return self.n_chunks

    def __getitem__(self, idx):
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint16, mode="r")
        start = idx * self.max_seq_len
        chunk = np.asarray(
            self._mm[start : start + self.max_seq_len + 1], dtype=np.int64
        )
        return {
            "input_ids": torch.from_numpy(chunk[:-1]),
            "labels": torch.from_numpy(chunk[1:]),
        }


def collate_pretrain(batch):
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch], dim=0),
        "labels": torch.stack([item["labels"] for item in batch], dim=0),
        "loss_weights": None,
        "attention_mask": None,
    }


def create_pretrain_datasets(path, max_seq_len):
    p = Path(path)
    if p.is_dir():
        train_bin = p / "train.bin"
        val_bin = p / "val.bin"
    else:
        train_bin = p
        val_bin = p.with_name("val.bin")
    if not train_bin.exists():
        raise FileNotFoundError(f"Не найден train.bin: {train_bin}")
    if not val_bin.exists():
        raise FileNotFoundError(f"Не найден val.bin: {val_bin}")
    train_ds = PretrainBinDataset(train_bin, max_seq_len=max_seq_len)
    val_ds = PretrainBinDataset(val_bin, max_seq_len=max_seq_len)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Претрейн-датасет пустой")
    return train_ds, val_ds


class ChatDataset(Dataset):
    def __init__(self, records, tokenizer: ByteBPE, max_seq_len, train_mode=True,
                 user_loss_weight=0.35):
        self.max_seq_len = int(max_seq_len)
        self.train_mode = bool(train_mode)
        self.user_loss_weight = float(user_loss_weight)
        self.eos_id = 1
        self.bos_id = 0
        self.user_id = 2
        self.bot_id = 3
        self.samples = []
        self.skipped = 0
        for record in records:
            sample = self._encode_record(record, tokenizer)
            if sample is None:
                self.skipped += 1
                continue
            self.samples.append(sample)

    def _encode_record(self, record, tokenizer):
        tries = record.get("turns")
        if not isinstance(tries, list) or not tries:
            return None
        encoded = []
        for turn in tries:
            if not isinstance(turn, dict):
                continue
            user = turn.get("user")
            bot = turn.get("bot")
            if not isinstance(user, str) or not isinstance(bot, str):
                continue
            if not user.strip() or not bot.strip():
                continue
            u = array("H", tokenizer.encode_fast(user))
            b = array("H", tokenizer.encode_fast(bot))
            if not b:
                continue
            encoded.append((u, b))
        if not encoded:
            return None
        return encoded

    def __len__(self):
        return len(self.samples)

    def _turn_cost(self, turn):
        u, b = turn
        return 4 + len(u) + len(b)

    def _pick_window(self, turns):
        max_len = self.max_seq_len
        total = 1 + sum(self._turn_cost(t) for t in turns)
        start = 0
        if total > max_len:
            fits = []
            for s in range(len(turns)):
                acc = 1
                for e in range(s, len(turns)):
                    acc += self._turn_cost(turns[e])
                    if acc > max_len:
                        break
                    if e >= s:
                        fits.append((s, e))
            if fits:
                if self.train_mode:
                    start, end = random.choice(fits)
                else:
                    start, end = fits[-1]
                return turns[start : end + 1]
            return [turns[-1]]
        return turns

    def _truncate_single_turn(self, turn):
        u, b = turn
        budget = self.max_seq_len - 1 - 4  # bos + user/eos + bot/eos
        if budget < 2:
            budget = 2
        max_user = min(len(u), max(0, budget // 3))
        u = u[:max_user]
        max_bot = max(1, budget - len(u))
        b = b[:max_bot]
        return u, b

    def _build(self, turns):
        window = self._pick_window(turns)
        if len(window) == 1:
            u, b = window[0]
            if 1 + self._turn_cost(window[0]) > self.max_seq_len:
                u, b = self._truncate_single_turn(window[0])
                window = [(u, b)]
        ids = [self.bos_id]
        roles = [0]
        for u, b in window:
            ids.append(self.user_id)
            roles.append(0)
            ids.extend(u)
            roles.extend([1] * len(u))
            ids.append(self.eos_id)
            roles.append(0)

            ids.append(self.bot_id)
            roles.append(0)
            ids.extend(b)
            roles.extend([2] * len(b))
            ids.append(self.eos_id)
            roles.append(2)
        if len(ids) > self.max_seq_len:
            ids = ids[: self.max_seq_len]
            roles = roles[: self.max_seq_len]

        labels = [-100] * len(ids)
        weights = [0.0] * len(ids)
        for i in range(len(ids) - 1):
            target_role = roles[i + 1]
            if target_role == 1:
                labels[i] = ids[i + 1]
                weights[i] = self.user_loss_weight
            elif target_role == 2:
                labels[i] = ids[i + 1]
                weights[i] = 1.0
        return ids, labels, weights

    def __getitem__(self, idx):
        turns = self.samples[idx]
        ids, labels, weights = self._build(turns)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "loss_weights": torch.tensor(weights, dtype=torch.float32),
            "length": len(ids),
        }


def collate_batch(batch, pad_id=1):
    max_len = max(item["length"] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    loss_weights = torch.zeros((bsz, max_len), dtype=torch.float32)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, item in enumerate(batch):
        n = item["length"]
        input_ids[i, :n] = item["input_ids"]
        labels[i, :n] = item["labels"]
        loss_weights[i, :n] = item["loss_weights"]
        attention_mask[i, :n] = 1
    return {
        "input_ids": input_ids,
        "labels": labels,
        "loss_weights": loss_weights,
        "attention_mask": attention_mask,
    }


def read_records(path, limit=0):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def create_datasets(
    path,
    tokenizer,
    max_seq_len,
    val_ratio,
    seed,
    limit=0,
    user_loss_weight=0.35,
):
    records = read_records(path, limit=limit)
    if len(records) < 10:
        raise ValueError(f"Слишком мало диалогов: {len(records)}")
    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = max(1, int(len(records) * val_ratio))
    if n_val >= len(records):
        n_val = max(1, len(records) // 10)
    val_records = records[:n_val]
    train_records = records[n_val:]
    train_ds = ChatDataset(
        train_records, tokenizer, max_seq_len=max_seq_len, train_mode=True,
        user_loss_weight=user_loss_weight
    )
    val_ds = ChatDataset(
        val_records, tokenizer, max_seq_len=max_seq_len, train_mode=False,
        user_loss_weight=user_loss_weight
    )
    return train_ds, val_ds