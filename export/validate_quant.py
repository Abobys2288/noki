"""Проверка качества квантованного .bin против FP32-чекпоинта.

Сравниваются логиты на реальных диалогах из чистого датасета:
- KL(FP32 || Q4), top-1/top-10 agreement, cosine;
- cross-entropy loss до/после квантования;
- побайтовая проверка токенизатора внутри .bin;
- относительная ошибка деквантования каждого тензора.

Внимание: здесь проверяются только квантованные веса. На устройстве
дополнительно квантуются активации (Q8_0) — это отдельный этап движка.

Пример:
    python export/validate_quant.py \
        --checkpoint train/out/best.pt \
        --bin export/out/noki-26m.bin \
        --data data/out/dialogs_clean.jsonl \
        --tokenizer tokenizer/out/bpe.model.json
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export.bin_format import (
    load_all_tensors,
    tokenizer_decode,
    tokenizer_encode,
)
from tokenizer.byte_bpe import ByteBPE
from train.dataset import ChatDataset, collate_batch, read_records
from train.model import LlamaModel, ModelConfig


def bin_name_to_state_dict_name(name):
    if name == "token_embd.weight":
        return "tok_emb.weight"
    if name == "final_norm.weight":
        return "norm.weight"
    if name.startswith("blk."):
        parts = name.split(".")
        if len(parts) != 4 or parts[3] != "weight":
            raise ValueError(f"Непонятное имя тензора: {name}")
        layer = parts[1]
        leaf = parts[2]
        if leaf in ("wq", "wk", "wv", "wo"):
            return f"blocks.{layer}.attn.{leaf}.weight"
        if leaf in ("w1", "w3", "w2"):
            return f"blocks.{layer}.ffn.{leaf}.weight"
        if leaf in ("attn_norm", "ffn_norm"):
            return f"blocks.{layer}.{leaf}.weight"
        raise ValueError(f"Неизвестный тензор слоя: {name}")
    raise ValueError(f"Неизвестное имя тензора: {name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Валидация квантования Ноки")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "train" / "out" / "best.pt")
    parser.add_argument("--bin", type=Path, default=ROOT / "export" / "out" / "noki-26m.bin")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "out" / "dialogs_clean.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "out" / "bpe.model.json")
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--max-kl", type=float, default=0.35)
    parser.add_argument("--min-top1", type=float, default=0.80)
    parser.add_argument("--max-loss-delta", type=float, default=0.25)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = ByteBPE(args.tokenizer, validate=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(checkpoint["config"]).validate()
    model_fp = LlamaModel(cfg)
    model_fp.load_state_dict(checkpoint["model"], strict=True)
    model_fp.eval()

    header, entries, tok_bin, tensors = load_all_tensors(args.bin)
    if header["vocab_size"] != tokenizer.vocab_size or cfg.vocab_size != tokenizer.vocab_size:
        raise SystemExit("vocab_size не совпадает между моделью, токенизатором и .bin")
    for field in ("d_model", "n_layers", "n_heads", "n_kv_heads", "head_dim", "ffn_hidden"):
        if int(header[field]) != int(getattr(cfg, field)):
            raise SystemExit(f"Поле {field} не совпадает: {header[field]} != {getattr(cfg, field)}")
    if tok_bin["n_tokens"] != tokenizer.vocab_size:
        raise SystemExit("Число токенов в .bin не совпадает")

    # Проверка токенизатора .bin против bpe.model.json.
    tokenizer_samples = [
        "привет, как дела? >_<",
        "Я вообще-то парень, придурок! o///o",
        "Экран 240 на 320 и T9, ужас.",
        "Н-не то чтобы я ждал...",
    ]
    for sample in tokenizer_samples:
        ids_bin = tokenizer_encode(tok_bin, sample)
        ids_json = tokenizer.encode(sample)
        if ids_bin != ids_json:
            raise SystemExit(f"Токенизатор .bin расходится с JSON на: {sample!r}")
        if tokenizer_decode(tok_bin, ids_json, skip_special=False) != sample:
            raise SystemExit(f"Декодирование .bin не совпало на: {sample!r}")

    # Собираем FP32 state_dict и заменяем на деквантованные значения.
    state_q = {}
    per_tensor_errors = []
    for entry in entries:
        name = bin_name_to_state_dict_name(entry["name"])
        original = checkpoint["model"][name].detach().cpu().numpy()
        deq = tensors[entry["name"]]
        if tuple(deq.shape) != tuple(original.shape):
            raise SystemExit(
                f"{entry['name']}: форма {deq.shape} != {original.shape}"
            )
        rel = float(np.sqrt(np.mean((deq - original) ** 2)) / (np.sqrt(np.mean(original ** 2)) + 1e-8))
        per_tensor_errors.append((entry["name"], rel, entry["dtype_name"]))
        state_q[name] = torch.from_numpy(deq.copy())

    if set(state_q) != set(checkpoint["model"]):
        missing = sorted(set(checkpoint["model"]) - set(state_q))
        extra = sorted(set(state_q) - set(checkpoint["model"]))
        raise SystemExit(f"Несовпадение state_dict: missing={missing}, extra={extra}")

    model_q = LlamaModel(cfg)
    model_q.load_state_dict(state_q, strict=True)
    model_q.eval()

    records = read_records(args.data, limit=max(args.examples * 20, 200))
    ds = ChatDataset(records, tokenizer, max_seq_len=cfg.max_seq_len, train_mode=False)
    if len(ds) == 0:
        raise SystemExit("Нет валидных примеров для сравнения")
    take = min(args.examples, len(ds))

    total_kl = 0.0
    total_top1 = 0.0
    total_top10 = 0.0
    total_cos = 0.0
    total_positions = 0
    loss_fp_sum = 0.0
    loss_q_sum = 0.0
    loss_batches = 0

    with torch.no_grad():
        for idx in range(take):
            item = ds[idx]
            ids = item["input_ids"].unsqueeze(0)
            labels = item["labels"].unsqueeze(0)
            mask = torch.ones_like(ids)
            logits_fp, _ = model_fp(ids, attention_mask=mask)
            logits_q, _ = model_q(ids, attention_mask=mask)
            valid = labels[0] != -100
            if valid.sum() == 0:
                continue
            lf = logits_fp[0][valid]
            lq = logits_q[0][valid]
            n = lf.shape[0]

            logp = F.log_softmax(lf.float(), dim=-1)
            logq = F.log_softmax(lq.float(), dim=-1)
            p = logp.exp()
            kl = float((p * (logp - logq)).sum(dim=-1).mean().item())
            top1 = float((lf.argmax(-1) == lq.argmax(-1)).float().mean().item())
            ref_top = lf.topk(10, dim=-1).indices
            q_top = lq.topk(10, dim=-1).indices
            overlap = (
                (ref_top.unsqueeze(2) == q_top.unsqueeze(1)).any(dim=-1).float().mean().item()
            )
            cos = float(
                F.cosine_similarity(lf.float(), lq.float(), dim=-1).mean().item()
            )

            total_kl += kl * n
            total_top1 += top1 * n
            total_top10 += overlap * n
            total_cos += cos * n
            total_positions += n

            loss_fp = F.cross_entropy(
                logits_fp.view(-1, cfg.vocab_size), labels.view(-1), ignore_index=-100
            )
            loss_q = F.cross_entropy(
                logits_q.view(-1, cfg.vocab_size), labels.view(-1), ignore_index=-100
            )
            loss_fp_sum += float(loss_fp.item())
            loss_q_sum += float(loss_q.item())
            loss_batches += 1

    if total_positions == 0:
        raise SystemExit("Не удалось набрать валидные токены для сравнения")

    metrics = {
        "examples": loss_batches,
        "compared_tokens": total_positions,
        "kl_fp_to_q": total_kl / total_positions,
        "top1_agreement": total_top1 / total_positions,
        "top10_overlap": total_top10 / total_positions,
        "cosine": total_cos / total_positions,
        "loss_fp32": loss_fp_sum / max(1, loss_batches),
        "loss_quant": loss_q_sum / max(1, loss_batches),
        "loss_delta": (loss_q_sum - loss_fp_sum) / max(1, loss_batches),
        "worst_tensor_rel_rmse": max(per_tensor_errors, key=lambda x: x[1]),
        "mean_tensor_rel_rmse": sum(x[1] for x in per_tensor_errors) / len(per_tensor_errors),
    }
    print("Метрики квантования:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")

    print("\nХудшие тензоры по относительной RMSE:")
    for name, rel, dtype in sorted(per_tensor_errors, key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {name:32s} {dtype:5s} {rel:.5f}")

    failures = []
    if metrics["kl_fp_to_q"] > args.max_kl:
        failures.append(f"KL {metrics['kl_fp_to_q']:.4f} > {args.max_kl}")
    if metrics["top1_agreement"] < args.min_top1:
        failures.append(f"top1 {metrics['top1_agreement']:.4f} < {args.min_top1}")
    if metrics["loss_delta"] > args.max_loss_delta:
        failures.append(f"loss_delta {metrics['loss_delta']:.4f} > {args.max_loss_delta}")

    if failures:
        print("\nВАЛИДАЦИЯ НЕ ПРОЙДЕНА:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("\nВалидация пройдена.")


if __name__ == "__main__":
    main()
