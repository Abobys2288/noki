"""Обучение Ноки-26M: Pretrain (по .bin) и SFT (по .jsonl) с AMP и --init-from.

Этап 1 — претрейн русского:
    python train/train.py \
        --config configs/noki_26m_pretrain.json \
        --data data/pretrain \
        --out train/out_pretrain

Этап 2 — SFT персонажа Ноки поверх претрейна:
    python train/train.py \
        --config configs/noki_26m_sft.json \
        --data data/out/dialogs_clean.jsonl \
        --tokenizer tokenizer/out/bpe.model.json \
        --init-from train/out_pretrain/best.pt \
        --out train/out_v2
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokenizer.byte_bpe import ByteBPE

try:
    from train.dataset import (
        collate_batch,
        collate_pretrain,
        create_datasets,
        create_pretrain_datasets,
    )
    from train.model import LlamaModel, ModelConfig, load_config
except ModuleNotFoundError:
    from dataset import (
        collate_batch,
        collate_pretrain,
        create_datasets,
        create_pretrain_datasets,
    )
    from model import LlamaModel, ModelConfig, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение Ноки-26M (Pretrain + SFT)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "noki_26m.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "out" / "dialogs_clean.jsonl",
                        help="Путь к .jsonl (SFT) или папке/файлу с train.bin и val.bin (Pretrain)")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "out" / "bpe.model.json")
    parser.add_argument("--out", type=Path, default=ROOT / "train" / "out")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default="",
                        help="Возобновить обучение (веса + оптимайзер + шаг)")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="Взять только веса модели из чекпоинта (для SFT поверх претрейна)")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--user-loss-weight", type=float, default=-1.0,
                        help="Вес токенов пользователя; -1 = из конфига; 0.0 = чистый SFT")
    parser.add_argument("--amp", type=str, default="", choices=["", "fp16", "bf16", "none"])
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=-1,
                        help="Остановиться после N eval без улучшения val_loss; -1 = из конфига")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_optimizer(model, lr, weight_decay, beta1, beta2, device):
    decay = []
    no_decay = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2))


def make_scheduler(optimizer, warmup_steps, max_steps, lr, min_lr):
    ratio = min_lr / max(lr, 1e-12)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return ratio + (1.0 - ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_amp(args_amp, device):
    if device.type != "cuda" or args_amp in ("", "none"):
        return False, None
    dtype = torch.float16 if args_amp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=args_amp == "fp16")
    return True, (dtype, scaler)


def save_checkpoint(path, model, optimizer, scheduler, scaler, step, epoch, best_val, config):
    payload = {
        "format": "noki-checkpoint-v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "epoch": epoch,
        "best_val": best_val,
        "config": config,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def restore_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != "noki-checkpoint-v1":
        raise ValueError(f"Неизвестный формат чекпоинта: {path}")
    return checkpoint


def move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def check_arch_match(cfg_a: ModelConfig, cfg_b: ModelConfig):
    keys = (
        "vocab_size",
        "d_model",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "head_dim",
        "ffn_hidden",
        "max_seq_len",
    )
    for k in keys:
        if getattr(cfg_a, k) != getattr(cfg_b, k):
            raise SystemExit(
                f"Несовместимая архитектура --init-from по полю {k}: "
                f"чекпоинт={getattr(cfg_b, k)}, конфиг={getattr(cfg_a, k)}"
            )


@torch.no_grad()
def evaluate(model, loader, device, amp_enabled, amp_dtype, max_batches):
    model.eval()
    total = 0.0
    count = 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        loss_weights = batch["loss_weights"]
        if loss_weights is not None:
            loss_weights = loss_weights.to(device, non_blocking=True)
        attention_mask = batch["attention_mask"]
        if attention_mask is not None:
            attention_mask = attention_mask.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype if amp_dtype is not None else torch.float16,
            enabled=amp_enabled,
        ):
            _, loss = model(
                input_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_weights=loss_weights,
            )
        total += float(loss.item())
        count += 1
    model.train()
    return total / max(1, count)


def main():
    args = parse_args()
    if args.resume and args.init_from is not None:
        raise SystemExit("Нельзя одновременно указывать --resume и --init-from")

    cfg, raw_config = load_config(args.config)
    training = raw_config.get("training", {})

    seed = args.seed or int(training.get("seed", 1337))
    set_seed(seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    is_pretrain = args.data.is_dir() or args.data.suffix == ".bin"
    if is_pretrain:
        train_ds, val_ds = create_pretrain_datasets(
            args.data, max_seq_len=cfg.max_seq_len
        )
        collate_fn = collate_pretrain
        user_loss_weight = 1.0
    else:
        tokenizer = ByteBPE(args.tokenizer, validate=True)
        user_loss_weight = (
            args.user_loss_weight
            if args.user_loss_weight >= 0.0
            else float(training.get("user_loss_weight", 0.35))
        )
        if user_loss_weight < 0.0:
            user_loss_weight = 0.0
        train_ds, val_ds = create_datasets(
            args.data,
            tokenizer,
            max_seq_len=cfg.max_seq_len,
            val_ratio=float(training.get("val_ratio", 0.02)),
            seed=seed,
            limit=args.limit,
            user_loss_weight=user_loss_weight,
        )
        collate_fn = collate_batch
        if train_ds.skipped or val_ds.skipped:
            print(f"Пропущено битых диалогов: train={train_ds.skipped}, val={val_ds.skipped}")

    batch_size = args.batch_size or int(training.get("batch_size", 8))
    grad_accum = args.grad_accum or int(training.get("grad_accum", 4))
    max_steps = args.max_steps or int(training.get("max_steps", 20000))
    lr = args.lr or float(training.get("lr", 3e-4))
    min_lr = float(training.get("min_lr", lr * 0.1))
    warmup = int(training.get("warmup_steps", 500))
    weight_decay = float(training.get("weight_decay", 0.1))
    beta1 = float(training.get("beta1", 0.9))
    beta2 = float(training.get("beta2", 0.95))
    grad_clip = float(training.get("grad_clip", 1.0))
    eval_every = args.eval_every or int(training.get("eval_every", 500))
    save_every = args.save_every or int(training.get("save_every", 1000))
    log_every = args.log_every or int(training.get("log_every", 20))
    val_batches = int(training.get("val_batches", 64))
    early_patience = (
        args.early_stop_patience
        if args.early_stop_patience >= 0
        else int(training.get("early_stop_patience", 0))
    )
    num_workers = (
        args.num_workers
        if args.num_workers >= 0
        else int(training.get("num_workers", 2))
    )
    amp = args.amp or str(training.get("amp", "bf16" if is_pretrain else "fp16"))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )
    if len(train_loader) == 0:
        raise SystemExit("Датасет меньше одного батча; увеличьте данные или уменьшите batch_size")

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train_log.csv"
    log_is_new = not log_path.exists()
    log_file = open(log_path, "a", encoding="utf-8", newline="")
    log_writer = csv.writer(log_file)
    if log_is_new:
        log_writer.writerow(
            ["step", "epoch", "lr", "train_loss", "val_loss", "tokens_per_sec", "elapsed_sec"]
        )

    resume_path = None
    if args.resume:
        if args.resume == "auto":
            candidate = args.out / "latest.pt"
            if candidate.exists():
                resume_path = candidate
        else:
            resume_path = Path(args.resume)

    start_step = 0
    start_epoch = 0
    best_val = float("inf")
    best_step = 0
    evals_without_improve = 0
    early_stop = False
    checkpoint = None

    if resume_path is not None:
        if not resume_path.exists():
            raise SystemExit(f"Чекпоинт не найден: {resume_path}")
        checkpoint = restore_checkpoint(resume_path, device)
        cfg = ModelConfig.from_dict(checkpoint["config"]).validate()
        raw_config = checkpoint["config"]
        model = LlamaModel(cfg).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
        start_step = int(checkpoint.get("step", 0))
        start_epoch = int(checkpoint.get("epoch", 0))
        best_val = float(checkpoint.get("best_val", float("inf")))
        print(f"Возобновление с {resume_path}: step={start_step}, best_val={best_val:.4f}")
    elif args.init_from is not None:
        if not args.init_from.exists():
            raise SystemExit(f"Чекпоинт --init-from не найден: {args.init_from}")
        init_ckpt = restore_checkpoint(args.init_from, device)
        init_cfg = ModelConfig.from_dict(init_ckpt["config"]).validate()
        check_arch_match(cfg, init_cfg)
        model = LlamaModel(cfg).to(device)
        model.load_state_dict(init_ckpt["model"], strict=True)
        print(
            f"Инициализация весов из {args.init_from} "
            f"(предыдущий val={init_ckpt.get('best_val', float('nan')):.4f}, "
            f"новый dropout={cfg.dropout})"
        )
    else:
        model = LlamaModel(cfg).to(device)

    mode_str = "PRETRAIN" if is_pretrain else f"SFT (user_loss_weight={user_loss_weight})"
    print(
        f"Режим: {mode_str} | Модель: {cfg.name}, параметров {model.num_parameters():,} "
        f"(без эмбеддингов {model.num_parameters(non_embedding=True):,}), "
        f"device={device}, amp={amp}, batch={batch_size}, grad_accum={grad_accum}, "
        f"train={len(train_ds)}, val={len(val_ds)}"
    )

    optimizer = make_optimizer(model, lr, weight_decay, beta1, beta2, device)
    scheduler = make_scheduler(optimizer, warmup, max_steps, lr, min_lr)
    amp_enabled, amp_bundle = build_amp(amp, device)
    amp_dtype = None
    scaler = None
    if amp_bundle is not None:
        amp_dtype, scaler = amp_bundle

    if resume_path is not None and checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        move_optimizer_state(optimizer, device)
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        rng = checkpoint.get("rng", {})
        try:
            if rng.get("python") is not None:
                random.setstate(rng["python"])
            if rng.get("numpy") is not None:
                np.random.set_state(rng["numpy"])
            if rng.get("torch") is not None:
                torch.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        except Exception as exc:
            print(f"Предупреждение: не удалось восстановить RNG: {exc}")

    model.train()
    step = start_step
    epoch = start_epoch
    micro = 0
    running_loss = 0.0
    running_micro = 0
    tokens_in_interval = 0
    interval_start = time.monotonic()
    train_start = time.monotonic()

    try:
        while step < max_steps and not early_stop:
            epoch += 1
            for batch in train_loader:
                if step >= max_steps:
                    break
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                loss_weights = batch["loss_weights"]
                if loss_weights is not None:
                    loss_weights = loss_weights.to(device, non_blocking=True)
                attention_mask = batch["attention_mask"]
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device, non_blocking=True)
                    tokens_in_interval += int(attention_mask.sum().item())
                else:
                    tokens_in_interval += int(input_ids.numel())

                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float16,
                    enabled=amp_enabled,
                ):
                    _, loss = model(
                        input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        loss_weights=loss_weights,
                    )
                    loss_scaled = loss / grad_accum

                if scaler is not None:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                running_loss += float(loss.item())
                running_micro += 1
                micro += 1

                if micro % grad_accum != 0:
                    continue

                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1

                if step % log_every == 0 or step == 1:
                    now = time.monotonic()
                    elapsed = now - interval_start
                    avg_loss = running_loss / max(1, running_micro)
                    tok_s = tokens_in_interval / max(1e-6, elapsed)
                    current_lr = scheduler.get_last_lr()[0]
                    msg = (
                        f"step {step}/{max_steps} epoch {epoch} "
                        f"loss {avg_loss:.4f} lr {current_lr:.2e} "
                        f"{tok_s:.0f} tok/s"
                    )
                    print(msg, flush=True)
                    log_writer.writerow(
                        [
                            step,
                            epoch,
                            f"{current_lr:.8g}",
                            f"{avg_loss:.6f}",
                            "",
                            f"{tok_s:.1f}",
                            f"{time.monotonic() - train_start:.1f}",
                        ]
                    )
                    log_file.flush()
                    running_loss = 0.0
                    running_micro = 0
                    tokens_in_interval = 0
                    interval_start = now

                if eval_every and step % eval_every == 0:
                    val_loss = evaluate(
                        model, val_loader, device, amp_enabled, amp_dtype, val_batches
                    )
                    print(f"  val_loss {val_loss:.4f}", flush=True)
                    log_writer.writerow(
                        [
                            step,
                            epoch,
                            f"{scheduler.get_last_lr()[0]:.8g}",
                            "",
                            f"{val_loss:.6f}",
                            "",
                            f"{time.monotonic() - train_start:.1f}",
                        ]
                    )
                    log_file.flush()
                    if val_loss < best_val - 1e-6:
                        best_val = val_loss
                        best_step = step
                        evals_without_improve = 0
                        save_checkpoint(
                            args.out / "best.pt",
                            model,
                            optimizer,
                            scheduler,
                            scaler,
                            step,
                            epoch,
                            best_val,
                            raw_config,
                        )
                        print(f"  сохранён best.pt (val {best_val:.4f})", flush=True)
                    else:
                        evals_without_improve += 1
                        if early_patience > 0 and evals_without_improve >= early_patience:
                            early_stop = True
                            print(
                                f"  early stop: {evals_without_improve} eval(s) "
                                f"без улучшения, best step {best_step}, "
                                f"val {best_val:.4f}",
                                flush=True,
                            )
                            break

                if save_every and step % save_every == 0:
                    save_checkpoint(
                        args.out / "latest.pt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        step,
                        epoch,
                        best_val,
                        raw_config,
                    )
                    print(f"  сохранён latest.pt (step {step})", flush=True)

    except KeyboardInterrupt:
        print("Прервано пользователем, сохраняю latest.pt", flush=True)
    finally:
        save_checkpoint(
            args.out / "latest.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            step,
            epoch,
            best_val,
            raw_config,
        )
        log_file.flush()
        log_file.close()
        print(
            f"Готово: step={step}, best_val={best_val:.4f}, "
            f"время {(time.monotonic() - train_start) / 60:.1f} мин",
            flush=True,
        )


if __name__ == "__main__":
    main()