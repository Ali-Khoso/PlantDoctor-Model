"""Fine-tunes MobileNetV3-Large on the leak-free PlantVillage splits.

    .venv/bin/python scripts/train.py                 # full run (about 1 hour on an M2)
    .venv/bin/python scripts/train.py --limit 512 --epochs 1 --name smoke   # quick check
    .venv/bin/python scripts/train.py --resume        # continue an interrupted run from last.pt

Writes runs/<name>/best.pt (best validation accuracy), last.pt and log.csv.
"""

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plantdoctor_model import config  # noqa: E402
from plantdoctor_model.data import LeafDataset, eval_transform, train_transform  # noqa: E402
from plantdoctor_model.labels import load_labels  # noqa: E402
from plantdoctor_model.model import build_model, pick_device  # noqa: E402
from plantdoctor_model.splits import read_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="mobilenetv3")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="use only this many images per split (smoke test)")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    # No weight decay on biases and normalization layers.
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    # Write then rename, so an interruption never leaves a half-written file.
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return loss_sum / count, correct / count


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = pick_device()
    labels = load_labels(config.SPLITS_DIR / "labels.json")
    train_set = LeafDataset(read_split(config.SPLITS_DIR / "train.csv"), labels, config.DATASET_DIR, train_transform())
    val_set = LeafDataset(read_split(config.SPLITS_DIR / "val.csv"), labels, config.DATASET_DIR, eval_transform())
    if args.limit:
        rng = random.Random(args.seed)
        train_set = Subset(train_set, rng.sample(range(len(train_set)), min(args.limit, len(train_set))))
        val_set = Subset(val_set, rng.sample(range(len(val_set)), min(args.limit, len(val_set))))

    loader_args = dict(num_workers=args.workers, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(args.seed), **loader_args)
    val_loader = DataLoader(val_set, batch_size=128, **loader_args)

    model = build_model(len(labels)).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(args.warmup_epochs * len(train_loader))

    run_dir = config.RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.csv"
    best_acc, first_epoch = -1.0, 1
    if args.resume:
        last = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(last["model"])
        if "optimizer" in last:
            optimizer.load_state_dict(last["optimizer"])
        first_epoch = last["epoch"] + 1
        best_acc = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["val_acc"]
        # New shuffling and augmentation, not a repeat of the first epochs.
        seed_everything(args.seed + first_epoch)
        train_loader.generator.manual_seed(args.seed + first_epoch)
        print(f"resuming at epoch {first_epoch}, best val acc so far {best_acc:.4f}", flush=True)
    else:
        with log_path.open("w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])

    print(f"device {device} | train {len(train_set)} | val {len(val_set)} | {len(labels)} classes | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    step = (first_epoch - 1) * len(train_loader)
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        start, loss_sum, correct, count = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            lr = lr_at(step, total_steps, warmup_steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)

        val_loss, val_acc = evaluate(model, val_loader, device)
        seconds = time.time() - start
        row = [epoch, f"{lr:.2e}", f"{loss_sum / count:.4f}", f"{correct / count:.4f}", f"{val_loss:.4f}", f"{val_acc:.4f}", f"{seconds:.0f}"]
        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch}/{args.epochs}  train loss {row[2]} acc {row[3]}  val loss {row[4]} acc {row[5]}  {row[6]} s", flush=True)

        checkpoint = {"model": model.state_dict(), "labels": labels, "epoch": epoch, "val_acc": val_acc,
                      "val_loss": val_loss, "args": vars(args), "image_size": config.IMAGE_SIZE}
        save_checkpoint({**checkpoint, "optimizer": optimizer.state_dict()}, run_dir / "last.pt")
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(checkpoint, run_dir / "best.pt")

    print(f"best val acc {best_acc:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
