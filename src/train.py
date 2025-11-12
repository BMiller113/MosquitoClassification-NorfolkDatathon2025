"""
train.py
---------
Main training script for mosquito species classification (single-image).
- Loads dataset splits, applies augmentations (img_size from config).
- Initializes ResNet-34 (default) and trains with CrossEntropy (+ optional label smoothing).
- Tracks train/val loss, val accuracy, and val macro-F1 per epoch.
- Early stopping by macro-F1; saves best checkpoint to runs/best.ckpt.
- Writes runs/metrics.csv and runs/learning_curves.png (overfitting curves).

Usage:
    python src/train.py --config configs/default.yaml
"""

import argparse
import os
from pathlib import Path
import yaml
import csv
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data import build_loaders
from transforms import TFMS
from model import MosquitoNet
from utils import EarlyStopper, macro_f1_from_logits


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    ap.add_argument("--splits", default=None, help="(unused) kept for CLI compatibility")
    return ap.parse_args()


def load_cfg(path: str):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    # allow .env/ENV override if data_root absent
    if cfg.get("data_root") is None:
        cfg["data_root"] = os.getenv("DATA_ROOT")
    return cfg


def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    out_dir = Path(cfg.get("output_dir", "runs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data & transforms
    img_size = int(cfg.get("img_size", 300))
    tfms = TFMS(img_size=img_size, aug_cfg=cfg.get("aug", {}))  # TFMS handles defaults safely
    train_loader, val_loader, meta = build_loaders(
        cfg.get("splits_file"),
        img_size=img_size,
        batch_size=int(cfg.get("batch_size", 16)),
        num_workers=int(cfg.get("num_workers", 4)),
        balance_sampler=bool(cfg.get("balance_sampler", True)),
        transforms=tfms,
    )

    # ---- model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MosquitoNet(
        backbone=cfg.get("backbone", "resnet34"),
        num_classes=meta["num_classes"],
        pretrained=bool(cfg.get("pretrained", True)),
    ).to(device)

    # ---- optimization
    ls = float(cfg.get("label_smoothing", 0.0) or 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=ls) if ls > 0 else nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(cfg.get("epochs", 25))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    stopper = EarlyStopper(patience=int(cfg.get("patience", 7)))

    # ---- tracking
    best_f1 = -1.0
    best_path = out_dir / "best.ckpt"
    hist = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    # ---- training loop
    for epoch in range(1, epochs + 1):
        # TRAIN
        model.train()
        train_running_loss = 0.0
        n_train = 0

        for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}"):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_running_loss += loss.item() * xb.size(0)
            n_train += xb.size(0)

        scheduler.step()
        train_loss = train_running_loss / max(1, n_train)

        # VAL
        model.eval()
        val_running_loss = 0.0
        n_val = 0
        correct = 0
        count = 0
        f1s = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                batch_loss = criterion(logits, yb).item()
                val_running_loss += batch_loss * xb.size(0)
                n_val += xb.size(0)

                preds = torch.argmax(logits, dim=1)
                correct += (preds == yb).sum().item()
                count += yb.numel()

                f1s.append(macro_f1_from_logits(logits, yb, meta["num_classes"]))

        val_loss = val_running_loss / max(1, n_val)
        val_acc = correct / max(1, count)
        val_f1 = sum(f1s) / max(1, len(f1s))

        print(
            f"Epoch {epoch} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macroF1={val_f1:.4f}"
        )

        # record history BEFORE early-stop check so the last epoch is plotted
        hist["epoch"].append(epoch)
        hist["train_loss"].append(float(train_loss))
        hist["val_loss"].append(float(val_loss))
        hist["val_acc"].append(float(val_acc))
        hist["val_macro_f1"].append(float(val_f1))

        # save best and early stopping
        if stopper.step(val_f1):
            torch.save(
                {"model": model.state_dict(), "classes": meta["classes"], "cfg": cfg},
                best_path,
            )
            best_f1 = val_f1
            print(f"Saved best -> {best_path}")
        if stopper.should_stop:
            print("Early stopping.")
            break

    # ---- persist metrics
    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hist.keys())
        for i in range(len(hist["epoch"])):
            w.writerow([hist[k][i] for k in hist.keys()])
    print(f"Wrote {csv_path}")

    # ---- plot curves
    if len(hist["epoch"]) >= 1:
        fig = plt.figure(figsize=(9, 5), dpi=140)

        # Left axis: losses
        ax1 = plt.gca()
        ax1.plot(hist["epoch"], hist["train_loss"], label="Train Loss")
        ax1.plot(hist["epoch"], hist["val_loss"], label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)

        # Right axis: val macro-F1
        ax2 = ax1.twinx()
        ax2.plot(hist["epoch"], hist["val_macro_f1"], "--", label="Val Macro-F1")
        ax2.set_ylabel("Macro-F1")

        # Unified legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

        plt.title("Learning Curves")
        plt.tight_layout()
        png_path = out_dir / "learning_curves.png"
        plt.savefig(png_path)
        plt.close(fig)
        print(f"Saved {png_path}")

        # simple overfitting hint
        if len(hist["epoch"]) >= 3:
            if (
                hist["train_loss"][-1] < hist["train_loss"][-2]
                and hist["val_loss"][-1] > hist["val_loss"][-2]
            ):
                print("⚠️ Possible overfitting: train loss decreasing while val loss increasing.")

    print(f"Best macro-F1: {best_f1:.4f} at {best_path}")


if __name__ == "__main__":
    main()
