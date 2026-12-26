"""Train residual ChartCNN with early stopping and chronological split."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset

from engine.image_classifier_model import CLASSES, ChartCNN

ROOT = Path(__file__).resolve().parent.parent


class ChartDataset(Dataset):
    def __init__(self, dataset_dir: Path, rows: list[dict], image_size: int = 96, augment: bool = False) -> None:
        self.dataset_dir = dataset_dir
        self.rows = rows
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(self.dataset_dir / row["image"]) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                pixels = pixels[:, ::-1, :].copy()
            if random.random() < 0.25:
                pixels = np.clip(pixels * random.uniform(0.85, 1.15), 0.0, 1.0)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        return tensor, CLASSES.index(row["label"])


def train(
    dataset_dir: Path,
    output: Path,
    epochs: int = 40,
    patience: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    image_size: int = 96,
    base_channels: int = 32,
) -> dict:
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    manifest = dataset_dir / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row.get("label") in CLASSES]
    rows.sort(key=lambda row: row["decision_time"])

    unique_times = sorted({row["decision_time"] for row in rows})
    split_i = max(1, int(len(unique_times) * 0.8))
    train_times = set(unique_times[:split_i])
    train_rows = [row for row in rows if row["decision_time"] in train_times]
    val_rows = [row for row in rows if row["decision_time"] not in train_times]
    if not val_rows:
        val_rows = train_rows[-max(1, len(train_rows) // 5) :]

    print(
        f"Samples: total={len(rows)} train={len(train_rows)} val={len(val_rows)}",
        flush=True,
    )

    counts = np.bincount([CLASSES.index(r["label"]) for r in train_rows], minlength=len(CLASSES))
    weights = torch.as_tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32)

    train_loader = DataLoader(
        ChartDataset(dataset_dir, train_rows, image_size=image_size, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ChartDataset(dataset_dir, val_rows, image_size=image_size),
        batch_size=max(8, batch_size),
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    model = ChartCNN(num_classes=len(CLASSES), base_channels=base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    best_bal = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        preds: list[int] = []
        truths: list[int] = []
        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(images.to(device))
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                truths.extend(labels.tolist())

        pred_names = [CLASSES[i] for i in preds]
        true_names = [CLASSES[i] for i in truths]
        acc = float(np.mean(np.asarray(preds) == np.asarray(truths))) if preds else 0.0
        bal = float(balanced_accuracy_score(true_names, pred_names)) if preds else 0.0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs}  loss={np.mean(losses):.4f}  "
            f"val_acc={acc:.3f}  val_bal={bal:.3f}  lr={lr_now:.2e}",
            flush=True,
        )

        if bal > best_bal:
            best_bal = bal
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch} (best was {best_epoch})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            truths.extend(labels.tolist())
    pred_names = [CLASSES[i] for i in preds]
    true_names = [CLASSES[i] for i in truths]
    acc = float(np.mean(np.asarray(preds) == np.asarray(truths))) if preds else 0.0
    bal = float(balanced_accuracy_score(true_names, pred_names)) if preds else 0.0
    report = classification_report(
        true_names, pred_names, labels=list(CLASSES), output_dict=True, zero_division=0
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "classes": list(CLASSES),
            "image_size": [image_size, image_size],
            "base_channels": base_channels,
            "model_type": "chart_cnn_residual",
            "best_epoch": best_epoch,
            "balanced_accuracy": bal,
        },
        output,
    )
    metrics = {
        "model_type": "chart_cnn_residual",
        "architecture": f"ChartCNN residual (base_channels={base_channels})",
        "image_size": [image_size, image_size],
        "accuracy": acc,
        "balanced_accuracy": bal,
        "classification_report": report,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "best_epoch": best_epoch,
        "total_epochs_run": epoch,
        "chronological_split": True,
        "device": str(device),
    }
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model → {output}", flush=True)
    return {"ok": True, "model": str(output), "metrics": str(output.with_suffix(".metrics.json")), **metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "image_classifier" / "EURUSD_15m")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "store" / "image_classifier_cnn.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=96)
    args = parser.parse_args()
    print(
        json.dumps(
            train(
                args.dataset,
                args.output,
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                lr=args.lr,
                image_size=args.image_size,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
