"""Train and chronologically validate the ChartCNN image classifier."""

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
    def __init__(self, dataset_dir: Path, rows: list[dict], augment: bool = False) -> None:
        self.dataset_dir = dataset_dir
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(self.dataset_dir / row["image"]) as source:
            image = source.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                pixels = pixels[:, ::-1, :].copy()
            if random.random() < 0.2:
                pixels = np.clip(pixels * random.uniform(0.85, 1.15), 0.0, 1.0)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        return tensor, CLASSES.index(row["label"])


def train(dataset_dir: Path, output: Path, epochs: int = 12) -> dict:
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    manifest = dataset_dir / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["label"] in CLASSES]
    rows.sort(key=lambda row: row["decision_time"])
    unique_times = sorted({row["decision_time"] for row in rows})
    split_time = int(len(unique_times) * 0.8)
    train_times = set(unique_times[:split_time])
    train_rows = [row for row in rows if row["decision_time"] in train_times]
    test_rows = [row for row in rows if row["decision_time"] not in train_times]

    counts = np.bincount([CLASSES.index(row["label"]) for row in train_rows], minlength=len(CLASSES))
    weights = torch.as_tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32)

    train_loader = DataLoader(ChartDataset(dataset_dir, train_rows, augment=True), batch_size=32, shuffle=True)
    test_loader = DataLoader(ChartDataset(dataset_dir, test_rows), batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChartCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    predicted_names = [CLASSES[index] for index in all_predictions]
    label_names = [CLASSES[index] for index in all_labels]
    report = classification_report(label_names, predicted_names, labels=list(CLASSES), output_dict=True, zero_division=0)
    metrics = {
        "model_type": "chart_cnn",
        "accuracy": float(np.mean(np.asarray(all_predictions) == np.asarray(all_labels))),
        "balanced_accuracy": float(balanced_accuracy_score(label_names, predicted_names)),
        "classification_report": report,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "chronological_split": True,
        "leakage_guard": "all layouts for a decision_time assigned to one split",
        "device": str(device),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "classes": list(CLASSES),
        "image_size": [96, 96],
    }, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"ok": True, "model": str(output), "metrics": str(output.with_suffix(".metrics.json")), **metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "image_classifier" / "EURUSD_15m")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "store" / "image_classifier_cnn.pt")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.output, args.epochs), indent=2))


if __name__ == "__main__":
    main()
