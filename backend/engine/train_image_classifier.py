"""Train a baseline EURUSD 15m image classifier using chronological validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent


def load_dataset(dataset_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    manifest = dataset_dir / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: row["decision_time"])
    features = []
    labels = []
    for row in rows:
        image_path = dataset_dir / row["image"]
        with Image.open(image_path) as image:
            image = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            features.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
        labels.append(row["label"])
    return rows, np.asarray(features, dtype=np.float32), np.asarray(labels)


def train(dataset_dir: Path, output: Path) -> dict:
    rows, features, labels = load_dataset(dataset_dir)
    if len(rows) < 100:
        raise RuntimeError("Need at least 100 samples")
    split = int(len(rows) * 0.8)
    train_features, test_features = features[:split], features[split:]
    train_labels, test_labels = labels[:split], labels[split:]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=500,
            random_state=42,
        ),
    )
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    report = classification_report(test_labels, predictions, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(test_labels, predictions)),
        "classification_report": report,
        "train_samples": int(split),
        "test_samples": int(len(rows) - split),
        "chronological_split": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return {"ok": True, "model": str(output), "metrics": str(metrics_path), **metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "image_classifier" / "EURUSD_15m")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "store" / "image_classifier.joblib")
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.output), indent=2))


if __name__ == "__main__":
    main()
