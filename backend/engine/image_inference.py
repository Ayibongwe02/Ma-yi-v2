"""Load a trained ChartCNN and run inference on chart images or OHLC windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from engine.image_classifier_model import CLASSES, ChartCNN

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "data" / "store" / "image_classifier_cnn.pt"


def _detect_base_channels(state_dict: dict) -> int:
    for key in ("stem.0.weight", "features.0.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    return 32


class ImageClassifier:
    def __init__(self, model_path: Path | str | None = None, device: str | None = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: ChartCNN | None = None
        self.classes: tuple[str, ...] = CLASSES
        self.image_size = 96
        self.base_channels = 32
        self.meta: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Image classifier checkpoint not found: {self.model_path}\n"
                "Train one with: python -m engine.train_image_cnn"
            )
        checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.classes = tuple(checkpoint.get("classes", CLASSES))
        size = checkpoint.get("image_size", [96, 96])
        self.image_size = int(size[0]) if isinstance(size, (list, tuple)) else int(size)
        state = checkpoint["state_dict"]
        self.base_channels = int(checkpoint.get("base_channels") or _detect_base_channels(state))
        self.meta = {
            "model_type": checkpoint.get("model_type", "chart_cnn"),
            "best_epoch": checkpoint.get("best_epoch"),
            "balanced_accuracy": checkpoint.get("balanced_accuracy"),
            "base_channels": self.base_channels,
        }
        self.model = ChartCNN(num_classes=len(self.classes), base_channels=self.base_channels)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).contiguous()
        return tensor.to(self.device)

    def predict_image(self, image: Image.Image | Path | str) -> dict[str, Any]:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        tensor = self._preprocess(image)
        assert self.model is not None
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(probs.argmax())
        label = self.classes[idx]
        confidence = float(probs[idx])
        return {
            "label": label,
            "confidence": confidence,
            "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            "model": str(self.model_path),
            **self.meta,
        }

    def predict_ohlc_window(
        self,
        df,
        layout: str = "dark",
        width: int = 960,
        height: int = 540,
    ) -> dict[str, Any]:
        from engine.image_dataset import render_chart
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            path = Path(tmp.name)
            render_chart(df, path, width=width, height=height, layout=layout)
            return self.predict_image(path)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.model is not None,
            "model_path": str(self.model_path),
            "classes": list(self.classes),
            "image_size": self.image_size,
            "base_channels": self.base_channels,
            "device": str(self.device),
            **self.meta,
        }


_classifier: ImageClassifier | None = None


def get_classifier(model_path: Path | str | None = None, force_reload: bool = False) -> ImageClassifier:
    global _classifier
    if _classifier is None or force_reload or (
        model_path and _classifier is not None and str(model_path) != str(_classifier.model_path)
    ):
        _classifier = ImageClassifier(model_path=model_path)
    return _classifier


def predict_chart(image_path: str | Path) -> dict[str, Any]:
    return get_classifier().predict_image(image_path)
