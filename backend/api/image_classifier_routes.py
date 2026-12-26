"""Image-classifier endpoints: status, background train, predict."""

from __future__ import annotations

import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from PIL import Image
import io

router = APIRouter(prefix="/api/image-classifier", tags=["image-classifier"])

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "data" / "image_classifier" / "EURUSD_15m"
DEFAULT_OUTPUT = ROOT / "data" / "store" / "image_classifier_cnn.pt"

_job_lock = threading.Lock()
_job: dict[str, Any] = {
    "state": "idle",
    "started_at": None,
    "finished_at": None,
    "message": "No training job yet",
    "result": None,
    "error": None,
    "params": None,
}


class TrainBody(BaseModel):
    dataset: str | None = None
    epochs: int = Field(default=40, ge=1, le=200)
    patience: int = Field(default=8, ge=1, le=50)
    batch_size: int = Field(default=32, ge=4, le=128)
    image_size: int = Field(default=96, ge=32, le=224)
    lr: float = Field(default=1e-3, gt=0, le=0.1)


def _job_snapshot() -> dict[str, Any]:
    with _job_lock:
        return dict(_job)


def _run_train(params: dict[str, Any]) -> None:
    global _job
    try:
        from engine.train_image_cnn import train

        result = train(
            dataset_dir=Path(params["dataset"]),
            output=Path(params["output"]),
            epochs=int(params["epochs"]),
            patience=int(params["patience"]),
            batch_size=int(params["batch_size"]),
            lr=float(params["lr"]),
            image_size=int(params["image_size"]),
        )
        try:
            from engine.image_inference import get_classifier

            get_classifier(model_path=str(params["output"]), force_reload=True)
        except Exception:
            pass

        with _job_lock:
            _job["state"] = "done"
            _job["finished_at"] = datetime.now(timezone.utc).isoformat()
            _job["message"] = (
                f"Training complete · balanced accuracy "
                f"{result.get('balanced_accuracy', 0):.3f} · "
                f"best epoch {result.get('best_epoch', '?')}"
            )
            _job["result"] = {
                k: result[k]
                for k in (
                    "ok", "model", "metrics", "accuracy", "balanced_accuracy",
                    "train_samples", "val_samples", "best_epoch", "device",
                )
                if k in result
            }
            _job["error"] = None
    except Exception as exc:
        with _job_lock:
            _job["state"] = "error"
            _job["finished_at"] = datetime.now(timezone.utc).isoformat()
            _job["message"] = f"Training failed: {exc}"
            _job["error"] = traceback.format_exc()[-2000:]
            _job["result"] = None


@router.get("/status")
def image_classifier_status():
    model_info: dict[str, Any] = {"loaded": False}
    try:
        from engine.image_inference import get_classifier

        model_info = {"ok": True, **get_classifier().status()}
    except FileNotFoundError as exc:
        model_info = {
            "ok": False,
            "loaded": False,
            "error": str(exc),
            "hint": "Use Train in Model Lab or: python -m engine.train_image_cnn",
        }
    except Exception as exc:
        model_info = {"ok": False, "loaded": False, "error": str(exc)}

    dataset_exists = DEFAULT_DATASET.is_dir() and (DEFAULT_DATASET / "manifest.jsonl").is_file()
    n_samples = 0
    if dataset_exists:
        try:
            n_samples = sum(
                1 for line in (DEFAULT_DATASET / "manifest.jsonl").read_text().splitlines() if line.strip()
            )
        except Exception:
            pass

    return {
        "ok": True,
        "model": model_info,
        "dataset": {"path": str(DEFAULT_DATASET), "exists": dataset_exists, "n_samples": n_samples},
        "training": _job_snapshot(),
    }


@router.post("/train")
def train_image_classifier(body: TrainBody | None = None):
    body = body or TrainBody()
    with _job_lock:
        if _job["state"] == "running":
            raise HTTPException(status_code=409, detail="Training already in progress")

        dataset = Path(body.dataset) if body.dataset else DEFAULT_DATASET
        if not dataset.is_absolute():
            dataset = (ROOT / dataset).resolve()
        if not (dataset / "manifest.jsonl").is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Dataset manifest not found: {dataset / 'manifest.jsonl'}",
            )

        params = {
            "dataset": str(dataset),
            "output": str(DEFAULT_OUTPUT),
            "epochs": body.epochs,
            "patience": body.patience,
            "batch_size": body.batch_size,
            "image_size": body.image_size,
            "lr": body.lr,
        }
        _job["state"] = "running"
        _job["started_at"] = datetime.now(timezone.utc).isoformat()
        _job["finished_at"] = None
        _job["message"] = f"Training started · {body.epochs} epochs max · {dataset.name}"
        _job["result"] = None
        _job["error"] = None
        _job["params"] = params

    threading.Thread(target=_run_train, args=(params,), daemon=True, name="image-cnn-train").start()
    return {"ok": True, "accepted": True, "training": _job_snapshot()}


@router.post("/predict")
async def predict_chart_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Expected an image file")
    try:
        from engine.image_inference import get_classifier

        data = await file.read()
        image = Image.open(io.BytesIO(data))
        result = get_classifier().predict_image(image)
        return {"ok": True, **result}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
