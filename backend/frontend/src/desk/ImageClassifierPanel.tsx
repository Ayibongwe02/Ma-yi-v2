/**
 * Image classifier card for Model Lab: train + upload + status.
 */
import { useEffect, useState } from "react";
import { Loader2, Upload, RefreshCw } from "lucide-react";
import { cn } from "./utils";
import * as api from "./api";

export default function ImageClassifierPanel() {
  const [imageUploading, setImageUploading] = useState(false);
  const [imageTraining, setImageTraining] = useState(false);
  const [trainMsg, setTrainMsg] = useState<{ ok: boolean; message: string } | null>(null);
  const [imgStatus, setImgStatus] = useState<Awaited<
    ReturnType<typeof api.fetchImageClassifierStatus>
  > | null>(null);
  const [imageResult, setImageResult] = useState<{
    ok: boolean;
    available: boolean;
    state: string;
    message: string;
    filename?: string;
    width?: number;
    height?: number;
  } | null>(null);

  const refreshImgStatus = async () => {
    try {
      setImgStatus(await api.fetchImageClassifierStatus());
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        const s = await api.fetchImageClassifierStatus();
        if (!cancelled) setImgStatus(s);
      } catch {
        /* ignore */
      }
    };
    void tick();
    const id = window.setInterval(() => void tick(), 4000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);

  const runImageTrain = async () => {
    setImageTraining(true);
    setTrainMsg(null);
    try {
      const r = await api.trainImageClassifier({ epochs: 40, patience: 8 });
      setTrainMsg({
        ok: r.ok !== false,
        message:
          r.training?.message ||
          (r.ok ? "Training started in the background" : "Train request failed"),
      });
      await refreshImgStatus();
    } catch (e: any) {
      setTrainMsg({ ok: false, message: e?.message || "Train request failed" });
    } finally {
      setImageTraining(false);
    }
  };

  const onAnalyzeImage = async (file: File | null) => {
    if (!file) return;
    setImageUploading(true);
    setImageResult(null);
    try {
      setImageResult(await api.analyzeImage(file));
    } catch (e: any) {
      setImageResult({
        ok: false,
        available: false,
        state: "upload_failed",
        message: e?.message || "Image upload failed",
      });
    } finally {
      setImageUploading(false);
    }
  };

  const training = imageTraining || imgStatus?.training?.state === "running";

  return (
    <div className="rounded-xl border border-tv-border bg-tv-panel p-4">
      <div className="mb-2 flex items-center gap-2">
        <Upload className="h-4 w-4 text-tv-blue" />
        <h3 className="text-desk font-semibold">Image classifier</h3>
        <span className="text-micro text-tv-muted">ChartCNN · EURUSD 15m</span>
      </div>
      <p className="mb-3 text-caption text-tv-muted leading-relaxed">
        Train the residual chart model from the generated dataset, then upload a screenshot to
        validate predictions. Training runs in the background on the server.
      </p>
      <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-micro text-tv-dim">
        <span>
          Dataset:{" "}
          <span className="tv-mono">
            {imgStatus?.dataset?.exists
              ? `${imgStatus.dataset.n_samples ?? 0} samples`
              : "not found"}
          </span>
        </span>
        <span>
          Model:{" "}
          <span className="tv-mono">
            {imgStatus?.model?.loaded
              ? `loaded${
                  imgStatus.model.balanced_accuracy != null
                    ? ` · bal ${(Number(imgStatus.model.balanced_accuracy) * 100).toFixed(0)}%`
                    : ""
                }`
              : "not trained"}
          </span>
        </span>
        <span>
          Job: <span className="tv-mono">{imgStatus?.training?.state ?? "idle"}</span>
        </span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => void runImageTrain()}
          disabled={training}
          className="inline-flex items-center gap-1.5 rounded-lg border border-tv-border bg-tv-panel-2 px-2.5 py-1.5 text-caption font-medium hover:bg-tv-hover disabled:opacity-50"
        >
          {training && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          <RefreshCw className="h-3.5 w-3.5" />
          {training ? "Training…" : "Train chart model"}
        </button>
        <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-tv-border bg-tv-panel-2 px-2.5 py-1.5 text-caption font-medium hover:bg-tv-hover">
          <Upload className="h-3.5 w-3.5" />
          {imageUploading ? "Uploading…" : "Upload chart image"}
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            disabled={imageUploading}
            onChange={(e) => {
              const file = e.target.files?.[0] ?? null;
              e.target.value = "";
              void onAnalyzeImage(file);
            }}
          />
        </label>
      </div>
      {(trainMsg || imgStatus?.training?.message) && (
        <p
          className={cn(
            "mt-2 text-caption",
            trainMsg?.ok === false || imgStatus?.training?.state === "error"
              ? "text-tv-red"
              : imgStatus?.training?.state === "done" || trainMsg?.ok
                ? "text-tv-green"
                : "text-tv-muted"
          )}
        >
          {trainMsg?.message || imgStatus?.training?.message}
        </p>
      )}
      {imageResult && (
        <p className={cn("mt-2 text-caption", imageResult.available ? "text-tv-green" : "text-tv-muted")}>
          {imageResult.message}
          {imageResult.filename && imageResult.width && imageResult.height
            ? ` (${imageResult.filename}, ${imageResult.width}×${imageResult.height})`
            : ""}
        </p>
      )}
    </div>
  );
}
