/**
 * Phase 4 — Model Lab
 * Feature importance, champion vs challenger, drift, forecast status + image classifier train.
 */
import { useEffect, useState } from "react";
import { Brain, Loader2, Upload, RefreshCw } from "lucide-react";
import { cn } from "./utils";
import * as api from "./api";
import type { MlStatus } from "./types";
import ImageClassifierPanel from "./ImageClassifierPanel";

interface LabData {
  health?: string;
  n_samples?: number;
  feature_importance?: Array<{ feature: string; importance: number }>;
  champion?: { version?: string; metrics?: Record<string, number> };
  challenger?: { version?: string; metrics?: Record<string, number> } | null;
  message?: string;
}

export default function ModelLabPage() {
  const [lab, setLab] = useState<LabData | null>(null);
  const [mlStatus, setMlStatus] = useState<MlStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [importMsg, setImportMsg] = useState<{ ok: boolean; message: string } | null>(null);
  const [retraining, setRetraining] = useState(false);

  const reloadLab = async () => {
    try {
      setLab(await api.fetchModelLab());
    } catch {
      /* ignore */
    }
  };

  const runRetrain = async () => {
    setRetraining(true);
    setImportMsg(null);
    try {
      const r = await api.retrainMl();
      const n = r.n_samples ?? (r as any).n_train;
      setImportMsg({
        ok: r.ok !== false,
        message:
          r.ok === false
            ? String(r.reason || "Retrain failed")
            : `Retrain complete${n != null ? ` · ${n} samples` : ""}`,
      });
      await reloadLab();
    } catch (e: any) {
      setImportMsg({ ok: false, message: e?.message || "Retrain failed" });
    } finally {
      setRetraining(false);
    }
  };

  const onImportFile = async (file: File | null) => {
    if (!file) return;
    setImporting(true);
    setImportMsg(null);
    try {
      const r = await api.importLabels(file, true);
      const n = r.imported ?? 0;
      const skipped = r.skipped ?? 0;
      const samples = r.retrain?.n_samples;
      setImportMsg({
        ok: !!r.ok,
        message: r.ok
          ? `Imported ${n} labels (${skipped} skipped)${samples != null ? ` · model now ${samples} samples` : " · retrained"}`
          : String(r.reason || "Import failed"),
      });
      await reloadLab();
    } catch (e: any) {
      setImportMsg({ ok: false, message: e?.message || "Upload failed" });
    } finally {
      setImporting(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const data = await api.fetchModelLab();
        if (!cancelled) setLab(data);
      } catch (e: any) {
        if (!cancelled) setError(e?.message || "Failed to load model lab");
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const refreshStatus = async () => {
      try {
        const status = await api.fetchMlStatus();
        if (!cancelled) setMlStatus(status);
      } catch (e: any) {
        if (!cancelled) {
          setMlStatus({
            health: "unavailable",
            available: false,
            message: e?.message || "Could not load ML status.",
          });
        }
      }
    };
    void refreshStatus();
    const id = window.setInterval(() => void refreshStatus(), 5000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);

  const mlBusy = retraining || !!mlStatus?.training || !!mlStatus?.factory_generating;
  const mlState = !mlStatus
    ? "Checking status"
    : mlStatus.training || retraining
      ? "Training model"
      : mlStatus.factory_generating
        ? "Preparing historical labels"
        : mlStatus.available === false
          ? "Unavailable"
          : mlStatus.trained === false
            ? "Awaiting labels"
            : "Ready";

  return (
    <div className="page-root flex h-full min-h-0 flex-col overflow-hidden">
      <div className="flex items-center gap-2 border-b border-tv-border bg-tv-panel px-3 py-2">
        <Brain className="h-4 w-4 text-tv-blue" />
        <h2 className="text-desk font-semibold">Model Lab</h2>
        <span className="text-micro text-tv-muted">importance · champion · image classifier</span>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-3 space-y-4">
        <div className="rounded-xl border border-tv-border bg-tv-panel p-4">
          <div className="mb-2 flex items-center gap-2">
            {mlBusy || !mlStatus ? (
              <Loader2 className="h-4 w-4 animate-spin text-tv-blue" />
            ) : (
              <Brain className={cn("h-4 w-4", mlStatus.available === false ? "text-tv-red" : "text-tv-blue")} />
            )}
            <h3 className="text-desk font-semibold">ML readiness</h3>
            <span className={cn("ml-auto text-caption font-medium", mlBusy ? "text-tv-blue" : "text-tv-muted")}>
              {mlState}
            </span>
          </div>
          <p className="text-caption text-tv-muted">{mlStatus?.message || "The learner is ready."}</p>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-micro text-tv-dim">
            <span>Trained samples: <span className="tv-mono">{mlStatus?.n_samples ?? "—"}</span></span>
          </div>
        </div>

        <ImageClassifierPanel />

        <div className="rounded-xl border border-tv-border bg-tv-panel p-4">
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <Upload className="h-4 w-4 text-tv-blue" />
            <h3 className="text-desk font-semibold">Feed labels · force retrain</h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-tv-border bg-tv-panel-2 px-2.5 py-1.5 text-caption font-medium hover:bg-tv-hover">
              <Upload className="h-3.5 w-3.5" />
              {importing ? "Importing…" : "Upload zip / csv / json"}
              <input
                type="file"
                accept=".zip,.csv,.json,.jsonl,.ndjson,application/zip,text/csv,application/json"
                className="hidden"
                disabled={importing || retraining}
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  e.target.value = "";
                  void onImportFile(f);
                }}
              />
            </label>
            <button
              type="button"
              onClick={() => void runRetrain()}
              disabled={importing || retraining}
              className="inline-flex items-center gap-1.5 rounded-lg border border-tv-border bg-tv-panel-2 px-2.5 py-1.5 text-caption font-medium hover:bg-tv-hover disabled:opacity-50"
            >
              {(importing || retraining) && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <RefreshCw className="h-3.5 w-3.5" />
              Force retrain
            </button>
          </div>
          {importMsg && (
            <p className={cn("mt-2 text-caption", importMsg.ok ? "text-tv-green" : "text-tv-red")}>
              {importMsg.message}
            </p>
          )}
        </div>

        {loading && (
          <div className="flex items-center gap-2 text-tv-muted">
            <Loader2 className="h-4 w-4 animate-spin" /> Loading…
          </div>
        )}
        {error && <p className="text-caption text-tv-red">{error}</p>}

        <div className="rounded-xl border border-tv-border bg-tv-panel p-3">
          <div className="text-micro font-semibold uppercase tracking-wider text-tv-dim">Champion</div>
          <div className="mt-2 text-caption">
            Version <span className="tv-mono">{lab?.champion?.version ?? lab?.health ?? "—"}</span>
            <div>Samples <span className="tv-mono">{lab?.n_samples ?? "—"}</span></div>
          </div>
        </div>
      </div>
    </div>
  );
}
