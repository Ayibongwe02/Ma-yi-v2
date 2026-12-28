/**
 * Client for the Ma-yi Python FastAPI backend.
 * Falls back to demo-data when the backend is unreachable.
 */
import type {
  Candle,
  ExitValidationReport,
  LiveCommand,
  LiveStatus,
  MlStatus,
  Order,
  PairBias,
  Signal,
  Stats,
} from "./types";

const API_BASE = (typeof import.meta !== "undefined" && (import.meta as any).env?.VITE_API_BASE) || "";

async function getJSON<T>(path: string, params?: Record<string, string | number | boolean | undefined>): Promise<T> {
  const url = new URL(path, API_BASE || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000"));
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null) url.searchParams.set(k, String(v));
    }
  }
  const res = await fetch(url.toString(), {
    headers: { Accept: "application/json" },
    signal: AbortSignal.timeout(25_000),
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${path}`);
  return res.json() as Promise<T>;
}

async function postJSON<T>(path: string, body?: unknown, timeoutMs = 60_000): Promise<T> {
  const url = new URL(path, API_BASE || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000"));
  const res = await fetch(url.toString(), {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": "application/json" },
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${path}`);
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<{ status: string; [k: string]: unknown }> {
  return getJSON("/api/health");
}

export async function fetchLiveCommand(): Promise<LiveCommand> {
  return getJSON("/api/live-command");
}

export async function fetchSignals(params?: {
  limit?: number;
  pair?: string;
  min_score?: number;
}): Promise<Signal[]> {
  const data = await getJSON<Signal[] | { signals: Signal[] }>("/api/signals", params as any);
  return Array.isArray(data) ? data : data.signals ?? [];
}

export async function fetchStats(): Promise<Stats> {
  return getJSON("/api/stats");
}

export async function fetchPairBias(): Promise<PairBias[]> {
  const data = await getJSON<PairBias[] | { pairs: PairBias[] }>("/api/pair-bias");
  return Array.isArray(data) ? data : (data as any).pairs ?? [];
}

export async function fetchMlStatus(): Promise<MlStatus> {
  return getJSON("/api/ml/status");
}

export async function fetchOrders(limit = 50): Promise<Order[]> {
  const data = await getJSON<Order[] | { orders: Order[] }>("/api/orders", { limit });
  return Array.isArray(data) ? data : (data as any).orders ?? [];
}

export async function fetchEngineLog(lines = 100): Promise<string[]> {
  const data = await getJSON<string[] | { lines: string[] }>("/api/engine-log", { lines });
  return Array.isArray(data) ? data : (data as any).lines ?? [];
}

export async function triggerScan(body?: {
  pair?: string;
  timeframe?: string;
  mode?: string;
  refresh_bias?: boolean;
}) {
  return postJSON("/api/scan", { mode: "live", refresh_bias: true, force: true, ...(body ?? {}) }, 630_000);
}

export async function setKillSwitch(enabled: boolean) {
  return postJSON("/api/kill-switch", { enabled });
}

export async function fetchKillSwitch(): Promise<{ enabled: boolean }> {
  return getJSON("/api/kill-switch");
}

export async function fetchCandles(pair: string, timeframe = "1h", limit = 140): Promise<Candle[]> {
  const encoded = encodeURIComponent(pair);
  const data = await getJSON<Candle[] | { candles: Candle[] }>(`/api/candles/${encoded}`, { timeframe, limit });
  const rows = Array.isArray(data) ? data : (data as any).candles ?? [];
  return rows.map((r: any) => ({
    t: r.t ?? r.time ?? r.datetime ?? r.date ?? "",
    o: Number(r.o ?? r.open),
    h: Number(r.h ?? r.high),
    l: Number(r.l ?? r.low),
    c: Number(r.c ?? r.close),
    v: Number(r.v ?? r.volume ?? 0),
  }));
}

export async function fetchMlInsights() {
  return getJSON("/api/ml/insights");
}

export async function fetchLiveStatus(signalId: number, refresh = true): Promise<LiveStatus> {
  return getJSON(`/api/signals/${signalId}/live-status`, { refresh });
}

export async function fetchMonitorOpen(params?: { refresh?: boolean; limit?: number }): Promise<any> {
  return getJSON("/api/monitor/open", { refresh: params?.refresh ?? false, limit: params?.limit ?? 40 });
}

export async function fetchMonitorIdeas(params?: { hours?: number; limit?: number }): Promise<any> {
  return getJSON("/api/monitor/ideas", { hours: params?.hours ?? 4, limit: params?.limit ?? 40 });
}

export async function fetchMonitorValidation(): Promise<ExitValidationReport> {
  return getJSON("/api/monitor/validation");
}

export async function refreshOpenMonitors(limit = 40) {
  const url = new URL("/api/monitor/refresh", API_BASE || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000"));
  url.searchParams.set("limit", String(limit));
  const res = await fetch(url.toString(), { method: "POST", headers: { Accept: "application/json" }, signal: AbortSignal.timeout(60_000) });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

export async function probeBackend(): Promise<boolean> {
  try { await fetchHealth(); return true; } catch { return false; }
}

export async function fetchAlerts(since?: string): Promise<any> {
  return getJSON("/api/alerts", since ? { since } : undefined);
}

export async function ackAlert(id: string): Promise<any> {
  return postJSON(`/api/alerts/${encodeURIComponent(id)}/ack`, {});
}

export async function fetchPerformanceSummary(): Promise<any> {
  return getJSON("/api/performance/summary");
}

export async function testForecaster() {
  return postJSON("/api/forecast/test", undefined, 300_000);
}

export async function evaluateForecaster() {
  return postJSON("/api/forecast/ablation", undefined, 300_000);
}

export async function retrainMl(): Promise<any> {
  return postJSON("/api/ml/retrain", undefined, 180_000);
}

export async function importLabels(file: File, retrain = true) {
  const url = new URL("/api/ml/import-labels", API_BASE || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000"));
  url.searchParams.set("retrain", retrain ? "true" : "false");
  const body = new FormData();
  body.append("file", file);
  const res = await fetch(url.toString(), { method: "POST", body, signal: AbortSignal.timeout(180_000) });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j?.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export async function fetchModelLab(): Promise<any> {
  return getJSON("/api/model/lab");
}

export async function analyzeImage(file: File) {
  const url = new URL("/api/image/analyze", API_BASE || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000"));
  const body = new FormData();
  body.append("file", file);
  const res = await fetch(url.toString(), { method: "POST", body, signal: AbortSignal.timeout(30_000) });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j?.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(detail);
  }
  return res.json();
}

/** Image classifier status: model loaded? dataset size? training job? */
export async function fetchImageClassifierStatus(): Promise<{
  ok: boolean;
  model?: { loaded?: boolean; ok?: boolean; balanced_accuracy?: number; image_size?: number; error?: string; hint?: string; [k: string]: unknown };
  dataset?: { path?: string; exists?: boolean; n_samples?: number };
  training?: { state?: string; message?: string; started_at?: string | null; finished_at?: string | null; result?: Record<string, unknown> | null; error?: string | null };
}> {
  return getJSON("/api/image-classifier/status");
}

/** Start ChartCNN training in the background. */
export async function trainImageClassifier(body?: {
  epochs?: number; patience?: number; batch_size?: number; image_size?: number; dataset?: string;
}): Promise<{ ok: boolean; accepted?: boolean; training?: { state?: string; message?: string }; detail?: string }> {
  return postJSON("/api/image-classifier/train", body ?? {}, 30_000);
}

export async function fetchRisk(): Promise<any> {
  return getJSON("/api/risk");
}

export async function fetchCalendar(): Promise<any> {
  return getJSON("/api/calendar");
}
