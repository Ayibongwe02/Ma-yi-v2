# =============================================================================
# Ma-yi Sentinel — production multi-stage image
# Serves FastAPI + React SPA on a single port (default 8000).
#
# Build from this directory (backend/):
#   docker build -t mayi-sentinel:latest .
#   docker compose up --build
# =============================================================================

# ---------- Stage 1: build React frontend ----------
FROM node:22-slim AS frontend
WORKDIR /fe
# Reproducible: npm ci uses the committed lockfile

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund 2>/dev/null || npm install --no-audit --no-fund

COPY frontend/ ./
# Empty VITE_API_URL → browser uses same origin (FastAPI serves SPA + /api)
ENV VITE_API_URL=
RUN npm run build

# ---------- Stage 2: install Python dependencies ----------
FROM python:3.11-slim AS builder
WORKDIR /build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements-frozen.txt requirements.txt ./
RUN pip install --prefix=/install --no-cache-dir -r requirements-frozen.txt \
    || pip install --prefix=/install --no-cache-dir -r requirements.txt

# CPU torch is always installed (residual ChartCNN image classifier).
# Optional chronos forecast stack only when WITH_FORECAST=true.
ARG WITH_FORECAST=true
RUN pip install --prefix=/install --no-cache-dir "torch==2.7.1+cpu" \
      --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
    && if [ "$WITH_FORECAST" = "true" ]; then \
         pip install --prefix=/install --no-cache-dir chronos-forecasting \
           --index-url https://download.pytorch.org/whl/cpu \
           --extra-index-url https://pypi.org/simple; \
       fi

# ---------- Stage 3: lean runtime image ----------
FROM python:3.11-slim
WORKDIR /app

# Runtime OS deps only; apt lists removed in the same layer
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates tzdata \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

# Application source (backend context)
COPY . .

# Overlay production SPA build
COPY --from=frontend /fe/dist /app/frontend/dist

# Build arg for Phase 7 forecast model (CPU torch + chronos). Enabled by default
# for the production image; pass WITH_FORECAST=false for a lean development build.
ARG WITH_FORECAST=true

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    ROLE=all \
    WORKER_HEAVY=true \
    WITH_FORECAST=${WITH_FORECAST} \
    DATA_SOURCE=yfinance \
    PAIRS=EURUSD=X,GBPUSD=X,^STOXX50E,^DJI \
    TIMEFRAMES=1h,4h \
    RUNNER_MODE=replay \
    AUTO_SCAN_ENABLED=true \
    AUTO_SCAN_INTERVAL_SEC=3600 \
    AUTO_SCAN_MODE=replay \
    AUTO_SCAN_TIMEFRAME=1h \
    AUTO_SCAN_PERIOD=5d \
    MONITOR_INTERVAL_SEC=1800 \
    EXECUTE_ENABLED=false \
    ML_MIN_SAMPLES=8 \
    ML_MIN_NEW_LABELS=2 \
    ML_OVERFIT_GAP=0.22 \
    ML_BOOTSTRAP_MAX_RATIO=1.0 \
    ML_BOOTSTRAP_FLOOR=40 \
    ML_AUTO_RETRAIN=true \
    EXEC_KILL_SWITCH=false \
    ALERT_TICK_SEC=15 \
    ALERT_ARM_ATR=0.75 \
    ALERT_REARM_ATR=1.0 \
    ALERT_ENTER_CHASE_ATR=0.25 \
    ALERT_FEED_MAX_AGE_SEC=120 \
    ALERT_COOLDOWN_SEC=300 \
    OMP_NUM_THREADS=1

RUN mkdir -p delivery/logs execution/logs data/store data/store/ml backtest/reports frontend/dist data/seed \
    && chmod +x start.sh start-react.sh start-stage2.sh start-worker.sh docker-entrypoint.sh 2>/dev/null || true

# Bake seed candle CSVs into the image so the entrypoint can copy them into
# an empty bind-mounted data/store on first boot (immediate /api/candles).
COPY data/store/ data/seed/

# Do NOT switch to a non-root USER here. Compose bind-mounts often land as
# root-owned on the host; entrypoint chmod's the mounts at start.
ENV AUTO_SCAN_ON_START=true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -f "http://127.0.0.1:${PORT}/api/health" || exit 1

ENTRYPOINT ["bash", "docker-entrypoint.sh"]
CMD ["bash", "start-react.sh"]
