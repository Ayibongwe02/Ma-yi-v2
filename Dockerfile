# =============================================================================
# Ma-yi-v2 — build from REPO ROOT
#
#   docker compose --profile all up --build -d
#   open http://localhost:8000
#
# Or:
#   docker build -t mayi-v2:latest .
# =============================================================================

# ---------- Stage 1: build React frontend ----------
FROM node:22-slim AS frontend
WORKDIR /fe

COPY backend/frontend/package.json backend/frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund 2>/dev/null || npm install --no-audit --no-fund

COPY backend/frontend/ ./
ENV VITE_API_URL=
RUN npm run build

# ---------- Stage 2: install Python dependencies ----------
FROM python:3.11-slim AS builder
WORKDIR /build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

COPY backend/requirements-frozen.txt backend/requirements.txt ./
RUN pip install --prefix=/install --no-cache-dir -r requirements-frozen.txt \
    || pip install --prefix=/install --no-cache-dir -r requirements.txt

# CPU torch is required for the residual ChartCNN image classifier.
# Optional chronos forecast stack when WITH_FORECAST=true.
ARG WITH_FORECAST=false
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

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

COPY backend/ ./
COPY --from=frontend /fe/dist /app/frontend/dist

ARG WITH_FORECAST=false

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    ROLE=all \
    WORKER_HEAVY=true \
    WITH_FORECAST=${WITH_FORECAST} \
    DATA_SOURCE=yfinance \
    PAIRS=EURUSD=X \
    TIMEFRAMES=15m \
    RUNNER_MODE=live \
    AUTO_SCAN_ENABLED=true \
    AUTO_SCAN_INTERVAL_SEC=900 \
    AUTO_SCAN_MODE=live \
    AUTO_SCAN_TIMEFRAME=15m \
    AUTO_SCAN_PERIOD=5d \
    AUTO_SCAN_ON_START=true \
    MONITOR_INTERVAL_SEC=300 \
    EXECUTE_ENABLED=false \
    ML_MIN_SAMPLES=8 \
    ML_AUTO_RETRAIN=true \
    EXEC_KILL_SWITCH=false \
    OMP_NUM_THREADS=1

RUN mkdir -p delivery/logs execution/logs data/store data/store/ml backtest/reports frontend/dist data/seed \
    && chmod +x start.sh start-react.sh start-stage2.sh start-worker.sh docker-entrypoint.sh 2>/dev/null || true

# Candle CSVs live on the runtime volume (data/store is not in git).
# data/seed is created above; the entrypoint copies seeds only when they exist.

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f "http://127.0.0.1:${PORT}/api/health" || exit 1

ENTRYPOINT ["bash", "docker-entrypoint.sh"]
CMD ["bash", "start-react.sh"]
