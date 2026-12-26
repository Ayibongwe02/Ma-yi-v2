# Ma-yi-v2 — Docker launch guide

## One-command start

From the **repo root**:

```bash
git pull origin master

mkdir -p backend/delivery/logs backend/execution/logs backend/data/store backend/backtest/reports

# Optional secrets
cp backend/.env.example .env

# Build image (downloads Python + Node deps + CPU torch) and start
docker compose --profile all up --build -d

# Desk
open http://localhost:8000
curl -sf http://localhost:8000/api/health && echo " OK"
```

**First build** downloads everything into the image (FastAPI, React, scikit-learn, **torch for ChartCNN**, etc.). You do not need `pip` or `npm` on the host.

## What gets installed inside the image

| Layer | Packages |
|-------|----------|
| Node stage | Frontend deps from `package-lock.json` |
| Python stage | `requirements-frozen.txt` + **CPU torch** (image classifier) |
| Optional | `chronos-forecasting` if `WITH_FORECAST=true` |

## After launch — train the chart model

1. Open **http://localhost:8000** → **Model Lab**
2. Click **Train chart model**
3. Status updates automatically; scans then attach chart analysis

```bash
curl -X POST http://localhost:8000/api/image-classifier/train \
  -H 'Content-Type: application/json' \
  -d '{"epochs": 40, "patience": 8}'
```

## Commands

| Command | Action |
|---------|--------|
| `docker compose --profile all up --build -d` | Single container (recommended) |
| `docker compose up --build -d` | API + worker split |
| `docker compose logs -f` | Follow logs |
| `docker compose down` | Stop |

## Build image only

```bash
docker build -t mayi-v2:latest .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/backend/delivery/logs:/app/delivery/logs" \
  -v "$(pwd)/backend/data/store:/app/data/store" \
  -e ROLE=all -e EXECUTE_ENABLED=false \
  mayi-v2:latest
```

## From backend/ instead

```bash
cd backend
docker compose --profile all up --build -d
```

See `backend/DOCKER.md` for advanced options.
