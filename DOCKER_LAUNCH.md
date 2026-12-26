# Ma-yi-v2 — Docker launch guide

## One-command start (recommended)

From the **repo root** (`Ma-yi-v2/`):

```bash
# 1. Create host folders for persistent data
mkdir -p backend/delivery/logs backend/execution/logs backend/data/store backend/backtest/reports

# 2. (Optional) secrets
cp backend/.env.example .env
# edit .env if you have Telegram / OANDA / Twelve Data keys

# 3. Build & run as a single container
docker compose --profile all up --build -d

# 4. Open the desk
# http://localhost:8000
curl -sf http://localhost:8000/api/health && echo " OK"
```

## Production-style (API + worker)

```bash
docker compose up --build -d
```

- **api** — SPA + REST on port 8000  
- **worker** — auto-scan, ML retrain, alerts  

## Useful commands

| Command | What it does |
|---------|----------------|
| `docker compose logs -f` | Follow logs |
| `docker compose logs -f all` | Logs for single-container profile |
| `docker compose down` | Stop everything |
| `docker compose up --build -d` | Rebuild after code pull |
| `curl http://localhost:8000/api/health` | Health check |

## Train the chart model after launch

1. Open **http://localhost:8000** → **Model Lab**  
2. Click **Train chart model**  
3. Wait for the job to finish (status polls automatically)  
4. Live scans will then attach chart analysis on fired signals  

Or via API:

```bash
curl -X POST http://localhost:8000/api/image-classifier/train \
  -H 'Content-Type: application/json' \
  -d '{"epochs": 40, "patience": 8}'

curl http://localhost:8000/api/image-classifier/status
```

## Build image only (no compose)

```bash
# From repo root
docker build -t mayi-v2:latest .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/backend/delivery/logs:/app/delivery/logs" \
  -v "$(pwd)/backend/data/store:/app/data/store" \
  -e ROLE=all \
  -e EXECUTE_ENABLED=false \
  mayi-v2:latest
```

## Alternative: run from backend/

The original full compose still lives under `backend/`:

```bash
cd backend
docker compose --profile all up --build -d
# → http://localhost:8000
```

See `backend/DOCKER.md` for advanced options (forecast model, Streamlit profile, memory limits).
