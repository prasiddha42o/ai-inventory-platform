# AI Inventory Intelligence & Decision Support Platform

An AI-driven decision support system that turns raw sales, promotion, and operational
data into concrete inventory actions — reorder points, purchase quantities, and
stockout risk — instead of just storing it.

Traditional inventory systems are passive record-keepers. This platform is designed to
be active: it forecasts demand with multiple competing models, explains *why* a
forecast looks the way it does (SHAP), turns that forecast into a safety-stock/ROP/ROQ
recommendation, and lets a manager stress-test "what if price drops 10%?" scenarios in
real time.

## Modules

| Module | Responsibility |
|---|---|
| **Demand Forecasting** | Benchmarks Linear Regression, Random Forest, XGBoost, Prophet, and a PyTorch LSTM across 7/30/90-day horizons with rolling time-series CV. |
| **Inventory Optimisation** | Converts forecasts into Safety Stock, Reorder Point, and Recommended Order Quantity, plus a 4-tier stockout risk classification. |
| **Explainable AI** | SHAP-based decomposition of each forecast into human-readable business drivers (promo, price, holiday, seasonality). |
| **Scenario Simulation** | Real-time "what-if" parameter sweeps (price, lead time, promo) without touching historical data. |

## Architecture

```
Next.js (App Router) ──REST/WS──▶ FastAPI Gateway ──┬─▶ PostgreSQL (CRUD, auth)
                                                      └─▶ Redis ──▶ Celery Worker
                                                                       │
                                                    ┌──────────────────┼──────────────────┐
                                                    ▼                  ▼                  ▼
                                             Feature Store     Model Training Hub    MLflow Registry
                                                    └──────────────────┼──────────────────┘
                                                                       ▼
                                                          Inference + XAI Engine (SHAP)
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full breakdown.

## Repo layout

```
backend/    FastAPI service, ML pipeline, Celery workers, tests
frontend/   Next.js dashboard (TypeScript, Tailwind, shadcn/ui, Recharts)
docs/       Architecture notes, roadmap
.github/    CI workflows
```

## Getting started

```bash
cp backend/.env.example backend/.env
docker compose up --build
```

- API: http://localhost:8000/docs
- App: http://localhost:3000
- MLflow: http://localhost:5001 (mapped off 5000 to dodge macOS AirPlay Receiver)

See [`backend/README.md`](backend/README.md) and [`frontend/README.md`](frontend/README.md)
for service-specific setup and running things outside Docker.

## Status

Actively developed reference implementation — see [`docs/ROADMAP.md`](docs/ROADMAP.md)
for what's shipped vs. planned.

## License

MIT — see [LICENSE](LICENSE).
