# Logistic-map forecaster

Trains an LSTM on the logistic map `x(n+1) = A·x(n)·(1−x(n))` and forecasts the held-out
values 3, 10 or 20 steps ahead, recursively. The UI is in French.

- **Backend** (`backend/`): Python, PyTorch, FastAPI, managed with [uv](https://docs.astral.sh/uv/).
- **Frontend** (`frontend/`): React 19, TypeScript, Vite, TanStack Query, Recharts, managed with pnpm.

## Run

```bash
# terminal 1
cd backend && uv sync && uv run uvicorn logistic_forecaster.api.app:create_app --factory --port 8000

# terminal 2
cd frontend && pnpm install && pnpm dev     # http://localhost:5173
```

Hyperparameters live in `backend/src/logistic_forecaster/config.py` and can be overridden with
`LF_*` environment variables (for example `LF_EPOCHS=20`).

## Check

```bash
cd backend  && uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest
cd frontend && pnpm lint && pnpm typecheck && pnpm test && pnpm e2e
```

After changing API models, regenerate the frontend types:

```bash
cd backend  && uv run python -c "import json; from logistic_forecaster.api.app import create_app; print(json.dumps(create_app().openapi()))" > ../frontend/openapi.json
cd frontend && pnpm gen:api
```

## Architecture

| Layer                    | Role                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| `domain/`                | Pure logistic-map math, no dependencies on ML or HTTP.                  |
| `ml/`                    | Windowing, LSTM model, training loop, recursive forecast.               |
| `services/`              | Orchestration, model cache per `A`, background jobs with progress.      |
| `api/`                   | FastAPI app factory, schemas, routes; progress streamed over SSE.       |
| `frontend/src/features/` | Controls, table and chart components, plus the `useForecastRun` hook.   |
| `frontend/src/api/`      | Fetch/SSE client and types generated from the backend's OpenAPI schema. |
