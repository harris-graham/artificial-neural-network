"""FastAPI application factory."""

from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from logistic_forecaster.api.routes import router
from logistic_forecaster.api.schemas import EVENT_MODELS
from logistic_forecaster.config import Settings, get_settings
from logistic_forecaster.services.forecast_service import ForecastService
from logistic_forecaster.services.jobs import JobManager


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Logistic forecaster")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.jobs = JobManager(ForecastService(settings), settings.epochs)
    app.include_router(router)
    app.openapi = lambda: _openapi_with_events(app)  # type: ignore[method-assign]
    return app


def _openapi_with_events(app: FastAPI) -> dict[str, Any]:
    """Add the SSE event models to the OpenAPI schema so the frontend can generate types."""
    if app.openapi_schema is None:
        from fastapi.openapi.utils import get_openapi

        schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        for model in EVENT_MODELS:
            definition = model.model_json_schema(ref_template="#/components/schemas/{model}")
            components[model.__name__] = definition
        app.openapi_schema = schema
    return app.openapi_schema
