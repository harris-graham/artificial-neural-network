import json

import pytest
from fastapi.testclient import TestClient

from logistic_forecaster.api.app import create_app
from logistic_forecaster.config import Settings


@pytest.fixture
def client(fast_settings: Settings) -> TestClient:
    return TestClient(create_app(fast_settings))


def _events(client: TestClient, job_id: str) -> list[dict[str, object]]:
    with client.stream("GET", f"/api/forecast/{job_id}/events") as response:
        return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


def test_health(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok"}


def test_forecast_streams_progress_then_result(client: TestClient) -> None:
    created = client.post("/api/forecast", json={"a": 4, "horizon": 3})
    assert created.status_code == 202
    events = _events(client, created.json()["id"])
    assert [e["type"] for e in events[:-1]] == ["progress"] * 3
    assert events[-1]["type"] == "result"
    assert len(events[-1]["predicted"]) == 3  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "body", [{"a": 0, "horizon": 3}, {"a": 5, "horizon": 3}, {"a": 2, "horizon": 7}]
)
def test_invalid_request_is_rejected(client: TestClient, body: dict[str, float]) -> None:
    assert client.post("/api/forecast", json=body).status_code == 422


def test_unknown_job_is_404(client: TestClient) -> None:
    assert client.get("/api/forecast/nope/events").status_code == 404


def test_openapi_includes_event_models(client: TestClient) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert {"ProgressEvent", "ResultEvent", "ErrorEvent"} <= schemas.keys()
