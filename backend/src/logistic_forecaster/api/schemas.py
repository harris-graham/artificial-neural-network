"""HTTP request/response and SSE event models."""

from typing import Literal

from pydantic import BaseModel, Field

Horizon = Literal[3, 10, 20]


class ForecastRequest(BaseModel):
    a: float = Field(default=4.0, gt=0, le=4, description="Logistic-map parameter")
    horizon: Horizon = 3


class JobCreated(BaseModel):
    id: str


class ProgressEvent(BaseModel):
    type: Literal["progress"] = "progress"
    epoch: int
    total: int
    loss: float


class ResultEvent(BaseModel):
    type: Literal["result"] = "result"
    a: float
    horizon: int
    actual: list[float]
    predicted: list[float]
    mse: float


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


EVENT_MODELS = (ProgressEvent, ResultEvent, ErrorEvent)
