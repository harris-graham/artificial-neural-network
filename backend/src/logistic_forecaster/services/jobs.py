"""In-memory background jobs with progress events, consumed by the SSE endpoint."""

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from logistic_forecaster.services.forecast_service import ForecastService


@dataclass
class Job:
    id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False


class JobManager:
    def __init__(self, service: ForecastService, total_epochs: int) -> None:
        self._service = service
        self._total_epochs = total_epochs
        self._jobs: dict[str, Job] = {}

    def start(self, a: float, horizon: int) -> Job:
        job = Job(id=uuid.uuid4().hex)
        self._jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, a, horizon), daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def _run(self, job: Job, a: float, horizon: int) -> None:
        def on_epoch(epoch: int, loss: float) -> None:
            job.events.append(
                {"type": "progress", "epoch": epoch, "total": self._total_epochs, "loss": loss}
            )

        try:
            result = self._service.run(a, horizon, on_epoch)
            job.events.append(
                {
                    "type": "result",
                    "a": result.a,
                    "horizon": result.horizon,
                    "actual": result.actual,
                    "predicted": result.predicted,
                    "mse": result.mse,
                }
            )
        except Exception as exc:
            job.events.append({"type": "error", "message": str(exc)})
        finally:
            job.finished = True
