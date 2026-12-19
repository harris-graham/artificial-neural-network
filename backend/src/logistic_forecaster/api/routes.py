"""HTTP routes."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from logistic_forecaster.api.schemas import (
    ForecastRequest,
    HealthResponse,
    JobCreated,
)
from logistic_forecaster.services.jobs import Job, JobManager

router = APIRouter(prefix="/api")

POLL_INTERVAL_SECONDS = 0.05


def get_jobs(request: Request) -> JobManager:
    jobs: JobManager = request.app.state.jobs
    return jobs


Jobs = Annotated[JobManager, Depends(get_jobs)]


@router.get("/health")
def health() -> HealthResponse:
    return HealthResponse()


@router.post("/forecast", status_code=202)
def start_forecast(body: ForecastRequest, jobs: Jobs) -> JobCreated:
    return JobCreated(id=jobs.start(body.a, body.horizon).id)


async def _stream(job: Job) -> AsyncIterator[str]:
    sent = 0
    while True:
        finished = job.finished  # read before events so no event is missed
        while sent < len(job.events):
            yield f"data: {json.dumps(job.events[sent])}\n\n"
            sent += 1
        if finished:
            return
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


@router.get("/forecast/{job_id}/events")
def forecast_events(job_id: str, jobs: Jobs) -> StreamingResponse:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return StreamingResponse(_stream(job), media_type="text/event-stream")
