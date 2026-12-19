"""Orchestrates data generation, training and forecasting."""

import threading
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from logistic_forecaster.config import Settings
from logistic_forecaster.domain.logistic_map import generate_sequence
from logistic_forecaster.ml.dataset import make_windows, split_series
from logistic_forecaster.ml.forecast import forecast
from logistic_forecaster.ml.model import LSTMForecaster
from logistic_forecaster.ml.trainer import EpochCallback, TrainingConfig, train


@dataclass(frozen=True)
class ForecastResult:
    a: float
    horizon: int
    actual: list[float]
    predicted: list[float]
    mse: float
    loss_history: list[float]


@dataclass(frozen=True)
class _TrainedModel:
    model: LSTMForecaster
    loss_history: list[float]


class ForecastService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache: dict[float, _TrainedModel] = {}
        self._lock = threading.Lock()

    def run(self, a: float, horizon: int, on_epoch: EpochCallback | None = None) -> ForecastResult:
        series = generate_sequence(a, self._settings.initial_value, self._settings.sequence_length)
        train_part, test_part = split_series(series, self._settings.train_size)
        if horizon > len(test_part):
            raise ValueError(f"horizon must be <= {len(test_part)}, got {horizon}")

        trained = self._get_or_train(a, train_part, on_epoch)
        window = self._settings.window_size
        predicted = forecast(trained.model, train_part[-window:], horizon)
        actual: NDArray[np.float64] = test_part[:horizon]
        return ForecastResult(
            a=a,
            horizon=horizon,
            actual=actual.tolist(),
            predicted=predicted.tolist(),
            mse=float(np.mean((predicted - actual) ** 2)),
            loss_history=trained.loss_history,
        )

    def _get_or_train(
        self, a: float, train_part: NDArray[np.float64], on_epoch: EpochCallback | None
    ) -> _TrainedModel:
        with self._lock:
            cached = self._cache.get(a)
            if cached is not None:
                return cached

            settings = self._settings
            x, y = make_windows(train_part, settings.window_size)
            model = LSTMForecaster(settings.hidden_size)
            config = TrainingConfig(
                epochs=settings.epochs,
                batch_size=settings.batch_size,
                learning_rate=settings.learning_rate,
                seed=settings.seed,
            )
            history = train(model, x, y, config, on_epoch)
            trained = _TrainedModel(model, history)
            self._cache[a] = trained
            return trained
