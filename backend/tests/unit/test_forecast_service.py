import pytest

from logistic_forecaster.config import Settings
from logistic_forecaster.services.forecast_service import ForecastService


def test_run_returns_aligned_result(fast_settings: Settings) -> None:
    result = ForecastService(fast_settings).run(4.0, 3)
    assert len(result.actual) == len(result.predicted) == 3
    assert result.mse >= 0
    assert len(result.loss_history) == fast_settings.epochs


def test_model_is_cached_per_a(fast_settings: Settings) -> None:
    service = ForecastService(fast_settings)
    epochs: list[int] = []
    service.run(2.0, 3, lambda e, _l: epochs.append(e))
    service.run(2.0, 10, lambda e, _l: epochs.append(e))
    assert len(epochs) == fast_settings.epochs  # second run did not retrain


def test_rejects_horizon_beyond_held_out_data(fast_settings: Settings) -> None:
    with pytest.raises(ValueError):
        ForecastService(fast_settings).run(4.0, 1000)
