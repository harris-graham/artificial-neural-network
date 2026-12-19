import numpy as np
import pytest
import torch

from logistic_forecaster.ml.forecast import forecast
from logistic_forecaster.ml.model import LSTMForecaster
from logistic_forecaster.ml.trainer import TrainingConfig, train

CONFIG = TrainingConfig(epochs=5, batch_size=8, learning_rate=1e-2, seed=0)


def test_model_output_shape() -> None:
    out = LSTMForecaster(8)(torch.zeros(4, 6, 1))
    assert out.shape == (4, 1)


def test_training_reduces_loss_and_reports_epochs() -> None:
    x = np.random.default_rng(0).random((64, 5, 1)).astype(np.float32)
    y = x.mean(axis=1)
    seen: list[int] = []
    history = train(LSTMForecaster(8), x, y, CONFIG, lambda epoch, _loss: seen.append(epoch))
    assert seen == [1, 2, 3, 4, 5]
    assert history[-1] < history[0]


def test_training_is_deterministic() -> None:
    x = np.random.default_rng(1).random((32, 5, 1)).astype(np.float32)
    y = x.mean(axis=1)
    torch.manual_seed(0)
    first = train(LSTMForecaster(8), x, y, CONFIG)
    torch.manual_seed(0)
    second = train(LSTMForecaster(8), x, y, CONFIG)
    assert first == second


def test_forecast_length_and_validation() -> None:
    model = LSTMForecaster(8)
    assert forecast(model, np.full(5, 0.3), 4).shape == (4,)
    with pytest.raises(ValueError):
        forecast(model, np.full(5, 0.3), 0)
