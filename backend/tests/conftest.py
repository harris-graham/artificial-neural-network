import pytest

from logistic_forecaster.config import Settings


@pytest.fixture
def fast_settings() -> Settings:
    return Settings(epochs=3, hidden_size=8, window_size=5, train_size=100, sequence_length=150)
