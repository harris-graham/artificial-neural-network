"""Central configuration. Every tunable value lives here."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Hyperparameters and runtime options, overridable via ``LF_*`` env vars."""

    model_config = SettingsConfigDict(env_prefix="LF_")

    # Data
    initial_value: float = 0.1
    sequence_length: int = 500
    train_size: int = 400
    window_size: int = 10

    # Model
    hidden_size: int = 64

    # Training
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    seed: int = 42

    # API
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
