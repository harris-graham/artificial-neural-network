"""Model training loop."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

EpochCallback = Callable[[int, float], None]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int


def train(
    model: nn.Module,
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    config: TrainingConfig,
    on_epoch: EpochCallback | None = None,
) -> list[float]:
    """Train with Adam + MSE and return the mean loss of each epoch."""
    torch.manual_seed(config.seed)
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()

    model.train()
    history: list[float] = []
    for epoch in range(1, config.epochs + 1):
        total = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
        mean_loss = total / len(dataset)
        history.append(mean_loss)
        if on_epoch is not None:
            on_epoch(epoch, mean_loss)
    return history
