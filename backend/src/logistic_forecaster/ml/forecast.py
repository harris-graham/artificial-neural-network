"""Recursive multi-step forecasting."""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn


def forecast(model: nn.Module, history: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
    """Predict ``horizon`` values after ``history``, feeding each prediction back as input.

    ``history`` must already have length ``window_size`` (the model's input window).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    model.eval()
    window = history.astype(np.float32).copy()
    predictions = np.empty(horizon, dtype=np.float64)
    with torch.no_grad():
        for step in range(horizon):
            tensor = torch.from_numpy(window).reshape(1, -1, 1)
            next_value = float(model(tensor).item())
            predictions[step] = next_value
            window = np.append(window[1:], np.float32(next_value))
    return predictions
