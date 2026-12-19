"""LSTM network predicting the next value of a series from a window of past values."""

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, window, 1) to (batch, 1)."""
        output, _ = self.lstm(x)
        result: torch.Tensor = self.head(output[:, -1, :])
        return result
