"""Turn a 1-D series into supervised (window -> next value) samples."""

import numpy as np
from numpy.typing import NDArray


def split_series(
    series: NDArray[np.float64], train_size: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Chronological split: first ``train_size`` points train, the rest are held out."""
    if not 0 < train_size < len(series):
        raise ValueError(f"train_size must be in (0, {len(series)}), got {train_size}")
    return series[:train_size], series[train_size:]


def make_windows(
    series: NDArray[np.float64], window_size: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build ``(X, y)`` with X of shape (N, window_size, 1) and y of shape (N, 1)."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    count = len(series) - window_size
    if count < 1:
        raise ValueError("series is too short for the requested window_size")

    x = np.stack([series[i : i + window_size] for i in range(count)])
    y = series[window_size:]
    return (
        x[:, :, np.newaxis].astype(np.float32),
        y[:, np.newaxis].astype(np.float32),
    )
