import numpy as np
import pytest

from logistic_forecaster.ml.dataset import make_windows, split_series


def test_split_is_chronological() -> None:
    train, test = split_series(np.arange(10.0), 7)
    assert train.tolist() == list(range(7))
    assert test.tolist() == [7.0, 8.0, 9.0]


def test_split_rejects_bad_size() -> None:
    with pytest.raises(ValueError):
        split_series(np.arange(5.0), 5)


def test_make_windows_shapes_and_alignment() -> None:
    x, y = make_windows(np.arange(10.0), 3)
    assert x.shape == (7, 3, 1)
    assert y.shape == (7, 1)
    assert x[0, :, 0].tolist() == [0.0, 1.0, 2.0]
    assert y[0, 0] == 3.0
    assert y[-1, 0] == 9.0


def test_make_windows_rejects_short_series() -> None:
    with pytest.raises(ValueError):
        make_windows(np.arange(3.0), 3)
