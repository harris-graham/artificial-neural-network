"""The logistic map: x(n+1) = a * x(n) * (1 - x(n))."""

import numpy as np
from numpy.typing import NDArray


def generate_sequence(a: float, x0: float, length: int) -> NDArray[np.float64]:
    """Return ``length`` iterates of the logistic map starting at ``x0``."""
    if not 0.0 < a <= 4.0:
        raise ValueError(f"a must be in (0, 4], got {a}")
    if not 0.0 < x0 < 1.0:
        raise ValueError(f"x0 must be in (0, 1), got {x0}")
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")

    values = np.empty(length, dtype=np.float64)
    values[0] = x0
    for n in range(1, length):
        values[n] = a * values[n - 1] * (1.0 - values[n - 1])
    return values
