import numpy as np
import pytest

from logistic_forecaster.domain.logistic_map import generate_sequence


def test_follows_recurrence() -> None:
    seq = generate_sequence(4.0, 0.1, 3)
    assert seq[0] == 0.1
    assert seq[1] == pytest.approx(4 * 0.1 * 0.9)
    assert seq[2] == pytest.approx(4 * seq[1] * (1 - seq[1]))


def test_a2_converges_to_fixed_point() -> None:
    seq = generate_sequence(2.0, 0.1, 200)
    assert seq[-1] == pytest.approx(0.5)


def test_length() -> None:
    assert len(generate_sequence(3.5, 0.2, 50)) == 50


@pytest.mark.parametrize(
    ("a", "x0", "length"), [(0.0, 0.1, 5), (4.1, 0.1, 5), (2.0, 0.0, 5), (2.0, 0.1, 0)]
)
def test_rejects_invalid_arguments(a: float, x0: float, length: int) -> None:
    with pytest.raises(ValueError):
        generate_sequence(a, x0, length)


def test_values_stay_in_unit_interval() -> None:
    seq = generate_sequence(4.0, 0.1, 500)
    assert np.all((seq >= 0) & (seq <= 1))
