import pytest

from fluidmec.core import reynolds_number


@pytest.mark.parametrize("u, expected", [(2, 1e6), (-2, 1e6), (0, 0)])
def test_reynolds(u, expected):
    assert reynolds_number(u, 0.5, 1e-6) == pytest.approx(expected)


@pytest.mark.parametrize("length, nu", [(0, 1e-6), (1, 0), (-1, 1), (1, float("nan"))])
def test_invalid(length, nu):
    with pytest.raises(ValueError):
        reynolds_number(2, length, nu)
