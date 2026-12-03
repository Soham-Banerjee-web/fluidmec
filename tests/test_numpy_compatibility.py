"""Tests for NumPy compatibility utilities."""

import numpy as np
import pytest

from fluidmec.core._compat import trapezoidal_integral


@pytest.mark.parametrize(
    "slope,intercept",
    [
        (0.0, 1.0),
        (1.0, 0.0),
        (2.0, 3.0),
        (-2.0, 5.0),
        (10.0, -4.0),
    ],
)
@pytest.mark.parametrize("samples", [2, 10, 100, 1000])
def test_linear_integration(slope, intercept, samples):
    """The trapezoidal rule integrates linear functions exactly."""
    x = np.linspace(0.0, 2.0, samples)
    y = slope * x + intercept

    expected = 2.0 * slope + 2.0 * intercept

    result = trapezoidal_integral(y, x=x)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("samples", [11, 101, 1001])
def test_quadratic_integration(samples):
    """Verify convergence for a quadratic integrand."""
    x = np.linspace(0.0, 1.0, samples)
    y = x**2

    result = trapezoidal_integral(y, x=x)

    spacing = 1.0 / (samples - 1)
    expected = 1.0 / 3.0 + spacing**2 / 6.0

    assert result == pytest.approx(expected)


def test_uniform_spacing():
    assert trapezoidal_integral(
        [0.0, 2.0, 4.0],
        dx=0.5,
    ) == pytest.approx(2.0)


def test_nonuniform_coordinates():
    x = [0.0, 0.1, 0.4, 1.0, 2.0]
    y = [2.0 * value for value in x]

    assert trapezoidal_integral(y, x=x) == pytest.approx(4.0)


def test_reversed_coordinates():
    assert trapezoidal_integral(
        [2.0, 1.0, 0.0],
        x=[2.0, 1.0, 0.0],
    ) == pytest.approx(-2.0)


def test_multidimensional_axis():
    y = np.array(
        [
            [0.0, 1.0, 2.0],
            [0.0, 2.0, 4.0],
        ]
    )

    result = trapezoidal_integral(y, axis=1)

    np.testing.assert_allclose(result, [2.0, 4.0])


def test_axis_zero():
    y = np.array(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
        ]
    )

    result = trapezoidal_integral(y, axis=0)

    np.testing.assert_allclose(result, [2.0, 4.0])


def test_scalar_output():
    result = trapezoidal_integral([0.0, 1.0])

    assert isinstance(result, float)


def test_array_output():
    result = trapezoidal_integral([[0.0, 1.0], [0.0, 2.0]])

    assert isinstance(result, np.ndarray)


def test_legacy_numpy_fallback(monkeypatch):
    """Simulate the integration API of NumPy 1.x."""
    calls = []

    def legacy_integrate(y, x=None, dx=1.0, axis=-1):
        calls.append(True)
        return np.float64(2.0)

    monkeypatch.delattr(np, "trapezoid", raising=False)

    monkeypatch.setattr(
        np,
        "trapz",
        legacy_integrate,
        raising=False,
    )

    result = trapezoidal_integral([0.0, 1.0, 2.0])

    assert result == 2.0
    assert calls == [True]


def test_modern_numpy_preferred(monkeypatch):
    """Prefer the modern API when both APIs exist."""
    calls = []

    def modern_integrate(y, x=None, dx=1.0, axis=-1):
        calls.append("modern")
        return np.float64(2.0)

    def legacy_integrate(y, x=None, dx=1.0, axis=-1):
        pytest.fail("Legacy integration should not be used")

    monkeypatch.setattr(
        np,
        "trapezoid",
        modern_integrate,
        raising=False,
    )

    monkeypatch.setattr(
        np,
        "trapz",
        legacy_integrate,
        raising=False,
    )

    assert trapezoidal_integral([0.0, 1.0, 2.0]) == 2.0
    assert calls == ["modern"]
