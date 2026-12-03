
"""Additional dispersion solver numerical safeguard tests."""

import numpy as np
import pytest

from fluidmec.waves import dispersion


def test_dispersion_nonfinite_upper_bracket():
    """Reject overflow when constructing the root bracket."""
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(
            ValueError,
            match="Unable to construct a finite root bracket",
        ):
            dispersion.solve_wave_number(
                period=2.0 * np.pi,
                depth=1e308,
                gravity=1.0,
            )


def test_dispersion_bracketing_failure(monkeypatch):
    """Verify handling of a failed root-bracket invariant."""

    def invalid_residual(x, mu):
        return -np.ones_like(x)

    monkeypatch.setattr(
        dispersion,
        "_dimensionless_residual",
        invalid_residual,
    )

    with pytest.raises(
        RuntimeError,
        match="Unable to bracket the dispersion root",
    ):
        dispersion.solve_wave_number(
            period=8.0,
            depth=40.0,
        )


def test_dispersion_wave_number_overflow():
    """Reject a wave number outside floating-point range."""
    with np.errstate(
        over="ignore",
        under="ignore",
        divide="ignore",
        invalid="ignore",
    ):
        with pytest.raises(
            ValueError,
            match="Wave number exceeds numerical range",
        ):
            dispersion.solve_wave_number(
                period=2.0 * np.pi,
                depth=1e-310,
                gravity=1e-310,
            )
