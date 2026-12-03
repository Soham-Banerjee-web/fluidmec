
"""Additional visualisation numerical safeguard tests."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fluidmec.visualization import wave_data, wave_plots


@pytest.mark.parametrize(
    "value",
    [
        np.nan,
        np.inf,
        -np.inf,
        [1.0, np.nan],
        [1.0, np.inf],
    ],
)
def test_nonfinite_visualization_field(value):
    """Reject nonfinite values before plotting."""
    with pytest.raises(
        ValueError,
        match="velocity exceeds the supported numerical range",
    ):
        wave_data._finite_fields(
            {"velocity": value}
        )


def test_finite_visualization_fields():
    """Preserve valid numerical field data."""
    data = {
        "velocity": np.array([1.0, 2.0]),
        "pressure": np.array([100.0, 200.0]),
    }

    result = wave_data._finite_fields(data)

    assert result is data


def test_unknown_wave_theory_label(monkeypatch):
    """Reject unknown classifications before rendering."""

    def invalid_theory(height, wavelength, depth):
        shape = np.broadcast(
            height,
            wavelength,
            depth,
        ).shape

        return np.full(
            shape,
            "Unsupported theory",
            dtype=object,
        )

    monkeypatch.setattr(
        wave_plots,
        "recommend_wave_theory",
        invalid_theory,
    )

    try:
        with pytest.raises(
            ValueError,
            match="Unknown theory label",
        ):
            wave_plots.plot_wave_applicability()
    finally:
        plt.close("all")
