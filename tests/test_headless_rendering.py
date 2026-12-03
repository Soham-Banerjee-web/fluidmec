"""Validate Fluidmec rendering in a headless subprocess."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "plot_function",
    [
        "plot_surface_elevation",
        "plot_velocity_field",
        "plot_acceleration_field",
        "plot_pressure_field",
        "plot_particle_orbits",
        "plot_directional_surface",
        "plot_energy_transport",
        "plot_wave_applicability",
    ],
)
@pytest.mark.parametrize("extension", ["png", "pdf", "svg"])
def test_headless_static_rendering(tmp_path, plot_function, extension):
    """Render scientific figures without a display server."""
    pytest.importorskip("matplotlib")

    output = tmp_path / f"{plot_function}.{extension}"

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)

    code = f"""
import numpy
import matplotlib
import fluidmec.visualization as viz
import matplotlib.pyplot as plt

assert matplotlib.get_backend().lower() == "agg"

wave = viz.RegularWave(2.0, 8.0, 20.0)

fig, ax = viz.{plot_function}(wave)

fig.savefig({str(output)!r}, dpi=80)
plt.close(fig)
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.is_file()
    assert output.stat().st_size > 0


def test_headless_animation(tmp_path):
    """Generate an orbital GIF without a display server."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")

    output = tmp_path / "headless_orbits.gif"

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)

    code = f"""
import numpy
import matplotlib
import matplotlib.pyplot as plt

from fluidmec.visualization import (
    RegularWave,
    animate_particle_orbits,
)

assert matplotlib.get_backend().lower() == "agg"

wave = RegularWave(2.0, 8.0, 20.0)

fig, animation = animate_particle_orbits(
    wave,
    frames=6,
    fps=6,
)

animation.save(
    {str(output)!r},
    writer="pillow",
    fps=6,
    dpi=50,
)

plt.close(fig)
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.is_file()
    assert output.stat().st_size > 0

    from PIL import Image

    with Image.open(output) as image:
        assert image.format == "GIF"
        assert image.n_frames >= 2
