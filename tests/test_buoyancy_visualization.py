"""Rendering smoke tests for buoyancy visualization."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from fluidmec.buoyancy import numerics as num
from fluidmec.visualization import buoyancy_plots as v

X = np.linspace(0.1, 1, 20)

PLOTS = [
    (v.plot_density_stratification, (X, 1025 - X)),
    (v.plot_buoyancy_frequency, (X, X * 0.01)),
    (v.plot_internal_wave_dispersion, (X, 20, 80, 1000, 1025)),
    (v.plot_internal_wave_interface, (X, 0, 0.1, 1, 0.1)),
    (v.plot_gravity_current_front, (X, 0.5)),
    (v.plot_gravity_current_froude, (X, 2)),
    (v.plot_jet_centerline_velocity, (X, 0.1)),
    (v.plot_jet_radial_velocity, (X, 1, 0.2)),
    (v.plot_pure_plume_radius, (X,)),
    (v.plot_pure_plume_velocity, (X, 0.01)),
]


@pytest.mark.parametrize("function,args", PLOTS)
def test_plot_rendering(function, args, tmp_path):
    fig, ax = function(*args)

    assert len(ax.lines) >= 1

    path = tmp_path / "plot.png"
    fig.savefig(path)

    assert path.stat().st_size > 0

    plt.close(fig)


@pytest.mark.parametrize("function,args", PLOTS)
def test_existing_axes(function, args):
    fig, ax = plt.subplots()

    returned_fig, returned_ax = function(*args, ax=ax)

    assert returned_fig is fig
    assert returned_ax is ax

    plt.close(fig)


def test_integral_plume_dashboard(tmp_path):
    result = num.solve_integral_plume(
        np.linspace(0, 1, 101),
        0.1,
        0.1,
        0.01,
    )

    fig, axes = v.plot_integral_plume(result)

    assert axes.shape == (2, 3)

    fig.savefig(tmp_path / "plume.png")

    plt.close(fig)


def test_transport_animation(tmp_path):
    x = np.arange(20) * 0.1

    result = num.solve_buoyancy_advection_diffusion(np.sin(x), 1, 0.01, 0.1, 0.01, 10)

    fig, animation = v.animate_buoyancy_transport(x, result, max_frames=5)

    path = tmp_path / "transport.gif"

    animation.save(path, writer="pillow", fps=5)

    assert path.stat().st_size > 0

    plt.close(fig)


def test_animation_invalid_inputs():
    result = {
        "time": np.arange(2),
        "buoyancy": np.zeros((2, 5)),
    }

    with pytest.raises(ValueError):
        v.animate_buoyancy_transport(np.arange(4), result)

    with pytest.raises(ValueError):
        v.animate_buoyancy_transport(np.arange(5), result, max_frames=1)
