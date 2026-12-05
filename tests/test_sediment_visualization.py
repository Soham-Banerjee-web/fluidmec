"""Rendering and scientific data tests for sediment plots."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.figure import Figure

from fluidmec import sediment, visualization
from fluidmec.visualization import (
    animate_bed_evolution,
    plot_bed_evolution,
    plot_bedload_transport,
    plot_morphodynamic_surface,
    plot_particle_drag,
    plot_rouse_profiles,
    plot_sediment_conservation,
    plot_sediment_dashboard,
    plot_sediment_exchange,
    plot_sediment_regime_map,
    plot_settling_velocity,
    plot_shields_diagram,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def solution():
    x = np.arange(20) + 0.5

    bed = 0.2 * np.sin(2 * np.pi * x / 20)

    result = sediment.solve_exner_1d(
        bed,
        1,
        0.4,
        0.012,
        100,
        10,
    )

    return x, result


def assert_renderable(fig):
    assert isinstance(fig, Figure)
    fig.canvas.draw()


def test_settling_velocity_data():
    diameter = np.geomspace(1e-5, 1e-2, 30)

    fig, ax = plot_settling_velocity(diameter)

    expected = sediment.ferguson_church_settling_velocity(
        diameter,
        2650,
        1000,
        1e-6,
    )

    np.testing.assert_allclose(
        ax.lines[2].get_ydata(),
        expected,
    )

    np.testing.assert_allclose(
        ax.lines[2].get_xdata(),
        diameter * 1000,
    )

    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"

    assert_renderable(fig)


def test_particle_drag_data():
    re = np.geomspace(0.01, 1e5, 40)

    fig, ax = plot_particle_drag(re)

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        sediment.sphere_drag_coefficient(re),
    )

    assert len(ax.lines) == 3

    assert_renderable(fig)


def test_drag_above_schiller_range():
    fig, ax = plot_particle_drag([2000, 5000, 10000])

    assert len(ax.lines) == 2

    assert_renderable(fig)


def test_shields_diagram_data():
    dstar = np.geomspace(0.1, 1000, 40)

    fig, ax = plot_shields_diagram(dstar)

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        sediment.critical_shields_parameter(dstar),
    )

    assert_renderable(fig)


def test_regime_map_data():
    ustar = np.array([0.01, 0.02, 0.05, 0.1])

    ws = np.array([0.001, 0.01, 0.03, 0.1])

    fig, ax = plot_sediment_regime_map(ustar, ws)

    uu, ww = np.meshgrid(ustar, ws)

    rouse = ww / (0.4 * uu)

    expected = np.select(
        [
            rouse <= 0.8,
            rouse <= 1.2,
            rouse <= 2.5,
        ],
        [0, 1, 2],
        default=3,
    )

    actual = np.asarray(ax.collections[0].get_array()).reshape(expected.shape)

    np.testing.assert_array_equal(
        actual,
        expected,
    )

    assert_renderable(fig)


def test_bedload_transport_data():
    theta = np.linspace(0, 0.5, 50)

    fig, ax = plot_bedload_transport(theta)

    expected_mpm = 8 * np.maximum(theta - 0.047, 0) ** 1.5

    expected_wp = 3.97 * np.maximum(theta - 0.0495, 0) ** 1.5

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        expected_mpm,
    )

    np.testing.assert_allclose(
        ax.lines[1].get_ydata(),
        expected_wp,
    )

    assert_renderable(fig)


def test_rouse_profile_data():
    fig, ax = plot_rouse_profiles(5, 0.25, 0.001, [0, 1, 2.5])

    assert len(ax.lines) == 3

    for line in ax.lines:
        assert line.get_xdata()[0] == (pytest.approx(0.001))

        assert line.get_ydata()[0] == (pytest.approx(0.05))

        assert line.get_ydata()[-1] == (pytest.approx(1))

    np.testing.assert_allclose(
        ax.lines[0].get_xdata(),
        0.001,
    )

    assert ax.lines[1].get_xdata()[-1] == 0

    assert_renderable(fig)


def test_single_rouse_profile():
    fig, ax = plot_rouse_profiles(5, 0.25, 0.001, 1)

    assert len(ax.lines) == 1

    assert_renderable(fig)


def test_exchange_flux_data():
    x = np.linspace(0, 10, 20)

    erosion = np.linspace(0, 0.002, 20)

    deposition = 0.001

    fig, ax = plot_sediment_exchange(
        x,
        erosion,
        deposition,
    )

    np.testing.assert_allclose(
        ax.lines[2].get_ydata(),
        erosion - deposition,
    )

    assert_renderable(fig)


def test_bed_evolution_data(solution):
    x, result = solution

    fig, ax = plot_bed_evolution(
        x,
        result,
        n_profiles=4,
    )

    assert len(ax.lines) == 4

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        result["bed_elevation"][0],
    )

    np.testing.assert_allclose(
        ax.lines[-1].get_ydata(),
        result["bed_elevation"][-1],
    )

    assert_renderable(fig)


def test_more_profiles_than_times(solution):
    x, result = solution

    fig, ax = plot_bed_evolution(
        x,
        result,
        n_profiles=100,
    )

    assert len(ax.lines) == len(result["time"])

    assert_renderable(fig)


def test_morphodynamic_surface(solution):
    x, result = solution

    fig, ax = plot_morphodynamic_surface(x, result)

    assert ax.name == "3d"
    assert len(ax.collections) > 0

    assert_renderable(fig)


def test_existing_3d_axes(solution):
    x, result = solution

    fig = plt.figure()

    ax = fig.add_subplot(111, projection="3d")

    returned_fig, returned_ax = plot_morphodynamic_surface(x, result, ax=ax)

    assert returned_fig is fig
    assert returned_ax is ax

    assert_renderable(fig)


def test_conservation_data(solution):
    _, result = solution

    fig, ax = plot_sediment_conservation(result)

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        result["mass_residual"],
    )

    assert_renderable(fig)


def test_existing_axes():
    fig, ax = plt.subplots()

    returned_fig, returned_ax = plot_shields_diagram(
        [1, 10, 100],
        ax=ax,
    )

    assert returned_fig is fig
    assert returned_ax is ax


def test_dashboard(solution):
    x, result = solution

    fig, axes = plot_sediment_dashboard(
        np.geomspace(1e-5, 1e-2, 30),
        x,
        result,
    )

    assert axes.shape == (3, 2)

    assert_renderable(fig)


@pytest.mark.parametrize("extension", ["png", "pdf", "svg"])
def test_publication_export(solution, tmp_path, extension):
    x, result = solution

    fig, _ = plot_bed_evolution(x, result)

    path = tmp_path / f"bed.{extension}"

    fig.savefig(path, dpi=80)

    assert path.exists()
    assert path.stat().st_size > 100


def test_animation_rendering(solution, tmp_path):
    x, result = solution

    fig, animation = animate_bed_evolution(
        x,
        result,
        interval=100,
        max_frames=3,
    )

    path = tmp_path / "bed.gif"

    animation.save(
        path,
        writer=PillowWriter(fps=10),
        dpi=50,
    )

    assert path.exists()
    assert path.stat().st_size > 100

    from PIL import Image

    with Image.open(path) as image:
        assert image.n_frames == 3

    np.testing.assert_allclose(
        fig.axes[0].lines[-1].get_ydata(),
        result["bed_elevation"][-1],
    )


@pytest.mark.parametrize(
    "function,args",
    [
        (plot_settling_velocity, ([0, 1],)),
        (plot_settling_velocity, ([1],)),
        (plot_settling_velocity, ([2, 1],)),
        (plot_settling_velocity, ([1, np.nan],)),
        (plot_particle_drag, ([1, 3e5],)),
        (plot_shields_diagram, ([-1, 1],)),
        (plot_bedload_transport, ([-1, 1],)),
        (plot_sediment_regime_map, ([1, 2], [-1, 1])),
        (plot_rouse_profiles, (5, 0.25, 0.001, [])),
        (plot_rouse_profiles, (5, 0.25, 0.001, [-1])),
        (plot_sediment_exchange, ([0, 1], -1, 0)),
        (plot_sediment_exchange, ([0, 1], 0, np.nan)),
    ],
)
def test_invalid_plot_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_invalid_bed_shape(solution):
    x, result = solution

    with pytest.raises(ValueError):
        plot_bed_evolution(x[:-1], result)


def test_nonfinite_bed_history(solution):
    x, result = solution

    result["bed_elevation"][0, 0] = np.nan

    with pytest.raises(ValueError):
        plot_bed_evolution(x, result)


def test_invalid_surface_axes(solution):
    x, result = solution

    _, ax = plt.subplots()

    with pytest.raises(ValueError):
        plot_morphodynamic_surface(x, result, ax=ax)


@pytest.mark.parametrize("count", [0, 1, 1.5, True])
def test_invalid_profile_count(solution, count):
    x, result = solution

    with pytest.raises(ValueError):
        plot_bed_evolution(x, result, n_profiles=count)


def test_invalid_mass_residual(solution):
    _, result = solution

    result["mass_residual"] = np.zeros(2)

    with pytest.raises(ValueError):
        plot_sediment_conservation(result)


@pytest.mark.parametrize("interval", [0, -1, np.nan])
def test_invalid_animation_interval(solution, interval):
    x, result = solution

    with pytest.raises(ValueError):
        animate_bed_evolution(x, result, interval=interval)


@pytest.mark.parametrize("frames", [0, 1, 1.5, True])
def test_invalid_animation_frames(solution, frames):
    x, result = solution

    with pytest.raises(ValueError):
        animate_bed_evolution(x, result, max_frames=frames)


def test_dashboard_invalid_input(solution):
    x, result = solution

    with pytest.raises(ValueError):
        plot_sediment_dashboard([0, 1], x, result)


def test_visualization_api():
    assert len(visualization.__all__) == 38

    assert len(set(visualization.__all__)) == 38

    assert all(hasattr(visualization, name) for name in visualization.__all__)
