
"""Scientific and rendering tests for wave visualisation."""

import importlib
import subprocess
import sys
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from fluidmec.visualization import (
    RegularWave,
    animate_particle_orbits,
    directional_surface_data,
    particle_orbit_data,
    plot_acceleration_field,
    plot_directional_surface,
    plot_energy_transport,
    plot_particle_orbits,
    plot_pressure_field,
    plot_surface_elevation,
    plot_velocity_field,
    plot_wave_applicability,
    wave_field_data,
    wave_packet_data,
)


@pytest.fixture
def wave():
    return RegularWave(2.0, 8.0, 20.0)


@pytest.fixture
def pyplot():
    pytest.importorskip("matplotlib")

    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    yield plt

    plt.close("all")


@pytest.mark.parametrize("height", [0.0, 0.1, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("depth", [2.0, 20.0, 100.0])
def test_wave_configuration(height, period, depth):
    wave = RegularWave(height, period, depth)

    assert wave.amplitude == pytest.approx(height / 2)
    assert wave.omega == pytest.approx(2 * np.pi / period)

    k = wave.wave_number

    assert wave.gravity * k * np.tanh(k * depth) == (
        pytest.approx(wave.omega**2, rel=1e-9)
    )

    assert wave.wavelength == pytest.approx(2 * np.pi / k)

    assert wave.phase_velocity == pytest.approx(
        wave.wavelength / period
    )

    assert (
        0.5 * wave.phase_velocity
        <= wave.group_velocity
        <= wave.phase_velocity
    )

    assert wave.energy_density == pytest.approx(
        wave.density * wave.gravity * height**2 / 8
    )

    assert wave.energy_flux == pytest.approx(
        wave.energy_density * wave.group_velocity
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wave_height": -1.0},
        {"wave_height": np.nan},
        {"wave_height": np.inf},
        {"period": 0.0},
        {"period": -1.0},
        {"period": np.nan},
        {"depth": 0.0},
        {"depth": -1.0},
        {"depth": np.inf},
        {"density": 0.0},
        {"density": -1.0},
        {"gravity": 0.0},
        {"gravity": -1.0},
        {"phase_offset": np.nan},
        {"period": [4.0, 8.0]},
    ],
)
def test_invalid_configuration(kwargs):
    inputs = {
        "wave_height": 2.0,
        "period": 8.0,
        "depth": 20.0,
    }

    inputs.update(kwargs)

    with pytest.raises(ValueError):
        RegularWave(**inputs)


def test_frozen_configuration(wave):
    with pytest.raises(FrozenInstanceError):
        wave.depth = 30.0


def test_cached_wave_number(wave):
    first = wave.wave_number
    second = wave.wave_number

    assert first == second
    assert "wave_number" in wave.__dict__


@pytest.mark.parametrize("nx", [2, 11, 51])
@pytest.mark.parametrize("nz", [2, 9, 21])
@pytest.mark.parametrize("time", [0.0, 1.0, 4.0])
def test_field_shapes(wave, nx, nz, time):
    data = wave_field_data(
        wave, time, nx=nx, nz=nz
    )

    assert data["x"].shape == (nx,)
    assert data["z"].shape == (nz,)
    assert data["eta"].shape == (nx,)

    for name in [
        "X", "Z", "u", "w", "speed",
        "ax", "az", "acceleration",
        "dynamic_pressure",
        "hydrostatic_pressure",
        "gauge_pressure",
    ]:
        assert data[name].shape == (nz, nx)
        assert np.all(np.isfinite(data[name]))


@pytest.mark.parametrize("time", [0.0, 1.0, 2.0, 4.0])
@pytest.mark.parametrize("depth", [2.0, 20.0, 100.0])
def test_analytical_fields(time, depth):
    wave = RegularWave(2.0, 8.0, depth)

    data = wave_field_data(
        wave, time, nx=31, nz=17
    )

    k = wave.wave_number
    omega = wave.omega
    a = wave.amplitude
    g = wave.gravity

    theta = k * data["X"] - omega * time

    C = np.cosh(
        k * (data["Z"] + depth)
    ) / np.cosh(k * depth)

    S = np.sinh(
        k * (data["Z"] + depth)
    ) / np.cosh(k * depth)

    np.testing.assert_allclose(
        data["u"],
        g * a * k / omega * C * np.cos(theta),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        data["w"],
        g * a * k / omega * S * np.sin(theta),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        data["ax"],
        g * a * k * C * np.sin(theta),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        data["az"],
        -g * a * k * S * np.cos(theta),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        data["dynamic_pressure"],
        wave.density * g * a * C * np.cos(theta),
        atol=1e-9,
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 2.0, 3.0, 7.0])
def test_seabed_boundary(wave, time):
    data = wave_field_data(wave, time)

    np.testing.assert_allclose(
        data["w"][0], 0.0, atol=1e-14
    )

    np.testing.assert_allclose(
        data["az"][0], 0.0, atol=1e-14
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0, 6.0])
def test_surface_pressure_boundary(wave, time):
    data = wave_field_data(wave, time)

    expected = (
        wave.density * wave.gravity * data["eta"]
    )

    np.testing.assert_allclose(
        data["dynamic_pressure"][-1],
        expected,
        atol=1e-9,
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0, 6.0])
def test_surface_kinematic_boundary(wave, time):
    data = wave_field_data(wave, time)

    expected = (
        wave.amplitude
        * wave.omega
        * np.sin(
            wave.wave_number * data["x"]
            - wave.omega * time
        )
    )

    np.testing.assert_allclose(
        data["w"][-1],
        expected,
        rtol=1e-8,
        atol=1e-10,
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0, 6.0])
def test_pressure_decomposition(wave, time):
    data = wave_field_data(wave, time)

    np.testing.assert_allclose(
        data["gauge_pressure"],
        data["hydrostatic_pressure"]
        + data["dynamic_pressure"],
    )

    np.testing.assert_allclose(
        data["hydrostatic_pressure"][0],
        wave.density * wave.gravity * wave.depth,
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0, 6.0])
def test_acceleration_time_derivative(wave, time):
    dt = 1e-4

    before = wave_field_data(wave, time - dt)
    after = wave_field_data(wave, time + dt)
    current = wave_field_data(wave, time)

    du_dt = (
        after["u"] - before["u"]
    ) / (2 * dt)

    dw_dt = (
        after["w"] - before["w"]
    ) / (2 * dt)

    np.testing.assert_allclose(
        du_dt, current["ax"],
        rtol=1e-7, atol=1e-8,
    )

    np.testing.assert_allclose(
        dw_dt, current["az"],
        rtol=1e-7, atol=1e-8,
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0])
def test_linear_incompressibility(wave, time):
    data = wave_field_data(
        wave, time,
        nx=1001,
        nz=301,
        wavelengths=1.0,
    )

    du_dx = np.gradient(
        data["u"], data["x"], axis=1
    )

    dw_dz = np.gradient(
        data["w"], data["z"], axis=0
    )

    divergence = du_dx + dw_dz

    assert np.max(
        np.abs(divergence[1:-1, 1:-1])
    ) < 1e-5


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0])
def test_temporal_periodicity(wave, time):
    first = wave_field_data(wave, time)

    second = wave_field_data(
        wave, time + wave.period
    )

    for key in [
        "eta", "u", "w", "ax", "az",
        "dynamic_pressure",
    ]:
        np.testing.assert_allclose(
            first[key], second[key], atol=1e-9
        )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0])
def test_spatial_periodicity(wave, time):
    data = wave_field_data(
        wave, time,
        wavelengths=2.0,
        nx=201,
    )

    for key in ["u", "w", "ax", "az"]:
        np.testing.assert_allclose(
            data[key][:, :101],
            data[key][:, 100:],
            atol=1e-10,
        )


def test_zero_wave_height():
    wave = RegularWave(0.0, 8.0, 20.0)

    data = wave_field_data(wave)

    for key in [
        "eta", "u", "w", "ax", "az",
        "speed", "acceleration",
        "dynamic_pressure",
    ]:
        np.testing.assert_array_equal(
            data[key], 0.0
        )

    assert wave.energy_density == 0.0
    assert wave.energy_flux == 0.0


@pytest.mark.parametrize("depth", [0.1, 2.0, 20.0, 100000.0])
def test_stable_depth_factors(depth):
    wave = RegularWave(0.01, 8.0, depth)

    with np.errstate(over="raise", invalid="raise"):
        data = wave_field_data(
            wave, nx=21, nz=11
        )

    assert np.all(np.isfinite(data["speed"]))
    assert np.all(np.isfinite(data["dynamic_pressure"]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nx": 1},
        {"nz": 0},
        {"nx": 2.5},
        {"nz": True},
        {"wavelengths": 0.0},
        {"wavelengths": -1.0},
        {"time": np.nan},
        {"time": np.inf},
    ],
)
def test_invalid_field_inputs(wave, kwargs):
    with pytest.raises(ValueError):
        wave_field_data(wave, **kwargs)


@pytest.mark.parametrize("x0", [0.0, 10.0, 50.0])
@pytest.mark.parametrize("z0", [0.0, -5.0, -10.0, -20.0])
def test_closed_orbits(wave, x0, z0):
    data = particle_orbit_data(
        wave, x0, z0,
        np.array([0.0, wave.period]),
    )

    assert data["X"][0] == pytest.approx(data["X"][1])
    assert data["Z"][0] == pytest.approx(data["Z"][1])


@pytest.mark.parametrize("z0", [0.0, -5.0, -10.0, -19.0])
def test_orbital_ellipse(wave, z0):
    times = np.linspace(0, wave.period, 301)

    data = particle_orbit_data(
        wave, 10.0, z0, times
    )

    ellipse = (
        data["xi"] / data["horizontal_radius"]
    )**2 + (
        data["zeta"] / data["vertical_radius"]
    )**2

    np.testing.assert_allclose(
        ellipse, 1.0, atol=1e-12
    )


@pytest.mark.parametrize("time", [0.0, 1.0, 3.0])
def test_orbit_velocity_consistency(wave, time):
    dt = 1e-4
    x0 = 10.0
    z0 = -5.0

    before = particle_orbit_data(
        wave, x0, z0, time - dt
    )

    after = particle_orbit_data(
        wave, x0, z0, time + dt
    )

    u = (after["X"] - before["X"]) / (2 * dt)
    w = (after["Z"] - before["Z"]) / (2 * dt)

    k = wave.wave_number
    theta = k * x0 - wave.omega * time

    C = np.cosh(
        k * (z0 + wave.depth)
    ) / np.cosh(k * wave.depth)

    S = np.sinh(
        k * (z0 + wave.depth)
    ) / np.cosh(k * wave.depth)

    scale = (
        wave.gravity * wave.amplitude * k / wave.omega
    )

    assert u == pytest.approx(
        scale * C * np.cos(theta), abs=1e-8
    )

    assert w == pytest.approx(
        scale * S * np.sin(theta), abs=1e-8
    )


def test_seabed_orbits(wave):
    data = particle_orbit_data(
        wave, 0.0, -wave.depth,
        np.linspace(0.0, wave.period, 100),
    )

    np.testing.assert_allclose(
        data["Z"], -wave.depth
    )

    np.testing.assert_array_equal(
        data["vertical_radius"], 0.0
    )


def test_orbit_broadcasting(wave):
    data = particle_orbit_data(
        wave,
        np.array([0.0, 10.0, 20.0])[:, None],
        -5.0,
        np.linspace(0.0, 8.0, 51)[None, :],
    )

    assert data["X"].shape == (3, 51)
    assert data["Z"].shape == (3, 51)


@pytest.mark.parametrize("z0", [0.1, -20.1, np.nan, np.inf])
def test_invalid_orbit_depth(wave, z0):
    with pytest.raises(ValueError):
        particle_orbit_data(wave, 0.0, z0, 0.0)


@pytest.mark.parametrize(
    "direction", [0.0, 30.0, 45.0, 90.0, 180.0, 270.0, 360.0]
)
@pytest.mark.parametrize("time", [0.0, 1.0, 4.0])
def test_directional_surface(wave, direction, time):
    data = directional_surface_data(
        wave,
        time,
        direction_deg=direction,
        nx=21,
        ny=17,
    )

    beta = np.deg2rad(direction)

    expected = wave.amplitude * np.cos(
        wave.wave_number * (
            data["X"] * np.cos(beta)
            + data["Y"] * np.sin(beta)
        )
        - wave.omega * time
    )

    assert data["eta"].shape == (17, 21)

    np.testing.assert_allclose(
        data["eta"], expected, atol=1e-12
    )

    assert np.hypot(
        data["kx"], data["ky"]
    ) == pytest.approx(wave.wave_number)


def test_directional_x_invariance(wave):
    data = directional_surface_data(
        wave, direction_deg=90.0
    )

    expected = np.broadcast_to(
        data["eta"][:, :1],
        data["eta"].shape,
    )

    np.testing.assert_allclose(
        data["eta"], expected, atol=1e-12
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nx": 1},
        {"ny": 0},
        {"direction_deg": np.nan},
        {"wavelengths": -1.0},
        {"time": np.inf},
    ],
)
def test_invalid_directional_inputs(wave, kwargs):
    with pytest.raises(ValueError):
        directional_surface_data(wave, **kwargs)


@pytest.mark.parametrize("fraction", [0.01, 0.05, 0.1, 0.2])
@pytest.mark.parametrize("time", [0.0, 1.0, 4.0])
def test_wave_packet_envelope(wave, fraction, time):
    data = wave_packet_data(
        wave,
        time,
        frequency_fraction=fraction,
    )

    assert np.all(
        np.abs(data["eta"])
        <= data["envelope"] + 1e-12
    )

    assert np.max(data["envelope"]) <= (
        wave.amplitude + 1e-12
    )


@pytest.mark.parametrize("depth", [2.0, 20.0, 100.0])
@pytest.mark.parametrize("fraction", [0.001, 0.005, 0.01])
def test_group_velocity_convergence(depth, fraction):
    wave = RegularWave(1.0, 8.0, depth)

    data = wave_packet_data(
        wave, frequency_fraction=fraction
    )

    assert data["envelope_velocity"] == pytest.approx(
        wave.group_velocity, rel=2e-4
    )


@pytest.mark.parametrize(
    "fraction", [0.0, -0.1, 1.0, 2.0, np.nan, np.inf]
)
def test_invalid_packet_fraction(wave, fraction):
    with pytest.raises(ValueError):
        wave_packet_data(
            wave, frequency_fraction=fraction
        )


def test_numerically_unresolved_packet(wave):
    with pytest.raises(ValueError):
        wave_packet_data(
            wave, frequency_fraction=1e-20
        )


@pytest.mark.parametrize(
    "function",
    [
        plot_surface_elevation,
        plot_velocity_field,
        plot_acceleration_field,
        plot_pressure_field,
        plot_particle_orbits,
        plot_directional_surface,
        plot_energy_transport,
        plot_wave_applicability,
    ],
)
def test_plot_creation(
    pyplot, wave, function, tmp_path
):
    fig, ax = function(wave)

    assert ax.figure is fig

    fig.canvas.draw()

    path = tmp_path / "figure.png"

    fig.savefig(path, dpi=60)

    assert path.is_file()
    assert path.stat().st_size > 0


@pytest.mark.parametrize(
    "function",
    [
        plot_surface_elevation,
        plot_velocity_field,
        plot_acceleration_field,
        plot_pressure_field,
        plot_particle_orbits,
        plot_energy_transport,
        plot_wave_applicability,
    ],
)
def test_reuse_existing_axes(pyplot, wave, function):
    fig, ax = pyplot.subplots()

    returned_fig, returned_ax = function(
        wave, ax=ax
    )

    assert returned_fig is fig
    assert returned_ax is ax


@pytest.mark.parametrize(
    "component", ["dynamic", "hydrostatic", "gauge"]
)
def test_pressure_components(pyplot, wave, component):
    fig, ax = plot_pressure_field(
        wave, component=component
    )

    fig.canvas.draw()

    assert ax.figure is fig


def test_invalid_pressure_component(pyplot, wave):
    with pytest.raises(ValueError):
        plot_pressure_field(
            wave, component="invalid"
        )


@pytest.mark.parametrize(
    "function",
    [
        plot_velocity_field,
        plot_acceleration_field,
        plot_pressure_field,
        plot_directional_surface,
    ],
)
def test_zero_height_plots(pyplot, function):
    wave = RegularWave(0.0, 8.0, 20.0)

    fig, _ = function(wave)
    fig.canvas.draw()


def test_directional_existing_axes(pyplot, wave):
    fig = pyplot.figure()
    ax = fig.add_subplot(111, projection="3d")

    returned_fig, returned_ax = plot_directional_surface(
        wave, ax=ax
    )

    assert returned_fig is fig
    assert returned_ax is ax


def test_directional_invalid_axes(pyplot, wave):
    _, ax = pyplot.subplots()

    with pytest.raises(ValueError):
        plot_directional_surface(wave, ax=ax)


def test_applicability_without_wave(pyplot):
    fig, _ = plot_wave_applicability(
        resolution=30
    )

    fig.canvas.draw()


def test_animation_gif(pyplot, wave, tmp_path):
    pytest.importorskip("PIL")

    fig, animation = animate_particle_orbits(
        wave,
        frames=4,
        fps=4,
    )

    path = tmp_path / "orbits.gif"

    animation.save(
        path,
        writer="pillow",
        fps=4,
        dpi=40,
    )

    assert path.is_file()
    assert path.stat().st_size > 0

    from PIL import Image

    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames >= 2

    pyplot.close(fig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frames": 1},
        {"fps": 0},
        {"periods": 0},
        {"frames": True},
    ],
)
def test_invalid_animation_inputs(wave, kwargs):
    with pytest.raises(ValueError):
        animate_particle_orbits(wave, **kwargs)


def test_optional_dependency_lazy_import():
    code = (
        "import sys; "
        "import numpy; "
        "import fluidmec.visualization; "
        "assert 'matplotlib' not in sys.modules"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_missing_matplotlib(monkeypatch):
    from fluidmec.visualization._backend import get_pyplot

    monkeypatch.setitem(
        sys.modules, "matplotlib.pyplot", None
    )

    with pytest.raises(ImportError, match="Matplotlib"):
        get_pyplot()


def test_missing_animation_dependency(monkeypatch):
    from fluidmec.visualization._backend import get_animation

    monkeypatch.setitem(
        sys.modules, "matplotlib", None
    )

    with pytest.raises(ImportError, match="Animation"):
        get_animation()


def test_public_api():
    module = importlib.import_module(
        "fluidmec.visualization"
    )

    assert len(module.__all__) == 26
    assert len(set(module.__all__)) == 26

    for name in module.__all__:
        assert callable(getattr(module, name))
