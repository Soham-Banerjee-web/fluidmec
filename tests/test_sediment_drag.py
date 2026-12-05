"""Verification of particle drag and numerical settling."""

import numpy as np
import pytest

from fluidmec.sediment import (
    dimensionless_particle_diameter,
    iterative_settling_velocity,
    particle_archimedes_number,
    particle_drag_force,
    particle_flow_regime,
    particle_net_force,
    particle_reynolds_number,
    schiller_naumann_drag_coefficient,
    settling_force_balance,
    sphere_drag_coefficient,
    stokes_drag_coefficient,
    stokes_settling_velocity,
    terminal_velocity_residual,
)


@pytest.mark.parametrize(
    ("re", "expected"),
    [
        (0, "creeping"),
        (0.01, "creeping"),
        (0.1, "creeping"),
        (1, "intermediate"),
        (999, "intermediate"),
        (1000, "inertial"),
        (10000, "inertial"),
    ],
)
def test_flow_regime(re, expected):
    assert particle_flow_regime(re) == expected


def test_vectorised_regime():
    result = particle_flow_regime([0.01, 10, 1000])

    np.testing.assert_array_equal(
        result,
        ["creeping", "intermediate", "inertial"],
    )


@pytest.mark.parametrize("re", [0.01, 0.1, 1, 10])
def test_stokes_drag_coefficient(re):
    assert stokes_drag_coefficient(re) == pytest.approx(24 / re)


def test_schiller_naumann_reference():
    assert schiller_naumann_drag_coefficient(100) == pytest.approx(1.0917, rel=0.001)


@pytest.mark.parametrize("re", [0.01, 1, 100, 999])
def test_sphere_low_reynolds(re):
    assert sphere_drag_coefficient(re) == pytest.approx(
        schiller_naumann_drag_coefficient(re)
    )


@pytest.mark.parametrize("re", [1000, 10000, 200000])
def test_sphere_inertial_regime(re):
    assert sphere_drag_coefficient(re) == pytest.approx(0.44)


@pytest.mark.parametrize(
    "function",
    [
        stokes_drag_coefficient,
        schiller_naumann_drag_coefficient,
        sphere_drag_coefficient,
    ],
)
@pytest.mark.parametrize("re", [0, -1, np.nan, np.inf])
def test_invalid_drag_reynolds(function, re):
    with pytest.raises(ValueError):
        function(re)


def test_invalid_schiller_range():
    with pytest.raises(ValueError):
        schiller_naumann_drag_coefficient(1001)


def test_invalid_sphere_range():
    with pytest.raises(ValueError):
        sphere_drag_coefficient(200001)


def test_invalid_regime():
    with pytest.raises(ValueError):
        particle_flow_regime(-1)


@pytest.mark.parametrize(
    "model",
    ["sphere", "stokes", "schiller_naumann"],
)
def test_zero_drag(model):
    assert particle_drag_force(0, 0.001, 1000, 1e-6, model=model) == 0


@pytest.mark.parametrize(
    "model",
    ["sphere", "stokes", "schiller_naumann"],
)
def test_drag_direction(model):
    downward = particle_drag_force(0.01, 0.001, 1000, 1e-6, model=model)

    upward = particle_drag_force(-0.01, 0.001, 1000, 1e-6, model=model)

    assert downward < 0
    assert upward > 0
    assert downward == pytest.approx(-upward)


def test_stokes_force():
    velocity = 0.001
    diameter = 0.0001
    rho = 1000
    nu = 1e-6

    expected = -3 * np.pi * rho * nu * diameter * velocity

    assert particle_drag_force(
        velocity,
        diameter,
        rho,
        nu,
        model="stokes",
    ) == pytest.approx(expected)


def test_invalid_drag_velocity():
    with pytest.raises(ValueError):
        particle_drag_force(np.nan, 0.001, 1000, 1e-6)


def test_invalid_drag_model():
    with pytest.raises(ValueError):
        particle_drag_force(0.1, 0.001, 1000, 1e-6, model="invalid")


def test_archimedes_relationship():
    args = (0.001, 2650, 1000, 1e-6)

    ar = particle_archimedes_number(*args)
    dstar = dimensionless_particle_diameter(*args)

    assert ar == pytest.approx(dstar**3)


def test_archimedes_neutral_particle():
    with pytest.raises(ValueError):
        particle_archimedes_number(0.001, 1000, 1000, 1e-6)


@pytest.mark.parametrize("diameter", [1e-6, 1e-5, 1e-4])
def test_stokes_solver(diameter):
    args = (diameter, 2650, 1000, 1e-6)

    analytical = stokes_settling_velocity(*args)

    numerical = iterative_settling_velocity(*args, model="stokes")

    assert numerical == pytest.approx(analytical, rel=1e-8)


@pytest.mark.parametrize(
    "diameter",
    [1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 1e-2],
)
def test_numerical_force_balance(diameter):
    result = settling_force_balance(diameter, 2650, 1000, 1e-6)

    assert result["settling_velocity"] > 0
    assert result["relative_residual"] <= 1e-8

    assert result["submerged_weight"] == pytest.approx(
        -result["drag_force"], rel=1e-8, abs=0
    )


def test_dimensionless_force_balance():
    args = (0.0005, 2650, 1000, 1e-6)

    ws = iterative_settling_velocity(*args)
    re = particle_reynolds_number(ws, args[0], args[3])
    cd = sphere_drag_coefficient(re)
    ar = particle_archimedes_number(*args)

    assert cd * re**2 == pytest.approx(4 * ar / 3, rel=1e-8)


def test_residual_sign():
    args = (0.0005, 2650, 1000, 1e-6)

    ws = iterative_settling_velocity(*args)

    assert terminal_velocity_residual(0.5 * ws, *args) > 0

    assert terminal_velocity_residual(1.5 * ws, *args) < 0


def test_negative_residual_velocity():
    with pytest.raises(ValueError):
        terminal_velocity_residual(-1, 0.001, 2650, 1000, 1e-6)


def test_net_force_at_rest():
    force = particle_net_force(0, 0.001, 2650, 1000, 1e-6)

    assert force > 0


def test_schiller_solver():
    result = settling_force_balance(
        0.0005,
        2650,
        1000,
        1e-6,
        model="schiller_naumann",
    )

    assert result["relative_residual"] <= 1e-8


def test_vectorised_solver():
    diameters = np.logspace(-6, -3, 100)

    result = iterative_settling_velocity(diameters, 2650, 1000, 1e-6)

    assert result.shape == diameters.shape
    assert np.all(result > 0)
    assert np.all(np.diff(result) > 0)


def test_solver_broadcasting():
    diameter = np.array([0.0001, 0.0005, 0.001])
    density = np.array([[2000], [2650]])

    result = iterative_settling_velocity(diameter, density, 1000, 1e-6)

    assert result.shape == (2, 3)
    assert np.all(result[1] > result[0])


def test_vectorised_drag_with_zero():
    result = particle_drag_force(
        [-0.01, 0, 0.01],
        0.001,
        1000,
        1e-6,
    )

    assert result[0] > 0
    assert result[1] == 0
    assert result[2] < 0


@pytest.mark.parametrize("density", [900, 1000])
def test_invalid_solver_density(density):
    with pytest.raises(ValueError):
        iterative_settling_velocity(0.001, density, 1000, 1e-6)


@pytest.mark.parametrize("rtol", [0, -1, 1, np.nan, [0.1]])
def test_invalid_solver_tolerance(rtol):
    with pytest.raises(ValueError):
        iterative_settling_velocity(0.001, 2650, 1000, 1e-6, rtol=rtol)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
def test_invalid_iterations(iterations):
    with pytest.raises(ValueError):
        iterative_settling_velocity(
            0.001,
            2650,
            1000,
            1e-6,
            max_iterations=iterations,
        )


def test_solver_non_convergence():
    with pytest.raises(RuntimeError):
        iterative_settling_velocity(
            0.001,
            2650,
            1000,
            1e-6,
            max_iterations=1,
        )


def test_solver_invalid_model():
    with pytest.raises(ValueError):
        iterative_settling_velocity(
            0.001,
            2650,
            1000,
            1e-6,
            model="invalid",
        )


def test_solver_outside_schiller_range():
    with pytest.raises(ValueError):
        iterative_settling_velocity(
            0.1,
            2650,
            1000,
            1e-6,
            model="schiller_naumann",
        )


def test_solver_outside_sphere_range():
    with pytest.raises(ValueError):
        iterative_settling_velocity(1.0, 2650, 1000, 1e-6)


def test_scalar_output():
    result = iterative_settling_velocity(0.001, 2650, 1000, 1e-6)

    assert isinstance(result, float)
