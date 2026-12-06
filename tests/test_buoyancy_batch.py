"""Scientific regression tests for Fluidmec v0.5.0."""

import numpy as np
import pytest

from fluidmec.buoyancy import forced_plumes as fp
from fluidmec.buoyancy import gravity_currents as gc
from fluidmec.buoyancy import jets
from fluidmec.buoyancy import numerics as num
from fluidmec.buoyancy import plumes as p

CASES = [
    # Gravity currents
    (gc.gravity_current_reduced_gravity, (1025, 1000), 0.24525),
    (gc.gravity_current_velocity_scale, (0.25, 4), 1),
    (gc.densimetric_froude_number, (-2, 0.25, 4), 2),
    (gc.gravity_current_front_velocity, (0.25, 4, 0.5), 0.5),
    (gc.benjamin_froude_number, (0.5, 1), np.sqrt(0.5)),
    (gc.benjamin_front_velocity, (1, 0.5, 1), 0.5),
    (gc.lock_exchange_front_velocity, (0.25, 4), 0.5),
    (gc.gravity_current_front_position, (10, 0.5, 2), 7),
    (gc.gravity_current_travel_time, (10, 0.5), 20),
    (gc.gravity_current_volume_per_width, (5, 2), 10),
    (gc.gravity_current_bulk_richardson_number, (0.25, 4, 2), 0.25),
    (gc.gravity_current_reynolds_number, (-1, 0.1, 1e-6), 100000),
    # Jets
    (jets.jet_nozzle_area, (2,), np.pi),
    (jets.jet_volume_flux, (2, 3), 3 * np.pi),
    (jets.jet_momentum_flux, (2, 3), 9 * np.pi),
    (jets.jet_buoyancy_flux, (2, 3, -0.1), -0.3 * np.pi),
    (jets.jet_source_froude_number, (2, 1, 4), 1),
    (jets.jet_momentum_length_scale, (16, 4), 4),
    (jets.jet_spreading_radius, (10, 0.1, 0.2), 1.2),
    (jets.jet_centerline_velocity, (6, 4), 2),
    (jets.jet_gaussian_velocity, (1, 2, 1), 2 / np.e),
    (jets.jet_gaussian_volume_flux, (2, 1), 2 * np.pi),
    (jets.jet_gaussian_momentum_flux, (2, 1), 2 * np.pi),
    (jets.jet_dilution_ratio, (10, 2), 5),
    # Plumes
    (p.pure_plume_radius, (10, 0.1), 1.2),
    (p.plume_entrainment_velocity, (2, 0.1), 0.2),
    (p.plume_volume_flux_gradient, (4, 0.1), 0.4 * np.sqrt(np.pi)),
    (p.plume_momentum_flux_gradient, (2, 4, 3), 1.5),
    (p.plume_top_hat_radius, (2, 4), 1 / np.sqrt(np.pi)),
    (p.plume_top_hat_velocity, (2, 4), 2),
    (p.plume_top_hat_buoyancy, (2, 4), 2),
    (p.plume_local_richardson_number, (2, 4, 3), 12 / (32 * np.sqrt(np.pi))),
    # Forced plumes
    (fp.plume_source_volume_flux, (2, 3), 6),
    (fp.plume_source_momentum_flux, (2, 3), 18),
    (fp.plume_source_buoyancy_flux, (2, -0.1), -0.2),
    (fp.plume_thermal_buoyancy, (10,), 0.01962),
    (fp.plume_thermal_buoyancy_flux, (4186000,), 0.001962),
    (fp.plume_characteristic_length, (16, 4), 4),
    (fp.plume_source_length, (8, 4), 4),
    (fp.plume_stratification_length, (8, 2), 1),
    (fp.plume_momentum_stratification_length, (16, 4), 1),
    (fp.plume_buoyancy_flux_gradient, (2, 0.1), -0.2),
    (fp.plume_source_parameter, (2, 4, 0), 0),
    # Numerical scales
    (num.buoyancy_euler_step, (1, 2, 0.5), 2),
    (num.gravity_current_slumping_distance, (10, 0.25, 4), 10),
    (num.gravity_current_inertial_position, (2 / 3, 1, 1), 1),
    (num.gravity_current_inertial_velocity, (4, 1, 1), 0.5),
    (num.gravity_current_mean_depth, (10, 5), 2),
    (num.buoyancy_advection_cfl, (-2, 0.1, 0.5), 0.4),
    (num.buoyancy_diffusion_number, (0.1, 0.1, 0.5), 0.04),
    (num.buoyancy_stable_time_step, (1, 0.5, 1, 0.8), 0.4),
]


@pytest.mark.parametrize("function,args,expected", CASES)
def test_analytical_benchmarks(function, args, expected):
    assert function(*args) == pytest.approx(expected)


@pytest.mark.parametrize("function,args,expected", CASES)
def test_vectorized_benchmarks(function, args, expected):
    if function is num.buoyancy_stable_time_step:
        return

    arrays = [np.array([x, x]) for x in args]

    np.testing.assert_allclose(
        function(*arrays),
        [expected, expected],
    )


@pytest.mark.parametrize("z", [0.1, 1, 10, 100])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.15])
@pytest.mark.parametrize("f", [0.001, 0.1, 1.0])
def test_pure_plume_identities(z, alpha, f):
    q = p.pure_plume_volume_flux(z, f, alpha)
    m = p.pure_plume_momentum_flux(z, f, alpha)
    w = p.pure_plume_velocity(z, f, alpha)
    b = p.pure_plume_buoyancy(z, f, alpha)
    r = p.pure_plume_radius(z, alpha)

    assert q == pytest.approx(np.pi * r**2 * w)
    assert m == pytest.approx(q * w)
    assert f == pytest.approx(q * b)

    assert p.plume_top_hat_radius(q, m) == pytest.approx(r)

    assert p.plume_volume_flux_gradient(m, alpha) == pytest.approx(5 * q / (3 * z))

    assert p.plume_momentum_flux_gradient(q, m, f) == pytest.approx(4 * m / (3 * z))

    assert fp.plume_source_parameter(q, m, f, alpha) == pytest.approx(1)


@pytest.mark.parametrize(
    "gamma,expected",
    [(0, "forced"), (0.5, "forced"), (1, "pure"), (2, "lazy")],
)
def test_source_regimes(gamma, expected):
    assert fp.plume_source_regime(gamma) == expected


def test_source_regime_vectorization():
    np.testing.assert_array_equal(
        fp.plume_source_regime([0.5, 1, 2]),
        ["forced", "pure", "lazy"],
    )


def test_gaussian_flux_integration():
    r = np.linspace(0, 8, 20001)
    u = jets.jet_gaussian_velocity(r, 2, 1)

    integrate = getattr(np, "trapezoid", None)

    if integrate is None:
        integrate = np.trapz

    q = integrate(2 * np.pi * r * u, r)
    m = integrate(2 * np.pi * r * u**2, r)

    assert q == pytest.approx(jets.jet_gaussian_volume_flux(2, 1), rel=1e-6)

    assert m == pytest.approx(jets.jet_gaussian_momentum_flux(2, 1), rel=1e-6)


def test_gravity_current_similarity():
    t = np.geomspace(1, 100, 100)
    x = num.gravity_current_inertial_position(t, 0.2, 0.5)

    slope = np.polyfit(np.log(t), np.log(x), 1)[0]

    assert slope == pytest.approx(2 / 3)

    h = num.gravity_current_mean_depth(0.5, x)

    np.testing.assert_allclose(h * x, 0.5)


def test_richardson_froude_identity():
    u = np.linspace(0.1, 2, 100)

    fr = gc.densimetric_froude_number(u, 0.2, 0.5)
    ri = gc.gravity_current_bulk_richardson_number(0.2, 0.5, u)

    np.testing.assert_allclose(ri * fr**2, 1)


def test_rk4_exponential():
    y = 1.0

    for i in range(100):
        y = num.buoyancy_rk4_step(
            lambda t, state: state,
            i * 0.01,
            y,
            0.01,
        )

    assert y == pytest.approx(np.e, rel=1e-8)


def test_rk4_convergence():
    errors = []

    for n in [10, 20, 40, 80]:
        y = 1.0

        for i in range(n):
            y = num.buoyancy_rk4_step(
                lambda t, state: state,
                i / n,
                y,
                1 / n,
            )

        errors.append(abs(y - np.e))

    order = np.log2(errors[-2] / errors[-1])

    assert 3.8 < order < 4.2


def test_integral_rhs():
    rhs = num.plume_integral_rhs([2, 4, 3], 0.1, 0.2)

    np.testing.assert_allclose(rhs, [0.4 * np.sqrt(np.pi), 1.5, -0.4])


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.15])
def test_numerical_pure_plume(alpha):
    z = np.linspace(1, 10, 1001)
    f = 0.1

    q0 = p.pure_plume_volume_flux(z[0], f, alpha)
    m0 = p.pure_plume_momentum_flux(z[0], f, alpha)

    result = num.solve_integral_plume(z, q0, m0, f, alpha)

    np.testing.assert_allclose(
        result["volume_flux"],
        p.pure_plume_volume_flux(z, f, alpha),
        rtol=1e-7,
    )

    np.testing.assert_allclose(
        result["momentum_flux"],
        p.pure_plume_momentum_flux(z, f, alpha),
        rtol=1e-7,
    )

    np.testing.assert_allclose(result["buoyancy_flux"], f)


def test_stratified_plume():
    result = num.solve_integral_plume(
        np.linspace(0, 1, 101),
        0.1,
        0.1,
        0.01,
        buoyancy_frequency_squared=0.001,
    )

    assert np.all(np.diff(result["volume_flux"]) > 0)
    assert np.all(np.diff(result["buoyancy_flux"]) < 0)


@pytest.mark.parametrize("velocity", [-1, 0, 1])
@pytest.mark.parametrize("diffusivity", [0, 0.001, 0.01])
def test_transport_conservation(velocity, diffusivity):
    x = np.arange(100) * 0.1
    initial = np.sin(2 * np.pi * x / 10)

    result = num.solve_buoyancy_advection_diffusion(
        initial, velocity, diffusivity, 0.1, 0.01, 100
    )

    assert np.max(np.abs(result["conservation_residual"])) < 1e-12

    assert np.max(result["buoyancy"]) <= 1 + 1e-12
    assert np.min(result["buoyancy"]) >= -1 - 1e-12


@pytest.mark.parametrize("velocity", [-1, 1])
def test_exact_unit_cfl_translation(velocity):
    initial = np.arange(20, dtype=float)

    result = num.solve_buoyancy_advection_diffusion(initial, velocity, 0, 1, 1, 5)

    np.testing.assert_allclose(
        result["buoyancy"][-1],
        np.roll(initial, 5 * velocity),
    )


def test_constant_transport():
    result = num.solve_buoyancy_advection_diffusion(
        np.ones(20), 1, 0.01, 0.1, 0.01, 100
    )

    np.testing.assert_allclose(result["buoyancy"], 1)


def test_zero_transport():
    initial = np.arange(20, dtype=float)

    result = num.solve_buoyancy_advection_diffusion(initial, 0, 0, 1, 1, 5)

    np.testing.assert_allclose(result["buoyancy"][-1], initial)

    assert np.isinf(num.buoyancy_stable_time_step(0, 0, 1))


INVALID_CASES = [
    (gc.gravity_current_reduced_gravity, (0, 1000)),
    (gc.gravity_current_velocity_scale, (-1, 1)),
    (gc.densimetric_froude_number, (1, 0, 1)),
    (gc.benjamin_froude_number, (1, 1)),
    (gc.benjamin_froude_number, (2, 1)),
    (gc.gravity_current_travel_time, (1, 0)),
    (gc.gravity_current_bulk_richardson_number, (1, 1, 0)),
    (jets.jet_nozzle_area, (0,)),
    (jets.jet_volume_flux, (1, -1)),
    (jets.jet_momentum_length_scale, (1, 0)),
    (jets.jet_centerline_velocity, (0, 1)),
    (jets.jet_gaussian_velocity, (0, 1, 0)),
    (jets.jet_dilution_ratio, (1, 0)),
    (p.pure_plume_radius, (0,)),
    (p.pure_plume_volume_flux, (1, 0)),
    (p.plume_top_hat_radius, (1, 0)),
    (p.plume_top_hat_velocity, (0, 1)),
    (p.plume_momentum_flux_gradient, (1, 0, 1)),
    (fp.plume_source_regime, (1, 1)),
    (fp.plume_stratification_length, (1, 0)),
    (fp.plume_characteristic_length, (1, 0)),
    (num.plume_integral_rhs, ([1, 2],)),
    (num.plume_integral_rhs, ([1, 0, 1],)),
    (num.buoyancy_stable_time_step, (1, 1, 1, 2)),
    (num.solve_integral_plume, ([1, 0], 1, 1, 1)),
    (num.solve_integral_plume, (1, 1, 1, 1)),
    (num.solve_buoyancy_advection_diffusion, ([1, 2], 1, 0, 1, 1, 1)),
    (num.solve_buoyancy_advection_diffusion, ([1, 2, 3], 2, 0, 1, 1, 1)),
    (num.solve_buoyancy_advection_diffusion, ([1, 2, 3], 1, 0, 1, 1, True)),
    (num.solve_buoyancy_advection_diffusion, ([1, 2, 3], 1, 0, 1, 1, 0)),
]


@pytest.mark.parametrize("function,args", INVALID_CASES)
def test_invalid_inputs(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize("function,args,expected", CASES)
def test_nonfinite_inputs(function, args, expected):
    invalid = (np.nan, *args[1:])

    with pytest.raises(ValueError):
        function(*invalid)


def test_nonfinite_rk4():
    with pytest.raises(ValueError):
        num.buoyancy_rk4_step(lambda t, y: np.nan, 0, 1, 0.1)


def test_public_inventory():
    import fluidmec.buoyancy as b
    import fluidmec.visualization as v

    assert len(b.__all__) == 108
    assert len(v.__all__) == 50

    for module in [b, v]:
        assert len(module.__all__) == len(set(module.__all__))

        for name in module.__all__:
            assert hasattr(module, name)
