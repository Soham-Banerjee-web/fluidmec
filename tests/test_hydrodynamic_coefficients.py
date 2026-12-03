"""Verification tests for hydrodynamic coefficients."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    added_mass_coefficient_from_inertia,
    added_mass_per_unit_length,
    cylinder_flow_parameters,
    diffraction_parameter,
    displaced_mass_per_unit_length,
    drag_inertia_ratio,
    equal_force_kc,
    hydrodynamic_force_regime,
    inertia_coefficient_from_added_mass,
    morison_applicability,
    morison_force_components,
    relative_member_diameter,
    relative_surface_roughness,
)


@pytest.mark.parametrize("velocity", [0.0, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("diameter", [0.1, 1.0, 4.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("nu", [1e-6, 1.5e-6])
def test_cylinder_flow_parameters(velocity, diameter, period, nu):
    re, kc, beta = cylinder_flow_parameters(velocity, diameter, period, nu)

    assert re == pytest.approx(velocity * diameter / nu)
    assert kc == pytest.approx(velocity * period / diameter)
    assert beta == pytest.approx(diameter**2 / (nu * period))

    if velocity > 0:
        assert beta == pytest.approx(re / kc)


@pytest.mark.parametrize("diameter", [0.1, 0.5, 1.0, 4.0])
@pytest.mark.parametrize("density", [998.2, 1000.0, 1025.0])
def test_displaced_mass(diameter, density):
    expected = density * np.pi * diameter**2 / 4.0

    assert displaced_mass_per_unit_length(diameter, density) == pytest.approx(expected)


@pytest.mark.parametrize("diameter", [0.1, 1.0, 4.0])
@pytest.mark.parametrize("ca", [0.0, 0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("density", [1000.0, 1025.0])
def test_added_mass(diameter, ca, density):
    expected = ca * density * np.pi * diameter**2 / 4.0

    assert added_mass_per_unit_length(diameter, ca, density) == pytest.approx(expected)


@pytest.mark.parametrize("ca", [0.0, 0.5, 1.0, 1.5, 2.0])
def test_coefficient_conversion(ca):
    cm = inertia_coefficient_from_added_mass(ca)

    assert cm == pytest.approx(1.0 + ca)
    assert added_mass_coefficient_from_inertia(cm) == pytest.approx(ca)


@pytest.mark.parametrize("kc", [0.0, 1.0, 4.0, 10.0, 20.0, 50.0])
@pytest.mark.parametrize("cd", [0.0, 0.5, 1.0, 1.5])
@pytest.mark.parametrize("cm", [0.5, 1.0, 2.0])
def test_drag_inertia_ratio(kc, cd, cm):
    expected = cd * kc / (np.pi**2 * cm)

    assert drag_inertia_ratio(kc, cd, cm) == pytest.approx(expected)


@pytest.mark.parametrize("cd", [0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("cm", [0.5, 1.0, 2.0, 3.0])
def test_equal_force_kc(cd, cm):
    kc = equal_force_kc(cd, cm)

    assert kc == pytest.approx(np.pi**2 * cm / cd)
    assert drag_inertia_ratio(kc, cd, cm) == pytest.approx(1.0)


@pytest.mark.parametrize("velocity", [0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize("diameter", [0.5, 2.0, 4.0])
@pytest.mark.parametrize("period", [4.0, 8.0, 12.0])
def test_ratio_against_morison(velocity, diameter, period):
    """Cross-check against independently calculated peak forces."""
    omega = 2.0 * np.pi / period
    time = np.linspace(0.0, period, 4001)

    u = velocity * np.cos(omega * time)
    a = -omega * velocity * np.sin(omega * time)

    drag, inertia, _ = morison_force_components(
        velocity=u,
        acceleration=a,
        diameter=diameter,
        drag_coefficient=1.0,
        inertia_coefficient=2.0,
    )

    measured_ratio = np.max(np.abs(drag)) / np.max(np.abs(inertia))

    kc = velocity * period / diameter

    assert measured_ratio == pytest.approx(
        drag_inertia_ratio(kc),
        rel=1e-10,
    )


@pytest.mark.parametrize(
    "kc, expected",
    [
        (0.0, "no_oscillation"),
        (1.0, "inertia_dominated"),
        (4.0, "inertia_dominated"),
        (10.0, "inertia_dominated"),
        (20.0, "comparable"),
        (30.0, "drag_dominated"),
        (100.0, "drag_dominated"),
    ],
)
def test_force_regime(kc, expected):
    assert hydrodynamic_force_regime(kc) == expected


@pytest.mark.parametrize("ratio", [0.98, 1.0, 1.02])
def test_comparable_regime(ratio):
    kc = ratio * equal_force_kc()

    assert hydrodynamic_force_regime(kc) == "comparable"


@pytest.mark.parametrize("roughness", [0.0, 0.001, 0.01, 0.1])
@pytest.mark.parametrize("diameter", [0.1, 1.0, 4.0])
def test_relative_roughness(roughness, diameter):
    assert relative_surface_roughness(roughness, diameter) == pytest.approx(
        roughness / diameter
    )


@pytest.mark.parametrize("diameter", [0.1, 1.0, 4.0, 10.0])
@pytest.mark.parametrize("wavelength", [10.0, 50.0, 100.0])
def test_diffraction_parameter(diameter, wavelength):
    relative = relative_member_diameter(diameter, wavelength)

    assert relative == pytest.approx(diameter / wavelength)

    assert diffraction_parameter(diameter, wavelength) == pytest.approx(
        2.0 * np.pi * relative
    )


@pytest.mark.parametrize(
    "diameter, wavelength, expected",
    [
        (1.0, 100.0, "slender_member"),
        (4.0, 100.0, "slender_member"),
        (10.0, 50.0, "slender_member"),
        (11.0, 50.0, "diffraction_review_required"),
        (20.0, 50.0, "diffraction_review_required"),
    ],
)
def test_morison_applicability(diameter, wavelength, expected):
    assert morison_applicability(diameter, wavelength) == expected


def test_custom_applicability_threshold():
    assert (
        morison_applicability(4.0, 30.0, threshold=0.1) == "diffraction_review_required"
    )


def test_custom_regime_tolerance():
    kc = 1.1 * equal_force_kc()

    assert hydrodynamic_force_regime(kc, tolerance=0.2) == "comparable"


def test_flow_parameter_broadcasting():
    velocity = np.array([0.5, 1.0, 2.0])[:, None]
    diameter = np.array([1.0, 2.0, 4.0])[None, :]

    re, kc, beta = cylinder_flow_parameters(velocity, diameter, 8.0, 1e-6)

    assert re.shape == (3, 3)
    assert kc.shape == (3, 3)
    assert beta.shape == (3, 3)

    np.testing.assert_allclose(beta, re / kc)


def test_mass_array():
    diameter = np.array([1.0, 2.0, 4.0])

    result = added_mass_per_unit_length(diameter)

    np.testing.assert_allclose(
        result,
        1025.0 * np.pi * diameter**2 / 4.0,
    )


def test_coefficient_array():
    ca = np.array([0.0, 0.5, 1.0, 2.0])
    cm = inertia_coefficient_from_added_mass(ca)

    np.testing.assert_allclose(cm, ca + 1.0)
    np.testing.assert_allclose(added_mass_coefficient_from_inertia(cm), ca)


def test_regime_array():
    result = hydrodynamic_force_regime([0.0, 4.0, 20.0, 50.0])

    np.testing.assert_array_equal(
        result,
        [
            "no_oscillation",
            "inertia_dominated",
            "comparable",
            "drag_dominated",
        ],
    )


def test_applicability_array():
    result = morison_applicability([1.0, 4.0, 10.0, 20.0], 50.0)

    np.testing.assert_array_equal(
        result,
        [
            "slender_member",
            "slender_member",
            "slender_member",
            "diffraction_review_required",
        ],
    )


def test_scalar_outputs():
    result = cylinder_flow_parameters(2.0, 4.0, 8.0, 1e-6)

    assert all(isinstance(x, float) for x in result)
    assert isinstance(drag_inertia_ratio(4.0), float)
    assert isinstance(hydrodynamic_force_regime(4.0), str)


@pytest.mark.parametrize(
    "function, args",
    [
        (cylinder_flow_parameters, (-1, 4, 8, 1e-6)),
        (cylinder_flow_parameters, (2, 0, 8, 1e-6)),
        (cylinder_flow_parameters, (2, 4, 0, 1e-6)),
        (cylinder_flow_parameters, (2, 4, 8, 0)),
        (displaced_mass_per_unit_length, (0,)),
        (displaced_mass_per_unit_length, (4, -1)),
        (added_mass_per_unit_length, (4, -1)),
        (inertia_coefficient_from_added_mass, (-1,)),
        (added_mass_coefficient_from_inertia, (0.5,)),
        (drag_inertia_ratio, (-1,)),
        (drag_inertia_ratio, (4, -1, 2)),
        (drag_inertia_ratio, (4, 1, 0)),
        (equal_force_kc, (0, 2)),
        (equal_force_kc, (1, 0)),
        (relative_surface_roughness, (-1, 4)),
        (relative_surface_roughness, (0.1, 0)),
        (relative_member_diameter, (0, 100)),
        (relative_member_diameter, (4, 0)),
        (diffraction_parameter, (4, -100)),
        (morison_applicability, (-1, 100)),
    ],
)
def test_invalid_parameters(function, args):
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "function",
    [
        inertia_coefficient_from_added_mass,
        added_mass_coefficient_from_inertia,
        drag_inertia_ratio,
        displaced_mass_per_unit_length,
        equal_force_kc,
    ],
)
def test_nonfinite_parameters(value, function):
    with pytest.raises(ValueError):
        function(value)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.1, np.nan, np.inf, [0.2]])
def test_invalid_applicability_threshold(threshold):
    with pytest.raises(ValueError):
        morison_applicability(4.0, 100.0, threshold=threshold)


@pytest.mark.parametrize("tolerance", [-0.1, 1.0, 2.0, np.nan, np.inf, [0.1]])
def test_invalid_regime_tolerance(tolerance):
    with pytest.raises(ValueError):
        hydrodynamic_force_regime(4.0, tolerance=tolerance)
