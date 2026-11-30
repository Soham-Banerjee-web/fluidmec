"""
Pipe friction, mechanical energy losses and pump power.

All quantities use SI units.
All friction factors use the Darcy convention.

Turbulent correlations assume fully developed,
single-phase internal flow.
"""

from ._dependencies import np
from numpy.typing import ArrayLike

from ._validation import (
    as_float_array,
    validate_positive,
    validate_non_negative,
    format_output,
)

from .constants import (
    ENGINEERING_GRAVITY,
    WATER_DENSITY,
)


def relative_roughness(
    roughness: ArrayLike,
    diameter: ArrayLike,
) -> float | np.ndarray:
    """Calculate dimensionless relative roughness."""

    epsilon = validate_non_negative(roughness, "Absolute roughness")

    diameter = validate_positive(diameter, "Diameter")

    return format_output(epsilon / diameter)


def _validate_turbulent_inputs(
    reynolds_number: ArrayLike,
    relative_roughness: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate turbulent correlation inputs."""

    re = validate_positive(reynolds_number, "Reynolds number")

    roughness = validate_non_negative(relative_roughness, "Relative roughness")

    if np.any(re < 4000):
        raise ValueError(
            "Turbulent friction correlations require Reynolds number >= 4000."
        )

    if np.any(roughness > 0.05):
        raise ValueError("Relative roughness exceeds the supported limit of 0.05.")

    return np.broadcast_arrays(re, roughness)


def laminar_friction_factor(
    reynolds_number: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Darcy friction factor for laminar flow.

    f = 64 / Re

    Valid for fully developed circular pipe flow.
    """

    re = validate_positive(reynolds_number, "Reynolds number")

    if np.any(re >= 2300):
        raise ValueError("Laminar model requires Re < 2300.")

    return format_output(64.0 / re)


def haaland_friction_factor(
    reynolds_number: ArrayLike,
    relative_roughness: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate turbulent Darcy factor using Haaland."""

    re, roughness = _validate_turbulent_inputs(reynolds_number, relative_roughness)

    x = -1.8 * np.log10((roughness / 3.7) ** 1.11 + 6.9 / re)

    return format_output(1.0 / x**2)


def swamee_jain_friction_factor(
    reynolds_number: ArrayLike,
    relative_roughness: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Calculate turbulent Darcy factor using Swamee-Jain."""

    re, roughness = _validate_turbulent_inputs(reynolds_number, relative_roughness)

    # Conservative lower limit for this approximation.
    if np.any(re < 5000):
        raise ValueError("Swamee-Jain requires Re >= 5000 in this implementation.")

    denominator = np.log10(roughness / 3.7 + 5.74 / re**0.9)

    return format_output(0.25 / denominator**2)


def colebrook_friction_factor(
    reynolds_number: ArrayLike,
    relative_roughness: ArrayLike = 0.0,
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> float | np.ndarray:
    """
    Solve the Colebrook-White equation iteratively.

    Uses fixed-point iteration with a Haaland
    initial estimate.

    Raises RuntimeError if convergence fails.
    """

    re, roughness = _validate_turbulent_inputs(reynolds_number, relative_roughness)

    tol = validate_positive(tolerance, "Tolerance")

    if tol.ndim != 0:
        raise ValueError("Tolerance must be scalar.")

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("Maximum iterations must be a positive integer.")

    initial_f = haaland_friction_factor(re, roughness)

    x = 1.0 / np.sqrt(initial_f)

    for _ in range(max_iterations):
        x_next = -2.0 * np.log10(roughness / 3.7 + 2.51 * x / re)

        error = np.abs(x_next - x)

        threshold = tol * np.maximum(1.0, np.abs(x_next))

        if np.all(error <= threshold):
            return format_output(1.0 / x_next**2)

        x = x_next

    raise RuntimeError(
        f"Colebrook solver did not converge within {max_iterations} iterations."
    )


def darcy_friction_factor(
    reynolds_number: ArrayLike,
    relative_roughness: ArrayLike = 0.0,
    method: str = "colebrook",
    transition: str = "raise",
) -> float | np.ndarray:
    """
    Select a Darcy friction factor by flow regime.

    Re < 2300:
        Laminar circular pipe model.

    2300 <= Re < 4000:
        Raise ValueError by default.

    Re >= 4000:
        Selected turbulent correlation.

    transition="interpolate" enables an empirical
    linear interpolation across the transition region.
    """

    re = validate_positive(reynolds_number, "Reynolds number")

    roughness = validate_non_negative(relative_roughness, "Relative roughness")

    if np.any(roughness > 0.05):
        raise ValueError("Relative roughness must not exceed 0.05.")

    methods = {
        "colebrook": colebrook_friction_factor,
        "haaland": haaland_friction_factor,
        "swamee_jain": swamee_jain_friction_factor,
    }

    if method not in methods:
        raise ValueError(f"Unknown friction factor method: {method}")

    if transition not in ("raise", "interpolate"):
        raise ValueError("Transition must be 'raise' or 'interpolate'.")

    solver = methods[method]

    re, roughness = np.broadcast_arrays(re, roughness)

    result = np.empty(re.shape, dtype=float)

    laminar = re < 2300

    transitional = (re >= 2300) & (re < 4000)

    turbulent = re >= 4000

    if np.any(laminar):
        result[laminar] = 64.0 / re[laminar]

    if np.any(turbulent):
        result[turbulent] = solver(
            re[turbulent],
            roughness[turbulent],
        )

    if np.any(transitional):
        if transition == "raise":
            raise ValueError(
                "Friction factor is uncertain in the transitional flow regime."
            )

        if method == "swamee_jain":
            raise ValueError(
                "Transition interpolation is unavailable "
                "with Swamee-Jain because its supported "
                "range begins at Re = 5000."
            )

        f_laminar = 64.0 / 2300

        f_turbulent = solver(
            4000,
            roughness[transitional],
        )

        weight = (re[transitional] - 2300) / (4000 - 2300)

        result[transitional] = (1 - weight) * f_laminar + weight * f_turbulent

    return format_output(result)


def darcy_head_loss(
    friction_factor: ArrayLike,
    length: ArrayLike,
    diameter: ArrayLike,
    velocity: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate major pipe head loss in metres.

    hf = f * (L / D) * U² / (2g)
    """

    f = validate_non_negative(friction_factor, "Friction factor")

    length = validate_non_negative(length, "Pipe length")

    diameter = validate_positive(diameter, "Diameter")

    velocity = as_float_array(velocity, "Velocity")

    gravity = validate_positive(gravity, "Gravity")

    result = f * length / diameter * velocity**2 / (2 * gravity)

    return format_output(result)


def minor_head_loss(
    loss_coefficient: ArrayLike,
    velocity: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate local head loss in metres.

    hm = K * U² / (2g)
    """

    coefficient = validate_non_negative(loss_coefficient, "Loss coefficient")

    velocity = as_float_array(velocity, "Velocity")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(coefficient * velocity**2 / (2 * gravity))


def pressure_loss(
    head_loss: ArrayLike,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Convert dissipative head loss to pressure equivalent.

    delta_p = rho * g * hL

    Returns pressure loss magnitude in Pa.
    """

    head_loss = validate_non_negative(head_loss, "Head loss")

    density = validate_positive(density, "Density")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(density * gravity * head_loss)


def extended_bernoulli_head(
    initial_head: ArrayLike,
    pump_head: ArrayLike = 0.0,
    turbine_head: ArrayLike = 0.0,
    head_loss: ArrayLike = 0.0,
) -> float | np.ndarray:
    """
    Calculate downstream mechanical energy head.

    H2 = H1 + hp - ht - hL

    Returns total energy head in metres.
    """

    initial_head = as_float_array(initial_head, "Initial head")

    pump_head = validate_non_negative(pump_head, "Pump head")

    turbine_head = validate_non_negative(turbine_head, "Turbine head")

    head_loss = validate_non_negative(head_loss, "Head loss")

    return format_output(initial_head + pump_head - turbine_head - head_loss)


def pump_power(
    discharge: ArrayLike,
    pump_head: ArrayLike,
    efficiency: ArrayLike = 1.0,
    density: ArrayLike = WATER_DENSITY,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate required pump input power in watts.

    P = rho * g * Q * hp / efficiency
    """

    discharge = validate_non_negative(discharge, "Discharge")

    pump_head = validate_non_negative(pump_head, "Pump head")

    efficiency = validate_positive(efficiency, "Efficiency")

    if np.any(efficiency > 1):
        raise ValueError("Efficiency must not exceed 1.")

    density = validate_positive(density, "Density")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(density * gravity * discharge * pump_head / efficiency)
