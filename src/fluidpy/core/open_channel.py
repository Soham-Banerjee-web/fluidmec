"""
Open-channel hydraulics.

Includes channel geometry, uniform flow, specific energy,
critical depth, normal depth and hydraulic jumps.

All dimensional quantities use SI units.
"""

from numpy.typing import ArrayLike

from ._dependencies import np
from ._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from .constants import ENGINEERING_GRAVITY
from .dimensionless import froude_number


def _validate_geometry(bed_width, depth, side_slope):
    """Validate trapezoidal channel geometry."""

    b = validate_non_negative(bed_width, "Bed width")

    y = validate_non_negative(depth, "Water depth")

    m = validate_non_negative(side_slope, "Side slope")

    b, y, m = np.broadcast_arrays(b, y, m)

    if np.any((b == 0) & (m == 0)):
        raise ValueError("Bed width and side slope cannot both be zero.")

    return b, y, m


def trapezoidal_area(
    bed_width: ArrayLike,
    depth: ArrayLike,
    side_slope: ArrayLike = 0.0,
) -> float | np.ndarray:
    """
    Calculate cross-sectional flow area in m².

    A = b*y + m*y²
    """

    b, y, m = _validate_geometry(bed_width, depth, side_slope)

    return format_output(b * y + m * y**2)


def trapezoidal_wetted_perimeter(
    bed_width: ArrayLike,
    depth: ArrayLike,
    side_slope: ArrayLike = 0.0,
) -> float | np.ndarray:
    """
    Calculate wetted perimeter in metres.

    P = b + 2*y*sqrt(1 + m²)

    Returns zero for a completely dry channel.
    """

    b, y, m = _validate_geometry(bed_width, depth, side_slope)

    result = np.where(
        y == 0,
        0.0,
        b + 2 * y * np.sqrt(1 + m**2),
    )

    return format_output(result)


def trapezoidal_top_width(
    bed_width: ArrayLike,
    depth: ArrayLike,
    side_slope: ArrayLike = 0.0,
) -> float | np.ndarray:
    """
    Calculate geometric top width in metres.

    T = b + 2*m*y
    """

    b, y, m = _validate_geometry(bed_width, depth, side_slope)

    return format_output(b + 2 * m * y)


def hydraulic_radius(
    area: ArrayLike,
    wetted_perimeter: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate hydraulic radius in metres.

    R = A / P
    """

    area = validate_non_negative(area, "Area")

    perimeter = validate_positive(wetted_perimeter, "Wetted perimeter")

    return format_output(area / perimeter)


def hydraulic_depth(
    area: ArrayLike,
    top_width: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate hydraulic depth in metres.

    Dh = A / T
    """

    area = validate_non_negative(area, "Area")

    width = validate_positive(top_width, "Top width")

    return format_output(area / width)


def manning_velocity(
    hydraulic_radius: ArrayLike,
    slope: ArrayLike,
    roughness: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate mean uniform-flow velocity in m/s.

    U = R^(2/3) * sqrt(S) / n
    """

    radius = validate_non_negative(hydraulic_radius, "Hydraulic radius")

    slope = validate_non_negative(slope, "Friction slope")

    n = validate_positive(roughness, "Manning roughness")

    result = radius ** (2.0 / 3.0) * np.sqrt(slope) / n

    return format_output(result)


def manning_discharge(
    area: ArrayLike,
    hydraulic_radius: ArrayLike,
    slope: ArrayLike,
    roughness: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate uniform-flow discharge in m³/s.

    Q = A * R^(2/3) * sqrt(S) / n
    """

    area = validate_non_negative(area, "Area")

    velocity = manning_velocity(
        hydraulic_radius,
        slope,
        roughness,
    )

    return format_output(area * velocity)


def chezy_velocity(
    hydraulic_radius: ArrayLike,
    slope: ArrayLike,
    coefficient: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate Chézy mean velocity in m/s.

    U = C * sqrt(R*S)
    """

    radius = validate_non_negative(hydraulic_radius, "Hydraulic radius")

    slope = validate_non_negative(slope, "Friction slope")

    coefficient = validate_positive(coefficient, "Chezy coefficient")

    return format_output(coefficient * np.sqrt(radius * slope))


def specific_energy(
    depth: ArrayLike,
    velocity: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    alpha: ArrayLike = 1.0,
) -> float | np.ndarray:
    """
    Calculate specific energy head in metres.

    E = y + alpha*U²/(2*g)

    Alpha is the kinetic energy correction coefficient.
    """

    depth = validate_non_negative(depth, "Water depth")

    velocity = as_float_array(velocity, "Velocity")

    gravity = validate_positive(gravity, "Gravity")

    alpha = validate_positive(alpha, "Energy correction coefficient")

    if np.any(alpha < 1):
        raise ValueError("Energy correction coefficient must be >= 1.")

    return format_output(depth + alpha * velocity**2 / (2 * gravity))


def critical_depth(
    unit_discharge: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate critical depth for a rectangular channel.

    yc = (q²/g)^(1/3)

    Assumes a kinetic energy correction factor of one.
    """

    q = as_float_array(unit_discharge, "Unit discharge")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(np.cbrt(q**2 / gravity))


def _scalar(value, name, validator):
    """Validate a scalar solver parameter."""

    result = validator(value, name)

    if result.ndim != 0:
        raise ValueError(f"{name} must be scalar.")

    return float(result)


def normal_depth(
    discharge: float,
    bed_width: float,
    slope: float,
    roughness: float,
    side_slope: float = 0.0,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
) -> float:
    """
    Solve Manning's equation for normal depth.

    Supports rectangular, trapezoidal and triangular
    prismatic channels.

    Uses automatic root bracketing followed by bisection.

    Parameters
    ----------
    discharge : float
        Flow discharge in m³/s.
    bed_width : float
        Channel bed width in metres.
    slope : float
        Positive bed slope.
    roughness : float
        Manning roughness coefficient.
    side_slope : float
        Horizontal-to-vertical side slope.
    tolerance : float
        Absolute depth tolerance in metres.
    max_iterations : int
        Maximum bisection iterations.

    Returns
    -------
    float
        Normal water depth in metres.
    """

    Q = _scalar(
        discharge,
        "Discharge",
        validate_non_negative,
    )

    b = _scalar(
        bed_width,
        "Bed width",
        validate_non_negative,
    )

    S = _scalar(
        slope,
        "Bed slope",
        validate_positive,
    )

    n = _scalar(
        roughness,
        "Manning roughness",
        validate_positive,
    )

    m = _scalar(
        side_slope,
        "Side slope",
        validate_non_negative,
    )

    tol = _scalar(
        tolerance,
        "Tolerance",
        validate_positive,
    )

    if b == 0 and m == 0:
        raise ValueError("Invalid channel geometry.")

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("Maximum iterations must be a positive integer.")

    if Q == 0:
        return 0.0

    def residual(y):
        """Calculated discharge minus target discharge."""

        if y == 0:
            return -Q

        area = b * y + m * y**2

        perimeter = b + 2 * y * np.sqrt(1 + m**2)

        radius = area / perimeter

        calculated = area * radius ** (2.0 / 3.0) * np.sqrt(S) / n

        return calculated - Q

    # Stage 1: bracket the positive root.

    lower = 0.0
    upper = 1.0

    for _ in range(100):
        if residual(upper) >= 0:
            break

        upper *= 2

    else:
        raise RuntimeError("Unable to bracket normal depth.")

    # Stage 2: bisection.

    for _ in range(max_iterations):
        midpoint = (lower + upper) / 2.0

        value = residual(midpoint)

        if value == 0:
            return float(midpoint)

        if (upper - lower) / 2.0 <= tol:
            return float(midpoint)

        if value > 0:
            upper = midpoint

        else:
            lower = midpoint

    raise RuntimeError("Normal-depth solver did not converge.")


def sequent_depth(
    upstream_depth: ArrayLike,
    upstream_froude: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate downstream hydraulic jump depth.

    Assumes a horizontal rectangular channel.

    y2 = y1 * (sqrt(1 + 8*Fr1²) - 1) / 2
    """

    y1 = validate_positive(upstream_depth, "Upstream depth")

    fr = validate_positive(upstream_froude, "Upstream Froude number")

    if np.any(fr < 1):
        raise ValueError("Hydraulic jump requires Fr >= 1.")

    result = y1 * (np.sqrt(1 + 8 * fr**2) - 1) / 2

    return format_output(result)


def hydraulic_jump_energy_loss(
    upstream_depth: ArrayLike,
    downstream_depth: ArrayLike,
) -> float | np.ndarray:
    """
    Calculate hydraulic jump energy loss in metres.

    Assumes conjugate depths in a horizontal
    rectangular channel.

    dE = (y2-y1)³ / (4*y1*y2)
    """

    y1 = validate_positive(upstream_depth, "Upstream depth")

    y2 = validate_positive(downstream_depth, "Downstream depth")

    if np.any(y2 < y1):
        raise ValueError("Downstream depth must be >= upstream depth.")

    return format_output((y2 - y1) ** 3 / (4 * y1 * y2))


def specific_force(
    depth: ArrayLike,
    unit_discharge: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
) -> float | np.ndarray:
    """
    Calculate momentum function per unit width.

    Rectangular channel, momentum correction factor = 1.

    M = y²/2 + q²/(g*y)

    Returns units of m².
    """

    depth = validate_positive(depth, "Water depth")

    q = as_float_array(unit_discharge, "Unit discharge")

    gravity = validate_positive(gravity, "Gravity")

    return format_output(depth**2 / 2 + q**2 / (gravity * depth))


def flow_regime(
    velocity: ArrayLike,
    hydraulic_depth: ArrayLike,
    gravity: ArrayLike = ENGINEERING_GRAVITY,
    tolerance: float = 1e-6,
) -> str | np.ndarray:
    """
    Classify open-channel flow using Froude number.

    Returns:
        "subcritical"
        "critical"
        "supercritical"

    Scalar inputs return a string.
    Array inputs return a NumPy string array.
    """

    tol = _scalar(
        tolerance,
        "Tolerance",
        validate_non_negative,
    )

    if tol >= 1:
        raise ValueError("Froude tolerance must be less than 1.")

    fr = np.asarray(
        froude_number(
            velocity,
            hydraulic_depth,
            gravity,
        ),
        dtype=float,
    )

    result = np.where(
        np.abs(fr - 1) <= tol,
        "critical",
        np.where(
            fr < 1,
            "subcritical",
            "supercritical",
        ),
    )

    if result.ndim == 0:
        return str(result.item())

    return result
