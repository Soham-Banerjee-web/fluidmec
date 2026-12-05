"""Sediment erosion, deposition and conservative bed exchange.

All dimensional quantities use SI units.

Mass concentrations are expressed in kg/m3.
Exchange fluxes are expressed in kg/m2/s.
Sediment inventories are expressed in kg/m2.

Positive net exchange represents erosion into suspension.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import (
    _non_negative,
    _positive,
)


def _scalar(value, name, positive=False):
    """Validate a nonnegative or positive scalar."""
    validator = _positive if positive else _non_negative
    array = np.asarray(validator(value, name))

    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")

    return float(array)


def _finite_result(value):
    """Reject nonfinite numerical results."""
    if not np.all(np.isfinite(value)):
        raise ValueError("Calculation produced a nonfinite result.")

    return format_output(value)


def erosion_stress_ratio(bed_stress, critical_stress):
    """Calculate the applied-to-critical erosion stress ratio."""
    tau = _non_negative(bed_stress, "bed_stress")
    critical = _positive(critical_stress, "critical_stress")

    return _finite_result(tau / critical)


def partheniades_erosion_flux(
    bed_stress,
    critical_erosion_stress,
    erodibility,
    exponent=1.0,
):
    """Calculate cohesive erosion mass flux in kg/m2/s.

    The default exponent recovers the linear excess-stress
    Partheniades erosion model.
    """
    m = _non_negative(erodibility, "erodibility")
    n = _positive(exponent, "exponent")

    ratio = erosion_stress_ratio(
        bed_stress,
        critical_erosion_stress,
    )

    excess = np.maximum(ratio - 1.0, 0.0)

    return _finite_result(m * excess**n)


def krone_deposition_efficiency(
    bed_stress,
    critical_deposition_stress,
):
    """Calculate the dimensionless Krone deposition efficiency."""
    ratio = erosion_stress_ratio(
        bed_stress,
        critical_deposition_stress,
    )

    return format_output(np.maximum(1.0 - ratio, 0.0))


def krone_deposition_flux(
    bed_stress,
    critical_deposition_stress,
    settling_velocity,
    near_bed_mass_concentration,
):
    """Calculate cohesive deposition mass flux in kg/m2/s."""
    ws = _non_negative(settling_velocity, "settling_velocity")

    cb = _non_negative(
        near_bed_mass_concentration,
        "near_bed_mass_concentration",
    )

    efficiency = krone_deposition_efficiency(
        bed_stress,
        critical_deposition_stress,
    )

    return _finite_result(ws * cb * efficiency)


def van_rijn_reference_concentration(
    diameter,
    reference_elevation,
    dimensionless_diameter,
    grain_shields,
    critical_shields,
):
    """Calculate equilibrium volumetric reference concentration.

    Uses the van Rijn (1984) reference concentration relation.
    Grain-related rather than total bed stress is required.

    This dilute-suspension implementation rejects predicted
    concentrations greater than or equal to one.
    """
    d = _positive(diameter, "diameter")

    a = _positive(reference_elevation, "reference_elevation")

    dstar = _positive(
        dimensionless_diameter,
        "dimensionless_diameter",
    )

    theta = _non_negative(grain_shields, "grain_shields")

    theta_cr = _positive(critical_shields, "critical_shields")

    if np.any(a < d):
        raise ValueError("Reference elevation must be at least one diameter.")

    stage = np.maximum(theta / theta_cr - 1.0, 0.0)

    concentration = 0.015 * (d / a) * stage**1.5 / dstar**0.3

    if np.any(concentration >= 1.0):
        raise ValueError("Predicted concentration is outside physical bounds.")

    return _finite_result(concentration)


def noncohesive_exchange_fluxes(
    settling_velocity,
    equilibrium_reference_concentration,
    actual_reference_concentration,
    particle_density,
):
    """Calculate noncohesive erosion and deposition mass fluxes.

    Both concentration inputs are volumetric fractions.
    Returns a dictionary containing erosion, deposition and
    signed net exchange in kg/m2/s.
    """
    ws = _non_negative(settling_velocity, "settling_velocity")

    ceq = _non_negative(
        equilibrium_reference_concentration,
        "equilibrium_reference_concentration",
    )

    ca = _non_negative(
        actual_reference_concentration,
        "actual_reference_concentration",
    )

    rho_p = _positive(particle_density, "particle_density")

    if np.any(ceq > 1.0) or np.any(ca > 1.0):
        raise ValueError("Volumetric concentration cannot exceed one.")

    ws, ceq, ca, rho_p = np.broadcast_arrays(ws, ceq, ca, rho_p)

    erosion = _finite_result(ws * rho_p * ceq)
    deposition = _finite_result(ws * rho_p * ca)

    return {
        "erosion_flux": erosion,
        "deposition_flux": deposition,
        "net_exchange": net_sediment_exchange(erosion, deposition),
    }


def net_sediment_exchange(erosion_flux, deposition_flux):
    """Calculate signed upward sediment exchange in kg/m2/s."""
    erosion = _non_negative(erosion_flux, "erosion_flux")

    deposition = _non_negative(deposition_flux, "deposition_flux")

    return _finite_result(erosion - deposition)


def sediment_exchange_status(
    erosion_flux,
    deposition_flux,
    tolerance=1e-12,
):
    """Classify erosion, deposition or zero net exchange.

    Tolerance is an absolute mass-flux tolerance in kg/m2/s.
    """
    tol = _scalar(tolerance, "tolerance")

    net = np.asarray(net_sediment_exchange(erosion_flux, deposition_flux))

    status = np.where(
        net > tol,
        "erosion",
        np.where(
            net < -tol,
            "deposition",
            "equilibrium",
        ),
    )

    return status.item() if status.ndim == 0 else status


def equilibrium_mass_concentration(
    erosion_flux,
    deposition_velocity,
):
    """Calculate E/kd in kg/m3.

    A strictly positive deposition velocity is required.
    """
    erosion = _non_negative(erosion_flux, "erosion_flux")

    kd = _positive(deposition_velocity, "deposition_velocity")

    return _finite_result(erosion / kd)


def analytical_exchange_concentration(
    time,
    initial_concentration,
    water_depth,
    erosion_flux,
    deposition_velocity,
):
    """Solve h*dC/dt = E - kd*C for constant coefficients.

    Assumes unlimited sediment supply and constant water depth.
    """
    t = _non_negative(time, "time")

    c0 = _non_negative(initial_concentration, "initial_concentration")

    h = _positive(water_depth, "water_depth")

    erosion = _non_negative(erosion_flux, "erosion_flux")

    kd = _non_negative(deposition_velocity, "deposition_velocity")

    t, c0, h, erosion, kd = np.broadcast_arrays(t, c0, h, erosion, kd)

    result = np.empty(t.shape, dtype=float)

    pure_erosion = kd == 0

    result[pure_erosion] = (
        c0[pure_erosion] + erosion[pure_erosion] * t[pure_erosion] / h[pure_erosion]
    )

    active = ~pure_erosion

    x = kd[active] * t[active] / h[active]

    # Stable evaluation of (1-exp(-x))/x.
    factor = np.ones_like(x)

    np.divide(
        -np.expm1(-x),
        x,
        out=factor,
        where=x != 0,
    )

    result[active] = (
        c0[active] * np.exp(-x) + erosion[active] * t[active] / h[active] * factor
    )

    return _finite_result(result)


def explicit_exchange_step(
    concentration,
    water_depth,
    erosion_flux,
    deposition_velocity,
    time_step,
):
    """Advance concentration by one positivity-preserving step.

    Requires kd*dt/h <= 1.
    Assumes unlimited available bed sediment.
    """
    cv = _non_negative(concentration, "concentration")

    h = _positive(water_depth, "water_depth")

    erosion = _non_negative(erosion_flux, "erosion_flux")

    kd = _non_negative(deposition_velocity, "deposition_velocity")

    dt = _positive(time_step, "time_step")

    stability = kd * dt / h

    if np.any(stability > 1.0):
        raise ValueError("Time step violates positivity condition kd*dt/h <= 1.")

    result = (1.0 - stability) * cv + erosion * dt / h

    return _finite_result(result)


def _step_values(value, n_steps, name):
    """Broadcast scalar or validate interval-based forcing."""
    array = np.asarray(
        _non_negative(value, name),
        dtype=float,
    )

    if array.ndim == 0:
        return np.full(n_steps, float(array))

    if array.shape != (n_steps,):
        raise ValueError(f"{name} must be scalar or have one value per interval.")

    return array


def simulate_sediment_exchange(
    time,
    initial_concentration,
    water_depth,
    initial_bed_mass,
    erosion_flux,
    deposition_velocity,
):
    """Simulate conservative exchange in a closed water column.

    Parameters
    ----------
    time : array_like
        Strictly increasing one-dimensional time grid in seconds.
    initial_concentration : float
        Initial depth-averaged mass concentration in kg/m3.
    water_depth : float
        Constant water depth in m.
    initial_bed_mass : float
        Available erodible bed inventory in kg/m2.
    erosion_flux : float or array_like
        Requested erosion flux in kg/m2/s.
        Arrays contain one value per time interval.
    deposition_velocity : float or array_like
        Effective deposition velocity in m/s.
        Arrays contain one value per time interval.

    Returns
    -------
    dict
        State histories at time nodes, realised fluxes over
        intervals and mass conservation diagnostics.

    Notes
    -----
    Erosion is limited by available bed mass.
    Deposition is limited by available suspended mass.
    Deposited sediment becomes available for future erosion.
    """
    t = np.asarray(
        _non_negative(time, "time"),
        dtype=float,
    )

    if t.ndim != 1 or t.size < 2:
        raise ValueError("Time must be a 1D grid with at least two nodes.")

    dt = np.diff(t)

    if np.any(dt <= 0):
        raise ValueError("Time grid must be strictly increasing.")

    h = _scalar(water_depth, "water_depth", positive=True)

    c0 = _scalar(
        initial_concentration,
        "initial_concentration",
    )

    b0 = _scalar(initial_bed_mass, "initial_bed_mass")

    n_steps = t.size - 1

    erosion = _step_values(erosion_flux, n_steps, "erosion_flux")

    kd = _step_values(
        deposition_velocity,
        n_steps,
        "deposition_velocity",
    )

    stability = kd * dt / h

    if np.any(stability > 1.0):
        raise ValueError("Time grid violates positivity condition kd*dt/h <= 1.")

    suspended = np.zeros(t.size)
    bed = np.zeros(t.size)

    actual_erosion = np.zeros(n_steps)
    actual_deposition = np.zeros(n_steps)

    suspended[0] = h * c0
    bed[0] = b0

    total_initial = suspended[0] + bed[0]

    _finite_result(total_initial)

    for i in range(n_steps):
        eroded = min(
            erosion[i] * dt[i],
            bed[i],
        )

        deposited = min(
            stability[i] * suspended[i],
            suspended[i],
        )

        suspended[i + 1] = suspended[i] - deposited + eroded

        bed[i + 1] = bed[i] - eroded + deposited

        actual_erosion[i] = eroded / dt[i]
        actual_deposition[i] = deposited / dt[i]

    total = suspended + bed

    _finite_result(total)

    concentration = suspended / h

    _finite_result(concentration)

    return {
        "time": t,
        "interval_time": t[:-1] + dt / 2.0,
        "concentration": concentration,
        "suspended_mass": suspended,
        "bed_mass": bed,
        "total_mass": total,
        "erosion_flux": actual_erosion,
        "deposition_flux": actual_deposition,
        "net_exchange": (actual_erosion - actual_deposition),
        "mass_balance_error": total - total_initial,
        "stability_number": stability,
    }
