"""Conservative one-dimensional sediment morphodynamics.

All dimensional quantities use SI units.

Bed elevation is positive upward. Bedload flux is signed
and positive in the positive x direction.

The linear transport closure is intended for numerical
verification and simplified morphodynamic analysis.
"""

import numpy as np

from fluidmec.core._validation import format_output
from fluidmec.sediment.properties import _non_negative, _positive


def _finite(value, name):
    """Return a finite floating-point array."""
    array = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")

    return array


def _porosity(value):
    """Validate bed porosity."""
    array = _non_negative(value, "porosity")

    if np.any(array >= 1):
        raise ValueError("Porosity must be less than one.")

    return array


def _scalar(value, name):
    """Require a finite scalar."""
    array = _finite(value, name)

    if array.ndim != 0:
        raise ValueError(f"{name} must be scalar.")

    return float(array)


def _cell_widths(value, n_cells):
    """Validate scalar or cell-wise grid spacing."""
    widths = _positive(value, "cell_width")

    if widths.ndim == 0:
        return np.full(n_cells, float(widths))

    if widths.shape != (n_cells,):
        raise ValueError("Cell widths must be scalar or match the cell count.")

    return widths


def _bed_array(value):
    """Validate a one-dimensional bed elevation array."""
    bed = _finite(value, "bed_elevation")

    if bed.ndim != 1 or bed.size < 2:
        raise ValueError("Bed elevation must contain at least two cells.")

    return bed


def _cell_values(value, n_cells, name):
    """Validate scalar or cell-wise nonnegative quantities."""
    array = _non_negative(value, name)

    if array.ndim == 0:
        return np.full(n_cells, float(array))

    if array.shape != (n_cells,):
        raise ValueError(f"{name} must match the cell count.")

    return array


def bed_solid_fraction(porosity):
    """Return the solid volume fraction of a sediment bed."""
    return format_output(1.0 - _porosity(porosity))


def dry_bed_density(particle_density, porosity):
    """Return dry bulk sediment density in kg/m3."""
    density = _positive(particle_density, "particle_density")

    return format_output(density * bed_solid_fraction(porosity))


def bed_sediment_inventory(
    bed_thickness,
    particle_density,
    porosity,
):
    """Return dry sediment mass per unit area in kg/m2."""
    thickness = _non_negative(bed_thickness, "bed_thickness")

    return format_output(thickness * dry_bed_density(particle_density, porosity))


def bed_thickness_from_inventory(
    sediment_inventory,
    particle_density,
    porosity,
):
    """Return bed thickness in metres."""
    inventory = _non_negative(sediment_inventory, "sediment_inventory")

    return format_output(inventory / dry_bed_density(particle_density, porosity))


def bedload_flux_divergence(face_flux, cell_width):
    """Return conservative bedload flux divergence in m/s.

    The face-flux array must contain N+1 values for N cells.
    """
    flux = _finite(face_flux, "face_flux")

    if flux.ndim != 1 or flux.size < 2:
        raise ValueError("Face flux must be a one-dimensional array.")

    widths = _cell_widths(cell_width, flux.size - 1)

    return format_output(np.diff(flux) / widths)


def exner_bed_change_rate(
    face_flux,
    cell_width,
    porosity,
    particle_density=2650.0,
    erosion=0.0,
    deposition=0.0,
):
    """Return finite-volume bed elevation rates in m/s."""
    divergence = np.asarray(bedload_flux_divergence(face_flux, cell_width))

    n_cells = divergence.size

    p = _cell_values(porosity, n_cells, "porosity")

    p = _porosity(p)

    rho_p = _scalar(particle_density, "particle_density")

    _positive(rho_p, "particle_density")

    e = _cell_values(erosion, n_cells, "erosion")

    d = _cell_values(deposition, n_cells, "deposition")

    source = (d - e) / rho_p

    return format_output((-divergence + source) / (1.0 - p))


def exner_euler_step(
    bed_elevation,
    face_flux,
    cell_width,
    porosity,
    time_step,
    particle_density=2650.0,
    erosion=0.0,
    deposition=0.0,
):
    """Advance the bed by one conservative Euler step.

    Fluxes are prescribed. No transport-closure CFL
    condition can be inferred from face fluxes alone.
    """
    bed = _bed_array(bed_elevation)

    dt = _scalar(time_step, "time_step")

    _positive(dt, "time_step")

    rate = np.asarray(
        exner_bed_change_rate(
            face_flux,
            cell_width,
            porosity,
            particle_density,
            erosion,
            deposition,
        )
    )

    if rate.shape != bed.shape:
        raise ValueError("Face flux must contain N+1 values for N cells.")

    return format_output(bed + dt * rate)


def morphodynamic_wave_speed(
    transport_sensitivity,
    porosity,
):
    """Return signed linear morphodynamic speed in m/s."""
    sensitivity = _finite(
        transport_sensitivity,
        "transport_sensitivity",
    )

    return format_output(sensitivity / bed_solid_fraction(porosity))


def morphodynamic_cfl(
    wave_speed,
    time_step,
    cell_width,
):
    """Return the absolute morphodynamic Courant number."""
    speed = _finite(wave_speed, "wave_speed")

    dt = _non_negative(time_step, "time_step")

    dx = _positive(cell_width, "cell_width")

    return format_output(np.abs(speed) * dt / dx)


def morphodynamic_time_step(
    wave_speed,
    cell_width,
    target_cfl=0.8,
):
    """Return the global time-step limit in seconds.

    Zero propagation speed gives an infinite advective
    time-step limit. Other source constraints may apply.
    """
    speed = _finite(wave_speed, "wave_speed")

    dx = _positive(cell_width, "cell_width")

    target = _scalar(target_cfl, "target_cfl")

    if not 0 < target <= 1:
        raise ValueError("Target CFL must be in (0, 1].")

    speed, dx = np.broadcast_arrays(speed, dx)

    limits = np.full(speed.shape, np.inf)

    np.divide(
        target * dx,
        np.abs(speed),
        out=limits,
        where=speed != 0,
    )

    return float(np.min(limits))


def upwind_bedload_flux(
    bed_elevation,
    transport_sensitivity,
    reference_elevation=0.0,
    boundary="periodic",
    left_boundary=0.0,
    right_boundary=0.0,
):
    """Return N+1 linear upwind perturbation fluxes.

    The signed flux closure is

        q = K * (z - z_ref).

    Open boundary values represent bed elevations.
    Closed boundaries impose zero face flux.
    """
    bed = _bed_array(bed_elevation)

    k = _scalar(
        transport_sensitivity,
        "transport_sensitivity",
    )

    ref = _scalar(
        reference_elevation,
        "reference_elevation",
    )

    left = _scalar(left_boundary, "left_boundary")

    right = _scalar(right_boundary, "right_boundary")

    if boundary not in ("periodic", "open", "closed"):
        raise ValueError("Unknown sediment boundary condition.")

    perturbation = bed - ref

    flux = np.zeros(bed.size + 1)

    if k >= 0:
        flux[1:-1] = k * perturbation[:-1]
    else:
        flux[1:-1] = k * perturbation[1:]

    if boundary == "periodic":
        if k >= 0:
            flux[0] = k * perturbation[-1]
        else:
            flux[0] = k * perturbation[0]

        flux[-1] = flux[0]

    elif boundary == "open":
        if k >= 0:
            flux[0] = k * (left - ref)
            flux[-1] = k * perturbation[-1]
        else:
            flux[0] = k * perturbation[0]
            flux[-1] = k * (right - ref)

    return flux


def solve_exner_1d(
    initial_bed,
    cell_width,
    porosity,
    transport_sensitivity,
    duration,
    n_steps,
    particle_density=2650.0,
    erosion=0.0,
    deposition=0.0,
    reference_elevation=0.0,
    boundary="periodic",
    left_boundary=0.0,
    right_boundary=0.0,
):
    """Solve the linear Exner equation using upwind fluxes.

    Porosity and transport sensitivity are constant.

    Erosion and deposition are prescribed constant-in-time
    scalar or cell-wise mass fluxes.

    Returns time histories and a conservative solid-volume
    budget per unit channel width.

    No finite erodible-bed inventory, bedrock constraint,
    or hydrodynamic feedback is imposed.
    """
    bed = _bed_array(initial_bed)

    n_cells = bed.size

    widths = _cell_widths(cell_width, n_cells)

    p = _scalar(porosity, "porosity")

    _porosity(p)

    k = _scalar(
        transport_sensitivity,
        "transport_sensitivity",
    )

    rho_p = _scalar(particle_density, "particle_density")

    _positive(rho_p, "particle_density")

    total_time = _scalar(duration, "duration")

    _positive(total_time, "duration")

    if (
        isinstance(n_steps, (bool, np.bool_))
        or not isinstance(n_steps, (int, np.integer))
        or n_steps < 1
    ):
        raise ValueError("n_steps must be a positive integer.")

    e = _cell_values(erosion, n_cells, "erosion")

    d = _cell_values(deposition, n_cells, "deposition")

    dt = total_time / n_steps

    speed = morphodynamic_wave_speed(k, p)

    cfl = float(np.max(morphodynamic_cfl(speed, dt, widths)))

    if cfl > 1.0 + 1e-12:
        raise ValueError("Morphodynamic CFL exceeds one.")

    time = np.linspace(0.0, total_time, n_steps + 1)

    history = np.empty((n_steps + 1, n_cells))

    history[0] = bed

    boundary_budget = np.zeros(n_steps + 1)

    source_budget = np.zeros(n_steps + 1)

    source_rate = np.sum((d - e) / rho_p * widths)

    for n in range(n_steps):
        flux = upwind_bedload_flux(
            history[n],
            k,
            reference_elevation,
            boundary,
            left_boundary,
            right_boundary,
        )

        history[n + 1] = exner_euler_step(
            history[n],
            flux,
            widths,
            p,
            dt,
            rho_p,
            e,
            d,
        )

        boundary_budget[n + 1] = boundary_budget[n] + dt * (flux[0] - flux[-1])

        source_budget[n + 1] = source_budget[n] + dt * source_rate

    solid_volume_change = np.sum(
        (1.0 - p) * (history - history[0]) * widths,
        axis=1,
    )

    expected_change = boundary_budget + source_budget

    return {
        "time": time,
        "bed_elevation": history,
        "cell_width": widths,
        "wave_speed": speed,
        "time_step": dt,
        "cfl": cfl,
        "solid_volume_change": solid_volume_change,
        "boundary_volume": boundary_budget,
        "source_volume": source_budget,
        "mass_residual": (rho_p * (solid_volume_change - expected_change)),
    }
