"""Spatial phase and time-dependent hydrodynamic loading.

All physical quantities use SI units.
Wave directions are measured from +x towards +y.
Wave directions use degrees; wave phases use radians.

Structural load histories represent applied loads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import (
    as_float_array,
    format_output,
    validate_non_negative,
    validate_positive,
)
from fluidmec.hydrodynamics.moments import (
    base_shear,
    overturning_moment,
    wave_current_member_force_moment,
)

__all__ = [
    "wave_direction_vector",
    "projected_wave_distance",
    "directional_wave_phase",
    "spatial_phase_difference",
    "wave_phase_time_delay",
    "harmonic_load_resultant",
    "periodic_time_grid",
    "simultaneous_load_sum",
    "sampled_peak",
    "refine_periodic_peak",
    "structure_load_history",
    "directional_load_envelope",
]


def _scalar(value: ArrayLike, name: str) -> float:
    """Validate a finite scalar."""
    result = as_float_array(value, name)

    if result.ndim != 0:
        raise ValueError(f"{name} must be scalar.")

    return float(result)


def _positive_scalar(
    value: ArrayLike,
    name: str,
) -> float:
    """Validate a positive scalar."""
    result = _scalar(value, name)
    validate_positive(result, name)
    return result


def _vector(
    value: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate Cartesian vector arrays."""
    result = as_float_array(value, name)

    if result.ndim == 0 or result.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3).")

    return result


def _sample_count(samples: int) -> int:
    """Validate the number of periodic samples."""
    if (
        isinstance(samples, (bool, np.bool_))
        or not isinstance(samples, (int, np.integer))
        or samples < 3
    ):
        raise ValueError("samples must be an integer >= 3.")

    return int(samples)


def wave_direction_vector(
    direction: ArrayLike,
) -> np.ndarray:
    """Return horizontal wave propagation unit vectors.

    Parameters
    ----------
    direction : array_like
        Propagation direction in degrees.

    Returns
    -------
    ndarray
        Cartesian unit vectors with shape (..., 3).
    """
    angle = np.deg2rad(as_float_array(direction, "direction"))

    return np.stack(
        [
            np.cos(angle),
            np.sin(angle),
            np.zeros_like(angle),
        ],
        axis=-1,
    )


def projected_wave_distance(
    position: ArrayLike,
    direction: ArrayLike,
) -> float | np.ndarray:
    """Project Cartesian positions onto the wave axis.

    Returns signed distances in metres.
    """
    position = _vector(position, "position")
    axis = wave_direction_vector(direction)

    return format_output(np.sum(position * axis, axis=-1))


def directional_wave_phase(
    position: ArrayLike,
    time: ArrayLike,
    wave_number: ArrayLike,
    angular_frequency: ArrayLike,
    *,
    direction: ArrayLike = 0.0,
    phase_offset: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Return unwrapped directional wave phase in radians.

    Inputs follow NumPy broadcasting rules.
    """
    k = validate_positive(wave_number, "wave_number")

    omega = validate_positive(
        angular_frequency,
        "angular_frequency",
    )

    time = as_float_array(time, "time")

    offset = as_float_array(phase_offset, "phase_offset")

    distance = projected_wave_distance(position, direction)

    return format_output(k * distance - omega * time + offset)


def spatial_phase_difference(
    first: ArrayLike,
    second: ArrayLike,
    wave_number: ArrayLike,
    *,
    direction: ArrayLike = 0.0,
) -> float | np.ndarray:
    """Return signed phase(second) - phase(first)."""
    first = _vector(first, "first")
    second = _vector(second, "second")

    k = validate_positive(wave_number, "wave_number")

    distance = projected_wave_distance(second - first, direction)

    return format_output(k * distance)


def wave_phase_time_delay(
    phase_difference: ArrayLike,
    angular_frequency: ArrayLike,
) -> float | np.ndarray:
    """Convert signed phase difference to seconds."""
    phase = as_float_array(phase_difference, "phase_difference")

    omega = validate_positive(
        angular_frequency,
        "angular_frequency",
    )

    return format_output(phase / omega)


def harmonic_load_resultant(
    amplitudes: ArrayLike,
    phases: ArrayLike,
    *,
    axis: int = 0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Combine harmonic loads using complex amplitudes.

    The harmonic convention is

        load(t) = amplitude * cos(omega*t - phase)

    Amplitudes must be nonnegative.
    Phases are in radians.

    Returns
    -------
    amplitude, phase
        Combined amplitude and phase.

    Notes
    -----
    Phase is mathematically undefined at zero
    resultant amplitude. Near complete numerical
    cancellation, the returned phase is set to zero.
    """
    amplitudes = validate_non_negative(amplitudes, "amplitudes")

    phases = as_float_array(phases, "phases")

    amplitudes, phases = np.broadcast_arrays(amplitudes, phases)

    if amplitudes.ndim == 0:
        amplitudes = amplitudes.reshape(1)
        phases = phases.reshape(1)

    real = np.sum(
        amplitudes * np.cos(phases),
        axis=axis,
    )

    imaginary = np.sum(
        amplitudes * np.sin(phases),
        axis=axis,
    )

    amplitude = np.hypot(real, imaginary)

    scale = np.sum(amplitudes, axis=axis)

    cancelled = amplitude <= 8 * np.finfo(float).eps * scale

    phase = np.where(
        cancelled,
        0.0,
        np.arctan2(imaginary, real),
    )

    amplitude = np.where(cancelled, 0.0, amplitude)

    return (
        format_output(amplitude),
        format_output(phase),
    )


def periodic_time_grid(
    period: float,
    samples: int = 256,
    *,
    start: float = 0.0,
) -> np.ndarray:
    """Return equally spaced samples over one period.

    The repeated endpoint is excluded.
    """
    period = _positive_scalar(period, "period")
    start = _scalar(start, "start")
    samples = _sample_count(samples)

    return np.linspace(
        start,
        start + period,
        samples,
        endpoint=False,
    )


def simultaneous_load_sum(
    histories: ArrayLike,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Sum signed Cartesian load histories.

    The final axis must contain Cartesian components.
    The summation axis must not be the Cartesian axis.
    """
    histories = _vector(histories, "histories")

    if histories.ndim < 2:
        raise ValueError("At least one member axis is required.")

    if not -histories.ndim <= axis < histories.ndim:
        raise ValueError("Invalid summation axis.")

    if axis % histories.ndim == histories.ndim - 1:
        raise ValueError("Cannot sum the Cartesian component axis.")

    return np.sum(histories, axis=axis)


def sampled_peak(
    time: ArrayLike,
    values: ArrayLike,
    *,
    absolute: bool = False,
) -> dict[str, float | int]:
    """Locate the maximum of a scalar time history.

    With absolute=True, the signed value at the
    maximum absolute magnitude is retained.
    """
    time = as_float_array(time, "time")
    values = as_float_array(values, "values")

    if (
        time.ndim != 1
        or values.ndim != 1
        or time.shape != values.shape
        or time.size == 0
    ):
        raise ValueError(
            "time and values must be matching nonempty one-dimensional arrays."
        )

    if np.any(np.diff(time) <= 0):
        raise ValueError("time must be strictly increasing.")

    objective = np.abs(values) if absolute else values

    index = int(np.argmax(objective))

    return {
        "index": index,
        "time": float(time[index]),
        "value": float(values[index]),
        "objective": float(objective[index]),
    }


def refine_periodic_peak(
    values: ArrayLike,
    period: float,
    *,
    start: float = 0.0,
    absolute: bool = False,
) -> dict[str, float | int]:
    """Estimate a periodic peak using three samples.

    Samples must be uniformly spaced over one period,
    with the repeated endpoint excluded.

    The returned peak is an interpolation estimate,
    not a new physical solver evaluation.
    """
    values = as_float_array(values, "values")

    if values.ndim != 1 or values.size < 3:
        raise ValueError("At least three scalar samples required.")

    period = _positive_scalar(period, "period")
    start = _scalar(start, "start")

    n = values.size
    dt = period / n

    objective = np.abs(values) if absolute else values

    index = int(np.argmax(objective))

    left = objective[(index - 1) % n]
    centre = objective[index]
    right = objective[(index + 1) % n]

    curvature = left - 2 * centre + right

    offset = 0.0
    peak = float(centre)

    scale = max(abs(left), abs(centre), abs(right))

    threshold = 8 * np.finfo(float).eps * scale

    if curvature < -threshold:
        offset = float(0.5 * (left - right) / curvature)

        offset = float(np.clip(offset, -0.5, 0.5))

        peak = float(
            centre + 0.5 * (right - left) * offset + 0.5 * curvature * offset**2
        )

    refined_time = start + ((index + offset) * dt) % period

    sign = np.sign(values[index]) if absolute else 1.0

    return {
        "index": index,
        "time": float(refined_time),
        "value": float(sign * peak),
        "objective": peak,
        "offset_samples": offset,
        "sampled_objective": float(centre),
    }


def structure_load_history(
    members: Sequence[Mapping],
    *,
    time: ArrayLike,
    wave_height: float,
    period: float,
    depth: float,
    reference: ArrayLike = (0.0, 0.0, 0.0),
    wave_direction: float = 0.0,
    **parameters,
) -> dict:
    """Calculate simultaneous structural load histories.

    Each member mapping requires start, end and diameter.

    Optional member-specific keys:
        name, group, drag_coefficient,
        inertia_coefficient.

    Other environmental parameters are passed to
    wave_current_member_force_moment.

    Returns
    -------
    dict
        Total and individual member histories,
        group histories, base shear, overturning,
        vertical force and torsion.

    Notes
    -----
    This is an applied hydrodynamic load aggregator,
    not a structural dynamic response solver.
    """
    time = as_float_array(time, "time")

    if time.ndim != 1 or time.size == 0:
        raise ValueError("time must be a nonempty 1D array.")

    if np.any(np.diff(time) <= 0):
        raise ValueError("time must be strictly increasing.")

    if len(members) == 0:
        raise ValueError("At least one member is required.")

    reference = _vector(reference, "reference")

    if reference.shape != (3,):
        raise ValueError("reference must have shape (3,).")

    allowed = {
        "start",
        "end",
        "diameter",
        "name",
        "group",
        "drag_coefficient",
        "inertia_coefficient",
    }

    required = {"start", "end", "diameter"}

    individual = []
    names = []
    groups = {}
    total = {}

    common = dict(parameters)

    common.update(
        time=time,
        wave_height=wave_height,
        period=period,
        depth=depth,
        reference=reference,
        wave_direction=wave_direction,
    )

    for index, member in enumerate(members):
        if not isinstance(member, Mapping):
            raise ValueError("Each member must be a mapping.")

        if not required.issubset(member):
            raise ValueError("Member requires start, end, diameter.")

        if set(member) - allowed:
            raise ValueError("Unrecognised member parameter.")

        name = str(member.get("name", f"member_{index}"))

        if name in names:
            raise ValueError(f"Duplicate member name: {name}")

        group = str(member.get("group", "Ungrouped"))

        local = common.copy()
        local["diameter"] = member["diameter"]

        for key in [
            "drag_coefficient",
            "inertia_coefficient",
        ]:
            if key in member:
                local[key] = member[key]

        result = wave_current_member_force_moment(
            member["start"],
            member["end"],
            **local,
        )

        names.append(name)
        individual.append(result)

        if group not in groups:
            groups[group] = {key: np.zeros_like(value) for key, value in result.items()}

        for key, value in result.items():
            if key not in total:
                total[key] = np.zeros_like(value)

            total[key] += value
            groups[group][key] += value

    force = total["total_force"]
    moment = total["total_moment"]

    return {
        "time": time,
        "member_names": names,
        "members": individual,
        "groups": groups,
        "total": total,
        "base_shear": base_shear(force),
        "overturning": overturning_moment(moment),
        "vertical_force": force[:, 2],
        "torsion": moment[:, 2],
    }


def directional_load_envelope(
    members: Sequence[Mapping],
    directions: ArrayLike,
    *,
    wave_height: float,
    period: float,
    depth: float,
    samples: int = 256,
    reference: ArrayLike = (0.0, 0.0, 0.0),
    refine: bool = True,
    **parameters,
) -> dict:
    """Evaluate peak loads across wave directions.

    Directional maxima are sampled, not continuous
    optimisations over direction.

    With refine=True, each interpolated critical time
    is re-evaluated using the physical member solver.

    Current direction remains fixed unless the caller
    changes it between separate envelope calculations.
    """
    directions = as_float_array(directions, "directions")

    if directions.ndim != 1 or directions.size == 0:
        raise ValueError("directions must be a nonempty 1D array.")

    directions = np.mod(directions, 360.0)

    if np.unique(directions).size != directions.size:
        raise ValueError("Directions must be unique modulo 360.")

    time = periodic_time_grid(period, samples)

    peaks = {
        "base_shear": [],
        "overturning": [],
        "vertical_force": [],
        "torsion": [],
    }

    peak_times = {key: [] for key in peaks}

    signed_values = {key: [] for key in peaks}

    for direction in directions:
        common = dict(parameters)

        common.update(
            wave_height=wave_height,
            period=period,
            depth=depth,
            reference=reference,
            wave_direction=float(direction),
        )

        history = structure_load_history(
            members,
            time=time,
            **common,
        )

        candidates = {}

        for key in peaks:
            absolute = key in {"vertical_force", "torsion"}

            initial = sampled_peak(
                time,
                history[key],
                absolute=absolute,
            )

            candidates[key] = initial

            if refine:
                estimate = refine_periodic_peak(
                    history[key],
                    period,
                    absolute=absolute,
                )

                candidates[key] = {
                    **initial,
                    "candidate_time": estimate["time"],
                }

        if refine:
            evaluation_times = np.unique(
                [item["candidate_time"] for item in candidates.values()]
            )

            refined = structure_load_history(
                members,
                time=evaluation_times,
                **common,
            )

        for key, candidate in candidates.items():
            value = candidate["value"]
            objective = candidate["objective"]
            peak_time = candidate["time"]

            if refine:
                trial_time = candidate["candidate_time"]

                index = int(np.searchsorted(evaluation_times, trial_time))

                trial_value = float(refined[key][index])

                trial_objective = (
                    abs(trial_value)
                    if key in {"vertical_force", "torsion"}
                    else trial_value
                )

                if trial_objective > objective:
                    objective = trial_objective
                    value = trial_value
                    peak_time = trial_time

            peaks[key].append(objective)
            peak_times[key].append(peak_time)
            signed_values[key].append(value)

    peaks = {key: np.asarray(value) for key, value in peaks.items()}

    peak_times = {key: np.asarray(value) for key, value in peak_times.items()}

    signed_values = {key: np.asarray(value) for key, value in signed_values.items()}

    critical = {}

    for key, values in peaks.items():
        index = int(np.argmax(values))

        critical[key] = {
            "index": index,
            "direction": float(directions[index]),
            "time": float(peak_times[key][index]),
            "magnitude": float(values[index]),
            "signed_value": float(signed_values[key][index]),
        }

    return {
        "directions": directions,
        "peaks": peaks,
        "peak_times": peak_times,
        "signed_values": signed_values,
        "critical": critical,
    }
