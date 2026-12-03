"""Numerical data processing for hydrodynamic visualisation."""

import numpy as np
from numpy.typing import ArrayLike

from fluidmec.core._validation import as_float_array


def _vector_history(
    values: ArrayLike,
    name: str,
) -> np.ndarray:
    """Validate vector histories with three components."""
    array = as_float_array(values, name)

    if array.ndim < 2 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3).")

    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    return array


def member_force_magnitudes(
    forces: ArrayLike,
) -> np.ndarray:
    """Calculate resultant member force magnitudes in N."""
    vectors = _vector_history(forces, "Forces")

    return np.hypot(
        np.hypot(vectors[..., 0], vectors[..., 1]),
        vectors[..., 2],
    )


def member_moment_magnitudes(
    moments: ArrayLike,
) -> np.ndarray:
    """Calculate horizontal overturning magnitudes in N m."""
    vectors = _vector_history(moments, "Moments")

    return np.hypot(
        vectors[..., 0],
        vectors[..., 1],
    )


def hydrodynamic_convergence_data(
    jacket,
    *,
    wave_height,
    period,
    spatial_points=(4, 8, 16, 32, 64),
    temporal_samples=(16, 32, 64, 128, 256, 512),
    reference_points=128,
    reference_samples=1024,
    **parameters,
):
    """Evaluate spatial and temporal load convergence.

    Spatial and temporal resolutions are varied independently
    against a highly resolved numerical reference solution.
    """
    from fluidmec.hydrodynamics import jacket_load_history

    def validate_resolution(values):
        array = np.asarray(values, dtype=float)

        if (
            array.ndim != 1
            or array.size == 0
            or not np.all(np.isfinite(array))
            or np.any(array < 2)
            or np.any(array != np.floor(array))
        ):
            raise ValueError("Resolutions must be integers of at least two.")

        return array.astype(int)

    spatial = validate_resolution(spatial_points)
    temporal = validate_resolution(temporal_samples)

    reference_points, reference_samples = validate_resolution(
        [reference_points, reference_samples]
    )

    if reference_points < spatial.max():
        raise ValueError("Insufficient spatial reference resolution.")

    if reference_samples < temporal.max():
        raise ValueError("Insufficient temporal reference resolution.")

    if not np.isfinite(period) or period <= 0:
        raise ValueError("Period must be positive and finite.")

    def evaluate(points, samples):
        time = np.linspace(
            0,
            period,
            samples,
            endpoint=False,
        )

        result = jacket_load_history(
            jacket,
            wave_height=wave_height,
            period=period,
            time=time,
            points=int(points),
            **parameters,
        )

        return np.array(
            [
                np.max(result["base_shear"]),
                np.max(result["overturning"]),
            ]
        )

    reference = evaluate(
        reference_points,
        reference_samples,
    )

    spatial_loads = np.array(
        [evaluate(points, reference_samples) for points in spatial]
    )

    temporal_loads = np.array(
        [evaluate(reference_points, samples) for samples in temporal]
    )

    def relative_error(values):
        difference = np.abs(values - reference)

        error = np.full_like(difference, np.nan)

        np.divide(
            difference * 100,
            np.abs(reference),
            out=error,
            where=reference != 0,
        )

        return np.where(
            (reference == 0) & (difference == 0),
            0,
            error,
        )

    return {
        "reference": {
            "points": int(reference_points),
            "samples": int(reference_samples),
            "base_shear": reference[0],
            "overturning": reference[1],
        },
        "spatial": {
            "resolution": spatial,
            "base_shear": spatial_loads[:, 0],
            "overturning": spatial_loads[:, 1],
            "error_percent": relative_error(spatial_loads),
        },
        "temporal": {
            "resolution": temporal,
            "base_shear": temporal_loads[:, 0],
            "overturning": temporal_loads[:, 1],
            "error_percent": relative_error(temporal_loads),
        },
    }
