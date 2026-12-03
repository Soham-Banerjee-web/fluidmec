
"""Additional package and core numerical safeguard tests."""

import builtins
import importlib.metadata
import runpy
from pathlib import Path

import pytest

import fluidmec
from fluidmec.core import (
    darcy_friction_factor,
    integrated_pressure_force,
    normal_depth,
)

SOURCE = Path(fluidmec.__file__).resolve().parent


def test_package_version_fallback(monkeypatch):
    """Support execution without installed package metadata."""

    def missing_version(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(
        importlib.metadata,
        "version",
        missing_version,
    )

    namespace = runpy.run_path(
        str(SOURCE / "__init__.py")
    )

    assert namespace["__version__"] == "0+unknown"


def test_legacy_constants_module():
    """Verify the legacy standard gravity constant."""
    from fluidmec.constants import STANDARD_GRAVITY

    assert STANDARD_GRAVITY == pytest.approx(9.80665)


def test_numpy_dependency_failure(monkeypatch):
    """Report NumPy initialisation failures clearly."""
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "numpy":
            raise ImportError("Simulated NumPy failure")

        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(
        builtins,
        "__import__",
        blocked_import,
    )

    with pytest.raises(
        ImportError,
        match="Fluidmec could not initialise NumPy",
    ) as error:
        runpy.run_path(
            str(SOURCE / "core" / "_dependencies.py")
        )

    assert isinstance(
        error.value.__cause__,
        ImportError,
    )


@pytest.mark.parametrize(
    "coordinate",
    [
        1.0,
        [[0.0, 1.0], [2.0, 3.0]],
        [[[0.0, 1.0]]],
    ],
)
def test_pressure_force_invalid_coordinate(coordinate):
    """Reject multidimensional integration coordinates."""
    with pytest.raises(
        ValueError,
        match="Coordinate must be a 1D array",
    ):
        integrated_pressure_force(
            coordinate=coordinate,
            pressure=1000.0,
            width=1.0,
        )


@pytest.mark.parametrize(
    "roughness",
    [0.050001, 0.1, 0.5, 1.0],
)
def test_darcy_excessive_roughness(roughness):
    """Reject roughness outside the supported range."""
    with pytest.raises(
        ValueError,
        match="Relative roughness must not exceed",
    ):
        darcy_friction_factor(
            reynolds_number=100000,
            relative_roughness=roughness,
        )


def test_normal_depth_bracket_failure():
    """Reject a discharge beyond the search bracket."""
    with pytest.raises(
        RuntimeError,
        match="Unable to bracket normal depth",
    ):
        normal_depth(
            1e100,
            1.0,
            0.001,
            0.03,
            0.0,
        )
