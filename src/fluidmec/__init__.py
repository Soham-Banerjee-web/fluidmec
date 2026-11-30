"""Reusable fluid mechanics tools."""

"""FluidPy: Scientific computing for fluid mechanics."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fluidmec")
except PackageNotFoundError:
    __version__ = "0+unknown"
