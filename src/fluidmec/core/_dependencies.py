"""Centralised scientific dependency imports."""

try:
    import numpy as np

except ImportError as exc:
    raise ImportError(
        "Fluidmec could not initialise NumPy. "
        "Check your Python and NumPy compatibility "
        "and verify that NumPy can be imported independently."
    ) from exc

__all__ = ["np"]
