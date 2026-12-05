"""Run Fluidmec tests with NumPy initialised before pytest."""

import sys

import numpy
import pytest


def main() -> int:
    """Execute the Fluidmec test suite."""
    print(f"NumPy version: {numpy.__version__}")

    return pytest.main([
        "--disable-plugin-autoload",
        *sys.argv[1:],
    ])


if __name__ == "__main__":
    raise SystemExit(main())
