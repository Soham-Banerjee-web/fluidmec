
"""Wave-induced hydrodynamic loading example."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.hydrodynamics import morison_force_components
from fluidmec.waves import (
    horizontal_particle_acceleration,
    horizontal_particle_velocity,
    solve_wave_number,
)


def main() -> None:
    """Calculate and plot wave-induced Morison forces."""
    wave_height = 2.0
    period = 8.0
    depth = 40.0
    diameter = 4.0
    density = 1025.0
    drag_coefficient = 1.0
    inertia_coefficient = 2.0

    amplitude = wave_height / 2.0
    k = solve_wave_number(period, depth)
    time = np.linspace(0, 3 * period, 1000)

    velocity = horizontal_particle_velocity(
        amplitude=amplitude,
        x=0.0,
        z=-5.0,
        time=time,
        wave_number=k,
        depth=depth,
    )

    acceleration = horizontal_particle_acceleration(
        amplitude=amplitude,
        x=0.0,
        z=-5.0,
        time=time,
        wave_number=k,
        depth=depth,
    )

    drag, inertia, total = morison_force_components(
        velocity=velocity,
        acceleration=acceleration,
        diameter=diameter,
        drag_coefficient=drag_coefficient,
        inertia_coefficient=inertia_coefficient,
        density=density,
    )

    print(f"Wave number: {k:.6f} rad/m")
    print(f"Peak drag: {np.max(np.abs(drag)) / 1000:.3f} kN/m")
    print(f"Peak inertia: {np.max(np.abs(inertia)) / 1000:.3f} kN/m")
    print(f"Peak total: {np.max(np.abs(total)) / 1000:.3f} kN/m")

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 10), sharex=True
    )

    axes[0].plot(time, velocity, color="#2389CB")
    axes[0].set_ylabel("Velocity [m/s]")
    axes[0].set_title("Horizontal wave particle velocity")

    axes[1].plot(time, acceleration, color="#DC6445")
    axes[1].set_ylabel("Acceleration [m/s²]")
    axes[1].set_title("Horizontal wave particle acceleration")

    axes[2].plot(time, drag / 1000, label="Drag")
    axes[2].plot(time, inertia / 1000, label="Inertia")
    axes[2].plot(
        time,
        total / 1000,
        color="black",
        linewidth=2,
        label="Total Morison force",
    )

    axes[2].set_ylabel("Force [kN/m]")
    axes[2].set_xlabel("Time [s]")
    axes[2].legend()

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.axhline(0, color="gray", linewidth=0.7)

    fig.suptitle(
        "Fluidmec | Wave-Induced Hydrodynamic Loading",
        fontsize=16,
    )

    fig.tight_layout()

    output = Path("outputs/lesson26")
    output.mkdir(parents=True, exist_ok=True)

    destination = output / "morison_force_history.png"

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Plot saved to: {destination.resolve()}")

    plt.close(fig)


if __name__ == "__main__":
    main()
