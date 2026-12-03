"""Lesson 28: Combined wave and current loading visualisation."""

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
    """Generate the wave-current engineering dashboard."""

    plt.switch_backend("Agg")

    output = Path("outputs/lesson28")
    output.mkdir(parents=True, exist_ok=True)

    # Engineering parameters
    height = 2.0
    period = 8.0
    depth = 40.0
    diameter = 4.0
    density = 1025.0
    cd = 1.0
    cm = 2.0
    gravity = 9.81
    amplitude = height / 2.0
    current = 1.0
    z_ref = -5.0

    k = solve_wave_number(
        period=period,
        depth=depth,
        gravity=gravity,
    )

    time = np.linspace(0.0, 3.0 * period, 1201)
    z = np.linspace(-depth, 0.0, 201)

    # Existing Fluidmec wave kinematics
    wave_velocity = horizontal_particle_velocity(
        amplitude=amplitude,
        x=0.0,
        z=z_ref,
        time=time,
        wave_number=k,
        depth=depth,
        gravity=gravity,
    )

    acceleration = horizontal_particle_acceleration(
        amplitude=amplitude,
        x=0.0,
        z=z_ref,
        time=time,
        wave_number=k,
        depth=depth,
        gravity=gravity,
    )

    def forces(velocity, acceleration):
        """Evaluate existing Morison force components."""
        return morison_force_components(
            velocity=velocity,
            acceleration=acceleration,
            diameter=diameter,
            drag_coefficient=cd,
            inertia_coefficient=cm,
            density=density,
        )

    combined_velocity = wave_velocity + current

    drag, inertia, total = forces(
        combined_velocity,
        acceleration,
    )

    wave_drag, _, wave_total = forces(
        wave_velocity,
        acceleration,
    )

    _, _, opposing_total = forces(
        wave_velocity - current,
        acceleration,
    )

    # Visualisation configuration
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "#F4F7FA",
            "axes.facecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    blue = "#176B9C"
    orange = "#D97732"
    green = "#16836D"
    purple = "#7656A5"
    grey = "#64748B"

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(24, 17),
        constrained_layout=True,
    )

    fig.suptitle(
        "FLUIDMEC | WAVE-CURRENT HYDRODYNAMICS\n"
        "Combined Morison Loading on a Fixed Circular Cylinder",
        fontsize=23,
        fontweight="bold",
    )

    # Panel 1: Velocity history
    ax = axes[0, 0]

    ax.plot(
        time,
        wave_velocity,
        color=blue,
        label="Wave only",
    )
    ax.axhline(
        current,
        color=grey,
        linestyle="--",
        label="Steady current",
    )
    ax.plot(
        time,
        combined_velocity,
        color=orange,
        linewidth=2,
        label="Combined velocity",
    )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_title("01 | Velocity superposition")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s)")
    ax.legend()

    # Panel 2: Local acceleration
    ax = axes[0, 1]

    ax.plot(time, acceleration, color=purple)
    ax.fill_between(
        time,
        0,
        acceleration,
        color=purple,
        alpha=0.12,
    )
    ax.set_title("02 | Wave-induced local acceleration")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (m/s²)")

    # Panel 3: Morison force components
    ax = axes[0, 2]

    ax.plot(
        time,
        drag / 1000,
        color=orange,
        label="Drag",
    )
    ax.plot(
        time,
        inertia / 1000,
        color=blue,
        label="Inertia",
    )
    ax.plot(
        time,
        total / 1000,
        color=green,
        linewidth=2,
        label="Total",
    )
    ax.set_title("03 | Combined Morison forces")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force per unit length (kN/m)")
    ax.legend()

    # Panel 4: Following and opposing currents
    ax = axes[1, 0]

    ax.plot(
        time,
        wave_total / 1000,
        color=grey,
        linestyle="--",
        label="Wave only",
    )
    ax.plot(
        time,
        total / 1000,
        color=orange,
        label="Following current",
    )
    ax.plot(
        time,
        opposing_total / 1000,
        color=blue,
        label="Opposing current",
    )
    ax.set_title("04 | Directional current comparison")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Total force (kN/m)")
    ax.legend()

    # Panel 5: Prescribed current profiles
    ax = axes[1, 1]

    for exponent, colour in [
        (1 / 7, blue),
        (1 / 3, orange),
        (1.0, green),
    ]:
        profile = current * ((z + depth) / depth) ** exponent

        ax.plot(
            profile,
            z,
            color=colour,
            linewidth=2,
            label=f"Exponent = {exponent:.3f}",
        )

    ax.axvline(
        current,
        color=grey,
        linestyle="--",
        label="Uniform current",
    )
    ax.set_title("05 | Vertical current profiles")
    ax.set_xlabel("Current velocity (m/s)")
    ax.set_ylabel("Elevation z (m)")
    ax.legend()

    # Panel 6: Analytical drag amplification
    ax = axes[1, 2]

    ratios = np.linspace(-3.0, 3.0, 401)
    amplification = (1.0 + np.abs(ratios)) ** 2

    ax.plot(
        ratios,
        amplification,
        color=orange,
        linewidth=2.5,
    )
    ax.fill_between(
        ratios,
        1,
        amplification,
        color=orange,
        alpha=0.12,
    )
    ax.set_title("06 | Peak absolute drag amplification")
    ax.set_xlabel("Current-to-wave velocity ratio")
    ax.set_ylabel("Amplification factor")

    # Panel 7: Depth-time velocity field
    ax = axes[2, 0]

    tt, zz = np.meshgrid(time, z)

    field_velocity = horizontal_particle_velocity(
        amplitude=amplitude,
        x=0.0,
        z=zz,
        time=tt,
        wave_number=k,
        depth=depth,
        gravity=gravity,
    )

    current_profile = current * ((zz + depth) / depth) ** (1 / 7)

    combined_field = field_velocity + current_profile
    limit = np.max(np.abs(combined_field))

    contour = ax.contourf(
        tt,
        zz,
        combined_field,
        levels=np.linspace(-limit, limit, 61),
        cmap="RdBu_r",
        extend="both",
    )

    fig.colorbar(contour, ax=ax, label="Velocity (m/s)")

    ax.set_title("07 | Combined velocity field")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elevation z (m)")

    # Panel 8: Depth-time force field
    ax = axes[2, 1]

    field_acceleration = horizontal_particle_acceleration(
        amplitude=amplitude,
        x=0.0,
        z=zz,
        time=tt,
        wave_number=k,
        depth=depth,
        gravity=gravity,
    )

    _, _, force_field = forces(
        combined_field,
        field_acceleration,
    )

    force_field = force_field / 1000
    limit = np.max(np.abs(force_field))

    contour = ax.contourf(
        tt,
        zz,
        force_field,
        levels=np.linspace(-limit, limit, 61),
        cmap="RdBu_r",
        extend="both",
    )

    fig.colorbar(contour, ax=ax, label="Force (kN/m)")

    ax.set_title("08 | Hydrodynamic force field")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elevation z (m)")

    # Panel 9: Current sensitivity
    ax = axes[2, 2]

    currents = np.linspace(-3.0, 3.0, 121)

    drag_peaks = []
    total_peaks = []

    for velocity in currents:
        d, _, f = forces(
            wave_velocity + velocity,
            acceleration,
        )

        drag_peaks.append(np.max(np.abs(d)) / 1000)
        total_peaks.append(np.max(np.abs(f)) / 1000)

    ax.plot(
        currents,
        drag_peaks,
        color=orange,
        linewidth=2,
        label="Peak absolute drag",
    )
    ax.plot(
        currents,
        total_peaks,
        color=green,
        linewidth=2,
        label="Peak absolute total force",
    )
    ax.set_title("09 | Current sensitivity analysis")
    ax.set_xlabel("Steady current velocity (m/s)")
    ax.set_ylabel("Peak force (kN/m)")
    ax.legend()

    # Export dashboard
    for extension in ("png", "pdf", "svg"):
        filename = output / (f"wave_current_dashboard.{extension}")

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

    plt.close(fig)

    # Engineering summary
    peak_wave_drag = np.max(np.abs(wave_drag))
    peak_combined_drag = np.max(np.abs(drag))

    print("\n" + "=" * 55)
    print("FLUIDMEC - LESSON 28 ENGINEERING SUMMARY")
    print("=" * 55)
    print(f"Wave height:       {height:.2f} m")
    print(f"Wave period:       {period:.2f} s")
    print(f"Water depth:       {depth:.2f} m")
    print(f"Wave number:       {k:.8f} 1/m")
    print(f"Wavelength:        {2 * np.pi / k:.3f} m")
    print(f"Cylinder diameter: {diameter:.2f} m")
    print(f"Current velocity:  {current:.2f} m/s")
    print(f"Reference level:   {z_ref:.2f} m")
    print(f"Wave-only drag:    {peak_wave_drag / 1000:.4f} kN/m")
    print(f"Combined drag:     {peak_combined_drag / 1000:.4f} kN/m")
    print(f"Peak total force:  {np.max(np.abs(total)) / 1000:.4f} kN/m")
    print(f"Drag amplification: {peak_combined_drag / peak_wave_drag:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()
