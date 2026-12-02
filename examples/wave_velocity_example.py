"""Fluidmec Lesson 18: Phase and group velocity analysis."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from fluidmec.waves import (
    deep_water_group_velocity,
    deep_water_phase_velocity,
    dispersion_angular_frequency,
    group_velocity,
    group_velocity_factor,
    group_velocity_from_period,
    phase_velocity_from_period,
    shallow_water_group_velocity,
    solve_wave_number,
    solve_wavelength,
    wave_regime,
    wave_travel_time,
)


def main():
    """Generate the wave velocity analysis dashboard."""

    # --------------------------------------------------
    # 1. Physical parameters
    # --------------------------------------------------

    period = 8.0
    depth = 20.0
    distance = 10000.0
    gravity = 9.81

    depths = np.geomspace(0.01, 1000.0, 500)

    # --------------------------------------------------
    # 2. Fluidmec calculations
    # --------------------------------------------------

    cp = phase_velocity_from_period(period, depths, gravity)
    cg = group_velocity_from_period(period, depths, gravity)

    cp_deep = deep_water_phase_velocity(period, gravity)
    cg_deep = deep_water_group_velocity(period, gravity)

    cg_shallow = shallow_water_group_velocity(depths, gravity)

    k0 = solve_wave_number(period, depth, gravity)
    wavelength = solve_wavelength(period, depth, gravity)

    cp0 = phase_velocity_from_period(period, depth, gravity)
    cg0 = group_velocity_from_period(period, depth, gravity)

    kh0 = k0 * depth
    n0 = group_velocity_factor(kh0)

    phase_time = wave_travel_time(distance, cp0)
    group_time = wave_travel_time(distance, cg0)

    # --------------------------------------------------
    # 3. Print engineering results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FLUIDMEC | PHASE AND GROUP VELOCITY")
    print("=" * 60)

    print(f"Wave period:          {period:.4f} s")
    print(f"Water depth:          {depth:.4f} m")
    print(f"Gravity:              {gravity:.4f} m/s²")
    print(f"Wave number:          {k0:.8f} rad/m")
    print(f"Wavelength:           {wavelength:.6f} m")
    print(f"Dimensionless depth:  {kh0:.6f}")
    print(f"Phase velocity:       {cp0:.6f} m/s")
    print(f"Group velocity:       {cg0:.6f} m/s")
    print(f"Group factor:         {n0:.6f}")
    print(f"Wave regime:          {wave_regime(depth, wavelength)}")
    print(f"Phase travel time:    {phase_time / 60:.4f} min")
    print(f"Group travel time:    {group_time / 60:.4f} min")

    # --------------------------------------------------
    # 4. Figure configuration
    # --------------------------------------------------

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(20, 12),
        constrained_layout=True,
    )

    fig.suptitle(
        "FLUIDMEC | Phase and Group Velocity Analysis\nLinear Surface Gravity Waves",
        fontsize=22,
        fontweight="bold",
    )

    # --------------------------------------------------
    # Panel 1: Velocity versus water depth
    # --------------------------------------------------

    ax = axes[0, 0]

    ax.semilogx(
        depths,
        cp,
        linewidth=2.5,
        label="Phase velocity",
    )

    ax.semilogx(
        depths,
        cg,
        linewidth=2.5,
        label="Group velocity",
    )

    ax.axhline(
        cp_deep,
        linestyle="--",
        label="Deep-water phase limit",
    )

    ax.axhline(
        cg_deep,
        linestyle=":",
        label="Deep-water group limit",
    )

    ax.scatter(depth, cp0, s=60, zorder=5)
    ax.scatter(depth, cg0, s=60, zorder=5)

    ax.set_title("1. Wave velocities versus depth")
    ax.set_xlabel("Water depth (m)")
    ax.set_ylabel("Velocity (m/s)")
    ax.legend()

    # --------------------------------------------------
    # Panel 2: Group velocity factor
    # --------------------------------------------------

    ax = axes[0, 1]

    kh = np.geomspace(1e-3, 100.0, 500)
    n = group_velocity_factor(kh)

    ax.semilogx(
        kh,
        n,
        linewidth=2.5,
        label="Exact group factor",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        label="Shallow-water limit",
    )

    ax.axhline(
        0.5,
        linestyle=":",
        label="Deep-water limit",
    )

    ax.axvline(
        np.pi / 10.0,
        linestyle="--",
        alpha=0.5,
    )

    ax.axvline(
        np.pi,
        linestyle="--",
        alpha=0.5,
    )

    ax.scatter(kh0, n0, s=60, zorder=5)

    ax.set_title("2. Group velocity factor")
    ax.set_xlabel("Dimensionless depth, kh")
    ax.set_ylabel("Group factor, n = cg/cp")
    ax.set_ylim(0.45, 1.05)
    ax.legend()

    # --------------------------------------------------
    # Panel 3: Group velocity versus period
    # --------------------------------------------------

    ax = axes[0, 2]

    periods = np.linspace(1.0, 25.0, 300)

    for h in [5.0, 20.0, 50.0, 200.0]:
        velocities = group_velocity_from_period(
            periods,
            h,
            gravity,
        )

        ax.plot(
            periods,
            velocities,
            linewidth=2,
            label=f"h = {h:.0f} m",
        )

    ax.set_title("3. Group velocity versus period")
    ax.set_xlabel("Wave period (s)")
    ax.set_ylabel("Group velocity (m/s)")
    ax.legend()

    # --------------------------------------------------
    # Panel 4: Approximation errors
    # --------------------------------------------------

    ax = axes[1, 0]

    deep_error = 100.0 * np.abs(cg_deep - cg) / cg

    shallow_error = 100.0 * np.abs(cg_shallow - cg) / cg

    ax.loglog(
        depths,
        np.maximum(deep_error, 1e-12),
        linewidth=2,
        label="Deep-water approximation",
    )

    ax.loglog(
        depths,
        np.maximum(shallow_error, 1e-12),
        linewidth=2,
        label="Shallow-water approximation",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        label="1% error",
    )

    ax.axhline(
        5.0,
        linestyle=":",
        label="5% error",
    )

    ax.set_title("4. Approximation errors")
    ax.set_xlabel("Water depth (m)")
    ax.set_ylabel("Absolute relative error (%)")
    ax.legend()

    # --------------------------------------------------
    # Panel 5: Numerical validation
    # --------------------------------------------------

    ax = axes[1, 1]

    k_values = np.geomspace(0.001, 1.0, 300)
    delta = 1e-5 * k_values

    omega_plus = dispersion_angular_frequency(
        k_values + delta,
        depth,
        gravity,
    )

    omega_minus = dispersion_angular_frequency(
        k_values - delta,
        depth,
        gravity,
    )

    cg_numerical = (omega_plus - omega_minus) / (2.0 * delta)

    cg_analytical = group_velocity(
        k_values,
        depth,
        gravity,
    )

    ax.semilogx(
        k_values,
        cg_analytical,
        linewidth=3,
        label="Analytical solution",
    )

    ax.semilogx(
        k_values,
        cg_numerical,
        linestyle="--",
        linewidth=2,
        label="Numerical derivative",
    )

    relative_error = np.abs(cg_analytical - cg_numerical) / cg_analytical

    max_error = np.max(relative_error)

    ax.text(
        0.05,
        0.08,
        f"Maximum relative error: {max_error:.2e}",
        transform=ax.transAxes,
        fontsize=10,
        bbox={
            "facecolor": "white",
            "alpha": 0.8,
            "edgecolor": "lightgrey",
        },
    )

    ax.set_title("5. Analytical and numerical validation")
    ax.set_xlabel("Wave number (rad/m)")
    ax.set_ylabel("Group velocity (m/s)")
    ax.legend()

    # --------------------------------------------------
    # Panel 6: Dispersive wave-packet propagation
    # --------------------------------------------------

    ax = axes[1, 2]

    sigma_k = 0.06 * k0

    spectral_k = np.linspace(
        k0 - 5.0 * sigma_k,
        k0 + 5.0 * sigma_k,
        201,
    )

    weights = np.exp(-0.5 * ((spectral_k - k0) / sigma_k) ** 2)

    weights /= np.sum(weights)

    spectral_omega = dispersion_angular_frequency(
        spectral_k,
        depth,
        gravity,
    )

    x = np.linspace(-600.0, 1600.0, 3000)

    amplitude = 1.0

    def wave_packet(position, time):
        """Superpose dispersive linear wave components."""

        phase = spectral_k[:, None] * position[None, :] - spectral_omega[:, None] * time

        return amplitude * np.sum(
            weights[:, None] * np.cos(phase),
            axis=0,
        )

    for time in [0.0, 60.0, 120.0]:
        eta = wave_packet(x, time)

        (line,) = ax.plot(
            x,
            eta,
            linewidth=1.5,
            label=f"t = {time:.0f} s",
        )

        ax.axvline(
            cg0 * time,
            linestyle=":",
            color=line.get_color(),
            alpha=0.6,
        )

    ax.set_title("6. Dispersive wave-packet propagation")
    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Surface elevation (m)")
    ax.legend()

    # --------------------------------------------------
    # 5. Final figure formatting
    # --------------------------------------------------

    for ax in axes.flat:
        ax.grid(
            True,
            which="both",
            alpha=0.25,
            linestyle="--",
        )

    # --------------------------------------------------
    # 6. Save using an absolute project-relative path
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    output_directory = project_root / "outputs"

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = output_directory / "wave_velocity_analysis.png"

    print("\nSaving high-resolution figure...")

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    # --------------------------------------------------
    # 7. Confirm successful generation
    # --------------------------------------------------

    if not output_file.is_file():
        raise RuntimeError("PNG generation failed.")

    file_size = output_file.stat().st_size / 1024**2

    print("\n" + "=" * 60)
    print("VISUALISATION GENERATED SUCCESSFULLY")
    print("=" * 60)

    print(f"Maximum numerical error: {max_error:.6e}")
    print(f"Output file: {output_file}")
    print(f"File size: {file_size:.2f} MB")
    print("=" * 60)


if __name__ == "__main__":
    main()
