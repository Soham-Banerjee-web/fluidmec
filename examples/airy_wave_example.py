"""Fluidmec Lesson 19: Linear Airy wave theory visualisation."""

import os
import sys
from pathlib import Path

import numpy as np

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from fluidmec.waves import (
    cosh_depth_factor,
    dispersion_angular_frequency,
    group_velocity,
    phase_velocity_from_wave_number,
    sinh_depth_factor,
    solve_wave_number,
    stream_function,
    surface_elevation,
    surface_elevation_time_derivative,
    velocity_potential,
)


def main():
    """Generate static and optionally animated wave fields."""

    # --------------------------------------------------
    # 1. Absolute output paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "outputs"

    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / "airy_wave_analysis.png"
    gif_path = output_dir / "airy_wave_propagation.gif"

    # --------------------------------------------------
    # 2. Physical parameters
    # --------------------------------------------------

    gravity = 9.81
    amplitude = 1.0
    period = 8.0
    depth = 20.0

    k = solve_wave_number(period, depth, gravity)

    omega = dispersion_angular_frequency(k, depth, gravity)

    wavelength = 2.0 * np.pi / k

    cp = phase_velocity_from_wave_number(k, depth, gravity)

    cg = group_velocity(k, depth, gravity)

    print("\n" + "=" * 65)
    print("FLUIDMEC | LINEAR AIRY WAVE THEORY")
    print("=" * 65)

    print(f"Wave amplitude:      {amplitude:.6f} m")
    print(f"Wave height:         {2 * amplitude:.6f} m")
    print(f"Wave period:         {period:.6f} s")
    print(f"Water depth:         {depth:.6f} m")
    print(f"Wave number:         {k:.8f} rad/m")
    print(f"Angular frequency:   {omega:.8f} rad/s")
    print(f"Wavelength:          {wavelength:.6f} m")
    print(f"Phase velocity:      {cp:.6f} m/s")
    print(f"Group velocity:      {cg:.6f} m/s")
    print(f"Dimensionless depth: {k * depth:.6f}")
    print(f"Wave steepness ka:   {k * amplitude:.6f}")

    # --------------------------------------------------
    # 3. Computational grid
    # --------------------------------------------------

    x = np.linspace(0.0, 2.0 * wavelength, 500)
    z = np.linspace(-depth, 0.0, 150)

    xx, zz = np.meshgrid(x, z)

    time = 0.0

    eta = surface_elevation(amplitude, x, time, k, omega)

    phi = velocity_potential(amplitude, xx, zz, time, k, depth, gravity)

    psi = stream_function(amplitude, xx, zz, time, k, depth, gravity)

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
        }
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(21, 12),
        constrained_layout=True,
    )

    fig.suptitle(
        "FLUIDMEC | Linear Airy Wave Theory\nFinite-depth surface gravity wave fields",
        fontsize=22,
        fontweight="bold",
    )

    # --------------------------------------------------
    # Panel 1: Surface elevation
    # --------------------------------------------------

    ax = axes[0, 0]

    for snapshot in [
        0.0,
        period / 4.0,
        period / 2.0,
    ]:
        elevation = surface_elevation(
            amplitude,
            x,
            snapshot,
            k,
            omega,
        )

        ax.plot(
            x,
            elevation,
            linewidth=2,
            label=f"t = {snapshot:.1f} s",
        )

    ax.axhline(
        0.0,
        linestyle="--",
        color="grey",
        label="Still-water level",
    )

    ax.set_title("1. Progressive surface elevation")
    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Surface elevation (m)")
    ax.legend()

    # --------------------------------------------------
    # Panel 2: Velocity potential
    # --------------------------------------------------

    ax = axes[0, 1]

    phi_limit = np.max(np.abs(phi))

    phi_levels = np.linspace(-phi_limit, phi_limit, 41)

    contour = ax.contourf(
        xx,
        zz,
        phi,
        levels=phi_levels,
        cmap="RdBu_r",
        extend="both",
    )

    ax.contour(
        xx,
        zz,
        phi,
        levels=12,
        colors="black",
        linewidths=0.4,
        alpha=0.4,
    )

    ax.plot(x, eta, color="navy", linewidth=1.5)

    fig.colorbar(
        contour,
        ax=ax,
        label="Velocity potential (m²/s)",
    )

    ax.set_title("2. Velocity potential field")
    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Vertical position (m)")
    ax.set_ylim(-depth, 1.5 * amplitude)

    # --------------------------------------------------
    # Panel 3: Stream function
    # --------------------------------------------------

    ax = axes[0, 2]

    psi_limit = np.max(np.abs(psi))

    psi_levels = np.linspace(-psi_limit, psi_limit, 41)

    contour = ax.contourf(
        xx,
        zz,
        psi,
        levels=psi_levels,
        cmap="BrBG",
        extend="both",
    )

    ax.contour(
        xx,
        zz,
        psi,
        levels=16,
        colors="black",
        linewidths=0.5,
        alpha=0.5,
    )

    ax.plot(x, eta, color="navy", linewidth=1.5)

    fig.colorbar(
        contour,
        ax=ax,
        label="Stream function (m²/s)",
    )

    ax.set_title("3. Stream function field")
    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Vertical position (m)")
    ax.set_ylim(-depth, 1.5 * amplitude)

    # --------------------------------------------------
    # Panel 4: Depth attenuation
    # --------------------------------------------------

    ax = axes[1, 0]

    c = cosh_depth_factor(k, z, depth)
    s = sinh_depth_factor(k, z, depth)

    ax.plot(
        c,
        z,
        linewidth=2.5,
        label="Cosh depth factor",
    )

    ax.plot(
        s,
        z,
        linewidth=2.5,
        label="Sinh depth factor",
    )

    ax.plot(
        np.exp(k * z),
        z,
        linestyle="--",
        label="Deep-water approximation",
    )

    ax.set_title("4. Vertical depth attenuation")
    ax.set_xlabel("Dimensionless attenuation factor")
    ax.set_ylabel("Vertical position (m)")
    ax.legend()

    # --------------------------------------------------
    # Panel 5: Free-surface boundary conditions
    # --------------------------------------------------

    ax = axes[1, 1]

    dt = 1e-4
    dz = 1e-3

    phi_plus = velocity_potential(
        amplitude,
        x,
        0.0,
        time + dt,
        k,
        depth,
        gravity,
    )

    phi_minus = velocity_potential(
        amplitude,
        x,
        0.0,
        time - dt,
        k,
        depth,
        gravity,
    )

    phi_t = (phi_plus - phi_minus) / (2.0 * dt)

    dynamic_residual = phi_t + gravity * eta

    phi_0 = velocity_potential(
        amplitude,
        x,
        0.0,
        time,
        k,
        depth,
        gravity,
    )

    phi_1 = velocity_potential(
        amplitude,
        x,
        -dz,
        time,
        k,
        depth,
        gravity,
    )

    phi_2 = velocity_potential(
        amplitude,
        x,
        -2.0 * dz,
        time,
        k,
        depth,
        gravity,
    )

    phi_z = (3.0 * phi_0 - 4.0 * phi_1 + phi_2) / (2.0 * dz)

    eta_t = surface_elevation_time_derivative(amplitude, x, time, k, omega)

    kinematic_residual = eta_t - phi_z

    # Normalise residuals by characteristic scales.
    dynamic_normalised = dynamic_residual / (gravity * amplitude)

    kinematic_normalised = kinematic_residual / (amplitude * omega)

    ax.plot(
        x,
        dynamic_normalised,
        linewidth=2,
        label="Dynamic residual",
    )

    ax.plot(
        x,
        kinematic_normalised,
        linewidth=2,
        label="Kinematic residual",
    )

    ax.axhline(0.0, linestyle="--", color="grey")

    ax.set_title("5. Free-surface boundary validation")
    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Normalised residual")
    ax.legend()

    # --------------------------------------------------
    # Panel 6: Laplace equation validation
    # --------------------------------------------------

    ax = axes[1, 2]

    dx_grid = x[1] - x[0]
    dz_grid = z[1] - z[0]

    phi_xx = (phi[1:-1, 2:] - 2.0 * phi[1:-1, 1:-1] + phi[1:-1, :-2]) / dx_grid**2

    phi_zz = (phi[2:, 1:-1] - 2.0 * phi[1:-1, 1:-1] + phi[:-2, 1:-1]) / dz_grid**2

    laplace_residual = phi_xx + phi_zz

    laplace_scale = gravity * amplitude * k**2 / omega

    laplace_normalised = laplace_residual / laplace_scale

    limit = max(
        np.max(np.abs(laplace_normalised)),
        1e-15,
    )

    contour = ax.contourf(
        xx[1:-1, 1:-1],
        zz[1:-1, 1:-1],
        laplace_normalised,
        levels=np.linspace(-limit, limit, 41),
        cmap="RdBu_r",
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Normalised Laplace residual",
    )

    ax.set_title("6. Laplace equation validation")
    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Vertical position (m)")

    # --------------------------------------------------
    # 5. Save the scientific dashboard
    # --------------------------------------------------

    for ax in axes.flat:
        ax.grid(
            True,
            alpha=0.15,
            linestyle="--",
        )

    print("\nSaving high-resolution dashboard...")

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not png_path.is_file():
        raise RuntimeError("PNG generation failed.")

    print(f"PNG saved: {png_path}")
    print(f"PNG size: {png_path.stat().st_size / 1024**2:.2f} MB")

    print(
        f"Maximum normalised dynamic residual: {np.max(np.abs(dynamic_normalised)):.6e}"
    )

    print(
        "Maximum normalised kinematic residual: "
        f"{np.max(np.abs(kinematic_normalised)):.6e}"
    )

    print(
        f"Maximum normalised Laplace residual: {np.max(np.abs(laplace_normalised)):.6e}"
    )

    # --------------------------------------------------
    # 6. Optional animated wave field
    # --------------------------------------------------

    if "--animate" not in sys.argv:
        print("\nRun with --animate to generate the GIF.")
        return

    print("\nGenerating animated wave field...")

    fig_anim, ax = plt.subplots(
        figsize=(12, 6),
        constrained_layout=True,
    )

    field = ax.imshow(
        phi,
        extent=[x[0], x[-1], -depth, 0.0],
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-phi_limit,
        vmax=phi_limit,
        interpolation="bilinear",
    )

    fig_anim.colorbar(
        field,
        ax=ax,
        label="Velocity potential (m²/s)",
    )

    (line,) = ax.plot(
        x,
        eta,
        color="navy",
        linewidth=2.5,
        label="Free surface",
    )

    ax.axhline(
        0.0,
        linestyle="--",
        color="grey",
        label="Still-water level",
    )

    ax.axhline(
        -depth,
        color="saddlebrown",
        linewidth=3,
        label="Seabed",
    )

    ax.set_xlabel("Horizontal distance (m)")
    ax.set_ylabel("Vertical position (m)")
    ax.set_ylim(-depth - 0.5, 2.0 * amplitude)
    ax.legend(loc="lower right")

    title = ax.set_title("Fluidmec | Airy wave propagation | t = 0.00 s")

    frames = 80

    def update(frame):
        current_time = frame * period / frames

        current_eta = surface_elevation(amplitude, x, current_time, k, omega)

        current_phi = velocity_potential(
            amplitude,
            xx,
            zz,
            current_time,
            k,
            depth,
            gravity,
        )

        field.set_data(current_phi)
        line.set_ydata(current_eta)

        title.set_text(f"Fluidmec | Airy wave propagation | t = {current_time:.2f} s")

        return field, line, title

    animation = FuncAnimation(
        fig_anim,
        update,
        frames=frames,
        interval=100,
        blit=False,
    )

    animation.save(
        gif_path,
        writer=PillowWriter(fps=10),
        dpi=120,
    )

    plt.close(fig_anim)

    if not gif_path.is_file():
        raise RuntimeError("GIF generation failed.")

    print(f"GIF saved: {gif_path}")
    print(f"GIF size: {gif_path.stat().st_size / 1024**2:.2f} MB")

    print("\nVISUALISATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
