"""Scientific visualisation and animation of linear wave kinematics.

Run
---
python examples/wave_kinematics_example.py
python examples/wave_kinematics_example.py --animate

Outputs are written relative to the absolute project root.
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from fluidmec.waves import (
    dispersion_angular_frequency,
    orbital_velocity_amplitudes,
    particle_acceleration,
    particle_position,
    particle_velocity,
    solve_wave_number,
    surface_elevation,
)

G = 9.81
A = 1.0
T = 8.0
H = 20.0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

BLUE = "#176B9B"
ORANGE = "#D97732"
GREEN = "#20866C"
NAVY = "#15324A"


def save_figure(fig, path):
    """Save and verify a high-resolution scientific figure."""
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Figure was not generated: {path}")

    print(f"Saved: {path}")
    print(f"Size: {path.stat().st_size / 1024:.1f} KB")


def create_analysis(k, omega, wavelength):
    """Generate six scientific analysis panels."""
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(21, 12),
        layout="constrained",
    )

    fig.suptitle(
        "Fluidmec | Linear Wave Particle Kinematics\n"
        f"H = {2 * A:.2f} m | T = {T:.2f} s | "
        f"h = {H:.2f} m | L = {wavelength:.2f} m",
        fontsize=21,
        fontweight="bold",
        color=NAVY,
    )

    # Panel 1: Eulerian velocity vector field.
    ax = axes[0, 0]

    x = np.linspace(0, wavelength, 32)
    z = np.linspace(-H, 0, 13)

    X, Z = np.meshgrid(x, z)

    u, w = particle_velocity(A, X, Z, 0.0, k, H, G)
    speed = np.hypot(u, w)

    q = ax.quiver(
        X,
        Z,
        u,
        w,
        speed,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=0.6,
        width=0.004,
    )

    x_surface = np.linspace(0, wavelength, 500)

    eta = surface_elevation(A, x_surface, 0.0, k, omega)

    ax.plot(x_surface, eta, color=BLUE, linewidth=2)
    ax.axhline(0, color="grey", linestyle="--")
    ax.axhline(-H, color="#8B7355", linewidth=3)

    fig.colorbar(q, ax=ax, label="Velocity magnitude [m/s]")

    ax.set(
        title="A. Eulerian velocity vector field",
        xlabel="Horizontal coordinate [m]",
        ylabel="Vertical coordinate [m]",
        ylim=(-H - 1, A + 2),
    )

    # Panel 2: Depth-dependent velocity amplitudes.
    ax = axes[0, 1]

    z_profile = np.linspace(-H, 0, 300)

    u_max, w_max = orbital_velocity_amplitudes(A, k, z_profile, H, G)

    ax.plot(
        u_max,
        z_profile,
        color=BLUE,
        linewidth=2.5,
        label="Horizontal amplitude",
    )

    ax.plot(
        w_max,
        z_profile,
        color=ORANGE,
        linewidth=2.5,
        label="Vertical amplitude",
    )

    ax.set(
        title="B. Maximum component velocities",
        xlabel="Velocity amplitude [m/s]",
        ylabel="Vertical coordinate [m]",
    )

    ax.legend()

    # Panel 3: First-order orbital trajectories.
    ax = axes[0, 2]

    times = np.linspace(0, 2 * np.pi / omega, 400)

    mean_x = 0.0
    depths = [-1.0, -5.0, -10.0, -15.0, -H]

    for z0 in depths:
        xp, zp = particle_position(A, mean_x, z0, times, k, H, G)

        ax.plot(
            xp,
            zp,
            linewidth=2,
            label=f"z₀ = {z0:.0f} m",
        )

        ax.scatter(mean_x, z0, color=NAVY, s=12)

    ax.axhline(-H, color="#8B7355", linewidth=2)

    ax.set(
        title="C. First-order particle orbits",
        xlabel="Horizontal coordinate [m]",
        ylabel="Vertical coordinate [m]",
    )

    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=9, loc="upper right")

    # Panel 4: Velocity time series.
    ax = axes[1, 0]

    t = np.linspace(0, 2 * T, 600)

    x0 = 0.0
    z0 = -5.0

    u, w = particle_velocity(A, x0, z0, t, k, H, G)

    ax.plot(t, u, color=BLUE, linewidth=2, label="u")
    ax.plot(t, w, color=ORANGE, linewidth=2, label="w")

    ax.set(
        title="D. Velocity time series at z = -5 m",
        xlabel="Time [s]",
        ylabel="Velocity [m/s]",
    )

    ax.legend()

    # Panel 5: Acceleration time series.
    ax = axes[1, 1]

    ax_horizontal, az_vertical = particle_acceleration(A, x0, z0, t, k, H, G)

    ax.plot(
        t,
        ax_horizontal,
        color=BLUE,
        linewidth=2,
        label="Horizontal acceleration",
    )

    ax.plot(
        t,
        az_vertical,
        color=ORANGE,
        linewidth=2,
        label="Vertical acceleration",
    )

    ax.set(
        title="E. First-order acceleration time series",
        xlabel="Time [s]",
        ylabel="Acceleration [m/s²]",
    )

    ax.legend()

    # Panel 6: Independent numerical differentiation.
    ax = axes[1, 2]

    dt = 1e-4

    plus = np.asarray(particle_velocity(A, x0, z0, t + dt, k, H, G))

    minus = np.asarray(particle_velocity(A, x0, z0, t - dt, k, H, G))

    numerical = (plus - minus) / (2 * dt)

    analytical = np.asarray(particle_acceleration(A, x0, z0, t, k, H, G))

    residual = numerical - analytical

    ax.plot(
        t,
        residual[0],
        color=BLUE,
        linewidth=1.4,
        label="Horizontal residual",
    )

    ax.plot(
        t,
        residual[1],
        color=GREEN,
        linewidth=1.4,
        label="Vertical residual",
    )

    ax.axhline(0, color="grey", linestyle="--")

    ax.set(
        title="F. Acceleration validation residual",
        xlabel="Time [s]",
        ylabel="Numerical − analytical [m/s²]",
    )

    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    ax.legend(fontsize=9)

    for axis in axes.flat:
        axis.grid(True, alpha=0.2)
        axis.title.set_fontweight("bold")

    save_figure(fig, OUTPUT_DIR / "wave_kinematics_analysis.png")

    print(
        "Maximum acceleration residual:",
        f"{np.max(np.abs(residual)):.6e} m/s²",
    )


def create_animation(k, omega, wavelength):
    """Animate first-order particle orbits beneath a regular wave."""
    fig, ax = plt.subplots(
        figsize=(16, 8),
        layout="constrained",
    )

    fig.patch.set_facecolor("#081C2C")
    ax.set_facecolor("#0B2B40")

    x_surface = np.linspace(0, 2 * wavelength, 800)

    x_mean = np.linspace(
        0.08 * wavelength,
        1.92 * wavelength,
        14,
    )

    z_mean = np.array([-1.0, -4.0, -8.0, -13.0, -H])

    X0, Z0 = np.meshgrid(x_mean, z_mean)

    period = 2 * np.pi / omega
    orbit_times = np.linspace(0, period, 200)

    # Draw the closed first-order trajectories.
    for x0, z0 in zip(X0.ravel(), Z0.ravel()):
        xp, zp = particle_position(A, x0, z0, orbit_times, k, H, G)

        ax.plot(
            xp,
            zp,
            color="#55B5D9",
            linewidth=0.65,
            alpha=0.35,
        )

    eta = surface_elevation(A, x_surface, 0.0, k, omega)

    (surface_line,) = ax.plot(
        x_surface,
        eta,
        color="#8CEBFF",
        linewidth=2.8,
    )

    water = [
        ax.fill_between(
            x_surface,
            -H,
            eta,
            color="#12658A",
            alpha=0.20,
        )
    ]

    xp, zp = particle_position(A, X0, Z0, 0.0, k, H, G)

    particles = ax.scatter(
        xp.ravel(),
        zp.ravel(),
        s=32,
        c=np.tile(
            np.linspace(0.2, 1.0, len(z_mean))[:, None],
            (1, len(x_mean)),
        ).ravel(),
        cmap="cool",
        edgecolors="white",
        linewidths=0.35,
        zorder=5,
    )

    u, w = particle_velocity(A, X0, Z0, 0.0, k, H, G)

    arrows = ax.quiver(
        xp,
        zp,
        u,
        w,
        color="#E4F7FF",
        angles="xy",
        scale_units="xy",
        scale=0.5,
        width=0.002,
        alpha=0.8,
        zorder=4,
    )

    ax.axhline(0, color="white", linestyle="--", alpha=0.35)

    ax.axhline(-H, color="#C5A77A", linewidth=3)

    ax.fill_between(
        x_surface,
        -H - 2,
        -H,
        color="#6E5943",
        alpha=0.8,
    )

    ax.set_xlim(0, 2 * wavelength)
    ax.set_ylim(-H - 2, 4)

    ax.set_xlabel("Horizontal coordinate [m]", color="white")
    ax.set_ylabel("Vertical coordinate [m]", color="white")

    ax.tick_params(colors="white")
    ax.grid(alpha=0.1, color="white")

    for spine in ax.spines.values():
        spine.set_color("#4A718A")

    ax.set_title(
        "FLUIDMEC | WAVE PARTICLE KINEMATICS",
        fontsize=19,
        fontweight="bold",
        color="white",
        pad=15,
    )

    time_text = ax.text(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
        color="white",
        fontsize=11,
        verticalalignment="top",
    )

    ax.text(
        0.98,
        0.04,
        "First-order Airy theory | SI units",
        transform=ax.transAxes,
        color="#B8D9E8",
        horizontalalignment="right",
        fontsize=10,
    )

    frames = np.linspace(0, period, 120, endpoint=False)

    def update(t):
        eta = surface_elevation(A, x_surface, t, k, omega)

        surface_line.set_ydata(eta)

        water[0].remove()

        water[0] = ax.fill_between(
            x_surface,
            -H,
            eta,
            color="#12658A",
            alpha=0.20,
        )

        xp, zp = particle_position(A, X0, Z0, t, k, H, G)

        particles.set_offsets(np.column_stack((xp.ravel(), zp.ravel())))

        u, w = particle_velocity(A, X0, Z0, t, k, H, G)

        arrows.set_offsets(np.column_stack((xp.ravel(), zp.ravel())))

        arrows.set_UVC(u.ravel(), w.ravel())

        time_text.set_text(
            f"Time: {t:.2f} s / {period:.2f} s\n"
            f"H = {2 * A:.1f} m | T = {T:.1f} s | "
            f"h = {H:.1f} m"
        )

        return surface_line, particles, arrows, time_text

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000 / 15,
        blit=False,
        repeat=True,
    )

    path = OUTPUT_DIR / "wave_particle_orbits.gif"

    animation.save(
        path,
        writer=PillowWriter(fps=15),
        dpi=100,
    )

    plt.close(fig)

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Animation was not generated: {path}")

    print(f"Saved: {path}")
    print(f"Size: {path.stat().st_size / 1024**2:.2f} MB")


def main():
    """Run scientific analysis and optional orbital animation."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--animate",
        action="store_true",
        help="Generate the particle orbital GIF.",
    )

    args = parser.parse_args()

    plt.switch_backend("Agg")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    k = solve_wave_number(T, H, G)
    omega = dispersion_angular_frequency(k, H, G)
    wavelength = 2 * np.pi / k

    print("Fluidmec: Wave Particle Kinematics")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Wave number: {k:.8f} rad/m")
    print(f"Angular frequency: {omega:.8f} rad/s")
    print(f"Wavelength: {wavelength:.4f} m")

    create_analysis(k, omega, wavelength)

    if args.animate:
        create_animation(k, omega, wavelength)


if __name__ == "__main__":
    main()
