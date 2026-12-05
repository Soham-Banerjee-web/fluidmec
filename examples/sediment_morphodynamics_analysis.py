"""Scientific dashboard for Fluidmec morphodynamics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from fluidmec.sediment import (
    morphodynamic_time_step,
    morphodynamic_wave_speed,
    solve_exner_1d,
)

OUTPUT = Path("outputs/lesson43")
OUTPUT.mkdir(parents=True, exist_ok=True)

LENGTH = 100.0
POROSITY = 0.4
K = 0.012
DURATION = 2000.0
N = 200

dx = LENGTH / N

x = (np.arange(N) + 0.5) * dx

initial = 0.2 * np.sin(2 * np.pi * x / LENGTH)

speed = morphodynamic_wave_speed(K, POROSITY)

dt_limit = morphodynamic_time_step(speed, dx)

n_steps = int(np.ceil(DURATION / dt_limit))

result = solve_exner_1d(
    initial,
    dx,
    POROSITY,
    K,
    DURATION,
    n_steps,
)

time = result["time"]
bed = result["bed_elevation"]

exact = 0.2 * np.sin(2 * np.pi * (x - speed * DURATION) / LENGTH)

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

fig, axes = plt.subplots(
    3,
    2,
    figsize=(18, 16),
    constrained_layout=True,
)

# Panel A: bedform propagation.

ax = axes[0, 0]

indices = np.linspace(0, n_steps, 5, dtype=int)

for i in indices:
    ax.plot(
        x,
        bed[i],
        linewidth=2,
        label=f"t = {time[i]:.0f} s",
    )

ax.plot(
    x,
    exact,
    "k--",
    linewidth=1.5,
    label="Final exact solution",
)

ax.set_xlabel("Distance (m)")
ax.set_ylabel("Bed perturbation (m)")
ax.set_title("A. Linear morphodynamic propagation")
ax.legend()


# Panel B: space-time evolution.

ax = axes[0, 1]

mesh = ax.pcolormesh(
    x,
    time,
    bed,
    cmap="RdBu_r",
    shading="auto",
    vmin=-0.2,
    vmax=0.2,
)

fig.colorbar(
    mesh,
    ax=ax,
    label="Bed perturbation (m)",
)

ax.set_xlabel("Distance (m)")
ax.set_ylabel("Time (s)")
ax.set_title("B. Space-time bed evolution")


# Panel C: prescribed erosion and deposition.

ax = axes[1, 0]

erosion = 0.002 * np.exp(-(((x - 30) / 10) ** 2))

deposition = 0.0015 * np.exp(-(((x - 70) / 12) ** 2))

exchange = solve_exner_1d(
    np.zeros(N),
    dx,
    POROSITY,
    0,
    86400,
    24,
    erosion=erosion,
    deposition=deposition,
)

final_exchange = exchange["bed_elevation"][-1]

ax.plot(
    x,
    final_exchange,
    color="#258C76",
    linewidth=2.5,
)

ax.fill_between(
    x,
    0,
    final_exchange,
    where=final_exchange < 0,
    color="#C65D3B",
    alpha=0.3,
    label="Net erosion",
)

ax.fill_between(
    x,
    0,
    final_exchange,
    where=final_exchange > 0,
    color="#2878B5",
    alpha=0.3,
    label="Net deposition",
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_xlabel("Distance (m)")
ax.set_ylabel("Bed change after 24 h (m)")
ax.set_title("C. Suspended sediment exchange")
ax.legend()


# Panel D: global sediment conservation.

ax = axes[1, 1]

actual = exchange["solid_volume_change"]

expected = exchange["boundary_volume"] + exchange["source_volume"]

ax.plot(
    exchange["time"] / 3600,
    actual,
    linewidth=2.5,
    label="Computed solid-volume change",
)

ax.plot(
    exchange["time"] / 3600,
    expected,
    "k--",
    linewidth=1.5,
    label="Expected conservation budget",
)

ax.set_xlabel("Time (hours)")
ax.set_ylabel("Solid-volume change per width (m2)")
ax.set_title("D. Global sediment conservation")
ax.legend()


# Panel E: numerical grid convergence.

ax = axes[2, 0]

resolutions = np.array([25, 50, 100, 200, 400, 800])

grid_sizes = LENGTH / resolutions

errors = []

for n in resolutions:
    spacing = LENGTH / n

    xc = (np.arange(n) + 0.5) * spacing

    z0 = 0.2 * np.sin(2 * np.pi * xc / LENGTH)

    numerical = solve_exner_1d(
        z0,
        spacing,
        POROSITY,
        K,
        1000,
        int(n),
    )

    analytical = 0.2 * np.sin(2 * np.pi * (xc - speed * 1000) / LENGTH)

    errors.append(np.mean(np.abs(numerical["bed_elevation"][-1] - analytical)))

errors = np.asarray(errors)

orders = np.log2(errors[:-1] / errors[1:])

reference = errors[0] * grid_sizes / grid_sizes[0]

ax.loglog(
    grid_sizes,
    errors,
    "o-",
    linewidth=2.5,
    label="Numerical L1 error",
)

ax.loglog(
    grid_sizes,
    reference,
    "k--",
    label="First-order reference",
)

ax.set_xlabel("Cell width (m)")
ax.set_ylabel("Mean absolute error (m)")
ax.set_title("E. Spatial-temporal convergence")
ax.legend()


# Panel F: morphodynamic stability.

ax = axes[2, 1]

widths = np.linspace(0.1, 5, 200)

for c in [0.01, 0.02, 0.05]:
    stable_dt = 0.8 * widths / c

    ax.plot(
        widths,
        stable_dt,
        linewidth=2.2,
        label=f"Speed = {c} m/s",
    )

ax.set_xlabel("Cell width (m)")
ax.set_ylabel("Recommended time step (s)")
ax.set_title("F. Morphodynamic CFL limits")
ax.legend()


for ax in axes.flat:
    ax.grid(
        True,
        alpha=0.15,
        linestyle="--",
    )

fig.suptitle(
    "Fluidmec | Conservative Sediment Morphodynamics",
    fontsize=22,
    fontweight="bold",
)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        OUTPUT / f"morphodynamics_dashboard.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)


# CSV exports.

np.savetxt(
    OUTPUT / "bedform_profiles.csv",
    np.column_stack(
        [
            x,
            initial,
            bed[-1],
            exact,
        ]
    ),
    delimiter=",",
    header="x_m,initial_m,numerical_m,exact_m",
    comments="",
)

tt, xx = np.meshgrid(time, x, indexing="ij")

np.savetxt(
    OUTPUT / "bed_evolution.csv",
    np.column_stack(
        [
            tt.ravel(),
            xx.ravel(),
            bed.ravel(),
        ]
    ),
    delimiter=",",
    header="time_s,x_m,bed_elevation_m",
    comments="",
)

np.savetxt(
    OUTPUT / "erosion_deposition.csv",
    np.column_stack(
        [
            x,
            erosion,
            deposition,
            final_exchange,
        ]
    ),
    delimiter=",",
    header="x_m,E_kg_m2_s,D_kg_m2_s,bed_change_m",
    comments="",
)

np.savetxt(
    OUTPUT / "sediment_conservation.csv",
    np.column_stack(
        [
            exchange["time"],
            actual,
            expected,
            exchange["mass_residual"],
        ]
    ),
    delimiter=",",
    header="time_s,actual_m2,expected_m2,residual_kg_m",
    comments="",
)

np.savetxt(
    OUTPUT / "grid_convergence.csv",
    np.column_stack(
        [
            resolutions,
            grid_sizes,
            errors,
            reference,
            np.concatenate(([np.nan], orders)),
        ]
    ),
    delimiter=",",
    header="cells,dx_m,error_m,reference_m,order",
    comments="",
)

np.savetxt(
    OUTPUT / "cfl_limits.csv",
    np.column_stack(
        [
            widths,
            0.8 * widths / 0.01,
            0.8 * widths / 0.02,
            0.8 * widths / 0.05,
        ]
    ),
    delimiter=",",
    header="dx_m,dt_c001_s,dt_c002_s,dt_c005_s",
    comments="",
)


# Animated bedform evolution.

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    x,
    initial,
    "--",
    color="grey",
    label="Initial bed",
)

(line,) = ax.plot(
    x,
    initial,
    color="#2878B5",
    linewidth=3,
    label="Numerical bed",
)

(exact_line,) = ax.plot(
    x,
    initial,
    color="#C65D3B",
    linestyle=":",
    linewidth=2,
    label="Exact solution",
)

ax.set_xlim(0, LENGTH)
ax.set_ylim(-0.25, 0.25)
ax.set_xlabel("Distance (m)")
ax.set_ylabel("Bed perturbation (m)")
ax.legend()
ax.grid(alpha=0.2)

frames = np.linspace(0, n_steps, 80, dtype=int)


def update(frame):

    line.set_ydata(bed[frame])

    exact_line.set_ydata(0.2 * np.sin(2 * np.pi * (x - speed * time[frame]) / LENGTH))

    ax.set_title(f"Exner bed evolution | t = {time[frame]:.1f} s")

    return line, exact_line


animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=80,
    blit=False,
)

animation.save(
    OUTPUT / "bedform_evolution.gif",
    writer=PillowWriter(fps=12),
    dpi=100,
)

plt.close(fig)


# Scientific verification.

residual = np.max(np.abs(result["mass_residual"]))

exchange_residual = np.max(np.abs(exchange["mass_residual"]))

assert residual < 1e-8
assert exchange_residual < 1e-8
assert np.all(np.diff(errors) < 0)
assert 0.9 < orders[-1] < 1.1

print("=" * 65)
print("FLUIDMEC LESSON 43: MORPHODYNAMICS")
print("=" * 65)

print(f"Propagation speed: {speed:.6f} m/s")
print(f"Simulation CFL: {result['cfl']:.6f}")
print(f"Periodic mass residual: {residual:.6e} kg/m")
print(f"Exchange mass residual: {exchange_residual:.6e} kg/m")
print(f"Observed convergence order: {orders[-1]:.6f}")

print("PASS: Global sediment conservation")
print("PASS: Suspended exchange conservation")
print("PASS: First-order numerical convergence")
print("PASS: Scientific dashboard and animation")

print("Output directory:", OUTPUT.resolve())
