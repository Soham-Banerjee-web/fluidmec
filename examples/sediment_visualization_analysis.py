"""Integrated sediment transport visualisation example."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

from fluidmec import sediment
from fluidmec.visualization import (
    animate_bed_evolution,
    plot_bed_evolution,
    plot_bedload_transport,
    plot_morphodynamic_surface,
    plot_particle_drag,
    plot_rouse_profiles,
    plot_sediment_conservation,
    plot_sediment_dashboard,
    plot_sediment_exchange,
    plot_sediment_regime_map,
    plot_settling_velocity,
    plot_shields_diagram,
)

OUTPUT = Path("outputs/lesson44")
OUTPUT.mkdir(parents=True, exist_ok=True)

RHO_P = 2650.0
RHO_F = 1000.0
NU = 1e-6
DEPTH = 5.0
REFERENCE = 0.25
CONCENTRATION = 0.001
POROSITY = 0.4
LENGTH = 100.0
DURATION = 2000.0
K = 0.012
N = 200

diameter = np.geomspace(1e-5, 2e-2, 400)

reynolds = np.geomspace(0.01, 2e5, 400)

dstar = np.geomspace(0.1, 1000, 400)

theta = np.linspace(0, 0.5, 400)

ustar = np.linspace(0.005, 0.15, 200)

ws = np.linspace(0.001, 0.1, 200)

dx = LENGTH / N

x = (np.arange(N) + 0.5) * dx

initial = 0.2 * np.sin(2 * np.pi * x / LENGTH)

speed = sediment.morphodynamic_wave_speed(K, POROSITY)

dt = sediment.morphodynamic_time_step(speed, dx)

steps = int(np.ceil(DURATION / dt))

result = sediment.solve_exner_1d(
    initial,
    dx,
    POROSITY,
    K,
    DURATION,
    steps,
)

erosion = 0.002 * np.exp(-(((x - 30) / 10) ** 2))

deposition = 0.0015 * np.exp(-(((x - 70) / 12) ** 2))

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)


def export(fig, name, formats=("png",)):
    """Save a figure in selected publication formats."""
    for extension in formats:
        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print("Created:", path)

    plt.close(fig)


fig, _ = plot_settling_velocity(
    diameter,
    RHO_P,
    RHO_F,
    NU,
)

export(fig, "01_settling_velocity")

fig, _ = plot_particle_drag(reynolds)

export(fig, "02_particle_drag")

fig, _ = plot_shields_diagram(dstar)

export(fig, "03_shields_diagram")

fig, _ = plot_sediment_regime_map(
    ustar,
    ws,
)

export(fig, "04_sediment_regime_map")

fig, _ = plot_bedload_transport(theta)

export(fig, "05_bedload_transport")

fig, _ = plot_rouse_profiles(
    DEPTH,
    REFERENCE,
    CONCENTRATION,
    [0, 0.3, 0.8, 1.5, 2.5, 5],
)

export(fig, "06_rouse_profiles")

fig, _ = plot_sediment_exchange(
    x,
    erosion,
    deposition,
)

export(fig, "07_sediment_exchange")

fig, _ = plot_bed_evolution(
    x,
    result,
    n_profiles=6,
)

export(fig, "08_bed_evolution")

fig, _ = plot_morphodynamic_surface(
    x,
    result,
)

export(
    fig,
    "09_morphodynamic_surface",
    ("png", "pdf"),
)

fig, _ = plot_sediment_conservation(result)

export(fig, "10_sediment_conservation")

fig, _ = plot_sediment_dashboard(
    diameter,
    x,
    result,
    RHO_P,
    RHO_F,
    NU,
    DEPTH,
    REFERENCE,
    CONCENTRATION,
)

export(
    fig,
    "11_sediment_dashboard",
    ("png", "pdf", "svg"),
)

fig, animation = animate_bed_evolution(
    x,
    result,
    interval=80,
    max_frames=100,
)

animation.save(
    OUTPUT / "12_bed_evolution.gif",
    writer=PillowWriter(fps=12),
    dpi=120,
)

plt.close(fig)

print("Created: 12_bed_evolution.gif")


# Export settling velocity datasets.

stokes = sediment.stokes_settling_velocity(
    diameter,
    RHO_P,
    RHO_F,
    NU,
)

newton = sediment.newton_settling_velocity(
    diameter,
    RHO_P,
    RHO_F,
)

fc = sediment.ferguson_church_settling_velocity(
    diameter,
    RHO_P,
    RHO_F,
    NU,
)

np.savetxt(
    OUTPUT / "settling_velocity.csv",
    np.column_stack(
        [
            diameter,
            stokes,
            newton,
            fc,
        ]
    ),
    delimiter=",",
    header="diameter_m,stokes_m_s,newton_m_s,fc_m_s",
    comments="",
)


# Export sediment mobility data.

critical = sediment.critical_shields_parameter(dstar)

np.savetxt(
    OUTPUT / "shields_threshold.csv",
    np.column_stack(
        [
            dstar,
            critical,
        ]
    ),
    delimiter=",",
    header="dimensionless_diameter,critical_shields",
    comments="",
)


# Export bedload transport comparison.

mpm = sediment.meyer_peter_muller_transport(theta)

wp = sediment.wong_parker_transport(theta)

np.savetxt(
    OUTPUT / "bedload_transport.csv",
    np.column_stack(
        [
            theta,
            mpm,
            wp,
        ]
    ),
    delimiter=",",
    header="shields,mpm_transport,wp_transport",
    comments="",
)


# Export Rouse concentration profiles.

z = sediment.rouse_elevation_grid(
    DEPTH,
    REFERENCE,
    n_points=501,
)

numbers = [0, 0.3, 0.8, 1.5, 2.5, 5]

profiles = [
    sediment.rouse_concentration(
        z,
        DEPTH,
        REFERENCE,
        CONCENTRATION,
        number,
    )
    for number in numbers
]

np.savetxt(
    OUTPUT / "rouse_profiles.csv",
    np.column_stack([z, *profiles]),
    delimiter=",",
    header=("elevation_m," + ",".join(f"concentration_P_{p:g}" for p in numbers)),
    comments="",
)


# Export morphodynamic solution.

tt, xx = np.meshgrid(
    result["time"],
    x,
    indexing="ij",
)

np.savetxt(
    OUTPUT / "bed_evolution.csv",
    np.column_stack(
        [
            tt.ravel(),
            xx.ravel(),
            result["bed_elevation"].ravel(),
        ]
    ),
    delimiter=",",
    header="time_s,position_m,bed_elevation_m",
    comments="",
)


# Export conservation diagnostics.

np.savetxt(
    OUTPUT / "mass_conservation.csv",
    np.column_stack(
        [
            result["time"],
            result["solid_volume_change"],
            result["boundary_volume"],
            result["source_volume"],
            result["mass_residual"],
        ]
    ),
    delimiter=",",
    header=(
        "time_s,solid_volume_change_m2,"
        "boundary_volume_m2,source_volume_m2,"
        "mass_residual_kg_m"
    ),
    comments="",
)


# Scientific verification.

exact = 0.2 * np.sin(2 * np.pi * (x - speed * DURATION) / LENGTH)

error = np.mean(np.abs(result["bed_elevation"][-1] - exact))

residual = np.max(np.abs(result["mass_residual"]))

assert np.isclose(speed, 0.02)
assert result["cfl"] <= 1.0
assert residual < 1e-8
assert error < 0.005

assert np.all(np.diff(fc) > 0)

assert np.all(mpm[theta <= 0.047] == 0)

assert np.all(wp[theta <= 0.0495] == 0)

print()
print("=" * 65)
print("FLUIDMEC LESSON 44: SEDIMENT VISUALIZATION")
print("=" * 65)

print(f"Wave speed: {speed:.6f} m/s")
print(f"Morphodynamic CFL: {result['cfl']:.6f}")
print(f"Analytical displacement: {speed * DURATION:.3f} m")
print(f"Mean bed error: {error:.6e} m")
print(f"Maximum mass residual: {residual:.6e} kg/m")

print("PASS: Settling velocity monotonicity")
print("PASS: Bedload transport thresholds")
print("PASS: Analytical bedform propagation")
print("PASS: Numerical sediment conservation")
print("PASS: Scientific visualization exports")

print("Output directory:", OUTPUT.resolve())
