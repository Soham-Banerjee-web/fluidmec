"""Scientific analysis of sediment erosion and deposition.

Independent reference calculations for Fluidmec Lesson 42.

All dimensional quantities use SI units.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.sediment import (
    critical_shields_parameter,
    dimensionless_particle_diameter,
    ferguson_church_settling_velocity,
    shields_parameter,
)

# ============================================================
# 1. Physical parameters
# ============================================================

RHO = 1000.0
RHO_P = 2650.0
NU = 1e-6
G = 9.81

H = 2.0
TAU_CE = 0.30
TAU_CD = 0.20
M = 0.001
WS = 0.002
CB = 0.50

OUTPUT = Path("outputs/lesson42")
OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Independent reference models
# ============================================================


def erosion_reference(tau, tau_ce, erodibility):
    """Partheniades erosion flux in kg/m2/s."""
    return erodibility * np.maximum(
        np.asarray(tau) / tau_ce - 1.0,
        0.0,
    )


def deposition_reference(tau, tau_cd, ws, concentration):
    """Krone deposition flux in kg/m2/s."""
    return (
        ws
        * concentration
        * np.maximum(
            1.0 - np.asarray(tau) / tau_cd,
            0.0,
        )
    )


def reference_concentration(theta, theta_cr, d, a, d_star):
    """Van Rijn equilibrium volumetric reference concentration."""
    stage = np.maximum(
        np.asarray(theta) / theta_cr - 1.0,
        0.0,
    )

    return 0.015 * (d / a) * stage**1.5 / d_star**0.3


def analytical_concentration(time, c0, erosion, kd, depth):
    """Exact constant-coefficient concentration solution."""
    time = np.asarray(time, dtype=float)

    if kd == 0:
        return c0 + erosion * time / depth

    decay = kd * time / depth

    return c0 * np.exp(-decay) - erosion / kd * np.expm1(-decay)


def conservative_solver(
    duration,
    n_steps,
    depth,
    initial_concentration,
    initial_bed_mass,
    erosion,
    kd,
):
    """Explicit conservative finite-bed exchange reference solver."""
    if duration <= 0 or n_steps < 1 or depth <= 0:
        raise ValueError("Invalid simulation geometry or duration.")

    if (
        min(
            initial_concentration,
            initial_bed_mass,
            erosion,
            kd,
        )
        < 0
    ):
        raise ValueError("Negative physical input.")

    time = np.linspace(0.0, duration, n_steps + 1)
    dt = duration / n_steps

    if kd * dt / depth > 1.0:
        raise ValueError("Time step violates positivity condition.")

    suspended = np.zeros(n_steps + 1)
    bed = np.zeros(n_steps + 1)

    actual_erosion = np.zeros(n_steps)
    actual_deposition = np.zeros(n_steps)

    suspended[0] = depth * initial_concentration
    bed[0] = initial_bed_mass

    for i in range(n_steps):
        concentration = suspended[i] / depth

        eroded = min(
            erosion * dt,
            bed[i],
        )

        deposited = min(
            kd * concentration * dt,
            suspended[i],
        )

        suspended[i + 1] = suspended[i] - deposited + eroded

        bed[i + 1] = bed[i] - eroded + deposited

        actual_erosion[i] = eroded / dt
        actual_deposition[i] = deposited / dt

    total = suspended + bed

    return {
        "time": time,
        "concentration": suspended / depth,
        "suspended_mass": suspended,
        "bed_mass": bed,
        "total_mass": total,
        "mass_residual": total - total[0],
        "erosion_flux": actual_erosion,
        "deposition_flux": actual_deposition,
    }


# ============================================================
# 3. Scientific dashboard
# ============================================================

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

fig, axes = plt.subplots(
    3,
    2,
    figsize=(18, 17),
    constrained_layout=True,
)

EROSION_COLOR = "#C65D3B"
DEPOSITION_COLOR = "#2878B5"
NET_COLOR = "#258C76"
BED_COLOR = "#AD854A"


# ============================================================
# Panel A: Cohesive sediment erosion and deposition
# ============================================================

ax = axes[0, 0]

tau = np.linspace(0.0, 1.2, 601)

erosion = erosion_reference(tau, TAU_CE, M)

deposition = deposition_reference(tau, TAU_CD, WS, CB)

net = erosion - deposition

ax.plot(
    tau,
    erosion * 1000,
    color=EROSION_COLOR,
    linewidth=2.5,
    label="Partheniades erosion",
)

ax.plot(
    tau,
    deposition * 1000,
    color=DEPOSITION_COLOR,
    linewidth=2.5,
    label="Krone deposition",
)

ax.plot(
    tau,
    net * 1000,
    color=NET_COLOR,
    linestyle="--",
    linewidth=2.2,
    label="Net upward exchange",
)

ax.axvline(
    TAU_CE,
    color=EROSION_COLOR,
    linestyle=":",
    label="Critical erosion stress",
)

ax.axvline(
    TAU_CD,
    color=DEPOSITION_COLOR,
    linestyle=":",
    label="Critical deposition stress",
)

ax.axvspan(
    TAU_CD,
    TAU_CE,
    color="grey",
    alpha=0.12,
    label="Inactive exchange interval",
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_xlabel("Bed shear stress (Pa)")
ax.set_ylabel("Sediment mass flux (g/m2/s)")
ax.set_title("A. Cohesive sediment exchange")
ax.legend(loc="upper left")

np.savetxt(
    OUTPUT / "cohesive_exchange.csv",
    np.column_stack(
        [
            tau,
            erosion,
            deposition,
            net,
        ]
    ),
    delimiter=",",
    header="tau_Pa,E_kg_m2_s,D_kg_m2_s,net_kg_m2_s",
    comments="",
)


# ============================================================
# Panel B: Net sediment exchange regime map
# ============================================================

ax = axes[0, 1]

tau_values = np.linspace(0, 1.2, 301)
concentration_values = np.linspace(0, 2.0, 301)

tt, cc = np.meshgrid(
    tau_values,
    concentration_values,
)

ee = erosion_reference(tt, TAU_CE, M)

dd = deposition_reference(tt, TAU_CD, WS, cc)

jj = ee - dd

limit = np.max(np.abs(jj)) * 1000

mesh = ax.pcolormesh(
    tt,
    cc,
    jj * 1000,
    cmap="RdBu_r",
    shading="auto",
    vmin=-limit,
    vmax=limit,
)

fig.colorbar(
    mesh,
    ax=ax,
    label="Net upward mass flux (g/m2/s)",
)

ax.axvline(
    TAU_CD,
    color="black",
    linestyle="--",
    linewidth=1.2,
)

ax.axvline(
    TAU_CE,
    color="black",
    linestyle="--",
    linewidth=1.2,
)

ax.set_xlabel("Bed shear stress (Pa)")
ax.set_ylabel("Near-bed mass concentration (kg/m3)")
ax.set_title("B. Erosion and deposition regime map")

np.savetxt(
    OUTPUT / "exchange_regime_map.csv",
    np.column_stack(
        [
            tt.ravel(),
            cc.ravel(),
            ee.ravel(),
            dd.ravel(),
            jj.ravel(),
        ]
    ),
    delimiter=",",
    header="tau_Pa,C_kg_m3,E_kg_m2_s,D_kg_m2_s,net_kg_m2_s",
    comments="",
)


# ============================================================
# Panel C: Noncohesive sediment reference concentration
# ============================================================

ax = axes[1, 0]

diameters = np.array(
    [
        0.0001,
        0.0002,
        0.0005,
        0.0010,
    ]
)

tau_sand = np.linspace(0.0, 3.0, 501)

reference_rows = []

for d in diameters:
    # Prescribed reference elevation.
    a = 0.02

    d_star = dimensionless_particle_diameter(
        d,
        RHO_P,
        RHO,
        NU,
        G,
    )

    theta_cr = critical_shields_parameter(d_star)

    theta = shields_parameter(
        tau_sand,
        d,
        RHO_P,
        RHO,
        G,
    )

    ws_sand = ferguson_church_settling_velocity(
        d,
        RHO_P,
        RHO,
        NU,
    )

    ca = reference_concentration(
        theta,
        theta_cr,
        d,
        a,
        d_star,
    )

    # Illustrative dilute-model screening threshold.
    valid = ca <= 0.01

    ca_plot = np.where(
        valid,
        ca,
        np.nan,
    )

    ax.plot(
        tau_sand,
        ca_plot * RHO_P,
        linewidth=2.3,
        label=f"d = {d * 1000:.1f} mm",
    )

    entrainment = ws_sand * RHO_P * ca

    reference_rows.append(
        np.column_stack(
            [
                np.full_like(tau_sand, d),
                tau_sand,
                theta,
                np.full_like(tau_sand, theta_cr),
                ca,
                ca * RHO_P,
                np.full_like(tau_sand, ws_sand),
                entrainment,
                valid.astype(int),
            ]
        )
    )

ax.set_xlabel("Grain-related bed shear stress (Pa)")
ax.set_ylabel("Reference mass concentration (kg/m3)")
ax.set_title("C. Noncohesive sediment entrainment")
ax.legend()

np.savetxt(
    OUTPUT / "noncohesive_reference_concentration.csv",
    np.vstack(reference_rows),
    delimiter=",",
    header=(
        "diameter_m,tau_Pa,shields,critical_shields,"
        "Ca_volume_fraction,Ca_kg_m3,ws_m_s,"
        "entrainment_kg_m2_s,dilute_screen"
    ),
    comments="",
)


# ============================================================
# Panel D: Analytical transient concentration
# ============================================================

ax = axes[1, 1]

time = np.linspace(0.0, 14400.0, 1001)

e_constant = 0.0002
kd_constant = 0.001

c_eq = e_constant / kd_constant

initial_values = [0.0, 0.2, 0.5, 1.0]

transient_columns = [time]

for c0 in initial_values:
    concentration = analytical_concentration(
        time,
        c0,
        e_constant,
        kd_constant,
        H,
    )

    ax.plot(
        time / 3600,
        concentration,
        linewidth=2.3,
        label=f"Initial C = {c0:.1f} kg/m3",
    )

    transient_columns.append(concentration)

ax.axhline(
    c_eq,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label=f"Equilibrium = {c_eq:.2f} kg/m3",
)

ax.axvline(
    H / kd_constant / 3600,
    color="grey",
    linestyle=":",
    label="Characteristic response time",
)

ax.set_xlabel("Time (hours)")
ax.set_ylabel("Mean mass concentration (kg/m3)")
ax.set_title("D. Analytical transient sediment response")
ax.legend()

np.savetxt(
    OUTPUT / "transient_concentration.csv",
    np.column_stack(transient_columns),
    delimiter=",",
    header="time_s," + ",".join(f"C_initial_{c0}" for c0 in initial_values),
    comments="",
)


# ============================================================
# Panel E: Finite-bed conservative simulation
# ============================================================

ax = axes[2, 0]

result = conservative_solver(
    duration=14400.0,
    n_steps=1440,
    depth=H,
    initial_concentration=0.1,
    initial_bed_mass=0.5,
    erosion=0.0005,
    kd=0.0005,
)

simulation_time = result["time"] / 3600

ax.plot(
    simulation_time,
    result["suspended_mass"],
    color=DEPOSITION_COLOR,
    linewidth=2.5,
    label="Suspended sediment",
)

ax.plot(
    simulation_time,
    result["bed_mass"],
    color=BED_COLOR,
    linewidth=2.5,
    label="Available bed sediment",
)

ax.plot(
    simulation_time,
    result["total_mass"],
    color="black",
    linestyle="--",
    linewidth=2.0,
    label="Total sediment inventory",
)

ax.fill_between(
    simulation_time,
    0,
    result["suspended_mass"],
    color=DEPOSITION_COLOR,
    alpha=0.08,
)

ax.set_xlabel("Time (hours)")
ax.set_ylabel("Sediment inventory (kg/m2)")
ax.set_title("E. Conservative finite-bed sediment exchange")
ax.legend()

np.savetxt(
    OUTPUT / "sediment_mass_balance.csv",
    np.column_stack(
        [
            result["time"],
            result["concentration"],
            result["suspended_mass"],
            result["bed_mass"],
            result["total_mass"],
            result["mass_residual"],
        ]
    ),
    delimiter=",",
    header=("time_s,C_kg_m3,suspended_kg_m2,bed_kg_m2,total_kg_m2,residual_kg_m2"),
    comments="",
)

np.savetxt(
    OUTPUT / "actual_exchange_fluxes.csv",
    np.column_stack(
        [
            result["time"][:-1],
            result["erosion_flux"],
            result["deposition_flux"],
        ]
    ),
    delimiter=",",
    header="step_start_s,E_kg_m2_s,D_kg_m2_s",
    comments="",
)


# ============================================================
# Panel F: Numerical convergence
# ============================================================

ax = axes[2, 1]

duration = 3600.0
c0 = 0.8

steps = np.array([10, 20, 40, 80, 160, 320, 640, 1280])

dt_values = duration / steps

exact_final = analytical_concentration(
    duration,
    c0,
    e_constant,
    kd_constant,
    H,
)

errors = []

for n in steps:
    numerical = conservative_solver(
        duration=duration,
        n_steps=int(n),
        depth=H,
        initial_concentration=c0,
        initial_bed_mass=100.0,
        erosion=e_constant,
        kd=kd_constant,
    )

    error = abs(numerical["concentration"][-1] - exact_final)

    errors.append(error)

errors = np.asarray(errors)

orders = np.log(errors[:-1] / errors[1:]) / np.log(2.0)

first_order = errors[0] * dt_values / dt_values[0]

ax.loglog(
    dt_values,
    errors,
    "o-",
    color=NET_COLOR,
    linewidth=2.5,
    markersize=6,
    label="Explicit Euler error",
)

ax.loglog(
    dt_values,
    first_order,
    "k--",
    linewidth=1.5,
    label="First-order reference",
)

ax.set_xlabel("Time-step size (s)")
ax.set_ylabel("Absolute concentration error (kg/m3)")
ax.set_title("F. Numerical time-step convergence")
ax.legend()

np.savetxt(
    OUTPUT / "time_step_convergence.csv",
    np.column_stack(
        [
            steps,
            dt_values,
            errors,
            first_order,
            np.concatenate(([np.nan], orders)),
        ]
    ),
    delimiter=",",
    header="steps,dt_s,error_kg_m3,first_order,observed_order",
    comments="",
)


# ============================================================
# 4. Final dashboard formatting
# ============================================================

for ax in axes.flat:
    ax.grid(
        True,
        alpha=0.15,
        linestyle="--",
    )

fig.suptitle(
    "Fluidmec | Sediment Erosion and Deposition",
    fontsize=23,
    fontweight="bold",
)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        OUTPUT / f"sediment_exchange_dashboard.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)


# ============================================================
# 5. Engineering verification
# ============================================================

print("\n" + "=" * 65)
print("FLUIDMEC - LESSON 42 ENGINEERING VERIFICATION")
print("=" * 65)

# Cohesive erosion benchmark.

e_benchmark = erosion_reference(
    0.60,
    0.30,
    0.001,
)

assert np.isclose(
    e_benchmark,
    0.001,
)

print(f"Erosion benchmark: {e_benchmark:.8f} kg/m2/s")
print("PASS: Partheniades erosion")


# Cohesive deposition benchmark.

d_benchmark = deposition_reference(
    0.10,
    0.20,
    0.002,
    0.50,
)

assert np.isclose(
    d_benchmark,
    0.0005,
)

print(f"Deposition benchmark: {d_benchmark:.8f} kg/m2/s")
print("PASS: Krone deposition")


# Threshold conditions.

assert (
    erosion_reference(
        TAU_CE,
        TAU_CE,
        M,
    )
    == 0
)

assert (
    deposition_reference(
        TAU_CD,
        TAU_CD,
        WS,
        CB,
    )
    == 0
)

print("PASS: Critical stress boundary conditions")


# Analytical equilibrium.

assert np.isclose(
    analytical_concentration(
        3600,
        c_eq,
        e_constant,
        kd_constant,
        H,
    ),
    c_eq,
)

print(f"Equilibrium concentration: {c_eq:.6f} kg/m3")
print("PASS: Analytical equilibrium")


# Pure erosion limiting case.

assert np.isclose(
    analytical_concentration(
        1000,
        0.1,
        0.0002,
        0,
        2.0,
    ),
    0.2,
)

print("PASS: Pure erosion limiting case")


# Pure deposition limiting case.

assert np.isclose(
    analytical_concentration(
        2000,
        1.0,
        0,
        0.001,
        2.0,
    ),
    np.exp(-1),
)

print("PASS: Pure deposition limiting case")


# Conservation verification.

max_residual = np.max(np.abs(result["mass_residual"]))

assert max_residual < 1e-10

assert np.all(result["suspended_mass"] >= 0)

assert np.all(result["bed_mass"] >= 0)

print(f"Maximum mass residual: {max_residual:.6e} kg/m2")
print("PASS: Sediment mass conservation")
print("PASS: Nonnegative sediment inventories")


# Numerical convergence verification.

assert np.all(np.diff(errors) < 0)

assert 0.95 < orders[-1] < 1.05

print(f"Final observed convergence order: {orders[-1]:.6f}")
print("PASS: First-order numerical convergence")

print("=" * 65)
print("ALL REFERENCE ENGINEERING BENCHMARKS PASSED")
print("Output directory:", OUTPUT.resolve())
print("=" * 65)
