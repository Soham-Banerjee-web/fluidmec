import matplotlib.pyplot as plt
import numpy as np

from fluidmec.core import (
    circular_area,
    colebrook_friction_factor,
    darcy_head_loss,
    haaland_friction_factor,
    laminar_friction_factor,
    minor_head_loss,
    pump_power,
    reynolds_number,
    swamee_jain_friction_factor,
    volumetric_flow_rate,
)

rho = 1000
nu = 1e-6
D = 0.2
L = 100
roughness = 0.001
K = 5
eta = 0.8

fig, axes = plt.subplots(2, 3, figsize=(20, 11))


# 1. Moody diagram

ax = axes[0, 0]

re_laminar = np.logspace(2, np.log10(2299), 200)

re_turbulent = np.logspace(np.log10(4000), 8, 500)

ax.loglog(
    re_laminar,
    laminar_friction_factor(re_laminar),
    color="black",
    linewidth=2.5,
    label="Laminar: 64/Re",
)

roughness_values = [
    0,
    0.00001,
    0.0001,
    0.001,
    0.005,
    0.01,
    0.02,
    0.05,
]

for r in roughness_values:
    f = colebrook_friction_factor(re_turbulent, r)

    ax.loglog(
        re_turbulent,
        f,
        linewidth=1.7,
        label=f"e/D = {r:g}",
    )

ax.axvspan(
    2300,
    4000,
    color="orange",
    alpha=0.15,
    label="Transition",
)

ax.set_title("Moody Diagram")
ax.set_xlabel("Reynolds number")
ax.set_ylabel("Darcy friction factor")
ax.set_ylim(0.005, 0.1)
ax.legend(fontsize=7, ncol=2)


# 2. Correlation comparison

ax = axes[0, 1]

re = np.logspace(4, 7, 300)

f_colebrook = colebrook_friction_factor(re, roughness)

f_haaland = haaland_friction_factor(re, roughness)

f_swamee = swamee_jain_friction_factor(re, roughness)

ax.semilogx(
    re,
    f_colebrook,
    linewidth=2.5,
    label="Colebrook",
)

ax.semilogx(
    re,
    f_haaland,
    linestyle="--",
    label="Haaland",
)

ax.semilogx(
    re,
    f_swamee,
    linestyle=":",
    linewidth=2,
    label="Swamee-Jain",
)

ax.set_title("Friction Factor Correlations")
ax.set_xlabel("Reynolds number")
ax.set_ylabel("Darcy friction factor")
ax.legend()


# 3. Approximation error

ax = axes[0, 2]

error_haaland = 100 * (f_haaland / f_colebrook - 1)

error_swamee = 100 * (f_swamee / f_colebrook - 1)

ax.semilogx(
    re,
    error_haaland,
    linewidth=2,
    label="Haaland",
)

ax.semilogx(
    re,
    error_swamee,
    linewidth=2,
    label="Swamee-Jain",
)

ax.axhline(0, color="black", linestyle="--")

ax.set_title("Deviation from Colebrook")
ax.set_xlabel("Reynolds number")
ax.set_ylabel("Relative difference (%)")
ax.legend()


# 4. Major and minor losses

ax = axes[1, 0]

velocity = np.linspace(0.1, 5, 300)

Re = reynolds_number(velocity, D, nu)

f = colebrook_friction_factor(Re, roughness)

hf = darcy_head_loss(f, L, D, velocity)

hm = minor_head_loss(K, velocity)

hL = hf + hm

ax.plot(
    velocity,
    hf,
    linewidth=2,
    label="Major losses",
)

ax.plot(
    velocity,
    hm,
    linewidth=2,
    label="Minor losses",
)

ax.plot(
    velocity,
    hL,
    linewidth=2.5,
    linestyle="--",
    label="Total losses",
)

ax.set_title("Head Loss vs Flow Velocity")
ax.set_xlabel("Velocity (m/s)")
ax.set_ylabel("Head loss (m)")
ax.legend()


# 5. Pump system curve

ax = axes[1, 1]

Q = volumetric_flow_rate(velocity, circular_area(D))

static_head = 10

system_head = static_head + hL

ax.plot(
    Q * 1000,
    system_head,
    linewidth=2.5,
    label="Required system head",
)

ax.axhline(
    static_head,
    linestyle="--",
    label="Static head",
)

ax.fill_between(
    Q * 1000,
    static_head,
    system_head,
    alpha=0.2,
    label="Dynamic losses",
)

ax.set_title("Pump System Curve")
ax.set_xlabel("Discharge (L/s)")
ax.set_ylabel("Required head (m)")
ax.legend()


# 6. Pump input power

ax = axes[1, 2]

for efficiency in [0.6, 0.7, 0.8, 0.9]:
    power = pump_power(
        Q,
        system_head,
        efficiency,
        rho,
    )

    ax.plot(
        Q * 1000,
        power / 1000,
        linewidth=2,
        label=f"Efficiency = {efficiency:.0%}",
    )

ax.set_title("Pump Input Power")
ax.set_xlabel("Discharge (L/s)")
ax.set_ylabel("Power (kW)")
ax.legend()

for ax in axes.flat:
    ax.grid(
        True,
        which="both",
        alpha=0.2,
    )

fig.suptitle(
    "FluidPy | Pipe Friction and Energy Loss Analysis",
    fontsize=20,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    "pipe_flow_analysis.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
