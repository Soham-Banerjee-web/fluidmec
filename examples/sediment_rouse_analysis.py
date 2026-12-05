"""Scientific analysis of analytical Rouse sediment profiles."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.sediment import (
    ferguson_church_settling_velocity,
    multiclass_rouse_concentration,
    rouse_concentration,
    rouse_concentration_gradient,
    rouse_concentration_ratio,
    rouse_elevation_grid,
    rouse_number,
    rouse_sediment_inventory,
    rouse_suspended_discharge,
    sediment_diffusive_flux,
    sediment_settling_flux,
    turbulent_sediment_diffusivity,
)

h = 5.0
a = 0.25
ca = 0.001
rho_p = 2650.0
rho = 1000.0
nu = 1e-6
u_star = 0.05
ws = 0.02

z = rouse_elevation_grid(h, a, 1001, "geometric")

fig, axes = plt.subplots(
    3,
    2,
    figsize=(17, 17),
    constrained_layout=True,
)

# Panel A: Rouse concentration profiles

ax = axes[0, 0]

p_values = [0, 0.3, 0.8, 1.5, 2.5, 5]

for p in p_values:
    ratio = rouse_concentration_ratio(z, h, a, p)

    ax.plot(
        ratio,
        z / h,
        linewidth=2.2,
        label=f"P = {p}",
    )

ax.set_xlabel("Normalised concentration C/Ca")
ax.set_ylabel("Relative elevation z/h")
ax.set_title("A. Analytical Rouse concentration profiles")
ax.legend()


# Panel B: Concentration field

ax = axes[0, 1]

p_grid = np.linspace(0.05, 5, 250)
z_grid = np.linspace(a, h, 250)

pp, zz = np.meshgrid(p_grid, z_grid)

ratio_grid = rouse_concentration_ratio(zz, h, a, pp)

mesh = ax.pcolormesh(
    pp,
    zz / h,
    ratio_grid,
    cmap="viridis",
    shading="auto",
)

fig.colorbar(
    mesh,
    ax=ax,
    label="Normalised concentration C/Ca",
)

ax.set_xlabel("Rouse number")
ax.set_ylabel("Relative elevation z/h")
ax.set_title("B. Settling-to-mixing sensitivity")


# Panel C: Multiple sediment size classes

ax = axes[1, 0]

diameters = np.array(
    [
        0.000063,
        0.000125,
        0.000250,
    ]
)

settling_velocities = ferguson_church_settling_velocity(diameters, rho_p, rho, nu)

class_p = rouse_number(settling_velocities, u_star)

class_ca = np.array(
    [
        0.0004,
        0.00035,
        0.00025,
    ]
)

class_profiles = []

for diameter, p, concentration in zip(diameters, class_p, class_ca):
    cv = rouse_concentration(z, h, a, concentration, p)

    class_profiles.append(cv)

    ax.plot(
        cv * rho_p,
        z / h,
        linewidth=2.2,
        label=f"d = {diameter * 1e6:.0f} um, P = {p:.2f}",
    )

total = multiclass_rouse_concentration(z, h, a, class_ca, class_p)

ax.plot(
    total * rho_p,
    z / h,
    "k--",
    linewidth=2.5,
    label="Combined concentration",
)

ax.set_xlabel("Mass concentration (kg/m3)")
ax.set_ylabel("Relative elevation z/h")
ax.set_title("C. Multiple sediment size classes")
ax.legend()


# Panel D: Inventory and transport sensitivity

ax = axes[1, 1]

p_sweep = np.linspace(0, 5, 150)

inventory = np.array(
    [rouse_sediment_inventory(h, a, ca, p, 2001, "geometric") for p in p_sweep]
)

ax.plot(
    p_sweep,
    inventory * rho_p,
    color="tab:blue",
    linewidth=2.5,
    label="Mass inventory",
)

ax.set_xlabel("Rouse number")
ax.set_ylabel(
    "Mass inventory (kg/m2)",
    color="tab:blue",
)

ax2 = ax.twinx()

ax2.plot(
    p_sweep,
    inventory * rho_p * 1.2,
    color="tab:orange",
    linestyle="--",
    linewidth=2,
    label="Mass transport",
)

ax2.set_ylabel(
    "Mass transport per width (kg/m/s)",
    color="tab:orange",
)

ax.set_title("D. Inventory and uniform-flow transport")


# Panel E: Vertical equilibrium flux

ax = axes[2, 0]

zi = z[:-1]

p = rouse_number(ws, u_star)

cv = rouse_concentration(zi, h, a, ca, p)

gradient = rouse_concentration_gradient(zi, h, a, ca, p)

epsilon = turbulent_sediment_diffusivity(zi, h, u_star)

settling = sediment_settling_flux(cv, ws)

diffusion = sediment_diffusive_flux(gradient, epsilon)

net = settling + diffusion

ax.plot(
    settling * 1e6,
    zi / h,
    linewidth=2.2,
    label="Settling",
)

ax.plot(
    diffusion * 1e6,
    zi / h,
    linewidth=2.2,
    label="Diffusion",
)

ax.plot(
    net * 1e6,
    zi / h,
    "k--",
    linewidth=2,
    label="Net flux",
)

ax.set_xlabel("Vertical solid-volume flux (um/s)")
ax.set_ylabel("Relative elevation z/h")
ax.set_title("E. Equilibrium vertical flux verification")
ax.legend()


# Panel F: Grid convergence

ax = axes[2, 1]

intervals = np.array([25, 50, 100, 200, 400, 800, 1600])

exact = ca * a / (h - a) * (h * np.log(h / a) - (h - a))

convergence = {}

for spacing in ["linear", "geometric"]:
    errors = []

    for n in intervals:
        numerical = rouse_sediment_inventory(h, a, ca, 1, n + 1, spacing)

        errors.append(abs(numerical - exact) / exact)

    errors = np.asarray(errors)

    convergence[spacing] = errors

    ax.loglog(
        intervals,
        errors,
        "o-",
        linewidth=2.2,
        label=f"{spacing.title()} grid",
    )

reference = convergence["linear"][0] * (intervals[0] / intervals) ** 2

ax.loglog(
    intervals,
    reference,
    "k--",
    label="Second-order reference",
)

ax.set_xlabel("Number of integration intervals")
ax.set_ylabel("Relative inventory error")
ax.set_title("F. Numerical grid convergence")
ax.legend()


for ax in axes.flat:
    ax.grid(True, alpha=0.15)

fig.suptitle(
    "Fluidmec | Rouse Suspended Sediment Profiles",
    fontsize=22,
    fontweight="bold",
)

output = Path("outputs/lesson41")
output.mkdir(parents=True, exist_ok=True)

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"rouse_dashboard.{extension}",
        dpi=300,
    )

plt.close(fig)


# Export individual Rouse profiles.

np.savetxt(
    output / "rouse_profiles.csv",
    np.column_stack(
        [
            z,
            *[rouse_concentration(z, h, a, ca, p) for p in p_values],
        ]
    ),
    delimiter=",",
    header="elevation_m," + ",".join(f"concentration_P_{p}" for p in p_values),
    comments="",
)


# Export multiple sediment class results.

np.savetxt(
    output / "multiclass_profiles.csv",
    np.column_stack(
        [
            z,
            *class_profiles,
            total,
        ]
    ),
    delimiter=",",
    header="elevation_m,C_63um,C_125um,C_250um,C_total",
    comments="",
)

np.savetxt(
    output / "sediment_class_properties.csv",
    np.column_stack(
        [
            diameters,
            settling_velocities,
            class_p,
            class_ca,
        ]
    ),
    delimiter=",",
    header="diameter_m,settling_velocity_m_s,rouse,Ca",
    comments="",
)


# Export convergence and equilibrium verification.

np.savetxt(
    output / "integration_convergence.csv",
    np.column_stack(
        [
            intervals,
            convergence["linear"],
            convergence["geometric"],
            reference,
        ]
    ),
    delimiter=",",
    header="intervals,linear_error,geometric_error,order2",
    comments="",
)

np.savetxt(
    output / "vertical_flux_balance.csv",
    np.column_stack(
        [
            zi,
            settling,
            diffusion,
            net,
        ]
    ),
    delimiter=",",
    header="elevation_m,settling_m_s,diffusion_m_s,net_m_s",
    comments="",
)

qs = rouse_suspended_discharge(z, 1.2, h, a, ca, 1)

print("Reference suspended discharge:", qs, "m2/s")
print("Maximum vertical flux residual:", np.max(abs(net)))
print("PASS: Rouse dashboard generated")
print("Results saved:", output.resolve())
