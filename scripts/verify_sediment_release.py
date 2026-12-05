"""Independent analytical benchmarks for Fluidmec v0.4.0.

These benchmarks verify mathematical implementations.
They do not constitute experimental validation.
"""

import json
from pathlib import Path

import numpy as np

from fluidmec import sediment as s

RHO = 1000.0
RHO_P = 2650.0
NU = 1e-6
G = 9.81
R = (RHO_P - RHO) / RHO

RESULTS = []


def check(name, actual, expected, rtol=1e-9, atol=1e-12):
    """Compare a production result with an independent reference."""
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
        err_msg=name,
    )

    RESULTS.append(
        {
            "benchmark": name,
            "status": "PASS",
            "actual": actual.tolist(),
            "expected": expected.tolist(),
            "rtol": rtol,
            "atol": atol,
        }
    )

    print(f"PASS: {name}")


# 1. Particle geometry

d = 0.002

check(
    "Sphere volume",
    s.particle_volume(d),
    np.pi * d**3 / 6,
)

check(
    "Projected particle area",
    s.particle_projected_area(d),
    np.pi * d**2 / 4,
)

check(
    "Particle mass",
    s.particle_mass(d, RHO_P),
    RHO_P * np.pi * d**3 / 6,
)

check(
    "Submerged particle weight",
    s.submerged_particle_weight(d, RHO_P, RHO),
    (RHO_P - RHO) * G * np.pi * d**3 / 6,
)

check(
    "Neutral buoyancy",
    s.submerged_particle_weight(d, RHO, RHO),
    0,
)

check(
    "Buoyant particle weight",
    s.submerged_particle_weight(d, 900, RHO),
    (900 - RHO) * G * np.pi * d**3 / 6,
)


# 2. Settling velocities

d = 1e-5

check(
    "Stokes settling velocity",
    s.stokes_settling_velocity(d, RHO_P, RHO, NU),
    8.9925e-5,
)

d = 0.01

check(
    "Newton settling velocity",
    s.newton_settling_velocity(d, RHO_P, RHO),
    np.sqrt(4 * R * G * d / (3 * 0.44)),
)

d = 0.0005

check(
    "Ferguson-Church settling velocity",
    s.ferguson_church_settling_velocity(d, RHO_P, RHO, NU),
    R * G * d**2 / (18 * NU + np.sqrt(0.75 * R * G * d**3)),
)

check(
    "Settling time",
    s.settling_time(10, 0.02),
    500,
)


# 3. Particle drag

d = 0.001
velocity = 0.01

expected_drag = -3 * np.pi * RHO * NU * d * velocity

check(
    "Signed Stokes drag",
    s.particle_drag_force(velocity, d, RHO, NU, model="stokes"),
    expected_drag,
)

check(
    "Reverse Stokes drag",
    s.particle_drag_force(-velocity, d, RHO, NU, model="stokes"),
    -expected_drag,
)

check(
    "Zero-velocity drag",
    s.particle_drag_force(0, d, RHO, NU),
    0,
)

d = 0.0002

ws = s.iterative_settling_velocity(d, RHO_P, RHO, NU)

re = ws * d / NU

assert 0 < re < 1000

cd = 24 / re * (1 + 0.15 * re**0.687)

weight = (RHO_P - RHO) * G * np.pi * d**3 / 6

drag = 0.5 * RHO * cd * np.pi * d**2 / 4 * ws**2

check(
    "Independent terminal force balance",
    (weight - drag) / weight,
    0,
    atol=1e-8,
)


# 4. Dimensionless parameters

d = 0.0005

dstar = d * (R * G / NU**2) ** (1 / 3)

check(
    "Dimensionless particle diameter",
    s.dimensionless_particle_diameter(d, RHO_P, RHO, NU),
    dstar,
)

check(
    "Archimedes number",
    s.particle_archimedes_number(d, RHO_P, RHO, NU),
    dstar**3,
)

check(
    "Particle Reynolds number",
    s.particle_reynolds_number(0.02, d, NU),
    0.02 * d / NU,
)


# 5. Incipient sediment motion

tau = 0.4

theta = tau / ((RHO_P - RHO) * G * d)

check(
    "Shields parameter",
    s.shields_parameter(tau, d, RHO_P, RHO),
    theta,
)

critical = 0.30 / (1 + 1.2 * dstar) + 0.055 * (1 - np.exp(-0.020 * dstar))

check(
    "Critical Shields parameter",
    s.critical_shields_parameter(dstar),
    critical,
)

check(
    "Bed shear stress",
    s.bed_shear_stress(0.05, RHO),
    2.5,
)

check(
    "Shear velocity inversion",
    s.shear_velocity(2.5, RHO),
    0.05,
)


# 6. Bedload transport

theta = 0.1

mpm = 8 * (theta - 0.047) ** 1.5
wp = 3.97 * (theta - 0.0495) ** 1.5

check(
    "Meyer-Peter-Muller transport",
    s.meyer_peter_muller_transport(theta),
    mpm,
)

check(
    "Wong-Parker transport",
    s.wong_parker_transport(theta),
    wp,
)

check(
    "Subcritical bedload transport",
    s.meyer_peter_muller_transport(0.03),
    0,
)

qb = mpm * np.sqrt(R * G * d**3)

check(
    "Dimensional bedload rate",
    s.volumetric_bedload_rate(mpm, d, RHO_P, RHO),
    qb,
)

check(
    "Bedload mass discharge",
    s.total_bedload_mass_discharge(qb, 10, RHO_P),
    qb * 10 * RHO_P,
)

check(
    "Bulk sediment volume",
    s.bulk_sediment_volume(6, 0.4),
    10,
)


# 7. Suspended sediment

check(
    "Volumetric concentration",
    s.volumetric_sediment_concentration(2.65, RHO_P),
    0.001,
)

check(
    "Mass concentration",
    s.mass_sediment_concentration(0.001, RHO_P),
    2.65,
)

check(
    "Mixture density",
    s.sediment_mixture_density(0.001, RHO_P, RHO),
    1001.65,
)

check(
    "Rouse number",
    s.rouse_number(0.02, 0.05),
    1,
)

check(
    "Mid-depth turbulent diffusivity",
    s.turbulent_sediment_diffusivity(2.5, 5, 0.05),
    0.025,
)

check(
    "Downward settling flux",
    s.sediment_settling_flux(0.001, 0.02),
    -2e-5,
)

check(
    "Upward equilibrium diffusion",
    s.sediment_diffusive_flux(-0.0008, 0.025),
    2e-5,
)

z = np.linspace(0, 5, 501)

check(
    "Uniform suspended sediment discharge",
    s.suspended_sediment_discharge(z, 1.2, 0.001),
    0.006,
)

check(
    "Reverse suspended sediment discharge",
    s.suspended_sediment_discharge(z, -1.2, 0.001),
    -0.006,
)


# 8. Rouse concentration profiles

h = 5.0
a = 0.25
ca = 0.001

check(
    "Rouse reference concentration",
    s.rouse_concentration(a, h, a, ca, 1),
    ca,
)

check(
    "Rouse mid-depth concentration",
    s.rouse_concentration(2.5, h, a, ca, 1),
    ca / 19,
)

check(
    "Rouse surface concentration",
    s.rouse_concentration(h, h, a, ca, 1),
    0,
)

check(
    "Uniform zero-Rouse profile",
    s.rouse_concentration(np.linspace(a, h, 20), h, a, ca, 0),
    np.full(20, ca),
)

inventory = ca * a / (h - a) * (h * np.log(h / a) - (h - a))

check(
    "Analytical Rouse inventory",
    s.rouse_sediment_inventory(
        h,
        a,
        ca,
        1,
        n_points=10001,
        spacing="geometric",
    ),
    inventory,
    rtol=1e-6,
)


# 9. Morphodynamic propagation

length = 100.0
n = 400
dx = length / n
porosity = 0.4
k = 0.012
duration = 2000.0

x = (np.arange(n) + 0.5) * dx

initial = 0.2 * np.sin(2 * np.pi * x / length)

speed = k / (1 - porosity)

check(
    "Morphodynamic propagation speed",
    s.morphodynamic_wave_speed(k, porosity),
    speed,
)

result = s.solve_exner_1d(
    initial,
    dx,
    porosity,
    k,
    duration,
    400,
)

exact = 0.2 * np.sin(2 * np.pi * (x - speed * duration) / length)

error = np.mean(np.abs(result["bed_elevation"][-1] - exact))

assert error < 0.005, f"Excessive propagation error: {error}"

check(
    "Periodic solid sediment conservation",
    (1 - porosity) * dx * np.sum(result["bed_elevation"][-1] - initial),
    0,
    atol=1e-10,
)

check(
    "Morphodynamic mass residual",
    np.max(np.abs(result["mass_residual"])),
    0,
    atol=1e-8,
)

assert result["cfl"] <= 1 + 1e-12

print("PASS: Morphodynamic CFL condition")
print(f"Mean propagation error: {error:.8e} m")


# 10. Save reproducible benchmark results

output = Path("outputs/lesson45")
output.mkdir(parents=True, exist_ok=True)

report = {
    "target_release": "0.4.0",
    "analytical_comparisons_passed": len(RESULTS),
    "morphodynamic_mean_error_m": float(error),
    "morphodynamic_cfl": float(result["cfl"]),
    "benchmarks": RESULTS,
}

path = output / "scientific_benchmarks.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print()
print("=" * 65)
print("FLUIDMEC SEDIMENT RELEASE VERIFICATION")
print("=" * 65)
print("Analytical comparisons passed:", len(RESULTS))
print("All implemented benchmark assertions passed.")
print("Report:", path.resolve())
