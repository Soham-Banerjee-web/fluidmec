"""Scientific verification for Fluidmec v0.5.0."""

import importlib
import json
from pathlib import Path

import numpy as np

from fluidmec.buoyancy import forced_plumes as fp
from fluidmec.buoyancy import gravity_currents as gc
from fluidmec.buoyancy import jets
from fluidmec.buoyancy import numerics as num
from fluidmec.buoyancy import plumes as p


def main():
    output = Path("outputs/lesson56")
    output.mkdir(parents=True, exist_ok=True)

    checks = []

    def verify(name, actual, expected, rtol=1e-8, atol=1e-12):
        actual = np.asarray(actual)
        expected = np.asarray(expected)

        passed = bool(np.allclose(actual, expected, rtol=rtol, atol=atol))

        error = float(np.max(np.abs(actual - expected)))

        checks.append(
            {
                "benchmark": name,
                "passed": passed,
                "maximum_absolute_error": error,
            }
        )

        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    # Gravity currents
    verify(
        "Reduced gravity",
        gc.gravity_current_reduced_gravity(1025, 1000),
        0.24525,
    )

    verify(
        "Gravity current velocity scale",
        gc.gravity_current_velocity_scale(0.25, 4),
        1,
    )

    verify(
        "Benjamin half-depth Froude number",
        gc.benjamin_froude_number(0.5, 1),
        np.sqrt(0.5),
    )

    verify(
        "Benjamin front velocity",
        gc.benjamin_front_velocity(1, 0.5, 1),
        0.5,
    )

    verify(
        "Lock exchange velocity",
        gc.lock_exchange_front_velocity(0.25, 4),
        0.5,
    )

    verify(
        "Constant-volume inertial spreading",
        num.gravity_current_inertial_position(2 / 3, 1, 1),
        1,
    )

    u = np.linspace(0.1, 2, 100)

    fr = gc.densimetric_froude_number(u, 0.2, 0.5)

    ri = gc.gravity_current_bulk_richardson_number(0.2, 0.5, u)

    verify("Richardson-Froude identity", ri * fr**2, 1)

    # Turbulent jets
    verify(
        "Circular nozzle area",
        jets.jet_nozzle_area(2),
        np.pi,
    )

    verify(
        "Jet volume flux",
        jets.jet_volume_flux(2, 3),
        3 * np.pi,
    )

    verify(
        "Jet momentum flux",
        jets.jet_momentum_flux(2, 3),
        9 * np.pi,
    )

    r = np.linspace(0, 8, 20001)
    velocity = jets.jet_gaussian_velocity(r, 2, 1)

    integrate = getattr(np, "trapezoid", None)

    if integrate is None:
        integrate = np.trapz

    verify(
        "Gaussian volume flux integration",
        integrate(2 * np.pi * r * velocity, r),
        2 * np.pi,
        rtol=1e-6,
    )

    verify(
        "Gaussian momentum flux integration",
        integrate(2 * np.pi * r * velocity**2, r),
        2 * np.pi,
        rtol=1e-6,
    )

    # Pure plume analytical solution
    alpha = 0.1
    f = 0.1
    z = np.linspace(1, 10, 1001)

    cm = (9 * alpha * np.sqrt(np.pi) / 10) ** (2 / 3)
    cq = (6 * alpha * np.sqrt(np.pi) / 5) * np.sqrt(cm)

    exact_m = cm * f ** (2 / 3) * z ** (4 / 3)
    exact_q = cq * f ** (1 / 3) * z ** (5 / 3)

    verify(
        "Pure plume radius",
        p.pure_plume_radius(z, alpha),
        6 * alpha * z / 5,
    )

    verify(
        "Pure plume momentum",
        p.pure_plume_momentum_flux(z, f, alpha),
        exact_m,
    )

    verify(
        "Pure plume volume flux",
        p.pure_plume_volume_flux(z, f, alpha),
        exact_q,
    )

    verify(
        "Pure plume velocity",
        p.pure_plume_velocity(z, f, alpha),
        exact_m / exact_q,
    )

    verify(
        "Pure plume buoyancy",
        p.pure_plume_buoyancy(z, f, alpha),
        f / exact_q,
    )

    verify(
        "Plume volume flux governing equation",
        p.plume_volume_flux_gradient(exact_m, alpha),
        5 * exact_q / (3 * z),
    )

    verify(
        "Plume momentum governing equation",
        p.plume_momentum_flux_gradient(exact_q, exact_m, f),
        4 * exact_m / (3 * z),
    )

    verify(
        "Pure plume source parameter",
        fp.plume_source_parameter(exact_q, exact_m, f, alpha),
        1,
    )

    # Forced plumes
    verify(
        "Thermal buoyancy",
        fp.plume_thermal_buoyancy(10),
        0.01962,
    )

    verify(
        "Thermal buoyancy flux",
        fp.plume_thermal_buoyancy_flux(4186000),
        0.001962,
    )

    verify(
        "Plume stratification length",
        fp.plume_stratification_length(8, 2),
        1,
    )

    # Numerical plume verification
    result = num.solve_integral_plume(z, exact_q[0], exact_m[0], f, alpha)

    verify(
        "Numerical plume volume flux",
        result["volume_flux"],
        exact_q,
        rtol=1e-7,
    )

    verify(
        "Numerical plume momentum flux",
        result["momentum_flux"],
        exact_m,
        rtol=1e-7,
    )

    verify(
        "Unstratified plume buoyancy conservation",
        result["buoyancy_flux"],
        f,
    )

    # RK4 convergence
    rk_errors = []
    rk_rows = []

    for n in [10, 20, 40, 80, 160]:
        y = 1.0

        for i in range(n):
            y = num.buoyancy_rk4_step(
                lambda t, state: state,
                i / n,
                y,
                1 / n,
            )

        error = abs(y - np.e)
        rk_errors.append(error)
        rk_rows.append([n, 1 / n, error])

    rk_order = float(np.log2(rk_errors[-2] / rk_errors[-1]))

    verify(
        "RK4 fourth-order convergence",
        rk_order,
        4,
        rtol=0.05,
    )

    np.savetxt(
        output / "rk4_convergence.csv",
        rk_rows,
        delimiter=",",
        header="steps,step_size,absolute_error",
        comments="",
    )

    # Conservative scalar transport
    transport_rows = []
    transport_errors = []

    for n in [50, 100, 200, 400, 800]:
        dx = 1 / n
        dt = 0.5 * dx
        steps = n

        x = (np.arange(n) + 0.5) * dx
        initial = np.sin(2 * np.pi * x)

        result = num.solve_buoyancy_advection_diffusion(initial, 1, 0, dx, dt, steps)

        exact = np.sin(2 * np.pi * (x - steps * dt))

        error = float(np.mean(np.abs(result["buoyancy"][-1] - exact)))

        residual = float(np.max(np.abs(result["conservation_residual"])))

        transport_errors.append(error)
        transport_rows.append([n, dx, dt, error, residual])

        verify(
            f"Transport conservation N={n}",
            residual,
            0,
        )

    transport_order = float(np.log2(transport_errors[-2] / transport_errors[-1]))

    verify(
        "Upwind first-order convergence",
        transport_order,
        1,
        rtol=0.05,
    )

    np.savetxt(
        output / "transport_convergence.csv",
        transport_rows,
        delimiter=",",
        header="cells,dx_m,dt_s,mean_absolute_error,max_residual",
        comments="",
    )

    # Exact periodic translation at CFL = 1
    initial = np.arange(20, dtype=float)

    for velocity in [-1, 1]:
        result = num.solve_buoyancy_advection_diffusion(initial, velocity, 0, 1, 1, 5)

        verify(
            f"Exact CFL=1 translation u={velocity}",
            result["buoyancy"][-1],
            np.roll(initial, 5 * velocity),
        )

    # Diffusion discrete Fourier-mode verification
    n = 100
    dx = 1 / n
    diffusivity = 0.01
    dt = 0.001
    steps = 100

    x = np.arange(n) * dx
    initial = np.sin(2 * np.pi * x)

    diffusion_number = diffusivity * dt / dx**2

    amplification = 1 - 4 * diffusion_number * np.sin(np.pi / n) ** 2

    result = num.solve_buoyancy_advection_diffusion(
        initial, 0, diffusivity, dx, dt, steps
    )

    verify(
        "Diffusion Fourier-mode amplification",
        result["buoyancy"][-1],
        initial * amplification**steps,
    )

    # Public API inventory
    expected = {
        "core": 82,
        "waves": 91,
        "hydrodynamics": 85,
        "sediment": 94,
        "buoyancy": 108,
        "visualization": 50,
    }

    inventory = {}

    for package, count in expected.items():
        module = importlib.import_module(f"fluidmec.{package}")

        names = module.__all__

        assert len(names) == len(set(names))
        assert all(hasattr(module, name) for name in names)

        inventory[package] = len(names)

        verify(
            f"{package} API inventory",
            len(names),
            count,
        )

    total = sum(inventory.values())

    verify("Total public API inventory", total, 510)

    # Preserve original public API
    import fluidmec.buoyancy as b
    from fluidmec.buoyancy import fundamentals

    verify(
        "Original Froude API preserved",
        int(b.densimetric_froude_number is fundamentals.densimetric_froude_number),
        1,
    )

    verify(
        "Gravity current Froude API exported",
        int(
            b.gravity_current_densimetric_froude_number is gc.densimetric_froude_number
        ),
        1,
    )

    passed = all(check["passed"] for check in checks)

    report = {
        "target_release": "0.5.0",
        "public_api_count": total,
        "inventory": inventory,
        "benchmarks": checks,
        "passed": sum(c["passed"] for c in checks),
        "total_benchmarks": len(checks),
        "rk4_convergence_order": rk_order,
        "upwind_convergence_order": transport_order,
        "verification_passed": passed,
    }

    (output / "scientific_verification.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("FLUIDMEC v0.5.0 SCIENTIFIC VERIFICATION")
    print("=" * 60)
    print(f"Benchmarks: {report['passed']}/{len(checks)}")
    print(f"Public APIs: {total}")
    print(f"RK4 convergence order: {rk_order:.8f}")
    print(f"Upwind convergence order: {transport_order:.8f}")
    print(f"Output directory: {output.resolve()}")

    if not passed:
        raise SystemExit("Scientific verification failed.")

    print("ALL SCIENTIFIC BENCHMARKS PASSED")


if __name__ == "__main__":
    main()
