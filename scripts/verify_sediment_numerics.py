"""Numerical convergence and conservation verification."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec import sediment

OUTPUT = Path("outputs/lesson45")
OUTPUT.mkdir(parents=True, exist_ok=True)

LENGTH = 100.0
DURATION = 1000.0
POROSITY = 0.4
K = 0.012
AMPLITUDE = 0.2
TARGET_CFL = 0.5

SPEED = K / (1 - POROSITY)

resolutions = [25, 50, 100, 200, 400, 800]

rows = []
previous_error = None
last_result = None

for n in resolutions:
    dx = LENGTH / n

    x = (np.arange(n) + 0.5) * dx

    initial = AMPLITUDE * np.sin(2 * np.pi * x / LENGTH)

    dt_target = TARGET_CFL * dx / abs(SPEED)

    steps = int(np.ceil(DURATION / dt_target))

    result = sediment.solve_exner_1d(
        initial,
        dx,
        POROSITY,
        K,
        DURATION,
        steps,
    )

    exact = AMPLITUDE * np.sin(2 * np.pi * (x - SPEED * DURATION) / LENGTH)

    numerical = result["bed_elevation"][-1]

    error = float(np.mean(np.abs(numerical - exact)))

    assert np.isfinite(error)
    assert error > 0

    residual = float(np.max(np.abs(result["mass_residual"])))

    volume_change = (1 - POROSITY) * dx * np.sum(numerical - initial)

    order = np.nan if previous_error is None else np.log2(previous_error / error)

    assert result["cfl"] <= 1 + 1e-12
    assert residual < 1e-8
    assert abs(volume_change) < 1e-10

    if previous_error is not None:
        assert error < previous_error

    rows.append(
        [
            n,
            dx,
            steps,
            result["cfl"],
            error,
            order,
            residual,
        ]
    )

    print(
        f"N={n:4d} | "
        f"CFL={result['cfl']:.4f} | "
        f"Error={error:.6e} | "
        f"Order={order:.4f} | "
        f"Residual={residual:.3e}"
    )

    previous_error = error
    last_result = result

data = np.asarray(rows)

assert 0.85 <= data[-1, 5] <= 1.15, "Unexpected asymptotic convergence order."

np.savetxt(
    OUTPUT / "morphodynamic_convergence.csv",
    data,
    delimiter=",",
    header=("cells,dx_m,time_steps,cfl,mean_error_m,observed_order,max_mass_residual"),
    comments="",
)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 10),
    layout="constrained",
)

# Panel A: analytical and numerical bed profiles

axes[0, 0].plot(
    x,
    initial,
    linestyle="--",
    label="Initial bed",
)

axes[0, 0].plot(
    x,
    exact,
    label="Analytical solution",
    linewidth=2.5,
)

axes[0, 0].plot(
    x,
    numerical,
    linestyle=":",
    label="Numerical solution",
    linewidth=2,
)

axes[0, 0].set(
    xlabel="Distance (m)",
    ylabel="Bed elevation (m)",
    title="A. Analytical bedform propagation",
)

axes[0, 0].legend()

# Panel B: spatial convergence

axes[0, 1].loglog(
    data[:, 1],
    data[:, 4],
    "o-",
    label="Measured numerical error",
)

reference = data[-1, 4] * data[:, 1] / data[-1, 1]

axes[0, 1].loglog(
    data[:, 1],
    reference,
    "--",
    label="First-order reference",
)

axes[0, 1].set(
    xlabel="Grid spacing (m)",
    ylabel="Mean absolute error (m)",
    title="B. Spatial convergence",
)

axes[0, 1].legend()

# Panel C: observed convergence order

axes[1, 0].semilogx(
    data[1:, 0],
    data[1:, 5],
    "o-",
)

axes[1, 0].axhline(
    1,
    linestyle="--",
    color="black",
    label="First-order target",
)

axes[1, 0].set(
    xlabel="Number of cells",
    ylabel="Observed convergence order",
    title="C. Numerical convergence order",
)

axes[1, 0].legend()

# Panel D: conservation

axes[1, 1].plot(
    last_result["time"],
    last_result["mass_residual"],
)

axes[1, 1].axhline(
    0,
    linestyle="--",
    color="black",
)

axes[1, 1].set(
    xlabel="Time (s)",
    ylabel="Mass residual (kg/m)",
    title="D. Sediment conservation",
)

for ax in axes.ravel():
    ax.grid(alpha=0.2)

fig.suptitle(
    "Fluidmec v0.4.0 | Numerical Verification",
    fontsize=18,
    fontweight="bold",
)

for extension in ("png", "pdf", "svg"):
    fig.savefig(
        OUTPUT / f"numerical_verification.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)

print()
print("PASS: Analytical propagation")
print("PASS: CFL stability")
print("PASS: Grid refinement")
print("PASS: First-order convergence")
print("PASS: Sediment conservation")
print("Final convergence order:", data[-1, 5])
