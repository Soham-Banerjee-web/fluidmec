
"""Lesson 30 engineering dashboard and convergence study."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.hydrodynamics import (
    gauss_legendre_weights,
    integrate_distributed_load,
    member_coordinates,
    member_unit_vector,
    simpson_weights,
    trapezoidal_weights,
    vector_morison_force_components,
    wave_current_member_force,
)
from fluidmec.waves import (
    particle_acceleration,
    particle_velocity,
    solve_wave_number,
)

DEPTH = 40.0
HEIGHT = 2.0
PERIOD = 8.0
CURRENT = 1.0
DIAMETER = 4.0
RHO = 1025.0

BLUE = "#176B9C"
GREEN = "#16836D"
ORANGE = "#D97732"
STEEL = "#71879A"

MEMBERS = {
    "Vertical": (
        [0, 0, -40],
        [0, 0, 0],
    ),
    "Horizontal": (
        [10, -15, -10],
        [10, 15, -10],
    ),
    "Diagonal": (
        [20, 0, -40],
        [50, 0, 0],
    ),
}

COLOURS = [BLUE, GREEN, ORANGE]


def member_force(start, end, time, **overrides):
    """Calculate integrated loading for the reference sea state."""
    parameters = {
        "wave_height": HEIGHT,
        "period": PERIOD,
        "depth": DEPTH,
        "time": time,
        "diameter": DIAMETER,
        "current_velocity": CURRENT,
        "density": RHO,
        "points": 33,
        "method": "gauss",
    }

    parameters.update(overrides)

    return wave_current_member_force(
        start,
        end,
        **parameters,
    )


def local_loading(coordinates, time, direction, k):
    """Evaluate local vector force densities."""
    coordinates = np.asarray(coordinates)

    x = coordinates[:, 0, None]
    z = coordinates[:, 2, None]
    time = np.atleast_1d(time)[None, :]

    u, w = particle_velocity(
        amplitude=HEIGHT / 2,
        x=x,
        z=z,
        time=time,
        wave_number=k,
        depth=DEPTH,
    )

    ax, az = particle_acceleration(
        amplitude=HEIGHT / 2,
        x=x,
        z=z,
        time=time,
        wave_number=k,
        depth=DEPTH,
    )

    velocity = np.stack(
        (
            u + CURRENT,
            np.zeros_like(u),
            w,
        ),
        axis=-1,
    )

    acceleration = np.stack(
        (
            ax,
            np.zeros_like(ax),
            az,
        ),
        axis=-1,
    )

    return vector_morison_force_components(
        velocity=velocity,
        acceleration=acceleration,
        direction=direction,
        diameter=DIAMETER,
        density=RHO,
    )


def plot_distributed_members(ax, k):
    """Plot actual member geometry and local load vectors."""
    all_coordinates = []
    all_forces = []

    for (name, (start, end)), colour in zip(
        MEMBERS.items(), COLOURS
    ):
        coordinates = member_coordinates(
            start,
            end,
            np.linspace(0, 1, 17),
        )

        direction = member_unit_vector(start, end)

        _, _, force = local_loading(
            coordinates,
            PERIOD / 8,
            direction,
            k,
        )

        ax.plot(
            coordinates[:, 0],
            coordinates[:, 1],
            coordinates[:, 2],
            color=colour,
            linewidth=5,
            label=name,
        )

        ax.scatter(
            *coordinates.T,
            color=STEEL,
            s=8,
        )

        all_coordinates.append(coordinates)
        all_forces.append(force[:, 0, :])

    coordinates = np.concatenate(all_coordinates)
    forces = np.concatenate(all_forces)

    scale = 8 / max(
        np.max(np.linalg.norm(forces, axis=-1)),
        1,
    )

    arrows = forces * scale

    ax.quiver(
        *coordinates.T,
        *arrows.T,
        color=ORANGE,
        arrow_length_ratio=0.22,
        normalize=False,
        linewidth=1.2,
    )

    xx, yy = np.meshgrid(
        [-5, 55],
        [-20, 20],
    )

    ax.plot_surface(
        xx,
        yy,
        np.zeros_like(xx),
        color="#70B8DB",
        alpha=0.12,
    )

    ax.set_title("01 | Distributed local loading")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_box_aspect((1.5, 1, 1))
    ax.view_init(elev=23, azim=-55)
    ax.legend(fontsize=8)


def convergence_study(output):
    """Compare quadrature rules against analytical integration."""
    exact = np.e - 1

    rules = {
        "Trapezoidal": trapezoidal_weights,
        "Simpson": simpson_weights,
        "Gauss-Legendre": gauss_legendre_weights,
    }

    results = {}

    with (output / "convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "method",
                "points",
                "integral",
                "absolute_error",
                "relative_error",
            ]
        )

        for name, rule in rules.items():
            counts = (
                [2, 3, 4, 6, 8, 16, 32]
                if name == "Gauss-Legendre"
                else [5, 9, 17, 33, 65, 129, 257]
            )

            errors = []

            for points in counts:
                nodes, weights = rule(
                    0, 1, points
                )

                value = integrate_distributed_load(
                    np.exp(nodes), weights
                )

                error = abs(value - exact)
                errors.append(error)

                writer.writerow(
                    [
                        name,
                        points,
                        value,
                        error,
                        error / exact,
                    ]
                )

            results[name] = (
                np.asarray(counts),
                np.asarray(errors),
            )

    return results


def engineering_convergence(output, time):
    """Compare integrated wave forces to a dense reference."""
    start, end = MEMBERS["Vertical"]

    _, _, reference = member_force(
        start,
        end,
        time,
        method="simpson",
        points=4097,
    )

    reference_norm = np.linalg.norm(reference)

    with (output / "engineering_convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "method",
                "points",
                "relative_l2_error",
                "maximum_absolute_error_N",
            ]
        )

        for method in [
            "trapezoidal",
            "simpson",
            "gauss",
        ]:
            for points in [5, 9, 17, 33, 65]:
                _, _, actual = member_force(
                    start,
                    end,
                    time,
                    method=method,
                    points=points,
                )

                error = actual - reference

                relative = (
                    np.linalg.norm(error)
                    / reference_norm
                )

                writer.writerow(
                    [
                        method,
                        points,
                        relative,
                        np.max(np.abs(error)),
                    ]
                )


def main():
    """Generate all Lesson 30 output files."""
    plt.switch_backend("Agg")

    output = Path("outputs/lesson30")
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "#F4F7FA",
        }
    )

    k = solve_wave_number(
        PERIOD, DEPTH
    )

    time = np.linspace(0, 3 * PERIOD, 601)

    histories = {
        name: member_force(start, end, time)
        for name, (start, end) in MEMBERS.items()
    }

    convergence = convergence_study(output)

    engineering_convergence(
        output,
        np.linspace(0, PERIOD, 101),
    )

    fig = plt.figure(
        figsize=(25, 19),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(3, 3)

    fig.suptitle(
        "FLUIDMEC | DISTRIBUTED HYDRODYNAMIC LOADING\n"
        "Integrated Morison Forces and Numerical Quadrature",
        fontsize=24,
        fontweight="bold",
    )

    # Panel 1: 3D member geometry.
    ax = fig.add_subplot(
        grid[0, 0],
        projection="3d",
    )

    plot_distributed_members(ax, k)

    # Panel 2: Depth-dependent force profiles.
    coordinates = member_coordinates(
        *MEMBERS["Vertical"],
        np.linspace(0, 1, 201),
    )

    drag, inertia, total = local_loading(
        coordinates,
        PERIOD / 8,
        [0, 0, 1],
        k,
    )

    ax = fig.add_subplot(grid[0, 1])

    for force, label, colour in [
        (drag, "Drag", BLUE),
        (inertia, "Inertia", ORANGE),
        (total, "Total", GREEN),
    ]:
        ax.plot(
            force[:, 0, 0] / 1000,
            coordinates[:, 2],
            color=colour,
            label=label,
        )

    ax.set_title("02 | Vertical member load profile")
    ax.set_xlabel("Horizontal force density (kN/m)")
    ax.set_ylabel("Elevation z (m)")
    ax.legend()

    # Panel 3: Depth-time force density.
    _, _, local = local_loading(
        coordinates,
        time,
        [0, 0, 1],
        k,
    )

    ax = fig.add_subplot(grid[0, 2])

    values = local[..., 0] / 1000
    limit = np.max(np.abs(values))

    contour = ax.contourf(
        time,
        coordinates[:, 2],
        values,
        levels=np.linspace(-limit, limit, 41),
        cmap="RdBu_r",
        extend="both",
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="Fx (kN/m)",
    )

    ax.set_title("03 | Depth-time force density")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Elevation z (m)")

    # Panels 4-6: Integrated force histories.
    for index, title in enumerate(
        ["Drag", "Inertia", "Total"]
    ):
        ax = fig.add_subplot(grid[1, index])

        for (name, forces), colour in zip(
            histories.items(), COLOURS
        ):
            ax.plot(
                time,
                forces[index][:, 0] / 1000,
                color=colour,
                label=name,
            )

        ax.set_title(
            f"0{index + 4} | Integrated {title.lower()}"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Horizontal force (kN)")
        ax.legend(fontsize=8)

    # Panel 7: Peak resultant forces.
    ax = fig.add_subplot(grid[2, 0])

    peaks = [
        np.max(
            np.linalg.norm(forces[2], axis=-1)
        ) / 1000
        for forces in histories.values()
    ]

    bars = ax.bar(
        list(histories),
        peaks,
        color=COLOURS,
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_title("07 | Peak integrated resultant")
    ax.set_ylabel("Force (kN)")

    # Panel 8: Analytical convergence.
    ax = fig.add_subplot(grid[2, 1])

    for (name, (counts, errors)), colour in zip(
        convergence.items(), COLOURS
    ):
        ax.loglog(
            counts,
            np.maximum(errors, np.finfo(float).eps),
            "o-",
            color=colour,
            label=name,
        )

    ax.set_title("08 | Analytical quadrature convergence")
    ax.set_xlabel("Evaluation points")
    ax.set_ylabel("Absolute integration error")
    ax.legend(fontsize=8)

    # Panel 9: Analytical engineering benchmarks.
    ax = fig.add_subplot(grid[2, 2])

    exact = np.array(
        [328000, 328000 / 3]
    ) / 1000

    numerical = []

    for exponent in [None, 1.0]:
        _, _, force = member_force(
            *MEMBERS["Vertical"],
            time=0,
            wave_height=0,
            current_velocity=2,
            current_exponent=exponent,
        )

        numerical.append(force[0] / 1000)

    positions = np.arange(2)

    ax.bar(
        positions - 0.18,
        exact,
        width=0.36,
        color=BLUE,
        label="Analytical",
    )

    ax.bar(
        positions + 0.18,
        numerical,
        width=0.36,
        color=GREEN,
        label="Fluidmec",
    )

    ax.set_xticks(
        positions,
        ["Uniform current", "Linear current"],
    )

    ax.set_title("09 | Independent engineering benchmarks")
    ax.set_ylabel("Integrated force (kN)")
    ax.legend()

    for extension in ["png", "pdf", "svg"]:
        filename = output / (
            f"distributed_loading_dashboard.{extension}"
        )

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

    plt.close(fig)

    # Standalone high-resolution 3D visualisation.
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection="3d")

    plot_distributed_members(ax, k)

    fig.savefig(
        output / "distributed_member_forces.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Export all integrated force histories.
    with (output / "force_histories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "member",
                "time_s",
                "drag_x_N",
                "drag_y_N",
                "drag_z_N",
                "inertia_x_N",
                "inertia_y_N",
                "inertia_z_N",
                "total_x_N",
                "total_y_N",
                "total_z_N",
            ]
        )

        for name, (drag, inertia, total) in histories.items():
            for i, t in enumerate(time):
                writer.writerow(
                    [
                        name,
                        t,
                        *drag[i],
                        *inertia[i],
                        *total[i],
                    ]
                )

    print("\nLESSON 30 ENGINEERING SUMMARY")
    print("=" * 55)
    print(f"Wave height: {HEIGHT:.2f} m")
    print(f"Wave period: {PERIOD:.2f} s")
    print(f"Water depth: {DEPTH:.2f} m")
    print(f"Wave number: {k:.8f} 1/m")
    print(f"Current velocity: {CURRENT:.2f} m/s")

    for name, peak in zip(histories, peaks):
        print(f"{name:20s}: {peak:10.3f} kN")

    print("\nANALYTICAL BENCHMARKS")

    for name, expected, actual in zip(
        ["Uniform", "Linear"],
        exact,
        numerical,
    ):
        print(
            f"{name:10s}: "
            f"exact={expected:.6f} kN, "
            f"computed={actual:.6f} kN"
        )

    print("=" * 55)
    print(f"All outputs saved in {output}")


if __name__ == "__main__":
    main()
