"""Lesson 31 offshore force and moment dashboard."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fluidmec.hydrodynamics import (
    base_shear,
    gauss_legendre_weights,
    integrate_distributed_moment,
    overturning_moment,
    simpson_weights,
    trapezoidal_weights,
    wave_current_member_force_moment,
)

DEPTH = 40.0
HEIGHT = 2.0
PERIOD = 8.0
CURRENT = 1.0
RHO = 1025.0

REFERENCE = np.array([0.0, 0.0, -DEPTH])

COLOURS = {
    "Columns": "#176B9C",
    "Horizontals": "#16836D",
    "Diagonals": "#D97732",
}

PARAMETERS = {
    "wave_height": HEIGHT,
    "period": PERIOD,
    "depth": DEPTH,
    "current_velocity": CURRENT,
    "density": RHO,
    "reference": REFERENCE,
    "wave_direction": 30.0,
    "current_direction": 0.0,
    "method": "gauss",
    "points": 33,
}


def create_jacket():
    """Create illustrative straight cylindrical members."""
    corners = [
        (-15, -15),
        (15, -15),
        (15, 15),
        (-15, 15),
    ]

    levels = [-40, -20, 0]

    members = []

    for x, y in corners:
        members.append(
            (
                "Columns",
                np.array([x, y, -40]),
                np.array([x, y, 0]),
                4.0,
            )
        )

    for z in levels:
        for i in range(4):
            a = corners[i]
            b = corners[(i + 1) % 4]

            members.append(
                (
                    "Horizontals",
                    np.array([*a, z]),
                    np.array([*b, z]),
                    1.5,
                )
            )

    for lower, upper in zip(levels[:-1], levels[1:]):
        for i in range(4):
            a = corners[i]
            b = corners[(i + 1) % 4]

            members.append(
                (
                    "Diagonals",
                    np.array([*a, lower]),
                    np.array([*b, upper]),
                    2.0,
                )
            )

    return members


def solve_member(start, end, diameter, time, **kwargs):
    """Evaluate one member using Fluidmec."""
    parameters = PARAMETERS.copy()

    parameters.update(
        {
            "diameter": diameter,
            "time": time,
        }
    )

    parameters.update(kwargs)

    return wave_current_member_force_moment(start, end, **parameters)


def solve_jacket(members, time):
    """Sum simultaneous member forces and moments."""
    individual = []
    groups = {}
    total = {}

    for group, start, end, diameter in members:
        result = solve_member(start, end, diameter, time)

        individual.append(result)

        if group not in groups:
            groups[group] = {key: np.zeros_like(value) for key, value in result.items()}

        for key, value in result.items():
            if key not in total:
                total[key] = np.zeros_like(value)

            total[key] += value
            groups[group][key] += value

    return total, groups, individual


def plot_jacket(ax, members, results, index):
    """Plot jacket geometry and integrated force vectors."""
    forces = np.array([result["total_force"][index] for result in results])

    max_force = max(
        np.max(np.linalg.norm(forces, axis=-1)),
        1.0,
    )

    scale = 9.0 / max_force

    used_labels = set()

    for member, force in zip(members, forces):
        group, start, end, diameter = member

        coordinates = np.vstack([start, end])

        label = group if group not in used_labels else None

        used_labels.add(group)

        ax.plot(
            *coordinates.T,
            color=COLOURS[group],
            linewidth=1.5 + diameter,
            label=label,
        )

        midpoint = (start + end) / 2

        ax.quiver(
            *midpoint,
            *(force * scale),
            color="#C0392B",
            normalize=False,
            arrow_length_ratio=0.2,
            linewidth=1.1,
        )

    xx, yy = np.meshgrid([-22, 22], [-22, 22])

    ax.plot_surface(
        xx,
        yy,
        np.zeros_like(xx),
        color="#70B8DB",
        alpha=0.1,
    )

    ax.plot_surface(
        xx,
        yy,
        np.full_like(xx, -DEPTH),
        color="#A89B83",
        alpha=0.15,
    )

    ax.scatter(
        *REFERENCE,
        color="black",
        s=50,
        label="Moment reference",
    )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-52)
    ax.legend(fontsize=7)

    ax.set_title("01 | Jacket and integrated force vectors")


def analytical_convergence(output):
    """Verify numerical integration of z*exp(z)."""
    rules = {
        "Trapezoidal": trapezoidal_weights,
        "Simpson": simpson_weights,
        "Gauss-Legendre": gauss_legendre_weights,
    }

    results = {}

    with (output / "moment_convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(["method", "points", "moment", "error"])

        for name, rule in rules.items():
            counts = (
                [2, 3, 4, 6, 8, 16, 32]
                if name == "Gauss-Legendre"
                else [5, 9, 17, 33, 65, 129, 257]
            )

            errors = []

            for points in counts:
                z, weights = rule(0, 1, points)

                zeros = np.zeros_like(z)

                positions = np.column_stack([zeros, zeros, z])

                loads = np.column_stack([np.exp(z), zeros, zeros])

                moment = integrate_distributed_moment(
                    positions,
                    loads,
                    weights,
                )[1]

                error = abs(moment - 1)

                errors.append(error)

                writer.writerow([name, points, moment, error])

            results[name] = (
                np.asarray(counts),
                np.asarray(errors),
            )

    return results


def engineering_convergence(output):
    """Compare wave moments against a dense reference."""
    start = [0, 0, -40]
    end = [30, 0, 0]

    time = np.linspace(0, PERIOD, 101)

    reference = solve_member(
        start,
        end,
        2.0,
        time,
        method="simpson",
        points=4097,
    )["total_moment"]

    reference_norm = np.linalg.norm(reference)

    with (output / "engineering_moment_convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "method",
                "points",
                "relative_l2_error",
                "maximum_component_error_Nm",
            ]
        )

        for method in [
            "trapezoidal",
            "simpson",
            "gauss",
        ]:
            for points in [5, 9, 17, 33, 65]:
                result = solve_member(
                    start,
                    end,
                    2.0,
                    time,
                    method=method,
                    points=points,
                )

                error = result["total_moment"] - reference

                writer.writerow(
                    [
                        method,
                        points,
                        np.linalg.norm(error) / reference_norm,
                        np.max(np.abs(error)),
                    ]
                )


def benchmark_moments():
    """Evaluate independent analytical current cases."""
    expected = np.array([6.56, 3.28])
    numerical = []

    for exponent in [None, 1.0]:
        result = solve_member(
            [0, 0, -40],
            [0, 0, 0],
            4.0,
            0.0,
            wave_height=0,
            current_velocity=2,
            current_exponent=exponent,
        )

        numerical.append(result["total_moment"][1] / 1e6)

    return expected, np.array(numerical)


def export_histories(output, time, total):
    """Export simultaneous global force and moment data."""
    with (output / "jacket_load_histories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        keys = list(total)

        columns = [
            f"{key}_{axis}_{unit}"
            for key in keys
            for unit in ["Nm" if "moment" in key else "N"]
            for axis in ["x", "y", "z"]
        ]

        writer.writerow(["time_s", *columns])

        for i, t in enumerate(time):
            values = [component for key in keys for component in total[key][i]]

            writer.writerow([t, *values])


def main():
    """Generate all Lesson 31 engineering outputs."""
    plt.switch_backend("Agg")

    output = Path("outputs/lesson31")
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

    members = create_jacket()
    time = np.linspace(0, 3 * PERIOD, 601)

    total, groups, individual = solve_jacket(members, time)

    force = total["total_force"]
    moment = total["total_moment"]

    shear = base_shear(force)
    overturning = overturning_moment(moment)

    peak_index = int(np.argmax(overturning))

    convergence = analytical_convergence(output)
    engineering_convergence(output)

    exact, numerical = benchmark_moments()

    fig = plt.figure(
        figsize=(25, 19),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(3, 3)

    fig.suptitle(
        "FLUIDMEC | OFFSHORE STRUCTURAL LOADING\n"
        "Base Shear, Overturning and Torsional Moments",
        fontsize=24,
        fontweight="bold",
    )

    # Panel 1: 3D geometry at peak overturning.
    ax = fig.add_subplot(grid[0, 0], projection="3d")

    plot_jacket(ax, members, individual, peak_index)

    # Panel 2: Base shear.
    ax = fig.add_subplot(grid[0, 1])

    ax.plot(time, force[:, 0] / 1000, label="Fx", color="#176B9C")

    ax.plot(time, force[:, 1] / 1000, label="Fy", color="#D97732")

    ax.plot(time, shear / 1000, label="Base shear", color="#16836D")

    ax.set_title("02 | Global base shear")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (kN)")
    ax.legend()

    # Panel 3: Overturning.
    ax = fig.add_subplot(grid[0, 2])

    ax.plot(time, moment[:, 0] / 1e6, label="Mx", color="#176B9C")

    ax.plot(time, moment[:, 1] / 1e6, label="My", color="#D97732")

    ax.plot(time, overturning / 1e6, label="Overturning", color="#16836D")

    ax.axvline(
        time[peak_index],
        color="black",
        linestyle="--",
        alpha=0.4,
    )

    ax.set_title("03 | Global overturning")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Moment (MN m)")
    ax.legend()

    # Panels 4-5: Signed moment contributions.
    for index, key, title in [
        (
            0,
            "horizontal_force_moment",
            "04 | Horizontal-force moments",
        ),
        (
            1,
            "vertical_force_moment",
            "05 | Vertical-force moments",
        ),
    ]:
        ax = fig.add_subplot(grid[1, index])

        values = total[key]

        ax.plot(time, values[:, 0] / 1e6, label="Mx", color="#176B9C")

        ax.plot(time, values[:, 1] / 1e6, label="My", color="#D97732")

        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Moment (MN m)")
        ax.legend()

    # Panel 6: Torsion.
    ax = fig.add_subplot(grid[1, 2])

    for key, label, colour in [
        ("drag_moment", "Drag", "#176B9C"),
        ("inertia_moment", "Inertia", "#D97732"),
        ("total_moment", "Total", "#16836D"),
    ]:
        ax.plot(
            time,
            total[key][:, 2] / 1e6,
            label=label,
            color=colour,
        )

    ax.set_title("06 | Vertical-axis torsion")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mz (MN m)")
    ax.legend()

    # Panel 7: Contributions at one common time.
    ax = fig.add_subplot(grid[2, 0])

    peak_vector = moment[peak_index, :2]
    peak_direction = peak_vector / np.linalg.norm(peak_vector)

    names = list(groups)

    horizontal = []
    vertical = []

    for name in names:
        group = groups[name]

        horizontal.append(
            np.dot(
                group["horizontal_force_moment"][peak_index, :2],
                peak_direction,
            )
            / 1e6
        )

        vertical.append(
            np.dot(
                group["vertical_force_moment"][peak_index, :2],
                peak_direction,
            )
            / 1e6
        )

    x = np.arange(len(names))

    ax.bar(
        x - 0.18,
        horizontal,
        width=0.36,
        label="Horizontal force",
        color="#176B9C",
    )

    ax.bar(
        x + 0.18,
        vertical,
        width=0.36,
        label="Vertical force",
        color="#D97732",
    )

    ax.set_xticks(x, names)
    ax.set_title("07 | Contributions at global peak")
    ax.set_ylabel("Projected moment (MN m)")
    ax.legend(fontsize=8)

    # Panel 8: Numerical convergence.
    ax = fig.add_subplot(grid[2, 1])

    for (name, (counts, errors)), colour in zip(
        convergence.items(),
        COLOURS.values(),
    ):
        ax.loglog(
            counts,
            np.maximum(errors, np.finfo(float).eps),
            "o-",
            label=name,
            color=colour,
        )

    ax.set_title("08 | Moment quadrature convergence")
    ax.set_xlabel("Evaluation points")
    ax.set_ylabel("Absolute error")
    ax.legend(fontsize=8)

    # Panel 9: Independent analytical benchmarks.
    ax = fig.add_subplot(grid[2, 2])

    x = np.arange(2)

    ax.bar(
        x - 0.18,
        exact,
        width=0.36,
        label="Analytical",
        color="#176B9C",
    )

    ax.bar(
        x + 0.18,
        numerical,
        width=0.36,
        label="Fluidmec",
        color="#16836D",
    )

    ax.set_xticks(x, ["Uniform current", "Linear current"])

    ax.set_title("09 | Analytical moment benchmarks")
    ax.set_ylabel("Moment (MN m)")
    ax.legend()

    for extension in ["png", "pdf", "svg"]:
        filename = output / (f"hydrodynamic_moments_dashboard.{extension}")

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

    plt.close(fig)

    # Standalone 3D jacket figure.
    fig = plt.figure(figsize=(15, 12))

    ax = fig.add_subplot(111, projection="3d")

    plot_jacket(ax, members, individual, peak_index)

    fig.savefig(
        output / "jacket_peak_loading.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    export_histories(output, time, total)

    # Group contributions projected onto the direction
    # of the global overturning moment at its peak.
    with (output / "peak_group_contributions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "group",
                "time_s",
                "horizontal_force_moment_MNm",
                "vertical_force_moment_MNm",
                "total_projected_moment_MNm",
            ]
        )

        for name, mh, mv in zip(names, horizontal, vertical):
            writer.writerow(
                [
                    name,
                    time[peak_index],
                    mh,
                    mv,
                    mh + mv,
                ]
            )

    print("\nLESSON 31 ENGINEERING SUMMARY")
    print("=" * 60)
    print(f"Structural members: {len(members)}")
    print(f"Water depth: {DEPTH:.2f} m")
    print(f"Wave height: {HEIGHT:.2f} m")
    print(f"Wave period: {PERIOD:.2f} s")

    print(f"Peak base shear: {np.max(shear) / 1000:.3f} kN")

    print(f"Peak overturning: {overturning[peak_index] / 1e6:.3f} MN m")

    print(f"Peak overturning time: {time[peak_index]:.3f} s")

    print(f"Peak absolute torsion: {np.max(np.abs(moment[:, 2])) / 1e6:.3f} MN m")

    print("\nCONTRIBUTIONS AT GLOBAL PEAK")

    for name, mh, mv in zip(names, horizontal, vertical):
        print(f"{name:15s}: H={mh:10.4f}, V={mv:10.4f}, Total={mh + mv:10.4f} MN m")

    print(f"\nReconstructed global peak: {sum(horizontal) + sum(vertical):.6f} MN m")

    print("\nANALYTICAL BENCHMARKS")

    for name, target, actual in zip(
        ["Uniform current", "Linear current"],
        exact,
        numerical,
    ):
        print(f"{name}: exact={target:.6f}, numerical={actual:.6f} MN m")

    print("=" * 60)
    print(f"Outputs saved in {output}")


if __name__ == "__main__":
    main()
