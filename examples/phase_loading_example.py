"""Lesson 32 directional loading and animated jacket."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from fluidmec.hydrodynamics import (
    directional_load_envelope,
    periodic_time_grid,
    refine_periodic_peak,
    sampled_peak,
    structure_load_history,
)
from fluidmec.waves import solve_wave_number

DEPTH = 40.0
HEIGHT = 2.0
PERIOD = 8.0
CURRENT = 1.0

REFERENCE = [0, 0, -40]

COLOURS = {
    "Columns": "#176B9C",
    "Horizontals": "#16836D",
    "Diagonals": "#D97732",
}

PARAMETERS = {
    "wave_height": HEIGHT,
    "period": PERIOD,
    "depth": DEPTH,
    "reference": REFERENCE,
    "current_velocity": CURRENT,
    "current_direction": 0.0,
    "density": 1025.0,
    "points": 33,
    "method": "gauss",
}


def create_jacket():
    """Create an illustrative 24-member jacket."""
    corners = [
        (-15, -15),
        (15, -15),
        (15, 15),
        (-15, 15),
    ]

    levels = [-40, -20, 0]

    members = []

    def add(group, start, end, diameter):
        members.append(
            {
                "name": f"M{len(members) + 1:02d}",
                "group": group,
                "start": np.asarray(start, dtype=float),
                "end": np.asarray(end, dtype=float),
                "diameter": diameter,
            }
        )

    for x, y in corners:
        add(
            "Columns",
            [x, y, -40],
            [x, y, 0],
            4.0,
        )

    for z in levels:
        for i in range(4):
            add(
                "Horizontals",
                [*corners[i], z],
                [*corners[(i + 1) % 4], z],
                1.5,
            )

    for lower, upper in zip(levels[:-1], levels[1:]):
        for i in range(4):
            add(
                "Diagonals",
                [*corners[i], lower],
                [*corners[(i + 1) % 4], upper],
                2.0,
            )

    return members


def solve(members, time, direction):
    """Reuse the Fluidmec structural history solver."""
    return structure_load_history(
        members,
        time=time,
        wave_direction=direction,
        **PARAMETERS,
    )


def draw_geometry(ax, members):
    """Draw the fixed structural geometry."""
    labelled = set()

    for member in members:
        group = member["group"]

        coordinates = np.vstack([member["start"], member["end"]])

        ax.plot(
            *coordinates.T,
            color=COLOURS[group],
            linewidth=1.2 + member["diameter"],
            label=(group if group not in labelled else None),
        )

        labelled.add(group)

    ax.scatter(
        *REFERENCE,
        color="black",
        s=35,
        label="Moment reference",
    )

    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)
    ax.set_zlim(-42, 5)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")

    ax.set_box_aspect((1, 1, 0.85))
    ax.view_init(elev=25, azim=-55)


def wave_surface(ax, time, direction, k):
    """Draw the instantaneous linear wave surface."""
    x, y = np.meshgrid(
        np.linspace(-30, 30, 45),
        np.linspace(-30, 30, 45),
    )

    beta = np.deg2rad(direction)
    omega = 2 * np.pi / PERIOD

    phase = k * (x * np.cos(beta) + y * np.sin(beta)) - omega * time

    elevation = HEIGHT / 2 * np.cos(phase)

    return ax.plot_surface(
        x,
        y,
        elevation,
        cmap="ocean",
        alpha=0.35,
        linewidth=0,
        antialiased=True,
        vmin=-HEIGHT / 2,
        vmax=HEIGHT / 2,
    )


def force_vectors(ax, members, history, index, scale):
    """Draw integrated member force vectors.

    Midpoint placement is illustrative and does not
    imply the resultant acts at the midpoint.
    """
    positions = np.array([(member["start"] + member["end"]) / 2 for member in members])

    forces = np.array([result["total_force"][index] for result in history["members"]])

    return ax.quiver(
        *positions.T,
        *(forces * scale).T,
        color="#C0392B",
        arrow_length_ratio=0.2,
        normalize=False,
        linewidth=1.0,
    )


def common_force_scale(history):
    """Use a fixed vector scale throughout the animation."""
    maximum = max(
        np.max(
            np.linalg.norm(
                member["total_force"],
                axis=-1,
            )
        )
        for member in history["members"]
    )

    return 9.0 / max(maximum, 1.0)


def temporal_convergence(members, direction, output):
    """Compare sampled and refined temporal peaks."""
    dense_time = periodic_time_grid(PERIOD, 4096)

    dense = solve(members, dense_time, direction)

    estimate = refine_periodic_peak(dense["overturning"], PERIOD)

    checked = solve(
        members,
        np.array([estimate["time"]]),
        direction,
    )

    reference = max(
        np.max(dense["overturning"]),
        checked["overturning"][0],
    )

    rows = []

    for count in [8, 16, 32, 64, 128, 256, 512]:
        time = periodic_time_grid(PERIOD, count)

        history = solve(members, time, direction)

        sampled = sampled_peak(time, history["overturning"])

        refined = refine_periodic_peak(history["overturning"], PERIOD)

        evaluated = solve(
            members,
            np.array([refined["time"]]),
            direction,
        )

        refined_value = max(
            sampled["value"],
            evaluated["overturning"][0],
        )

        denominator = max(abs(reference), np.finfo(float).tiny)

        rows.append(
            [
                count,
                PERIOD / count,
                sampled["value"],
                refined_value,
                reference,
                abs(sampled["value"] - reference) / denominator,
                abs(refined_value - reference) / denominator,
            ]
        )

    with (output / "temporal_convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "samples",
                "dt_s",
                "sampled_peak_Nm",
                "refined_peak_Nm",
                "dense_reference_Nm",
                "sampled_relative_error",
                "refined_relative_error",
            ]
        )

        writer.writerows(rows)

    return np.asarray(rows)


def export_envelope(envelope, output):
    """Export all directional peak quantities."""
    keys = list(envelope["peaks"])

    with (output / "directional_envelope.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            ["direction_deg"]
            + [
                f"{key}_{suffix}"
                for key in keys
                for suffix in [
                    "peak_magnitude",
                    "peak_time_s",
                    "signed_value",
                ]
            ]
        )

        for index, direction in enumerate(envelope["directions"]):
            values = []

            for key in keys:
                values.extend(
                    [
                        envelope["peaks"][key][index],
                        envelope["peak_times"][key][index],
                        envelope["signed_values"][key][index],
                    ]
                )

            writer.writerow([direction, *values])


def export_history(history, output):
    """Export signed structural load histories."""
    total = history["total"]

    with (output / "critical_direction_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            ["time_s"]
            + [
                f"{key}_{axis}_{unit}"
                for key in total
                for unit in ["Nm" if "moment" in key else "N"]
                for axis in ["x", "y", "z"]
            ]
            + ["base_shear_N", "overturning_Nm"]
        )

        for i, time in enumerate(history["time"]):
            writer.writerow(
                [time]
                + [component for key in total for component in total[key][i]]
                + [
                    history["base_shear"][i],
                    history["overturning"][i],
                ]
            )


def draw_dashboard(
    members,
    history,
    envelope,
    convergence,
    direction,
    k,
    output,
):
    """Create a nine-panel engineering dashboard."""
    time = history["time"]

    peak_index = int(np.argmax(history["overturning"]))

    total = history["total"]

    fig = plt.figure(
        figsize=(24, 18),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(3, 3)

    fig.suptitle(
        "FLUIDMEC | DIRECTIONAL HYDRODYNAMIC LOADING\n"
        "Spatial Phase, Critical Loads and Temporal Convergence",
        fontsize=23,
        fontweight="bold",
    )

    # 1. Three-dimensional jacket.
    ax = fig.add_subplot(grid[0, 0], projection="3d")

    draw_geometry(ax, members)

    wave_surface(ax, time[peak_index], direction, k)

    force_vectors(
        ax,
        members,
        history,
        peak_index,
        common_force_scale(history),
    )

    ax.set_title(f"01 | Jacket at sampled peak, {direction:.1f} deg")

    ax.legend(fontsize=7)

    # 2. Individual column force histories.
    ax = fig.add_subplot(grid[0, 1])

    for member, result in zip(members, history["members"]):
        if member["group"] == "Columns":
            ax.plot(
                time,
                result["total_force"][:, 0] / 1000,
                label=member["name"],
            )

    ax.set_title("02 | Spatially phased column loads")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Fx (kN)")
    ax.legend()

    # 3. Global base shear.
    ax = fig.add_subplot(grid[0, 2])

    ax.plot(
        time,
        history["base_shear"] / 1000,
        color="#176B9C",
        label="Global base shear",
    )

    ax.plot(
        time,
        total["total_force"][:, 0] / 1000,
        "--",
        label="Fx",
    )

    ax.set_title("03 | Simultaneous base shear")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (kN)")
    ax.legend()

    # 4. Overturning moments.
    ax = fig.add_subplot(grid[1, 0])

    ax.plot(
        time,
        history["overturning"] / 1e6,
        color="#16836D",
        linewidth=2,
        label="Overturning magnitude",
    )

    ax.plot(
        time,
        total["total_moment"][:, 0] / 1e6,
        label="Mx",
    )

    ax.plot(
        time,
        total["total_moment"][:, 1] / 1e6,
        label="My",
    )

    ax.axvline(
        time[peak_index],
        color="black",
        linestyle="--",
        alpha=0.5,
    )

    ax.set_title("04 | Global overturning")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Moment (MN m)")
    ax.legend()

    # 5. Horizontal and vertical contributions.
    ax = fig.add_subplot(grid[1, 1])

    for key, label, colour in [
        (
            "horizontal_force_moment",
            "Horizontal force",
            "#176B9C",
        ),
        (
            "vertical_force_moment",
            "Vertical force",
            "#D97732",
        ),
        (
            "total_moment",
            "Total",
            "#16836D",
        ),
    ]:
        ax.plot(
            time,
            total[key][:, 1] / 1e6,
            label=label,
            color=colour,
        )

    ax.set_title("05 | Signed My contributions")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Moment (MN m)")
    ax.legend()

    # 6. Torsion.
    ax = fig.add_subplot(grid[1, 2])

    ax.plot(
        time,
        history["torsion"] / 1e6,
        color="#D97732",
    )

    ax.set_title("06 | Global torsional loading")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mz (MN m)")

    # 7. Directional overturning envelope.
    ax = fig.add_subplot(grid[2, 0], projection="polar")

    angles = np.deg2rad(envelope["directions"])

    peaks = envelope["peaks"]["overturning"] / 1e6

    ax.plot(
        np.r_[angles, angles[0]],
        np.r_[peaks, peaks[0]],
        color="#16836D",
        linewidth=2,
    )

    ax.fill(
        np.r_[angles, angles[0]],
        np.r_[peaks, peaks[0]],
        color="#16836D",
        alpha=0.15,
    )

    ax.set_title("07 | Directional overturning (MN m)")

    # 8. Directional base shear.
    ax = fig.add_subplot(grid[2, 1], projection="polar")

    peaks = envelope["peaks"]["base_shear"] / 1000

    ax.plot(
        np.r_[angles, angles[0]],
        np.r_[peaks, peaks[0]],
        color="#176B9C",
        linewidth=2,
    )

    ax.set_title("08 | Directional base shear (kN)")

    # 9. Temporal convergence.
    ax = fig.add_subplot(grid[2, 2])

    for column, label, colour in [
        (5, "Sampled", "#176B9C"),
        (6, "Refined and re-evaluated", "#16836D"),
    ]:
        ax.loglog(
            convergence[:, 0],
            np.maximum(
                convergence[:, column],
                np.finfo(float).eps,
            ),
            "o-",
            label=label,
            color=colour,
        )

    ax.set_title("09 | Temporal convergence")
    ax.set_xlabel("Samples per period")
    ax.set_ylabel("Relative peak error")
    ax.legend(fontsize=8)

    for extension in ["png", "pdf", "svg"]:
        filename = output / (f"phase_loading_dashboard.{extension}")

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved: {filename}")

    plt.close(fig)


def animate_jacket(
    members,
    direction,
    k,
    output,
    frames,
):
    """Animate wave propagation and structural loads."""
    time = periodic_time_grid(PERIOD, frames)

    history = solve(members, time, direction)

    scale = common_force_scale(history)

    fig = plt.figure(
        figsize=(12, 7),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])

    ax3d = fig.add_subplot(grid[:, 0], projection="3d")

    ax_force = fig.add_subplot(grid[0, 1])
    ax_moment = fig.add_subplot(grid[1, 1])

    draw_geometry(ax3d, members)

    ax3d.legend(fontsize=7)

    surface = wave_surface(ax3d, time[0], direction, k)

    arrows = force_vectors(ax3d, members, history, 0, scale)

    ax_force.plot(
        time,
        history["base_shear"] / 1000,
        color="#176B9C",
    )

    ax_moment.plot(
        time,
        history["overturning"] / 1e6,
        color="#16836D",
    )

    ax_force.set_ylabel("Base shear (kN)")
    ax_moment.set_ylabel("Overturning (MN m)")
    ax_moment.set_xlabel("Time (s)")

    ax_force.set_xlim(0, PERIOD)
    ax_moment.set_xlim(0, PERIOD)

    force_marker = ax_force.axvline(0, color="#D97732", linewidth=2)

    moment_marker = ax_moment.axvline(0, color="#D97732", linewidth=2)

    title = fig.suptitle("", fontsize=15, fontweight="bold")

    def update(index):
        nonlocal surface, arrows

        surface.remove()
        arrows.remove()

        surface = wave_surface(
            ax3d,
            time[index],
            direction,
            k,
        )

        arrows = force_vectors(
            ax3d,
            members,
            history,
            index,
            scale,
        )

        force_marker.set_xdata([time[index], time[index]])

        moment_marker.set_xdata([time[index], time[index]])

        title.set_text(
            f"FLUIDMEC | Wave direction {direction:.1f} deg\n"
            f"Time {time[index]:.2f} s | "
            f"Base shear "
            f"{history['base_shear'][index] / 1000:.1f} kN | "
            f"Overturning "
            f"{history['overturning'][index] / 1e6:.2f} MN m"
        )

        return (
            surface,
            arrows,
            force_marker,
            moment_marker,
            title,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000 * PERIOD / frames,
        blit=False,
        repeat=True,
    )

    filename = output / "directional_jacket_loading.gif"

    animation.save(
        filename,
        writer=PillowWriter(fps=frames / PERIOD),
        dpi=90,
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def main():
    """Generate Lesson 32 results."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--animate", action="store_true")

    parser.add_argument("--frames", type=int, default=120)

    parser.add_argument("--quick", action="store_true")

    args = parser.parse_args()

    if args.frames < 3:
        parser.error("--frames must be at least 3.")

    plt.switch_backend("Agg")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "#F4F7FA",
        }
    )

    output = Path("outputs/lesson32")
    output.mkdir(parents=True, exist_ok=True)

    members = create_jacket()

    direction_step = 30 if args.quick else 10
    samples = 64 if args.quick else 256

    directions = np.arange(0, 360, direction_step)

    k = solve_wave_number(period=PERIOD, depth=DEPTH)

    print("Calculating directional envelope...")

    envelope = directional_load_envelope(
        members,
        directions,
        samples=samples,
        refine=True,
        **PARAMETERS,
    )

    critical = envelope["critical"]["overturning"]

    direction = critical["direction"]

    print(f"Critical sampled direction: {direction:.1f} deg")

    history = solve(
        members,
        periodic_time_grid(PERIOD, 512),
        direction,
    )

    print("Calculating temporal convergence...")

    convergence = temporal_convergence(members, direction, output)

    export_envelope(envelope, output)
    export_history(history, output)

    draw_dashboard(
        members,
        history,
        envelope,
        convergence,
        direction,
        k,
        output,
    )

    if args.animate:
        print("Rendering animated 3D jacket...")

        animate_jacket(
            members,
            direction,
            k,
            output,
            args.frames,
        )

    print("\nLESSON 32 ENGINEERING SUMMARY")
    print("=" * 60)
    print(f"Members: {len(members)}")
    print(f"Wave number: {k:.8f} 1/m")
    print(f"Wavelength: {2 * np.pi / k:.4f} m")
    print(f"Directions evaluated: {len(directions)}")

    for key, result in envelope["critical"].items():
        is_moment = key in {"overturning", "torsion"}

        scale = 1e6 if is_moment else 1000
        unit = "MN m" if is_moment else "kN"

        print(
            f"{key}: "
            f"{result['magnitude'] / scale:.4f} {unit}, "
            f"direction={result['direction']:.1f} deg, "
            f"time={result['time']:.4f} s"
        )

    print(f"Dense temporal reference: {convergence[-1, 4] / 1e6:.6f} MN m")

    print("=" * 60)
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
