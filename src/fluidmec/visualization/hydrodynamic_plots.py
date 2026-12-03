"""Engineering plots for offshore hydrodynamic loading."""

import numpy as np

from ._backend import get_pyplot
from .hydrodynamic_data import member_force_magnitudes

_GROUP_COLOURS = {
    "Columns": "#2878B5",
    "Horizontals": "#2CA58D",
    "Diagonals": "#E69F00",
}


def _geometry(jacket):
    """Extract structural member centre lines."""
    members = jacket["members"]

    if not members:
        raise ValueError("Jacket must contain members.")

    segments = np.asarray(
        [[member["start"], member["end"]] for member in members], dtype=float
    )

    if segments.shape != (len(members), 2, 3) or not np.all(np.isfinite(segments)):
        raise ValueError("Invalid jacket geometry.")

    return members, segments


def _member_forces(jacket, result):
    """Match member forces to jacket geometry by name."""
    members, _ = _geometry(jacket)

    names = result["member_names"]

    if len(names) != len(result["members"]):
        raise ValueError("Inconsistent member results.")

    if len(set(names)) != len(names):
        raise ValueError("Duplicate result member names.")

    lookup = dict(zip(names, result["members"]))

    try:
        forces = np.stack([lookup[member["name"]]["total_force"] for member in members])
    except KeyError as exc:
        raise ValueError("Jacket and result members do not match.") from exc

    expected = (len(members), len(result["time"]), 3)

    if forces.shape != expected:
        raise ValueError("Invalid member force history shape.")

    if not np.all(np.isfinite(forces)):
        raise ValueError("Nonfinite member forces.")

    return forces


def _frame_index(result, frame):
    """Select a valid frame, defaulting to peak overturning."""
    if frame is None:
        frame = int(np.argmax(result["overturning"]))

    if not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(result["time"]):
        raise ValueError("Invalid frame index.")

    return int(frame)


def _setup_3d(jacket, ax=None):
    """Configure a three-dimensional engineering axis."""
    plt = get_pyplot()

    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    _, segments = _geometry(jacket)

    coordinates = segments.reshape(-1, 3)

    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)

    extent = np.maximum(upper - lower, 1.0)
    centre = (upper + lower) / 2
    padding = extent * 0.15

    ax.set_xlim(
        centre[0] - extent[0] / 2 - padding[0],
        centre[0] + extent[0] / 2 + padding[0],
    )

    ax.set_ylim(
        centre[1] - extent[1] / 2 - padding[1],
        centre[1] + extent[1] / 2 + padding[1],
    )

    ax.set_zlim(
        centre[2] - extent[2] / 2 - padding[2],
        centre[2] + extent[2] / 2 + padding[2],
    )

    ax.set_box_aspect(extent)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")

    ax.view_init(elev=22, azim=-55)

    return fig, ax


def _setup_2d(ax=None):
    """Return an existing or newly created plotting axis."""
    plt = get_pyplot()

    if ax is None:
        return plt.subplots(figsize=(10, 5))

    return ax.figure, ax


def plot_jacket_geometry(jacket, *, ax=None):
    """Plot jacket centre lines by structural group."""
    from matplotlib.lines import Line2D

    fig, ax = _setup_3d(jacket, ax)

    members, segments = _geometry(jacket)

    groups = {}

    for member, segment in zip(members, segments):
        group = member["group"]

        colour = _GROUP_COLOURS.get(group, "#777777")

        ax.plot(
            *segment.T,
            color=colour,
            linewidth=1.5 + member["diameter"] * 0.6,
        )

        groups[group] = colour

    handles = [
        Line2D(
            [0],
            [0],
            color=colour,
            linewidth=3,
            label=group,
        )
        for group, colour in groups.items()
    ]

    ax.legend(handles=handles, loc="upper left")
    ax.set_title("Offshore jacket geometry")

    return fig, ax


def plot_jacket_loading(
    jacket,
    result,
    *,
    frame=None,
    cmap="viridis",
    ax=None,
    colorbar=True,
):
    """Colour members by resultant force magnitude in kN."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    plt = get_pyplot()

    fig, ax = _setup_3d(jacket, ax)

    members, segments = _geometry(jacket)

    forces = _member_forces(jacket, result)
    magnitudes = member_force_magnitudes(forces) / 1000

    frame = _frame_index(result, frame)

    maximum = float(np.max(magnitudes))
    norm = Normalize(0, maximum if maximum > 0 else 1)

    colourmap = plt.get_cmap(cmap)

    for member, segment, value in zip(
        members,
        segments,
        magnitudes[:, frame],
    ):
        ax.plot(
            *segment.T,
            color=colourmap(norm(value)),
            linewidth=2 + member["diameter"] * 0.7,
        )

    if colorbar:
        mapper = ScalarMappable(
            norm=norm,
            cmap=colourmap,
        )

        mapper.set_array([])

        fig.colorbar(
            mapper,
            ax=ax,
            shrink=0.65,
            pad=0.10,
            label="Member resultant force (kN)",
        )

    ax.set_title(f"Member loading at t = {result['time'][frame]:.3f} s")

    return fig, ax


def plot_member_force_vectors(
    jacket,
    result,
    *,
    frame=None,
    arrow_fraction=0.18,
    ax=None,
):
    """Plot scaled member resultant force vectors.

    Arrows originate at member midpoints for illustration.
    They do not represent exact centres of pressure.
    """
    if not np.isfinite(arrow_fraction) or arrow_fraction <= 0:
        raise ValueError("Arrow fraction must be positive.")

    fig, ax = plot_jacket_geometry(jacket, ax=ax)

    _, segments = _geometry(jacket)

    forces = _member_forces(jacket, result)
    frame = _frame_index(result, frame)

    centres = segments.mean(axis=1)

    maximum = np.max(member_force_magnitudes(forces))

    extent = np.ptp(segments.reshape(-1, 3), axis=0)
    length = float(np.max(extent))

    if maximum > 0:
        vectors = forces[:, frame, :] / maximum * length * arrow_fraction

        ax.quiver(
            *centres.T,
            *vectors.T,
            color="#D1495B",
            normalize=False,
            arrow_length_ratio=0.22,
            linewidth=1.4,
        )

    ax.set_title(f"Resultant force vectors | t = {result['time'][frame]:.3f} s")

    return fig, ax


def plot_structure_load_history(
    result,
    *,
    quantity="overturning",
    ax=None,
):
    """Plot a global structural loading history."""
    quantities = {
        "base_shear": ("Base shear", "MN", 1e6),
        "overturning": ("Overturning moment", "MN m", 1e6),
        "vertical_force": ("Vertical force", "MN", 1e6),
        "torsion": ("Torsional moment", "MN m", 1e6),
    }

    if quantity not in quantities:
        raise ValueError("Unknown load quantity.")

    fig, ax = _setup_2d(ax)

    title, unit, scale = quantities[quantity]

    time = np.asarray(result["time"])
    values = np.asarray(result[quantity]) / scale

    index = int(np.argmax(np.abs(values)))

    ax.plot(time, values, linewidth=1.8)

    ax.scatter(
        time[index],
        values[index],
        color="#D1495B",
        zorder=4,
        label=f"Peak |Q| = {abs(values[index]):.3f} {unit}",
    )

    ax.axhline(0, color="grey", linewidth=0.7)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{title} ({unit})")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()

    return fig, ax


def plot_group_contributions(result, *, ax=None):
    """Plot signed group contributions at peak overturning."""
    fig, ax = _setup_2d(ax)

    index = int(np.argmax(result["overturning"]))

    total = np.asarray(result["total"]["total_moment"])[index, :2]

    magnitude = np.hypot(*total)

    direction = total / magnitude if magnitude > 0 else np.zeros(2)

    names = list(result["groups"])

    contributions = (
        np.array(
            [
                np.dot(
                    result["groups"][name]["total_moment"][index, :2],
                    direction,
                )
                for name in names
            ]
        )
        / 1e6
    )

    bars = ax.bar(
        names,
        contributions,
        color=[_GROUP_COLOURS.get(name, "#777777") for name in names],
    )

    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.axhline(0, color="grey", linewidth=0.8)

    ax.set_ylabel("Projected moment (MN m)")
    ax.set_title("Group contributions at global peak")
    ax.grid(axis="y", alpha=0.25)

    return fig, ax


def plot_directional_envelope(
    envelope,
    *,
    quantity="overturning",
    close=True,
    ax=None,
):
    """Plot a directional peak-load envelope."""
    plt = get_pyplot()

    if quantity not in ("base_shear", "overturning"):
        raise ValueError("Unknown envelope quantity.")

    directions = np.asarray(
        envelope["directions"],
        dtype=float,
    )

    values = (
        np.asarray(
            envelope["peaks"][quantity],
            dtype=float,
        )
        / 1e6
    )

    if (
        directions.ndim != 1
        or directions.size == 0
        or directions.shape != values.shape
        or not np.all(np.isfinite(directions))
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
    ):
        raise ValueError("Invalid directional envelope.")

    order = np.argsort(directions % 360)

    angles = np.deg2rad(directions[order] % 360)
    values = values[order]

    critical = int(np.argmax(values))

    if ax is None:
        fig, ax = plt.subplots(
            figsize=(8, 8),
            subplot_kw={"projection": "polar"},
        )
    else:
        fig = ax.figure

    if close:
        plot_angles = np.r_[angles, angles[0] + 2 * np.pi]
        plot_values = np.r_[values, values[0]]
    else:
        plot_angles = angles
        plot_values = values

    ax.plot(plot_angles, plot_values, linewidth=2)

    ax.scatter(
        angles[critical],
        values[critical],
        color="#D1495B",
        label=f"Critical: {np.rad2deg(angles[critical]):.1f}°",
        zorder=4,
    )

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)

    unit = "MN" if quantity == "base_shear" else "MN m"

    ax.set_title(
        f"Directional {quantity.replace('_', ' ')} ({unit})",
        pad=20,
    )

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2))

    return fig, ax


def plot_load_convergence(
    data,
    *,
    study="spatial",
    ax=None,
):
    """Plot numerical convergence errors."""
    if study not in ("spatial", "temporal"):
        raise ValueError("Unknown convergence study.")

    fig, ax = _setup_2d(ax)

    resolution = data[study]["resolution"]
    errors = data[study]["error_percent"]

    ax.plot(
        resolution,
        errors[:, 0],
        "o-",
        label="Base shear",
    )

    ax.plot(
        resolution,
        errors[:, 1],
        "s-",
        label="Overturning moment",
    )

    ax.set_xscale("log", base=2)

    # Retain genuine zero errors without inventing a floor.
    ax.set_yscale("symlog", linthresh=1e-8)

    ax.set_xlabel("Quadrature points" if study == "spatial" else "Samples per period")

    ax.set_ylabel("Relative error (%)")
    ax.set_title(f"{study.capitalize()} convergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    return fig, ax


def plot_hydrodynamic_dashboard(
    jacket,
    result,
    *,
    envelope=None,
    convergence=None,
):
    """Create a coordinated six-panel engineering dashboard."""
    plt = get_pyplot()

    fig = plt.figure(
        figsize=(20, 15),
        layout="constrained",
    )

    axes = [
        fig.add_subplot(231, projection="3d"),
        fig.add_subplot(232, projection="polar"),
        fig.add_subplot(233),
        fig.add_subplot(234),
        fig.add_subplot(235),
        fig.add_subplot(236),
    ]

    plot_jacket_loading(
        jacket,
        result,
        ax=axes[0],
    )

    if envelope is not None:
        plot_directional_envelope(
            envelope,
            ax=axes[1],
        )
    else:
        axes[1].set_axis_off()
        axes[1].text(
            0.5,
            0.5,
            "Directional envelope not supplied",
            transform=axes[1].transAxes,
            ha="center",
        )

    plot_structure_load_history(
        result,
        quantity="base_shear",
        ax=axes[2],
    )

    plot_structure_load_history(
        result,
        quantity="overturning",
        ax=axes[3],
    )

    plot_group_contributions(
        result,
        ax=axes[4],
    )

    if convergence is not None:
        plot_load_convergence(
            convergence,
            ax=axes[5],
        )
    else:
        axes[5].set_axis_off()
        axes[5].text(
            0.5,
            0.5,
            "Convergence data not supplied",
            transform=axes[5].transAxes,
            ha="center",
        )

    fig.suptitle(
        "FLUIDMEC | OFFSHORE HYDRODYNAMICS\n"
        f"{len(jacket['members'])} members | "
        f"Water depth: {jacket['depth']:.1f} m | "
        f"Peak shear: {np.max(result['base_shear']) / 1e6:.3f} MN | "
        f"Peak moment: {np.max(result['overturning']) / 1e6:.3f} MN m",
        fontsize=17,
        fontweight="bold",
    )

    return fig, axes
