"""Animated offshore hydrodynamic visualisations."""

import numpy as np

from fluidmec.waves.dispersion import solve_wave_number

from ._backend import get_animation, get_pyplot
from .hydrodynamic_data import member_force_magnitudes
from .hydrodynamic_plots import (
    _geometry,
    _member_forces,
    _setup_3d,
)


def animate_jacket_loading(
    jacket,
    result,
    *,
    wave_height,
    period,
    wave_direction=0.0,
    phase_offset=0.0,
    gravity=9.81,
    frames=120,
    fps=20,
    cmap="turbo",
    rotate=True,
):
    """Animate jacket loading and simultaneous load histories.

    Wave direction is measured in degrees from positive x
    towards positive y. Phase offset is in radians.

    The animation displays precomputed hydrodynamic results.
    The wave surface is illustrative linear wave kinematics.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    plt = get_pyplot()
    animation = get_animation()

    if not isinstance(frames, int) or frames < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid animation resolution.")

    if (
        not np.isfinite(wave_height)
        or wave_height < 0
        or not np.isfinite(period)
        or period <= 0
        or not np.isfinite(wave_direction)
        or not np.isfinite(phase_offset)
    ):
        raise ValueError("Invalid wave parameters.")

    members, segments = _geometry(jacket)

    forces = _member_forces(jacket, result)

    magnitudes = member_force_magnitudes(forces) / 1000

    time = np.asarray(result["time"], dtype=float)

    if (
        time.ndim != 1
        or time.size < 2
        or not np.all(np.isfinite(time))
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Invalid animation time history.")

    indices = np.unique(np.linspace(0, len(time) - 1, frames).astype(int))

    maximum = float(np.max(magnitudes))

    norm = Normalize(
        0,
        maximum if maximum > 0 else 1,
    )

    colourmap = plt.get_cmap(cmap)

    fig = plt.figure(
        figsize=(16, 9),
        layout="constrained",
    )

    grid = fig.add_gridspec(2, 3)

    ax3d = fig.add_subplot(
        grid[:, :2],
        projection="3d",
    )

    ax_shear = fig.add_subplot(grid[0, 2])
    ax_moment = fig.add_subplot(grid[1, 2])

    shear = np.asarray(result["base_shear"]) / 1e6
    moment = np.asarray(result["overturning"]) / 1e6

    ax_shear.plot(time, shear, color="#2878B5")
    ax_moment.plot(time, moment, color="#D1495B")

    shear_cursor = ax_shear.axvline(time[0], color="black")
    moment_cursor = ax_moment.axvline(time[0], color="black")

    (shear_point,) = ax_shear.plot([time[0]], [shear[0]], "o", color="#2878B5")

    (moment_point,) = ax_moment.plot([time[0]], [moment[0]], "o", color="#D1495B")

    ax_shear.set_ylabel("Base shear (MN)")
    ax_moment.set_ylabel("Overturning moment (MN m)")

    for axis in (ax_shear, ax_moment):
        axis.set_xlabel("Time (s)")
        axis.grid(alpha=0.25)

    coordinates = segments.reshape(-1, 3)

    extent = max(
        float(np.max(np.ptp(coordinates, axis=0))),
        1.0,
    )

    x = np.linspace(
        coordinates[:, 0].min() - extent * 0.15,
        coordinates[:, 0].max() + extent * 0.15,
        35,
    )

    y = np.linspace(
        coordinates[:, 1].min() - extent * 0.15,
        coordinates[:, 1].max() + extent * 0.15,
        35,
    )

    X, Y = np.meshgrid(x, y)

    k = solve_wave_number(
        period,
        jacket["depth"],
        gravity,
    )

    omega = 2 * np.pi / period
    direction = np.deg2rad(wave_direction)

    spatial_phase = k * (X * np.cos(direction) + Y * np.sin(direction))

    centres = segments.mean(axis=1)

    mapper = ScalarMappable(
        norm=norm,
        cmap=colourmap,
    )

    mapper.set_array([])

    fig.colorbar(
        mapper,
        ax=ax3d,
        shrink=0.65,
        label="Member resultant force (kN)",
    )

    def update(frame):
        index = int(indices[frame])
        t = time[index]

        ax3d.clear()

        _setup_3d(jacket, ax3d)

        for member, segment, value in zip(
            members,
            segments,
            magnitudes[:, index],
        ):
            ax3d.plot(
                *segment.T,
                color=colourmap(norm(value)),
                linewidth=2 + member["diameter"] * 0.7,
            )

        surface = wave_height / 2 * np.cos(spatial_phase - omega * t + phase_offset)

        ax3d.plot_surface(
            X,
            Y,
            surface,
            color="#329BC2",
            alpha=0.20,
            linewidth=0,
            shade=False,
        )

        ax3d.plot_surface(
            X,
            Y,
            np.full_like(X, -jacket["depth"]),
            color="#B5A68B",
            alpha=0.15,
            linewidth=0,
        )

        if maximum > 0:
            vectors = forces[:, index, :] / (maximum * 1000) * extent * 0.14

            ax3d.quiver(
                *centres.T,
                *vectors.T,
                color="#D1495B",
                normalize=False,
                arrow_length_ratio=0.22,
                linewidth=1.1,
            )

        azimuth = -55 + 360 * frame / len(indices) if rotate else -55

        ax3d.view_init(
            elev=22,
            azim=azimuth,
        )

        shear_cursor.set_xdata([t, t])
        moment_cursor.set_xdata([t, t])

        shear_point.set_data([t], [shear[index]])
        moment_point.set_data([t], [moment[index]])

        ax3d.set_title(
            f"Time: {t:.2f} s | "
            f"Shear: {shear[index]:.3f} MN\n"
            f"Overturning: {moment[index]:.3f} MN m"
        )

        fig.suptitle(
            "FLUIDMEC | DYNAMIC OFFSHORE LOADING",
            fontsize=16,
            fontweight="bold",
        )

        return ()

    movie = animation.FuncAnimation(
        fig,
        update,
        frames=len(indices),
        interval=1000 / fps,
        blit=False,
        cache_frame_data=False,
    )

    return fig, movie
