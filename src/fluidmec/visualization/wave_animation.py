

"""Animations of first-order regular-wave particle motion."""

import numpy as np

from ._backend import get_animation, get_pyplot
from .wave_data import RegularWave, _count, particle_orbit_data


def animate_particle_orbits(
    wave: RegularWave,
    *,
    frames: int = 120,
    fps: int = 20,
    periods: int = 1,
):
    """Animate first-order water-particle trajectories.

    Parameters
    ----------
    wave : RegularWave
        Regular-wave configuration.
    frames : int, optional
        Number of animation frames, at least two.
    fps : int, optional
        Positive playback frame rate.
    periods : int, optional
        Number of physical wave periods represented.

    Returns
    -------
    figure : matplotlib.figure.Figure
        Animation figure.
    animation : matplotlib.animation.FuncAnimation
        Animation object retained by the caller.

    Notes
    -----
    Playback duration is frames/fps seconds, which may
    differ from the represented physical time.

    Particle paths use first-order closed trajectories.
    Stokes drift, breaking, turbulence and nonlinear
    free-surface motion are not represented.

    The function does not save or display the animation.
    """
    frames = _count(frames, "Frames")
    fps = _count(fps, "FPS", minimum=1)
    periods = _count(periods, "Periods", minimum=1)

    plt = get_pyplot()
    animation_module = get_animation()

    fig, ax = plt.subplots(
        figsize=(14, 7),
        layout="constrained",
    )

    times = np.linspace(
        0.0,
        periods * wave.period,
        frames,
        endpoint=False,
    )

    orbit_times = np.linspace(
        0.0, wave.period, 241
    )

    x_centres = np.linspace(
        0.1 * wave.wavelength,
        1.9 * wave.wavelength,
        11,
    )

    z_centres = np.linspace(
        -0.12 * wave.depth,
        -wave.depth,
        6,
    )

    X0, Z0 = np.meshgrid(
        x_centres, z_centres
    )

    x0 = X0.ravel()
    z0 = Z0.ravel()

    trajectories = particle_orbit_data(
        wave,
        x0[:, None],
        z0[:, None],
        orbit_times[None, :],
    )

    for X, Z in zip(
        trajectories["X"],
        trajectories["Z"],
    ):
        ax.plot(
            X,
            Z,
            color="#176B9B",
            linewidth=0.8,
            alpha=0.55,
        )

    ax.scatter(
        x0,
        z0,
        color="#15324A",
        s=5,
        alpha=0.5,
    )

    positions = particle_orbit_data(
        wave,
        x0[:, None],
        z0[:, None],
        times[None, :],
    )

    x = np.linspace(
        0.0, 2.0 * wave.wavelength, 801
    )

    eta = wave.amplitude * np.cos(
        wave.wave_number * x + wave.phase_offset
    )

    surface, = ax.plot(
        x,
        eta,
        color="#176B9B",
        linewidth=2.5,
        label="Linear free surface",
    )

    particles = ax.scatter(
        positions["X"][:, 0],
        positions["Z"][:, 0],
        color="#D97732",
        s=24,
        zorder=5,
        label="Water particles",
    )

    ax.axhline(
        0.0,
        color="grey",
        linestyle="--",
        label="Still-water level",
    )

    ax.axhline(
        -wave.depth,
        color="#947454",
        linewidth=3,
        label="Seabed",
    )

    margin = max(
        wave.amplitude * 2.0,
        wave.depth * 0.08,
    )

    horizontal_margin = max(
        float(np.max(trajectories["horizontal_radius"])),
        0.02 * wave.wavelength,
    )

    ax.set(
        xlim=(
            -horizontal_margin,
            2.0 * wave.wavelength + horizontal_margin,
        ),
        ylim=(
            -wave.depth * 1.04,
            margin,
        ),
        xlabel="Horizontal position [m]",
        ylabel="Vertical position [m]",
    )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)
    ax.legend(loc="lower right")

    title = ax.set_title(
        "Fluidmec | First-order particle motion"
    )

    def update(frame):
        """Update particle coordinates and surface elevation."""
        time = times[frame]

        eta = wave.amplitude * np.cos(
            wave.wave_number * x
            - wave.omega * time
            + wave.phase_offset
        )

        surface.set_ydata(eta)

        particles.set_offsets(
            np.column_stack((
                positions["X"][:, frame],
                positions["Z"][:, frame],
            ))
        )

        title.set_text(
            f"Fluidmec | Particle motion | t = {time:.2f} s"
        )

        return surface, particles, title

    animation = animation_module.FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
        cache_frame_data=False,
    )

    return fig, animation
