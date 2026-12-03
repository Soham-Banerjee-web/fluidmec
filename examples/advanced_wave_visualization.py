
"""Generate high-resolution Fluidmec wave visualisations."""

import argparse
from pathlib import Path

from fluidmec.visualization import (
    RegularWave,
    animate_particle_orbits,
    plot_acceleration_field,
    plot_directional_surface,
    plot_energy_transport,
    plot_particle_orbits,
    plot_pressure_field,
    plot_surface_elevation,
    plot_velocity_field,
    plot_wave_applicability,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "lesson24"


def save_figure(fig, path, dpi=300):
    """Save and verify a generated scientific figure."""
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(
            f"Figure generation failed: {path}"
        )

    print(f"Saved: {path}")
    print(
        f"Size: {path.stat().st_size / 1024**2:.2f} MB"
    )


def main():
    """Generate the dashboard and optional orbital animation."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--animate",
        action="store_true",
        help="Generate particle orbital GIF.",
    )

    parser.add_argument(
        "--individual",
        action="store_true",
        help="Save individual scientific plots.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Static figure resolution.",
    )

    args = parser.parse_args()

    if args.dpi <= 0:
        parser.error("DPI must be positive.")

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    wave = RegularWave(
        wave_height=2.0,
        period=8.0,
        depth=20.0,
        density=1025.0,
    )

    fig = plt.figure(
        figsize=(27, 21),
        layout="constrained",
    )

    fig.suptitle(
        "FLUIDMEC | ADVANCED WAVE VISUALISATION\n"
        "Linear regular waves — H = 2 m, T = 8 s, h = 20 m",
        fontsize=24,
        fontweight="bold",
        color="#15324A",
    )

    axes = []

    for index in range(1, 10):
        if index == 7:
            ax = fig.add_subplot(
                3, 3, index,
                projection="3d",
            )
        else:
            ax = fig.add_subplot(3, 3, index)

        axes.append(ax)

    plot_surface_elevation(
        wave, ax=axes[0]
    )

    plot_velocity_field(
        wave, ax=axes[1]
    )

    plot_acceleration_field(
        wave, ax=axes[2]
    )

    plot_pressure_field(
        wave,
        component="dynamic",
        ax=axes[3],
    )

    plot_pressure_field(
        wave,
        component="hydrostatic",
        ax=axes[4],
    )

    plot_particle_orbits(
        wave, ax=axes[5]
    )

    plot_directional_surface(
        wave,
        direction_deg=35.0,
        ax=axes[6],
    )

    plot_energy_transport(
        wave, ax=axes[7]
    )

    plot_wave_applicability(
        wave, ax=axes[8]
    )

    for index, ax in enumerate(axes):
        prefix = chr(ord("A") + index)

        ax.set_title(
            f"{prefix}. {ax.get_title()}",
            fontsize=12,
            fontweight="bold",
        )

    save_figure(
        fig,
        OUTPUT_DIR / "advanced_wave_dashboard.png",
        dpi=args.dpi,
    )

    plt.close(fig)

    if args.individual:
        plots = [
            ("surface_elevation", plot_surface_elevation, {}),
            ("velocity_field", plot_velocity_field, {}),
            ("acceleration_field", plot_acceleration_field, {}),
            (
                "dynamic_pressure",
                plot_pressure_field,
                {"component": "dynamic"},
            ),
            (
                "hydrostatic_pressure",
                plot_pressure_field,
                {"component": "hydrostatic"},
            ),
            (
                "gauge_pressure",
                plot_pressure_field,
                {"component": "gauge"},
            ),
            ("particle_orbits", plot_particle_orbits, {}),
            (
                "directional_surface",
                plot_directional_surface,
                {"direction_deg": 35.0},
            ),
            ("energy_transport", plot_energy_transport, {}),
            ("wave_applicability", plot_wave_applicability, {}),
        ]

        for name, function, kwargs in plots:
            figure, _ = function(wave, **kwargs)

            save_figure(
                figure,
                OUTPUT_DIR / f"{name}.png",
                dpi=args.dpi,
            )

            plt.close(figure)

    if args.animate:
        from matplotlib.animation import PillowWriter

        figure, animation = animate_particle_orbits(
            wave,
            frames=120,
            fps=20,
            periods=1,
        )

        path = OUTPUT_DIR / "particle_orbital_motion.gif"

        animation.save(
            path,
            writer=PillowWriter(fps=20),
            dpi=120,
        )

        plt.close(figure)

        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(
                "Orbital animation generation failed."
            )

        print(f"Saved animation: {path}")

    print("\nScientific benchmark")
    print(f"Wave number: {wave.wave_number:.8f} rad/m")
    print(f"Wavelength: {wave.wavelength:.4f} m")
    print(f"Phase velocity: {wave.phase_velocity:.4f} m/s")
    print(f"Group velocity: {wave.group_velocity:.4f} m/s")
    print(f"Energy density: {wave.energy_density:.4f} J/m²")
    print(f"Energy flux: {wave.energy_flux / 1000:.4f} kW/m")


if __name__ == "__main__":
    main()
