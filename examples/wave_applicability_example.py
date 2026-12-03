"""High-resolution wave theory applicability diagrams."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm

from fluidmec.waves import (
    assess_wave_applicability,
    breaking_utilisation,
    combined_breaking_height,
    miche_breaking_height,
    miche_breaking_steepness,
    recommend_wave_theory,
    ursell_number,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

BLUE = "#176B9B"
ORANGE = "#D97732"
GREEN = "#20866C"
NAVY = "#15324A"
RED = "#B94343"

THEORY_LABELS = [
    "linear_airy_candidate",
    "stokes_candidate",
    "nonlinear_shallow_water_candidate",
    "cnoidal_long_wave_candidate",
    "higher_order_numerical_candidate",
    "breaking_wave_assessment",
]

THEORY_NAMES = [
    "Airy",
    "Stokes",
    "Nonlinear shallow water",
    "Cnoidal / long wave",
    "Higher-order numerical",
    "Breaking assessment",
]


def main():
    """Generate scientific applicability and breaking diagrams."""
    plt.switch_backend("Agg")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(24, 19),
        layout="constrained",
    )

    fig.suptitle(
        "FLUIDMEC | WAVE THEORY APPLICABILITY\n"
        "Nonlinearity, relative depth and breaking-limit screening",
        fontsize=23,
        fontweight="bold",
        color=NAVY,
    )

    # A. Dimensionless breaking envelopes.
    ax = axes[0, 0]

    relative_depth = np.geomspace(0.001, 2.0, 600)

    # Set L = 1 m to construct dimensionless curves.
    miche = miche_breaking_steepness(1.0, relative_depth)

    depth_limit = 0.78 * relative_depth

    combined = np.minimum(miche, depth_limit)

    ax.loglog(
        relative_depth,
        miche,
        color=BLUE,
        linewidth=2.3,
        label="Miche limit",
    )

    ax.loglog(
        relative_depth,
        depth_limit,
        color=ORANGE,
        linestyle="--",
        label="Depth limit",
    )

    ax.loglog(
        relative_depth,
        combined,
        color=NAVY,
        linewidth=2.8,
        label="Combined limit",
    )

    ax.fill_between(
        relative_depth,
        combined,
        1.0,
        color=RED,
        alpha=0.12,
    )

    ax.set(
        title="A. Breaking-limit envelopes",
        xlabel="Relative depth h/L [-]",
        ylabel="Limiting steepness Hb/L [-]",
        ylim=(0.0005, 0.5),
    )

    ax.legend(fontsize=9)

    # B. Depth regimes and dispersion.
    ax = axes[0, 1]

    kh = 2.0 * np.pi * relative_depth

    ax.semilogx(
        relative_depth,
        np.tanh(kh),
        color=BLUE,
        linewidth=2.5,
    )

    ax.axvspan(
        0.001,
        0.05,
        color="#72C0B0",
        alpha=0.25,
        label="Shallow",
    )

    ax.axvspan(
        0.05,
        0.5,
        color="#438CBA",
        alpha=0.2,
        label="Intermediate",
    )

    ax.axvspan(
        0.5,
        2.0,
        color=NAVY,
        alpha=0.12,
        label="Deep",
    )

    ax.set(
        title="B. Relative depth and dispersion",
        xlabel="Relative depth h/L [-]",
        ylabel="tanh(kh) [-]",
    )

    ax.legend(fontsize=9)

    # Common dimensionless applicability grid.
    depths = np.geomspace(0.005, 2.0, 400)
    steepness = np.geomspace(1e-5, 0.2, 400)

    D, S = np.meshgrid(depths, steepness)

    # L = 1 m: H = H/L and h = h/L numerically.
    UR = ursell_number(S, 1.0, D)

    utilisation = breaking_utilisation(S, 1.0, D)

    # C. Ursell number map.
    ax = axes[0, 2]

    image = ax.pcolormesh(
        D,
        S,
        UR,
        shading="auto",
        cmap="viridis",
        norm=LogNorm(
            vmin=UR.min(),
            vmax=UR.max(),
        ),
    )

    contours = ax.contour(
        D,
        S,
        UR,
        levels=[1.0, 26.0],
        colors="white",
        linewidths=1.4,
    )

    ax.clabel(
        contours,
        fmt={1.0: "Ur = 1", 26.0: "Ur = 26"},
        fontsize=9,
    )

    fig.colorbar(image, ax=ax, label="Ursell number [-]")

    ax.set(
        title="C. Nonlinearity versus dispersion",
        xlabel="Relative depth h/L [-]",
        ylabel="Wave steepness H/L [-]",
        xscale="log",
        yscale="log",
    )

    # D. Candidate wave theory selection.
    ax = axes[1, 0]

    theory = recommend_wave_theory(S, 1.0, D)

    codes = np.zeros(theory.shape, dtype=int)

    for index, label in enumerate(THEORY_LABELS):
        codes[theory == label] = index

    cmap = ListedColormap(
        [
            "#20866C",
            "#438CBA",
            "#9BC7E4",
            "#D5B35B",
            "#D77944",
            "#B94343",
        ]
    )

    norm = BoundaryNorm(
        np.arange(-0.5, 6.5, 1.0),
        cmap.N,
    )

    image = ax.pcolormesh(
        D,
        S,
        codes,
        cmap=cmap,
        norm=norm,
        shading="auto",
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=np.arange(6),
    )

    colorbar.ax.set_yticklabels(THEORY_NAMES, fontsize=8)

    ax.set(
        title="D. Heuristic theory-selection map",
        xlabel="Relative depth h/L [-]",
        ylabel="Wave steepness H/L [-]",
        xscale="log",
        yscale="log",
    )

    # E. Breaking utilisation map.
    ax = axes[1, 1]

    image = ax.pcolormesh(
        D,
        S,
        utilisation,
        shading="auto",
        cmap="RdYlGn_r",
        norm=LogNorm(vmin=0.01, vmax=2.0),
    )

    contours = ax.contour(
        D,
        S,
        utilisation,
        levels=[0.8, 1.0],
        colors=["black", RED],
        linewidths=2,
    )

    ax.clabel(
        contours,
        fmt={0.8: "80%", 1.0: "100%"},
        fontsize=9,
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Breaking utilisation [-]",
    )

    ax.set(
        title="E. Breaking-limit utilisation",
        xlabel="Relative depth h/L [-]",
        ylabel="Wave steepness H/L [-]",
        xscale="log",
        yscale="log",
    )

    # F. Limiting relative wave height.
    ax = axes[1, 2]

    miche_ratio = miche_breaking_height(1.0, relative_depth) / relative_depth

    combined_ratio = combined_breaking_height(1.0, relative_depth) / relative_depth

    ax.semilogx(
        relative_depth,
        miche_ratio,
        color=BLUE,
        linewidth=2,
        label="Miche Hb/h",
    )

    ax.axhline(
        0.78,
        color=ORANGE,
        linestyle="--",
        label="Empirical breaker index",
    )

    ax.semilogx(
        relative_depth,
        combined_ratio,
        color=NAVY,
        linewidth=2.5,
        label="Combined limit",
    )

    ax.set(
        title="F. Limiting relative wave height",
        xlabel="Relative depth h/L [-]",
        ylabel="Limiting wave height Hb/h [-]",
    )

    ax.legend(fontsize=9)

    # G. Water-depth sensitivity at fixed H and T.
    ax = axes[2, 0]

    water_depths = np.geomspace(1.0, 200.0, 400)

    report = assess_wave_applicability(2.0, 8.0, water_depths)

    ax.loglog(
        water_depths,
        report["ursell_number"],
        color=BLUE,
        linewidth=2.5,
        label="Ursell number",
    )

    ax.axhline(
        1.0,
        color=GREEN,
        linestyle="--",
        label="Ur = 1",
    )

    ax.axhline(
        26.0,
        color=ORANGE,
        linestyle="--",
        label="Ur = 26",
    )

    ax.set(
        title="G. Depth sensitivity: H=2 m, T=8 s",
        xlabel="Water depth [m]",
        ylabel="Ursell number [-]",
    )

    ax.legend(fontsize=9)

    # H. Wave-period sensitivity.
    ax = axes[2, 1]

    periods = np.linspace(2.0, 20.0, 400)

    for depth in [5.0, 20.0, 50.0]:
        report = assess_wave_applicability(2.0, periods, depth)

        ax.plot(
            periods,
            report["breaking_utilisation"],
            linewidth=2,
            label=f"h = {depth:g} m",
        )

    ax.axhline(
        1.0,
        color=RED,
        linestyle="--",
        label="Adopted limit",
    )

    ax.axhline(
        0.8,
        color=ORANGE,
        linestyle=":",
        label="Warning threshold",
    )

    ax.set(
        title="H. Period sensitivity: H=2 m",
        xlabel="Wave period [s]",
        ylabel="Breaking utilisation [-]",
    )

    ax.legend(fontsize=9)

    # I. Worked engineering assessment.
    ax = axes[2, 2]
    ax.axis("off")

    report = assess_wave_applicability(2.0, 8.0, 20.0)

    rows = [
        ["Wave height", "2.00 m"],
        ["Wave period", "8.00 s"],
        ["Water depth", "20.00 m"],
        [
            "Wavelength",
            f"{report['wavelength_m']:.3f} m",
        ],
        [
            "Wave steepness",
            f"{report['wave_steepness']:.5f}",
        ],
        [
            "Dimensionless amplitude",
            f"{report['dimensionless_amplitude']:.5f}",
        ],
        [
            "Relative depth",
            f"{report['relative_depth']:.5f}",
        ],
        [
            "Ursell number",
            f"{report['ursell_number']:.3f}",
        ],
        [
            "Miche limit",
            f"{report['miche_breaking_height_m']:.3f} m",
        ],
        [
            "Depth limit",
            f"{report['depth_breaking_height_m']:.3f} m",
        ],
        [
            "Breaking utilisation",
            f"{report['breaking_utilisation']:.2%}",
        ],
        ["Depth regime", report["depth_regime"]],
        [
            "Candidate theory",
            report["recommended_theory"].replace("_", " "),
        ],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=["Parameter", "Result"],
        cellLoc="left",
        colWidths=[0.55, 0.45],
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.7)

    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(
                color="white",
                fontweight="bold",
            )
        elif row % 2 == 0:
            cell.set_facecolor("#EDF4F8")

    ax.set_title(
        "I. Worked engineering assessment",
        fontweight="bold",
    )

    for axis in axes.flat:
        if axis is not axes[2, 2]:
            axis.grid(
                True,
                alpha=0.15,
                which="both",
            )

        axis.title.set_fontweight("bold")

    fig.text(
        0.5,
        0.002,
        "Preliminary screening only. Wavelength uses linear "
        "dispersion. Theory boundaries are heuristic; "
        "breaking limits are approximate.",
        ha="center",
        fontsize=11,
        color=NAVY,
    )

    path = OUTPUT_DIR / "wave_applicability_analysis.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Figure was not generated: {path}")

    print("Fluidmec | Wave Applicability")
    print(f"Saved: {path}")
    print(f"File size: {path.stat().st_size / 1024**2:.2f} MB")

    for name, value in report.items():
        if isinstance(value, float):
            print(f"{name:32s}: {value:.6f}")
        else:
            print(f"{name:32s}: {value}")


if __name__ == "__main__":
    main()
