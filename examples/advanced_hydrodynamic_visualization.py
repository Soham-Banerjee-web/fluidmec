"""Advanced offshore hydrodynamic visualisation example."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from fluidmec.hydrodynamics import (
    directional_load_envelope,
    generate_jacket,
    jacket_load_history,
)
from fluidmec.visualization import (
    animate_jacket_loading,
    hydrodynamic_convergence_data,
    plot_directional_envelope,
    plot_hydrodynamic_dashboard,
    plot_jacket_geometry,
    plot_jacket_loading,
    plot_load_convergence,
    plot_member_force_vectors,
)


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()

    parser.add_argument("--height", type=float, default=2)
    parser.add_argument("--period", type=float, default=8)
    parser.add_argument("--depth", type=float, default=40)
    parser.add_argument("--current", type=float, default=1)
    parser.add_argument("--direction", type=float, default=30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=300)

    args = parser.parse_args()

    output = Path("outputs/lesson34")
    output.mkdir(parents=True, exist_ok=True)

    jacket = generate_jacket(
        args.depth,
        30,
        30,
        bays=2,
        column_diameter=4,
        horizontal_diameter=1.5,
        brace_diameter=2,
        bracing="x",
    )

    samples = 64 if args.quick else 256
    points = 8 if args.quick else 33

    parameters = {
        "wave_height": args.height,
        "period": args.period,
        "current_velocity": args.current,
        "density": 1025,
        "drag_coefficient": 1,
        "inertia_coefficient": 2,
    }

    print("=== FLUIDMEC OFFSHORE HYDRODYNAMICS ===")
    print("Members:", len(jacket["members"]))
    print("Groups:", jacket["counts"])

    print("\n[1/6] Calculating load histories...")

    time = np.linspace(0, args.period, samples, endpoint=False)

    result = jacket_load_history(
        jacket,
        time=time,
        wave_direction=args.direction,
        points=points,
        **parameters,
    )

    print(
        "Peak base shear:",
        np.max(result["base_shear"]) / 1e6,
        "MN",
    )

    print(
        "Peak overturning:",
        np.max(result["overturning"]) / 1e6,
        "MN m",
    )

    print("\n[2/6] Calculating directional envelope...")

    members = [
        {key: value for key, value in member.items() if key != "node_ids"}
        for member in jacket["members"]
    ]

    envelope = directional_load_envelope(
        members,
        np.arange(0, 360, 45 if args.quick else 10),
        depth=args.depth,
        reference=jacket["reference"],
        samples=samples,
        points=points,
        refine=not args.quick,
        **parameters,
    )

    print("\n[3/6] Calculating numerical convergence...")

    convergence = hydrodynamic_convergence_data(
        jacket,
        spatial_points=((4, 8, 16) if args.quick else (4, 8, 16, 32, 64)),
        temporal_samples=((16, 32, 64) if args.quick else (16, 32, 64, 128, 256, 512)),
        reference_points=32 if args.quick else 128,
        reference_samples=128 if args.quick else 1024,
        wave_direction=args.direction,
        **parameters,
    )

    print("\n[4/6] Generating engineering figures...")

    def save(fig, name, formats=("png",)):
        for extension in formats:
            path = output / f"{name}.{extension}"

            fig.savefig(
                path,
                dpi=args.dpi,
                bbox_inches="tight",
            )

            print("Saved:", path)

        plt.close(fig)

    fig, _ = plot_hydrodynamic_dashboard(
        jacket,
        result,
        envelope=envelope,
        convergence=convergence,
    )

    save(
        fig,
        "hydrodynamic_dashboard",
        ("png", "pdf", "svg"),
    )

    save(
        plot_jacket_geometry(jacket)[0],
        "jacket_geometry",
    )

    save(
        plot_jacket_loading(jacket, result)[0],
        "jacket_member_loading",
    )

    save(
        plot_member_force_vectors(jacket, result)[0],
        "member_force_vectors",
    )

    for quantity in ("base_shear", "overturning"):
        save(
            plot_directional_envelope(
                envelope,
                quantity=quantity,
            )[0],
            f"directional_{quantity}",
        )

    for study in ("spatial", "temporal"):
        save(
            plot_load_convergence(
                convergence,
                study=study,
            )[0],
            f"{study}_convergence",
        )

    print("\n[5/6] Exporting numerical data...")

    np.savetxt(
        output / "global_load_history.csv",
        np.column_stack(
            [
                time,
                result["total"]["total_force"],
                result["total"]["total_moment"],
                result["base_shear"],
                result["overturning"],
            ]
        ),
        delimiter=",",
        header=("time_s,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm,base_shear_N,overturning_Nm"),
        comments="",
    )

    np.savetxt(
        output / "directional_envelope.csv",
        np.column_stack(
            [
                envelope["directions"],
                envelope["peaks"]["base_shear"],
                envelope["peaks"]["overturning"],
            ]
        ),
        delimiter=",",
        header=("direction_deg,peak_base_shear_N,peak_overturning_Nm"),
        comments="",
    )

    for study in ("spatial", "temporal"):
        data = convergence[study]

        np.savetxt(
            output / f"{study}_convergence.csv",
            np.column_stack(
                [
                    data["resolution"],
                    data["base_shear"],
                    data["overturning"],
                    data["error_percent"],
                ]
            ),
            delimiter=",",
            header=(
                "resolution,base_shear_N,"
                "overturning_Nm,"
                "shear_error_percent,"
                "moment_error_percent"
            ),
            comments="",
        )

    print("\n[6/6] Animation...")

    if args.animate:
        fig, movie = animate_jacket_loading(
            jacket,
            result,
            wave_height=args.height,
            period=args.period,
            wave_direction=args.direction,
            frames=args.frames,
            fps=args.fps,
        )

        path = output / "dynamic_jacket_loading.gif"

        movie.save(
            path,
            writer="pillow",
            fps=args.fps,
            dpi=100,
        )

        plt.close(fig)

        print("Saved:", path)

    else:
        print("Animation skipped.")

    print("\n=== COMPLETE ===")
    print("Output directory:", output.resolve())


if __name__ == "__main__":
    main()
