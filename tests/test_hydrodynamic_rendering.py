"""Integration and rendering tests for offshore visualisation."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    directional_load_envelope,
    generate_jacket,
    jacket_load_history,
)
from fluidmec.visualization import (
    animate_jacket_loading,
    hydrodynamic_convergence_data,
    plot_directional_envelope,
    plot_group_contributions,
    plot_hydrodynamic_dashboard,
    plot_jacket_geometry,
    plot_jacket_loading,
    plot_load_convergence,
    plot_member_force_vectors,
    plot_structure_load_history,
)


@pytest.fixture(scope="module")
def jacket():
    return generate_jacket(
        depth=20,
        base_width=10,
        base_length=10,
        bays=1,
        column_diameter=2,
        horizontal_diameter=1,
        brace_diameter=0.8,
    )


@pytest.fixture(scope="module")
def parameters():
    return {
        "wave_height": 1.0,
        "period": 6.0,
        "current_velocity": 0.5,
        "wave_direction": 30.0,
    }


@pytest.fixture(scope="module")
def result(jacket, parameters):
    return jacket_load_history(
        jacket,
        time=np.linspace(0, 6, 16, endpoint=False),
        points=8,
        **parameters,
    )


@pytest.fixture(scope="module")
def envelope(jacket, parameters):
    members = [
        {key: value for key, value in member.items() if key != "node_ids"}
        for member in jacket["members"]
    ]

    options = dict(parameters)
    options.pop("wave_direction")

    return directional_load_envelope(
        members,
        [0, 90, 180, 270],
        depth=jacket["depth"],
        reference=jacket["reference"],
        samples=16,
        points=8,
        refine=False,
        **options,
    )


@pytest.fixture(scope="module")
def convergence(jacket, parameters):
    return hydrodynamic_convergence_data(
        jacket,
        spatial_points=(4, 8),
        temporal_samples=(8, 16),
        reference_points=16,
        reference_samples=32,
        **parameters,
    )


@pytest.fixture
def plt():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as pyplot

    yield pyplot

    pyplot.close("all")


def test_convergence_reference(convergence):
    reference = convergence["reference"]

    assert reference["points"] == 16
    assert reference["samples"] == 32
    assert reference["base_shear"] > 0
    assert reference["overturning"] > 0


@pytest.mark.parametrize("study", ["spatial", "temporal"])
def test_convergence_data(convergence, study):
    data = convergence[study]

    assert len(data["resolution"]) == 2
    assert np.all(np.isfinite(data["base_shear"]))
    assert np.all(np.isfinite(data["overturning"]))
    assert np.all(data["base_shear"] >= 0)
    assert np.all(data["overturning"] >= 0)

    errors = data["error_percent"]

    assert errors.shape == (2, 2)
    assert np.all(np.isfinite(errors))
    assert np.all(errors >= 0)

    reference = convergence["reference"]

    expected = (
        100
        * np.abs(
            np.column_stack(
                [
                    data["base_shear"],
                    data["overturning"],
                ]
            )
            - [
                reference["base_shear"],
                reference["overturning"],
            ]
        )
        / [
            reference["base_shear"],
            reference["overturning"],
        ]
    )

    np.testing.assert_allclose(errors, expected)


@pytest.mark.parametrize("extension", ["png", "pdf", "svg"])
def test_geometry_export(jacket, plt, tmp_path, extension):
    fig, ax = plot_jacket_geometry(jacket)

    assert ax.name == "3d"
    assert len(ax.lines) + len(ax.collections) > 0

    path = tmp_path / f"geometry.{extension}"

    fig.savefig(path, dpi=60)

    assert path.exists()
    assert path.stat().st_size > 0


@pytest.mark.parametrize("frame", [None, 0, 5, 15])
@pytest.mark.parametrize("cmap", ["viridis", "plasma"])
def test_member_loading(jacket, result, plt, frame, cmap):
    fig, ax = plot_jacket_loading(
        jacket,
        result,
        frame=frame,
        cmap=cmap,
    )

    fig.canvas.draw()

    assert ax.name == "3d"
    assert len(ax.lines) + len(ax.collections) > 0


@pytest.mark.parametrize("frame", [0, 5, None])
def test_member_force_vectors(jacket, result, plt, frame):
    fig, ax = plot_member_force_vectors(
        jacket,
        result,
        frame=frame,
    )

    fig.canvas.draw()

    assert ax.name == "3d"
    assert len(ax.collections) > 0


@pytest.mark.parametrize(
    "quantity",
    [
        "base_shear",
        "overturning",
        "vertical_force",
        "torsion",
    ],
)
def test_global_load_history(result, plt, quantity):
    fig, ax = plot_structure_load_history(
        result,
        quantity=quantity,
    )

    fig.canvas.draw()

    assert len(ax.lines) > 0

    np.testing.assert_allclose(
        ax.lines[0].get_xdata(),
        result["time"],
    )

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        result[quantity] / 1e6,
    )


def test_group_contributions(result, plt):
    fig, ax = plot_group_contributions(result)

    fig.canvas.draw()

    assert len(ax.patches) == len(result["groups"])

    peak_index = np.argmax(result["overturning"])

    moment = result["total"]["total_moment"][peak_index, :2]
    magnitude = np.linalg.norm(moment)
    direction = moment / magnitude

    expected = [
        np.dot(
            group["total_moment"][peak_index, :2],
            direction,
        )
        / 1e6
        for group in result["groups"].values()
    ]

    actual = [patch.get_height() for patch in ax.patches]

    np.testing.assert_allclose(
        sorted(actual),
        sorted(expected),
    )

    np.testing.assert_allclose(
        sum(actual),
        magnitude / 1e6,
    )


@pytest.mark.parametrize("quantity", ["base_shear", "overturning"])
@pytest.mark.parametrize("close", [True, False])
def test_directional_envelope(envelope, plt, quantity, close):
    fig, ax = plot_directional_envelope(
        envelope,
        quantity=quantity,
        close=close,
    )

    fig.canvas.draw()

    assert ax.name == "polar"

    angles = ax.lines[0].get_xdata()
    values = ax.lines[0].get_ydata()

    expected_size = len(envelope["directions"]) + int(close)

    assert len(angles) == expected_size
    assert len(values) == expected_size

    np.testing.assert_allclose(
        values[: len(envelope["directions"])],
        envelope["peaks"][quantity] / 1e6,
    )

    if close:
        np.testing.assert_allclose(values[0], values[-1])


@pytest.mark.parametrize("study", ["spatial", "temporal"])
def test_convergence_plot(convergence, plt, study):
    fig, ax = plot_load_convergence(
        convergence,
        study=study,
    )

    fig.canvas.draw()

    assert len(ax.lines) >= 2


@pytest.mark.parametrize("include_envelope", [True, False])
@pytest.mark.parametrize("include_convergence", [True, False])
def test_dashboard(
    jacket,
    result,
    envelope,
    convergence,
    plt,
    tmp_path,
    include_envelope,
    include_convergence,
):
    fig, axes = plot_hydrodynamic_dashboard(
        jacket,
        result,
        envelope=envelope if include_envelope else None,
        convergence=convergence if include_convergence else None,
    )

    assert len(axes) == 6

    path = tmp_path / "dashboard.png"

    fig.savefig(path, dpi=50)

    assert path.exists()
    assert path.stat().st_size > 0


@pytest.mark.parametrize("rotate", [True, False])
def test_animation_export(jacket, result, plt, tmp_path, rotate):
    pytest.importorskip("PIL")

    from PIL import Image

    fig, movie = animate_jacket_loading(
        jacket,
        result,
        wave_height=1,
        period=6,
        wave_direction=30,
        frames=3,
        fps=3,
        rotate=rotate,
    )

    path = tmp_path / "jacket.gif"

    movie.save(
        path,
        writer="pillow",
        fps=3,
        dpi=40,
    )

    assert path.exists()
    assert path.stat().st_size > 0

    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames == 3
        assert image.width > 0
        assert image.height > 0


@pytest.mark.parametrize("frame", [-1, 16, 100])
def test_invalid_frame(jacket, result, plt, frame):
    with pytest.raises((ValueError, IndexError)):
        plot_jacket_loading(
            jacket,
            result,
            frame=frame,
        )


def test_invalid_load_quantity(result, plt):
    with pytest.raises(ValueError):
        plot_structure_load_history(
            result,
            quantity="invalid",
        )


def test_invalid_envelope_quantity(envelope, plt):
    with pytest.raises(ValueError):
        plot_directional_envelope(
            envelope,
            quantity="invalid",
        )


def test_invalid_convergence_study(convergence, plt):
    with pytest.raises(ValueError):
        plot_load_convergence(
            convergence,
            study="invalid",
        )


@pytest.mark.parametrize("fraction", [0, -1])
def test_invalid_arrow_fraction(jacket, result, plt, fraction):
    with pytest.raises(ValueError):
        plot_member_force_vectors(
            jacket,
            result,
            arrow_fraction=fraction,
        )


@pytest.mark.parametrize("points", [(0,), (1,), (-4,)])
def test_invalid_spatial_resolution(jacket, parameters, points):
    with pytest.raises(ValueError):
        hydrodynamic_convergence_data(
            jacket,
            spatial_points=points,
            temporal_samples=(8,),
            reference_points=16,
            reference_samples=32,
            **parameters,
        )


def test_insufficient_reference_resolution(jacket, parameters):
    with pytest.raises(ValueError):
        hydrodynamic_convergence_data(
            jacket,
            spatial_points=(4, 16),
            temporal_samples=(8,),
            reference_points=8,
            reference_samples=32,
            **parameters,
        )


def test_zero_wave_and_current_convergence(jacket):
    data = hydrodynamic_convergence_data(
        jacket,
        wave_height=0,
        period=6,
        current_velocity=0,
        spatial_points=(4, 8),
        temporal_samples=(8, 16),
        reference_points=16,
        reference_samples=32,
    )

    for study in ("spatial", "temporal"):
        np.testing.assert_array_equal(
            data[study]["base_shear"],
            0,
        )

        np.testing.assert_array_equal(
            data[study]["overturning"],
            0,
        )

        np.testing.assert_array_equal(
            data[study]["error_percent"],
            0,
        )
