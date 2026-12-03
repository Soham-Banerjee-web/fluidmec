"""Analytical verification of offshore jacket geometry."""

import numpy as np
import pytest

from fluidmec.hydrodynamics import (
    generate_jacket,
    generate_jacket_members,
    generate_jacket_nodes,
    jacket_connectivity,
    jacket_is_connected,
    jacket_level_nodes,
    jacket_load_history,
    jacket_member_counts,
    jacket_member_lengths,
    peak_group_contributions,
    validate_jacket_members,
)


@pytest.mark.parametrize("width", [10, 20, 30, 50])
@pytest.mark.parametrize("length", [10, 30, 60])
@pytest.mark.parametrize("elevation", [-40, -20, 0])
def test_level_geometry(width, length, elevation):
    nodes = jacket_level_nodes(width, length, elevation)

    assert nodes.shape == (4, 3)
    assert np.ptp(nodes[:, 0]) == pytest.approx(width)
    assert np.ptp(nodes[:, 1]) == pytest.approx(length)

    np.testing.assert_allclose(nodes[:, 2], elevation)


@pytest.mark.parametrize("bays", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("depth", [10, 40, 100])
def test_node_count_and_elevation(bays, depth):
    nodes = generate_jacket_nodes(depth, 30, 30, bays=bays)

    assert len(nodes) == 4 * (bays + 1)
    assert nodes[:, 2].min() == pytest.approx(-depth)
    assert nodes[:, 2].max() == pytest.approx(0)


@pytest.mark.parametrize("top", [10, 15, 20, 25, 30])
@pytest.mark.parametrize("bays", [1, 2, 4])
def test_tapered_geometry(top, bays):
    nodes = generate_jacket_nodes(
        40,
        30,
        30,
        top_width=top,
        top_length=top,
        bays=bays,
    )

    assert np.ptp(nodes[:4, 0]) == pytest.approx(30)
    assert np.ptp(nodes[-4:, 0]) == pytest.approx(top)


@pytest.mark.parametrize("bays", [1, 2, 3, 4, 5])
@pytest.mark.parametrize(
    "bracing, multiplier",
    [("none", 0), ("single", 4), ("x", 8)],
)
def test_member_counts(bays, bracing, multiplier):
    jacket = generate_jacket(40, 30, 30, bays=bays, bracing=bracing)

    counts = jacket_member_counts(jacket["members"])

    assert counts["Columns"] == 4 * bays
    assert counts["Horizontals"] == 4 * (bays + 1)
    assert counts.get("Diagonals", 0) == multiplier * bays


@pytest.mark.parametrize("depth", [20, 40, 60])
@pytest.mark.parametrize("width", [10, 20, 30])
@pytest.mark.parametrize("bays", [1, 2, 4])
def test_analytical_member_lengths(depth, width, bays):
    jacket = generate_jacket(depth, width, width, bays=bays)

    lengths = jacket_member_lengths(jacket["members"])

    assert lengths["Columns"] == pytest.approx(4 * depth)

    assert lengths["Horizontals"] == pytest.approx(4 * width * (bays + 1))

    expected = 8 * bays * np.hypot(width, depth / bays)

    assert lengths["Diagonals"] == pytest.approx(expected)


@pytest.mark.parametrize("bays", [1, 2, 3, 4])
@pytest.mark.parametrize("bracing", ["none", "single", "x"])
def test_connected_jacket(bays, bracing):
    jacket = generate_jacket(40, 30, 30, bays=bays, bracing=bracing)

    assert jacket_is_connected(jacket["members"])

    graph = jacket_connectivity(jacket["members"])

    assert len(graph) == 4 * (bays + 1)


def test_disconnected_geometry():
    members = [
        {
            "name": "A",
            "start": [0, 0, 0],
            "end": [0, 0, 1],
            "diameter": 1,
        },
        {
            "name": "B",
            "start": [10, 0, 0],
            "end": [10, 0, 1],
            "diameter": 1,
        },
    ]

    assert not jacket_is_connected(members)


def test_duplicate_member_name():
    members = generate_jacket(40, 30, 30)["members"]

    with pytest.raises(ValueError, match="Duplicate member name"):
        validate_jacket_members([members[0], members[0]])


def test_duplicate_reversed_geometry():
    member = generate_jacket(40, 30, 30)["members"][0]

    reverse = {
        **member,
        "name": "Reversed",
        "start": member["end"],
        "end": member["start"],
    }

    with pytest.raises(ValueError, match="Duplicate member geometry"):
        validate_jacket_members([member, reverse])


@pytest.mark.parametrize("bays", [0, -1, 1.5, True])
def test_invalid_bays(bays):
    with pytest.raises(ValueError):
        generate_jacket_nodes(40, 30, 30, bays=bays)


@pytest.mark.parametrize("depth", [0, -1, np.inf, np.nan])
def test_invalid_depth(depth):
    with pytest.raises(ValueError):
        generate_jacket(depth, 30, 30)


def test_invalid_bracing():
    nodes = generate_jacket_nodes(40, 30, 30)

    with pytest.raises(ValueError):
        generate_jacket_members(
            nodes,
            column_diameter=4,
            horizontal_diameter=1.5,
            brace_diameter=2,
            bracing="invalid",
        )


def test_simultaneous_group_contributions():
    groups = {
        "Columns": [[3, 0, 0], [0, 4, 0]],
        "Horizontals": [[1, 0, 0], [0, -1, 0]],
        "Diagonals": [[0, 0, 0], [0, 2, 0]],
    }

    result = peak_group_contributions(groups)

    assert result["index"] == 1
    assert result["peak"] == pytest.approx(5)

    assert result["percentages"]["Columns"] == pytest.approx(80)
    assert result["percentages"]["Horizontals"] == pytest.approx(-20)
    assert result["percentages"]["Diagonals"] == pytest.approx(40)

    assert sum(result["percentages"].values()) == pytest.approx(100)


def test_zero_overturning():
    result = peak_group_contributions(
        {
            "Columns": np.zeros((10, 3)),
            "Diagonals": np.zeros((10, 3)),
        }
    )

    assert result["peak"] == 0
    assert sum(result["percentages"].values()) == 0


@pytest.mark.parametrize("velocity", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("depth", [20.0, 40.0])
def test_uniform_current_column_load(velocity, depth):
    jacket = generate_jacket(depth, 30, 30)

    # Test column loading while preserving connectivity.
    members = [
        {
            **member,
            "drag_coefficient": (1.0 if member["group"] == "Columns" else 0.0),
            "inertia_coefficient": 0.0,
        }
        for member in jacket["members"]
    ]

    jacket = {**jacket, "members": members}

    result = jacket_load_history(
        jacket,
        time=np.linspace(0, 8, 9),
        wave_height=0.0,
        period=8.0,
        current_velocity=velocity,
        density=1025.0,
        points=16,
    )

    distributed = 0.5 * 1025 * 4 * velocity**2

    expected_force = 4 * distributed * depth
    expected_moment = 4 * distributed * depth**2 / 2

    np.testing.assert_allclose(
        result["total"]["total_force"][:, 0],
        expected_force,
        rtol=1e-10,
    )

    np.testing.assert_allclose(
        result["total"]["total_moment"][:, 1],
        expected_moment,
        rtol=1e-10,
    )
