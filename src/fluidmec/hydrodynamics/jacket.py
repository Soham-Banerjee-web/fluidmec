"""Parametric offshore jacket geometry and load analysis."""

from collections import Counter, defaultdict

import numpy as np

from fluidmec.core._validation import (
    as_float_array,
    validate_positive,
)

from .orientation import member_length
from .phase_loading import structure_load_history


def _positive(value, name):
    result = validate_positive(value, name)

    if np.ndim(result) != 0:
        raise ValueError(f"{name} must be scalar.")

    return float(result)


def jacket_level_nodes(
    width,
    length,
    elevation,
):
    """Return four rectangular level nodes in metres."""
    width = _positive(width, "Width")
    length = _positive(length, "Length")

    z = as_float_array(elevation, "Elevation")

    if z.ndim != 0:
        raise ValueError("Elevation must be scalar.")

    return np.array(
        [
            [-width / 2, -length / 2, float(z)],
            [width / 2, -length / 2, float(z)],
            [width / 2, length / 2, float(z)],
            [-width / 2, length / 2, float(z)],
        ]
    )


def generate_jacket_nodes(
    depth,
    base_width,
    base_length,
    *,
    top_width=None,
    top_length=None,
    bays=2,
):
    """Generate linearly tapered jacket nodes."""
    depth = _positive(depth, "Depth")
    bw = _positive(base_width, "Base width")
    bl = _positive(base_length, "Base length")

    tw = bw if top_width is None else _positive(top_width, "Top width")

    tl = bl if top_length is None else _positive(top_length, "Top length")

    if isinstance(bays, bool) or not isinstance(bays, (int, np.integer)) or bays < 1:
        raise ValueError("Bays must be a positive integer.")

    nodes = []

    for q in np.linspace(0, 1, bays + 1):
        nodes.append(
            jacket_level_nodes(
                bw + q * (tw - bw),
                bl + q * (tl - bl),
                -depth + q * depth,
            )
        )

    return np.concatenate(nodes, axis=0)


def generate_jacket_members(
    nodes,
    *,
    column_diameter,
    horizontal_diameter,
    brace_diameter,
    bracing="x",
):
    """Generate cylindrical jacket members.

    Parameters
    ----------
    nodes : array_like
        Four ordered nodes per structural level.
    bracing : str
        'single', 'x', or 'none'.

    Notes
    -----
    Crossing braces are not split into connected joints.
    Geometry represents hydrodynamic member centrelines.
    """
    nodes = as_float_array(nodes, "Nodes")

    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 8 or len(nodes) % 4 != 0:
        raise ValueError("Nodes must contain four points per level.")

    if bracing not in {"single", "x", "none"}:
        raise ValueError("Unsupported bracing configuration.")

    dc = _positive(column_diameter, "Column diameter")
    dh = _positive(horizontal_diameter, "Horizontal diameter")
    db = _positive(brace_diameter, "Brace diameter")

    levels = len(nodes) // 4
    members = []

    def add(a, b, diameter, group):
        members.append(
            {
                "name": f"M{len(members) + 1:03d}",
                "group": group,
                "start": nodes[a].copy(),
                "end": nodes[b].copy(),
                "diameter": diameter,
                "node_ids": (a, b),
            }
        )

    for level in range(levels):
        offset = 4 * level

        for i in range(4):
            j = (i + 1) % 4

            add(
                offset + i,
                offset + j,
                dh,
                "Horizontals",
            )

    for bay in range(levels - 1):
        lower = 4 * bay
        upper = lower + 4

        for i in range(4):
            j = (i + 1) % 4

            add(
                lower + i,
                upper + i,
                dc,
                "Columns",
            )

            if bracing != "none":
                add(
                    lower + i,
                    upper + j,
                    db,
                    "Diagonals",
                )

            if bracing == "x":
                add(
                    lower + j,
                    upper + i,
                    db,
                    "Diagonals",
                )

    validate_jacket_members(members)

    return members


def validate_jacket_members(members):
    """Reject duplicate names, geometry and invalid members."""
    if not members:
        raise ValueError("Members cannot be empty.")

    names = set()
    edges = set()

    for member in members:
        name = member["name"]

        if name in names:
            raise ValueError("Duplicate member name.")

        names.add(name)

        a = as_float_array(member["start"], "Start")
        b = as_float_array(member["end"], "End")

        if a.shape != (3,) or b.shape != (3,):
            raise ValueError("Member endpoints must have shape (3,).")

        length = float(member_length(a, b))

        if not np.isfinite(length) or length <= 0:
            raise ValueError("Invalid member length.")

        edge = tuple(sorted((tuple(a), tuple(b))))

        if edge in edges:
            raise ValueError("Duplicate member geometry.")

        edges.add(edge)

        _positive(member["diameter"], "Diameter")

    return True


def jacket_member_counts(members):
    """Count structural members by group."""
    validate_jacket_members(members)

    return dict(Counter(member["group"] for member in members))


def jacket_member_lengths(members):
    """Return total centreline length by member group."""
    validate_jacket_members(members)

    totals = defaultdict(float)

    for member in members:
        totals[member["group"]] += float(
            member_length(
                member["start"],
                member["end"],
            )
        )

    return dict(totals)


def jacket_connectivity(members):
    """Return exact-coordinate endpoint connectivity."""
    validate_jacket_members(members)

    graph = defaultdict(set)

    for member in members:
        a = tuple(member["start"])
        b = tuple(member["end"])

        graph[a].add(b)
        graph[b].add(a)

    return dict(graph)


def jacket_is_connected(members):
    """Determine whether all endpoints form one graph."""
    graph = jacket_connectivity(members)

    first = next(iter(graph))
    visited = set()
    pending = [first]

    while pending:
        node = pending.pop()

        if node not in visited:
            visited.add(node)
            pending.extend(graph[node] - visited)

    return len(visited) == len(graph)


def generate_jacket(
    depth,
    base_width,
    base_length,
    *,
    top_width=None,
    top_length=None,
    bays=2,
    column_diameter=4.0,
    horizontal_diameter=1.5,
    brace_diameter=2.0,
    bracing="x",
):
    """Generate complete jacket geometry and metadata."""
    nodes = generate_jacket_nodes(
        depth,
        base_width,
        base_length,
        top_width=top_width,
        top_length=top_length,
        bays=bays,
    )

    members = generate_jacket_members(
        nodes,
        column_diameter=column_diameter,
        horizontal_diameter=horizontal_diameter,
        brace_diameter=brace_diameter,
        bracing=bracing,
    )

    return {
        "nodes": nodes,
        "members": members,
        "depth": float(depth),
        "reference": np.array([0.0, 0.0, -depth]),
        "counts": jacket_member_counts(members),
        "lengths": jacket_member_lengths(members),
    }


def jacket_load_history(jacket, **parameters):
    """Evaluate simultaneous hydrodynamic jacket loads.

    Geometry metadata is excluded from the member dictionaries
    passed to the structural hydrodynamic solver.
    """
    members = jacket["members"]

    validate_jacket_members(members)

    if not jacket_is_connected(members):
        raise ValueError("Jacket geometry is disconnected.")

    # Remove geometry-only metadata without modifying
    # the original jacket member dictionaries.
    solver_members = [
        {key: value for key, value in member.items() if key != "node_ids"}
        for member in members
    ]

    options = {
        "depth": jacket["depth"],
        "reference": jacket["reference"],
        **parameters,
    }

    return structure_load_history(
        solver_members,
        **options,
    )

    return structure_load_history(
        members,
        **options,
    )


def peak_group_contributions(group_moments):
    """Evaluate signed group contributions at global peak.

    Parameters
    ----------
    group_moments : dict
        Group names mapped to arrays of shape (nt, 3).
        All histories must share the same time grid.

    Returns
    -------
    dict
        Peak index, moment magnitude, signed contributions
        and percentage contributions.
    """
    if not group_moments:
        raise ValueError("Group moments cannot be empty.")

    arrays = {
        name: as_float_array(values, name) for name, values in group_moments.items()
    }

    shapes = {values.shape for values in arrays.values()}

    if len(shapes) != 1:
        raise ValueError("Moment histories must share a shape.")

    shape = next(iter(shapes))

    if len(shape) != 2 or shape[1] != 3 or shape[0] == 0:
        raise ValueError("Expected nonempty (nt, 3) histories.")

    total = np.sum(list(arrays.values()), axis=0)

    magnitude = np.hypot(total[:, 0], total[:, 1])

    index = int(np.argmax(magnitude))
    peak = float(magnitude[index])

    if peak == 0:
        contributions = dict.fromkeys(arrays, 0.0)
        percentages = dict.fromkeys(arrays, 0.0)
    else:
        direction = total[index, :2] / peak

        contributions = {
            name: float(values[index, :2] @ direction)
            for name, values in arrays.items()
        }

        percentages = {
            name: 100 * value / peak for name, value in contributions.items()
        }

    return {
        "index": index,
        "peak": peak,
        "contributions": contributions,
        "percentages": percentages,
    }
