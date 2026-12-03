
"""Optional plotting dependencies for Fluidmec."""


def get_pyplot():
    """Load Matplotlib only when a plotting function is called.

    Returns
    -------
    module
        Matplotlib pyplot module.

    Raises
    ------
    ImportError
        If Matplotlib is unavailable.

    Notes
    -----
    Fluidmec does not change the user's Matplotlib backend.
    Headless applications should select Agg before plotting.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Visualisation requires Matplotlib. Install it with "
            'pip install "fluidmec[visualization]".'
        ) from exc

    return plt


def get_animation():
    """Load the optional Matplotlib animation module."""
    try:
        from matplotlib import animation
    except ImportError as exc:
        raise ImportError(
            "Animation requires Matplotlib. Install "
            'fluidmec[visualization].'
        ) from exc

    return animation
