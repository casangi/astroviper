"""Checks of the numerical values that a user or a caller supplies."""


def require_finite_real(name, value, *, positive=False, scalar=False):
    """Check real numerical values without coercing configuration values.

    Parameters
    ----------
    name : str
        Parameter label included in errors.
    value : array-like
        Nonempty finite real values; unit-bearing quantities are rejected.
    positive : bool, optional
        Require every value to be strictly positive.
    scalar : bool, optional
        Require a zero-dimensional value.

    Returns
    -------
    numpy.ndarray
        Validated NumPy view/conversion of the value, without coercing its dtype
        or changing the caller input.

    Raises
    ------
    TypeError
        The input is non-real, unit-bearing, or nonscalar when a scalar is required.
    ValueError
        The input is empty, non-finite, or fails the requested positivity condition.
    """
    import numpy as np

    if hasattr(value, "unit"):
        raise TypeError(
            f"{name} must use plain numerical SI values, not a unit-bearing quantity."
        )
    values = np.asarray(value)
    if values.dtype.kind not in "iuf" or (scalar and values.ndim != 0):
        raise TypeError(
            f"{name} must contain real numbers" + (" (a scalar)." if scalar else ".")
        )
    if not values.size or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be nonempty and finite.")
    if positive and np.any(values <= 0):
        raise ValueError(f"{name} must be strictly positive.")
    return values


def require_shape(name, values, axes, **sizes):
    """Refuse an array with other axes than those it must have.

    Parameters
    ----------
    name : str
        Name of the array in the error message.
    values : array-like
    axes : str
        The axes, for example ``"n_source, n_time | 1, 4"``: names of ``sizes``, or
        numbers. An axis with ``| 1`` can also have one element.
    **sizes : int
        Length of each named axis.

    Raises
    ------
    ValueError
        With the names and the lengths of the axes, and the shape of ``values``.
    """
    import numpy as np

    lengths = [
        [str(sizes.get(size, size)) for size in axis.split(" | ")]
        for axis in axes.split(", ")
    ]
    shape = np.shape(values)
    if len(shape) != len(lengths) or any(
        str(n) not in allowed for n, allowed in zip(shape, lengths, strict=True)
    ):
        expected = ", ".join(" | ".join(allowed) for allowed in lengths)
        raise ValueError(
            f"{name} must have shape [{axes}] = [{expected}], got {shape}."
        )
