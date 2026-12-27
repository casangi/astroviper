"""Python wrapper of the multithreaded C++ visibility kernel.

The kernel evaluates the equation of
:mod:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities`,
as the NumPy implementation there does, with the GIL released.
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    packed_model_for_cpp,
)


def cpp_kernel_available() -> bool:
    """True when the compiled ``_visibility_kernel_ext`` module can be imported."""
    try:
        from astroviper.processing_functions.visibility_prediction import (
            visibility_kernel_cpp,  # noqa: F401
        )
    except ImportError:
        return False
    return True


def calculate_visibilities_cpp(
    visibility,
    uvw,
    antenna1,
    antenna2,
    frequency,
    correlation_index,
    point_source_flux,
    direction_offset,
    point_source_ra_dec,
    pointing_ra_dec,
    beam_model_map,
    beam_models,
    parallactic_angle,
    elevation,
    receptor_position_angle,
    corrected_angle,
    circular_receptors,
    mueller_selection,
    processing_function_threads: int = 1,
    *,
    kernels: str | dict | None = None,
    **effects,
) -> None:
    """Add the visibilities of point sources with the C++ kernel.

    Same parameters as the NumPy implementation
    (:func:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities.calculate_visibilities_numpy`)
    and the same result to rounding: the kernel evaluates the phase as the direct
    Fourier transform does (``cos_sin_of_turns``), the NumPy implementation with
    ``np.exp``. With ``vis=fast`` or ``vis=gpu``, ``visibility`` can also be
    ``complex64``, and ``direction_offset`` the phase centres, ``[n_time | 1, 2]`` in
    rad. ``effects`` are the keyword arguments of the NumPy implementation. In addition:

    Parameters
    ----------
    processing_function_threads : int
        Threads of the kernel. A count below 1 runs one thread.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp import (
        calculate_visibilities as _kernel,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        _kernel = resolve(kernels, "vis", "calculate_visibilities")

    def floats(values):
        return np.ascontiguousarray(values, dtype=np.float64)

    def integers(values):
        return np.ascontiguousarray(values, dtype=np.int64)

    kinds = {  # the others: floats
        "channel_width": float,
        "hanning_smoothing": bool,
        "mean_antenna_map": integers,
    }
    _kernel(
        visibility,
        floats(uvw),
        integers(antenna1),
        integers(antenna2),
        floats(frequency),
        integers(correlation_index),
        np.ascontiguousarray(point_source_flux, dtype=np.complex128),
        floats(direction_offset),
        floats(point_source_ra_dec),
        floats(pointing_ra_dec),
        integers(beam_model_map),
        [packed_model_for_cpp(model) for model in beam_models],
        floats(parallactic_angle),
        floats(elevation),
        floats(receptor_position_angle),
        floats(corrected_angle),
        circular_receptors,
        integers(mueller_selection),
        int(processing_function_threads),
        **{name: kinds.get(name, floats)(value) for name, value in effects.items()},
    )
