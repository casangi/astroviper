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
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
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
    uvw,
    antenna1,
    antenna2,
    frequency,
    correlation_index,
    point_source_flux,
    point_source_ra_dec,
    phase_center,
    pointing,
    beam_model_map,
    packed_beam_models,
    parallactic_angle,
    elevation,
    receptor_position_angle,
    corrected_angle,
    basis,
    mueller_selection,
    processing_function_threads: int = 1,
) -> np.ndarray:
    """Visibilities of point sources from the C++ kernel.

    Same parameters as the NumPy implementation
    (:func:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities.calculate_visibilities_numpy`)
    and the same result to rounding: the kernel evaluates the phase as the direct
    Fourier transform does (``cos_sin_of_turns``), the NumPy implementation with
    ``np.exp``. A ``processing_function_threads`` below 1 runs one thread.
    """
    from astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp import (
        calculate_visibilities as _kernel,
    )

    def floats(values):
        return np.ascontiguousarray(values, dtype=np.float64)

    def integers(values):
        return np.ascontiguousarray(values, dtype=np.int64)

    uvw = floats(uvw)
    frequency = floats(frequency)
    correlation_index = integers(correlation_index)
    beam_model_map = integers(beam_model_map)
    source_ra_dec = floats(point_source_ra_dec)
    n_time, n_baseline, _ = uvw.shape
    of_antennas = (n_time, beam_model_map.size)
    visibility = np.zeros(
        (n_time, n_baseline, frequency.size, correlation_index.size),
        dtype=np.complex128,
    )
    _kernel(
        visibility,
        uvw,
        integers(antenna1),
        integers(antenna2),
        frequency,
        correlation_index,
        np.ascontiguousarray(point_source_flux, dtype=np.complex128),
        floats(direction_offset(phase_center[:, None], source_ra_dec)),
        source_ra_dec,
        floats(pointing),
        beam_model_map,
        [packed_model_for_cpp(m) for m in packed_beam_models],
        floats(np.broadcast_to(parallactic_angle, of_antennas)),
        floats(np.broadcast_to(elevation, of_antennas)),
        floats(np.broadcast_to(receptor_position_angle, of_antennas)),
        floats(np.broadcast_to(corrected_angle, of_antennas)),
        basis == ("R", "L"),
        integers(mueller_selection),
        int(processing_function_threads),
    )
    return visibility
