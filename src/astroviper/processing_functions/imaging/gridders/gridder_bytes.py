"""The memory that a gridder with layers in w takes beside the images and the data."""

import math

import numpy as np

from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
    uv_planes_at_once,
)

# The plans of the FFTs, and small blocks.
_FIXED_BYTES = 5_000_000
# Of a thread: its stack, the block of the image that it works on (row_blocks.py), its rows or
# columns of an FFT, its scratch memory in a kernel.
_THREAD_BYTES = 4_000_000
# The C library keeps up to this many bytes of arrays that are freed, for the next ones.
_KEPT_BYTES = 64_000_000


def gridder_bytes(
    gridder,
    grid_shape,
    grid_dtype,
    n_uv,
    visibility_shape,
    *,
    has_jones_matrices=False,
    has_channel_factor=False,
    model_dtype=np.complex128,
    processing_function_threads=1,
):
    """Largest memory that a gridder with layers in w takes above the arrays it receives.

    The arrays it receives are the images, the tables, and the Measurement Sets with their
    weights. Most of the memory is that of the uv planes: one is in memory at a time, and with
    Jones matrices those of as many images as fit into 2.5 GiB.

    Both numbers are upper limits for the resident memory of the process. They are at most
    1.3 times the measured peak, or 150 MB above it if that is more. With several image
    channels in a call they can be further above it, because the visibilities of all channels
    count.

    Parameters
    ----------
    gridder : str
        ``w_projection``, ``aw_projection`` or ``a_projection``.
    grid_shape : sequence of int
        ``(n_time, n_frequency, n_polarization, n_l, n_m)`` of the images, or Taylor terms in
        place of the frequencies.
    grid_dtype : numpy.dtype or type
        Type of the images.
    n_uv : sequence of int
        Size of a uv plane: from
        :func:`~astroviper.processing_functions.imaging.utils.fft_sizing.padded_grid_size`
        for ``w_projection``, and from
        :func:`~astroviper.processing_functions.imaging.utils.fft_sizing.beam_grid_size` for
        the gridders with the beams of the antennas.
    visibility_shape : sequence of int
        ``(n_row, n_frequency, n_polarization)`` of all Measurement Sets of a call together.
        A row is a time and a baseline.
    has_jones_matrices : bool, optional
        Whether the table is that of the Jones matrices (``mueller_selection``), not of a
        round beam.
    has_channel_factor : bool, optional
        Whether the call has a ``channel_factor``, as for Taylor terms.
    model_dtype : numpy.dtype or type, optional
        Type of the visibilities of the model before a prediction; complex128 (default) for
        new ones.
    processing_function_threads : int, optional
        Threads of the gridder.

    Returns
    -------
    of_image, of_prediction : int
        Bytes of main memory for ``grid_measurement_sets`` and for
        ``degrid_measurement_sets``. Visibilities of a new model are not counted, because
        they stay.

    Raises
    ------
    KeyError
        The gridder has no estimate.

    Notes
    -----
    The numbers are for kernels and FFTs on the CPU. With ``uv_sampling``, for a point spread
    function, all gridders do what ``w_projection`` does: its number for an image counts.
    """
    if gridder not in _BYTES:
        raise KeyError(
            f"No estimate for the gridder {gridder!r}; there is one for: {', '.join(_BYTES)}."
        )
    preparation, held, image, prediction = _BYTES[gridder](
        tuple(grid_shape),
        np.dtype(grid_dtype),
        tuple(int(n) for n in n_uv),
        tuple(visibility_shape),
        has_jones_matrices,
        has_channel_factor,
        np.dtype(model_dtype),
    )
    fixed = _FIXED_BYTES + max(1, processing_function_threads) * _THREAD_BYTES
    kept = min(_KEPT_BYTES, preparation)
    return tuple(
        int(fixed + held + max(preparation, kept + of_loop))
        for of_loop in (image, prediction)
    )


def _w_projection_bytes(
    grid_shape, dtype, n_uv, visibility_shape, has_jones_matrices, has_factor, model
):
    """The bytes of the arrays that are freed before the layers begin, of those that stay, and
    of the layers of an image and of a prediction (``w_projection_image`` and
    ``w_projection_predict``)."""
    n_row, n_frequency, n_polarization = visibility_shape
    n_sample = n_row * n_frequency
    pixels = math.prod(grid_shape[-2:])
    # The transform of the kernel table: three arrays of up to 2**22 numbers
    # (kernel_lookup.py). The factor of the pixels: eight numbers for each pixel of a quadrant.
    preparation = max(3 * 8 * 2**22, 16 * pixels)
    # Of each pixel of a quadrant the factor, the step to the next layer and the screen.
    held = (8 + 16 + 16) * pixels // 4 + 32 * n_row
    # A padded plane, and the blocks of samples.
    of_layer = 16 * math.prod(n_uv) + 250 * min(n_sample, 2**16)
    # The sum of the layers, and the visibilities in double precision.
    image_sum = np.result_type(dtype, np.float64).itemsize * pixels
    predicted = 0 if model == np.complex128 else 16 * n_sample * n_polarization
    return preparation, held, of_layer + image_sum, of_layer + predicted


def _aw_projection_bytes(
    grid_shape, dtype, n_uv, visibility_shape, has_jones_matrices, has_factor, model
):
    """As :func:`_w_projection_bytes`, for ``aw_projection_image`` and
    ``aw_projection_predict``."""
    n_row, n_frequency, n_polarization = visibility_shape
    n_sample = n_row * n_frequency
    n_visibility = n_sample * n_polarization
    n_image = grid_shape[2] * (grid_shape[1] if has_factor else 1)
    plane_dtype = np.result_type(dtype, np.complex64)
    n_plane = uv_planes_at_once(has_jones_matrices, n_image, n_uv, plane_dtype)
    # The layers of the samples, their weights for the normalization, and their reach along v.
    preparation = 32 * n_sample + 8 * n_visibility + 130 * n_row
    # The baselines, the mean pointings and the directions of the antennas; which visibilities
    # are used.
    held = 90 * n_row + 4 * n_sample + n_visibility
    # The uv planes, and the samples that aw_fast.cpp places at a time, in vectors that can be
    # twice as long.
    of_layer = n_plane * math.prod(n_uv) * plane_dtype.itemsize
    of_layer += 2 * 520 * min(n_sample, 2**14)
    # The weights times the factor of the channels; the visibilities, also of one Taylor term.
    weights = 8 * n_visibility if has_factor else 0
    predicted = 16 * n_visibility * (2 if has_factor else 1)
    return preparation, held, of_layer + weights, of_layer + predicted


_BYTES = {
    "w_projection": _w_projection_bytes,
    "aw_projection": _aw_projection_bytes,
    "a_projection": _aw_projection_bytes,
}
