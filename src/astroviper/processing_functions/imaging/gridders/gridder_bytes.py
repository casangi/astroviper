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
# With a GPU: of a piece of an array on its way to or from the device (_kernels/gpu/_layers.py),
# and of a sample while the samples are sorted by their layers.
_PIECE_BYTES = 2**25
_SORT_BYTES = 55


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
    to_stokes=False,
    processing_function_threads=1,
    kernels: str | dict | None = None,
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
    to_stokes : bool, optional
        Whether the received images are the four Stokes planes and not those of the
        correlations, as in the residual update
        (:mod:`~astroviper.processing_functions.imaging.utils.stokes_planes`). Then the
        complex images of the uv planes in memory count here.
    processing_function_threads : int, optional
        Threads of the gridder.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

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
    With ``uv_sampling``, for a point spread function, all gridders do what ``w_projection``
    does: its number for an image counts.

    Of the ``kernels`` only ``w_image=gpu`` and ``aw_image=gpu`` change the numbers, which are
    then for calls that the device takes. The uv planes are in its memory. In main memory are
    two page-locked buffers of up to 32 MiB for the images, which stay for the next call. A call
    that does not fit into the memory of the device needs as much as without it. The start of
    the device takes 0.24 GB once in a process (measured), which is not in the numbers.

    On the device a call for a channel of VLASS, with 303,264 samples and images of 7200 x 7200
    pixels in single precision, takes 1.9 GB with a round beam and 2.8 GB with the Jones
    matrices.
    """
    if gridder not in _BYTES:
        raise KeyError(
            f"No estimate for the gridder {gridder!r}; there is one for: {', '.join(_BYTES)}."
        )
    kernel, of_gridder = _BYTES[gridder]
    grid_shape, n_uv = tuple(grid_shape), tuple(int(n) for n in n_uv)
    paths = (False,)
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        choice = parse_kernels(kernels)
        if choice.selection.get(kernel) == "gpu":
            from astroviper._kernels.gpu import aw_image, w_image

            module = {"aw_image": aw_image, "w_image": w_image}[kernel]
            floor = choice.gpu_min_size.get(kernel, module.DEFAULT_MIN_SIZE)
            # The CPU may run a call with a small uv grid.
            is_small = grid_shape[2] * math.prod(n_uv) < floor
            paths = (True, False) if is_small else (True,)
    fixed = _FIXED_BYTES + max(1, processing_function_threads) * _THREAD_BYTES
    numbers = []
    for on_device in paths:
        preparation, held, *of_loops = of_gridder(
            grid_shape,
            np.dtype(grid_dtype),
            n_uv,
            tuple(visibility_shape),
            has_jones_matrices,
            has_channel_factor,
            np.dtype(model_dtype),
            to_stokes,
            on_device,
        )
        kept = min(_KEPT_BYTES, preparation)
        numbers.append(
            [int(fixed + held + max(preparation, kept + loop)) for loop in of_loops]
        )
    return tuple(map(max, zip(*numbers, strict=True)))


def _device_bytes(image_bytes, visibility_shape, *arrays):
    """The main memory of an image and of a prediction on the device. ``arrays`` are those of
    the samples for an image: the bytes of a sample on the device, and in main memory while a
    piece is made."""
    n_row, n_frequency, n_polarization = visibility_shape

    def of_piece(on_device, in_main_memory):
        return min(n_row * n_frequency, _PIECE_BYTES // on_device) * in_main_memory

    # CuPy rounds the size of a page-locked buffer up to a power of 2.
    buffers = 2 * min(2 * image_bytes, _PIECE_BYTES)
    # The indices of the samples, their old and their new visibilities.
    result = (16 * n_polarization, 24 + 32 * n_polarization)
    return buffers + max(of_piece(*array) for array in arrays), of_piece(*result)


def _w_projection_bytes(
    grid_shape, dtype, n_uv, visibility_shape, has_jones_matrices, has_factor, model,
    to_stokes, on_device,
):  # fmt: skip
    """The bytes of the arrays that are freed before the layers begin, of those that stay, and
    of the layers of an image and of a prediction (``w_projection_image`` and
    ``w_projection_predict``)."""
    n_row, n_frequency, n_polarization = visibility_shape
    n_sample = n_row * n_frequency
    pixels = math.prod(grid_shape[-2:])
    # The transform of the kernel table: three arrays of up to 2**22 numbers
    # (kernel_lookup.py).
    of_table = 3 * 8 * 2**22
    # The sum of the layers, and the visibilities in double precision.
    image_sum = np.result_type(dtype, np.float64).itemsize * pixels
    predicted = 0 if model == np.complex128 else 16 * n_sample * n_polarization
    if on_device:
        preparation = max(of_table, _SORT_BYTES * n_sample)
        image, prediction = _device_bytes(
            image_sum, visibility_shape, (8 * n_polarization, 24 + 16 * n_polarization)
        )
        return preparation, 32 * n_row + 8 * n_sample, image, prediction + predicted
    # The factor of the pixels: eight numbers for each pixel of a quadrant.
    preparation = max(of_table, 16 * pixels)
    # Of each pixel of a quadrant the factor, the step to the next layer and the screen.
    held = (8 + 16 + 16) * pixels // 4 + 32 * n_row
    # A padded plane, and the blocks of samples.
    of_layer = 16 * math.prod(n_uv) + 250 * min(n_sample, 2**16)
    return preparation, held, of_layer + image_sum, of_layer + predicted


def _aw_projection_bytes(
    grid_shape, dtype, n_uv, visibility_shape, has_jones_matrices, has_factor, model,
    to_stokes, on_device,
):  # fmt: skip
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
    if on_device:
        preparation = max(preparation, _SORT_BYTES * n_sample)
        size = plane_dtype.itemsize
        image, prediction = _device_bytes(
            dtype.itemsize * math.prod(grid_shape[-2:]),
            visibility_shape,
            (size * n_polarization, 24 + (16 + size) * n_polarization),
            (8, 33 + 11 * n_polarization),  # the weight
        )
        held += 8 * n_sample
        return preparation, held, image, prediction + 16 * n_visibility
    # The uv planes, and the samples that aw_fast.cpp places at a time, in vectors that can be
    # twice as long.
    of_layer = n_plane * math.prod(n_uv) * plane_dtype.itemsize
    of_layer += 2 * 520 * min(n_sample, 2**14)
    # The weights times the factor of the channels; the visibilities, also of one Taylor term.
    of_image = 8 * n_visibility if has_factor else 0
    if to_stokes:
        of_image += n_plane * math.prod(grid_shape[-2:]) * plane_dtype.itemsize
    predicted = 16 * n_visibility * (2 if has_factor else 1)
    return preparation, held, of_layer + of_image, of_layer + predicted


# The kernel that makes the images, and the function for its memory.
_BYTES = {
    "w_projection": ("w_image", _w_projection_bytes),
    "aw_projection": ("aw_image", _aw_projection_bytes),
    "a_projection": ("aw_image", _aw_projection_bytes),
}
