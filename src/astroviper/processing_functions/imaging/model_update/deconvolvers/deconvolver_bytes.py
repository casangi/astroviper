"""The memory that a model update takes beside its images."""

import math
from collections.abc import Sequence

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.image_statistics import (
    residual_statistics_bytes,
)

# What does not grow with the image: the libraries that the first model update of a
# process loads, the stacks of the threads of the FFTs, the plans of the transforms, small
# blocks that malloc keeps. Asp has more of them for each plane at once, whose thread has
# its own arena. Not in it is the check of ``kernels``, which loads the code of all kernels
# once in a process, those of the gridders, too.
FIXED_BYTES = 8_000_000
_FIXED_BYTES_OF_AN_ASP_PLANE = 5_000_000
# Arrays of the kernels from this size on have mappings of their own, smaller ones come
# from malloc (kMappedBytes in work_buffer.hpp).
_SMALLEST_MAPPED_ARRAY = 4 << 20
# The rows that Asp moves to and from the device at a time, for each of its planes
# (kStagingBytes in asp_gpu_exec.hpp).
_DEVICE_STAGING_BYTES = 8 << 20


def deconvolver_bytes(
    deconvolver: str,
    residual_shape: Sequence[int],
    dtype,
    deconvolve_params: dict | None = None,
    *,
    mask_box: Sequence[int] | None = None,
    processing_function_threads: int = 1,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
) -> int:
    """Largest memory that a model update takes above the arrays it receives.

    The arrays it receives are the residual, the point spread function, the model and the
    mask. The number is an upper limit for the resident memory of the process. With it a
    caller that knows how much memory it has can choose ``n_planes_at_once``.

    Parameters
    ----------
    deconvolver : str
        Name of the deconvolver.
    residual_shape : sequence of int
        Shape of the residual: ``(time, frequency, polarization, l, m)``, for ``mtmfs``
        ``(time, taylor_term, polarization, l, m)``.
    dtype : numpy.dtype or type
        Type of the images, single or double precision.
    deconvolve_params : dict or None, optional
        Parameters of the model update. Those with an effect here are ``scales`` and
        ``mask_threshold`` for ``mtmfs``, ``asp_residual_components`` for ``asp``, and for
        ``asp=gpu`` those that keep a call off the device.
    mask_box : sequence of int or None, optional
        Rows and columns of the smallest box around the pixels of the clean mask, of the
        plane where it is largest. ``None`` (default) for a box over the whole image, the
        largest that a mask can have.
    processing_function_threads : int, optional
        Threads of the model update.
    n_planes_at_once : int or None, optional
        The most planes that are cleaned at the same time; ``None`` (default) for as many as
        threads.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    int
        Bytes of main memory.

    Raises
    ------
    KeyError
        The deconvolver has no estimate.

    Notes
    -----
    The number was above the measured peak of each of about 190 model updates of images
    from 300 x 324 to 5400 x 5400 and up to 16001 x 101 pixels. It is 1.01 to 1.2 times
    the peak for images of 2000 x 2000 pixels and more whose mask is the whole image, if
    Asp has its residual-shaped components. Elsewhere it is up to about 3 times the peak:
    it counts arrays that a model update does not always need, or not all at the same
    time, as with a smaller mask, with points as the only components or with four planes
    at once. Images of some hundred pixels need less than the part that does not grow
    with the image.

    The mask is one of bools or of the type of the images, which is read where it lies.
    One of another type takes an array of the type of the images more.

    With ``asp=gpu`` a model update cleans no more planes at once than have a place on the
    device: ``astroviper._kernels.gpu.aspclean.n_slots`` tells how many these are, and the
    smaller of the two is the ``n_planes_at_once`` for this function. Where no place holds
    all the arrays of a plane, or another call uses the device, the planes need up to the
    memory of ``asp=fast``. The start of the device in a process takes about 0.2 GB once,
    which is not in the number.
    """
    if deconvolver not in _BYTES:
        raise KeyError(
            f"No estimate for the deconvolver {deconvolver!r}; there is one for: "
            f"{', '.join(_BYTES)}."
        )
    residual_shape = tuple(residual_shape)
    # Only the kernels of Asp differ in their memory.
    kernel, placement = "ref", None
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        choice = parse_kernels(kernels)
        kernel = choice.selection.get("asp", "ref")
        if kernel == "gpu":
            from astroviper._kernels.gpu import aspclean

            least = choice.gpu_min_size.get("asp", aspclean.DEFAULT_MIN_SIZE)
            if math.prod(residual_shape[-2:]) >= least:
                placement = aspclean.PLACEMENT
    threads = max(1, processing_function_threads)
    at_once = threads if n_planes_at_once is None else n_planes_at_once
    planes = min(threads, at_once, math.prod(residual_shape[:-2]))
    images = _BYTES[deconvolver](
        residual_shape,
        np.dtype(dtype).itemsize,
        deconvolve_params or {},
        residual_shape[-2:] if mask_box is None else tuple(mask_box),
        threads,
        planes,
        kernel,
        placement,
    )
    return FIXED_BYTES + int(images)


def _half_spectrum(shape, itemsize=8):
    """The half spectrum of an image of real numbers."""
    return 2 * itemsize * shape[0] * (shape[1] // 2 + 1)


def _fft_buffers(threads, shape, itemsize=8):
    """The 16 rows or columns that each thread transforms at a time (fft_passes.hpp),
    with what pocketfft needs for them. Where the block of the columns has a mapping of
    its own, malloc keeps a smaller one of another grid beside it."""
    buffers = itemsize * (40 * shape[0] + 20 * shape[1])
    is_mapped = 32 * itemsize * shape[0] >= _SMALLEST_MAPPED_ARRAY
    return threads * (buffers + is_mapped * _SMALLEST_MAPPED_ARRAY)


def _asp_bytes(shape, itemsize, params, box, threads, planes, kernel, placement):
    """Each plane that is being cleaned is in the phase of the residual-shaped components,
    whose arrays have the size of the box of the mask, or in the iterations after it. Its
    spectra of the PSF count for it alone: planes with the same PSF share them only where
    their masks or their components give the same grids."""
    image, pixels, in_box = shape[-2:], math.prod(shape[-2:]), math.prod(box)
    padded = [fft.next_fast_len((3 * n + 1) // 2, real=False) for n in image]
    box_grid = [fft.next_fast_len(max(1, 2 * n - 1), real=False) for n in box]

    # The device keeps the arrays of the passes that it runs, each from a size of its
    # grid on. It does not take every call.
    on_device = (
        placement is not None
        and not params.get("record_iteration_history", False)
        and not params.get("asp_stop_after_hogbom_run", False)
        and params.get("asp_fused_threshold", 0.0) >= 0
    )

    def placed(grid, *passes):
        return on_device and all(
            math.prod(grid) >= (placement[p] or math.inf) for p in passes
        )

    # The phase: the masks of the scales in a byte for each pixel, four images of the
    # box, the rows of the spectrum of one, and the spectrum of the PSF, which the device
    # gets before the images.
    images, psf = 32 * in_box, _half_spectrum(box_grid)
    if placed(box_grid, "residual_phase"):
        phase = pixels + max(images, psf)
    else:
        phase = pixels + images + _half_spectrum((box[0], box_grid[1])) + psf

    # The iterations: the masks; a copy of the residual and the model (not the reference);
    # one array for two spectra of the image in a search, the rows of a padded one in an
    # update, or these and an image in a fit; and the spectra of the PSF, that on the padded
    # grid and those on the grids of the fits, which together are not larger (PsfSpectra).
    copies = 0 if kernel == "ref" else 2 * itemsize * pixels
    rows, psf = _half_spectrum((image[0], padded[1])), _half_spectrum(padded)
    work = max(
        0 if placed(image, "masks", "noise", "search") else 2 * _half_spectrum(image),
        0 if placed(padded, "scale_update", "padded_convolve") else rows,
        0 if placed(padded, "objective") else rows + 8 * pixels,
    )
    psf_on_device = placed(
        padded, "psf", "scale_update", "padded_convolve", "objective"
    )
    iterations = pixels + copies + work + (1 if psf_on_device else 2) * psf

    if not params.get("asp_residual_components", True):
        phase = 0
    plane = max(phase, iterations)
    if on_device:
        plane += _DEVICE_STAGING_BYTES
    longest = np.maximum(padded, box_grid).tolist()
    # malloc keeps the small blocks after the clean. The statistics of the residual, which
    # follow it, are for as many planes at once as threads.
    small = planes * _FIXED_BYTES_OF_AN_ASP_PLANE + _fft_buffers(threads, longest)
    return small + max(planes * plane, residual_statistics_bytes(shape, threads))


def _hogbom_bytes(shape, itemsize, params, box, threads, planes, kernel, placement):
    """The images are cleaned in place. The statistics of the residual at the end take
    more."""
    return residual_statistics_bytes(shape, threads)


class _MtmfsArrays:
    """The bytes of the arrays of ``mtmfs_clean.cpp`` and ``mt_psf_responses.cpp``.

    ``has_reach`` is false for a prepared PSF, whose responses do not depend on a mask."""

    def __init__(self, terms, image, itemsize, params, box, *, has_reach=True):
        scales = [s for s in params.get("scales", ()) if s <= min(image) // 2]
        scales = sorted({0.0, *scales})
        self.n_scales, self.largest_scale = len(scales), scales[-1]
        # A half spectrum has its columns in vectors of 16 bytes.
        n_groups = image[1] // 2 // (16 // itemsize) + 1
        self.spectrum = 32 * image[0] * n_groups

        # The pixels that are searched for each scale: the box of the mask grows by the
        # scale, and a border of the image is left out. They have weights if the mask has no
        # threshold, the right-hand side of each Taylor term, and in the iterations the
        # scores.
        is_binary = params.get("mask_threshold", 0.9) > 0
        boxes = [
            [
                max(
                    0,
                    min(n - 2 * int(1.5 * s), b + 2 * math.ceil(s) if is_binary else n),
                )
                for n, b in zip(image, box, strict=True)
            ]
            for s in scales
        ]
        searched = [math.prod(b) for b in boxes]
        # The mask of scale zero can alternate between true and false in
        # every column. There is one extra entry for the end of the last run.
        rows, columns = boxes[0]
        self.mask_runs = 16 * (rows * ((columns + 1) // 2) + 1)
        self.weights = 0 if is_binary else itemsize * sum(searched)
        self.convolved_mask = (1 if is_binary else itemsize) * max(searched)
        self.right_hand_sides = [terms * itemsize * n for n in searched]
        self.searches = (terms + 1) * itemsize * sum(searched)

        # The PSF convolved with two scales around its peak, only as far as two searched pixels
        # are from each other. A row that is not much shorter than a half spectrum takes its
        # place, else the half spectra of two of them are made at a time.
        kept = [min(n, int(20 * math.hypot(4, scales[-1]))) for n in image]
        if has_reach:
            # The border excluded for a broad scale can put its search far
            # from that of the point scale. Bound the box around all searches
            # before cutting a border off any of them.
            margin = 2 * math.ceil(scales[-1])
            around = [
                min(n, b + margin) if is_binary else n
                for n, b in zip(image, box, strict=True)
            ]
            reach = [max(1, 2 * side - 1) for side in around]
            kept = [min(sides) for sides in zip(kept, reach, strict=True)]
        row, half_row = kept[1] * itemsize, 64 * math.ceil(n_groups / 2)
        is_in_place = 10 * half_row <= 11 * row
        self.of_two = 0 if is_in_place else 2 * kept[0] * half_row
        self.responses = (2 * terms - 1) * math.comb(len(scales) + 1, 2) * kept[0]
        self.responses *= half_row if is_in_place else row


def _mtmfs_bytes(shape, itemsize, params, box, threads, planes, kernel, placement):
    """The planes are cleaned one after the other, after a check of the Taylor Hessian in
    the Fourier plane."""
    terms, image, pixels = shape[1], shape[-2:], math.prod(shape[-2:])
    arrays = _MtmfsArrays(terms, image, itemsize, params, box)
    n_scales, spectrum = arrays.n_scales, arrays.spectrum
    searches = (n_scales + 2) * spectrum + arrays.convolved_mask
    convolved_psf = (n_scales + 1) * spectrum + arrays.of_two + arrays.responses
    right_hand_sides = arrays.responses + max(
        (terms + 1 + n_scales - s) * spectrum + sum(arrays.right_hand_sides[: s + 1])
        for s in range(n_scales)
    )
    iterations = arrays.responses + arrays.searches + terms * itemsize * pixels
    # The residual after the components: the spectra of the rows with a component, of each
    # Taylor term, and those of all rows of two images. A row has room for half of an image
    # more.
    of_components = box[0] + 4 * math.ceil(arrays.largest_scale)
    rows = terms * min(image[0], of_components) + 2 * image[0]
    residual_after_them = _half_spectrum((rows, 3 * image[1] // 2 + 1), itemsize)
    clean = max(
        arrays.mask_runs
        + arrays.weights
        + max(searches, convolved_psf, right_hand_sides, iterations),
        residual_after_them,
    )

    # The check has the spectra of the PSF and three arrays of the size of an image. It
    # frees them, but malloc can keep them. The kernel gives this memory back before it
    # maps its arrays; those from malloc do not always fit into it.
    check = (2 * terms + 2) * spectrum
    kept = check if spectrum < _SMALLEST_MAPPED_ARRAY else 0
    return (
        max(check, kept + clean)
        + (shape[0] * shape[2] + 1) * pixels  # the search regions of the planes
        + _fft_buffers(threads, image, itemsize)
    )


def prepared_psf_bytes(
    deconvolver: str,
    residual_shape: Sequence[int],
    dtype,
    deconvolve_params: dict | None = None,
    *,
    mask_box: Sequence[int] | None = None,
    processing_function_threads: int = 1,
) -> tuple[int, int]:
    """Largest memory of a prepared PSF, and of a clean with it.

    A caller of a deconvolver for Taylor terms holds the first
    (:meth:`~astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base.DeconvolverTaylorTerms.prepare_psf`).
    The parameters are those of :func:`deconvolver_bytes`.

    Returns
    -------
    held : int
        Bytes of the prepared PSF, when all of its responses are made. The allocator
        can retain memory after a window shrinks.
    of_clean : int
        Bytes of a clean with it, beside it and the arrays that it receives.
    """
    if deconvolver != "mtmfs":
        raise KeyError(f"No estimate for a PSF that {deconvolver!r} has prepared.")
    terms, image = residual_shape[1], tuple(residual_shape[-2:])
    arrays = _MtmfsArrays(
        terms,
        image,
        np.dtype(dtype).itemsize,
        deconvolve_params or {},
        image if mask_box is None else tuple(mask_box),
        has_reach=False,
    )
    held = (arrays.n_scales + 2 * terms - 1) * arrays.spectrum + arrays.responses
    of_clean = (
        arrays.mask_runs
        + arrays.weights
        + max(
            2 * arrays.spectrum + arrays.convolved_mask,
            (terms + 1) * arrays.spectrum + sum(arrays.right_hand_sides),
            arrays.of_two + arrays.searches,
        )
    )
    of_clean += _fft_buffers(
        max(1, processing_function_threads), image, np.dtype(dtype).itemsize
    )
    return int(held), FIXED_BYTES + int(of_clean)


_BYTES = {
    "hogbom": _hogbom_bytes,
    "hogbom_many_threads": _hogbom_bytes,
    "asp": _asp_bytes,
    "mtmfs": _mtmfs_bytes,
}
