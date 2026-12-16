import time

import numpy as np
import toolviper.utils.logger as logger

from astroviper.processing_functions import fft


def ifft_uv_to_lm(
    grid_2d,
    fft_plane_dims=(-2, -1),
    processing_function_threads=1,
    fft_backend="pyfftw",
    overwrite_input=False,
):
    """Apply a 2-D inverse FFT to transform a UV grid to a sky-plane image.

    Applies the standard radio-astronomy convention:

    * ``ifftshift`` the UV grid to move the DC component to the array origin
      before the transform.
    * Compute the 2-D inverse FFT.
    * ``fftshift`` the result to place the image centre at the array centre.

    The result is returned **complex and unscaled**: this routine applies
    neither the flux normalisation (undoing NumPy's implicit 1/N) nor a
    real-part projection.  Callers are responsible for both --
    :func:`~astroviper.processing_functions.imaging.normalization.normalize_image.ifft_norm_img_xds`
    divides by the prolate-spheroidal correction and the summed weights and
    takes ``.real``.  For conjugate-symmetric UV data (real sky emission) the
    imaginary part is negligible, but it is still present in the return value.

    Parameters
    ----------
    grid_2d : numpy.ndarray
        Input UV grid.  Can be any number of dimensions; the FFT is applied
        along ``fft_plane_dims``.  For the slice-by-slice path in
        ``ifft_norm_img_xds`` this is a 2-D array of shape ``(u, v)``, in
        either complex precision (``complex64`` or ``complex128``).
    fft_plane_dims : tuple of int, optional
        Axes over which to apply the 2-D FFT.  Default is ``(-2, -1)``.
    processing_function_threads : int, optional
        Number of threads passed to the FFT backend.  Default is ``1``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
        FFT library to use.  Default is ``"pyfftw"``.
    overwrite_input : bool, optional
        If ``True`` the function may reuse ``grid_2d``'s buffer as scratch
        space, destroying its contents (on the even-sized fast path this
        skips the one plane-sized defensive copy — ≈ 1.5 GB for a
        13 500 × 13 500 complex64 grid).  The caller must not use ``grid_2d``
        after the call.  Default ``False`` (input preserved).

    Returns
    -------
    numpy.ndarray
        Complex sky-plane image, same spatial shape and dtype as ``grid_2d``.
        Unscaled -- apply the flux normalisation and take ``.real`` in the
        caller (see
        :func:`~astroviper.processing_functions.imaging.normalization.normalize_image.ifft_norm_img_xds`).

    Notes
    -----
    Inside a Dask worker the count is the one the distributed application
    passes down: it resolves ``0`` to the CPUs per Dask worker thread and
    warns when a host's worker threads times the count exceed its CPUs (see
    :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
    """
    start = time.time()
    even = all(grid_2d.shape[ax] % 2 == 0 for ax in fft_plane_dims)
    if even:
        # Fold the ifftshift/fftshift into checkerboard multiplies (lower peak
        # memory, fewer passes): fftshift(ifft2(ifftshift(x))) ==
        # cb_centred * ifft2(cb * x), cb = (-1)**(i + j) and cb_centred =
        # (-1)**(i - n0/2 + j - n1/2), +1 at the centre pixel (see
        # fft.fold_shift_checkerboard). The padded grid axes are even
        # (next_fft_friendly_size(even=True)).
        # Own the buffer unless the caller ceded it via overwrite_input.
        work = grid_2d if overwrite_input else grid_2d.copy()
        fft.fold_shift_checkerboard(work, fft_plane_dims)
        sky = fft.ifft2(
            work,
            axes=fft_plane_dims,
            processing_function_threads=processing_function_threads,
            overwrite_x=True,
            fft_backend=fft_backend,
        )
        fft.fold_shift_checkerboard(sky, fft_plane_dims, centred=True)
    else:
        # Odd axis: the two shifts are not a simple checkerboard; use the rolls.
        sky = fft.fftshift(
            fft.ifft2(
                fft.ifftshift(grid_2d, axes=fft_plane_dims),
                axes=fft_plane_dims,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
            ),
            axes=fft_plane_dims,
        )
    logger.debug("Time for ifft_uv_to_lm: " + str(time.time() - start))
    return sky


def fft_lm_to_uv(
    image,
    fft_plane_dims=(-2, -1),
    processing_function_threads=1,
    fft_backend="pyfftw",
    complex_dtype=np.complex128,
    overwrite_input=False,
):
    """Apply a 2-D FFT to transform a sky-plane image to a UV grid.

    Applies the standard radio-astronomy convention:

    * ``ifftshift`` the image to move the image centre to the array origin
      before the transform.
    * Compute the 2-D FFT.
    * ``fftshift`` the result to place the DC component at the array centre.

    The full **complex** UV grid is returned (no real-part projection and no
    flux normalisation are applied here).  The input is cast to
    ``complex_dtype`` before transforming, so a real sky image is handled
    correctly.

    Parameters
    ----------
    image : numpy.ndarray
        Sky image (typically real-valued -- Stokes I, Q, U, V).  Can be any
        number of dimensions; the FFT is applied along ``fft_plane_dims``.
        Cast to ``complex_dtype`` internally.
    fft_plane_dims : tuple of int, optional
        Axes over which to apply the 2-D FFT.  Default is ``(-2, -1)``.
    processing_function_threads : int, optional
        Number of threads passed to the FFT backend.  Default is ``1``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
        FFT library to use.  Default is ``"pyfftw"``.
    complex_dtype : numpy dtype, optional
        Complex dtype the image is cast to and the grid is returned in.
        Default ``numpy.complex128``.
    overwrite_input : bool, optional
        If ``True`` and ``image`` is already ``complex_dtype``, the function
        may use ``image``'s buffer as scratch space, destroying its contents
        (skips the one plane-sized defensive copy — ≈ 1.5 GB for a
        13 500 × 13 500 complex64 grid).  The caller must not rely on
        ``image``'s contents after the call.  Default ``False``.

    Returns
    -------
    numpy.ndarray
        Complex UV grid (dtype ``complex_dtype``), the 2-D FFT of the input
        image with the DC component shifted to the array centre.  Same shape
        as ``image``.
    """
    work = np.asarray(image, dtype=complex_dtype)
    even = all(work.shape[ax] % 2 == 0 for ax in fft_plane_dims)
    if even:
        # Fold the shifts into checkerboard multiplies (see ifft_uv_to_lm):
        # fftshift(fft2(ifftshift(x))) == cb_centred * fft2(cb * x).
        # Own the buffer unless the caller ceded it via overwrite_input
        # (asarray is a no-copy view when the dtype already matches).
        if work is image and not overwrite_input:
            work = work.copy()
        fft.fold_shift_checkerboard(work, fft_plane_dims)
        uv = fft.fft2(
            work,
            axes=fft_plane_dims,
            processing_function_threads=processing_function_threads,
            overwrite_x=True,
            fft_backend=fft_backend,
        )
        fft.fold_shift_checkerboard(uv, fft_plane_dims, centred=True)
        return uv
    return fft.fftshift(
        fft.fft2(
            fft.ifftshift(work, axes=fft_plane_dims),
            axes=fft_plane_dims,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
        ),
        axes=fft_plane_dims,
    )


def remove_padding(image, image_size):
    """Crop a zero-padded image to the requested unpadded size.

    Assumes the padded image is centred and symmetric, and extracts the
    central ``image_size`` pixels along the last two axes.

    Parameters
    ----------
    image : numpy.ndarray
        Padded image array.  Any number of leading dimensions are supported;
        the crop is applied only to the last two axes ``(..., n_u_pad, n_v_pad)``.
    image_size : array-like of int, shape (2,)
        Target pixel dimensions ``[n_l, n_m]`` of the unpadded output.
        Must satisfy ``image_size <= image.shape[-2:]`` element-wise.

    Returns
    -------
    numpy.ndarray
        A *view* (not a copy) into ``image`` with the last two dimensions
        trimmed to ``image_size``.  Subsequent in-place operations on the
        returned array will modify ``image``.

    Notes
    -----
    Because a view is returned, avoid in-place modification of the output
    if the padded ``image`` array is still needed.
    """
    image_size = np.asarray(image_size)
    image_size_padded = np.array(image.shape[-2:])
    start_xy = image_size_padded // 2 - image_size // 2
    end_xy = start_xy + image_size
    return image[..., start_xy[0] : end_xy[0], start_xy[1] : end_xy[1]]


def add_padding(src, dst):
    """Embed ``src`` into the centre of ``dst`` in place; zero ``dst``'s borders.

    Inverse of :func:`remove_padding`:
    ``remove_padding(dst, src.shape[-2:])`` returns a view of the central
    ``src.shape[-2:]`` pixels of ``dst``; ``add_padding(src, dst)`` writes
    ``src`` into that same centre and zeros every pixel outside it.

    Operates entirely in place on ``dst`` — no new array is allocated.
    The only data movement is the unavoidable copy of ``src`` into the
    central region.  Intended for tight loops where the padded buffer is
    allocated once and reused across iterations.

    Parameters
    ----------
    src : numpy.ndarray
        Unpadded source array.  Any number of leading dimensions are
        supported; the centring is applied to the last two axes
        ``(..., n_l, n_m)``.  Leading dimensions must match ``dst``.
    dst : numpy.ndarray
        Pre-allocated padded buffer to modify in place.  Must have shape
        ``src.shape[:-2] + padded_size`` with
        ``padded_size >= src.shape[-2:]`` element-wise and a dtype
        compatible with ``src``.

    Returns
    -------
    numpy.ndarray
        The same ``dst`` array, with ``src`` placed at the centre of its
        last two axes and the surrounding border strips set to zero.
    """
    src_size = np.array(src.shape[-2:])
    dst_size = np.array(dst.shape[-2:])
    start_xy = dst_size // 2 - src_size // 2
    end_xy = start_xy + src_size
    dst[..., start_xy[0] : end_xy[0], start_xy[1] : end_xy[1]] = src
    dst[..., : start_xy[0], :] = 0
    dst[..., end_xy[0] :, :] = 0
    dst[..., start_xy[0] : end_xy[0], : start_xy[1]] = 0
    dst[..., start_xy[0] : end_xy[0], end_xy[1] :] = 0
    return dst
