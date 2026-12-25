"""The pixels of an image in the plane of an FFT without shifts, in blocks and in threads.

With ``centred_image=False``
:func:`~astroviper.processing_functions.imaging.normalization.fourier_transform.ifft_uv_to_lm`
gives, and
:func:`~astroviper.processing_functions.imaging.normalization.fourier_transform.fft_lm_to_uv`
takes, the pixel ``x`` rows or columns from the centre at the index ``x`` modulo the size of
the plane, and it has the factor ``(-1)**x``. The gridders with layers in w multiply every
pixel of a layer by a factor of their own. So the signs cost nothing, and the shifts of the
FFTs, which take longer than a large FFT in threads, are not needed.
"""

from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks


def parts_of_axis(n_pixels, n_plane, pixels=slice(None)):
    """Yield the parts of an axis of an image, with their places in the plane of an FFT.

    Parameters
    ----------
    n_pixels, n_plane : int
        Size of the axis in the image and in the padded plane. The centre of the image is the
        pixel ``n_pixels // 2``.
    pixels : slice, optional
        The pixels to take. Default: all.

    Yields
    ------
    in_image, in_plane : slice
        The same pixels in both arrays. There is one part for each side of the centre with
        such pixels.
    distance : slice
        How far they are from the centre: their place in an array of a function that is
        symmetric about the centre.
    """
    center = n_pixels // 2
    first, last, _ = pixels.indices(n_pixels)
    if last > center:
        start = max(first, center)
        in_plane = slice(start - center, last - center)
        yield slice(start, last), in_plane, in_plane
    if first < center:
        stop = min(last, center)
        yield (
            slice(first, stop),
            slice(n_plane - center + first, n_plane - center + stop),
            slice(center - first, center - stop, -1),
        )


def for_blocks_of_image(
    function, image_shape, plane_shape, processing_function_threads
):
    """Call ``function(rows, columns)`` for all pixels of an image, in threads.

    Parameters
    ----------
    function : callable
        ``rows`` is one part of the first axis, and ``columns`` a list of the two parts of the
        second one, as :func:`parts_of_axis` gives them.
    image_shape, plane_shape : tuple of int
        ``(n_l, n_m)`` of the image, and the size of the plane of the FFT.
    processing_function_threads : int
        Number of threads.
    """
    (n_l, n_m), (n_u, n_v) = image_shape, plane_shape
    columns = list(parts_of_axis(n_m, n_v))

    def of_block(pixels):
        for rows in parts_of_axis(n_l, n_u, pixels):
            function(rows, columns)

    for_row_blocks(of_block, image_shape, processing_function_threads)


def clear_planes(planes, processing_function_threads):
    """Set planes ``[..., n_u, n_v]`` to zero, in threads."""

    def clear(rows):
        planes[..., rows, :] = 0

    for_row_blocks(clear, planes.shape[-2:], processing_function_threads)
