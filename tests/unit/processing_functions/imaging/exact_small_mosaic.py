"""A small mosaic in the visibilities of the exact interferometer, for ``image_cube_mosaic``.

The antennas and beams of :mod:`exact_small_field` look at 3 x 3 phase centres, 7 arcmin
apart, each at three hour angles. Of the five sources one is 2.3 arcmin beyond the last row.
"""

import numpy as np

from astroviper.processing_functions.imaging.image_cube_mosaic import image_cube_mosaic
from tests.unit.processing_functions.imaging import exact_small_field as field

IMAGE_SIZE = [72, 80]
# Pixel along l and m, and Stokes I, Q, U, V in Jy, with Q and U relative to north.
SOURCES = (
    ((33, 44), (1.0, 0.1, -0.06, 0.02)),
    ((50, 20), (0.5, -0.04, 0.1, -0.03)),
    ((14, 52), (0.4, 0.0, 0.0, 0.0)),
    ((61, 66), (0.3, 0.05, 0.02, 0.04)),
    ((30, 68), (0.6, 0.06, 0.05, -0.02)),
)


def blob(pixel):
    """The sources of a Gaussian blob with a width (FWHM) of 3 arcmin around a pixel: 3 x 3,
    three pixels apart."""
    stokes = np.array([1.0, 0.1, -0.06, 0.01])
    return [
        ((pixel[0] + 3 * i, pixel[1] + 3 * j), 2.0 ** -(4 * (i**2 + j**2) / 9) * stokes)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    ]


def observe(
    basis="circular", center=field.CENTER, n_time=27, sources=SOURCES, **options
):
    """A Measurement Set v4 with the visibilities of the exact interferometer
    (:func:`exact_small_field.observe`). The phase centres follow each other in time."""
    step = np.array([-1, 0, 1]) * 21
    pixels = [(36 + i, 40 + j) for j in step for i in step]
    phase_center = [field.source_ra_dec(center, pixel, IMAGE_SIZE) for pixel in pixels]
    return field.observe(
        basis,
        center=center,
        n_time=n_time,
        sources=sources,
        phase_center=np.resize(phase_center, (n_time, 2)),
        image_size=IMAGE_SIZE,
        **options,
    )


def image(measurement_sets, *args, **kwargs):
    """Image Measurement Sets with ``image_cube_mosaic``, with the arguments of
    :func:`exact_small_field.image_arguments`.

    Returns the image, the timing frame and the convergence record. The data stay as they
    are.
    """
    options = {
        "image_size": IMAGE_SIZE,
        "gridder": "pointing_images",
        # The direct sum of this gridder takes most of the time of the tests.
        "processing_function_threads": 4,
        **kwargs,
    }
    arguments, options = field.image_arguments(measurement_sets, *args, **options)
    timing_df, record = image_cube_mosaic(*arguments, **options)
    return arguments[1], timing_df, record
