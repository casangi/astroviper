"""A small mosaic in the visibilities of the exact interferometer, for ``image_cube_mosaic``.

The antennas and beams of :mod:`exact_small_field` look at 3 x 3 phase centres, 7 arcmin
apart, each at three hour angles. Of the five sources one is 2.3 arcmin beyond the last row.
"""

import numpy as np
import zarr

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


def phase_centers(center):
    """Right ascension and declination ``[9, 2]`` (rad) of the phase centres."""
    step = np.array([-1, 0, 1]) * 21
    pixels = [(36 + i, 40 + j) for j in step for i in step]
    return np.array(
        [field.source_ra_dec(center, pixel, IMAGE_SIZE) for pixel in pixels]
    )


def observe(
    basis="circular",
    center=field.CENTER,
    n_time=27,
    sources=SOURCES,
    n_integration=1,
    **options,
):
    """A Measurement Set v4 with the visibilities of the exact interferometer
    (:func:`exact_small_field.observe`). The phase centres follow each other in time, each
    with ``n_integration`` integrations."""
    phase_center = np.repeat(phase_centers(center), n_integration, axis=0)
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
        "gridder": "aw_projection",
        "processing_function_threads": 4,
        **kwargs,
    }
    arguments, options = field.image_arguments(measurement_sets, *args, **options)
    timing_df, record = image_cube_mosaic(*arguments, **options)
    return arguments[1], timing_df, record


def write_small_mosaic(folder):
    """Write the mosaic as the VLA sees it, as :func:`exact_small_field.write_small_field`.

    The antennas of ``second`` move over the sky: in each integration they point to another
    place, up to 2 arcmin from the phase centre. The last two times of ``first`` and the
    whole of ``third`` are of a place 3 degrees away, where the data are 100 Jy and more.

    Returns the arguments of the application ``image_cube_mosaic``. The first source is a
    known one: the image holds the others.
    """
    ps_store = str(folder / "small_mosaic.ps.zarr")
    names = [f"{arm}{number:02d}" for arm in "NEW" for number in range(1, 7)]
    beam_model_map = {name: int(name[1:]) % 2 for name in names}
    centers = phase_centers(field.VLA_CENTER)
    away = np.add(field.VLA_CENTER, [0.0, np.radians(3.0)])
    for ms_name, first_channel, n_channel, antennas, phase_center, n_away, scan in (
        ("first", 3.03e9, 2, ["N01", "W03", "E02", "N04", "W05", "E05", "N06", "W04"], centers[np.arange(18) % 9], 2, 0),
        ("second", 2.98e9, 3, ["W01", "E05", "N03", "E04", "N06", "W04"], centers[np.arange(18) * 5 % 9], 0, 2),
        ("third", 2.98e9, 2, ["W01", "E05", "N03"], centers[:0], 3, 0),
    ):  # fmt: skip
        phase_center = np.concatenate([phase_center, np.tile(away, (n_away, 1))])
        n_time = len(phase_center)
        field.write_measurement_set(
            ps_store,
            ms_name,
            {name: beam_model_map[name] for name in antennas},
            first_channel + 5e7 * np.arange(n_channel),
            n_time,
            phase_center,
            scan * field.ARCMIN * np.linspace([-1, 0], [1, 0], n_time),
            SOURCES,
            IMAGE_SIZE,
        )
        if n_away:
            visibility = zarr.open_group(f"{ps_store}/{ms_name}", mode="r+")[
                "VISIBILITY"
            ]
            visibility[-n_away:] = 100.0
    return field.application_arguments(
        folder, ps_store, beam_model_map, SOURCES, IMAGE_SIZE
    )
