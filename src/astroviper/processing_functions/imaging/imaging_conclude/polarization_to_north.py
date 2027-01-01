"""The turn of Q and U from the axes of an image to north, after the imaging cycles.

During the cycles with beam models Q and U refer to the axis ``m`` of the image, carried
from the tangent point along the great circle to the pixel
(:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
    turn_of_north,
)

# Pixels in one block of rows.
_BLOCK_PIXELS = 1 << 16

# The roles of a data group that name images of the sky. A continuum image that has both
# restored images names the one that is divided by the primary beam as the last one.
_SKY_ROLES = ("sky", "sky_primary_beam_corrected", "sky_flat_sky")


def turn_polarization_to_north(
    img_xds,
    image_data_group_names=("residual", "model", "restored"),
    processing_function_threads=1,
):
    """Turn Q and U of the images of the sky from the axis ``m`` to north at each pixel.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters with the axis ``frequency`` or ``taylor_term``. Changed in
        place, without a copy of an image: the variables of the roles ``sky``,
        ``sky_primary_beam_corrected`` and ``sky_flat_sky`` of the data groups, as
        :func:`turn_linear_polarization` does it. The angle of a pixel is the same for all
        frequencies and Taylor terms. The attribute ``linear_polarization_axis`` is removed.
    image_data_group_names : sequence of str, optional
        Data groups to turn. A group, a role or a variable that is not there is left out,
        and a variable with two roles is turned once.
    processing_function_threads : int, optional
        Threads, each of which changes another block of rows.
    """
    groups = [
        img_xds.attrs["data_groups"].get(name, {}) for name in image_data_group_names
    ]
    names = {group.get(role) for group in groups for role in _SKY_ROLES} & set(
        img_xds.data_vars
    )
    reference_direction, _ = image_reference_direction(img_xds)
    turn_linear_polarization(
        [
            img_xds[name].transpose(..., "polarization", "l", "m").values
            for name in names
        ],
        img_xds.polarization.values.tolist(),
        img_xds.l.values,
        img_xds.m.values,
        reference_direction,
        processing_function_threads=processing_function_threads,
    )
    for name in names:
        img_xds[name].attrs.pop("linear_polarization_axis", None)


def turn_linear_polarization(
    images,
    stokes,
    l,  # noqa: E741
    m,
    reference_direction,
    to_north=True,
    processing_function_threads=1,
):
    """Turn Q and U between the axis ``m`` of the image and north at each pixel, in place.

    Parameters
    ----------
    images : sequence of numpy.ndarray, [..., n_stokes, n_l, n_m]
    stokes : sequence of str
        Stokes parameters of the planes. Without U the turn misses a part: Q then has the
        factor ``cos(2 turn)``. A source without U relative to north has it twice, once
        from the data, and its Q is 1 % too small half a degree from the centre at the
        declination of 80 degrees.
    l, m : numpy.ndarray, [n_l], [n_m]
        Direction cosines of the pixels.
    reference_direction : numpy.ndarray, [2], rad
        Right ascension and declination of ``l = m = 0``.
    to_north : bool, optional
        From the axis ``m`` to north, or back.
    processing_function_threads : int, optional
        Threads, each of which changes another block of rows.
    """
    if "Q" not in stokes:
        return
    q = stokes.index("Q")
    u = stokes.index("U") if "U" in stokes else None

    def change(rows):
        turn = 2.0 * turn_of_north(l[rows], m, reference_direction)
        phase = np.exp(1j * turn if to_north else -1j * turn)
        for image in images:
            for plane in np.ndindex(image.shape[:-3]):
                block = image[plane][:, rows]
                if u is None:
                    block[q] *= phase.real
                else:
                    turned = (block[q] + 1j * block[u]) * phase
                    block[q], block[u] = turned.real, turned.imag

    n_rows = max(1, _BLOCK_PIXELS // len(m))
    blocks = [slice(row, row + n_rows) for row in range(0, len(l), n_rows)]
    with ThreadPoolExecutor(max(1, processing_function_threads)) as pool:
        # The list raises the error of a block here.
        list(pool.map(change, blocks))
