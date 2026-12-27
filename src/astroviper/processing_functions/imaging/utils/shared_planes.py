"""One plane in memory for the equal planes of all polarizations.

The point spread function is often the same for all polarizations. An array whose step along
the polarization axis is 0 shows its one plane for each of them. It is read-only.
"""

import numpy as np

from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks


def share_equal_planes(cube, processing_function_threads=1):
    """Keep one plane for all polarizations if their planes have the same bits.

    Parameters
    ----------
    cube : numpy.ndarray, [n_time, n_frequency, n_polarization, n_l, n_m]
    processing_function_threads : int, optional

    Returns
    -------
    numpy.ndarray
        ``cube`` itself if the planes differ, otherwise a read-only view of a copy of the
        first one, with the shape of ``cube``.
    """
    bits = cube.view(f"i{cube.itemsize}")

    def planes_equal(rows):
        first = bits[:, :, 0, rows]
        return all(
            np.array_equal(bits[:, :, i, rows], first) for i in range(1, cube.shape[2])
        )

    if all(for_row_blocks(planes_equal, cube.shape[3:], processing_function_threads)):
        cube = np.broadcast_to(cube[:, :, :1].copy(), cube.shape)
    return cube


def one_of_shared_planes(cube):
    """The one plane of a cube that shows it for all polarizations, as a view with one
    polarization. Every other cube is returned as it is."""
    return cube[:, :, :1] if cube.strides[2] == 0 else cube
