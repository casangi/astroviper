"""Sources for the tests of the direct Fourier transform with simulated data."""

import numpy as np

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
    meridian_convergence,
)


def source_of_image_values(stokes, phase_center, lm):
    """The point source whose pixel in the image holds the values ``stokes``.

    The image holds ``n`` times the flux density, with Q and U in the axes of the
    phase centre; the Q and U of the simulator refer to north at the source.

    Parameters
    ----------
    stokes : sequence of 4 float
        I, Q, U and V of the pixel, without the primary beam, Jy.
    phase_center : np.ndarray, [2], radians
        Right ascension and declination.
    lm : np.ndarray, [2]
        Direction cosines of the pixel.

    Returns
    -------
    dict
        A point component with its flux density in XX, XY, YX, YY.
    """
    ra_dec = inverse_sin_project(phase_center, lm)
    i, q, u, v = np.asarray(stokes) / np.sqrt(1.0 - np.sum(lm**2))
    linear = (q + 1j * u) * np.exp(2j * meridian_convergence(phase_center, ra_dec))
    q, u = linear.real, linear.imag
    flux = np.array([i + q, u + 1j * v, u - 1j * v, i - q])
    return {"kind": "point", "flux": flux, "ra_dec": ra_dec}
