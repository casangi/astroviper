"""The Stokes planes of an image, made from one correlation after the other.

An image of a correlation is complex, and each Stokes plane is made from two of them. A gridder
with layers in w finishes the images one by one. So each can be divided by its sum of weights
and go into its Stokes planes at once, and the four are not in memory together. The pixels get
the same bits as from
:func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`.
"""

import numpy as np

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)


class StokesPlanes:
    """Takes the place of the array to which a gridder with layers adds four correlations."""

    def __init__(self, image, correlations, complex_dtype, *, stokes_weights=None):
        """
        Parameters
        ----------
        image : numpy.ndarray of float, [n_time, n_frequency, 4, n_l, n_m]
            Zeros. The planes I, Q, U and V are added to them.
        correlations : sequence of str
            ``RR, RL, LR, LL`` or ``XX, XY, YX, YY``: which correlation each plane is for the
            gridder, in any order.
        complex_dtype : numpy.dtype or type
            Precision of the images of the correlations.
        stokes_weights : numpy.ndarray, [n_time, n_frequency, 4], optional
            Weight of each normalized correlation in the sums over channels.
            The default gives a normalized image for each channel.
        """
        matrix, labels, _ = select_transform_matrix(frozenset(correlations), "stokes")
        self._factors = [
            matrix[:, labels.index(label)].tolist() for label in correlations
        ]
        self._image = image
        self._weights = stokes_weights
        self._dtype = np.dtype(complex_dtype)
        self.shape = image.shape

    def correlation(self, plane, normalization=None):
        """What a gridder takes for the image of a correlation, see :func:`images_of_planes`.
        Without ``normalization`` the added values are divided by the sum of weights already."""
        *time_and_frequency, correlation = plane
        factors = self._factors[correlation]
        if self._weights is not None:
            weight = float(self._weights[tuple(plane)])
            factors = [factor * weight for factor in factors]
        return _Correlation(
            self._image[tuple(time_and_frequency)],
            factors,
            normalization,
            self._dtype,
        )


class _Correlation:
    """The image of a correlation. It has the shape and the type of an array."""

    def __init__(self, stokes, factors, normalization, dtype):
        self._stokes, self._factors = stokes, factors
        self._normalization = normalization
        self.shape, self.dtype = stokes.shape[1:], dtype

    def add(self, rows, values):
        """Add ``values`` of some rows, over the sum of weights, to the Stokes planes."""
        # In the order and the precision of an image in memory.
        values = values.astype(self.dtype, copy=False)
        if self._normalization is not None:
            weight = self._normalization[0]
            values = np.divide(
                values,
                weight if weight != 0 else np.float64(1),
                out=np.empty(values.shape, self.dtype),
            )
        for plane, factor in zip(self._stokes, self._factors, strict=True):
            if factor.real:
                np.add(plane[rows], factor.real * values.real, out=plane[rows])
            elif factor.imag:
                np.add(plane[rows], -factor.imag * values.imag, out=plane[rows])


def images_of_planes(grid, planes, normalization):
    """The images of some planes, for the kernel of a gridder with layers.

    Parameters
    ----------
    grid : numpy.ndarray or StokesPlanes, [n_time, n_frequency, n_polarization, n_l, n_m]
    planes : sequence of tuple of int
        ``(time, frequency, polarization)`` of each image.
    normalization : numpy.ndarray of float, [n_image]
        The sums of weights. That of an image must be complete before the kernel adds its
        pixels with :func:`add_to_image`, and there must be no pixels after them.

    Returns
    -------
    list
        For each image an array ``[n_l, n_m]``, or an object with its shape and type.
    """
    if isinstance(grid, np.ndarray):
        return [grid[plane] for plane in planes]
    return [grid.correlation(p, normalization[i : i + 1]) for i, p in enumerate(planes)]


def add_to_image(image, rows, values):
    """Add ``values [n_row, n_m]`` to some rows of an image of :func:`images_of_planes`. Calls
    for different rows can run at the same time."""
    if isinstance(image, np.ndarray):
        np.add(image[rows], values, out=image[rows], casting="same_kind")
    else:
        image.add(rows, values)
