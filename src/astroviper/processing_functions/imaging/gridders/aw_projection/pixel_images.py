"""Images of a sky model that is not zero in a few pixels only, without their zeros.

A prediction takes the images of a model as an array ``[n_time, n_plane, n_polarization, n_l,
n_m]``. Those of faint pixels can have 1e5 pixels with flux of 1e8. :class:`PixelImages` stands
in for the array: it has its ``shape`` and ``dtype``, and the predictions of ``aw_projection``
read it as they read the array.
"""

import numpy as np


class PixelImages:
    """The images of some planes that have flux in the same pixels.

    Parameters
    ----------
    values : numpy.ndarray, [n_plane, n_polarization, n_pixel], Jy
    l_index, m_index : numpy.ndarray, [n_pixel] int
        The pixels. Each is there once.
    image_shape : tuple of int
        ``(n_l, n_m)``.
    """

    def __init__(self, values, l_index, m_index, image_shape):
        order = np.lexsort((m_index, l_index))
        self._values = values[..., order]
        self._pixels = l_index[order], m_index[order]
        self.shape = (1, *values.shape[:2], *image_shape)
        self.dtype = values.dtype

    def __getitem__(self, plane):
        """The :class:`PixelImage` of a plane ``(0, i_plane, i_polarization)``."""
        _, *of_values = plane
        return PixelImage(
            self._values[tuple(of_values)], *self._pixels, self.shape[-2:]
        )


class PixelImage:
    """An image ``[n_l, n_m]`` with the flux ``values [n_pixel]`` in the pixels ``l_index`` and
    ``m_index``, sorted by ``l_index``."""

    def __init__(self, values, l_index, m_index, shape):
        self.values, self.l_index, self.m_index = values, l_index, m_index
        self.shape, self.dtype = tuple(shape), values.dtype

    def any(self):
        return self.values.any()

    def __getitem__(self, block):
        """A part of the image as an array, for two slices with a step of 1."""
        rows, columns = (
            range(n)[of_axis] for n, of_axis in zip(self.shape, block, strict=True)
        )
        part = np.zeros((len(rows), len(columns)), self.dtype)
        pixels = slice(*np.searchsorted(self.l_index, (rows.start, rows.stop)))
        m_index = self.m_index[pixels]
        is_inside = (m_index >= columns.start) & (m_index < columns.stop)
        place = self.l_index[pixels] - rows.start, m_index - columns.start
        part[tuple(index[is_inside] for index in place)] = self.values[pixels][
            is_inside
        ]
        return part
