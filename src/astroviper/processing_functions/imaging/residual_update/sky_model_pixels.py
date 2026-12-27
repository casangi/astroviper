"""The pixels of a sky model that have flux, in place of its planes.

With beam models the imaging cycles need up to three sky models: the one of now, the one from
before the last model update
(:mod:`~astroviper.processing_functions.imaging.residual_update.take_model_step`) and the best one
(:mod:`~astroviper.processing_functions.imaging.residual_update.chi_squared`). Most pixels of a
sky model of points are zero. The arrays of :class:`PixelsWithFlux` never change, so the sky
models share the planes that are the same.

Where the planes are needed, they are zeros of ``numpy.zeros``: the system gives memory only
for the pages of 4 kB that somebody writes.
"""

from typing import NamedTuple

import numpy as np

from astroviper.processing_functions.imaging.utils.row_blocks import (
    copy_planes,
    for_row_blocks,
)

PLANE_DIMS = ("time", "frequency", "polarization", "l", "m")


class PixelsWithFlux(NamedTuple):
    """The pixels of one plane of a sky model that are not zero."""

    #: Their indices into the flat plane, in ascending order. ``None``: ``values`` has all
    #: pixels of the plane, because this takes less memory.
    pixels: np.ndarray | None
    values: np.ndarray

    def is_same(self, other):
        """Whether another plane has flux at the same pixels, and the same."""
        if self.pixels is None or other.pixels is None:
            has_same_pixels = self.pixels is other.pixels
        else:
            has_same_pixels = np.array_equal(self.pixels, other.pixels)
        return self is other or (
            has_same_pixels and np.array_equal(self.values, other.values)
        )

    def write(self, plane):
        """Write the sky model into a plane whose pixels are all zero."""
        if self.pixels is None:
            plane[...] = self.values.reshape(plane.shape)
        else:
            plane.flat[self.pixels] = self.values

    def between(self, start, stop):
        """The pixels ``start`` to ``stop - 1`` of the flat plane, with those that are zero."""
        if self.pixels is None:
            return self.values[start:stop]
        # Limits of another type would make a copy of all pixels.
        limits = np.array([start, stop], self.pixels.dtype)
        first, last = np.searchsorted(self.pixels, limits)
        values = np.zeros(stop - start, self.values.dtype)
        values[self.pixels[first:last] - start] = self.values[first:last]
        return values


#: A plane without flux.
NO_FLUX = PixelsWithFlux(np.zeros(0, np.int32), np.zeros(0, np.float32))


def find_model_pixels(model, processing_function_threads=1):
    """The pixels of a sky model that have flux.

    Parameters
    ----------
    model : xarray.DataArray
        Has the dimensions ``time``, ``frequency``, ``polarization``, ``l`` and ``m``.
    processing_function_threads : int, optional

    Returns
    -------
    dict
        :class:`PixelsWithFlux` for the index ``(time, frequency, polarization)`` of each
        plane.
    """
    planes = model.transpose(*PLANE_DIMS).values
    return {
        plane: find_pixels_with_flux(planes[plane], processing_function_threads)
        for plane in np.ndindex(planes.shape[:3])
    }


def without_pixels(model):
    """A sky model with its name, coordinates and attributes, whose pixels take no memory."""
    nothing = np.broadcast_to(np.zeros((), model.dtype), model.shape)
    return model.copy(deep=False, data=nothing)


def with_pixels(model, model_pixels):
    """A sky model with its planes.

    Parameters
    ----------
    model : xarray.DataArray
        From :func:`without_pixels`, or another image with the dimensions, coordinates and
        attributes. Its pixels are not read.
    model_pixels : dict
        From :func:`find_model_pixels`. The other planes have no flux.

    Returns
    -------
    xarray.DataArray
    """
    model = model.copy(deep=False, data=np.zeros(model.shape, model.dtype))
    planes = model.transpose(*PLANE_DIMS).values
    for plane, pixels in model_pixels.items():
        pixels.write(planes[plane])
    return model


def find_pixels_with_flux(plane, processing_function_threads=1):
    """The pixels of a plane that are not zero.

    Parameters
    ----------
    plane : numpy.ndarray, [n_l, n_m]
    processing_function_threads : int, optional

    Returns
    -------
    PixelsWithFlux
        Copies, never larger than the plane.
    """
    n_pixel = count_pixels_with_flux(plane, processing_function_threads)
    # Indices of 4 bytes are enough for up to 46340 x 46340 pixels.
    index = np.int32 if plane.size <= np.iinfo(np.int32).max else np.int64
    if n_pixel * (np.dtype(index).itemsize + plane.itemsize) > plane.nbytes:
        values = np.empty(plane.shape, plane.dtype)
        copy_planes(values, plane, processing_function_threads)
        return PixelsWithFlux(None, values.reshape(-1))

    def find(rows):
        block = plane[rows].reshape(-1)
        pixels = np.flatnonzero(block)
        first = rows.start * plane.shape[1]
        return (pixels + first).astype(index), block[pixels]

    parts = for_row_blocks(find, plane.shape, processing_function_threads)
    pixels, values = zip(*parts, strict=True)
    return PixelsWithFlux(np.concatenate(pixels), np.concatenate(values))


def count_pixels_with_flux(plane, processing_function_threads=1):
    """How many pixels of a plane, ``[n_l, n_m]``, are not zero."""
    return sum(
        for_row_blocks(
            lambda rows: np.count_nonzero(plane[rows] != 0),
            plane.shape,
            processing_function_threads,
        )
    )


def has_these_pixels(plane, expected, processing_function_threads=1):
    """Whether a plane, ``[n_l, n_m]``, is the one that :class:`PixelsWithFlux` describes."""
    if expected.pixels is None:
        values = expected.values.reshape(plane.shape)
        return all(
            for_row_blocks(
                lambda rows: np.array_equal(plane[rows], values[rows]),
                plane.shape,
                processing_function_threads,
            )
        )
    n_pixel = count_pixels_with_flux(plane, processing_function_threads)
    return n_pixel == len(expected.pixels) and np.array_equal(
        plane.flat[expected.pixels], expected.values
    )
