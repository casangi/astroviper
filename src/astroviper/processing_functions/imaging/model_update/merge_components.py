"""Gather the components that a clean has put beside a point source.

The side lobes of the other sources move the peak of a faint one, often by a pixel, and a
component there takes most of its flux. What it leaves has its peak on the other side of the
source, so the next components stand around the source and take turns: each time the part
``2^(-8 / w^2)`` of what is wrong stays, with ``w`` pixels in the width of the clean beam. That
is 0.6 for 3.4 pixels, but 0.9 for 7.

The components and the residual together still have the shape of one source at the centre of
its pixel. So all of its flux can go there at once.
"""

import numpy as np
from scipy.spatial import cKDTree

from astroviper.processing_functions.imaging.model_update.model_update_levels import (
    find_point_sources,
    is_at_centre,
    largest_residual,
    make_ring,
    pixels_to_widths,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    slices,
)

# Where more pixels than these have a component within one width of the clean beam, the
# emission is extended, or it lies between the pixels.
_MOST_COMPONENTS = 4
# Components that are looked at together.
_N_AT_ONCE = 1 << 13


def merge_components(residual, pixels, components, mask, beam, cell, width_of):
    """Find the components beside a point source, and what puts their flux to its pixel.

    Components that are at most half a width of the clean beam apart belong together, if the
    residual and they, each with the main lobe of its source, look like a point source at
    the centre of a pixel by the rules of
    :func:`~astroviper.processing_functions.imaging.model_update.model_update_levels.point_source_pixels`.
    This pixel gets the whole flux, with what is left in the residual, if this makes the
    largest residual around it smaller. Two components that stand for a source between the
    centres of two pixels leave less than one could, so they stay.

    Parameters
    ----------
    residual : numpy.ndarray, [term, l, m]
        The Taylor terms of a Stokes plane, orthonormal terms, for these components.
    pixels : numpy.ndarray of int, [n]
        The pixels of the sky model, as indices into the flat plane.
    components : numpy.ndarray, [term, n]
        Their flux in the terms and units of ``residual``.
    mask : numpy.ndarray of bool, [l, m]
        The pixels where a component may be placed.
    beam, cell : array_like, [3] and [2]
        See :func:`~astroviper.processing_functions.imaging.model_update.model_update_levels.make_ring`.
    width_of : callable
        ``width_of(pixels, sources)`` tells how many times as wide as the clean beam the
        sources ``[term, n]`` at these pixels are.

    Returns
    -------
    pixels : numpy.ndarray of int, [n]
        The pixels whose component changes, in ascending order. Each belongs to one source.
    change : numpy.ndarray, [n, term]
        What is added to their components. That of a pixel that loses its component is its
        opposite.
    """
    has_component = components.any(axis=0)
    pixels, components = pixels[has_component], components[:, has_component]
    groups = []
    # Without a clean beam, or with one that is narrower than the pixels, the ring is empty.
    if len(pixels) and len(make_ring(beam, cell)[0]):
        groups = _find_groups(residual, pixels, components, beam, cell, width_of)
    is_free = np.ones(len(pixels), dtype=bool)
    found = [(pixels[:0], np.zeros((0, len(residual))))]
    for near, members in groups:
        # What stands beside a source that has changed waits for the next model update.
        if is_free[near].all():
            source = _source_of_group(
                residual, pixels[members], components[:, members], beam, cell, width_of
            )
            if source is not None and mask.flat[source[0]]:
                is_free[near] = False
                found.append(_change(pixels[members], components[:, members], *source))
    pixels, change = (np.concatenate(of_all) for of_all in zip(*found, strict=True))
    order = np.argsort(pixels)
    return pixels[order], change[order]


def _can_be_one_source(steps, to_widths):
    """Whether components that are ``steps`` ``[2, ...]`` pixels apart can belong to one source:
    up to half a width of the clean beam in this direction, as the peak moves farther along a
    long axis, but at least the eight pixels around one."""
    in_widths = np.linalg.norm(np.tensordot(to_widths, steps, axes=1), axis=0)
    return (in_widths <= 0.5) | (np.abs(steps).max(axis=0) <= 1)


def _find_groups(residual, pixels, components, beam, cell, width_of):
    """The components that can belong to one source, around each component that has others
    beside it or that is not at the centre of its source, from the largest one on.

    Returns
    -------
    list of tuple
        ``near``, the components within one width of the clean beam, and ``members``, those of
        them that can belong to the source. The first of both is the component itself.
    """
    n_pixel = residual.shape[2]
    places = np.array(np.divmod(pixels, n_pixel))
    to_widths = pixels_to_widths(beam, cell)
    in_widths = (to_widths @ places).T
    flux = components + residual.reshape(len(residual), -1)[:, pixels]
    tree = cKDTree(in_widths)
    groups = []
    for start in range(0, len(pixels), _N_AT_ONCE):
        some = np.arange(start, min(start + _N_AT_ONCE, len(pixels)))
        # Where there are fewer, the number of all components stands for one.
        _, near = tree.query(
            in_widths[some], k=_MOST_COMPONENTS + 1, distance_upper_bound=1.0
        )
        is_lone = near[:, -1] == len(pixels)
        some, near = some[is_lone], near[is_lone, :-1]
        is_there = near < len(pixels)
        steps = places[:, np.where(is_there, near, 0)] - places[:, some, None]
        is_member = is_there & _can_be_one_source(steps, to_widths)
        is_ready = is_member.sum(axis=1) == 1
        is_ready &= is_at_centre(
            residual,
            flux[:, some],
            pixels[some],
            lambda where, sources: make_ring(
                beam, cell, width=width_of(where, sources)
            ),
        )
        for of_one in np.flatnonzero(~is_ready):
            groups.append(
                (near[of_one, is_there[of_one]], near[of_one, is_member[of_one]])
            )
    size = np.einsum("tn,tn->n", components, components)
    return sorted(groups, key=lambda group: -size[group[1][0]])


def _source_of_group(residual, pixels, components, beam, cell, width_of):
    """The one source that some components stand for: its pixel and its flux ``[term]``, or
    ``None``. The first component is the one in the middle."""
    n_term, *shape = residual.shape
    places = np.array(np.divmod(pixels, shape[1]))
    middle = places[:, 0]
    to_widths = pixels_to_widths(beam, cell)
    # One width around a pixel that is up to half a width away, or beside the first one.
    beside = np.ceil(1.5 * max(beam[:2]) / np.abs(cell)).astype(int) + 1
    start = np.maximum(middle - beside, 0)
    stop = np.minimum(middle + beside + 1, shape)
    part = residual[(slice(None), *slices(start, stop))].astype(float)
    around = np.mgrid[slices(start, stop)]

    def lobes(pixels, sources):
        """The main lobes ``[n, l, m]`` with the peak 1, and the distances in widths of the
        clean beam."""
        places = np.array(np.divmod(pixels, shape[1]))
        steps = around[:, None] - places[..., None, None]
        distance = np.linalg.norm(np.tensordot(to_widths, steps, axes=1), axis=0)
        width = np.reshape(width_of(pixels, sources), (-1, 1, 1))
        return 0.5 ** (4 * np.square(distance / width)), distance

    both = part + np.tensordot(components, lobes(pixels, components)[0], axes=1)
    size = np.einsum("tlm,tlm->lm", both, both)
    size[~_can_be_one_source(around - middle[:, None, None], to_widths)] = -1.0
    place = np.array(np.unravel_index(np.argmax(size), size.shape))
    pixel = np.ravel_multi_index(start + place, shape)
    if len(pixels) == 1 and pixels[0] == pixel:
        return None
    flux = both[(slice(None), *place)]
    is_point_source, _ = find_point_sources(
        both,
        np.zeros((n_term, 1)),
        np.array([np.ravel_multi_index(place, size.shape)]),
        lambda where, sources: make_ring(
            beam, cell, width=width_of(np.full(len(where), pixel), sources)
        ),
    )
    if not len(is_point_source):
        return None
    (lobe,), (distance,) = lobes(np.array([pixel]), flux[:, None])
    left = both - flux[:, None, None] * lobe
    is_near = distance <= 1.0
    if largest_residual(left, is_near) >= largest_residual(part, is_near):
        return None
    return pixel, flux


def _change(pixels, components, pixel, flux):
    """The pixels of a group and of its source, and what is added to their components
    ``[n, term]``."""
    where = np.union1d(pixels, pixel)
    change = np.zeros((len(where), len(flux)))
    change[np.searchsorted(where, pixels)] = -components.T
    change[np.searchsorted(where, pixel)] += flux
    return where, change
