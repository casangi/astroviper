"""The pixels of an image as point sources.

A pixel holds a flux density and is a point source at its centre. Its spectrum is that of an
image cube (:func:`image_point_sources`) or of Taylor terms (:func:`taylor_point_sources`).
Q and U refer to north at the pixel, or to the axis ``m`` of the image, carried from the
tangent point along the great circle to the pixel. The two differ by :func:`turn_of_north`,
and with this angle ``t``

    Q + i U relative to north = (Q + i U relative to the axis m) * exp(2 i t)
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import starmap

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    DIRECTION_FRAMES,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
    meridian_convergence,
)
from astroviper.utils.polarization_labels import polarization_basis
from astroviper.utils.value_checks import require_shape

STOKES = ("I", "Q", "U", "V")
# What Q and U of the pixels refer to: north at the pixel, or the axis m of the image.
POLARIZATION_FRAMES = ("north", "image_axes")
# Memory of the arrays for one block of pixels, here and in the kernel.
PIXEL_BLOCK_BYTES = 32 << 20
# Pixels whose flux is checked at a time: they fit into the cache of a core.
_CHECKED_PIXELS = 1 << 18


def image_reference_direction(
    img_xds: xr.Dataset,
) -> tuple[np.ndarray, str] | None:
    """Direction of ``l = m = 0`` and its frame, from ``coordinate_system_info``.

    Parameters
    ----------
    img_xds : xarray.Dataset

    Returns
    -------
    tuple or None
        The right ascension and declination, ``numpy.ndarray`` ``[2]`` in rad, and
        the frame, ``"icrs"`` or ``"fk5"``. ``None`` for an image without
        ``coordinate_system_info``.

    Raises
    ------
    ValueError
        For another projection than SIN, a rotation, or another frame.
    """
    info = img_xds.attrs.get("coordinate_system_info")
    if info is None:
        return None
    projection = str(info.get("projection", "SIN"))
    parameters = np.asarray(info.get("projection_parameters", [0.0, 0.0]))
    matrix = np.asarray(info.get("pixel_coordinate_transformation_matrix", np.eye(2)))
    # The angle of the pole of the projection (LONPOLE) turns the image, too.
    pole = info.get("native_pole_direction", {"data": [np.pi, 0.0]})["data"][0]
    if (
        projection != "SIN"
        or np.any(parameters != 0)
        or np.any(matrix != np.eye(2))
        or abs(np.exp(1j * pole) + 1.0) > 1e-12
    ):
        raise ValueError(
            "The image must have a SIN projection without parameters and without a "
            f"rotation, got {projection!r}, {parameters.tolist()}, {matrix.tolist()} and "
            f"a native pole at {pole} rad."
        )
    reference = info["reference_direction"]
    frame = str(reference["attrs"]["frame"]).lower()
    equinox = str(reference["attrs"].get("equinox", "j2000")).lower()
    if frame not in DIRECTION_FRAMES or not equinox.startswith("j2000"):
        raise ValueError(
            f"The image must have a direction in one of the frames {DIRECTION_FRAMES} "
            f"(equinox J2000), got {frame!r} and {equinox!r}."
        )
    return np.asarray(reference["data"], dtype=np.float64).reshape(2), frame


def stokes_labels(labels: Sequence[str]) -> list[str]:
    """The Stokes parameters of the planes of an image, from its polarization labels.

    Raises
    ------
    ValueError
        For another label than ``I, Q, U, V``, or one that is there twice.
    """
    stokes = [str(label) for label in labels]
    if not set(stokes) <= set(STOKES) or len(set(stokes)) != len(stokes):
        raise ValueError(f"The image must have planes of {STOKES}, got {stokes}.")
    return stokes


def turn_of_north(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    reference_direction: np.ndarray,
) -> np.ndarray:
    """Angle from north at each pixel to the axis ``m``.

    Parameters
    ----------
    l, m : numpy.ndarray, [n_l], [n_m]
        Direction cosines of the pixels.
    reference_direction : numpy.ndarray, [2], rad
        Right ascension and declination of ``l = m = 0``.

    Returns
    -------
    numpy.ndarray, [n_l, n_m], rad
        Through east. 0 outside of the celestial sphere.
    """
    l, m = (np.asarray(axis, dtype=np.float64) for axis in (l, m))  # noqa: E741
    lm = np.stack(np.meshgrid(l, m, indexing="ij"), axis=-1)
    lm[1.0 - lm[..., 0] ** 2 - lm[..., 1] ** 2 <= 0.0] = 0.0
    return meridian_convergence(
        reference_direction, inverse_sin_project(reference_direction, lm)
    )


def brightest_pixels(planes: np.ndarray, n_pixels: int) -> np.ndarray:
    """The pixels with the largest absolute value in any plane.

    Parameters
    ----------
    planes : numpy.ndarray, [n_stokes, n_l, n_m]
        Finite values.
    n_pixels : int

    Returns
    -------
    numpy.ndarray, [n_l, n_m] bool
        True for ``n_pixels`` pixels, or for all that are not 0 if there are
        fewer. Of equal pixels the first ones are taken.

    Raises
    ------
    ValueError
        If ``n_pixels`` is negative or a pixel is not finite.
    """
    if n_pixels < 0:
        raise ValueError(f"n_pixels must be at least 0, got {n_pixels}.")
    _, n_l, n_m = planes.shape
    n_rows = max(1, _CHECKED_PIXELS // max(n_m, 1))
    parts = [slice(first, first + n_rows) for first in range(0, n_l, n_rows)]

    def peak(rows):
        largest = np.abs(planes[0, rows])
        for plane in planes[1:]:
            np.maximum(largest, np.abs(plane[rows]), out=largest)
        return largest

    # The memory of a new array is only that of the values that are written to it.
    values, n_values, not_finite = np.empty(n_l * n_m, dtype=planes.dtype), 0, 0
    for rows in parts:
        of_rows = peak(rows)
        not_finite += np.count_nonzero(~np.isfinite(of_rows))
        of_rows = of_rows[of_rows > 0]
        values[n_values : n_values + of_rows.size] = of_rows
        n_values += of_rows.size
    if not_finite:
        raise ValueError(f"planes is not finite at {not_finite} pixels.")
    values = values[:n_values]
    limit = 0.0
    if values.size > n_pixels:
        # The largest value that is not taken. To sort all pixels takes ten times as long.
        place = values.size - n_pixels - 1
        values.partition(place)
        limit = values[place]
    n_missing = max(0, n_pixels - np.count_nonzero(values > limit)) if limit else 0
    del values
    selected = np.empty((n_l, n_m), dtype=bool)
    for rows in parts:
        of_rows = peak(rows)
        np.greater(of_rows, limit, out=selected[rows])
        if n_missing:
            equal = np.flatnonzero(of_rows == limit)[:n_missing]
            selected[rows].reshape(-1)[equal] = True
            n_missing -= equal.size
    return selected


def pixels_with_flux(
    planes: np.ndarray,
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    image_channels: Sequence[int],
    primary_beam: np.ndarray | None = None,
    selection: np.ndarray | None = None,
) -> np.ndarray:
    """The pixels that are not 0 in one of ``image_channels``.

    With a selection only its pixels are read, not the whole image.

    Parameters
    ----------
    planes, l, m, primary_beam, selection
        As for :func:`image_point_sources`.
    image_channels : sequence of int
        Channels of the image.

    Returns
    -------
    numpy.ndarray, [n_l, n_m] bool

    Raises
    ------
    ValueError
        For a selected pixel without a flux density or a direction, as in
        :func:`image_point_sources`.
    """
    if selection is None:
        selection = np.zeros((l.size, m.size), dtype=bool)
        for i in image_channels:
            for plane in planes[i]:
                selection |= plane != 0
    selection = np.asarray(selection, dtype=bool)
    has_flux = np.zeros((l.size, m.size), dtype=bool)
    n_wrong = np.zeros(3, dtype=int)
    n_rows = max(1, _CHECKED_PIXELS // m.size)
    for first in range(0, l.size, n_rows):
        rows = slice(first, first + n_rows)
        # For a mask with two axes numpy.nonzero takes ten times as long.
        pixels = np.flatnonzero(selection[rows])
        in_image, not_finite, without_beam = np.zeros((3, pixels.size), dtype=bool)
        for i in image_channels:
            flux = planes[i][:, rows].reshape(len(planes[i]), -1).take(pixels, axis=1)
            in_channel = np.any(flux != 0, axis=0)
            in_image |= in_channel
            not_finite |= in_channel & ~np.isfinite(flux).all(axis=0)
            if primary_beam is not None:
                beam = primary_beam[i][rows].reshape(-1)[pixels]
                without_beam |= in_channel & (~np.isfinite(beam) | (beam == 0))
        has_flux[rows].reshape(-1)[pixels] = in_image
        i_l, i_m = np.divmod(pixels, m.size)
        outside = in_image & (1.0 - l[rows][i_l] ** 2 - m[i_m] ** 2 <= 0.0)
        n_wrong += np.count_nonzero([not_finite, without_beam, outside], axis=1)
    for problem, n_pixel in zip(
        (
            "planes is not finite",
            "primary_beam is 0 or not finite",
            "l**2 + m**2 is 1 or more, outside of the celestial sphere,",
        ),
        n_wrong,
        strict=True,
    ):
        if n_pixel:
            raise ValueError(
                f"{problem} at {n_pixel} of the {np.count_nonzero(has_flux)} pixels "
                "with flux."
            )
    return has_flux


def image_point_sources(
    planes: np.ndarray,
    stokes: Sequence[str],
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    reference_direction: np.ndarray,
    polarization: Sequence[str],
    image_channel: np.ndarray,
    primary_beam: np.ndarray | None = None,
    selection: np.ndarray | None = None,
    frame: str = "icrs",
    direction_frame: str = "icrs",
    n_phase_center: int = 1,
    block_bytes: int = PIXEL_BLOCK_BYTES,
    polarization_frame: str = "north",
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The pixels of an image that are not 0 as point sources, block by block.

    Parameters
    ----------
    planes : numpy.ndarray, [n_image_channel, n_stokes, n_l, n_m], Jy/pixel
    stokes : sequence of str
        Stokes parameters of the planes. One that is not there is zero.
    l, m : numpy.ndarray, [n_l], [n_m]
        Direction cosines of the pixels in a SIN projection.
    reference_direction : numpy.ndarray, [2], rad
        Right ascension and declination of ``l = m = 0`` in ``frame``.
    polarization : sequence of str
        Correlations of the data, which tell the kind of the receptors.
    image_channel : numpy.ndarray, [n_frequency] int
        Channel of the image for each channel of the data.
    primary_beam : numpy.ndarray, [n_image_channel, n_l, n_m], optional
        The flux is the image divided by it. The image is not copied. The beam is not
        used where the image is 0: it can be 0 in an empty channel.
    selection : numpy.ndarray, [n_l, n_m] bool, optional
        Pixels to take. ``None``: all, for which the whole image is read.
    frame, direction_frame : {"icrs", "fk5"}
        Frames of the image and of the result.
    n_phase_center : int, optional
        Rows of ``phase_center_ra_dec`` of the antenna response
        (:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`).
        The directions of the pixels from each of them take memory.
    block_bytes : int, optional
        Memory of the arrays for one block, here and in the kernel.
    polarization_frame : {"north", "image_axes"}, optional
        What Q and U of ``planes`` refer to: north at each pixel, or the axis ``m`` of the
        image, carried from the tangent point to the pixel. A pixel with Q only then has a
        U relative to north, too.

    Yields
    ------
    flux : numpy.ndarray, [n_pixel, 1, n_frequency | 1, 4] complex128, Jy
        In the four correlations, relative to north at the pixel. One channel if all
        channels of the data have the same one of the image.
    ra_dec : numpy.ndarray, [1, n_pixel, 2], rad
        Directions of the pixels in ``direction_frame``.

    Raises
    ------
    ValueError
        Before the first block: for a wrong shape, a label, a frame or a channel that does
        not exist, or a selected pixel without a flux density or a direction. Its value is
        not finite, its primary beam is 0 or not finite in a channel where the image is
        not 0, or it is outside of the celestial sphere.
    """
    stokes = stokes_labels(stokes)
    l, m, reference_direction = (  # noqa: E741
        np.asarray(values, dtype=np.float64) for values in (l, m, reference_direction)
    )
    channel = np.asarray(image_channel)
    sizes = {
        "n_image_channel": len(planes),
        "n_stokes": len(stokes),
        "n_l": l.size,
        "n_m": m.size,
        "n_frequency": channel.size,
    }
    for name, values, axes in (
        ("l", l, "n_l"),
        ("m", m, "n_m"),
        ("reference_direction", reference_direction, "2"),
        ("image_channel", channel, "n_frequency"),
        ("planes", planes, "n_image_channel, n_stokes, n_l, n_m"),
        ("primary_beam", primary_beam, "n_image_channel, n_l, n_m"),
        ("selection", selection, "n_l, n_m"),
    ):
        if values is not None:
            require_shape(name, values, axes, **sizes)
    if not np.isin(channel, np.arange(len(planes))).all():
        raise ValueError(
            f"image_channel must hold numbers 0 .. {len(planes) - 1} of the channels of "
            f"the image, got {channel}."
        )
    used = np.unique(channel)
    if used.size == 1:
        channel = used
    with_flux = pixels_with_flux(planes, l, m, used, primary_beam, selection)
    i_l, i_m = np.divmod(np.flatnonzero(with_flux), m.size)

    def pixels_of(block):
        block_l, block_m = i_l[block], i_m[block]
        pixels = planes[channel[:, None], :, block_l, block_m]
        if primary_beam is not None:
            beam = primary_beam[channel[:, None], block_l, block_m]
            pixels = np.divide(
                pixels,
                beam[..., None],
                out=np.zeros(pixels.shape),
                where=pixels != 0,
                dtype=np.float64,
            )
        return np.stack([l[block_l], m[block_m]], axis=-1), pixels

    blocks = _blocks(i_l.size, channel.size, n_phase_center, block_bytes)
    yield from _in_correlations(
        map(pixels_of, blocks),
        stokes,
        reference_direction,
        polarization,
        frame,
        direction_frame,
        polarization_frame,
    )


def taylor_point_sources(
    flux: np.ndarray,
    lm: np.ndarray,
    x: np.ndarray,
    reference_direction: np.ndarray,
    polarization: Sequence[str],
    frame: str = "icrs",
    direction_frame: str = "icrs",
    n_phase_center: int = 1,
    block_bytes: int = PIXEL_BLOCK_BYTES,
    polarization_frame: str = "north",
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Pixels with the Taylor terms of a spectrum as point sources, block by block.

    The flux density in a channel of the data is ``sum_t flux[:, t] x**t``.

    Parameters
    ----------
    flux : numpy.ndarray, [n_pixel, n_taylor_terms, 4], Jy
        Stokes I, Q, U, V of the sky, without a primary beam.
    lm : numpy.ndarray, [n_pixel, 2]
        Direction cosines of the pixels in a SIN projection.
    x : numpy.ndarray, [n_frequency]
        The Taylor variable of each channel of the data
        (:func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`).
    reference_direction, polarization, frame, direction_frame, n_phase_center, block_bytes, polarization_frame
        As for :func:`image_point_sources`.

    Returns
    -------
    iterator of tuple
        For each block the flux, ``[n_pixel, 1, n_frequency | 1, 4]`` complex128 in Jy, in
        the four correlations and relative to north at the pixel, with one channel for one
        Taylor term; and the directions, ``[1, n_pixel, 2]`` in rad, in ``direction_frame``.

    Raises
    ------
    ValueError
        For a wrong shape or frame, a flux that is not finite, or a pixel outside of the
        celestial sphere.
    """
    flux, lm, x, reference_direction = (
        np.asarray(values, dtype=np.float64)
        for values in (flux, lm, x, reference_direction)
    )
    n_taylor_terms = flux.shape[1] if flux.ndim == 3 else "n_taylor_terms"
    for name, values, axes in (
        ("flux", flux, "n_pixel, n_taylor_terms, 4"),
        ("lm", lm, "n_pixel, 2"),
        ("x", x, "n_frequency"),
        ("reference_direction", reference_direction, "2"),
    ):
        require_shape(
            name,
            values,
            axes,
            n_pixel=len(flux),
            n_taylor_terms=n_taylor_terms,
            n_frequency=x.size,
        )
    for problem, pixels in (
        ("flux is not finite", ~np.isfinite(flux).all(axis=(1, 2))),
        ("lm is not in the celestial sphere", ~(np.sum(lm**2, axis=1) < 1.0)),
    ):
        if pixels.any():
            raise ValueError(
                f"{problem} at {np.count_nonzero(pixels)} of the {len(flux)} pixels."
            )
    if n_taylor_terms == 1:
        x = x[:1]
    powers = x[:, None] ** np.arange(n_taylor_terms)

    def pixels_of(block):
        return lm[block], np.einsum("ft,ptc->fpc", powers, flux[block])

    blocks = _blocks(len(flux), x.size, n_phase_center, block_bytes)
    return _in_correlations(
        map(pixels_of, blocks),
        STOKES,
        reference_direction,
        polarization,
        frame,
        direction_frame,
        polarization_frame,
    )


def _blocks(
    n_pixel: int, n_channel: int, n_phase_center: int, block_bytes: int
) -> Iterator[slice]:
    """Blocks of the pixels whose arrays take ``block_bytes``, here and in the kernel."""
    # A pixel takes about 100 bytes for its direction, 100 for each phase centre
    # and 200 for the flux in each channel.
    n_block = max(1, block_bytes // (100 * (1 + n_phase_center + 2 * n_channel)))
    for start in range(0, n_pixel, n_block):
        yield slice(start, start + n_block)


def _in_correlations(
    pixels_of_blocks: Iterable[tuple[np.ndarray, np.ndarray]],
    stokes: Sequence[str],
    reference_direction: np.ndarray,
    polarization: Sequence[str],
    frame: str,
    direction_frame: str,
    polarization_frame: str,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The flux in the correlations and the directions that :func:`image_point_sources` yields.

    Each block of pixels has their direction cosines ``[n_pixel, 2]`` and their flux
    ``[n_channel, n_pixel, n_stokes]`` in the Stokes parameters ``stokes``. The parameters
    are checked at the call, not at the first block.
    """
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        select_transform_matrix,
    )

    if polarization_frame not in POLARIZATION_FRAMES:
        raise ValueError(
            f"polarization_frame must be one of {POLARIZATION_FRAMES}, got "
            f"{polarization_frame!r}."
        )
    basis = "circular" if polarization_basis(polarization) == ("R", "L") else "linear"
    matrix, _, _ = select_transform_matrix(frozenset(STOKES), basis)
    given = [STOKES.index(label) for label in stokes]
    if polarization_frame == "north":
        matrix = matrix[:, given]

    def of_block(lm, pixels):
        direction = inverse_sin_project(reference_direction, lm)
        ra_dec = direction
        if frame != direction_frame:
            from astropy.coordinates import SkyCoord

            converted = SkyCoord(*ra_dec.T, unit="rad", frame=frame).transform_to(
                direction_frame
            )
            ra_dec = np.stack([converted.ra.rad, converted.dec.rad], axis=-1)
        if polarization_frame == "image_axes":
            relative_to_axes = pixels
            pixels = np.zeros((*pixels.shape[:2], len(STOKES)))
            pixels[..., given] = relative_to_axes
            turn = meridian_convergence(reference_direction, direction)
            linear = (pixels[..., 1] + 1j * pixels[..., 2]) * np.exp(2j * turn)
            pixels[..., 1], pixels[..., 2] = linear.real, linear.imag
        flux = np.einsum("ps,cis->icp", matrix, pixels)
        return flux[:, None], ra_dec[None]

    return starmap(of_block, pixels_of_blocks)
