"""The regions of an image, and the point spread function of each region of a mosaic."""

from itertools import pairwise

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.image_analysis.image_statistics import (
    plane_abs_max,
)
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_support,
)
from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
    point_spread_function_gaussian_fit,
)
from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
    check_region_size,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    cut_psf,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    count_orthonormal_terms,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    flat_noise_stokes_i,
)
from astroviper.processing_functions.imaging.residual_update.make_residual_image import (
    make_residual_image,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import plane_zero
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from astroviper.utils.data_tree import release_data_tree
from astroviper.utils.polarization_labels import polarization_index

# The window of a PSF is this many regions wide. The components that a model update keeps
# lie in the region, and the deconvolver cleans half a region more on each side. What a
# source leaves farther away waits for the next residual update. In the tests a wider window
# saved no cycle for point sources and for extended emission inside the image, with model
# updates down to half of the peak. Far below that, what bright extended emission beside the
# image leaves there adds up, and a window can diverge.
_WINDOW_REGIONS = 3
# It reaches at least this many major axes of the clean beam to each side of the peak. This
# counts for regions of a few beams: their sources are near each other, and the strongest side
# lobes are near the main lobe.
_WINDOW_MAJOR_AXES = 8
# A small mosaic keeps the whole PSFs: up to this many pixels in one channel, 32 MB. To cut
# them saves nothing there. And with few antennas and integrations the side lobes far from a
# source can be as strong as its main lobe: a model update that cleans below them takes them
# for sources if the window does not hold them.
_WHOLE_PSF_PIXELS = 2**23
# With more than one channel the Taylor functions are stored one region at a time. So
# they stay whole up to this many bytes for all regions and orders, less than half of what the
# windows of an image of 7200 x 7200 pixels take with two Taylor terms. An image of 745 x 745
# pixels with 56 regions and three terms is just below it.
_WHOLE_FUNCTIONS_BYTES = 2_500_000_000
# A PSF whose RMS beyond the window is larger than this part of its peak has strong side lobes
# there. In tests with 20 sources without noise a snapshot of the VLA in its D configuration, two
# integrations of 8 channels, had 0.023. With windows two of ten fields ended above 1e-6 of the
# brightest source and six had false components, with whole functions none. Arrays and times with
# 0.012 or less had neither.
_LARGEST_RMS_BEYOND_WINDOW = 0.02
# The main lobe is fitted and subtracted in this many pixels.
_MAIN_LOBE_PIXELS = 256

_VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")


def region_edges(coordinate, psf_region_size):
    """Pixels at which the squares of a mosaic begin and end along one axis of the image.

    Parameters
    ----------
    coordinate : numpy.ndarray, [n], rad
        The coordinate ``l`` or ``m`` of the image.
    psf_region_size : float, rad

    Returns
    -------
    numpy.ndarray, [n_square + 1] int
        The sides of the squares are equal to one pixel, and at most ``psf_region_size``
        before they are rounded to pixels.

    Raises
    ------
    ValueError
        If ``psf_region_size`` is smaller than a pixel.
    """
    cell = abs(coordinate[1] - coordinate[0])
    check_region_size(psf_region_size, cell)
    n_square = int(np.ceil(coordinate.size * cell / psf_region_size - 1e-6))
    return np.round(np.linspace(0, coordinate.size, n_square + 1)).astype(int)


def region_margin(img_xds, psf_region_size):
    """How far beyond the image its regions need a normalization: the side of a square, in
    rad.

    The PSF of a region is made at one place and moved to each source in the square. So it
    is made as far beyond the image as a source can be from this place.
    """
    return max(
        np.diff(region_edges(axis, psf_region_size)).max() * abs(axis[1] - axis[0])
        for axis in (img_xds.l.values, img_xds.m.values)
    )


def region_squares(img_xds, psf_region_size):
    """The squares of a mosaic.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image. Its coordinates ``l`` and ``m`` are read.
    psf_region_size : float, rad

    Returns
    -------
    numpy.ndarray, [n_square, 4] int
        The first pixel of each square and the one after its last along ``l``, and the same
        along ``m``, from :func:`region_edges`.
    """
    edges = [region_edges(img_xds[axis].values, psf_region_size) for axis in ("l", "m")]
    return np.array(
        [
            (*rows, *columns)
            for rows in pairwise(edges[0])
            for columns in pairwise(edges[1])
        ]
    )


def make_regions(
    img_xds,
    psf_region_size,
    primary_beam_limit,
    taylor_normalization_xds=None,
    processing_function_threads=1,
    *,
    image_data_group_name="residual",
):
    """Divide an image into the regions that a model update cleans with their own PSFs.

    The image is divided into squares. A square in which ``PRIMARY_BEAM`` reaches
    ``primary_beam_limit`` is a region with the PSF of a source at one place in it: at the
    pixel nearest to the mean place of these pixels, weighted with ``PRIMARY_BEAM``. At the
    edge of a mosaic the middle of a square may see nothing. Another square takes the PSF of
    the nearest region.

    In a continuum image the source is at the nearest of the pixels with the most Taylor
    terms. Otherwise a model update could not clean the last terms of the others.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with one time, ``PRIMARY_BEAM`` and the clean beam. It stays as it is.
    psf_region_size : float, rad
        Largest side of a square, before it is rounded to pixels.
    primary_beam_limit : float
        The smallest ``PRIMARY_BEAM`` where a pixel can be cleaned, as for the clean mask.
    taylor_normalization_xds : xarray.Dataset, optional
        For a continuum image with Taylor terms: from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    processing_function_threads : int, optional
        Threads that count the Taylor terms.
    image_data_group_name : str, optional
        Data group of the image with the primary beam and the clean beam.

    Returns
    -------
    xarray.Dataset
        - ``SQUARE_PIXELS`` ``(square, 4)``: the squares that cover the image, each with its
          first pixel and the one after its last along ``l``, and the same along ``m``.
        - ``SQUARE_OF_REGION`` ``(region)``: the square of each region.
        - ``REGION_CENTER_PIXEL`` ``(frequency, region, 2)``: the pixel of the source along
          ``l`` and ``m``, -1 in a channel in which the region has no PSF. A continuum image
          has one channel.
        - ``REGION_OF_SQUARE`` ``(frequency, square)``: the region whose PSF a square takes.
        - ``HALF_WINDOW_PIXELS`` ``(frequency, 2)``: half of the pixels of the window of a
          PSF along ``l`` and ``m``. The window is three regions wide, or 16 major axes of
          the clean beam if that is more. It holds the whole PSF, which is twice as wide as
          the image, if all regions take at most 32 MB per channel. With several channels
          in a continuum image the limit is 2.5 GB for all Taylor orders. If its PSF
          has strong side lobes beyond its window, a warning tells how strong they are.

        The coordinates ``l_window`` and ``m_window`` of the PSFs are the offsets from their
        peak in rad, for the largest window. The peak is at the pixel ``n // 2``.

    Raises
    ------
    ValueError
        If ``psf_region_size`` is smaller than a pixel.
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_name]

    def of_channels(role):
        """``[frequency, polarization, ...]`` of a role of the data group."""
        product = img_xds[data_group[role]].isel(time=0)
        if "frequency" not in product.dims:
            # A continuum image has the axis of the Taylor orders instead.
            product = plane_zero(product).expand_dims("frequency")
        return product.transpose("frequency", "polarization", ...)

    squares = region_squares(img_xds, psf_region_size)
    n_taylor_terms = n_terms_of_pixels = None
    if taylor_normalization_xds is not None:
        n_taylor_terms = taylor_normalization_xds.sizes["taylor_term"]
        n_terms_of_pixels = count_orthonormal_terms(
            taylor_normalization_xds, img_xds, processing_function_threads
        )
    # The primary beam is the same in all polarization planes.
    primary_beam = of_channels("primary_beam")[:, 0].transpose("frequency", "l", "m")
    center = _source_pixels(
        primary_beam.values, squares, primary_beam_limit, n_terms_of_pixels
    )
    has_source = center[..., 0] >= 0
    # An image without any data keeps one region, whose PSF is 0.
    kept = np.flatnonzero(has_source.any(axis=0)) if has_source.any() else [0]
    center, has_source = center[:, kept], has_source[:, kept]

    step = np.array([np.diff(img_xds[axis].values[:2]).item() for axis in ("l", "m")])
    clean_beam = of_channels("beam_fit_params_point_spread_function").values
    # A fit that failed gives no number.
    major = np.nan_to_num(clean_beam[..., 0]).max(axis=1)
    n_channels = (
        None
        if taylor_normalization_xds is None
        else taylor_normalization_xds.sizes["image_channel"]
    )
    n_half = np.array(
        [
            _half_window(squares, beam / np.abs(step), n_taylor_terms, n_channels)
            for beam in major
        ]
    )
    if n_taylor_terms is not None:
        psf = of_channels("point_spread_function")[0, 0].transpose("l", "m")
        _warn_of_side_lobes_beyond(psf.values, n_half[0])
    n_l, n_m = n_half.max(axis=0)
    return xr.Dataset(
        {
            "SQUARE_PIXELS": (("square", "l_m_limit"), squares),
            "SQUARE_OF_REGION": ("region", kept),
            "REGION_CENTER_PIXEL": (("frequency", "region", "lm"), center),
            "REGION_OF_SQUARE": (
                ("frequency", "square"),
                _nearest_region(squares, center, has_source),
            ),
            "HALF_WINDOW_PIXELS": (("frequency", "lm"), n_half),
        },
        coords={
            "frequency": img_xds.frequency.values,
            "l_window": step[0] * np.arange(-n_l, n_l),
            "m_window": step[1] * np.arange(-n_m, n_m),
        },
    )


def _warn_of_side_lobes_beyond(psf, n_half):
    """One warning if the side lobes of a PSF ``[l, m]`` of the image are strong beyond the
    window of the regions, which has ``n_half`` ``[2]`` pixels on each side of the peak. Without
    pixels of the PSF there nothing is known of them."""
    middle = np.array(psf.shape) // 2
    peak = abs(psf[tuple(middle)])
    first, last = np.maximum(middle - n_half, 0), np.minimum(middle + n_half, psf.shape)
    rows = psf[first[0] : last[0]]
    beyond = psf[: first[0]], psf[last[0] :], rows[:, : first[1]], rows[:, last[1] :]
    n_beyond = sum(part.size for part in beyond)
    if not n_beyond or not peak > 0:
        return
    # In double precision, and without a copy of the PSF.
    squares = sum(np.einsum("lm,lm->", part, part, dtype=np.float64) for part in beyond)
    rms = np.sqrt(squares / n_beyond) / peak
    if rms > _LARGEST_RMS_BEYOND_WINDOW:
        logger.warning(
            f"The point spread function of this image has an RMS of {rms:.3f} of its peak "
            f"farther than {n_half[0]} pixels along l or {n_half[1]} along m from it, where "
            "the functions of the regions end. Model updates can take what bright sources "
            "leave there for sources. More channels or integrations make it smaller. A "
            "smaller image or fewer regions (a larger psf_region_size) can keep the whole "
            "functions."
        )


def region_psf_bytes(
    img_xds,
    psf_region_size,
    beam_radius,
    pointing_lm,
    beam_major_pixels=10.0,
    *,
    n_taylor_terms=None,
):
    """The size of the PSFs of the regions, before they are made. An application needs it for
    the number of its tasks.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image. Its coordinates ``l`` and ``m`` are read.
    psf_region_size : float, rad
    beam_radius : float, rad
        Where the round beam of the gridder ends in the channel.
    pointing_lm : numpy.ndarray, [n_pointing, 2]
        Direction cosines ``(l, m)`` of the pointings about the tangent point.
    beam_major_pixels : float, optional
        Major axis (FWHM) of the clean beam in pixels, which is not known before the run. It
        counts only for regions of a few beams.
    n_taylor_terms : int or None, optional
        For a continuum image. Its regions have functions of all orders of the Taylor terms,
        and larger ones stay whole. ``None`` for an image cube.

    Returns
    -------
    n_bytes : int
        Bytes for one channel, or for all orders of a continuum image, with a PSF for each
        square that a beam reaches. The limit of the primary beam can leave out some of them.
    psf_shape : tuple of int
        Pixels of the window of a PSF along ``l`` and ``m``.
    """
    squares = region_squares(img_xds, psf_region_size)
    first, last = squares[:, ::2], squares[:, 1::2]
    axes = [img_xds[axis].values for axis in ("l", "m")]
    cell = np.array([axis[1] - axis[0] for axis in axes])
    middle = [axis[0] for axis in axes] + 0.5 * (first + last - 1) * cell
    beyond = np.abs(pointing_lm[:, None] - middle) - 0.5 * (last - first) * abs(cell)
    distance = np.hypot(*np.moveaxis(np.maximum(beyond, 0.0), -1, 0))
    n_region = np.count_nonzero((distance < beam_radius).any(axis=0))
    psf_shape = tuple(
        2
        * _half_window(
            squares, beam_major_pixels, n_taylor_terms, img_xds.sizes.get("frequency")
        )
    )
    n_order = 1 if n_taylor_terms is None else 2 * n_taylor_terms - 1
    n_bytes = n_region * n_order * np.prod(psf_shape) * np.dtype(np.float32).itemsize
    return int(n_bytes), psf_shape


def _half_window(squares, beam_major_pixels, n_taylor_terms=None, n_channels=None):
    """``[2]`` half of the pixels of the window of a PSF along ``l`` and ``m``. The major axis
    (FWHM) of the clean beam in pixels is one number, or one for each axis. A continuum image
    has a number of Taylor terms."""
    first, last = squares[:, ::2], squares[:, 1::2]
    # No two pixels of the image are farther from each other.
    whole = np.max(last, axis=0)
    n_most = _WHOLE_PSF_PIXELS
    # A single channel with one term has the same PSF extent as a plane of a cube.
    if n_taylor_terms is not None and (n_channels, n_taylor_terms) != (1, 1):
        # The functions of all orders, in single precision.
        n_most = _WHOLE_FUNCTIONS_BYTES / (4 * (2 * n_taylor_terms - 1))
    # An application knows the number of squares before the run, but not that of the regions.
    if len(squares) * np.prod(2 * whole) <= n_most:
        return whole
    n_half = np.maximum(
        0.5 * _WINDOW_REGIONS * np.max(last - first, axis=0),
        _WINDOW_MAJOR_AXES * beam_major_pixels,
    )
    return np.minimum(np.ceil(n_half), whole).astype(int)


def make_region_point_spread_functions(
    ps_xdt,
    img_xds,
    image_params,
    setup_products,
    psf_region_size,
    primary_beam_limit,
    ms_data_group_in_name,
    processing_function_threads=1,
    fft_backend="scipy",
    complex_dtype=np.complex64,
    gridder="aw_projection",
    *,
    image_data_group_name="residual",
    psf_fitting_method="astroviper",
    kernels: str | dict | None = None,
):
    """Image a source of 1 Jy in each region of a mosaic.

    Each source of a mosaic has its own PSF: other pointings see it, each through another
    part of its beam. The PSF of a region is the image of a source in Stokes I at one place
    in it. The source is seen through the beams of the antennas like the sky, and imaged
    like the data, so this PSF has what the residual image has. Only what the beams take from
    Stokes I into the cross-hands and back is not in it: the square of the leakage.

    The regions and the places of their sources are those of :func:`make_regions`.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` as they are imaged, with the imaging weights and
        ``tangent_plane_geometry_xds``. They stay as they are.
    img_xds : xarray.Dataset
        As for :func:`make_regions`.
    image_params : dict
        ``fft_padding`` for the gridder.
    setup_products : dict
        From
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`
        with the ``margin`` from :func:`region_margin`.
    psf_region_size : float, rad
    primary_beam_limit : float
        As for :func:`make_regions`.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    processing_function_threads : int, optional
    fft_backend : str, optional
    complex_dtype : numpy.dtype, optional
        Precision of the images of the gridder.
    gridder : str, optional
        One that applies a beam: only these make images that do not have ``l = m = 0`` in
        their middle.
    image_data_group_name : str, optional
        Data group of the image with the primary beam and the clean beam.
    psf_fitting_method : str, optional
        How the main lobes are fitted, before the largest side lobe is searched:
        ``fitting_method`` of
        :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    xarray.Dataset
        That of :func:`make_regions`, with

        - ``POINT_SPREAD_FUNCTION`` ``(time, frequency, region, l_window, m_window)``,
          float32: 1 at its peak, the pixel ``n // 2`` of both axes. The coordinates
          ``l_window`` and ``m_window`` are the offsets from it in rad. The window is three
          regions wide, or 16 major axes of the clean beam if that is more. If the whole
          PSFs, twice as long as the image, have at most 2**23 pixels in a channel, they
          are not cut. The PSF is 0 where no source in the region needs it for a pixel of
          the image.
        - ``MAX_SIDELOBE_POINT_SPREAD_FUNCTION`` ``(time, frequency, region)``, a part of
          the peak.

    Raises
    ------
    ValueError
        If ``psf_region_size`` is smaller than a pixel.
    """
    axes = [img_xds[axis].values for axis in ("l", "m")]
    n_pixel = np.array([axis.size for axis in axes])
    regions_xds = make_regions(
        img_xds,
        psf_region_size,
        primary_beam_limit,
        image_data_group_name=image_data_group_name,
    )
    center, n_half = (
        regions_xds[name].values
        for name in ("REGION_CENTER_PIXEL", "HALF_WINDOW_PIXELS")
    )
    has_source = center[..., 0] >= 0
    n_channel, n_region = has_source.shape
    logger.debug(f"PSFs of {n_region} regions in {n_channel} channels of the image")

    square_of_region = regions_xds.SQUARE_PIXELS.values[
        regions_xds.SQUARE_OF_REGION.values
    ]

    # The array has the largest window of the channels.
    n_l, n_m = n_center = n_half.max(axis=0)
    psf = np.zeros((1, n_channel, n_region, 2 * n_l, 2 * n_m), np.float32)
    side_lobe = np.zeros((1, n_channel, n_region))

    # Without the cross-hands the gridder makes two real images in place of four complex ones.
    ps_xdt = {name: _parallel_hands(ms_xdt) for name, ms_xdt in ps_xdt.items()}
    antenna_responses = {
        name: {
            **setup_products["antenna_responses"][name],
            "correlation_index": polarization_index(ms_xdt.polarization.values),
        }
        for name, ms_xdt in ps_xdt.items()
    }
    reference_direction, _ = image_reference_direction(img_xds)
    frequency_maps = {
        name: get_frequency_map(img_xds, ms_xdt) for name, ms_xdt in ps_xdt.items()
    }
    # The same arrays for all regions: with new ones the memory of a task grows.
    visibilities = {
        name: np.empty([ms_xdt.sizes[dim] for dim in _VISIBILITY_DIMS], np.complex128)
        for name, ms_xdt in ps_xdt.items()
    }
    for region in range(n_region):
        lm = np.stack([axis[center[:, region, i]] for i, axis in enumerate(axes)], -1)
        _predict_source(
            visibilities,
            ps_xdt,
            frequency_maps,
            inverse_sin_project(reference_direction, lm),
            antenna_responses,
            ms_data_group_in_name,
            processing_function_threads,
            kernels=kernels,
        )
        for channel in np.flatnonzero(has_source[:, region]):
            place, half = center[channel, region], n_half[channel]
            # The first pixel of the window and the one after its last: from the first
            # pixel of the image, seen from the last one of the region, to the reverse.
            first_in_region, after_region = square_of_region[region].reshape(2, 2).T
            first = place - np.minimum(half, after_region - 1)
            last = place + np.minimum(half, n_pixel - first_in_region)
            window = tuple(
                slice(start, stop)
                for start, stop in zip(
                    n_center + first - place, n_center + last - place, strict=True
                )
            )
            of_channel = _one_channel(
                ps_xdt, visibilities, frequency_maps, channel, ms_data_group_in_name
            )
            psf[(0, channel, region, *window)] = _image_of_source(
                of_channel,
                img_xds,
                channel,
                place,
                first,
                last,
                image_params,
                setup_products,
                ms_data_group_in_name,
                processing_function_threads,
                fft_backend,
                complex_dtype,
                gridder,
                kernels=kernels,
            )
            _release(of_channel)
            _, side_lobe[0, channel, region] = fit_main_lobe(
                psf[0, channel, region],
                [axis[1] - axis[0] for axis in axes],
                psf_fitting_method,
            )
    _release(ps_xdt)

    return regions_xds.assign_coords(time=img_xds.time.values).assign(
        POINT_SPREAD_FUNCTION=(
            ("time", "frequency", "region", "l_window", "m_window"),
            psf,
        ),
        MAX_SIDELOBE_POINT_SPREAD_FUNCTION=(
            ("time", "frequency", "region"),
            side_lobe,
        ),
    )


def _parallel_hands(ms_xdt):
    """A view of the data of a Measurement Set in RR and LL, or in XX and YY."""
    index = polarization_index(ms_xdt.polarization.values)
    first, last = np.flatnonzero((index == 0) | (index == 3))
    return ms_xdt.isel(polarization=slice(first, last + 1, last - first))


def _release(ps_xdt):
    """Free the Measurement Sets that this module has made. The data trees would keep the
    visibilities, the weights and the flags of the task in memory until a full garbage
    collection."""
    for ms_xdt in ps_xdt.values():
        release_data_tree(ms_xdt)


def _source_pixels(primary_beam, squares, primary_beam_limit, n_taylor_terms=None):
    """The pixel of the source of each square in each channel, ``[channel, square, 2]``,
    -1 where no pixel of the square is above the limit. ``n_taylor_terms`` ``[l, m]`` is the
    number of Taylor terms at each pixel."""
    center = np.full((len(primary_beam), len(squares), 2), -1)
    for channel, square in np.ndindex(center.shape[:2]):
        first_l, last_l, first_m, last_m = squares[square]
        part = primary_beam[channel, first_l:last_l, first_m:last_m]
        pixels = np.argwhere(primary_beam_support(part, primary_beam_limit))
        if len(pixels):
            mean = np.average(pixels, axis=0, weights=part[tuple(pixels.T)])
            if n_taylor_terms is not None:
                n_terms = n_taylor_terms[tuple((pixels + (first_l, first_m)).T)]
                pixels = pixels[n_terms == n_terms.max()]
            nearest = np.argmin(np.sum((pixels - mean) ** 2, axis=1))
            center[channel, square] = pixels[nearest] + (first_l, first_m)
    return center


def _nearest_region(squares, center, has_source):
    """The region that serves each square in each channel: the one in the square, else the
    one whose source is nearest to its middle."""
    middle = 0.5 * (squares[:, ::2] + squares[:, 1::2] - 1)
    distance = np.linalg.norm(center[:, :, None] - middle, axis=-1)
    is_inside = np.all(
        (center[:, :, None] >= squares[:, ::2])
        & (center[:, :, None] < squares[:, 1::2]),
        axis=-1,
    )
    distance = np.where(is_inside, -1.0, distance)
    return np.argmin(np.where(has_source[..., None], distance, np.inf), axis=1)


def _predict_source(
    visibilities,
    ps_xdt,
    frequency_maps,
    ra_dec,
    antenna_responses,
    ms_data_group_in_name,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Write the visibilities of a source of 1 Jy in Stokes I to ``visibilities``, an array
    ``_VISIBILITY_DIMS`` for each Measurement Set. ``ra_dec`` ``[channel, 2]`` is its place
    in each channel of the image.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    places, place_of_channel = np.unique(ra_dec, axis=0, return_inverse=True)
    for name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        uvw_name = data_group.get("uvw_phase_center", data_group["uvw"])
        # [place, channel of the data]
        is_here = (
            place_of_channel[frequency_maps[name]] == np.arange(len(places))[:, None]
        )
        visibilities[name][:] = 0.0
        add_point_source_visibilities(
            visibilities[name],
            ms_xdt[uvw_name].transpose("time", "baseline_id", ...).values,
            *baseline_antennas(ms_xdt),
            ms_xdt.frequency.values,
            # RR and LL, or XX and YY.
            is_here[:, None, :, None] * np.array([1.0, 0.0, 0.0, 1.0]),
            places[None],
            antenna_responses[name],
            processing_function_threads,
            kernels=kernels,
        )


def _one_channel(ps_xdt, visibilities, frequency_maps, channel, ms_data_group_in_name):
    """Copies of the Measurement Sets with the data of one channel of the image, in which
    ``visibilities`` take the place of the observed ones."""
    selected = {}
    for name, ms_xdt in ps_xdt.items():
        channels = np.flatnonzero(frequency_maps[name] == channel)
        if channels.size == 0:
            continue
        if channels[-1] - channels[0] == channels.size - 1:
            # A view of the weights and flags, not a copy.
            channels = slice(channels[0], channels[-1] + 1)
        selected[name] = ms_xdt.isel(frequency=channels)
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        selected[name][data_group["correlated_data"]] = xr.DataArray(
            visibilities[name][:, :, channels], dims=_VISIBILITY_DIMS
        )
    return selected


def _image_of_source(
    ps_xdt,
    img_xds,
    channel,
    place,
    first,
    last,
    image_params,
    setup_products,
    ms_data_group_in_name,
    processing_function_threads,
    fft_backend,
    complex_dtype,
    gridder,
    *,
    kernels: str | dict | None = None,
):
    """The flat noise image ``[l, m]`` in Stokes I of ``ps_xdt``, over its value at the
    source in the pixel ``place`` of ``img_xds``, for one channel and the pixels from
    ``first`` to ``last``.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    data_frequency = np.concatenate([ms.frequency.values for ms in ps_xdt.values()])
    frequency = img_xds.frequency[[channel]]
    # All of these data belong to this channel of the image.
    frequency.attrs["frequency_boundaries"] = {
        str(float(frequency.values[0])): (data_frequency.min(), data_frequency.max())
    }
    axes = {}
    for i, axis in enumerate(("l", "m")):
        pixels = img_xds[axis].values
        offset = (pixels[1] - pixels[0]) * (np.arange(first[i], last[i]) - place[i])
        axes[axis] = pixels[place[i]] + offset
    window_xds = xr.Dataset(
        coords={
            "time": img_xds.time,
            "frequency": frequency,
            "polarization": next(iter(ps_xdt.values())).polarization.values,
            **axes,
        },
        attrs={**img_xds.attrs, "data_groups": {"residual": {}}},
    )
    gcf_xds = setup_products["gcf_xds"].isel(frequency=[channel])
    if "IMAGE_CHANNEL" in gcf_xds:
        # It is the only channel of the window.
        gcf_xds = gcf_xds.assign(IMAGE_CHANNEL=0 * gcf_xds.IMAGE_CHANNEL)
    make_residual_image(
        ps_xdt,
        window_xds,
        {**image_params, "image_size": [axis.size for axis in axes.values()]},
        gcf_xds,
        ms_data_group_in_name,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridder=gridder,
        kernels=kernels,
    )
    # That of the residual image ends at the edge of the image. Inside, only the ends of its
    # splines are different.
    stokes = window_xds.polarization.values
    normalization_xds = setup_products["normalization_with_margin_xds"]
    normalization_xds = normalization_xds.isel(frequency=[channel])
    normalization_xds = normalization_xds.sel(stokes=stokes, stokes_in=stokes)
    image = flat_noise_stokes_i(
        window_xds,
        normalization_xds,
        processing_function_threads=processing_function_threads,
    )[0, 0]
    image /= image[tuple(place - first)]
    return image


def fit_main_lobe(psf, cell, psf_fitting_method="astroviper"):
    """The main lobe and the largest side lobe of the PSF of a region.

    Parameters
    ----------
    psf : numpy.ndarray, [l, m]
        With its peak at the pixel ``n // 2`` of each axis.
    cell : sequence of float, [2], rad
        The steps of the pixels along ``l`` and ``m``.
    psf_fitting_method : str, optional
        ``fitting_method`` of
        :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`.

    Returns
    -------
    beam : numpy.ndarray, [3], rad
        ``[major, minor, pa]`` of the fitted Gaussian: FWHM and position angle.
    side_lobe : float
        The largest absolute value that is left when the Gaussian is subtracted, as for the
        PSF of the image.
    """
    n_pixel = np.minimum(_MAIN_LOBE_PIXELS, psf.shape)
    fit_xds = xr.Dataset(
        {
            "POINT_SPREAD_FUNCTION": (
                ("time", "frequency", "polarization", "l", "m"),
                cut_psf(psf, n_pixel)[None, None, None],
            )
        },
        coords={
            axis: step * np.arange(n)
            for axis, step, n in zip(("l", "m"), cell, n_pixel, strict=True)
        },
        attrs={
            "data_groups": {"psf": {"point_spread_function": "POINT_SPREAD_FUNCTION"}}
        },
    )
    point_spread_function_gaussian_fit(
        fit_xds,
        image_data_group_in_name="psf",
        image_data_group_out_name="psf",
        fitting_method=psf_fitting_method,
        input_checked=True,
    )
    first_l, first_m = (np.array(psf.shape) - n_pixel) // 2
    beside = (
        psf[:first_l],
        psf[first_l + n_pixel[0] :],
        psf[:, :first_m],
        psf[:, first_m + n_pixel[1] :],
    )
    side_lobe = max(
        [
            fit_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION.item(),
            *(plane_abs_max(part) for part in beside if part.size),
        ]
    )
    return fit_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[0, 0, 0], side_lobe
