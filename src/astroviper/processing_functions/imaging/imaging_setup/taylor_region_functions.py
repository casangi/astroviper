"""The functions of the regions of a continuum image: what a source leaves in its Taylor terms.

A source is not alike in all parts of an image. Where the primary beam is small, the low
channels have a larger part in the sums, the baselines are seen at another angle, and in a
mosaic other pointings see the source. So a model update cleans one region after the other
(:func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`),
each with the functions of a source at one place ``s_R`` in it. At the offset ``d`` from the
source they are::

    Q_k(d) = O(|d|) sum_j x_j^k omega_j u_j(d)                        k = 0 ... 2 n - 2
    u_j(d) = sum_i W_i A_ij^2 cos 2 pi (u_i d_l + v_i d_m) / sum_i W_i A_ij^2
    L_R    = lower triangular matrix with L_R L_R^T = [Q_(t+q)(0)]

``j`` is an image channel and ``omega_j`` its ``TAYLOR_FIT_WEIGHT`` at ``s_R``
(:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`). ``x_j``
is the Taylor variable, but shifted and scaled so that its mean is 0 and its variance is 1
with these weights. Then ``L_R`` is the unit matrix for two terms. For three its last row is
``[1, s, sqrt(k - 1 - s^2)]`` with the skewness ``s`` and the kurtosis ``k`` of ``x_j``, which
grow far from the centre: ``s`` is 0.6 where the primary beam is 0.55, and 5 where it is 0.06.
The orthonormal terms do not depend on this choice. A source with the orthonormal terms ``c``
at its pixel has ``L_R^-1 [Q_(t+q)(d)] L_R^-T c`` around it.

``i`` is a baseline at one time with a few channels of the data, which have the sum ``W_i`` of
imaging weights (:func:`make_region_weights`). ``(u_i, v_i)`` is the change of its phase with
the direction at ``s_R``, in turns. ``A_ij`` is the round beam of the gridder, seen from the
mean pointing of the antennas. ``O`` is the overlap of two beams with the distance ``|d|``. It
has one beam for all channels, their mean with the weights ``omega_j``. Both are 1 for a
gridder without a beam. The sums over ``i`` are made with a grid and FFTs, without the beams of
the antennas and without visibilities.

At ``s_R`` itself this is wrong by a few per cent of the peak beside the main lobe, because the
residual image is divided by its noise at each pixel anew. For another source of the region it
is wrong by about a tenth where the primary beam is half its peak, and by a fifth where it is a
twentieth. The next residual update measures what this leaves.
"""

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.round_beam import round_beam_overlap
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
    GridderAntiAlias,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    anti_alias_kernel_arguments,
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
    fit_main_lobe,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    taylor_factor,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    values_at_points,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.imaging.weight_statistics import (
    BLOCK_SAMPLES,
    valid_sample_mask,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds

# The channels of a group have one frequency. Over the width of a group the phase of a source
# at the distance of one region changes by up to this many turns on the longest baseline. With
# 26 MHz for the regions of the VLA in its B array between 2 and 4 GHz, a model update leaves
# 0.01 to 0.13 of the error, and with 128 MHz 0.07 to 0.35.
_LARGEST_TURNS = 1.5
# Padding of the grid, for which the default gridding kernel has a table.
_FFT_PADDING = 1.2
# Side lobes of all terms are searched beyond this many widths (FWHM) of the main lobe of order
# 0: the lowest channels have wider main lobes.
_MAIN_LOBE_WIDTHS = 1.5


def make_region_weights(ps_xdt, img_xds, ms_data_group_in_name, psf_region_size):
    """Sums of the imaging weights over a few channels at a time.

    They are all that :func:`make_taylor_region_functions` needs of the data, for all
    regions. A map task makes those of its own data. The autocorrelations are not in the image
    and have the weight 0.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` as they are imaged, with the imaging weights, which
        are the same for all correlations. Those of a mosaic have
        ``tangent_plane_geometry_xds``; the others have their phase centre at the centre of
        the image. They stay as they are.
    img_xds : xarray.Dataset
        Image. Its frequencies are read.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged, with the baselines of the image.
    psf_region_size : float, rad
        Largest side of a region: the larger, the fewer channels have one frequency.

    Returns
    -------
    dict of xarray.Dataset
        For each Measurement Set, without views of its data:

        - ``WEIGHT_SUM`` ``(time, baseline_id, channel_group)`` float32;
        - ``FREQUENCY`` ``(channel_group)``, Hz: the mean of the channels with their weights;
        - ``IMAGE_FREQUENCY`` ``(channel_group)``, Hz: that of the image channel to which the
          group belongs;
        - ``UVW`` ``(time, baseline_id, uvw_label)``, m;
        - ``PHASE_CENTER_LM`` and ``POINTING_LM`` ``(time, lm)``: direction cosines of the
          phase centre and of the mean pointing of the antennas with data, about the centre of
          the image. The pointing is not a number at a time without any, and for one field it
          is the centre.
    """
    region_weights = {}
    for name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        uvw = ms_xdt[data_group["uvw"]].transpose("time", "baseline_id", "uvw_label")
        uvw = uvw.values.astype(np.float64)
        antennas = np.array(baseline_antennas(ms_xdt))
        is_cross = antennas[0] != antennas[1]
        n_time, n_baseline = uvw.shape[:2]

        frequency = ms_xdt.frequency.values
        image_channel = get_frequency_map(img_xds, ms_xdt)
        length = np.hypot(uvw[..., 0], uvw[..., 1])
        longest = length[np.isfinite(length)].max(initial=0.0)
        group = _groups_of_channels(
            frequency,
            image_channel,
            _LARGEST_TURNS * SPEED_OF_LIGHT / max(longest * psf_region_size, 1e-30),
        )
        n_group = group.max(initial=-1) + 1
        weight_sum = np.zeros((n_time, n_baseline, n_group), np.float32)
        of_channel = np.zeros(len(frequency))
        n_times = max(1, BLOCK_SAMPLES // max(1, n_baseline * len(frequency)))
        for start in range(0, n_time, n_times):
            times = slice(start, start + n_times)
            weight, weight_imaging, flag = (
                ms_xdt[data_group[role]]
                .isel(time=times, polarization=0)
                .transpose("time", "baseline_id", "frequency")
                .values
                for role in ("weight", "weight_imaging", "flag")
            )
            valid = valid_sample_mask(weight, weight_imaging, flag)
            used = np.where(valid & is_cross[:, None], weight_imaging, 0.0)
            of_channel += used.sum(axis=(0, 1), dtype=np.float64)
            for number in range(n_group):
                weight_sum[times, :, number] = used[..., group == number].sum(axis=-1)

        phase_center = pointing = np.zeros((n_time, 2))
        if "tangent_plane_geometry_xds" in ms_xdt.children:
            geometry_xds = ms_xdt["tangent_plane_geometry_xds"].dataset
            phase_center = geometry_xds.PHASE_CENTER_LM.values.copy()
            pointing = _mean_pointing(
                geometry_xds.POINTING_LM.values[:, np.unique(antennas[:, is_cross])]
            )
        # A group without data has the plain mean.
        part = np.where(np.isin(group, group[of_channel > 0]), of_channel, 1.0)
        _, first = np.unique(group, return_index=True)
        region_weights[name] = xr.Dataset(
            {
                "WEIGHT_SUM": (("time", "baseline_id", "channel_group"), weight_sum),
                "FREQUENCY": (
                    "channel_group",
                    np.bincount(group, part * frequency) / np.bincount(group, part),
                    {"units": "Hz"},
                ),
                "IMAGE_FREQUENCY": (
                    "channel_group",
                    img_xds.frequency.values[image_channel[first]],
                    {"units": "Hz"},
                ),
                "UVW": (("time", "baseline_id", "uvw_label"), uvw, {"units": "m"}),
                "PHASE_CENTER_LM": (("time", "lm"), phase_center, {"units": "rad"}),
                "POINTING_LM": (("time", "lm"), pointing, {"units": "rad"}),
            }
        )
    return region_weights


def _groups_of_channels(frequency, image_channel, largest_width):
    """The number of the group of each channel of the data, ``[n_channel]``: in each image
    channel groups of equal width, at most ``largest_width`` (Hz)."""
    group = np.zeros(len(frequency), dtype=np.int64)
    n_group = 0
    for channel in np.unique(image_channel):
        in_channel = np.flatnonzero(image_channel == channel)
        offset = frequency[in_channel] - frequency[in_channel].min()
        n_part = max(1, int(np.ceil(offset.max() / largest_width)))
        part = np.minimum(offset * n_part / max(offset.max(), 1.0), n_part - 1)
        # Without the parts that have no channel.
        used, part = np.unique(part.astype(np.int64), return_inverse=True)
        group[in_channel] = n_group + part
        n_group += len(used)
    return group


def _mean_pointing(pointing_lm):
    """``[time, 2]`` the mean of the antennas ``[time, antenna, 2]`` that have a direction."""
    has_direction = np.isfinite(pointing_lm).all(axis=-1)[..., None]
    total = np.where(has_direction, pointing_lm, 0.0).sum(axis=1)
    number = has_direction.sum(axis=1)
    return np.where(number > 0, total / np.maximum(number, 1), np.nan)


def needs_round_beam(region_weights):
    """Whether the functions of the regions of a mosaic need the round beam of its gridder.

    With one phase centre the normalization of the image takes the beam out of it at each
    pixel, and the sources are those of an image of one field.

    Parameters
    ----------
    region_weights : dict of xarray.Dataset
        From :func:`make_region_weights`, with the data of all image channels.

    Returns
    -------
    bool
        Whether the data have more than one phase centre.
    """
    phase_center = np.concatenate(
        [xds.PHASE_CENTER_LM.values for xds in region_weights.values()]
    )
    return bool((phase_center != phase_center[0]).any())


def join_round_beams(tables, image_frequency):
    """The round beams of image channels whose tables were made one by one, on the same radii.

    Parameters
    ----------
    tables : iterable of xarray.Dataset
        ``ROUND_BEAM`` ``(frequency, radius)`` of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_gridder_tables`,
        of different image channels, in any order.
    image_frequency : numpy.ndarray, [n_image_channel], Hz
        The image channels of the result.

    Returns
    -------
    radius : numpy.ndarray, [n_radius], rad
        All radii of the tables. Between them the beams are linear, as before.
    power_beam : numpy.ndarray, [n_image_channel, n_radius]
        0 beyond the end of each beam, and for an image channel without a table.
    """
    of_channel = {
        frequency.item(): (beam_xds.radius.values, power_beam)
        for beam_xds in tables
        for frequency, power_beam in zip(
            beam_xds.frequency.values, beam_xds.ROUND_BEAM.values, strict=True
        )
    }
    radius = np.unique(np.concatenate([radius for radius, _ in of_channel.values()]))
    power_beam = np.zeros((len(image_frequency), len(radius)))
    for number, frequency in enumerate(np.asarray(image_frequency)):
        if frequency.item() in of_channel:
            power_beam[number] = np.interp(
                radius, *of_channel[frequency.item()], right=0.0
            )
    return radius, power_beam


def make_taylor_region_functions(
    region_weights,
    regions_xds,
    region,
    taylor_normalization_xds,
    img_xds,
    round_beam=None,
    processing_function_threads=1,
    fft_backend="scipy",
    *,
    kernels: str | dict | None = None,
):
    """The functions ``Q_k`` of one region and the factor ``L_R`` (see the module docstring).

    Parameters
    ----------
    region_weights : dict of xarray.Dataset
        From :func:`make_region_weights`, with the data of all image channels. Data of one
        Measurement Set may be in several of them.
    regions_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`.
        The functions have its window.
    region : int
    taylor_normalization_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    img_xds : xarray.Dataset
        The image. Only its axes ``l`` and ``m`` count.
    round_beam : tuple of numpy.ndarray, optional
        For a mosaic (:func:`needs_round_beam`): the radii ``[n_radius]`` (rad) and the power
        beams ``[n_image_channel, n_radius]`` of the gridder, from :func:`join_round_beams`
        for the image channels of ``taylor_normalization_xds``.
    processing_function_threads : int, optional
    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    functions : numpy.ndarray, [2 n - 1, n_l_window, n_m_window] float32
        ``Q_k``, with the source at the pixel ``n // 2`` of each axis, where ``Q_0`` is 1.
        ``n`` is the number of orthonormal terms at the place of the region, at least 1.
    factor : numpy.ndarray, [n, n] float64
        ``L_R``.

    Raises
    ------
    ValueError
        If no weight reaches the place of the region.
    """
    row, column = regions_xds.REGION_CENTER_PIXEL.values[0, region]
    place = np.array([img_xds.l.values[row], img_xds.m.values[column]])
    # The part of each channel in the sums at the place. The splines can swing below 0.
    part = values_at_points(
        taylor_normalization_xds.TAYLOR_FIT_WEIGHT, place[:1], place[1:]
    )[:, 0]
    part = np.maximum(part, 0.0)
    part /= part.sum() or 1.0
    _, (n_terms,) = taylor_factor(taylor_normalization_xds, place[:1], place[1:])
    n_terms = max(1, int(n_terms))
    x = taylor_normalization_xds.TAYLOR_VARIABLE.values
    x = x - part @ x
    if n_terms > 1:
        x /= np.sqrt(part @ x**2)

    # An image with the pixels of the window. Its planes are the orders.
    planes = ("time", "psf_taylor_order", "polarization")
    window_xds = xr.Dataset(
        coords={
            "l": regions_xds.l_window.values,
            "m": regions_xds.m_window.values,
            "polarization": ["I"],
        },
        attrs={
            "type": "image_dataset",
            "data_groups": {
                "region": {
                    "uv_sampling": "UV_SAMPLING",
                    "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
                }
            },
        },
    )
    shape, *_ = GridderAntiAlias.grid_layout(
        window_xds, (1, 2 * n_terms - 1, 1), True, _FFT_PADDING, np.complex128
    )
    gcf_xds = make_gridding_kernel(fft_padding=_FFT_PADDING)
    _, support, *_ = anti_alias_kernel_arguments(gcf_xds)
    # Cells of the grid for each wavelength.
    cells = np.abs(window_xds.xr_img.get_lm_cell_size()) * shape[-2:]
    image_frequency = taylor_normalization_xds.image_channel.values
    sums = np.zeros(shape, np.complex128)
    grid = np.zeros((1, 1, 1, *shape[-2:]), np.complex128)
    for channel in np.flatnonzero(part):
        normalization = np.zeros((1, 1, 1))
        longest = np.zeros(2)
        for samples_xds, weight in _samples_of_channel(
            region_weights.values(),
            image_frequency[channel],
            place,
            None if round_beam is None else (round_beam[0], round_beam[1][channel]),
        ):
            # A baseline without data can have no coordinates.
            uv = np.abs(samples_xds.UVW.values[..., :2])
            uv = np.nanmax(uv, axis=(0, 1), initial=0.0) / SPEED_OF_LIGHT
            longest = np.maximum(longest, uv * samples_xds.frequency.values.max())
            GridderAntiAlias.grid_uv_sampling(
                samples_xds,
                window_xds,
                gcf_xds,
                weight,
                *(
                    np.zeros(samples_xds.sizes[axis], np.int64)
                    for axis in ("time", "frequency", "polarization")
                ),
                grid,
                normalization,
                "region",
                _FFT_PADDING,
                processing_function_threads,
                kernels=kernels,
            )
        # The baselines reach only the middle of the grid, mostly less than a quarter of it.
        reach = np.minimum(np.ceil(longest * cells), shape[-2:]).astype(int) + support
        filled = tuple(
            slice(max(0, n // 2 - of_axis), n // 2 + of_axis + 1)
            for n, of_axis in zip(shape[-2:], reach, strict=True)
        )
        # A channel without weight has a part only because of the splines.
        if normalization.any():
            _add_to_orders(
                sums[0, :, 0][:, *filled],
                grid[0, 0, 0][filled],
                part[channel] / normalization.item(),
                x[channel],
                processing_function_threads,
            )
        grid[0, 0, 0][filled] = 0.0
    del grid
    if not sums.any():
        raise ValueError(
            f"No data see the region {region}, at the pixel {(int(row), int(column))} of the "
            "image."
        )

    window_xds["UV_SAMPLING"] = ((*planes, "u", "v"), sums)
    window_xds["UV_SAMPLING_NORMALIZATION"] = (planes, np.ones(shape[:3]))
    del sums
    GridderAntiAlias.uv_to_image(
        window_xds,
        {"image_size": [window_xds.sizes["l"], window_xds.sizes["m"]]},
        gcf_xds,
        "region",
        "region",
        {"point_spread_function": "POINT_SPREAD_FUNCTION"},
        True,
        [],
        processing_function_threads,
        fft_backend,
        np.complex128,
        kernels=kernels,
    )
    functions = window_xds.POINT_SPREAD_FUNCTION.values[0, :, 0]
    if round_beam is not None:
        radius, power_beam = round_beam
        offsets = window_xds.l.values[:, None], window_xds.m.values
        functions *= round_beam_overlap(radius, part @ power_beam, np.hypot(*offsets))
    peak = tuple(n // 2 for n in functions.shape[1:])
    functions /= functions[(0, *peak)]
    at_peak = functions[(slice(None), *peak)]
    # The mean of x is 0. What the rounding leaves would give each component one more function
    # to subtract.
    at_peak[1:2] = 0.0
    factor = _factor_of(at_peak)
    return functions[: 2 * len(factor) - 1].astype(np.float32), factor


def _add_to_orders(sums, grid, factor, x, processing_function_threads):
    """Add ``factor * x**order * grid`` to each of the ``sums`` ``[order, u, v]``, in place. The
    weights are real, and so is their ``grid``."""

    def add_rows(rows):
        on_grid = grid[rows].real * factor
        for of_order in sums:
            of_order[rows].real += on_grid
            on_grid *= x

    for_row_blocks(add_rows, grid.shape, processing_function_threads)


def _samples_of_channel(region_weights, image_frequency, place, round_beam):
    """What a gridder takes of an image channel, for each of ``region_weights`` with data of
    it: a dataset with the axes ``time``, ``frequency`` and ``polarization`` and baselines
    whose phase changes with the direction at ``place`` ``(l, m)`` as that of the data, and
    the weights ``[time, baseline_id, channel_group, 1]``.

    ``round_beam`` has the radii and the power beam of the channel. A time whose pointing is
    beyond its end is left out."""
    for weights_xds in region_weights:
        groups = np.flatnonzero(weights_xds.IMAGE_FREQUENCY.values == image_frequency)
        if not len(groups):
            continue
        weight = weights_xds.WEIGHT_SUM.values[:, :, groups]
        times = np.arange(len(weight))
        if round_beam is not None:
            distance = np.hypot(*(weights_xds.POINTING_LM.values - place).T)
            beam = np.nan_to_num(np.interp(distance, *round_beam, right=0.0))
            times = np.flatnonzero(beam)
            if not len(times):
                continue
            weight = weight[times] * np.float32(beam[times] ** 2)[:, None, None]
        # The phase of a sample is u (l - l0) + v (m - m0) + w (s . s0 - 1) turns.
        phase_center = weights_xds.PHASE_CENTER_LM.values[times]
        n_center = np.sqrt(1.0 - np.sum(phase_center**2, axis=1))
        n_place = np.sqrt(1.0 - place @ place)
        slope = phase_center - n_center[:, None] * place / n_place
        uvw = weights_xds.UVW.values[times]
        uvw[..., :2] += uvw[..., 2:] * slope[:, None]
        samples_xds = xr.Dataset(
            coords={
                "time": times,
                "frequency": weights_xds.FREQUENCY.values[groups],
                "polarization": ["I"],
            },
            attrs={"data_groups": {"region": {"uvw": "UVW"}}},
        )
        yield samples_xds.assign(UVW=(weights_xds.UVW.dims, uvw)), weight[..., None]


def _factor_of(at_peak):
    """``L_R`` of the values ``[order]`` of the functions at the source, with as many terms as
    they determine."""
    for n_terms in range((len(at_peak) + 1) // 2, 1, -1):
        orders = np.add.outer(np.arange(n_terms), np.arange(n_terms))
        try:
            return np.linalg.cholesky(at_peak[orders])
        except np.linalg.LinAlgError:
            continue
    return np.sqrt(at_peak[:1, None])


def largest_side_lobe_of_terms(
    functions,
    factor,
    cell,
    psf_fitting_method="astroviper",
    processing_function_threads=1,
):
    """The largest side lobe of a source with any spectrum in one region, counted in all terms.

    Parameters
    ----------
    functions, factor : numpy.ndarray
        From :func:`make_taylor_region_functions`.
    cell : sequence of float, [2], rad
        The steps of the pixels along ``l`` and ``m``.
    psf_fitting_method : str, optional
        How the main lobe of order 0 is fitted: ``fitting_method`` of
        :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`.

    Returns
    -------
    float
        A part of the size of all terms at the source. It is the largest one beyond 1.5 widths
        of the main lobe, or the largest side lobe of order 0 if that is more.
    """
    n_terms = len(factor)
    beam, side_lobe = fit_main_lobe(functions[0], cell, psf_fitting_method)
    if n_terms == 1:
        return side_lobe
    inverse = np.linalg.inv(factor)
    orders = np.add.outer(np.arange(n_terms), np.arange(n_terms))

    def response_of(values):
        """``[t, q, pixel]`` for ``values`` ``[order, pixel]`` of the functions."""
        return np.einsum("ta,abp,qb->tqp", inverse, values[orders], inverse)

    # The size of the response of a source with the size 1 is at most the norm of its matrix,
    # which the sum of all squares limits from above.
    squares = np.zeros(functions.shape[1:])

    def add_squares(rows):
        is_beside = _beyond_main_lobe(functions.shape[1:], cell, beam, rows)
        response = response_of(functions[:, rows][:, is_beside])
        squares[rows][is_beside] = np.einsum("tqp,tqp->p", response, response)

    for_row_blocks(add_squares, squares.shape, processing_function_threads)
    largest = squares.max()
    if largest > side_lobe**2:
        is_large = squares >= max(largest / n_terms, side_lobe**2)
        response = response_of(functions[:, is_large])
        norms = np.abs(np.linalg.eigvalsh(np.moveaxis(response, -1, 0)))
        side_lobe = max(side_lobe, float(norms.max()))
    return side_lobe


def install_taylor_regions(
    img_xds,
    regions_xds,
    psf_region_size,
    n_taylor_terms,
    side_lobes,
    image_data_group_name="residual",
):
    """Give a continuum image what cycle control and the record need of its regions, in place.

    Parameters
    ----------
    img_xds : xarray.Dataset
        With the images of the setup. It gets ``MAX_SIDELOBE_ALL_REGIONS`` ``(time,
        frequency, polarization)``, the role ``max_sidelobe_all_regions`` of the data group,
        from which cycle control takes the level of all regions; and in the attribute
        ``taylor_terms`` the entry ``regions``: ``psf_region_size``, the number
        ``n_psf_region``, and for each region ``center_pixel``, the place of its source, with
        the ``n_taylor_terms`` and the ``max_sidelobe`` of its functions.
    regions_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`.
    psf_region_size : float, rad
        The size with which the regions were made.
    n_taylor_terms : sequence of int, [region]
        ``len(factor)`` of :func:`make_taylor_region_functions`.
    side_lobes : sequence of float, [region]
        From :func:`largest_side_lobe_of_terms`.
    image_data_group_name : str, optional
    """
    largest = np.full((1, 1, img_xds.sizes["polarization"]), max(side_lobes))
    img_xds["MAX_SIDELOBE_ALL_REGIONS"] = (
        ("time", "frequency", "polarization"),
        largest,
    )
    set_data_group_roles_xds(
        img_xds,
        image_data_group_name,
        {"max_sidelobe_all_regions": "MAX_SIDELOBE_ALL_REGIONS"},
    )
    img_xds.attrs.setdefault("taylor_terms", {})["regions"] = {
        "psf_region_size": float(psf_region_size),
        "n_psf_region": regions_xds.sizes["region"],
        "center_pixel": regions_xds.REGION_CENTER_PIXEL.values[0].tolist(),
        "n_taylor_terms": [int(n_terms) for n_terms in n_taylor_terms],
        "max_sidelobe": [float(side_lobe) for side_lobe in side_lobes],
    }


def _beyond_main_lobe(shape, cell, beam, rows):
    """``[l, m]`` bool for some ``rows`` of an image: the pixels beyond 1.5 widths of the
    ``beam`` ``[major, minor, pa]`` around the pixel ``n // 2``."""
    l, m = (  # noqa: E741
        step * (np.arange(n) - n // 2) for step, n in zip(cell, shape, strict=True)
    )
    l = l[rows]  # noqa: E741
    sine, cosine = np.sin(beam[2]), np.cos(beam[2])
    along = np.add.outer(l * sine, m * cosine) / beam[0]
    across = np.subtract.outer(l * cosine, m * sine) / beam[1]
    return np.hypot(along, across) > _MAIN_LOBE_WIDTHS
