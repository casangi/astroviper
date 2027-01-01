"""The visibilities of the sky model, seen through the beam of each antenna.

There are two ways to make them:

- The **direct sum** over the pixels
  (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities`)
  is exact. Its time is proportional to their number.
- The **degridder** with the Jones matrices of the beam models
  (:mod:`~astroviper.processing_functions.imaging.residual_update.degrid_sky_model`)
  takes the same time for any number of pixels. Its error is about 1e-4 of the visibilities
  of its pixels. It is larger where the two antennas of a baseline have other pointings or
  parallactic angles, because the degridder takes the mean of both, and where
  ``data_effects`` ask for the means over a channel and an integration, which it leaves out.

So the direct sum gets the brightest pixels, and the degridder the others, whose
visibilities are small. Each time the degridder is used, its error is measured with the
direct sum for a part of the data. The listed point sources of the sky model
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`), which are
bright and between the pixels, always go through the direct sum.
"""

import time
from typing import NamedTuple

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
    transform_polarization_basis,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    most_visibilities,
    resolve_visibility_prediction_params,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    select_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    brightest_pixels,
    image_point_sources,
    image_reference_direction,
    pixels_with_flux,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    point_sources_of_channel,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
    kernel_makes_direction_offsets,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.polarization_labels import polarization_basis

VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")
# The parts of ``T_degrid``.
PREDICTION_STAGES = (
    "T_direct_sum",
    "T_degridder_table",
    "T_degridder",
    "T_degridder_error",
)
# Pixels that have together no more than this part of the flux are not predicted.
_FAINT_TAILS = 1e-9


class SkyModel(NamedTuple):
    """The pixels of the sky model."""

    #: ``[n_image_channel, n_stokes, n_l, n_m]``, Jy/pixel, ``P S``. Q and U are relative
    #: to the axis ``m`` of the image.
    planes: np.ndarray
    stokes: np.ndarray
    #: ``[n_image_channel, n_l, n_m]``, ``P``.
    primary_beam: np.ndarray
    l: np.ndarray  # noqa: E741
    m: np.ndarray
    reference_direction: np.ndarray
    frame: str
    #: The channels of the image that have data.
    image_channels: np.ndarray


class Data(NamedTuple):
    """The data of a Measurement Set, as the direct sum takes them."""

    #: ``[n_time, n_baseline, 3]``, m, about the phase centre of each time.
    uvw: np.ndarray
    antenna1: np.ndarray
    antenna2: np.ndarray
    frequency: np.ndarray
    polarization: np.ndarray
    antenna_response: dict
    #: ``[n_frequency]``, the channel of the image for each channel. ``None`` for a sky that
    #: has a flux density for each of these channels.
    image_channel: np.ndarray | None = None


def predict_sky_model_visibilities(
    ps_xdt,
    img_xds,
    setup_products,
    ms_data_group_in_name,
    image_data_group_in_name="model",
    instrument_polarization_basis="linear",
    processing_function_threads=1,
    complex_dtype=np.complex64,
    *,
    visibility_prediction_params=None,
    fft_backend="scipy",
    kernels: str | dict | None = None,
    image_data_variables_delete=(),
):
    """Predict the visibilities of a flat noise sky model through the beams of the antennas.

    The value of a pixel is the flux density ``S`` of a point source at its centre times
    the primary beam ``P`` there. The visibilities are the sum over the pixels with
    ``S``, each through the Jones matrices of the two antennas, with their own pointing
    and parallactic angle, and with the ``w`` term. ``visibility_prediction_params`` tell
    which pixels go through the direct sum and which through the degridder. An extended
    component of a deconvolver has faint tails over the whole image: the faintest pixels,
    which have together at most 1e-9 of the flux, are left out.

    The listed point sources of the model are added by the direct sum, all of them and at
    any distance from the centre of the image. Their fluxes are those of the sky, so nothing
    is divided by ``P``.

    As
    :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_model.predict_model_visibilities_single_field`
    it turns the dataset to the correlations for the gridding that follows, and returns
    the model, which would be rounded by this turn and the one back.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``. Changed in place: each
        gets ``VISIBILITY_CYCLE_MODEL``, in the data group ``"cycle_model"``.
    img_xds : xarray.Dataset
        Image in Stokes parameters with one time. Changed in place: the model is taken
        out of it, and it is turned to the correlations. The model becomes 0 where the
        primary beam is 0: an extended component of a deconvolver can reach beyond the
        ends of the beams, where no antenna sees it.
    setup_products : dict
        ``antenna_responses`` from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.
        Changed in place, unless the direct sum takes all pixels by request:

        - ``gridded_model_flux`` ``[n_frequency, n_polarization]`` float64, Jy: the sum of
          the model pixels of each image plane that went through the degridder;
        - ``gridded_prediction_error`` ``[n_frequency]`` float64: the error of the
          degridder in each channel of the image, rms difference from the direct sum over
          the rms of the direct sum, from a part of the data and all correlations, and NaN
          for a channel without a measurement. It is there as soon as the degridder was
          used, and is that of its last use;
        - ``degridder_tables`` and ``degridder_had_warning``, which
          :mod:`~astroviper.processing_functions.imaging.residual_update.degrid_sky_model`
          needs in the next cycle.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged. The direct sum needs the
        baselines about the phase centre: the role ``uvw_phase_center``, which the group
        of a mosaic has, else ``uvw``. The degridder takes ``uvw``, as the gridders.
    image_data_group_in_name : str, optional
        Data group whose ``sky`` is the model, in Jy/pixel with Q and U relative to the
        axis ``m`` of the image, and whose ``primary_beam`` is ``P``. If it has a list of
        point sources
        (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`),
        they are a part of the model. The list stays in ``img_xds``.
    instrument_polarization_basis : str, optional
        Correlation basis of the visibilities: ``"linear"`` or ``"circular"``.
    processing_function_threads : int, optional
    complex_dtype : numpy.dtype, optional
        Type of the visibilities, ``complex64`` or ``complex128``. The direct sum has
        double precision, except for ``complex64`` with ``vis=fast`` or ``vis=gpu``: there
        a source of 1 Jy has an error below 1e-6 Jy, within the limits that
        :func:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities.add_point_source_visibilities`
        names. The uv grids of the degridder have single precision.
    visibility_prediction_params : dict or None, optional
        ``predict``, ``n_dft_pixels`` and ``convolution_function_tolerance``. ``None`` and
        keys that are not there: the defaults of
        :func:`~astroviper.processing_functions.imaging.config_check.wide_field.resolve_visibility_prediction_params`.
    fft_backend : str, optional
        FFT library of the degridder.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    image_data_variables_delete : sequence of str, optional
        Variables of ``img_xds`` that the caller makes again. They are deleted before the
        prediction, which needs memory, but not by a call that is refused.

    Returns
    -------
    model : xarray.DataArray
        The model in Stokes parameters, under the name that it had in ``img_xds``.
    timing : dict
        Seconds: ``T_transform_pol`` of the turn to the correlations, ``T_degrid`` of the
        prediction, and its parts ``T_direct_sum``, ``T_degridder_table``,
        ``T_degridder`` and ``T_degridder_error``, the measurement of the error.

    Raises
    ------
    TypeError, ValueError
        For ``visibility_prediction_params`` that are wrong or, with ``"gridded"``, not
        possible with these beam models, and if the model or the primary beam is not
        finite at a pixel with flux, or a listed point source is not finite. Then nothing is
        changed.
    """
    start = time.time()
    antenna_responses = {
        ms_name: setup_products["antenna_responses"][ms_name] for ms_name in ps_xdt
    }
    data = {
        ms_name: data_of_ms(
            ms_xdt,
            antenna_responses[ms_name],
            ms_data_group_in_name,
            get_frequency_map(img_xds, ms_xdt),
        )
        for ms_name, ms_xdt in ps_xdt.items()
    }
    params = resolve_visibility_prediction_params(
        visibility_prediction_params,
        antenna_responses,
        most_visibilities(
            ps_xdt, {ms_name: of_ms.image_channel for ms_name, of_ms in data.items()}
        ),
    )
    data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    model = img_xds[data_group["sky"]]
    # The primary beam is the same in all polarization planes.
    primary_beam = img_xds[data_group["primary_beam"]].isel(time=0, polarization=0)
    sky_model = SkyModel(
        model.isel(time=0).transpose("frequency", "polarization", "l", "m").values,
        model.polarization.values,
        primary_beam.transpose("frequency", "l", "m").values,
        img_xds.l.values,
        img_xds.m.values,
        *image_reference_direction(img_xds),
        np.unique(np.concatenate([of_ms.image_channel for of_ms in data.values()])),
    )
    point_sources = {
        channel: point_sources_of_channel(
            img_xds, (0, channel), image_data_group_in_name
        )
        for channel in sky_model.image_channels
    }
    summed, gridded = _pixels_to_predict(sky_model, processing_function_threads), None
    degridder = None
    if (
        params["predict"] == "gridded"
        and np.count_nonzero(summed) > params["n_dft_pixels"]
    ):
        # It takes the direct sum from this module.
        from astroviper.processing_functions.imaging.residual_update.degrid_sky_model import (
            make_degridder,
        )

        degridder = make_degridder(
            ps_xdt,
            img_xds,
            sky_model,
            data,
            setup_products,
            ms_data_group_in_name,
            params["convolution_function_tolerance"],
            is_required=(visibility_prediction_params or {}).get("predict")
            == "gridded",
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    # Nothing is refused from here on, where the arguments change.
    if image_data_variables_delete:
        img_xds.xr_img.delete_data_variables(
            variables=list(image_data_variables_delete)
        )
    for of_channel, beam in zip(sky_model.planes, sky_model.primary_beam, strict=True):
        of_channel[:, beam == 0.0] = 0.0
    if degridder is not None:
        brightest = _brightest_pixels(sky_model, params["n_dft_pixels"])
        summed, gridded = summed & brightest, summed & ~brightest
    if params["predict"] == "gridded":
        setup_products["gridded_model_flux"] = _flux_of_pixels(sky_model, gridded)
    del img_xds[model.name]
    start_transform = time.time()
    transform_polarization_basis(
        img_xds,
        new_polarization_basis=instrument_polarization_basis,
        overwrite=True,
        processing_function_threads=processing_function_threads,
    )
    T_transform_pol = time.time() - start_transform

    timing = dict.fromkeys(PREDICTION_STAGES, 0.0)
    start_sum = time.time()
    visibilities = empty_model_visibilities(ps_xdt, complex_dtype)
    for ms_name, of_ms in data.items():
        add_direct_sum(
            visibilities[ms_name],
            of_ms,
            sky_model,
            summed,
            processing_function_threads,
            kernels=kernels,
        )
        add_listed_point_sources(
            visibilities[ms_name],
            of_ms,
            point_sources,
            processing_function_threads,
            kernels=kernels,
        )
    timing["T_direct_sum"] = time.time() - start_sum
    if degridder is not None:
        measured, timing_of_degridder = degridder.add_pixels(visibilities, gridded)
        timing.update(timing_of_degridder)
        _record_error(setup_products, degridder, measured, sky_model, img_xds)
        degridder.release()

    keep_model_visibilities(ps_xdt, visibilities, ms_data_group_in_name)
    timing["T_transform_pol"] = T_transform_pol
    timing["T_degrid"] = time.time() - start - T_transform_pol
    return model, timing


def data_of_ms(ms_xdt, antenna_response, ms_data_group_in_name, image_channel=None):
    """What the direct sum takes of a Measurement Set.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        With ``antenna_xds``. Not changed.
    antenna_response : dict
        From
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
    ms_data_group_in_name : str
        The role ``uvw_phase_center`` of this data group, else ``uvw``.
    image_channel : numpy.ndarray, [n_frequency] int, optional

    Returns
    -------
    Data
    """
    data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
    uvw_name = data_group.get("uvw_phase_center", data_group["uvw"])
    return Data(
        ms_xdt[uvw_name].transpose("time", "baseline_id", ...).values,
        *baseline_antennas(ms_xdt),
        ms_xdt.frequency.values,
        ms_xdt.polarization.values,
        antenna_response,
        image_channel,
    )


def empty_model_visibilities(ps_xdt, complex_dtype):
    """Zeros for the visibilities of a new sky model.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Changed in place: the visibilities of the last model are deleted first, which gives
        their memory to the new ones.
    complex_dtype : numpy.dtype

    Returns
    -------
    dict
        ``{ms_name: [n_time, n_baseline, n_frequency, n_correlation]}``.
    """
    for ms_xdt in ps_xdt.values():
        ms_xdt.dataset = ms_xdt.dataset.drop_vars(
            "VISIBILITY_CYCLE_MODEL", errors="ignore"
        )
    return {
        ms_name: np.zeros(
            [ms_xdt.sizes[dim] for dim in VISIBILITY_DIMS], dtype=complex_dtype
        )
        for ms_name, ms_xdt in ps_xdt.items()
    }


def keep_model_visibilities(ps_xdt, visibilities, ms_data_group_in_name):
    """Give each Measurement Set the visibilities of the sky model.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Changed in place: each gets ``VISIBILITY_CYCLE_MODEL``, in the data group ``"cycle_model"``.
    visibilities : dict
        ``{ms_name: [n_time, n_baseline, n_frequency, n_correlation]}``. Not copied.
    ms_data_group_in_name : str
        The data group that is imaged. The group of the model has its other roles.
    """
    for ms_name, ms_xdt in ps_xdt.items():
        _, data_group_out = create_data_groups_in_and_out(
            ms_xdt,
            data_group_in_name=ms_data_group_in_name,
            data_group_out_name="cycle_model",
            data_group_out_modified={"correlated_data": "VISIBILITY_CYCLE_MODEL"},
            overwrite=True,
        )
        ms_xdt["VISIBILITY_CYCLE_MODEL"] = xr.DataArray(
            visibilities[ms_name], dims=VISIBILITY_DIMS
        )
        modify_data_groups_xds(
            ms_xdt,
            data_group_out_name="cycle_model",
            data_group_out=data_group_out,
            description="Predicted the sky model through the beams of the antennas.",
        )


def add_direct_sum(
    visibility,
    data,
    sky_model,
    pixels,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Add the exact visibilities of some pixels of a sky model.

    Parameters
    ----------
    visibility : numpy.ndarray, [n_time, n_baseline, n_frequency, n_correlation]
        ``complex64`` or ``complex128``. Changed in place.
    data : Data
    sky_model : SkyModel
    pixels : numpy.ndarray, [n_l, n_m] bool, or None
        ``None``: all pixels with flux.
    processing_function_threads : int
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    point_sources = image_point_sources(
        sky_model.planes,
        sky_model.stokes,
        sky_model.l,
        sky_model.m,
        sky_model.reference_direction,
        data.polarization,
        data.image_channel,
        sky_model.primary_beam,
        pixels,
        frame=sky_model.frame,
        direction_frame=sky_model.frame,
        n_phase_center=n_phase_center_in_memory(data, visibility.dtype, kernels),
        polarization_frame="image_axes",
    )
    add_point_sources(
        visibility, data, point_sources, processing_function_threads, kernels=kernels
    )


def n_phase_center_in_memory(data, complex_dtype, kernels: str | dict | None):
    """The number of phase centres from which the direct sum holds the direction of each
    pixel. It sets the size of the blocks of pixels.

    Parameters
    ----------
    data : Data
    complex_dtype : numpy.dtype
        Of the visibilities.
    kernels : str, dict or None
        As for :func:`add_direct_sum`.
    """
    if kernel_makes_direction_offsets(complex_dtype, kernels, data.antenna_response):
        return 1
    return len(data.antenna_response["phase_center_ra_dec"])


def add_point_sources(
    visibility,
    data,
    point_sources,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Add the exact visibilities of point sources, one block of them after the other.

    Parameters
    ----------
    visibility : numpy.ndarray, [n_time, n_baseline, n_frequency, n_correlation]
        ``complex64`` or ``complex128``. Changed in place.
    data : Data
    point_sources : iterator of tuple
        Blocks of flux and direction, in the frame of the antenna response, from
        :func:`~astroviper.processing_functions.visibility_prediction.image_point_sources.image_point_sources`
        or
        :func:`~astroviper.processing_functions.visibility_prediction.image_point_sources.taylor_point_sources`.
    processing_function_threads : int
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    for flux, ra_dec in point_sources:
        add_point_source_visibilities(
            visibility,
            data.uvw,
            data.antenna1,
            data.antenna2,
            data.frequency,
            flux,
            ra_dec,
            data.antenna_response,
            processing_function_threads,
            kernels=kernels,
        )


def add_listed_point_sources(
    visibility,
    data,
    point_sources,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Add the exact visibilities of the listed point sources of a sky model.

    Parameters
    ----------
    visibility : numpy.ndarray, [n_time, n_baseline, n_frequency, n_correlation]
        ``complex64`` or ``complex128``. Changed in place.
    data : Data
    point_sources : dict
        For each channel of the image that ``data`` has its
        :class:`~astroviper.processing_functions.visibility_prediction.point_source_list.PointSources`.
    processing_function_threads : int
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    is_circular = polarization_basis(data.polarization) == ("R", "L")
    matrix, _, _ = select_transform_matrix(
        frozenset(STOKES), "circular" if is_circular else "linear"
    )
    for image_channel in np.unique(data.image_channel):
        flux, ra_dec = point_sources[image_channel]
        if not len(flux):
            continue
        channels = np.flatnonzero(data.image_channel == image_channel)
        of_channel, antenna_response = visibility, data.antenna_response
        if channels.size < data.frequency.size:
            # A source can have another place in each channel of the image, and the kernels
            # do not take a part of an array.
            shape = (*visibility.shape[:2], channels.size, visibility.shape[3])
            of_channel = np.zeros(shape, visibility.dtype)
            antenna_response = select_antenna_response(
                antenna_response, channels=channels
            )
        add_point_source_visibilities(
            of_channel,
            data.uvw,
            data.antenna1,
            data.antenna2,
            data.frequency[channels],
            np.einsum("cp,sp->sc", matrix, flux)[:, None, None],
            ra_dec[None],
            antenna_response,
            processing_function_threads,
            kernels=kernels,
        )
        if of_channel is not visibility:
            visibility[:, :, channels] += of_channel


def _pixels_to_predict(sky_model, processing_function_threads):
    """``[n_l, n_m]`` bool, the pixels with flux where an antenna sees them, without the
    faintest ones. Refuses values that are not finite. Changes nothing."""
    planes, primary_beam = sky_model.planes, sky_model.primary_beam
    channels, shape = sky_model.image_channels, planes.shape[2:]
    with_flux, unknown, selected = np.zeros((3, *shape), dtype=bool)

    def find(rows):
        for i in channels:
            in_channel = np.any(planes[i][:, rows] != 0, axis=0)
            with_flux[rows] |= in_channel
            unknown[rows] |= in_channel & ~np.isfinite(primary_beam[i, rows])

    for_row_blocks(find, shape, processing_function_threads)
    # This refuses a pixel without a flux density or a direction.
    pixels_with_flux(planes, sky_model.l, sky_model.m, channels, selection=with_flux)
    if unknown.any():
        raise ValueError(
            f"primary_beam is not finite at {np.count_nonzero(unknown)} of the "
            f"{np.count_nonzero(with_flux)} pixels with flux."
        )

    def peak(channel, rows):
        """The largest Stokes parameter of each pixel."""
        largest = np.abs(planes[channel][:, rows]).max(axis=0)
        return np.where(primary_beam[channel, rows] == 0.0, 0.0, largest)

    of_rows = np.zeros((len(planes), shape[0]))

    def add(rows):
        for i in channels:
            of_rows[i, rows] = peak(i, rows).sum(axis=1, dtype=np.float64)

    def select(rows):
        for i in channels:
            selected[rows] |= peak(i, rows) > limit[i]

    for_row_blocks(add, shape, processing_function_threads)
    limit = _FAINT_TAILS * of_rows.sum(axis=1) / selected.size
    for_row_blocks(select, shape, processing_function_threads)
    return selected


def _brightest_pixels(sky_model, n_pixels):
    """``[n_l, n_m]`` bool, one selection for all channels: most of the time of a pixel in
    the direct sum does not depend on their number."""
    planes = sky_model.planes
    if sky_model.image_channels.size < len(planes):
        planes = planes[sky_model.image_channels]
    return brightest_pixels(planes.reshape(-1, *planes.shape[2:]), n_pixels)


def _flux_of_pixels(sky_model, pixels):
    """``[n_image_channel, n_stokes]``, Jy, the sum of the model over ``pixels``, 0 for
    ``None``."""
    flux = np.zeros(sky_model.planes.shape[:2])
    if pixels is not None:
        for channel in sky_model.image_channels:
            for i, plane in enumerate(sky_model.planes[channel]):
                flux[channel, i] = np.sum(plane, where=pixels, dtype=np.float64)
    return flux


def _record_error(setup_products, degridder, measured, sky_model, img_xds):
    """Keep the error of the degridder in each channel, tell the size of its tables when it
    is used first, and give one warning in a run if it is not accurate enough."""
    if "gridded_prediction_error" not in setup_products:
        n_tables = sum(
            len(group) for of in degridder.table_frequency.values() for group in of
        )
        logger.info(
            "The degridder for the faint pixels of the sky model has tables of the beams "
            f"of up to {measured['table_size'] / 2**20:.0f} MiB, at {n_tables} "
            f"frequencies for {len(degridder.table_frequency)} channels of the image. The "
            f"data are up to {measured['table_distance'] / 1e6:.3g} MHz from them."
        )
    setup_products["gridded_prediction_error"] = measured["error"]
    if not setup_products.get("degridder_had_warning", False):
        warning = degridder.warning_of_error(
            measured,
            img_xds.frequency.values,
            (
                setup_products["gridded_model_flux"],
                _flux_of_pixels(sky_model, np.ones(sky_model.planes.shape[2:], bool)),
            ),
        )
        if warning is not None:
            logger.warning(warning)
        setup_products["degridder_had_warning"] = warning is not None
