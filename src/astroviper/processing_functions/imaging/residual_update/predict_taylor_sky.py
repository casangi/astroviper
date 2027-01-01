"""The visibilities of the sky model of a continuum image, seen through the beam of each antenna.

As in :mod:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model`, the
direct sum predicts the brightest pixels and a degridder the others
(:mod:`~astroviper.processing_functions.imaging.residual_update.degrid_taylor_sky`).

Flagged visibilities enter no sum of a residual update, and of many observations they are
half of the data. So the prediction leaves out the integrations, baselines and channels that
have nothing else.
"""

import time

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.config_check.wide_field import (
    most_visibilities,
    resolve_visibility_prediction_params,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    values_at_points,
)
from astroviper.processing_functions.imaging.residual_update.chi_squared import (
    valid_samples_in_blocks,
)
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    PREDICTION_STAGES,
    VISIBILITY_DIMS,
    add_point_sources,
    data_of_ms,
    empty_model_visibilities,
    keep_model_visibilities,
    n_phase_center_in_memory,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    select_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    brightest_pixels,
    image_reference_direction,
    stokes_labels,
    taylor_point_sources,
)
from astroviper.utils.data_group_tools import modify_data_groups_xds
from astroviper.utils.data_tree import release_data_tree

# Where more than this part of the samples would be left, all are predicted.
_MOST_TO_SELECT = 0.9


def predict_taylor_sky(
    ps_xdt,
    sky_xds,
    setup_products,
    reference_frequency,
    ms_data_group_in_name,
    processing_function_threads=1,
    complex_dtype=np.complex64,
    *,
    taylor_variable=taylor_planes.WIDE_FIELD_TAYLOR_VARIABLE,
    visibility_prediction_params=None,
    fft_backend="scipy",
    kernels: str | dict | None = None,
):
    """Predict the visibilities of a sky model with Taylor terms.

    As
    :func:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model.predict_sky_model_visibilities`,
    with a list of pixels in the place of an image cube. Each pixel is a point source at
    its centre. In every channel of the data it has the flux density
    ``sum_t SKY[t] x**t``, with the Taylor variable ``x``, the beams of the antennas and
    the ``u, v, w`` of this channel: channels that go into the same image channel are not
    predicted together.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``. Changed in place: each
        gets ``VISIBILITY_CYCLE_MODEL``, in the data group ``"cycle_model"``. If the data
        group has imaging weights, it is NaN in the integrations, baselines and channels
        where no sample is valid
        (:func:`~astroviper.processing_functions.imaging.weight_statistics.valid_sample_mask`),
        unless these are few.
    sky_xds : xarray.Dataset
        The pixels that are not 0, from the model update
        (:func:`~astroviper.processing_functions.imaging.model_update.update_taylor_sky.update_taylor_sky`)
        or from :func:`make_sky_xds`. ``SKY`` ``(pixel, taylor_term, polarization)`` is the
        flux density of each term in Jy/pixel: that of the sky, without the primary beam
        that the terms of the image have, and with Q and U relative to the axis ``m`` of
        the image. ``L_INDEX`` and ``M_INDEX`` ``(pixel)`` are the numbers of the pixel on
        the axes ``l`` and ``m``. These are coordinates, as ``polarization`` with the
        Stokes parameters, and the attribute ``coordinate_system_info`` is that of the
        image.
    setup_products : dict
        ``antenna_responses`` from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.
        If there are more pixels than ``n_dft_pixels``, also ``taylor_normalization_xds``
        (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`),
        and the dict changes in place: it gets ``gridded_prediction``, with

        - ``model_flux`` ``[n_polarization]``, Jy: the sum over the pixels of the degridder
          of the first term times the primary beam;
        - ``error``: the error of the degridder in the channel of the data that is farthest
          from the tables of the beams, the rms of its difference from the direct sum over
          the rms of the direct sum; NaN if there was no used sample;
        - ``warning``: what to tell the user of this error, or ``None``.
    reference_frequency : float, Hz
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged. The direct sum needs the
        baselines about the phase centre: the role ``uvw_phase_center``, which the group
        of a mosaic has, else ``uvw``.
    processing_function_threads : int, optional
    complex_dtype : numpy.dtype, optional
        Type of ``VISIBILITY_CYCLE_MODEL``, ``complex64`` or ``complex128``.
    taylor_variable : {"frequency", "log_frequency"}, optional
        See
        :func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`.
    visibility_prediction_params : dict, optional
        As for
        :func:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model.predict_sky_model_visibilities`.
        The brightest pixels are those with the largest value of the sky model times the
        primary beam in any channel of the image: the same ones in each part of the data. If
        the data have the effects of wide channels or long integrations, which the degridder
        leaves out, this value is multiplied by its error at the place of the pixel for the
        baselines and the phase centres of ``ps_xdt``: each part of the data then has its own
        pixels, far from its phase centres also fainter ones.
        An application gives ``n_dft_pixels``. Without it the number is that for the
        channel of ``ps_xdt`` with the most data.
    fft_backend : str, optional
        Library of the FFTs, one of
        :data:`~astroviper.processing_functions.fft.FFT_BACKENDS`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    dict
        ``T_degrid``, seconds of the prediction, and its parts ``T_direct_sum``,
        ``T_degridder_table``, ``T_degridder`` and ``T_degridder_error``.

    Raises
    ------
    KeyError
        If ``setup_products`` has no ``taylor_normalization_xds``, and there are more pixels
        than ``n_dft_pixels``.
    ValueError
        If a value of ``SKY`` is not finite, for polarization planes that are not Stokes
        parameters, for wrong ``visibility_prediction_params`` and, with ``"gridded"``, if
        the degridder can have no table of the beams. Then nothing is changed.
    """
    start = time.time()
    antenna_responses = {
        ms_name: setup_products["antenna_responses"][ms_name] for ms_name in ps_xdt
    }
    params = resolve_visibility_prediction_params(
        visibility_prediction_params, antenna_responses, most_visibilities(ps_xdt)
    )
    sky = _taylor_sky(sky_xds, reference_frequency, taylor_variable)
    parts, numbers = _parts_with_valid_samples(ps_xdt, ms_data_group_in_name)
    data = {
        ms_name: data_of_ms(
            part,
            antenna_responses[ms_name]
            if numbers[ms_name] is None
            else select_antenna_response(
                antenna_responses[ms_name],
                numbers[ms_name]["time"],
                channels=numbers[ms_name]["frequency"],
            ),
            ms_data_group_in_name,
        )
        for ms_name, part in parts.items()
    }
    is_gridded, degridder = np.zeros(len(sky.flux), dtype=bool), None
    is_large = len(sky.flux) > params["n_dft_pixels"]
    if params["predict"] == "gridded" and is_large and parts:
        # It takes the direct sum from predict_sky_model.
        from astroviper.processing_functions.imaging.residual_update.degrid_taylor_sky import (
            make_taylor_degridder,
        )

        primary_beam, brightness = _brightness_of_pixels(sky, setup_products)
        degridder = make_taylor_degridder(
            parts,
            sky_xds,
            sky,
            data,
            ms_data_group_in_name,
            params["convolution_function_tolerance"],
            is_required=(visibility_prediction_params or {}).get("predict")
            == "gridded",
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )
        if degridder is not None:
            # One column of pixels in sky-list order. The selector
            # scans rows in bounded blocks and breaks ties in this order.
            error = degridder.error_of_pixels()
            if error is not None:
                brightness = brightness * error
            direct = brightest_pixels(brightness[None, :, None], params["n_dft_pixels"])
            is_gridded = ~direct[:, 0]
    try:
        summed = sky.select(~is_gridded) if is_gridded.any() else sky
        lm = np.stack([sky.l[summed.l_index], sky.m[summed.m_index]], axis=-1)
        # This refuses a sky that cannot be predicted, before the last model is deleted.
        point_sources = {
            ms_name: taylor_point_sources(
                summed.flux,
                lm,
                taylor_planes.taylor_variable(
                    of_ms.frequency, reference_frequency, taylor_variable
                ),
                sky.reference_direction,
                of_ms.polarization,
                frame=sky.frame,
                direction_frame=sky.frame,
                n_phase_center=n_phase_center_in_memory(of_ms, complex_dtype, kernels),
                polarization_frame="image_axes",
            )
            for ms_name, of_ms in data.items()
        }

        timing = dict.fromkeys(PREDICTION_STAGES, 0.0)
        start_sum = time.time()
        # The last model goes first: this one gets its memory.
        for ms_xdt in ps_xdt.values():
            ms_xdt.dataset = ms_xdt.dataset.drop_vars(
                "VISIBILITY_CYCLE_MODEL", errors="ignore"
            )
        visibilities = empty_model_visibilities(parts, complex_dtype)
        for ms_name, of_ms in data.items():
            add_point_sources(
                visibilities[ms_name],
                of_ms,
                point_sources[ms_name],
                processing_function_threads,
                kernels=kernels,
            )
        timing["T_direct_sum"] = time.time() - start_sum
        if is_gridded.any():
            measured, timing_of_degridder = degridder.add_pixels(
                visibilities, is_gridded
            )
            timing.update(timing_of_degridder)
            flux = [
                of_pixels.at(measured["frequency"][0]).sum(axis=0, keepdims=True)
                for of_pixels in (sky.select(is_gridded), sky)
            ]
            first_term = sky_xds.SKY.isel(taylor_term=0).transpose("pixel", ...).values
            setup_products["gridded_prediction"] = {
                "model_flux": primary_beam[is_gridded] @ first_term[is_gridded],
                "error": measured["error"].item(),
                "warning": degridder.warning_of_error(
                    measured, measured["frequency"], flux
                ),
            }
    finally:
        if degridder is not None:
            degridder.release()
        for ms_name, part in parts.items():
            if numbers[ms_name] is not None:
                release_data_tree(part)
    del data, parts
    for ms_name, ms_xdt in ps_xdt.items():
        if numbers[ms_name] is not None:
            visibilities[ms_name] = _with_all_samples(
                visibilities.pop(ms_name, None),
                numbers[ms_name],
                [ms_xdt.sizes[dim] for dim in VISIBILITY_DIMS],
                complex_dtype,
                processing_function_threads,
            )
    keep_model_visibilities(ps_xdt, visibilities, ms_data_group_in_name)
    timing["T_degrid"] = time.time() - start
    return timing


def _parts_with_valid_samples(ps_xdt, ms_data_group_name):
    """The data to predict.

    Returns
    -------
    parts : dict
        ``{ms_name: node}``, without the Measurement Sets that have no valid sample. A node
        is that of ``ps_xdt``, or a new one with the integrations, baselines and channels
        that have valid samples, which has no visibilities.
    numbers : dict
        ``{ms_name: {"time": ..., "baseline_id": ..., "frequency": ...}}``, the numbers of
        these in the Measurement Set, ``None`` for a node of ``ps_xdt``.
    """
    parts, numbers = {}, {}
    for ms_name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_name]
        parts[ms_name], numbers[ms_name] = ms_xdt, None
        if not {"weight", "weight_imaging", "flag"} <= set(data_group):
            continue
        axes = ("time", "baseline_id", "frequency")
        has_valid = [np.zeros(ms_xdt.sizes[axis], dtype=bool) for axis in axes]
        for times, valid in valid_samples_in_blocks(ms_xdt, ms_data_group_name):
            valid = valid.any(axis=3)
            has_valid[0][times] = valid.any(axis=(1, 2))
            has_valid[1] |= valid.any(axis=(0, 2))
            has_valid[2] |= valid.any(axis=(0, 1))
        if np.prod([of_axis.mean() for of_axis in has_valid]) > _MOST_TO_SELECT:
            continue
        numbers[ms_name] = {
            axis: np.flatnonzero(of_axis)
            for axis, of_axis in zip(axes, has_valid, strict=True)
        }
        del parts[ms_name]
        if has_valid[0].any():
            parts[ms_name] = _part_of_ms(ms_xdt, data_group, numbers[ms_name])
    return parts, numbers


def _part_of_ms(ms_xdt, data_group, numbers):
    """Some integrations, baselines and channels of a Measurement Set, without visibilities."""
    roles = ("uvw", "uvw_phase_center", "weight", "weight_imaging", "flag")
    needed = {data_group[role] for role in roles if role in data_group}
    dataset = ms_xdt.to_dataset(inherit=False)
    dataset = dataset.drop_vars(set(dataset.data_vars) - needed)
    return xr.DataTree(
        dataset.isel(numbers),
        children={
            name: xr.DataTree(
                child.to_dataset(inherit=False).isel(numbers, missing_dims="ignore")
            )
            for name, child in ms_xdt.children.items()
        },
    )


def _with_all_samples(
    visibility, numbers, shape, complex_dtype, processing_function_threads
):
    """The visibilities of a part of a Measurement Set at their places among all samples, and
    NaN at the others. ``None``: there is no such part."""
    of_all = np.empty(shape, dtype=complex_dtype)
    place = np.ix_(numbers["baseline_id"], numbers["frequency"])
    row = np.full(shape[0], -1)
    row[numbers["time"]] = np.arange(numbers["time"].size)

    def fill(times):
        for number in range(*times.indices(shape[0])):
            of_all[number] = np.nan
            if row[number] >= 0:
                of_all[number][place] = visibility[row[number]]

    for_row_blocks(
        fill, (shape[0], int(np.prod(shape[1:]))), processing_function_threads
    )
    return of_all


def largest_gridded_prediction(predictions):
    """What to record of the degridder for several parts of the data.

    Parameters
    ----------
    predictions : iterable of dict or None
        ``gridded_prediction`` of :func:`predict_taylor_sky` for each part, ``None`` where the
        direct sum predicted all pixels.

    Returns
    -------
    dict or None
        That with the largest error, and one with a warning before one without.
    """
    return max(
        (prediction for prediction in predictions if prediction is not None),
        key=lambda prediction: (
            prediction["warning"] is not None,
            np.nan_to_num(prediction["error"], nan=-1.0),
        ),
        default=None,
    )


def _taylor_sky(sky_xds, reference_frequency, taylor_variable):
    """The :class:`~astroviper.processing_functions.imaging.residual_update.degrid_taylor_sky.TaylorSky`
    of a dataset. A Stokes parameter that it does not have is 0."""
    from astroviper.processing_functions.imaging.residual_update.degrid_taylor_sky import (
        TaylorSky,
    )

    sky = sky_xds.SKY.transpose("pixel", "taylor_term", "polarization").values
    flux = np.zeros((*sky.shape[:2], len(STOKES)))
    stokes = stokes_labels(sky_xds.polarization.values)
    flux[..., [STOKES.index(label) for label in stokes]] = sky
    return TaylorSky(
        flux,
        sky_xds.L_INDEX.values,
        sky_xds.M_INDEX.values,
        sky_xds.l.values,
        sky_xds.m.values,
        *image_reference_direction(sky_xds),
        reference_frequency,
        taylor_variable,
    )


def _brightness_of_pixels(sky, setup_products):
    """The primary beam at each pixel, and the largest value there of the sky times this beam,
    in any Stokes parameter and channel of the image."""
    if "taylor_normalization_xds" not in setup_products:
        raise KeyError(
            f"The degridder for some of the {len(sky.flux)} pixels of the sky model needs "
            "setup_products['taylor_normalization_xds'], from make_taylor_normalization."
        )
    taylor_normalization_xds = setup_products["taylor_normalization_xds"]
    primary_beam = values_at_points(
        taylor_normalization_xds.PRIMARY_BEAM.isel(time=0, frequency=0),
        sky.l[sky.l_index],
        sky.m[sky.m_index],
    )
    largest = np.zeros(len(sky.flux))
    for x in taylor_normalization_xds.TAYLOR_VARIABLE.values:
        powers = x ** np.arange(sky.flux.shape[1])
        flux = np.einsum("pts,t->ps", sky.flux, powers)
        np.maximum(largest, np.abs(flux).max(axis=1), out=largest)
    return primary_beam, np.abs(primary_beam) * largest


def make_sky_xds(img_xds, l_index, m_index, sky):
    """The dataset of a sky model that is a list of pixels, for :func:`predict_taylor_sky`.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image that has the pixels.
    l_index, m_index : numpy.ndarray
        ``[pixel]``, their numbers on the axes ``l`` and ``m``.
    sky : numpy.ndarray
        ``[pixel, taylor_term, polarization]`` float64, Jy.

    Returns
    -------
    xarray.Dataset
        ``SKY``, ``L_INDEX`` and ``M_INDEX``.
    """
    return xr.Dataset(
        {
            "SKY": (("pixel", "taylor_term", "polarization"), sky),
            "L_INDEX": ("pixel", l_index.astype(np.int32)),
            "M_INDEX": ("pixel", m_index.astype(np.int32)),
        },
        coords={
            "l": img_xds.l.values,
            "m": img_xds.m.values,
            "taylor_term": np.arange(sky.shape[1]),
            "polarization": img_xds.polarization.values,
        },
        attrs={"coordinate_system_info": img_xds.attrs["coordinate_system_info"]},
    )


def install_taylor_sky(img_xds, sky_xds, image_data_group_name="model"):
    """Put a sky model that is a list of pixels into the image as its model.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with one time, ``PRIMARY_BEAM`` and a residual. Changed in place:
        gets ``SKY_MODEL`` ``(time, taylor_term, polarization, l, m)`` of the type of the
        residual, the Taylor terms of the sky times the primary beam, as the ``sky`` of the
        data group.
    sky_xds : xarray.Dataset or None
        As for :func:`predict_taylor_sky`, with all Stokes parameters of the image or more;
        ``None`` for a model without components.
    image_data_group_name : str, optional
    """
    residual = img_xds[img_xds.attrs["data_groups"]["residual"]["sky"]]
    model = np.zeros(
        [
            residual.sizes[name]
            for name in ("time", "taylor_term", "polarization", "l", "m")
        ],
        dtype=residual.dtype,
    )
    if sky_xds is not None:
        l_index, m_index = sky_xds.L_INDEX.values, sky_xds.M_INDEX.values
        primary_beam = img_xds.PRIMARY_BEAM.isel(time=0, frequency=0, polarization=0)
        primary_beam = primary_beam.transpose("l", "m").values[l_index, m_index]
        sky = sky_xds.SKY.sel(polarization=img_xds.polarization.values)
        sky = sky.transpose("taylor_term", "polarization", "pixel").values
        model[0][:, :, l_index, m_index] = sky * primary_beam
    img_xds["SKY_MODEL"] = (("time", "taylor_term", "polarization", "l", "m"), model)
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_name,
        data_group_out={"sky": "SKY_MODEL"},
        description="Sky model with beam models installed in the image.",
    )
