"""The visibilities of the sky model of a continuum image, seen through the beam of each antenna."""

import time

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    add_point_sources,
    data_of_ms,
    empty_model_visibilities,
    keep_model_visibilities,
    n_phase_center_in_memory,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    image_reference_direction,
    stokes_labels,
    taylor_point_sources,
)
from astroviper.utils.data_group_tools import modify_data_groups_xds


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
    kernels: str | dict | None = None,
):
    """Predict the visibilities of a sky model with Taylor terms by the exact direct sum.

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
        gets ``VISIBILITY_CYCLE_MODEL``, in the data group ``"cycle_model"``.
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
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    float
        ``T_degrid``, seconds of the prediction.

    Raises
    ------
    ValueError
        If a value of ``SKY`` is not finite, or for polarization planes that are not
        Stokes parameters. Then nothing is changed.
    """
    start = time.time()
    sky = sky_xds.SKY.transpose("pixel", "taylor_term", "polarization").values
    flux = np.zeros((*sky.shape[:2], len(STOKES)))
    stokes = stokes_labels(sky_xds.polarization.values)
    flux[..., [STOKES.index(label) for label in stokes]] = sky
    lm = np.stack(
        [
            sky_xds.l.values[sky_xds.L_INDEX.values],
            sky_xds.m.values[sky_xds.M_INDEX.values],
        ],
        axis=-1,
    )
    reference_direction, frame = image_reference_direction(sky_xds)
    data = {
        ms_name: data_of_ms(
            ms_xdt, setup_products["antenna_responses"][ms_name], ms_data_group_in_name
        )
        for ms_name, ms_xdt in ps_xdt.items()
    }
    # This refuses a sky that cannot be predicted, before the last model is deleted.
    point_sources = {
        ms_name: taylor_point_sources(
            flux,
            lm,
            taylor_planes.taylor_variable(
                of_ms.frequency, reference_frequency, taylor_variable
            ),
            reference_direction,
            of_ms.polarization,
            frame=frame,
            direction_frame=frame,
            n_phase_center=n_phase_center_in_memory(of_ms, complex_dtype, kernels),
            polarization_frame="image_axes",
        )
        for ms_name, of_ms in data.items()
    }
    visibilities = empty_model_visibilities(ps_xdt, complex_dtype)
    for ms_name, of_ms in data.items():
        add_point_sources(
            visibilities[ms_name],
            of_ms,
            point_sources[ms_name],
            processing_function_threads,
            kernels=kernels,
        )
    keep_model_visibilities(ps_xdt, visibilities, ms_data_group_in_name)
    return time.time() - start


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
