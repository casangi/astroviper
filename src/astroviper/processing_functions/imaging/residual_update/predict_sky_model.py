"""The visibilities of the sky model, seen through the beam of each antenna."""

import time

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    transform_polarization_basis,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_point_sources,
    image_reference_direction,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

_VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")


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
    kernels: str | dict | None = None,
):
    """Predict the visibilities of a flat noise sky model by the exact direct sum.

    The value of a pixel is the flux density ``S`` of a point source at its centre times
    the primary beam ``P`` there. The visibilities are the sum over the pixels with
    ``S``, each through the Jones matrices of the two antennas, with their own pointing
    and parallactic angle, and with the exact ``w`` term
    (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities`).

    As
    :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_model.predict_model_visibilities_single_field`
    it turns the dataset to the correlations for the gridding that follows, and returns
    the model, which would be rounded by this turn and the one back.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``. Changed in place: each
        gets ``VISIBILITY_MODEL``, in the data group ``"model"``.
    img_xds : xarray.Dataset
        Image in Stokes parameters with one time. Changed in place: the model is taken
        out of it, and it is turned to the correlations. The model becomes 0 where the
        primary beam is 0: an extended component of a deconvolver can reach beyond the
        ends of the beams, where no antenna sees it.
    setup_products : dict
        ``antenna_responses`` from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged. The baselines must be those
        about the phase centre: the role ``uvw_phase_center``, which the group of a mosaic
        has, else ``uvw``.
    image_data_group_in_name : str, optional
        Data group whose ``sky`` is the model, in Jy/pixel with Q and U relative to the
        axis ``m`` of the image, and whose ``primary_beam`` is ``P``.
    instrument_polarization_basis : str, optional
        Correlation basis of the visibilities: ``"linear"`` or ``"circular"``.
    processing_function_threads : int, optional
    complex_dtype : numpy.dtype, optional
        Type of ``VISIBILITY_MODEL``, ``complex64`` or ``complex128``. The sum over the
        pixels has double precision, except for ``complex64`` with ``vis=fast`` or
        ``vis=gpu``: there a source of 1 Jy has an error below 1e-6 Jy.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    model : xarray.DataArray
        The model in Stokes parameters, under the name that it had in ``img_xds``.
    T_transform_pol, T_degrid : float
        Seconds of the turn to the correlations and of the prediction.

    Raises
    ------
    ValueError
        If the primary beam or the model is not finite at a pixel with flux.
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    model = img_xds[data_group["sky"]]
    planes = model.isel(time=0).transpose("frequency", "polarization", "l", "m").values
    stokes = model.polarization.values
    # The primary beam is the same in all polarization planes.
    primary_beam = img_xds[data_group["primary_beam"]].isel(time=0, polarization=0)
    primary_beam = primary_beam.transpose("frequency", "l", "m").values
    for of_channel, beam in zip(planes, primary_beam, strict=True):
        of_channel[:, beam == 0.0] = 0.0
    reference_direction, frame = image_reference_direction(img_xds)
    del img_xds[model.name]

    start = time.time()
    transform_polarization_basis(
        img_xds, new_polarization_basis=instrument_polarization_basis, overwrite=True
    )
    T_transform_pol = time.time() - start

    start = time.time()
    for ms_name, ms_xdt in ps_xdt.items():
        antenna_response = setup_products["antenna_responses"][ms_name]
        data_group_in, data_group_out = create_data_groups_in_and_out(
            ms_xdt,
            data_group_in_name=ms_data_group_in_name,
            data_group_out_name="model",
            data_group_out_modified={"correlated_data": "VISIBILITY_MODEL"},
            overwrite=True,
        )
        # The visibilities of the last model are freed before the new ones are made.
        ms_xdt.dataset = ms_xdt.dataset.drop_vars("VISIBILITY_MODEL", errors="ignore")
        uvw_name = data_group_in.get("uvw_phase_center", data_group_in["uvw"])
        uvw = ms_xdt[uvw_name].transpose("time", "baseline_id", ...).values
        frequency = ms_xdt.frequency.values
        antenna1, antenna2 = baseline_antennas(ms_xdt)
        visibility = np.zeros(
            [ms_xdt.sizes[dim] for dim in _VISIBILITY_DIMS], dtype=complex_dtype
        )
        for flux, ra_dec in image_point_sources(
            planes,
            stokes,
            img_xds.l.values,
            img_xds.m.values,
            reference_direction,
            ms_xdt.polarization.values,
            get_frequency_map(img_xds, ms_xdt),
            primary_beam,
            frame=frame,
            direction_frame=frame,
            n_phase_center=len(antenna_response["phase_center_ra_dec"]),
            polarization_frame="image_axes",
        ):
            add_point_source_visibilities(
                visibility,
                uvw,
                antenna1,
                antenna2,
                frequency,
                flux,
                ra_dec,
                antenna_response,
                processing_function_threads,
                kernels=kernels,
            )
        ms_xdt["VISIBILITY_MODEL"] = xr.DataArray(visibility, dims=_VISIBILITY_DIMS)
        modify_data_groups_xds(
            ms_xdt,
            data_group_out_name="model",
            data_group_out=data_group_out,
            description="Predicted the sky model through the beams of the antennas.",
        )
    return model, T_transform_pol, time.time() - start
