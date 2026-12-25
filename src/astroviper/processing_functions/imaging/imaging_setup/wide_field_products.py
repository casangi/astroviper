"""What the setup makes once from the beams, the pointings and the parallactic angles of the antennas."""

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.imaging.config_check.wide_field import (
    observation_geometries,
    resolve_imaging_beam_params,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    cut_primary_beam,
    effective_primary_beam,
    make_normalization,
    make_weight_sums,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    add_primary_beam,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
)


def make_wide_field_products(
    ps_xdt,
    img_xds,
    beam_models,
    beam_params,
    ms_data_group_in_name,
    image_data_group_name="residual",
    processing_function_threads=1,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Make what the residual updates need to know of the antennas and of the weights.

    It is made once, after the imaging weights: it does not depend on the sky model.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the imaging weights, and with the
        sub-datasets ``antenna_xds`` and ``observation_geometry_xds`` (from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`).
    img_xds : xarray.Dataset
        Image with one time. Changed in place: the data group gets ``PRIMARY_BEAM``, the
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.effective_primary_beam`
        up to the ends of the beams
        (:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.cut_primary_beam`),
        which is the same in all polarization planes.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    image_data_group_name : str, optional
        Data group of the residual image.
    processing_function_threads : int, optional
    gridder : str, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    dict
        ``antenna_responses``, ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`,
        and ``normalization_xds`` from
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        If the data have more than one phase centre, or one that is not the centre of the
        image, and in the other cases of
        :func:`~astroviper.processing_functions.imaging.config_check.wide_field.observation_geometries`;
        for an unknown key or value of ``beam_params``; and as for the functions named
        above.
    """
    params = resolve_imaging_beam_params(beam_params)
    geometry = observation_geometries(ps_xdt, img_xds)
    antenna_responses = {
        ms_name: _antenna_response(ms_xdt, geometry[ms_name], beam_models, params)
        for ms_name, ms_xdt in ps_xdt.items()
    }
    normalization_xds = make_normalization(
        make_weight_sums(
            ps_xdt,
            img_xds,
            antenna_responses,
            ms_data_group_in_name,
            processing_function_threads,
            kernels=kernels,
        ),
        GRIDDERS[gridder].n_power,
    )
    primary_beam = effective_primary_beam(normalization_xds, img_xds)
    cut_primary_beam(
        primary_beam,
        ps_xdt,
        img_xds,
        antenna_responses,
        ms_data_group_in_name,
        processing_function_threads,
    )
    add_primary_beam(
        img_xds,
        primary_beam,
        {"method": "weight_matrix"},
        image_data_group_name,
        image_data_group_name,
    )
    return {
        "antenna_responses": antenna_responses,
        "normalization_xds": normalization_xds,
    }


def _antenna_response(ms_xdt, geometry, beam_models, beam_params):
    """The antenna response of a Measurement Set, from its ``observation_geometry_xds``."""
    return make_antenna_response(
        ms_xdt.polarization.values,
        geometry.PHASE_CENTER_RA_DEC.values,
        geometry.POINTING_RA_DEC.values,
        geometry.ZENITH_DIRECTION.values,
        geometry.BEAM_MODEL_MAP.values,
        pack_beam_models(
            beam_models,
            ms_xdt.frequency.values,
            beam_params["frequency_interpolation"],
            beam_params["beyond_valid_radius"],
        ),
        beam_params["mueller_selection"],
        geometry.ANTENNA_RECEPTOR_ANGLE.values,
    )
