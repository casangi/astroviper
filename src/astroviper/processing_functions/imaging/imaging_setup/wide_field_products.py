"""What the setup makes once from the beams, the pointings and the parallactic angles of the antennas."""

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.gridding import check_gridder
from astroviper.processing_functions.imaging.config_check.wide_field import (
    observation_geometries,
    resolve_imaging_beam_params,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    make_aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
    mean_round_beam,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_geometry,
    is_on_tangent_plane,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    cut_primary_beam,
    effective_primary_beam,
    make_normalization,
    make_weight_sums,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    add_primary_beam,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.weight_statistics import valid_sample_mask
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    antenna_response_without_ends,
    make_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    measurement_effects,
)
from astroviper.utils.data_group_tools import create_data_groups_in_and_out
from astroviper.utils.data_tree import release_data_tree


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
    gridding_kernel_params=None,
    fft_padding=None,
    kernels: str | dict | None = None,
    margin=0.0,
):
    """Make what the residual updates need to know of the antennas and of the weights.

    It is made once, after the imaging weights: it does not depend on the sky model.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the imaging weights, and with the
        sub-datasets ``antenna_xds`` and ``observation_geometry_xds`` (from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,
        with the effects of
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`).
        Changed in place for a gridder with a beam: each gets the sub-dataset
        ``tangent_plane_geometry_xds``, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.
    img_xds : xarray.Dataset
        Image with one time. Changed in place: the data group gets ``PRIMARY_BEAM``, the
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.effective_primary_beam`,
        cut where the beams of the antennas have ended
        (:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.cut_primary_beam`).
        It is the same in all polarization planes.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged. The data can have more than one
        phase centre if it is one of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_data_group`.
    image_data_group_name : str, optional
        Data group of the residual image.
    processing_function_threads : int, optional
    gridder : str, optional
        The gridder that makes the residual images. The weight matrix has the beam that
        it applies (``applies_beam`` of the
        :class:`~astroviper.processing_functions.imaging.gridders.gridder_base.Gridder`).
    gridding_kernel_params : dict, optional
        The recipe of a gridder with a beam: its own keys, ``mueller_selection`` and
        ``n_w_layers``, are for its table, and the others for its ``make_gcf_xds``. Not
        used for another gridder.
    fft_padding : float, optional
        For ``make_gcf_xds`` of a gridder with a beam.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    margin : float, rad, optional
        The normalization is also made for places up to this far beyond the image. That of
        the image stays the same.

    Returns
    -------
    dict
        ``antenna_responses``, ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`,
        and ``normalization_xds`` from
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`.
        With a ``margin`` also ``normalization_with_margin_xds``, the same for the larger
        raster. For a gridder with a beam also ``gcf_xds`` from
        :func:`make_gridder_tables`.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``, or not the data group with
        its imaging weights.
    ValueError
        If the data have more than one phase centre, or one that is not the centre of the
        image, without a data group for this, and in the other cases of
        :func:`~astroviper.processing_functions.imaging.config_check.wide_field.observation_geometries`;
        for an unknown ``gridder``, or an unknown key or value of ``beam_params``; and as
        for the functions named above. Then nothing is changed.
    """
    gridder_class = check_gridder(gridder)
    for ms_name, ms_xdt in ps_xdt.items():
        _check_data_group(ms_name, ms_xdt, ms_data_group_in_name)
    antenna_responses = make_antenna_responses(
        ps_xdt, img_xds, beam_models, beam_params, ms_data_group_in_name
    )
    # add_primary_beam asks the same, but after the change of the Measurement Sets.
    create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_name,
        data_group_out_name=image_data_group_name,
        data_group_out_modified={"primary_beam": "PRIMARY_BEAM"},
        overwrite=False,
    )
    beam_of_gridder, tangent_plane, products = {}, {}, {}
    if gridder_class.applies_beam:
        products["gcf_xds"], beam_of_gridder, tangent_plane = make_gridder_tables(
            ps_xdt,
            img_xds,
            antenna_responses,
            beam_models,
            beam_params,
            ms_data_group_in_name,
            gridder,
            processing_function_threads,
            gridding_kernel_params=gridding_kernel_params,
            fft_padding=fft_padding,
        )
    weight_sums_xds = make_weight_sums(
        ps_xdt,
        img_xds,
        antenna_responses,
        ms_data_group_in_name,
        processing_function_threads,
        **beam_of_gridder,
        kernels=kernels,
        margin=margin,
    )
    of_gridder = {
        "n_power": gridder_class.n_power,
        "applies_beam": gridder_class.applies_beam,
    }
    normalization_xds = make_normalization(weight_sums_xds, **of_gridder)
    primary_beam = effective_primary_beam(normalization_xds, img_xds)
    if margin > 0:
        products["normalization_with_margin_xds"] = make_normalization(
            weight_sums_xds, with_margin=True, **of_gridder
        )
    cut_primary_beam(
        primary_beam,
        ps_xdt,
        img_xds,
        antenna_responses,
        ms_data_group_in_name,
        processing_function_threads,
        **beam_of_gridder,
    )
    # The data get their geometry when nothing can go wrong any more.
    for ms_name, geometry_xds in tangent_plane.items():
        ps_xdt[ms_name]["tangent_plane_geometry_xds"] = geometry_xds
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
        **products,
    }


def make_gridder_tables(
    ps_xdt,
    img_xds,
    antenna_responses,
    beam_models,
    beam_params,
    ms_data_group_in_name,
    gridder,
    processing_function_threads=1,
    *,
    gridding_kernel_params=None,
    fft_padding=None,
    lowest_frequency=None,
):
    """Make what a gridder with the beams of the antennas reads beside the data.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` as for :func:`make_wide_field_products`. Not
        changed. The tables fit all of their data.
    img_xds : xarray.Dataset
        The image. Its coordinates and its reference direction are read.
    antenna_responses : dict
        From :func:`make_antenna_responses`.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    ms_data_group_in_name : str
        Data group with the imaging weights.
    gridder : str
        One that applies a beam.
    processing_function_threads : int, optional
    gridding_kernel_params : dict, optional
        Its own keys, ``mueller_selection`` and ``n_w_layers``, are for the table of the
        gridder, and the others for its ``make_gcf_xds``.
    fft_padding : float, optional
        For ``make_gcf_xds``.
    lowest_frequency : float, optional, Hz
        For an image with Taylor terms its lowest frequency, also if ``img_xds`` has other
        channels: the round beams of all channels end at the same distance
        (:func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`).

    Returns
    -------
    gcf_xds : xarray.Dataset
        The dataset of ``make_gcf_xds`` of the gridder, if it makes one, with the beam
        ``ROUND_BEAM`` ``(frequency, radius)``, float64, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.mean_round_beam`,
        for the channels of the image and the coordinate ``radius`` in rad. It is the mean
        over the antennas, each with the sum of its imaging weights in ``ps_xdt``: parts of
        the data do not have the same beam. A gridder gives the data beams without the ends
        of the beam models, as the weight matrix has them. If it has ``"a_term"`` in its
        ``gcf_terms``, ``gcf_xds`` has the variables and attributes of
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`,
        too: the table of this round beam, or of the Jones matrices that
        ``mueller_selection`` selects.
    beam_of_gridder : dict
        This beam as an argument of
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`
        and
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.cut_primary_beam`,
        ``round_beam`` or ``gridding_mueller_selection``.
    tangent_plane : dict
        ``{name: xarray.DataTree}``, the sub-dataset ``tangent_plane_geometry_xds`` of each
        Measurement Set, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.

    Raises
    ------
    ValueError
        If the correlations of a sample have different imaging weights, and as for the
        functions named above.
    """
    gridder_class = check_gridder(gridder)
    _check_correlation_weights(ps_xdt, ms_data_group_in_name, gridder)
    kernel_params = (
        gridder_class.resolve_gridding_kernel_params(gridding_kernel_params) or {}
    )
    gcf_xds = _add_round_beam(
        gridder_class.make_gcf_xds(gridding_kernel_params, fft_padding),
        ps_xdt,
        img_xds,
        beam_models,
        beam_params,
        ms_data_group_in_name,
        processing_function_threads,
        lowest_frequency,
    )
    mueller_selection = kernel_params.get("mueller_selection")
    if mueller_selection is None:
        round_beam = (gcf_xds.radius.values, gcf_xds.ROUND_BEAM.values)
        beam_of_gridder = {"round_beam": round_beam}
    else:
        beam_of_gridder = {"gridding_mueller_selection": mueller_selection}
    copies = {ms_name: ms_xdt.copy() for ms_name, ms_xdt in ps_xdt.items()}
    add_tangent_plane_geometry(
        copies, img_xds, antenna_responses, ms_data_group_in_name
    )
    if "a_term" in gridder_class.gcf_terms:
        aw_term_xds = make_aw_term(
            copies,
            img_xds,
            {
                ms_name: antenna_response_without_ends(response)
                for ms_name, response in antenna_responses.items()
            },
            ms_data_group_in_name,
            round_beam=beam_of_gridder.get("round_beam"),
            mueller_selection=mueller_selection,
            n_w_layers=kernel_params.get("n_w_layers"),
            w_term="w_term" in gridder_class.gcf_terms,
            processing_function_threads=processing_function_threads,
        )
        gcf_xds = gcf_xds.assign(aw_term_xds.data_vars)
        gcf_xds.attrs.update(aw_term_xds.attrs)
    tangent_plane = {
        ms_name: ms_xdt["tangent_plane_geometry_xds"]
        for ms_name, ms_xdt in copies.items()
    }
    for ms_xdt in copies.values():
        release_data_tree(ms_xdt)
    return gcf_xds, beam_of_gridder, tangent_plane


def make_antenna_responses(
    ps_xdt, img_xds, beam_models, beam_params, ms_data_group_in_name
):
    """The beams, pointings and angles of the antennas of each Measurement Set.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` as for :func:`make_wide_field_products`.
    img_xds : xarray.Dataset
        The image. Its coordinates and its reference direction are read.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged, as for
        :func:`make_wide_field_products`. It does not need its imaging weights.

    Returns
    -------
    dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`,
        with the beams at the channels that ``ps_xdt`` has.

    Raises
    ------
    KeyError, ValueError
        As for :func:`make_wide_field_products`.
    """
    params = resolve_imaging_beam_params(beam_params)
    geometry = observation_geometries(
        ps_xdt,
        img_xds,
        one_phase_center=not is_on_tangent_plane(ps_xdt, ms_data_group_in_name),
    )
    return {
        ms_name: _antenna_response(ms_xdt, geometry[ms_name], beam_models, params)
        for ms_name, ms_xdt in ps_xdt.items()
    }


def _check_data_group(ms_name, ms_xdt, ms_data_group_in_name):
    """Refuse a Measurement Set without the imaging weights of the data group."""
    data_groups = ms_xdt.attrs["data_groups"]
    if ms_data_group_in_name not in data_groups:
        raise KeyError(
            f"The Measurement Set {ms_name!r} has no data group {ms_data_group_in_name!r}; "
            f"it has {list(data_groups)}."
        )
    data_group = data_groups[ms_data_group_in_name]
    roles = ("correlated_data", "uvw", "flag", "weight", "weight_imaging")
    missing = [role for role in roles if role not in data_group]
    if missing:
        raise KeyError(
            f"The data group {ms_data_group_in_name!r} of the Measurement Set {ms_name!r} "
            f"has no role {missing}; it has {list(data_group)}. calculate_imaging_weights "
            "makes weight_imaging."
        )


def _check_correlation_weights(ps_xdt, ms_data_group_in_name, gridder):
    """Refuse correlations of a sample with different imaging weights.

    A gridder with a beam turns the data into other axes, where each correlation is a sum
    of all of them. So it needs one weight, and all of them or none. An autocorrelation is
    not imaged.
    """
    for ms_name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        is_imaged = np.not_equal(*baseline_antennas(ms_xdt))[:, None]
        weight, weight_imaging, flag = (
            ms_xdt[data_group[role]]
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
            for role in ("weight", "weight_imaging", "flag")
        )
        for time, of_time in enumerate(zip(weight, weight_imaging, flag, strict=True)):
            used = np.where(valid_sample_mask(*of_time), of_time[1], 0.0)
            different = np.any(used != used[..., :1], axis=-1) & is_imaged
            if different.any():
                baseline, channel = np.argwhere(different)[0]
                raise ValueError(
                    f"gridder={gridder!r} applies a beam and needs one imaging weight for "
                    f"all correlations of a sample, got {used[baseline, channel]} (0: not "
                    f"used) in {data_group['weight_imaging']} of the Measurement Set "
                    f"{ms_name!r} at time {time}, baseline {baseline}, channel {channel}. "
                    "calculate_imaging_weights makes such weights."
                )


def _add_round_beam(
    gcf_xds,
    ps_xdt,
    img_xds,
    beam_models,
    beam_params,
    ms_data_group_in_name,
    processing_function_threads,
    lowest_frequency,
):
    """A new dataset with the tables of ``gcf_xds``, if it is not None, and ``ROUND_BEAM``
    at the frequencies of the image: one beam for the antennas of all Measurement Sets."""
    frequency = img_xds.frequency.values
    radius, power_beam = mean_round_beam(
        ps_xdt,
        beam_models,
        beam_params,
        frequency,
        ms_data_group_in_name,
        {name: get_frequency_map(img_xds, ms_xdt) for name, ms_xdt in ps_xdt.items()},
        processing_function_threads,
        lowest_frequency,
    )
    gcf_xds = xr.Dataset() if gcf_xds is None else gcf_xds
    return gcf_xds.assign_coords(
        frequency=frequency, radius=("radius", radius, {"units": "rad"})
    ).assign(ROUND_BEAM=(("frequency", "radius"), power_beam))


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
        measurement_effects(geometry),
    )
