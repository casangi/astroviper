"""Known sources, taken out of the observed visibilities before the imaging."""

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    observation_geometries,
    resolve_imaging_beam_params,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.simulation.calculate_visibilities import (
    calculate_visibilities,
)
from astroviper.processing_functions.simulation.sky_components import (
    normalize_sky_components,
    polarization_basis_of,
    slice_sky_components,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    measurement_effects,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)

# Samples of a block of integrations. The model takes about 32 B for each of them.
BLOCK_SAMPLES = 2**22


def subtract_sky_components(
    ps_xdt,
    img_xds,
    sky_components,
    beam_models,
    beam_params,
    ms_data_group_in_name,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Subtract the visibilities of known sources from the data.

    They are those of the simulator
    (:func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`):
    exact, with the ``w`` term and through the Jones matrices of the two antennas, each
    with its own pointing and parallactic angle, as the imager predicts its sky model, and
    with the same effects of measured data.

    The images that are made of the data do not hold these sources. This is for sources
    that the sky model cannot have, above all strong ones outside of the image: their
    sidelobes cover the image, and no component can take them away.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the sub-datasets ``antenna_xds`` and
        ``observation_geometry_xds`` (from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,
        with the effects of
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`).
        Changed in place: the visibilities of the data group, which are read into memory
        if they are lazy.
    img_xds : xarray.Dataset
        The image that is made of the data. Its channels and the frame of its reference
        direction are read.
    sky_components : list of dict
        Components of any kind of
        :mod:`~astroviper.processing_functions.simulation.sky_components`. ``flux`` is the
        true flux density in Jy, not that behind the primary beam, in the four
        correlations or as a scalar; ``stokes`` can take its place. If it has an axis of
        the frequency, this has the channels of ``img_xds``, and each channel of the data
        takes the flux of the image channel to which it belongs. The flux and ``ra_dec``
        (rad, in the frame of ``img_xds``, or a ``SkyCoord``) are the same at all times.
        The beam of an extended component is that at its centre.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
        As for
        :func:`~astroviper.processing_functions.imaging.image_cube_single_field.image_cube_single_field`.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    processing_function_threads : int, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        For an image without a reference direction or with one in another frame than the
        data, for a component that is not valid or whose axes do not fit, and for a channel
        of the data that belongs to no image channel. The data are then unchanged.
    """
    # The pointings of a mosaic have their own phase centres.
    geometry = observation_geometries(ps_xdt, img_xds, one_phase_center=False)
    _, frame = image_reference_direction(img_xds)
    beam_params = resolve_imaging_beam_params(beam_params)
    components = normalize_sky_components(
        sky_components,
        1,
        img_xds.sizes["frequency"],
        frame,
        # The data of one image have the same correlations.
        polarization_basis_of(next(iter(ps_xdt.values())).polarization.values),
    )
    components_of = {
        ms_name: slice_sky_components(
            components, slice(None), get_frequency_map(img_xds, ms_xdt)
        )
        for ms_name, ms_xdt in ps_xdt.items()
    }
    for ms_name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        frequency = ms_xdt.frequency.values
        packed_beam_models = pack_beam_models(
            beam_models,
            frequency,
            beam_params["frequency_interpolation"],
            beam_params["beyond_valid_radius"],
        )
        antenna1, antenna2 = baseline_antennas(ms_xdt)
        uvw_name = data_group.get("uvw_phase_center", data_group["uvw"])
        uvw = ms_xdt[uvw_name].transpose("time", "baseline_id", ...).values
        # The values of a lazy array are a copy, and a change of them would be lost.
        visibility = (
            ms_xdt[data_group["correlated_data"]]
            .load()
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
        )
        n_time = max(1, BLOCK_SAMPLES // max(1, visibility[0].size))
        for start in range(0, len(visibility), n_time):
            block = slice(start, start + n_time)
            geometry_xds = geometry[ms_name].isel(time=block)
            visibility[block] -= calculate_visibilities(
                # A missing row has no uvw (NaN) and is not imaged.
                np.where(np.isfinite(uvw[block]), uvw[block], 0.0),
                antenna1,
                antenna2,
                frequency,
                ms_xdt.polarization.values,
                None,
                None,
                geometry_xds.PHASE_CENTER_RA_DEC.values,
                geometry_xds.POINTING_RA_DEC.values,
                geometry_xds.BEAM_MODEL_MAP.values,
                packed_beam_models,
                geometry_xds.ZENITH_DIRECTION.values,
                beam_params["mueller_selection"],
                geometry_xds.ANTENNA_RECEPTOR_ANGLE.values,
                processing_function_threads,
                sky_components=components_of[ms_name],
                measurement_effects=measurement_effects(geometry_xds),
                kernels=kernels,
            )
