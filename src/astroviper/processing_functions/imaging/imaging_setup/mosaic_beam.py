"""What the round beam of a gridder does in a mosaic: how far a pointing reaches, and how
fast the side lobes of a source end."""

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import (
    pack_beam_models,
    packed_model_at_channels,
)
from astroviper.processing_functions.antenna_beams.round_beam import (
    make_round_beam,
    round_beam_overlap,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_elevations,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    resolve_imaging_beam_params,
)
from astroviper.processing_functions.imaging.utils.shared_planes import (
    one_of_shared_planes,
)
from astroviper.processing_functions.imaging.weight_statistics import (
    BLOCK_SAMPLES,
    valid_sample_mask,
)

# The overlap is calculated for this number of pixels at once: 8 MB for each array.
_BLOCK_PIXELS = 1 << 20


def round_beam_radius(
    ps_xdt, beam_models, beam_params, frequency, processing_function_threads=1
):
    """Distance from a pointing at which the beam of the gridder has its first minimum.

    A pointing that is farther from the image is left out
    (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).
    The beam is wider at low frequencies.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds`` and
        ``observation_geometry_xds``
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`).
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
        As for the imager.
    frequency : float or numpy.ndarray, Hz
    processing_function_threads : int, optional
        Threads that sample the beam models. The result does not depend on it.

    Returns
    -------
    float or numpy.ndarray, rad, with the shape of ``frequency``
        Of the beam from :func:`mean_round_beam`, in which all integrations of the antennas
        with a baseline count alike. That at one frequency does not depend on the others.
    """
    frequencies = np.atleast_1d(frequency)
    antennas = _antennas_of_the_beam(ps_xdt, frequencies.size)
    packed_models = _pack(beam_models, frequencies, beam_params)
    radius = np.empty(frequencies.size)
    for channel in range(frequencies.size):
        # One by one: the steps of the radius follow from all frequencies of a call.
        of_beam, _ = make_round_beam(
            [packed_model_at_channels(model, [channel]) for model in packed_models],
            antennas["beam_model_map"],
            frequencies[[channel]],
            antennas["elevation"],
            processing_function_threads,
            antenna_weight=antennas["antenna_weight"][[channel]],
        )
        radius[channel] = of_beam[-1]
    return radius.reshape(np.shape(frequency))[()]


def default_psf_region_size(
    ps_xdt, beam_models, beam_params, frequency, processing_function_threads=1
):
    """Size of the regions of a mosaic that get a PSF of their own, if none is given:
    :func:`region_size_of_beam` for the beam of the gridder.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
        As for :func:`round_beam_radius`.
    frequency : float, Hz
        The highest frequency of the image, where the beam is narrow. For a cube that is
        imaged in parts it is that of the whole cube, so that all parts have the same
        regions.
    processing_function_threads : int, optional
        As for :func:`round_beam_radius`.

    Returns
    -------
    float, rad
    """
    radius, power_beam = mean_round_beam(
        ps_xdt,
        beam_models,
        beam_params,
        frequency,
        processing_function_threads=processing_function_threads,
    )
    return region_size_of_beam(radius, power_beam[0])


def region_size_of_beam(radius, power_beam):
    """Half the width (FWHM, rad) of a round beam ``power_beam`` ``[n_radius]``.

    The PSF of a mosaic changes with the place because other pointings see a source there. So
    the scale of its changes is this width.
    """
    return 0.5 * float(round_beam_width(radius, power_beam))


def round_beam_width(radius, power_beam):
    """Full width at half maximum (rad) of a round beam ``power_beam`` ``[n_radius]``."""
    return 2.0 * np.interp(-0.5, -power_beam, radius)


def mean_round_beam(
    ps_xdt,
    beam_models,
    beam_params,
    frequency,
    ms_data_group_name=None,
    image_channel=None,
    processing_function_threads=1,
    lowest_frequency=None,
):
    """The beam of the gridder: one for the antennas of all Measurement Sets.

    It is the mean over the antennas, at their mean elevation. The division of the data into
    Measurement Sets does not change it.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
        As for :func:`round_beam_radius`. The beam is only a weight, so it goes on beyond
        the end of a beam model.
    frequency : float or numpy.ndarray, [n_channel], Hz
    ms_data_group_name : str, optional
        Data group with the imaging weights. The part of an antenna in the mean of a channel
        is then the sum of the weights of its baselines there. ``None`` (default): each
        integration of an antenna with a baseline counts alike, and no data are read.
    image_channel : dict of numpy.ndarray, optional
        With a data group: for each Measurement Set and each of its channels the number of
        the channel in ``frequency`` that it belongs to.
    processing_function_threads : int, optional
    lowest_frequency : float, optional, Hz
        For ``make_round_beam``.

    Returns
    -------
    radius : numpy.ndarray, [n_radius], rad
    power_beam : numpy.ndarray, [n_channel, n_radius]
        From
        :func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`.
        A channel without data has the mean of the other channels.

    Raises
    ------
    ValueError
        If a beam model depends on the elevation, and no antenna with data has a direction.
    """
    frequency = np.atleast_1d(frequency)
    antennas = _antennas_of_the_beam(
        ps_xdt, frequency.size, ms_data_group_name, image_channel
    )
    models = _pack(beam_models, frequency, beam_params)
    if antennas["elevation"] is None and any(
        np.size(model.get("elevation", 0.0)) > 1 for model in models
    ):
        raise ValueError(
            "The beams depend on the elevation, and no antenna with data has a direction in "
            f"the pointing tables of the Measurement Sets {list(ps_xdt)}. "
            "pointing='phase_center' lets every antenna point at the phase centre."
        )
    return make_round_beam(
        models,
        antennas["beam_model_map"],
        frequency,
        antennas["elevation"],
        processing_function_threads,
        antenna_weight=antennas["antenna_weight"],
        lowest_frequency=lowest_frequency,
    )


def _pack(beam_models, frequency, beam_params):
    """The beam models at the frequencies ``[n_channel]`` (Hz) of the channels."""
    beam_params = resolve_imaging_beam_params(beam_params)
    return pack_beam_models(
        beam_models,
        frequency,
        beam_params["frequency_interpolation"],
        beam_params["beyond_valid_radius"],
    )


def _antennas_of_the_beam(
    ps_xdt, n_channel, ms_data_group_name=None, image_channel=None
):
    """What :func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`
    needs of the antennas of all Measurement Sets for the beam of :func:`mean_round_beam`:
    their ``beam_model_map`` ``[n_antenna]``, their ``antenna_weight``
    ``[n_channel, n_antenna]``, and their mean ``elevation`` (rad) or ``None``."""
    beam_model_map, antenna_weight, elevation, elevation_weight = [], [], [], []
    for ms_name, ms_xdt in ps_xdt.items():
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        beam_model_map.append(geometry_xds.BEAM_MODEL_MAP.values)
        elevation.append(
            calculate_elevations(
                geometry_xds.ZENITH_DIRECTION.values,
                geometry_xds.POINTING_RA_DEC.values,
            )
        )
        if ms_data_group_name is None:
            of_time = np.zeros(elevation[-1].shape)
            of_time[:, np.unique(baseline_antennas(ms_xdt))] = 1.0
            of_channel = np.tile(of_time.sum(axis=0), (n_channel, 1))
        else:
            of_channel, of_time = _sum_antenna_weights(
                ms_xdt, ms_data_group_name, image_channel[ms_name], n_channel
            )
        antenna_weight.append(of_channel)
        elevation_weight.append(of_time)
    antenna_weight = np.concatenate(antenna_weight, axis=1)
    if ms_data_group_name is not None and not antenna_weight.any():
        # Without any data: the image is empty with each beam.
        return _antennas_of_the_beam(ps_xdt, n_channel)
    has_no_data = ~antenna_weight.any(axis=1)
    antenna_weight[has_no_data] = antenna_weight.sum(axis=0)
    elevation = np.concatenate([of_ms.ravel() for of_ms in elevation])
    elevation_weight = np.concatenate([of_ms.ravel() for of_ms in elevation_weight])
    # An antenna without data can have no direction.
    is_used = np.isfinite(elevation) & (elevation_weight > 0)
    return {
        "beam_model_map": np.concatenate(beam_model_map),
        "antenna_weight": antenna_weight,
        "elevation": np.average(elevation[is_used], weights=elevation_weight[is_used])
        if is_used.any()
        else None,
    }


def _sum_antenna_weights(ms_xdt, ms_data_group_name, image_channel, n_channel):
    """Sums of the imaging weights of the baselines of each antenna, without its
    autocorrelation: in each channel of the image, ``[n_channel, n_antenna]``, and at each
    time, ``[n_time, n_antenna]``."""
    data_group = ms_xdt.attrs["data_groups"][ms_data_group_name]
    antennas = np.array(baseline_antennas(ms_xdt))
    cross = antennas[0] != antennas[1]
    n_time, n_antenna = (
        ms_xdt["observation_geometry_xds"].sizes[dim]
        for dim in ("time", "antenna_name")
    )
    of_channel, of_time = (
        np.zeros((n_channel, n_antenna)),
        np.zeros((n_time, n_antenna)),
    )
    n_sample = ms_xdt[data_group["flag"]].size
    n_block = max(1, BLOCK_SAMPLES * n_time // max(1, n_sample))
    for start in range(0, n_time, n_block):
        times = np.arange(start, min(start + n_block, n_time))
        weight, weight_imaging, flag = (
            ms_xdt[data_group[role]]
            .isel(time=slice(start, start + n_block))
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
            for role in ("weight", "weight_imaging", "flag")
        )
        valid = valid_sample_mask(weight, weight_imaging, flag)
        # [time, baseline, channel of the data]
        used = np.where(valid, weight_imaging, 0.0).sum(axis=-1, dtype=np.float64)
        used = used[:, cross]
        for antenna in antennas[:, cross]:
            np.add.at(of_time, (times[:, None], antenna), used.sum(axis=2))
            np.add.at(of_channel, (image_channel[:, None], antenna), used.sum(axis=0).T)
    return of_channel, of_time


def apply_beam_overlap(img_xds, gcf_xds, image_data_group_name="residual"):
    """Multiply the PSF of the weights by the overlap of the beams of two pointings.

    A pointing ``p`` sees a source at ``s`` through its beam ``B``, and the gridder
    multiplies its image by the same beam. So it adds to the side lobe at ``x`` with the
    factor ``B(s - p) B(x - p)``. The sum over many pointings with equal distances is the
    overlap of two beams with the distance of ``x`` from ``s``
    (:func:`~astroviper.processing_functions.antenna_beams.round_beam.round_beam_overlap`):
    the side lobes of a source end two radii of the beam away from it. This is the PSF of
    the whole mosaic. At its edge, and with uneven pointings, that of a source differs.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with ``l = m = 0`` at the peak of the PSF. Changed in place: the
        ``point_spread_function`` of the data group gets new values, of the same type. If
        its polarizations share one plane, they still do.
    gcf_xds : xarray.Dataset
        ``ROUND_BEAM`` ``(frequency, radius)`` of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`,
        for the channels of the image.
    image_data_group_name : str, optional
    """
    name = img_xds.attrs["data_groups"][image_data_group_name]["point_spread_function"]
    psf = img_xds[name].transpose("time", "frequency", "polarization", "l", "m")
    of_weights = one_of_shared_planes(psf.values)
    of_mosaic = np.empty(of_weights.shape, of_weights.dtype)
    l, m = img_xds.l.values, img_xds.m.values
    n_rows = max(1, _BLOCK_PIXELS // m.size)
    for i_channel, power_beam in enumerate(gcf_xds.ROUND_BEAM.values):
        for start in range(0, l.size, n_rows):
            rows = slice(start, start + n_rows)
            overlap = round_beam_overlap(
                gcf_xds.radius.values, power_beam, np.hypot(l[rows, None], m)
            )
            block = (slice(None), i_channel, slice(None), rows)
            of_mosaic[block] = of_weights[block] * overlap
    img_xds[name] = psf.copy(data=np.broadcast_to(of_mosaic, psf.shape))
