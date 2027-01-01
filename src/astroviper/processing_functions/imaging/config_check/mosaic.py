"""Checks of an image of several pointings."""

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
    inverse_sin_project,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.common import (
    imaging_weighting_scope,
    require_mapping,
)
from astroviper.processing_functions.imaging.config_check.gridding import check_gridder
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)


def check_mosaic_params(config):
    """Check what a mosaic needs, and what it does not have yet.

    Parameters
    ----------
    config : mapping
        The parameters of an application, a node task or a processing function for a
        mosaic. Only supplied keys are checked.

    Raises
    ------
    ValueError
        Without ``beam_models``, for a gridder that does not apply a beam, and with a
        ``field_name``.
    NotImplementedError
        For ``weighting_scope="global"`` with uniform or Briggs weights.
    """
    if "beam_models" in config and config["beam_models"] is None:
        raise ValueError(
            "beam_models must be given for a mosaic, got None: the beams of the "
            "antennas put its pointings together."
        )
    if "gridder" in config and not check_gridder(config["gridder"]).applies_beam:
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )

        names = tuple(name for name, item in GRIDDERS.items() if item.applies_beam)
        raise ValueError(
            "A mosaic needs a gridder that applies the beam of each pointing, one of "
            f"{names}, got gridder={config['gridder']!r}."
        )
    if config.get("field_name") is not None:
        raise ValueError(
            f"field_name must be None for a mosaic, got {config['field_name']!r}: all "
            "fields of the data go into one image. To image some of them, write a "
            "processing set that has only these first (ps_xdt.xr_ps.query(field_name=...) "
            "selects the Measurement Sets that have a field)."
        )
    weights = require_mapping(
        "imaging_weights_params", config.get("imaging_weights_params", {})
    )
    if imaging_weighting_scope(weights) == "global":
        raise NotImplementedError(
            "imaging_weights_params['weighting_scope'] = 'global' is not implemented for a "
            "mosaic: with 'local' each channel of the image has a density of its weights, "
            "of all its data."
        )


def warn_of_deep_model_updates(cycle_control_params):
    """Warn once if a model update of a mosaic without regions can go below the largest side
    lobe of its PSF.

    The sources of a mosaic have other PSFs than the one of the model update. What an update
    cleans below this difference is false, and stays in the sky model.

    Parameters
    ----------
    cycle_control_params : mapping
        Only supplied keys are checked.
    """
    factor = cycle_control_params.get("psf_sidelobe_factor", 1.0)
    if factor < 1 and cycle_control_params.get("min_psf_fraction", 0.0) < 0.5:
        import toolviper.utils.logger as logger

        logger.warning(
            f"With psf_sidelobe_factor = {factor} a model update goes below the largest "
            "side lobe of the point spread function. In a mosaic this can leave wrong "
            "fluxes although the residual becomes small, because each source has its own "
            "point spread function. Take at least 1.5, or the defaults of "
            "min_psf_fraction (0.5) or psf_region_size (cycle_control_params)."
        )


def psf_region_size(
    ps_xdt,
    img_xds,
    beam_models,
    beam_params,
    cycle_control_params,
    processing_function_threads=1,
):
    """The size of the regions of a mosaic that get a PSF of their own.

    The default follows from the highest frequency of the image
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.default_psf_region_size`).
    An image that is made in parts needs one size for all of them, from before the first
    part.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the sub-datasets ``antenna_xds`` and
        ``observation_geometry_xds``.
    img_xds : xarray.Dataset
        Its frequencies are read.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    cycle_control_params : mapping
        With the key ``psf_region_size``, or without it for the default.
    processing_function_threads : int, optional
        Threads that sample the beam models. The result does not depend on it.

    Returns
    -------
    float or None
        In rad. ``None`` for one PSF for the whole image, and if no model update follows.
    """
    from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
        default_psf_region_size,
    )

    if (
        cycle_control_params.get("max_iter", 0) <= 0
        or cycle_control_params.get("max_cycles") == 0
    ):
        return None
    if "psf_region_size" in cycle_control_params:
        size = cycle_control_params["psf_region_size"]
        return None if size is None else float(size)
    return default_psf_region_size(
        ps_xdt,
        beam_models,
        beam_params,
        img_xds.frequency.values.max(),
        processing_function_threads,
    )


def find_times_that_reach_image(
    ps_xdt,
    img_xds,
    beam_models,
    beam_params,
    processing_function_threads=1,
    beam_radius=None,
):
    """Find the integrations of a mosaic that each channel of the image uses.

    A beam of the integration reaches the image if an antenna with a baseline points at the
    image, or closer to it than the first minimum of the round beam of the gridder at the
    frequency of the channel. There this beam ends, but for an image with Taylor terms
    (``lowest_frequency`` of
    :func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`). The
    other integrations get no weight in this channel.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the channels that the image uses, and with
        the sub-datasets ``antenna_xds`` and ``observation_geometry_xds``, in the frame of
        the image. The beam is that at the mean elevation of all their integrations. If
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.drop_times_outside_image`
        has taken some of them out, the answer is the one that it was given.
    img_xds : xarray.Dataset
        Image with a reference direction, the tangent point.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    processing_function_threads : int, optional
        Threads that sample the beam models. The result does not depend on it.
    beam_radius : numpy.ndarray, [n_frequency], rad, optional
        For a part of the data: the first minimum of the round beam in each channel of the
        image, from the answer for all data. So the parts get the answer that these
        integrations have there, and no error if none of their beams reaches the image.
        ``None`` (default): it is calculated.

    Returns
    -------
    dict of xarray.DataArray, [time, image_frequency] bool
        For each Measurement Set. ``image_frequency`` (Hz) are the channels of the image. The
        coordinate ``beam_radius`` (rad) is the first minimum of the round beam in each of
        them, 0 for one without data. A channel without data of the Measurement Set has
        ``False`` everywhere. The attributes are the direction of the centre of the image and
        half of its width in ``l`` and ``m``, in rad.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        If no beam reaches the image in a channel that has data, or if
        ``drop_times_outside_image`` was called for another image.
    """
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        observation_geometry,
    )

    direction, frame = image_reference_direction(img_xds)
    frequency = img_xds.frequency.values
    half_width = np.array(
        [
            0.5 * axis.size * abs(axis[1] - axis[0])
            for axis in (img_xds.l.values, img_xds.m.values)
        ]
    )
    place = {
        "image_center_ra_dec": direction.tolist(),
        "image_half_width": half_width.tolist(),
    }
    geometry = {
        ms_name: observation_geometry(ms_name, ms_xdt, frame)
        for ms_name, ms_xdt in ps_xdt.items()
    }
    if all("REACHES_IMAGE" in xds for xds in geometry.values()):
        for ms_name, xds in geometry.items():
            chosen = xds.REACHES_IMAGE
            has_channels = np.isin(frequency, chosen.image_frequency).all()
            if chosen.attrs != place or not has_channels:
                raise ValueError(
                    "drop_times_outside_image was called for another image: the "
                    f"integrations of the Measurement Set {ms_name!r} are those of an "
                    f"image with {chosen.attrs}. This one has {place} (rad) or other "
                    "channels. Load the data again."
                )
        return {
            ms_name: xds.REACHES_IMAGE.sel(image_frequency=frequency)
            for ms_name, xds in geometry.items()
        }

    names = list(ps_xdt)
    distance = [
        _distance_from_image(ms_xdt, direction, half_width)
        for ms_xdt in ps_xdt.values()
    ]
    has_data = np.array(
        [channels_with_data(img_xds, ms_xdt) for ms_xdt in ps_xdt.values()]
    )
    if beam_radius is None:
        radius = _radius_with_check(
            ps_xdt,
            img_xds,
            beam_models,
            beam_params,
            processing_function_threads,
            distance,
            has_data,
        )
    else:
        radius = np.asarray(beam_radius, dtype=np.float64)
    return {
        ms_name: xr.DataArray(
            (of_times[:, None] < radius) & of_channels,
            dims=("time", "image_frequency"),
            coords={
                "image_frequency": frequency,
                "beam_radius": ("image_frequency", radius, {"units": "rad"}),
            },
            attrs=place,
        )
        for ms_name, of_times, of_channels in zip(
            names, distance, has_data, strict=True
        )
    }


def _radius_with_check(
    ps_xdt,
    img_xds,
    beam_models,
    beam_params,
    processing_function_threads,
    distance,
    has_data,
):
    """``[n_frequency]`` where the round beam ends (rad) in the channels of an image, 0 for one
    without data. Refuses an image that no beam reaches in a channel with data.

    ``distance`` has for each Measurement Set the ``[n_time]`` distances from the image, and
    ``has_data`` is ``[n_measurement_set, n_frequency]`` bool."""
    from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
        round_beam_radius,
    )

    names = list(ps_xdt)
    direction, frame = image_reference_direction(img_xds)
    frequency = img_xds.frequency.values
    radius, nearest = np.zeros(frequency.size), np.full(frequency.size, np.inf)
    # The channels with data of the same Measurement Sets have one mean elevation.
    for has_data_of_channel in np.unique(has_data, axis=1).T:
        numbers = np.flatnonzero(has_data_of_channel)
        if numbers.size:
            channels = (has_data.T == has_data_of_channel).all(axis=1)
            nearest[channels] = min(distance[i].min() for i in numbers)
            if np.isinf(nearest[channels]).all():
                continue
            radius[channels] = round_beam_radius(
                {names[i]: ps_xdt[names[i]] for i in numbers},
                beam_models,
                beam_params,
                frequency[channels],
                processing_function_threads,
            )
    outside = np.flatnonzero((nearest >= radius) & has_data.any(axis=0))
    if outside.size:
        channel = outside[np.argmax(frequency[outside])]
        if np.isinf(nearest[channel]):
            raise ValueError(
                f"No beam reaches the image at {frequency[channel] / 1e9:.4g} GHz: no "
                "antenna has a direction in the pointing table, or all point more than 90 "
                "degrees away. pointing='phase_center' lets every antenna point at the "
                "phase centre."
            )
        to_arcmin = np.degrees(60.0)
        raise ValueError(
            f"No beam reaches the image at {frequency[channel] / 1e9:.4g} GHz: it ends "
            f"{radius[channel] * to_arcmin:.3g} arcmin from its pointing, and the nearest "
            f"pointing is {nearest[channel] * to_arcmin:.3g} arcmin from the edge of the "
            f"image. image_params['phase_direction'] is {direction.tolist()} rad ({frame})."
        )
    return radius


def _distance_from_image(ms_xdt, direction, half_width):
    """``[n_time]`` distance (rad) of the nearest antenna from the image, whose centre is
    ``direction`` and whose half width is ``half_width`` (``[2]``, rad); infinite for an
    integration without an antenna that has a direction on this side of the sky."""
    antennas = np.unique(baseline_antennas(ms_xdt))
    pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC.values[:, antennas]
    offset = direction_offset(direction, pointing)
    beyond = np.maximum(np.abs(offset[..., :2]) - half_width, 0.0)
    return np.min(
        np.hypot(beyond[..., 0], beyond[..., 1]),
        axis=1,
        initial=np.inf,
        # The other half of the sky has the same (l, m), with n below 0.
        where=offset[..., 2] > -1.0,
    )


def channels_with_data(img_xds, ms_xdt):
    """``[n_frequency_image]`` bool, the image channels with channels of an MSv4."""
    n_channel = img_xds.sizes["frequency"]
    # The caller has selected the data: a single channel of the image takes them all.
    if n_channel == 1:
        return np.ones(1, dtype=bool)
    return np.isin(np.arange(n_channel), get_frequency_map(img_xds, ms_xdt))


def describe_phase_centers(ps_xdt, reaches_image):
    """Tell where a mosaic was observed, and how much of it the image uses.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds`` and
        ``observation_geometry_xds``.
    reaches_image : dict of xarray.DataArray, [time, image_frequency] bool
        From :func:`find_times_that_reach_image`.

    Returns
    -------
    xarray.Dataset
        One ``phase_center`` for each phase centre of each Measurement Set that the image
        uses, sorted by its first time. The coordinate ``measurement_set`` has the name of
        the Measurement Set, and ``frequency`` (Hz) has the channels of the image.

        - ``PHASE_CENTER_RA_DEC[phase_center, sky_dir_label]``, rad,
        - ``POINTING_RA_DEC[phase_center, sky_dir_label]``, rad: where the antennas point,
          their median in each integration, and the mean over the integrations that a
          channel uses. The pointings of an observation that scans change with each
          integration.
        - ``FIRST_TIME[phase_center]`` and ``LAST_TIME[phase_center]``, as the ``time`` of
          the data,
        - ``N_TIME_USED[phase_center, frequency]``, the number of the integrations whose
          beams reach the image in this channel, 0 if the channel has no data of the
          Measurement Set,
        - ``N_TIME_OUTSIDE_IMAGE[phase_center]``, the number of those whose beams reach it
          in no channel.

        A survey can have thousands of other phase centres. The attribute
        ``n_phase_center_outside_image`` is the number of those that no Measurement Set
        uses, and ``n_time_outside_image`` that of all integrations whose beams reach the
        image in no channel.
    """
    rows, different_centers, used_centers, n_time_outside = [], [], [], 0
    for ms_name, ms_xdt in ps_xdt.items():
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        time = ms_xdt.time.values
        antennas = np.unique(baseline_antennas(ms_xdt))
        pointing = geometry_xds.POINTING_RA_DEC.values[:, antennas]
        reaches = reaches_image[ms_name].values
        is_used = reaches.any(axis=1)
        centers, number, n_time = np.unique(
            geometry_xds.PHASE_CENTER_RA_DEC.values,
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        # The times of a phase centre follow each other in this order.
        times = np.split(np.argsort(number, kind="stable"), np.cumsum(n_time)[:-1])
        in_image = np.unique(number[is_used])
        different_centers.append(centers)
        used_centers.append(centers[in_image])
        n_time_outside += np.count_nonzero(~is_used)
        for center, of_center in ((centers[i], times[i]) for i in in_image):
            used = of_center[is_used[of_center]]
            of_pointings = pointing[used]
            has_direction = np.isfinite(of_pointings).all(axis=-1).any(axis=1)
            offset = direction_offset(center, of_pointings[has_direction])[..., :2]
            # One antenna that looks elsewhere does not move the median.
            offset = (
                np.nanmedian(offset, axis=1).mean(axis=0)
                if offset.size
                else np.full(2, np.nan)
            )
            rows.append(
                (
                    ms_name,
                    center,
                    inverse_sin_project(center, offset),
                    time[of_center].min(),
                    time[of_center].max(),
                    np.count_nonzero(reaches[of_center], axis=0),
                    of_center.size - used.size,
                )
            )
    n_center, n_used_center = (
        len(np.unique(np.concatenate(of_sets), axis=0))
        for of_sets in (different_centers, used_centers)
    )
    rows.sort(key=lambda row: row[3])
    names, center, pointing, first, last, n_used, n_outside = (
        np.array(column) for column in zip(*rows, strict=True)
    )
    ra_dec = ("phase_center", "sky_dir_label")
    of_ra_dec = {"type": "sky_coord", "units": "rad", "frame": geometry_xds.frame}
    of_time = dict(ms_xdt.time.attrs)
    return xr.Dataset(
        {
            "PHASE_CENTER_RA_DEC": (ra_dec, center, of_ra_dec),
            "POINTING_RA_DEC": (ra_dec, pointing, of_ra_dec),
            "FIRST_TIME": ("phase_center", first, of_time),
            "LAST_TIME": ("phase_center", last, of_time),
            "N_TIME_USED": (("phase_center", "frequency"), n_used),
            "N_TIME_OUTSIDE_IMAGE": ("phase_center", n_outside),
        },
        coords={
            "measurement_set": ("phase_center", names),
            "frequency": next(iter(reaches_image.values())).image_frequency.values,
            "sky_dir_label": geometry_xds.sky_dir_label.values,
        },
        attrs={
            "n_phase_center_outside_image": n_center - n_used_center,
            "n_time_outside_image": n_time_outside,
        },
    )
