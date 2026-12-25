"""What the round beam of a gridder does in a mosaic: how far a pointing reaches, and how
fast the side lobes of a source end."""

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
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

# The overlap is calculated for this number of pixels at once: 8 MB for each array.
_BLOCK_PIXELS = 1 << 20


def round_beam_radius(ps_xdt, beam_models, beam_params, frequency):
    """Distance from a pointing at which the beam of the gridder ends.

    A pointing that is farther from the image adds nothing to it. The beam is wider at low
    frequencies: the radius for
    :func:`~astroviper.processing_functions.coordinates.observation_geometry.drop_times_outside_image`
    is that at the lowest one of the image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds`` and
        ``observation_geometry_xds``
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`).
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
        As for the imager.
    frequency : float, Hz

    Returns
    -------
    float, rad
        Of the beam from
        :func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`,
        the mean over the antennas with a baseline, at their mean elevation.
    """
    radius, _ = _round_beam(ps_xdt, beam_models, beam_params, frequency)
    return float(radius[-1])


def default_psf_region_size(ps_xdt, beam_models, beam_params, frequency):
    """Size of the regions of a mosaic that get a PSF of their own, if none is given.

    Half the width (FWHM) of the beam of the gridder. The PSF changes with the place
    because other pointings see a source there, so its scale is this width.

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

    Returns
    -------
    float, rad
    """
    radius, power_beam = _round_beam(ps_xdt, beam_models, beam_params, frequency)
    return 0.5 * float(round_beam_width(radius, power_beam[0]))


def round_beam_width(radius, power_beam):
    """Full width at half maximum (rad) of a round beam ``power_beam`` ``[n_radius]``."""
    return 2.0 * np.interp(-0.5, -power_beam, radius)


def _round_beam(ps_xdt, beam_models, beam_params, frequency):
    """The radius ``[n_radius]`` and the power beam ``[1, n_radius]`` at one frequency."""
    beam_model_map, elevation = [], []
    for ms_xdt in ps_xdt.values():
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        antennas = np.unique(baseline_antennas(ms_xdt))
        beam_model_map.append(geometry_xds.BEAM_MODEL_MAP.values[antennas])
        elevation.append(
            calculate_elevations(
                geometry_xds.ZENITH_DIRECTION.values[:, antennas],
                geometry_xds.POINTING_RA_DEC.values[:, antennas],
            ).ravel()
        )
    elevation = np.concatenate(elevation)
    # An antenna without data can have no direction.
    elevation = elevation[np.isfinite(elevation)]
    frequency = np.array([frequency])
    return make_round_beam(
        pack_beam_models(
            beam_models,
            frequency,
            resolve_imaging_beam_params(beam_params)["frequency_interpolation"],
            "extrapolate",
        ),
        np.concatenate(beam_model_map),
        frequency,
        elevation.mean() if elevation.size else None,
    )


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
        ``point_spread_function`` of the data group gets new values, of the same type.
    gcf_xds : xarray.Dataset
        ``ROUND_BEAM`` ``(frequency, radius)`` of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`,
        for the channels of the image.
    image_data_group_name : str, optional
    """
    name = img_xds.attrs["data_groups"][image_data_group_name]["point_spread_function"]
    of_weights = img_xds[name].transpose("time", "frequency", "polarization", "l", "m")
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
            of_mosaic[block] = of_weights.values[block] * overlap
    img_xds[name] = of_weights.copy(data=of_mosaic)
