"""Uniform and Briggs weights of a mosaic.

Two visibilities carry the same information if they are closer in the uv plane than the
inverse of the field that an antenna sees. So the density of the weights has cells of this
size. For an image of one pointing the field is the image. A mosaic is larger than the field
of each of its pointings: cells of the inverse of its size would be nearly empty, and the same
``robust`` would give other weights for a larger mosaic. Here the field is the part of the sky
where the power beam of the gridder is above 0.2, the default ``primary_beam_limit``, or the
image if this is smaller. A ``robust`` then gives a mosaic the weights that it gives an image
of one pointing out to this limit.

There is one density for all pointings, or with ``per_field_weighting`` one for each phase
centre. One for all gives the pointings weights that fit together where they overlap, and suits a
survey with a short look at each of many pointings. One for each phase centre suits pointings with
different uv coverages, as from several configurations of the array.
"""

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.briggs_weighting import (
    calculate_briggs_params,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
    _equalize_parallel_hand_weights,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights import (
    degrid_imaging_weights,
    grid_imaging_weights,
)
from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
    mean_round_beam,
)
from astroviper.processing_functions.imaging.utils import leave_out_unusable_samples
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
    uv_grid_of_image,
)
from astroviper.utils.data_group_tools import (
    create_ps_xdt_data_groups_in_and_out,
    modify_data_groups_ps_xdt,
)

# The field of a pointing ends where the power beam falls to this.
_EDGE_OF_FIELD = 0.2
# Phase centres closer to each other than this (rad, 2 arcsec) are one field.
_SAME_PHASE_CENTER = 1e-5


def prepare_mosaic_imaging_weights(
    ps_xdt,
    img_xds,
    image_params,
    imaging_weights_params,
    beam_models,
    beam_params,
    gridder,
    gridding_kernel_params,
    ms_data_group_name,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Give the data of a mosaic their imaging weights before the setup of an imager, if they
    are uniform or Briggs weights.

    Parameters
    ----------
    ps_xdt, img_xds, ms_data_group_name, processing_function_threads
        As for :func:`calculate_mosaic_imaging_weights`.
    image_params : dict
    imaging_weights_params : dict
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
    gridder : str
    gridding_kernel_params : dict or None
        As the setup of the imager takes them.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    bool
        Whether the data have imaging weights now. With natural weights nothing is done: the
        setup of the imager makes them.
    """
    if imaging_weights_params.get("weighting", "natural") == "natural":
        return False
    # What is not imaged must not count in the density.
    uv_grid = uv_grid_of_image(image_params, gridder, gridding_kernel_params)
    for ms_xdt in ps_xdt.values():
        leave_out_unusable_samples(ms_xdt, ms_data_group_name, uv_grid)
    calculate_mosaic_imaging_weights(
        ps_xdt,
        img_xds,
        imaging_weights_params,
        field_of_beam(
            ps_xdt,
            beam_models,
            beam_params,
            img_xds.frequency.values,
            processing_function_threads,
        ),
        ms_data_group_name,
        processing_function_threads,
        kernels=kernels,
    )
    return True


def field_of_beam(
    ps_xdt, beam_models, beam_params, frequency, processing_function_threads=1
):
    """Width of the part of the sky that one pointing sees.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None
        As for :func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.mean_round_beam`.
    frequency : numpy.ndarray, [n_channel], Hz
    processing_function_threads : int, optional

    Returns
    -------
    numpy.ndarray, [n_channel], rad
        The diameter where the power beam of the gridder falls to 0.2.
    """
    radius, power_beam = mean_round_beam(
        ps_xdt,
        beam_models,
        beam_params,
        np.asarray(frequency, dtype=float),
        processing_function_threads=processing_function_threads,
    )
    width = np.empty(len(power_beam))
    for channel, beam in enumerate(power_beam):
        # The first place: side lobes can be above it again.
        end = int(np.argmax(beam < _EDGE_OF_FIELD))
        if beam[end] >= _EDGE_OF_FIELD:
            width[channel] = 2.0 * radius[-1]
            continue
        around = slice(end - 1, end + 1)
        width[channel] = 2.0 * np.interp(-_EDGE_OF_FIELD, -beam[around], radius[around])
    return width


def calculate_mosaic_imaging_weights(
    ps_xdt,
    img_xds,
    imaging_weights_params,
    field_size,
    ms_data_group_name,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Give the data of a mosaic uniform or Briggs weights, as the module docstring says.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``observation_geometry_xds`` and all data of the
        channels of the image. Changed in place: the data group gets ``WEIGHT_IMAGING`` as its
        ``weight_imaging``. Flagged samples get the weight NaN, as in
        :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights.calculate_imaging_weights`.
    img_xds : xarray.Dataset
        The image. Its coordinates are read. Each of its channels has densities of its own.
    imaging_weights_params : dict
        Checked parameters, with a ``weighting`` that is not ``"natural"``.
    field_size : numpy.ndarray, [n_image_channel], rad
        From :func:`field_of_beam`.
    ms_data_group_name : str
    processing_function_threads : int, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Notes
    -----
    One density is in memory at a time, for any number of phase centres.
    """
    group_in, group_out = create_ps_xdt_data_groups_in_and_out(
        ps_xdt,
        data_group_in_name=ms_data_group_name,
        data_group_out_name=ms_data_group_name,
        data_group_out_modified={"weight_imaging": "WEIGHT_IMAGING"},
        overwrite=True,
    )
    is_casa = imaging_weights_params.get("casa_weighting_implementation", False)
    per_field = imaging_weights_params.get("per_field_weighting", False)
    data_weight, weight_imaging, frequency_map = {}, {}, {}
    for name, ms_xdt in ps_xdt.items():
        weight = ms_xdt[group_in["weight"]].values
        weight[ms_xdt[group_in["flag"]].values == 1] = np.nan
        weight = _equalize_parallel_hand_weights(
            weight, is_casa, ms_xdt.polarization.values
        )
        # An autocorrelation is not imaged, and would fill one cell of the density.
        antenna1, antenna2 = baseline_antennas(ms_xdt)
        if np.any(antenna1 == antenna2):
            weight = np.where((antenna1 == antenna2)[:, None, None], np.nan, weight)
        data_weight[name] = weight
        weight_imaging[name] = np.full(weight.shape, np.nan)
        frequency_map[name] = get_frequency_map(img_xds, ms_xdt)

    delta_lm = np.asarray(img_xds.xr_img.get_lm_cell_size(), dtype=float)
    n_lm = np.array([img_xds.sizes["l"], img_xds.sizes["m"]])
    fields = _times_of_fields(ps_xdt) if per_field else [dict.fromkeys(ps_xdt)]
    for image_channel, width in enumerate(field_size):
        # The kernels take an even number of cells.
        n_uv = np.minimum(n_lm, 2 * np.ceil(0.5 * width / np.abs(delta_lm)))
        n_uv = n_uv.astype(int)
        for times in fields:
            _weigh_with_one_density(
                [
                    (
                        ms_xdt[group_in["uvw"]].values,
                        ms_xdt.frequency.values,
                        data_weight[name],
                        weight_imaging[name],
                        times[name],
                        np.flatnonzero(frequency_map[name] == image_channel),
                    )
                    for name, ms_xdt in ps_xdt.items()
                    if name in times
                ],
                n_uv,
                delta_lm,
                imaging_weights_params,
                processing_function_threads,
                kernels=kernels,
            )
    del data_weight

    for name, ms_xdt in ps_xdt.items():
        values = weight_imaging.pop(name)
        ms_xdt[group_out["weight_imaging"]] = xr.DataArray(
            np.tile(values, (1, 1, 1, ms_xdt.sizes["polarization"])),
            dims=ms_xdt[group_in["weight"]].dims,
        )
    modify_data_groups_ps_xdt(
        ps_xdt,
        data_group_out_name=ms_data_group_name,
        data_group_out=group_out,
        description=(
            f"Imaging weights of a mosaic with weighting="
            f"{imaging_weights_params['weighting']}, robust="
            f"{imaging_weights_params.get('robust')} and one density for "
            f"{'each phase centre' if per_field else 'all pointings'}, in cells of the "
            "inverse of the field of the beam."
        ),
    )


def _weigh_with_one_density(
    sets,
    n_uv,
    delta_lm,
    imaging_weights_params,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Grid the weights of some data in one plane, and give each sample its imaging weight.

    ``sets`` has for each Measurement Set the baselines, the frequencies, the weights, the array
    for the imaging weights, the numbers of its times (``None`` for all) and of its channels.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    sets = [of_ms for of_ms in sets if of_ms[-1].size]
    if not sets:
        return
    density, sum_weight = np.zeros((1, 1, *n_uv)), np.zeros((1, 1))
    options = {
        "n_uv": n_uv,
        "delta_lm": delta_lm,
        "processing_function_threads": processing_function_threads,
        "kernels": kernels,
    }

    def parts():
        for uvw, frequency, weight, weight_imaging, times, channels in sets:
            if times is not None:
                uvw, weight = uvw[times], weight[times]
            if channels.size < frequency.size:
                weight = weight[:, :, channels]
            one_plane = np.zeros(channels.size, dtype=np.int64)
            yield (
                uvw,
                weight,
                frequency[channels],
                one_plane,
                weight_imaging,
                times,
                channels,
            )

    for uvw, weight, frequency, one_plane, *_ in parts():
        grid_imaging_weights(
            density, sum_weight, uvw, weight, frequency, frequency_map=one_plane, **options
        )  # fmt: skip
    factors = calculate_briggs_params(density, sum_weight, imaging_weights_params)
    for uvw, weight, frequency, one_plane, weight_imaging, times, channels in parts():
        rows = np.arange(len(weight_imaging)) if times is None else times
        weight_imaging[rows[:, None], :, channels] = degrid_imaging_weights(
            density, uvw, weight, factors, frequency, frequency_map=one_plane, **options
        ).transpose(0, 2, 1, 3)  # fmt: skip


def _times_of_fields(ps_xdt):
    """``[{ms_name: [n_time] int}]``, for each phase centre the numbers of its times in each
    Measurement Set that has it. The same place is one field in all of them."""
    centers, of_time = [], {}
    for name, ms_xdt in ps_xdt.items():
        ra, dec = ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values.T
        direction = np.stack(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1
        )
        different, number = np.unique(direction, axis=0, return_inverse=True)
        of_center = []
        for center in different:
            distance = np.linalg.norm(np.reshape(centers, (-1, 3)) - center, axis=-1)
            if not distance.size or distance.min() > _SAME_PHASE_CENTER:
                centers.append(center)
                distance = np.append(distance, 0.0)
            of_center.append(int(np.argmin(distance)))
        of_time[name] = np.array(of_center)[number.ravel()]
    return [
        {
            name: np.flatnonzero(numbers == field)
            for name, numbers in of_time.items()
            if np.any(numbers == field)
        }
        for field in range(len(centers))
    ]
