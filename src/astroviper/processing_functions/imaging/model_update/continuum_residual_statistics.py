"""The residual statistics of a continuum image that cycle control reads."""

import numpy as np

from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_of_noise,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    continuum_clean_support,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    largest_terms,
    size_of_terms,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import plane_zero


def build_continuum_residual_imaging_dict(
    img_xds, image_data_group_in_name, cycle_control_params, *, all_terms=False
):
    """Present Taylor-zero residual statistics as one plane to cycle control.

    Continuum Högbom updates only Taylor term zero. Its fitted sidelobe has
    dimensions (time, polarization), whereas shared cycle control expects
    (time, frequency, polarization). Build a temporary view with one frequency
    plane, broadcasting masks and sidelobes by dimension name. Peaks are
    measured on finite pixels of the support every model update cleans
    (:func:`continuum_clean_support`). No counters or history entries are
    advanced. The residual entropy and SNR and the residual statistics
    inside and outside the clean support are measured on Taylor term zero
    using that same clean support.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image containing residual, PSF-sidelobe, mask, and optional
        primary-beam products.
    image_data_group_in_name : str
        Image data group registering the residual products.
    cycle_control_params : dict
        CLEAN gain, mask/PB support, and optional entropy-stop configuration.
    all_terms : bool, optional
        The residual has the orthonormal Taylor terms. Its peaks and statistics are then
        those of their size
        (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.size_of_terms`),
        and ``peakres_taylor_terms`` has the largest absolute value of each term inside
        the clean support. The entropy and the SNR stay those of Taylor term zero.
        ``chi_squared`` and ``n_valid`` are those of each image channel, from the variables
        with these roles in the data group.

    Returns
    -------
    dict
        One synthetic frequency plane of residual statistics for shared
        cycle control.
    """
    import xarray as xr

    from astroviper.processing_functions.image_analysis import (
        image_statistics as imgstats,
    )
    from astroviper.processing_functions.imaging.utils import (
        ITERATION_HISTORY_FIELDS,
        add_to_imaging_dict,
        validate_entropy_params,
    )

    entropy_stop, entropy_max_snr, entropy_spatial_bins, entropy_flux_bins = (
        validate_entropy_params(cycle_control_params)
    )

    group = img_xds.attrs["data_groups"][image_data_group_in_name]

    residual = plane_zero(img_xds[group["sky"]]).transpose(
        "time", "polarization", "l", "m"
    )
    support = continuum_clean_support(
        img_xds, image_data_group_in_name, cycle_control_params
    )
    if support is None:
        support = np.ones(residual.shape, dtype=bool)
    if all_terms:
        terms = img_xds[group["sky"]].transpose("taylor_term", *residual.dims).values
        measured = absolute = size_of_terms(terms)
    else:
        measured = residual.values
        absolute = np.abs(measured)
    # A model update cleans all regions down to one level, that of the region with the
    # largest sidelobe.
    sidelobe_name = group.get(
        "max_sidelobe_all_regions",
        group.get(
            "max_sidelobe_point_spread_function", "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"
        ),
    )
    sidelobe = plane_zero(img_xds[sidelobe_name])
    sidelobe = sidelobe.broadcast_like(residual.isel(l=0, m=0, drop=True))
    sidelobe = sidelobe.transpose("time", "polarization").values
    entropy_residual = residual.expand_dims(frequency=[0], axis=1)
    entropy_image = entropy_residual.to_dataset(name="SKY_RESIDUAL")
    entropy_image["MASK"] = xr.DataArray(
        support[:, np.newaxis],
        dims=entropy_residual.dims,
        coords=entropy_residual.coords,
    )
    entropy_image.attrs["data_groups"] = {
        "residual": {"sky": "SKY_RESIDUAL", "mask": "MASK"}
    }
    beam = primary_beam_of_noise(img_xds, image_data_group_in_name)
    limit = cycle_control_params.get("primary_beam_limit", 0.0)
    if beam is not None:
        entropy_image["PRIMARY_BEAM"] = (
            entropy_residual.dims,
            beam,
            {"method": "weight_matrix"},
        )
        entropy_image.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    entropy, residual_snr = imgstats.image_residual_entropy(
        entropy_image,
        data_group_name="residual",
        spatial_bins=entropy_spatial_bins,
        flux_bins=entropy_flux_bins,
        max_snr=entropy_max_snr,
        primary_beam_limit=limit,
    )
    residual_statistics = imgstats.cube_residual_statistics(
        measured,
        support,
        primary_beam=None if beam is None else beam[:, 0],
        primary_beam_limit=limit,
    )
    statistics = {}
    for tt in range(residual.sizes["time"]):
        for pp in range(residual.sizes["polarization"]):
            finite = np.isfinite(absolute[tt, pp])
            selected = support[tt, pp] & finite
            fields = {
                "peakres": float(np.max(absolute[tt, pp][selected], initial=0.0)),
                "peakres_nomask": float(np.max(absolute[tt, pp][finite], initial=0.0)),
                "masksum": int(np.count_nonzero(selected)),
                "iter_done": 0,
                "max_psf_sidelobe": float(sidelobe[tt, pp]),
                "gain": cycle_control_params.get("gain", 0.1),
                "entropy": float(entropy[tt, 0, pp]),
                "residual_snr": float(residual_snr[tt, 0, pp]),
                **{
                    field: float(values[tt, pp])
                    for field, values in residual_statistics.items()
                },
            }
            if all_terms:
                fields["peakres_taylor_terms"] = largest_terms(
                    terms[:, tt, pp], selected
                )
                for role in ("chi_squared", "n_valid"):
                    of_channels = img_xds[group[role]]
                    of_channels = of_channels.transpose("time", "image_channel")
                    fields[role] = of_channels.values[tt].copy()
            if cycle_control_params.get("record_iteration_history", False):
                for field in ITERATION_HISTORY_FIELDS:
                    fields[field] = np.empty(0)
            add_to_imaging_dict(
                statistics,
                fields,
                time=tt,
                chan=0,
                pol=pp,
            )
    return statistics
