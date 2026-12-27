"""The beam fit of the PSF of a continuum image, in Taylor order zero."""

import time
from copy import deepcopy

import pandas as pd

from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
    point_spread_function_gaussian_fit,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    plane_zero,
    plane_zero_cube,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds


def point_spread_function_gaussian_fit_continuum(
    img_xds,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    processing_function_threads=1,
):
    """Fit the restoring beam and the largest sidelobe of a continuum PSF.

    :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`
    fits the PSF of Taylor order zero, the convention of MT-MFS, with its
    default options.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset with the point spread function.
        Changed in place: the beam parameters ``(time, polarization,
        beam_params_label)`` and the largest sidelobe ``(time, polarization)``
        are added.
    image_data_group_in_name : str, optional
        Data group of the point spread function.
    image_data_group_out_name : str, optional
        Data group in which the beam parameters and the sidelobe are
        registered; a copy of the input group when it does not exist.
    processing_function_threads : int, optional
        Number of threads of the fit.

    Returns
    -------
    pandas.DataFrame
        One row with ``T_psf_fit`` in seconds.
    """
    data_groups = img_xds.attrs.get("data_groups", {})
    if image_data_group_in_name not in data_groups:
        raise KeyError(
            f"Input data group {image_data_group_in_name!r} was not found. "
            f"Available groups are {list(data_groups)}."
        )
    input_group = data_groups[image_data_group_in_name]
    if "point_spread_function" not in input_group:
        raise KeyError(
            "'point_spread_function' was not found in data group "
            f"{image_data_group_in_name!r}."
        )
    psf_name = input_group["point_spread_function"]
    if psf_name not in img_xds:
        raise KeyError(
            f"PSF variable {psf_name!r}, registered in data group "
            f"{image_data_group_in_name!r}, was not found in img_xds."
        )
    psf_da = img_xds[psf_name]
    missing = {"time", "psf_taylor_order", "polarization", "l", "m"} - set(psf_da.dims)
    if missing:
        raise ValueError(
            f"Continuum PSF {psf_name!r} is missing required dimensions "
            f"{sorted(missing)}. Found dimensions {psf_da.dims}."
        )
    if psf_da.sizes["psf_taylor_order"] < 1:
        raise ValueError(f"Continuum PSF {psf_name!r} has no Taylor-order entries.")

    cube_xds = plane_zero_cube(
        img_xds, {image_data_group_in_name: ("point_spread_function",)}
    )
    cube_xds.attrs = {**deepcopy(img_xds.attrs), **cube_xds.attrs}
    cube_xds.attrs["type"] = "image_dataset"

    start = time.time()
    point_spread_function_gaussian_fit(
        cube_xds,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_in_name,
        processing_function_threads=processing_function_threads,
        # The fit has its default options here.
        input_checked=True,
    )
    timing = pd.DataFrame({"T_psf_fit": [time.time() - start]})

    if "beam_params_label" in cube_xds.coords:
        img_xds.coords["beam_params_label"] = cube_xds.coords["beam_params_label"]
    cube_group = cube_xds.attrs["data_groups"][image_data_group_in_name]
    fitted = {
        role: cube_group[role]
        for role in (
            "beam_fit_params_point_spread_function",
            "max_sidelobe_point_spread_function",
        )
    }
    for name in fitted.values():
        img_xds[name] = plane_zero(cube_xds[name])
    set_data_group_roles_xds(
        img_xds,
        image_data_group_out_name,
        {**data_groups.get(image_data_group_out_name, input_group), **fitted},
    )
    return timing
