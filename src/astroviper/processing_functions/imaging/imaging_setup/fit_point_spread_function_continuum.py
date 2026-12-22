"""The beam fit of the PSF of a continuum image, in Taylor order zero."""

import xarray as xr

from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
    point_spread_function_gaussian_fit,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    continuum_plane_to_frequency,
)


def point_spread_function_gaussian_fit_continuum(
    img_xds,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    processing_function_threads=1,
):
    """Fit the restoring beam from the continuum point-spread function.

    This function determines the restoring beam by temporarily projecting the
    continuum point-spread function onto a one-channel cube representation and
    reusing the existing cube Gaussian-fitting implementation.

    The procedure is

    continuum image dataset
        │
        ├── select PSF Taylor order 0
        │
        ▼
    construct temporary one-channel cube dataset
    (time, frequency=1, polarization, l, m)
        │
        ▼
    call existing cube Gaussian-fit implementation
        │
        ├── fit the restoring beam
        ├── determine the maximum PSF sidelobe
        └── return beam-fit statistics
        │
        ▼
    copy the fitted restoring-beam parameters and
    maximum PSF sidelobe back into the
    continuum dataset

    Only the zeroth Taylor-order point-spread function is used for the beam fit.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset containing the point-spread function.
        Changed in place: the fitted restoring-beam parameters and the maximum
        PSF sidelobe are added.

    image_data_group_in_name : str, optional
        Name of the data group containing the continuum point-spread function.

    image_data_group_out_name : str, optional
        Name of the data group in which the fitted restoring-beam parameters are
        registered.

    processing_function_threads : int, optional
        Number of threads supplied to the Gaussian-fitting backend.

    Returns
    -------
    None

    return_df : pandas.DataFrame
        Timing information returned by the Gaussian-fitting backend.

    Notes
    -----
    This function is a compatibility layer around the existing cube
    ``point_spread_function_gaussian_fit`` implementation. The restoring beam is
    determined exclusively from the zeroth Taylor-order point-spread function,
    which is the standard convention for MT-MFS imaging."""

    import time
    from copy import deepcopy

    import pandas as pd

    beam_fit_key = "beam_fit_params_point_spread_function"
    max_sidelobe_key = "max_sidelobe_point_spread_function"

    # ------------------------------------------------------------------
    # Validate the requested data groups and obtain the PSF variable.
    # ------------------------------------------------------------------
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
    for plane_dimension in ("psf_taylor_order", "taylor_term", "frequency"):
        if plane_dimension in psf_da.dims and psf_da.sizes[plane_dimension] < 1:
            raise ValueError(
                f"PSF variable {psf_name!r} contains no Taylor-order planes."
            )

    if "psf_taylor_order" not in psf_da.dims:
        raise ValueError(
            f"Continuum PSF {psf_name!r} must contain the dimension "
            f"'psf_taylor_order'. Found dimensions {psf_da.dims}."
        )

    if psf_da.sizes["psf_taylor_order"] < 1:
        raise ValueError(f"Continuum PSF {psf_name!r} has no Taylor-order entries.")

    required_psf_dims = {"time", "polarization", "l", "m"}
    missing_psf_dims = required_psf_dims.difference(psf_da.dims)

    if missing_psf_dims:
        raise ValueError(
            f"Continuum PSF {psf_name!r} is missing required dimensions "
            f"{sorted(missing_psf_dims)}. Found dimensions {psf_da.dims}."
        )

    cube_psf_da = continuum_plane_to_frequency(img_xds, psf_da, "psf_taylor_order")

    # ------------------------------------------------------------------
    # Build a minimal, one-frequency cube dataset.
    # ------------------------------------------------------------------
    cube_xds = xr.Dataset(
        {
            psf_name: cube_psf_da,
        }
    )

    cube_xds.attrs = deepcopy(img_xds.attrs)
    cube_xds.attrs["type"] = "image_dataset"

    # The Gaussian fitter only needs the PSF registration. Using the same
    # input and output group lets it add its beam-fit entries to this group.
    cube_xds.attrs["data_groups"] = {
        image_data_group_out_name: {
            "point_spread_function": psf_name,
        }
    }

    # ------------------------------------------------------------------
    # Run the existing cube Gaussian-fit routine.
    #
    # The routine modifies and returns only the xarray.Dataset; it does not
    # return a timing dataframe.
    # ------------------------------------------------------------------
    start = time.time()

    point_spread_function_gaussian_fit(
        cube_xds,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        # This wrapper exposes no fitting options and uses the fixed defaults.
        input_checked=True,
    )

    return_df = pd.DataFrame(
        {
            "T_psf_fit": [time.time() - start],
        }
    )

    cube_group = cube_xds.attrs["data_groups"][image_data_group_out_name]

    if beam_fit_key not in cube_group:
        raise KeyError(
            f"The Gaussian fitter did not register {beam_fit_key!r} "
            f"in data group {image_data_group_out_name!r}."
        )

    if max_sidelobe_key not in cube_group:
        raise KeyError(
            f"The Gaussian fitter did not register {max_sidelobe_key!r} "
            f"in data group {image_data_group_out_name!r}."
        )

    beam_fit_name = cube_group[beam_fit_key]
    max_sidelobe_name = cube_group[max_sidelobe_key]

    if beam_fit_name not in cube_xds:
        raise KeyError(
            f"The fitted-beam variable {beam_fit_name!r} is not present "
            "in the temporary cube dataset."
        )

    if max_sidelobe_name not in cube_xds:
        raise KeyError(
            f"The maximum-sidelobe variable {max_sidelobe_name!r} is not "
            "present in the temporary cube dataset."
        )

    # ------------------------------------------------------------------
    # Copy the one-channel fit back without retaining a frequency dimension.
    #
    # This avoids conflicting with any existing continuum frequency
    # coordinate. The continuum restore wrapper should expand these arrays
    # back to one frequency channel when constructing its temporary cube.
    # ------------------------------------------------------------------
    beam_fit_da = cube_xds[beam_fit_name]

    if "frequency" in beam_fit_da.dims:
        beam_fit_da = beam_fit_da.isel(frequency=0, drop=True)

    max_sidelobe_da = cube_xds[max_sidelobe_name]

    if "frequency" in max_sidelobe_da.dims:
        max_sidelobe_da = max_sidelobe_da.isel(
            frequency=0,
            drop=True,
        )

    if "beam_params_label" in cube_xds.coords:
        img_xds.coords["beam_params_label"] = cube_xds.coords["beam_params_label"]

    img_xds[beam_fit_name] = beam_fit_da
    img_xds[max_sidelobe_name] = max_sidelobe_da

    # Create the output group if input and output names differ.
    if image_data_group_out_name not in img_xds.attrs["data_groups"]:
        img_xds.attrs["data_groups"][image_data_group_out_name] = deepcopy(input_group)

    output_group = img_xds.attrs["data_groups"][image_data_group_out_name]

    output_group[beam_fit_key] = beam_fit_name
    output_group[max_sidelobe_key] = max_sidelobe_name

    return return_df
