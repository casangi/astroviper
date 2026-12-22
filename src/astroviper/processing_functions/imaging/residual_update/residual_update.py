import time

import numpy as np


def continuum_gridding_inputs(
    image_params, single_precision_image, gridding_kernel_params, gridder
):
    """Read the Taylor basis and make the gridding kernel of a continuum residual update.

    Parameters
    ----------
    image_params : dict
        The image parameters; ``n_taylor_terms``, ``reference_frequency`` and,
        for a gridder with a gridding kernel, ``fft_padding`` are read.
    single_precision_image : bool
        Whether the uv grids are single precision.
    gridding_kernel_params : dict or None
        The gridding convolution kernel.
    gridder : str
        Registry name of the gridder.

    Returns
    -------
    n_taylor_terms : int
        Number of Taylor terms of the residual.
    reference_frequency : float
        Reference frequency of the Taylor terms in Hz.
    complex_dtype : numpy.dtype
        Complex precision of the uv grids.
    fft_padding : float or None
        Padding factor of the uv grids; ``None`` for a gridder without a
        gridding kernel.
    gcf_xds : xarray.Dataset or None
        The ``gcf_xds`` of the gridding kernel; ``None`` for a gridder without
        one.
    T_gcf : float
        Seconds of the gridding kernel.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )

    n_taylor_terms = int(image_params["n_taylor_terms"])
    reference_frequency = float(image_params["reference_frequency"])

    complex_dtype = np.complex64 if single_precision_image else np.complex128

    start = time.time()
    if "anti_alias" in GRIDDERS[gridder].gcf_terms:
        fft_padding = image_params["fft_padding"]
        gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
    else:
        fft_padding = None
        gcf_xds = None
    T_gcf = time.time() - start
    return (
        n_taylor_terms,
        reference_frequency,
        complex_dtype,
        fft_padding,
        gcf_xds,
        T_gcf,
    )


def continuum_residual_update_timing(
    T_gcf,
    T_degrid,
    T_residual_vis,
    T_grid,
    n_taylor_terms,
    is_first_cycle,
    last_residual_update,
    make_undeconvolved_image_return_df,
):
    """Make the one-row timing frame of a continuum residual update.

    Parameters
    ----------
    T_gcf : float
        Seconds of the gridding kernel.
    T_degrid : float
        Seconds of the prediction; ``0.0`` in the first cycle.
    T_residual_vis : float
        Seconds of the residual visibilities; ``0.0`` where none are formed.
    T_grid : float
        Seconds of the gridding.
    n_taylor_terms : int
        Number of Taylor terms of the residual.
    is_first_cycle : bool
        Whether the residual update is that of the first imaging cycle.
    last_residual_update : bool
        As the residual update received it.
    make_undeconvolved_image_return_df : pandas.DataFrame
        One-row timing frame of the gridding.

    Returns
    -------
    pandas.DataFrame
        Timing summary for the residual-update stage.
    """
    import pandas as pd

    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_degrid": [T_degrid],
            "T_residual_vis": [T_residual_vis],
            "T_grid": [T_grid],
            "n_taylor_terms": [n_taylor_terms],
            "is_first_cycle": [bool(is_first_cycle)],
            "last_residual_update": [bool(last_residual_update)],
        }
    )

    return_df = pd.concat(
        [return_df, make_undeconvolved_image_return_df],
        axis=1,
    )

    return return_df
