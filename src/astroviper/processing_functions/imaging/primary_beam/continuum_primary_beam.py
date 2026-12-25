"""Apply the single-field primary-beam prescription to a continuum image."""

import numpy as np

from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    has_primary_beam,
    make_primary_beam_single_field,
    resolve_primary_beam_model,
)
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def make_continuum_primary_beam_single_field(
    img_xds,
    primary_beam_params=None,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    float_dtype=np.float64,
):
    """Add the primary beam of every channel to a continuum image dataset.

    All polarizations share one beam. If the data group already has a
    ``primary_beam`` entry the function does nothing.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with ``time``, ``frequency``, ``polarization``, ``l`` and
        ``m`` coordinates. Changed in place: ``PRIMARY_BEAM`` is added, unless
        it already exists.
    primary_beam_params : dict, optional
        The primary beam of the imager. There are no antennas here to look it up
        from: give ``effective_dish_diameter`` and ``blockage_diameter`` (metres),
        ``telescope`` or ``beam_model``. ``max_rad_1GHz`` (radians at 1 GHz, scaled
        as 1 / frequency) is a cut, beyond which the beam is zero.
        ``telescope`` selects a beam by name and not from the antennas:
        ``"alma"``, ``"aca"``, ``"ngvla"`` or ``"vla_nvss"``, the Airy disk of
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_model`,
        of which the diameters and the cut can be replaced;
        or ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted to; it
        refuses the diameters.
        ``beam_model``, alone, is an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Aperture (Zernike) models are not supported: they are not azimuthally
        symmetric and turn on the sky with the parallactic angle.
    image_data_group_in_name : str, optional
        Image data group whose existing entries are carried into the output
        group. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Name of the data group under which ``PRIMARY_BEAM`` is registered.
        Default ``"residual"``.
    float_dtype : numpy.dtype, optional
        Floating-point precision for the primary beam. Defaults to
        ``numpy.float64``.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_primary_beam`` column.

    See Also
    --------
    astroviper.processing_functions.imaging.primary_beam.make_primary_beam.make_primary_beam_single_field
    """
    import pandas as pd

    if has_primary_beam(img_xds, image_data_group_in_name):
        return pd.DataFrame({"T_primary_beam": [0.0]})

    return make_primary_beam_single_field(
        img_xds,
        resolve_primary_beam_model(primary_beam_params),
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        float_dtype=float_dtype,
    )
