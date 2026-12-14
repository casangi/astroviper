"""Use the single-field cube beam for continuum image products."""

import numpy as np

from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    iter_primary_beam_planes,
    pack_primary_beam_model,
    resolve_primary_beam_params,
)
from astroviper.utils.param_docs import shares_param_docs


def continuum_primary_beam_attrs(beam_model):
    """Describe the shared beam without attaching an aperture to a polynomial."""
    if not isinstance(beam_model, dict):
        return {
            "type": "primary_beam",
            "beam_model": "beam_polynomial",
            "method": "beam_polynomial",
        }
    func = beam_model["func"]
    return {
        "type": "primary_beam",
        "beam_model": func,
        "method": "uniform" if func == "none" else "airy_disk",
        "dish_diameters_m": [float(beam_model["dish_diameter"])],
        "blockage_diameters_m": [float(beam_model["blockage_diameter"])],
    }


def iter_continuum_primary_beam_planes(frequencies, beam_model, l_axis, m_axis, dtype):
    """Stream cube beam planes in image precision without allocating a beam cube.

    Parameters
    ----------
    frequencies : array-like
        Beam evaluation frequencies in Hz.
    beam_model : dict or xarray.Dataset
        Analytic or beam-polynomial model from the shared beam resolver.
    l_axis, m_axis : numpy.ndarray
        Image direction cosines in radians.
    dtype : numpy.dtype
        Precision of the returned beam.

    Yields
    ------
    numpy.ndarray
        One power-beam plane in (l, m) order, shared across polarizations.
    """
    frequencies = np.asarray(frequencies)
    packed = pack_primary_beam_model(beam_model, frequencies)
    planes = iter_primary_beam_planes(packed, l_axis, m_axis, frequencies, ipower=2)
    for _ in frequencies:
        yield next(planes).astype(dtype, copy=False)


@shares_param_docs
def make_continuum_primary_beam_single_field(
    img_xds,
    primary_beam_params=None,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    float_dtype=None,
):
    """Add the shared cube beam to an MVC image, broadcasting time and polarization.

    If the input data group already has a primary beam, the image is left unchanged.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with ``time``, ``frequency``, ``polarization``, ``l`` and
        ``m`` coordinates. Modified in place.
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction: ``telescope`` (``"alma"``,
        ``"aca"``, ``"ngvla"`` or ``"vla_nvss"`` for the textbook Airy disk with the
        diameters of :func:`~astroviper.utils.beam_models.airy_disk_model`, no
        cut; ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted
        to), ``effective_dish_diameter`` and
        ``blockage_diameter`` (metres; refused for ``"vla"``) and
        ``max_rad_1GHz`` (radians at 1 GHz, scaled as 1 / frequency, beyond
        which the beam is zero; ``None`` is no cut for an Airy disk). Numbers
        given with a telescope override that telescope's values;
        no telescope means ``"alma"``. ``None`` is the ALMA 12 m beam (10.7 m,
        0.75 m, no cut). Or ``beam_model`` alone: an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.simulation.antenna_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Zernike aperture models and Jones images are not supported: they are
        not azimuthally symmetric and depend on the parallactic angle.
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
    img_xds : xarray.Dataset
        Input image with the primary beam added in place.
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_primary_beam`` column.
    """
    import time

    import pandas as pd
    import xarray as xr

    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    if float_dtype is None:
        float_dtype = np.float64

    start = time.time()
    data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    if data_group.get("primary_beam", None) is not None:
        return img_xds, pd.DataFrame({"T_primary_beam": [0.0]})

    beam_model = resolve_primary_beam_params(
        {} if primary_beam_params is None else primary_beam_params
    )["beam_model"]
    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"primary_beam": "PRIMARY_BEAM"},
        overwrite=False,
    )

    # MVC needs every channel but shares one response across time and polarization.
    frequencies = img_xds.frequency.values
    planes = np.empty(
        (frequencies.size, img_xds.sizes["l"], img_xds.sizes["m"]),
        dtype=float_dtype,
    )
    beam_planes = iter_continuum_primary_beam_planes(
        frequencies, beam_model, img_xds.l.values, img_xds.m.values, float_dtype
    )
    for index in range(frequencies.size):
        planes[index] = next(beam_planes)
    del beam_planes
    primary_beam = np.broadcast_to(
        planes[None, :, None],
        (
            img_xds.sizes["time"],
            frequencies.size,
            img_xds.sizes["polarization"],
            *planes.shape[-2:],
        ),
    )
    img_xds["PRIMARY_BEAM"] = xr.DataArray(
        primary_beam,
        dims=("time", "frequency", "polarization", "l", "m"),
        attrs=continuum_primary_beam_attrs(beam_model),
    )

    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=image_data_group_out,
        description="Added primary beam to data group.",
    )

    return img_xds, pd.DataFrame({"T_primary_beam": [time.time() - start]})
