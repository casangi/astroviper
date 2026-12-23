"""The primary beam of continuum imaging: its prescription and its image.

:func:`resolve_continuum_primary_beam` gives the beam of a telescope. ``"airy"``,
the default, is the obscured Airy disk that cube imaging uses too.
``"casa_airy"`` is the beam image of CASA's ``PBMath1DAiry``
(:func:`~astroviper.processing_functions.antenna_beams.airy_disk.casa_airy_beam_image_response`),
which inverts the blockage; it is for comparisons with CASA only. EVLA beam
polynomials are not implemented here.
"""

from __future__ import annotations

import time

import numpy as np

from astroviper.processing_functions.antenna_beams.airy_disk import (
    casa_airy_beam_image_response,
)
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    symmetric_beam_image,
)
from astroviper.utils.param_docs import shares_param_docs

# Blockage diameter (m) of the VLA antennas in CASA's PBMath.
_VLA_BLOCKAGE_DIAMETER = 2.36

# Bands (GHz) for which CASA's PBMath::whichCommonPBtoUse has a VLA beam.
_CASA_VLA_BANDS = (
    (0, 0.1),
    (0.2, 0.4),
    (1, 2),
    (4, 7),
    (7, 11),
    (11, 19),
    (19, 35),
    (35, 55),
)


@shares_param_docs
def resolve_continuum_primary_beam(image_params, antenna_xds):
    """Resolve a beam prescription without changing user parameters or metadata.

    The dish and blockage diameters depend on the telescope and not on the beam
    model, so that ``"airy"`` and ``"casa_airy"`` differ in their pattern only.
    ALMA antennas have the effective diameters of
    :data:`~astroviper.processing_functions.antenna_beams.beam_models.AIRY_DISK_MODELS`,
    which cube imaging uses: the taper of the illumination makes their beam wider
    than that of a uniform aperture of the physical dish.

    ``"casa_airy"`` has CASA's exception for the VLA: at a reference frequency
    outside CASA's bands the aperture is that of ``VLA_NVSS``. The band is
    selected at the Taylor reference frequency, so that the order of the channels
    cannot change the prescription (CASA's ``makePBImage`` selects it from the
    first image channel). Resolve once before partitioning, so that every task
    uses the same prescription.

    ``docs/processing_functions_tutorials/imaging/cube_single_field_primary_beam.ipynb``
    compares the two patterns.

    Parameters
    ----------
    image_params : dict
        Primary-beam configuration. ``primary_beam_model`` is ``"airy"`` (default),
        the obscured Airy disk, or ``"casa_airy"``, the beam of ``tclean``.
        ``list_dish_diameters`` and ``list_blockage_diameters`` contain metres;
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz; and
        ``primary_beam_ipower`` is the voltage-pattern exponent (default 2, the
        power beam). Explicit values take precedence over telescope inference.
    antenna_xds : xarray.Dataset
        Antenna metadata with physical diameters and telescope identification.

    Returns
    -------
    dict
        Copied parameters with the beam model and the aperture diameters.
        Explicit parameters are kept. Without them the diameters (dish,
        blockage) in metres are 10.7 and 0.75 for the ALMA 12 m antennas, 6.25
        and 0.75 for the 7 m antennas, the physical dish and 2.36 for the VLA
        and the EVLA, and the physical dish and 0.75 for another telescope.

    Raises
    ------
    ValueError
        If the beam model is invalid, or an ALMA antenna has a physical dish
        diameter other than 12 m or 7 m.
    KeyError
        If antenna dish-diameter metadata is absent and no explicit effective
        diameter is supplied.
    NotImplementedError
        If the antennas have more than one or a nonpositive physical dish
        diameter and no explicit effective diameter is supplied.
    """
    from astroviper.processing_functions.imaging.config_check.primary_beam import (
        check_continuum_primary_beam,
    )

    check_continuum_primary_beam(image_params)
    params = dict(image_params)
    casa = params.setdefault("primary_beam_model", "airy") == "casa_airy"
    if "telescope_name" in antenna_xds:
        names = {
            str(name).strip().upper()
            for name in antenna_xds.telescope_name.values.ravel()
        }
    else:
        names = {
            str(antenna_xds.attrs.get("overall_telescope_name", "")).strip().upper()
        }
    is_alma = bool(names) and names.issubset({"ALMA", "ACA", "ALMASD"})
    is_vla = bool(names) and all(name.startswith(("VLA", "EVLA")) for name in names)
    is_casa_vla = casa and is_vla and all(name.startswith("VLA") for name in names)
    is_casa_nvss = is_casa_vla and not _in_casa_vla_band(params)

    diameter_name = "ANTENNA_DISH_DIAMETER"
    physical = None
    if diameter_name in antenna_xds:
        values = np.asarray(antenna_xds[diameter_name].values, dtype=float)
        diameters = np.unique(values[np.isfinite(values)])
        if diameters.size == 1:
            physical = float(diameters[0])
    if params.get("list_dish_diameters") is None:
        if diameter_name not in antenna_xds:
            raise KeyError(
                f"Continuum primary-beam construction requires {diameter_name}."
            )
        if physical is None or physical <= 0:
            raise NotImplementedError(
                "Continuum primary beams require one common positive antenna dish diameter."
            )
        effective = physical
        if is_alma:
            if np.isclose(physical, 12.0):
                effective = airy_disk_model("alma")["dish_diameter"]
            elif np.isclose(physical, 7.0):
                effective = airy_disk_model("aca")["dish_diameter"]
            else:
                raise ValueError(
                    "ALMA primary beams require a 12-m or 7-m aperture, or an "
                    f"explicit effective diameter; {diameter_name} is {physical} m."
                )
        if is_casa_vla:
            effective = 24.5 if is_casa_nvss else 25.0
        params["list_dish_diameters"] = [effective]
    if params.get("list_blockage_diameters") is None:
        blockage = _VLA_BLOCKAGE_DIAMETER if is_vla else 0.75
        params["list_blockage_diameters"] = [0.0 if is_casa_nvss else blockage]
    if casa:
        if is_casa_vla:
            table = "vla_nvss"
        elif physical is not None and np.isclose(physical, 7.0):
            table = "aca"
        else:
            table = "alma"
        params.setdefault("primary_beam_max_radius_1ghz", _casa_table_radius(table))
    return params


def _in_casa_vla_band(image_params):
    """Whether CASA has a VLA beam for the band of the reference frequency.

    Without a reference frequency the mean of the image channels is used.
    """
    reference_frequency = image_params.get("reference_frequency")
    if reference_frequency is None:
        reference_frequency = np.mean(image_params["frequency_coords"])
    frequency_ghz = float(reference_frequency) / 1e9
    return any(lower < frequency_ghz < upper for lower, upper in _CASA_VLA_BANDS)


def continuum_primary_beam_image(
    image_params,
    l,  # noqa: E741
    m,
    frequency,
    dtype=np.float64,
):
    """The primary beam that the image parameters prescribe, on the pixels of an image.

    Parameters
    ----------
    image_params : dict
        ``primary_beam_model``, ``"airy"`` (default) or ``"casa_airy"``;
        ``list_dish_diameters`` and ``list_blockage_diameters`` in metres, of which
        the first is used (defaults 10.7 and 0.75, the ALMA 12 m antennas);
        ``primary_beam_ipower``, the exponent of the voltage pattern (default 2, the
        power beam); and, for ``"casa_airy"``, ``primary_beam_max_radius_1ghz`` in
        radians (default that of the ALMA 12 m antennas).
    l, m : numpy.ndarray, [n_l] and [n_m], radians
        Image axes.
    frequency : array_like, [n_frequency], Hz
    dtype : numpy.dtype, optional
        Float type of the image. Default float64.

    Returns
    -------
    numpy.ndarray, [n_frequency, n_l, n_m]

    Raises
    ------
    ValueError
        If ``primary_beam_model`` is neither ``"airy"`` nor ``"casa_airy"``.
    """
    dish_diameter, blockage_diameter = continuum_aperture(image_params)
    ipower = image_params.get("primary_beam_ipower", 2)
    model = image_params.get("primary_beam_model", "airy")
    if model == "airy":
        return symmetric_beam_image(
            {
                "func": "airy",
                "dish_diameter": dish_diameter,
                "blockage_diameter": blockage_diameter,
                "max_rad_1GHz": None,
            },
            l,
            m,
            frequency,
            ipower,
            dtype,
        )
    if model != "casa_airy":
        raise ValueError(
            f"primary_beam_model must be 'airy' or 'casa_airy', not {model!r}."
        )
    image = np.empty((len(frequency), len(l), len(m)), dtype=dtype)
    for plane, channel_frequency in zip(image, frequency, strict=True):
        plane[...] = casa_airy_beam_image_response(
            l[:, None],
            m[None, :],
            channel_frequency,
            dish_diameter,
            blockage_diameter,
            image_params.get(
                "primary_beam_max_radius_1ghz", _casa_table_radius("alma")
            ),
            ipower,
        )
    return image


def _casa_table_radius(name):
    """Radius (rad at 1 GHz) of CASA's beam table for an Airy disk model."""
    return airy_disk_model(name, func="casa_airy")["max_rad_1GHz"]


def continuum_aperture(image_params):
    """Dish and blockage diameter (m) of the one antenna response of a single field."""
    dish_diameters = image_params.get("list_dish_diameters")
    blockage_diameters = image_params.get("list_blockage_diameters")
    return (
        10.7 if dish_diameters is None else float(dish_diameters[0]),
        0.75 if blockage_diameters is None else float(blockage_diameters[0]),
    )


def continuum_primary_beam_attrs(image_params):
    """Attributes that record the beam of a continuum image."""
    dish_diameter, blockage_diameter = continuum_aperture(image_params)
    return {
        "method": "airy_disk",
        "beam_model": image_params.get("primary_beam_model", "airy"),
        "dish_diameters_m": [dish_diameter],
        "blockage_diameters_m": [blockage_diameter],
    }


@shares_param_docs
def make_continuum_primary_beam_single_field(
    img_xds,
    image_params,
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
    image_params : dict
        The beam: ``primary_beam_model``, ``"airy"`` (default) or ``"casa_airy"``;
        ``list_dish_diameters`` and ``list_blockage_diameters`` in metres, of which
        the first is used (defaults 10.7 and 0.75, the ALMA 12 m antennas);
        ``primary_beam_ipower``, the exponent of the voltage pattern (default 2, the
        power beam); and, for ``"casa_airy"``, ``primary_beam_max_radius_1ghz``, the
        support radius in radians at 1 GHz, which scales inversely with frequency.
        The driver resolves these from the telescope metadata
        (:func:`~astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam.resolve_continuum_primary_beam`).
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
    continuum_primary_beam_image
    astroviper.processing_functions.imaging.primary_beam.make_primary_beam.make_primary_beam_single_field
    """
    import pandas as pd

    from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
        add_primary_beam,
        has_primary_beam,
    )

    if has_primary_beam(img_xds, image_data_group_in_name):
        return pd.DataFrame({"T_primary_beam": [0.0]})

    start = time.time()
    add_primary_beam(
        img_xds,
        continuum_primary_beam_image(
            image_params,
            img_xds.l.values,
            img_xds.m.values,
            img_xds.frequency.values,
            float_dtype,
        ),
        continuum_primary_beam_attrs(image_params),
        image_data_group_in_name,
        image_data_group_out_name,
    )
    return pd.DataFrame({"T_primary_beam": [time.time() - start]})
