"""Primary-beam creation for the single-field cube imager."""

import functools

from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def make_primary_beam_single_field(
    img_xds,
    image_params,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    list_dish_diameters=None,
    list_blockage_diameters=None,
    max_rad_1GHz=None,
    ipower=2,
    float_dtype=None,
    beam_model=None,
):
    """Add an azimuthally-symmetric primary beam to a single-field image dataset.

    Follows the CASA definition: the primary beam is the **power** sensitivity
    pattern of the antenna, the square of the absolute value of the voltage
    pattern (``P = |V| ** 2``).  The beam is an antenna beam model of the
    simulator, evaluated per frequency channel with
    :func:`~astroviper.processing_functions.simulation.antenna_beams.symmetric_beam_response`
    -- the function whose voltage pattern
    :func:`~astroviper.processing_functions.simulation.antenna_beams.sample_jones`
    applies to simulated visibilities -- so it is zero beyond
    ``max_rad_1GHz / (frequency / 1 GHz)`` when the model has a cut, as CASA's
    ``.pb`` image.  By default it is the textbook obscured Airy pattern
    (:func:`~astroviper.processing_functions.imaging.primary_beam.airy_disk.airy_disk_response`)
    without a cut, interpolated linearly from a table along one radius with
    spacing :data:`AIRY_TABLE_STEP` in ``r = rho k D / 2`` (within 1e-9 of
    it); ``beam_model`` gives another (the CASA ``PBMath1DAiry``
    compatible one, ``func="casa_airy"``, matching the ``.pb`` image of
    ``tclean`` to float32 precision, or the EVLA beam polynomial).  It is
    written as the ``PRIMARY_BEAM``
    data variable, registered under ``image_data_group_out_name``, and
    broadcast across polarization (a single antenna beam is assumed).

    The beam is created in whatever polarization basis ``img_xds`` currently
    carries; because ``PRIMARY_BEAM`` is stamped with ``method="airy_disk"``
    (or ``"beam_polynomial"`` or ``"uniform"``) it is skipped by
    :func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`,
    so it is invariant to a later basis change.  If the data group already has a
    ``primary_beam`` entry the function is a no-op.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with ``time``, ``frequency``, ``polarization``, ``l`` and
        ``m`` coordinates. Modified in place.
    image_params : dict
        Image geometry. Must contain ``"image_size"`` (``(nx, ny)``) and
        ``"cell_size"`` (l, m cell sizes in radians). The image centre is derived
        internally as ``image_size // 2``; the supplied dictionary is not mutated.
    image_data_group_in_name : str, optional
        Image data group whose existing entries are carried into the output
        group. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Name of the data group under which ``PRIMARY_BEAM`` is registered.
        Default ``"residual"``.
    list_dish_diameters : array-like of float, optional
        Antenna dish diameters in metres. Defaults to ``numpy.array([10.7])``,
        the effective ALMA 12 m diameter used by the reference imaging tests.
    list_blockage_diameters : array-like of float, optional
        Sub-reflector blockage diameters in metres. Defaults to
        ``numpy.array([0.75])``.
    max_rad_1GHz : float, optional
        Radius at 1 GHz in radians (scaled to the observing frequency) beyond
        which the beam is zero.  Default ``None``, no cut.
    ipower : int, optional
        Voltage-pattern exponent: ``1`` returns voltage and ``2`` returns the
        power primary beam. Defaults to ``2``.
    float_dtype : numpy.dtype, optional
        Floating-point precision for the primary beam. Defaults to
        ``numpy.float64``.
    beam_model : dict or xarray.Dataset, optional
        Analytic (dict) or beam-polynomial (dataset) antenna beam model, as
        ``beam_models`` of the simulator takes it
        (:mod:`astroviper.utils.beam_models`), evaluated instead of the Airy
        disk (:func:`pack_primary_beam_model`); ``list_dish_diameters``,
        ``list_blockage_diameters`` and ``max_rad_1GHz`` are then not used.

    Returns
    -------
    img_xds : xarray.Dataset
        The input dataset with ``PRIMARY_BEAM`` added (or unchanged if it
        already existed).
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_primary_beam`` column.

    See Also
    --------
    astroviper.processing_functions.simulation.antenna_beams.symmetric_beam_response
    astroviper.processing_functions.imaging.make_point_spread_function.make_point_spread_function_single_field
    astroviper.processing_functions.imaging.correct_sky_by_primary_beam.correct_sky_by_primary_beam
    """
    import time

    import numpy as np
    import pandas as pd
    import xarray as xr

    from astroviper.utils.beam_models import airy_disk_model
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

    image_data_group_in, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"primary_beam": "PRIMARY_BEAM"},
        overwrite=False,
    )

    if beam_model is None:
        beam_model = airy_disk_model("alma")
        if list_dish_diameters is not None:
            beam_model["dish_diameter"] = float(np.asarray(list_dish_diameters)[0])
        if list_blockage_diameters is not None:
            beam_model["blockage_diameter"] = float(
                np.asarray(list_blockage_diameters)[0]
            )
        beam_model["max_rad_1GHz"] = max_rad_1GHz
    frequency = img_xds.frequency.values
    packed_model = pack_primary_beam_model(beam_model, frequency)
    if packed_model["kind"] == "polynomial":
        method = "beam_polynomial"
    elif packed_model["func"] == "none":
        method = "uniform"
    else:
        method = "airy_disk"

    # Evaluate the beam on the image's (l, m) grid one channel at a time, then
    # broadcast over polarization and add a leading time axis.
    pb = None
    beam_planes = iter_primary_beam_planes(
        packed_model, img_xds.l.values, img_xds.m.values, frequency, ipower
    )
    for i_chan in range(frequency.size):
        response = next(beam_planes)
        if pb is None:
            pb = np.empty((frequency.size, *response.shape), dtype=float_dtype)
        pb[i_chan] = response
        del response
    del beam_planes
    img_xds["PRIMARY_BEAM"] = xr.DataArray(
        np.tile(pb[None, :, None, :, :], (1, 1, img_xds.sizes["polarization"], 1, 1)),
        dims=("time", "frequency", "polarization", "l", "m"),
    )
    img_xds["PRIMARY_BEAM"].attrs["type"] = "primary_beam"
    img_xds["PRIMARY_BEAM"].attrs["method"] = method

    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=image_data_group_out,
        description="Added primary beam to data group.",
    )

    return img_xds, pd.DataFrame({"T_primary_beam": [time.time() - start]})


def iter_primary_beam_planes(packed_model, l_axis, m_axis, frequencies, ipower):
    """Yield one channel's beam on the image direction cosines at a time.

    Cube and continuum imaging use the same radial interpolation, frequency
    selection and support for each plane, independent of channel partitioning.

    Parameters
    ----------
    packed_model : dict
        Beam from :func:`pack_primary_beam_model`, packed for these frequencies.
    l_axis, m_axis : numpy.ndarray
        Image direction cosines in radians.
    frequencies : array-like
        Channel centres in Hz.
    ipower : int
        Voltage-pattern exponent; 2 gives the power beam.

    Yields
    ------
    numpy.ndarray
        A beam plane in (l, m) order.
    """
    import numpy as np

    from astroviper.processing_functions.simulation.antenna_beams import (
        symmetric_beam_response,
    )

    l_grid = l_axis[:, None]
    m_grid = m_axis[None, :]
    if packed_model["kind"] == "analytic" and packed_model["func"] == "airy":
        radius = np.sqrt(l_grid**2 + m_grid**2)
        for frequency in frequencies:
            yield _radial_airy_response(packed_model, radius, frequency, ipower)
    else:
        for frequency in frequencies:
            yield symmetric_beam_response(
                packed_model, l_grid, m_grid, frequency, ipower
            )


# Spacing of the radial Airy table in the argument ``r = rho k D / 2``: linear
# interpolation errs by at most AIRY_TABLE_STEP**2 / 8 times the curvature.
AIRY_TABLE_STEP = 1e-4


def _radial_airy_response(packed_model, radius, frequency, ipower):
    """``symmetric_beam_response`` of an ``"airy"`` model at the angular radii
    ``radius`` (radians), interpolated from a table along one radius."""
    import numpy as np

    from astroviper.processing_functions.imaging.primary_beam.airy_disk import (
        SPEED_OF_LIGHT,
        airy_disk_response,
    )

    r_per_radian = np.pi * frequency * packed_model["dish_diameter"] / SPEED_OF_LIGHT
    radius_max = float(radius.max())
    if radius_max == 0.0:
        return np.ones_like(radius)
    n_table = int(np.ceil(radius_max * r_per_radian / AIRY_TABLE_STEP)) + 2
    table = airy_disk_response(
        np.linspace(0.0, radius_max, n_table),
        0.0,
        frequency,
        packed_model["dish_diameter"],
        packed_model["blockage_diameter"],
        ipower,
    )
    # Evenly spaced table: the index is arithmetic, not a search.
    position = radius * ((n_table - 1) / radius_max)
    index = np.minimum(position.astype(np.intp), n_table - 2)
    position -= index
    response = np.take(np.diff(table), index)
    response *= position
    response += np.take(table, index)
    response[radius >= packed_model["max_rad_1GHz"] / (frequency / 1e9)] = 0.0
    return response


def pack_primary_beam_model(beam_model, frequency):
    """The packed antenna beam model the primary beam is evaluated with.

    The model as
    :func:`~astroviper.processing_functions.simulation.antenna_beams.evaluate_beam_models`
    gives it to the simulator (a beam polynomial reduced to the row
    :func:`~astroviper.utils.beam_models.beam_polynomial_coefficient_index`
    picks at each frequency), packed.

    Parameters
    ----------
    beam_model : dict or xarray.Dataset
        Analytic or beam-polynomial antenna beam model.
    frequency : array_like
        Frequencies (Hz).

    Returns
    -------
    dict
        One element of
        :func:`~astroviper.processing_functions.simulation.antenna_beams.pack_beam_models`.

    Raises
    ------
    ValueError
        For another kind of model or a beam that is not physical.
    """
    import numpy as np

    from astroviper.processing_functions.simulation.antenna_beams import (
        evaluate_beam_models,
        pack_beam_models,
    )

    # time, phase centre and site are only used for Zernike models
    evaluated, _ = evaluate_beam_models(
        [_checked_primary_beam_model(beam_model)],
        np.zeros(1),
        np.atleast_1d(np.asarray(frequency, dtype=np.float64)),
        np.zeros((1, 2)),
        np.zeros(3),
    )
    return pack_beam_models(evaluated)[0]


def _checked_primary_beam_model(beam_model):
    from astroviper.processing_functions.imaging.config_check._primary_beam import (
        check_cube_primary_beam,
    )
    from astroviper.processing_functions.simulation.antenna_beams import (
        normalize_beam_model,
    )

    check_cube_primary_beam({"beam_model": beam_model})
    return normalize_beam_model(beam_model)


@functools.cache
def _evla_beam_polynomial_coefficients():
    from astroviper.utils.beam_models import read_beam_polynomial_coefficients

    return read_beam_polynomial_coefficients("EVLA_")


PRIMARY_BEAM_PARAMS_KEYS = (
    "telescope",
    "effective_dish_diameter",
    "blockage_diameter",
    "max_rad_1GHz",
    "beam_model",
)


def resolve_primary_beam_params(primary_beam_params=None):
    """Keyword arguments of :func:`make_primary_beam_single_field` for ``primary_beam_params``.

    Parameters
    ----------
    primary_beam_params : dict, optional
        ``beam_model`` (an analytic dict or a beam-polynomial dataset, as
        ``beam_models`` of the simulator takes it; alone), or ``telescope``
        (a key of :data:`astroviper.utils.beam_models.AIRY_DISK_MODELS`,
        default ``"alma"``, which names ``airy_disk_model(telescope)``, the
        textbook Airy disk without a cut; ``"vla"`` names
        ``read_beam_polynomial_coefficients("EVLA_")``, the EVLA beam
        polynomial at the exact radius) and the numbers
        ``effective_dish_diameter``, ``blockage_diameter`` (metres; refused for
        ``"vla"``) and ``max_rad_1GHz`` (radians, or ``None`` for no cut;
        ``"vla"`` needs one), which override the telescope model's values.

    Returns
    -------
    dict
        ``{}`` for ``None`` (the function's ALMA defaults), else
        ``beam_model``.

    Raises
    ------
    ValueError
        For an unknown key or telescope, ``beam_model`` with another key, a
        Zernike aperture or Jones image ``beam_model``, a dish or blockage
        diameter or no cut given with ``"vla"``, or a beam that is not physical.
    TypeError
        For a ``beam_model`` that is not a beam model.
    """
    from astroviper.processing_functions.imaging.config_check._primary_beam import (
        check_cube_primary_beam,
    )
    from astroviper.utils.beam_models import airy_disk_model

    check_cube_primary_beam(primary_beam_params)

    if primary_beam_params is None:
        return {}
    if "beam_model" in primary_beam_params:
        from astroviper.processing_functions.simulation.antenna_beams import (
            normalize_beam_model,
        )

        return {"beam_model": normalize_beam_model(primary_beam_params["beam_model"])}
    telescope = str(primary_beam_params.get("telescope", "alma"))
    if telescope.lower() == "vla":
        model = _evla_beam_polynomial_coefficients()
        max_rad = primary_beam_params.get("max_rad_1GHz", model.attrs["max_rad_1GHz"])
        return {"beam_model": model.assign_attrs(max_rad_1GHz=float(max_rad))}
    model = airy_disk_model(telescope)
    dish = float(
        primary_beam_params.get("effective_dish_diameter", model["dish_diameter"])
    )
    blockage = float(
        primary_beam_params.get("blockage_diameter", model["blockage_diameter"])
    )
    max_rad = primary_beam_params.get("max_rad_1GHz", model["max_rad_1GHz"])
    if max_rad is not None:
        max_rad = float(max_rad)
    return {
        "beam_model": {
            **model,
            "dish_diameter": dish,
            "blockage_diameter": blockage,
            "max_rad_1GHz": max_rad,
        }
    }
