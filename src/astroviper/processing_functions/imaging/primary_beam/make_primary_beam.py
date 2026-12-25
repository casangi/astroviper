"""Single-field primary-beam prescriptions and image products."""

import functools
import time

import numpy as np

from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def make_primary_beam_single_field(
    img_xds,
    beam_model,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    ipower=2,
    float_dtype=np.float64,
):
    """Add an azimuthally symmetric primary beam to a single-field image dataset.

    The primary beam is the **power** pattern of the antenna, the square of the
    voltage pattern that the simulator applies to visibilities for the same beam
    model. It is evaluated per channel by
    :func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_image`
    and is zero beyond ``max_rad_1GHz / (frequency / 1 GHz)`` when the model has a
    cut. All polarizations share one beam. If the data group already has a
    ``primary_beam`` entry the function does nothing.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with ``time``, ``frequency``, ``polarization``, ``l`` and
        ``m`` coordinates. Changed in place: ``PRIMARY_BEAM`` is added, unless
        it already exists.
    beam_model : dict or xarray.Dataset
        Analytic (dict) or beam-polynomial (dataset) antenna beam model
        (:mod:`astroviper.processing_functions.antenna_beams.beam_models`).
        ``airy_disk_model("alma", func="casa_airy")`` gives the ``.pb`` image of
        ``tclean`` to single precision.
    image_data_group_in_name : str, optional
        Image data group whose existing entries are carried into the output
        group. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Name of the data group under which ``PRIMARY_BEAM`` is registered.
        Default ``"residual"``.
    ipower : int, optional
        Voltage-pattern exponent: ``1`` returns voltage and ``2`` returns the
        power primary beam. Defaults to ``2``.
    float_dtype : numpy.dtype, optional
        Floating-point precision for the primary beam. Defaults to
        ``numpy.float64``.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_primary_beam`` column.

    See Also
    --------
    resolve_primary_beam_model
    astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam.make_continuum_primary_beam_single_field
    """
    import pandas as pd

    from astroviper.processing_functions.antenna_beams.symmetric_beams import (
        symmetric_beam_image,
    )

    if has_primary_beam(img_xds, image_data_group_in_name):
        return pd.DataFrame({"T_primary_beam": [0.0]})

    start = time.time()
    beam_model = resolve_primary_beam_model({"beam_model": beam_model})
    add_primary_beam(
        img_xds,
        symmetric_beam_image(
            beam_model,
            img_xds.l.values,
            img_xds.m.values,
            img_xds.frequency.values,
            ipower,
            float_dtype,
        ),
        primary_beam_attrs(beam_model),
        image_data_group_in_name,
        image_data_group_out_name,
    )
    return pd.DataFrame({"T_primary_beam": [time.time() - start]})


def primary_beam_attrs(beam_model):
    """Image metadata for a resolved analytic or polynomial beam."""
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


def has_primary_beam(img_xds, image_data_group_name):
    """Whether an image data group has a ``primary_beam`` entry."""
    return bool(img_xds.attrs["data_groups"][image_data_group_name].get("primary_beam"))


def add_primary_beam(
    img_xds,
    beam_image,
    attrs,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
):
    """Write ``PRIMARY_BEAM`` and register it in a data group.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Changed in place: ``PRIMARY_BEAM`` (``time, frequency, polarization, l,
        m``) is added, a read-only view that repeats ``beam_image`` over time and
        polarization.
    beam_image : numpy.ndarray, [n_frequency, n_l, n_m]
        Primary beam. Not copied.
    attrs : dict
        Attributes of the variable beside its ``type``. ``method`` tells
        :func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`
        that the beam is the same in every polarization basis.
    image_data_group_in_name, image_data_group_out_name : str, optional
        Data group whose entries are carried over and data group that gets the
        ``primary_beam`` role.
    """
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"primary_beam": "PRIMARY_BEAM"},
        overwrite=False,
    )
    dims = ("time", "frequency", "polarization", "l", "m")
    img_xds["PRIMARY_BEAM"] = (
        dims,
        np.broadcast_to(
            beam_image[None, :, None, :, :], [img_xds.sizes[dim] for dim in dims]
        ),
        {"type": "primary_beam", **attrs},
    )
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=image_data_group_out,
        description="Added primary beam to data group.",
    )


@functools.cache
def _evla_beam_polynomial_coefficients():
    from astroviper.processing_functions.antenna_beams.beam_models import (
        read_beam_polynomial_coefficients,
    )

    return read_beam_polynomial_coefficients("EVLA_")


def complete_primary_beam_params(primary_beam_params, ps_xdt):
    """``primary_beam_params`` with the diameters of the antennas of the data.

    A diameter that the user does not give is looked up with
    :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`.
    A driver calls this once, so that all tasks use the same beam.

    Parameters
    ----------
    primary_beam_params : dict or None
        As for :func:`resolve_primary_beam_model`, or without the diameters.
    ps_xdt : xarray.DataTree
        Processing set. Its antennas are read only if a diameter is necessary.

    Returns
    -------
    dict
        A new dictionary for :func:`resolve_primary_beam_model`.

    Raises
    ------
    KeyError
        If a diameter is necessary and a Measurement Set has no ``antenna_xds``,
        or as ``airy_disk_diameters``.
    ValueError
        If the beam is invalid, or as ``airy_disk_diameters``.
    """
    from astroviper.processing_functions.antenna_beams.beam_models import (
        airy_disk_diameters,
    )
    from astroviper.processing_functions.imaging.config_check.primary_beam import (
        check_cube_primary_beam,
    )

    check_cube_primary_beam(primary_beam_params)
    params = {} if primary_beam_params is None else dict(primary_beam_params)
    names = ("effective_dish_diameter", "blockage_diameter")
    if "telescope" in params or "beam_model" in params or set(names) <= set(params):
        return params
    if any("antenna_xds" not in ms_xdt.children for ms_xdt in ps_xdt.values()):
        raise KeyError(
            "The processing set has no antenna_xds to look up the primary beam from: "
            "give effective_dish_diameter and blockage_diameter, a telescope or a "
            "beam_model in primary_beam_params."
        )
    diameters = airy_disk_diameters(ps_xdt.xr_ps.get_combined_antenna_xds())
    params = {**dict(zip(names, diameters, strict=True)), **params}
    check_cube_primary_beam(params)
    return params


def resolve_primary_beam_model(primary_beam_params):
    """The antenna beam model that ``primary_beam_params`` names.

    Parameters
    ----------
    primary_beam_params : dict
        ``beam_model`` (an analytic dict or a beam-polynomial dataset, as
        ``beam_models`` of the simulator takes it; alone), or the numbers
        ``effective_dish_diameter`` and ``blockage_diameter`` (metres) of the
        textbook Airy disk and ``max_rad_1GHz`` (radians, or ``None``, the
        default, for no cut). ``telescope`` gives the numbers that are left out:
        it is a key of :data:`astroviper.processing_functions.antenna_beams.beam_models.AIRY_DISK_MODELS`,
        which names ``airy_disk_model(telescope)``, or ``"vla"``, which names
        ``read_beam_polynomial_coefficients("EVLA_")``, the EVLA beam polynomial
        at the exact radius. ``"vla"`` refuses the diameters and needs a cut.
        :func:`complete_primary_beam_params` adds the diameters of the antennas
        of the data.

    Returns
    -------
    dict or xarray.Dataset
        The beam model, a new object.

    Raises
    ------
    ValueError
        For a missing diameter, an unknown key or telescope, ``beam_model`` with
        another key, an aperture (Zernike) ``beam_model``, a dish or blockage
        diameter or no cut given with ``"vla"``, or a beam that is not physical.
    TypeError
        For a ``beam_model`` that is not a beam model.
    """
    from astroviper.processing_functions.antenna_beams.beam_models import (
        airy_disk_model,
        normalize_beam_model_dict,
    )
    from astroviper.processing_functions.imaging.config_check.primary_beam import (
        check_cube_primary_beam,
    )

    check_cube_primary_beam(primary_beam_params)
    params = {} if primary_beam_params is None else primary_beam_params
    if "beam_model" in params:
        import xarray as xr

        model = params["beam_model"]
        return (
            model if isinstance(model, xr.Dataset) else normalize_beam_model_dict(model)
        )
    telescope = params.get("telescope")
    if telescope is not None and telescope.lower() == "vla":
        model = _evla_beam_polynomial_coefficients()
        max_rad = params.get("max_rad_1GHz", model.attrs["max_rad_1GHz"])
        return model.assign_attrs(max_rad_1GHz=float(max_rad))
    model = {} if telescope is None else airy_disk_model(telescope)
    dish = params.get("effective_dish_diameter", model.get("dish_diameter"))
    blockage = params.get("blockage_diameter", model.get("blockage_diameter"))
    if dish is None or blockage is None:
        raise ValueError(
            "primary_beam_params needs effective_dish_diameter and "
            f"blockage_diameter, a telescope or a beam_model, not {dict(params)}; "
            "complete_primary_beam_params adds the diameters of the antennas."
        )
    max_rad = params.get("max_rad_1GHz")
    return {
        "func": "airy",
        "dish_diameter": float(dish),
        "blockage_diameter": float(blockage),
        "max_rad_1GHz": None if max_rad is None else float(max_rad),
    }
