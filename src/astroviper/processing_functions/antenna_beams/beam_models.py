"""Antenna beam models of the simulator and of the primary beams.

Three kinds of **antenna (voltage) beam models** are understood by the simulator
(``astroviper.processing_functions.antenna_beams.jones_beams``):

1. **Analytic** — a dict ``{"func": "casa_airy" | "airy" | "none",
   "dish_diameter": m, "blockage_diameter": m, "max_rad_1GHz": rad}``.
   ``max_rad_1GHz`` is the radius (at 1 GHz) beyond which the beam is zero;
   ``None`` is no cut (only for ``"airy"``; ``"casa_airy"`` needs its table radius).
   ``func`` is ``"airy"`` and ``blockage_diameter`` is 0 when they are not given.
   :func:`airy_disk_diameters` looks up the diameters for the antennas of a
   Measurement Set in :data:`AIRY_DISK_DIAMETERS`.
   :data:`AIRY_DISK_MODELS` are textbook obscured Airy disks without a cut;
   :func:`airy_disk_model` with ``func="casa_airy"`` gives CASA's
   ``PBMath1DAiry`` with the ``PBMath`` table radius.
2. **Aperture (Zernike) polynomial coefficients** — the ``xr.Dataset`` of one
   model of an ``.arm.zarr`` store, XRADIO's antenna response models
   (:func:`~astroviper.utils.io.antenna_response_model.load_antenna_response_model`).
   It holds the full Jones matrix, which turns with the parallactic angle of
   the antenna (:mod:`astroviper.processing_functions.antenna_beams.aperture_models`).
3. **Beam polynomial coefficients** — an ``xr.Dataset`` with
   ``BPC[frequency, polarization, coefficient]``: CASA ``PBMath1DPoly``-style
   1-D power-beam polynomials in ``r`` (rad at 1 GHz), e.g. the EVLA models;
   :func:`beam_polynomial_coefficient_index` picks the row CASA uses at a
   frequency.  They are evaluated at the exact radius ``|lm|``, or, with an
   ``n_sample`` attr, at the radius of CASA's lookup table of ``n_sample``
   radii out to ``max_rad_1GHz``.
"""

from __future__ import annotations

import importlib.resources
import os
from datetime import date

import numpy as np
import xarray as xr

DEG_TO_RAD = np.pi / 180.0

# The taper of the illumination makes the beam of an ALMA antenna wider than that of
# a uniform disk of the dish, so the disk is smaller than the dish.
_ALMA_DISKS = {12.0: (10.7, 0.75), 7.0: (6.25, 0.75)}
# The blockage of a VLA antenna is its subreflector.
_VLA_DISKS = {25.0: (25.0, 2.36)}

# Dish and blockage diameters (metres) of the Airy disk of an antenna, by the name of
# the telescope and the physical dish diameter (metres). The optics of the ngVLA
# antennas are offset: they have no blockage.
AIRY_DISK_DIAMETERS: dict[str, dict[float, tuple[float, float]]] = {
    "ALMA": _ALMA_DISKS,
    "ACA": _ALMA_DISKS,
    "ALMASD": _ALMA_DISKS,
    "VLA": _VLA_DISKS,
    "EVLA": _VLA_DISKS,
    "NGVLA": {18.0: (18.0, 0.0), 6.0: (6.0, 0.0)},
}


def _airy_disk(diameters):
    """The textbook Airy disk of a dish and a blockage diameter, without a cut."""
    dish_diameter, blockage_diameter = diameters
    return {
        "func": "airy",
        "dish_diameter": dish_diameter,
        "blockage_diameter": blockage_diameter,
        "max_rad_1GHz": None,
    }


# Textbook Airy disks by the names that CASA's PBMath gives to its beams.
AIRY_DISK_MODELS: dict[str, dict] = {
    "vla_nvss": _airy_disk((24.5, 0.0)),
    "aca": _airy_disk(AIRY_DISK_DIAMETERS["ALMA"][7.0]),
    "alma": _airy_disk(AIRY_DISK_DIAMETERS["ALMA"][12.0]),
    "ngvla": _airy_disk(AIRY_DISK_DIAMETERS["NGVLA"][18.0]),
}

# CASA PBMath.cc max radii (degrees at 1 GHz) converted to radians.
_MAX_RAD_1GHZ_BY_TELESCOPE = {
    "evla": 0.8564 * DEG_TO_RAD,
    "vla": 0.8564 * DEG_TO_RAD,
    "vla_nvss": 0.8564 * DEG_TO_RAD,
    "ngvla": 1.5 * DEG_TO_RAD,
    "alma": 1.784 * DEG_TO_RAD,
    "aca": 3.568 * DEG_TO_RAD,
    "meerkat": 1.5 * DEG_TO_RAD,
}

# CASA PBMath.cc builds its EVLA beam polynomial (PBMath1DEVLA) with a 58 arcmin
# table at 1 GHz.
EVLA_BEAM_POLYNOMIAL_MAX_RAD_1GHZ = 58.0 / 60.0 * DEG_TO_RAD


def beam_model_directory() -> str:
    """Directory of the beam-polynomial files that AstroVIPER ships."""
    return str(
        importlib.resources.files("astroviper")
        / "data"
        / "simulation"
        / "beam_polynomial_coefficient_models"
    )


def list_beam_polynomial_coefficient_models() -> list[str]:
    """Names of the shipped beam-polynomial models (TXT basenames)."""
    files = os.listdir(beam_model_directory())
    return sorted(f[:-4] for f in files if f.endswith(".txt"))


def airy_disk_model(name: str, func: str | None = None) -> dict:
    """Copy of one of :data:`AIRY_DISK_MODELS` (``"vla_nvss"``, ``"aca"``, ``"alma"``, ``"ngvla"``).

    Parameters
    ----------
    name : str
    func : str, optional
        Override the beam function (``"casa_airy"``, ``"airy"`` or ``"none"``);
        any but ``"airy"`` is zero beyond CASA's ``PBMath`` table radius.
    """
    model = dict(AIRY_DISK_MODELS[name.lower()])
    if func is not None:
        model["func"] = func
    if model["func"] != "airy":
        model["max_rad_1GHz"] = _MAX_RAD_1GHZ_BY_TELESCOPE[name.lower()]
    return model


def telescope_names_of_antennas(antenna_xds) -> np.ndarray:
    """Upper-case name of the telescope of each antenna.

    Parameters
    ----------
    antenna_xds : xarray.Dataset
        Antennas of a Measurement Set. The names are its ``telescope_name``
        coordinate, or its attribute ``overall_telescope_name`` for all antennas.

    Returns
    -------
    numpy.ndarray of str, [n_antenna]
    """
    if "telescope_name" in antenna_xds:
        names = antenna_xds.telescope_name.values.ravel()
    else:
        names = [antenna_xds.attrs.get("overall_telescope_name", "")]
    names = np.array([str(name).strip().upper() for name in names])
    return np.broadcast_to(names, antenna_xds.sizes.get("antenna_name", names.size))


def airy_disk_diameters(antenna_xds) -> tuple[float, float]:
    """Dish and blockage diameter of the Airy disk of the antennas of an array.

    Cube and continuum imaging take the diameters of their primary beam from here
    when the user gives none. The diameters are those of
    :data:`AIRY_DISK_DIAMETERS` for the telescope and the physical dish diameter of
    the antennas.

    Parameters
    ----------
    antenna_xds : xarray.Dataset
        Antennas of a Measurement Set, with ``ANTENNA_DISH_DIAMETER`` in metres and
        the name of the telescope (:func:`telescope_names_of_antennas`).

    Returns
    -------
    dish_diameter, blockage_diameter : float
        Metres.

    Raises
    ------
    KeyError
        If ``antenna_xds`` has no ``ANTENNA_DISH_DIAMETER``.
    ValueError
        If there are no antennas, if an antenna is not in the table, or if the
        antennas have more than one Airy disk.
    """
    if "ANTENNA_DISH_DIAMETER" not in antenna_xds:
        raise KeyError(
            "The primary beam needs the ANTENNA_DISH_DIAMETER of the antennas, or "
            "its dish and blockage diameters as parameters."
        )
    dishes = np.asarray(antenna_xds.ANTENNA_DISH_DIAMETER.values, dtype=float).ravel()
    antennas = sorted(
        set(zip(telescope_names_of_antennas(antenna_xds), dishes, strict=True))
    )
    disks = set()
    for telescope, dish in antennas:
        disk = [
            diameters
            for physical, diameters in AIRY_DISK_DIAMETERS.get(telescope, {}).items()
            if np.isclose(physical, dish)
        ]
        if not disk:
            raise ValueError(
                f"There are no Airy disk diameters for the {dish} m antennas of "
                f"telescope {str(telescope)!r}: give the dish and blockage diameters "
                "of the primary beam."
            )
        disks.update(disk)
    if len(disks) != 1:
        raise ValueError(
            "One primary beam needs one kind of antenna, not "
            f"{[(str(telescope), float(dish)) for telescope, dish in antennas]} "
            "(telescope, dish diameter in m): give the dish and blockage diameters "
            "of the primary beam."
        )
    return disks.pop()


def normalize_beam_model_dict(model: dict) -> dict:
    """Return a copy of an analytic beam model with its defaults filled in."""
    out = dict(model)
    out.setdefault("func", "airy")
    out.setdefault("blockage_diameter", 0.0)
    for required in ("dish_diameter", "max_rad_1GHz"):
        if required not in out:
            raise ValueError(f"Analytic beam model is missing '{required}': {model}")
    if out["func"] in ("casa_airy", "none") and out["max_rad_1GHz"] is None:
        raise ValueError(f"A {out['func']!r} beam model needs max_rad_1GHz: {model}")
    return out


def _max_rad_for_telescope(telescope_name: str) -> float:
    try:
        return _MAX_RAD_1GHZ_BY_TELESCOPE[telescope_name.lower()]
    except KeyError:
        raise ValueError(
            f"No default max_rad_1GHz for telescope '{telescope_name}'; pass max_rad_1GHz explicitly."
        ) from None


def read_beam_polynomial_coefficients(
    model: str,
    dish_diameter: float = 25.0,
    max_rad_1GHz: float | None = None,
    telescope_name: str | None = None,
    max_coefficients: int = 5,
    polarization: str = "RR",
    n_sample: int | None = None,
) -> xr.Dataset:
    """Read a CASA ``PBMath1DPoly`` style coefficient text file (e.g. the EVLA bands).

    The file lists ``# Band definitions`` (``name start_Hz end_Hz``) followed by
    ``# Coefficients`` blocks ``coeffmap_p[freq_MHz]={c0, c1, ...};`` grouped per band.
    The power beam is ``sum_i c_i r^(2 i)``. In the file ``r`` is in arcmin scaled to
    1 GHz; the coefficients that this function returns are for ``r`` in radians.

    Parameters
    ----------
    model : str
        Shipped model name (see :func:`list_beam_polynomial_coefficient_models`,
        e.g. ``"EVLA_"``) or a path.
    dish_diameter : float
    max_rad_1GHz : float, optional
        Radians; default :data:`EVLA_BEAM_POLYNOMIAL_MAX_RAD_1GHZ` (CASA's
        ``PBMath1DEVLA``) for EVLA, else from the telescope name (CASA PBMath
        values).
    telescope_name : str, optional
    max_coefficients : int
    polarization : str
        Label of the single (unpolarised) polarization axis entry.
    n_sample : int, optional
        Evaluate the polynomial at the radius of CASA's lookup table of
        ``n_sample`` (at least 2) radii out to ``max_rad_1GHz`` (10000 in CASA), stored
        as the ``n_sample`` attr; ``None`` evaluates it at the exact radius.

    Returns
    -------
    xr.Dataset
        ``BPC[frequency, polarization, coefficient]`` (float64) with a ``band``
        coordinate along ``frequency``, and the attrs ``dish_diameter`` (m),
        ``max_rad_1GHz`` (rad), ``telescope_name``, ``model_file``,
        ``conversion_date`` and ``band_definitions`` (``[name, start_Hz,
        end_Hz]`` per band, in file order).
    """
    if n_sample is not None and int(n_sample) < 2:
        raise ValueError(
            f"n_sample must be None (exact radius) or at least 2; got {n_sample!r}"
        )
    path = model
    if not os.path.isfile(path):
        path = os.path.join(beam_model_directory(), model + ".txt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Unknown beam polynomial model {model!r}.")
    base = os.path.basename(path)
    if telescope_name is None:
        telescope_name = base.partition("_")[0]
    if max_rad_1GHz is None:
        max_rad_1GHz = (
            EVLA_BEAM_POLYNOMIAL_MAX_RAD_1GHZ
            if telescope_name.lower() == "evla"
            else _max_rad_for_telescope(telescope_name)
        )

    band_names: list[str] = []
    band_definitions: list[list] = []
    frequency, coefficients, bands = [], [], []
    mode = None
    band = None
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("# Band definitions"):
                mode = "band"
                continue
            if line.startswith("# Coefficients"):
                mode = "coef"
                continue
            if line.startswith("#"):
                continue
            if mode == "band":
                parts = line.split()
                band_names.append(parts[0])
                band_definitions.append([parts[0], float(parts[1]), float(parts[2])])
            elif mode == "coef":
                if line[0] in band_names and "{" not in line:
                    band = line[0]
                    continue
                freq_mhz = float(line[line.index("[") + 1 : line.index("]")])
                values = [
                    float(v)
                    for v in line[line.index("{") + 1 : line.index("}")].split(",")
                ]
                if len(values) > max_coefficients:
                    raise ValueError(
                        f"{path}: more than {max_coefficients} coefficients on line {line!r}"
                    )
                coef = np.zeros(max_coefficients)
                coef[: len(values)] = values
                frequency.append(freq_mhz * 1e6)
                coefficients.append(coef)
                bands.append(band)
    frequency = np.array(frequency)
    order = np.argsort(frequency, kind="stable")
    # From powers of arcmin, the unit of the file, to powers of radians.
    arcmin_per_radian = 60.0 / DEG_TO_RAD
    per_radian = arcmin_per_radian ** (2.0 * np.arange(max_coefficients))
    bpc = (np.array(coefficients)[order] * per_radian)[:, None, :]
    xds = xr.Dataset(
        {"BPC": (("frequency", "polarization", "coefficient"), bpc)},
        coords={
            "frequency": frequency[order],
            "polarization": [polarization],
            "coefficient": np.arange(max_coefficients),
            "band": ("frequency", np.array(bands, dtype=str)[order]),
        },
        attrs={
            "model_type": "beam_polynomial_coefficients",
            "model_file": base,
            "telescope_name": telescope_name,
            "conversion_date": str(date.today()),
            "dish_diameter": float(dish_diameter),
            "max_rad_1GHz": float(max_rad_1GHz),
            "band_definitions": band_definitions,
        },
    )
    if n_sample is not None:
        xds.attrs["n_sample"] = int(n_sample)
    xds.frequency.attrs.update({"units": "Hz", "type": "spectral_coord"})
    return xds


def beam_polynomial_coefficient_index(
    bpc_xds: xr.Dataset, frequency: np.ndarray
) -> np.ndarray:
    """Row of ``BPC`` that CASA ``PBMath1DEVLA`` uses at each frequency.

    The band of a frequency is the first of ``attrs["band_definitions"]`` (file
    order) with ``start < frequency < end``; the frequency is clamped to the
    first and last tabulated frequency of that band, and the nearest tabulated
    frequency is taken, an exact tie going to the higher one.  Without
    ``band_definitions``, or outside every band, the frequency is not clamped.
    Frequencies are compared in MHz, as in CASA.

    Parameters
    ----------
    bpc_xds : xr.Dataset
        Beam-polynomial model with ascending ``frequency``
        (:func:`read_beam_polynomial_coefficients`).
    frequency : np.ndarray, Hz

    Returns
    -------
    np.ndarray of int
        Index along ``frequency`` of ``bpc_xds``, shaped as ``frequency``.
    """
    table = np.asarray(bpc_xds.frequency.values, dtype=np.float64)
    frequency = np.asarray(frequency, dtype=np.float64)
    selection = frequency.copy()
    in_a_band = np.zeros(frequency.shape, dtype=bool)
    band_definitions = bpc_xds.attrs.get("band_definitions", [])
    band = bpc_xds.band.values if band_definitions else None
    for name, start, end in band_definitions:
        in_band = ~in_a_band & (start < frequency) & (frequency < end)
        tabulated = table[band == name]
        if tabulated.size:
            selection[in_band] = np.clip(
                frequency[in_band], tabulated.min(), tabulated.max()
            )
        in_a_band |= in_band
    table_mhz = table * 1e-6
    selection_mhz = selection * 1e-6
    upper = np.searchsorted(table_mhz, selection_mhz, side="left")
    lower = np.maximum(upper - 1, 0)
    upper = np.minimum(upper, table_mhz.size - 1)
    return np.where(
        np.abs(selection_mhz - table_mhz[lower])
        < np.abs(table_mhz[upper] - selection_mhz),
        lower,
        upper,
    )


def beam_model_kind(model) -> str:
    """``"analytic"``, ``"zernike_polynomial_coefficients"`` or ``"beam_polynomial_coefficients"``."""
    if isinstance(model, dict):
        return "analytic"
    if isinstance(model, xr.Dataset):
        if model.attrs.get("type") == "zernike_polynomial_coefficients":
            return "zernike_polynomial_coefficients"
        if "BPC" in model.data_vars:
            return "beam_polynomial_coefficients"
    raise TypeError(f"Unsupported beam model {type(model)}: {model!r}")


def normalize_beam_model(model):
    """The beam model with the defaults of an analytic one filled in (a new dict)."""
    return normalize_beam_model_dict(model) if isinstance(model, dict) else model
