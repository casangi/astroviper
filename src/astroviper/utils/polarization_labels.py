"""Polarization labels of the Measurement Set v4 and their casacore codes."""

from collections.abc import Sequence

import numpy as np

# casacore Stokes enumeration (Stokes.h)
POLARIZATION_CODE_TO_NAME = {
    1: "I",
    2: "Q",
    3: "U",
    4: "V",
    5: "RR",
    6: "RL",
    7: "LR",
    8: "LL",
    9: "XX",
    10: "XY",
    11: "YX",
    12: "YY",
}


POLARIZATION_NAME_TO_CODE = {v: k for k, v in POLARIZATION_CODE_TO_NAME.items()}


CIRCULAR_POLARIZATIONS = ("RR", "RL", "LR", "LL")


LINEAR_POLARIZATIONS = ("XX", "XY", "YX", "YY")


def normalize_polarization(polarization: Sequence[str] | Sequence[int]) -> list[str]:
    """Return polarization labels as MSv4 strings.

    Accepts either MSv4 strings (``["RR", "LL"]``) or casacore Stokes codes
    (``[5, 8]``).  The result must be a subset of one instrumental basis
    (``RR, RL, LR, LL`` or ``XX, XY, YX, YY``), with each label once.
    """
    names = []
    for p in polarization:
        if isinstance(p, str):
            names.append(p.upper())
        else:
            code = int(p)
            if code not in POLARIZATION_CODE_TO_NAME:
                raise ValueError(f"Unknown polarization code {code}.")
            names.append(POLARIZATION_CODE_TO_NAME[code])
    if not (
        set(names) <= set(CIRCULAR_POLARIZATIONS)
        or set(names) <= set(LINEAR_POLARIZATIONS)
    ):
        raise ValueError(
            f"polarization {names} must be a subset of {CIRCULAR_POLARIZATIONS} or "
            f"{LINEAR_POLARIZATIONS}."
        )
    if len(set(names)) < len(names):
        raise ValueError(f"polarization {names} has a label more than once.")
    return names


def polarization_index(polarization: Sequence[str]) -> np.ndarray:
    """Index (0..3, row-major 2x2 correlation order) of each polarization label."""
    names = normalize_polarization(polarization)
    basis = (
        CIRCULAR_POLARIZATIONS
        if names[0] in CIRCULAR_POLARIZATIONS
        else LINEAR_POLARIZATIONS
    )
    return np.array([basis.index(n) for n in names], dtype=np.int64)


def polarization_basis(polarization: Sequence[str]) -> tuple[str, str]:
    """Receptor basis ``("R", "L")`` or ``("X", "Y")`` of a polarization list."""
    names = normalize_polarization(polarization)
    return ("R", "L") if names[0] in CIRCULAR_POLARIZATIONS else ("X", "Y")
