"""Helpers to load the legacy SIRIUS reference fixtures (see data/generate_legacy_fixtures.py)."""

from __future__ import annotations

import os

import numpy as np

from astroviper.processing_functions.antenna_beams.airy_disk import (
    CASA_AIRY_N_SAMPLE,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    DEG_TO_RAD,
    airy_disk_model,
    read_beam_polynomial_coefficients,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# beam models used by each legacy scenario (same order as in the generator);
# SIRIUS used CASA's Airy disk and lookup table.
LEGACY_BEAM_MODELS = {
    "vla_airy": lambda: [airy_disk_model("vla_nvss", func="casa_airy")],
    "alma_het_mosaic_noise": lambda: [
        airy_disk_model("aca", func="casa_airy"),
        airy_disk_model("alma", func="casa_airy"),
    ],
    # SIRIUS made this fixture with 0.8564 deg, not CASA's 58 arcmin EVLA table.
    "evla_polynomial_beam": lambda: [
        read_beam_polynomial_coefficients(
            "EVLA_", max_rad_1GHz=0.8564 * DEG_TO_RAD, n_sample=CASA_AIRY_N_SAMPLE
        )
    ],
}


def load_legacy(name: str) -> dict:
    """Load ``legacy_<name>.npz`` into a dict, with its beam models."""
    with np.load(os.path.join(DATA_DIR, f"legacy_{name}.npz"), allow_pickle=True) as f:
        d = {k: f[k] for k in f.files}
    d["beam_models"] = LEGACY_BEAM_MODELS[name]()
    if name == "evla_polynomial_beam":
        # SIRIUS's pick: the lower row at the 3.0 GHz tie, where CASA takes the higher.
        bpc = d["beam_models"][0]
        nearest = np.argmin(
            np.abs(d["frequency"][:, None] - bpc.frequency.values), axis=1
        )
        d["beam_models"] = [
            bpc.isel(frequency=nearest).assign_coords(frequency=d["frequency"])
        ]
    return d
