"""Aperture models without any symmetry, as plain arrays and as datasets.

The plain form is the one of :mod:`.exact_interferometer`, the dataset the one
that AstroVIPER reads. The elliptical disc, the sparse terms to radial order 12
and the factor on the left, which changes with the frequency and the elevation,
make every rule for the use of a model visible in the beam.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.aperture_models import (
    make_aperture_model_xds,
)

INDEX = np.array([0, 1, 2, 3, 4, 5, 8, 12, 17, 23, 40, 70, 84])
FREQUENCY = np.array([1.0e9, 1.2e9, 1.5e9])


def aperture_model(seed: int, elevation=(np.pi / 2,)) -> dict:
    """A model for :func:`~.exact_interferometer.jones_matrix`, with a beam of about 1 degree."""
    rng = np.random.default_rng(seed)
    rows = (len(elevation), FREQUENCY.size)

    def normal(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    # Relative to the matrix on the beam axis: strong diagonal, weak cross terms.
    size = np.array([[0.12, 0.05], [0.05, 0.12]])[:, :, None]
    relative = size * normal(*rows, 2, 2, INDEX.size)
    relative[..., 0] = np.eye(2)
    on_axis = np.eye(2) + 0.3 * normal(*rows, 2, 2)
    return {
        "elevation": np.asarray(elevation, dtype=np.float64),
        "frequency": FREQUENCY,
        "index": INDEX,
        "coefficients": np.einsum("efab,efbcj->efacj", on_axis, relative),
        "radius": rng.uniform(6.8, 7.2, rows),
        "axis_ratio": rng.uniform(0.8, 0.9, rows),
        "max_radius_1ghz": 0.06,
    }


def as_dataset(model: dict, polarization: list[str]) -> xr.Dataset:
    """The dataset of a model of :func:`aperture_model`, for four correlations."""
    has_elevation = model["elevation"].size > 1
    rows = slice(None) if has_elevation else 0
    n = model["index"].size
    coefficients = model["coefficients"][rows]
    return make_aperture_model_xds(
        coefficients.reshape(*coefficients.shape[:-3], 4, n),
        model["frequency"],
        polarization,
        model["index"],
        model["radius"][rows],
        dish_diameter=14.0,
        max_radius_1ghz=model["max_radius_1ghz"],
        telescope_name="synthetic",
        zernike_axis_ratio=model["axis_ratio"][rows],
        elevation=model["elevation"] if has_elevation else None,
    )
