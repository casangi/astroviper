"""Python wrapper of the C++ evaluation of the packed beam models."""

from __future__ import annotations

import numpy as np


def packed_model_for_cpp(packed_model: dict) -> dict:
    """A packed beam model with C-contiguous arrays of the kernel dtypes.

    Parameters
    ----------
    packed_model : dict
        One element of
        :func:`~astroviper.processing_functions.antenna_beams.jones_beams.pack_beam_models`.

    Returns
    -------
    dict
    """
    integers = ("radial_order", "azimuthal_frequency")
    out = {
        name: np.ascontiguousarray(
            value,
            dtype=np.int64
            if name in integers
            else np.complex128
            if np.iscomplexobj(value)
            else np.float64,
        )
        if isinstance(value, np.ndarray)
        else value
        for name, value in packed_model.items()
    }
    if packed_model["kind"] == "polynomial":
        n_sample = packed_model["n_sample"]
        out["n_sample"] = 0 if n_sample is None else int(n_sample)
    return out


def sample_jones_cpp(
    packed_model: dict,
    lm: np.ndarray,
    frequency: np.ndarray,
    elevation: np.ndarray,
    processing_function_threads: int = 1,
) -> np.ndarray:
    """Jones matrix of a packed beam model from the C++ kernel, with the GIL released.

    Same parameters as the NumPy implementation
    (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.sample_jones`)
    and the same result to rounding. The visibility kernel of the simulator calls
    the same C++ function.
    """
    from astroviper.processing_functions.antenna_beams.beam_model_cpp import (
        sample_jones,
    )

    lm = np.ascontiguousarray(np.atleast_2d(lm), dtype=np.float64)
    frequency = np.ascontiguousarray(np.atleast_1d(frequency), dtype=np.float64)
    elevation = np.ascontiguousarray(
        np.broadcast_to(elevation, lm.shape[:1]), dtype=np.float64
    )
    jones = np.empty((lm.shape[0], frequency.size, 4), dtype=np.complex128)
    sample_jones(
        jones,
        packed_model_for_cpp(packed_model),
        lm,
        frequency,
        elevation,
        int(processing_function_threads),
    )
    return jones
