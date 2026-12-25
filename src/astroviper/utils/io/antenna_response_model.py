"""Antenna response models on disk: the ``.arm.zarr`` stores of XRADIO."""

from __future__ import annotations

import os
from collections.abc import Sequence

import xarray as xr


def load_antenna_response_model(path: str) -> xr.Dataset:
    """Load one model of an ``.arm.zarr`` store into memory.

    Parameters
    ----------
    path : str
        A store, for the model that its attribute ``default_node`` names, or one
        model of a store: ``"evla_s.arm.zarr"`` or ``"evla_s.arm.zarr/<model>"``.

    Returns
    -------
    xarray.Dataset
        An aperture model
        (:mod:`~astroviper.processing_functions.antenna_beams.aperture_models`).

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    KeyError
        If ``path`` is a store without a default model.
    """
    import zarr

    group = zarr.open_group(path, mode="r")
    models = sorted(group.group_keys())
    if models:
        if "default_node" not in group.attrs:
            raise KeyError(
                f"{path} has no attribute default_node; give the path of one of its "
                f"models: {models}."
            )
        path = os.path.join(path, group.attrs["default_node"])
    return xr.load_dataset(path, engine="zarr", consolidated=False)


def load_beam_models(beam_models: Sequence[str | dict | xr.Dataset]) -> list:
    """The beam models of a list with those on disk loaded into memory.

    Parameters
    ----------
    beam_models : sequence of str, dict or xarray.Dataset
        The ``beam_models`` of an application. A ``str`` is a path for
        :func:`load_antenna_response_model`.

    Returns
    -------
    list of dict or xarray.Dataset
        In the same order; a dict or a dataset is the same object.
    """
    return [
        load_antenna_response_model(model) if isinstance(model, str) else model
        for model in beam_models
    ]
