"""Write Measurement Set v4 stores that node tasks fill chunk by chunk."""

import os

import numpy as np
import xarray as xr


def create_empty_measurement_set_v4_on_disk(
    ps_store: str,
    ms_name: str,
    ms_xds: xr.Dataset,
    antenna_xds: xr.Dataset,
    field_and_source_xds: xr.Dataset,
    parallel_coords: dict,
    compressor=None,
    double_precision: bool = True,
    overwrite: bool = False,
    pointing_xds: xr.Dataset | None = None,
) -> str:
    """Write an empty MSv4 ready for chunk-wise writes into a new or existing processing set.

    Creates ``<ps_store>/`` (root group with ``type="processing_set"``) unless
    it is already a processing set, whose other MSv4s are kept,
    ``<ps_store>/<ms_name>`` with the coordinates/attrs of ``ms_xds`` and the
    ``antenna_xds`` / ``field_and_source_base_xds`` / ``pointing_xds`` children, then pre-allocates
    ``VISIBILITY``, ``UVW``, ``WEIGHT`` and ``FLAG`` (chunked along the
    ``parallel_coords`` dimensions) without touching the data.

    Parameters
    ----------
    ps_store : str
        Output processing-set directory (conventionally ``*.ps.zarr``).
    ms_name : str
        Name of the MSv4 group inside the processing set.
    ms_xds : xr.Dataset
        From :func:`~astroviper.processing_functions.simulation.measurement_set_layout.make_empty_visibility_xds`.
    antenna_xds, field_and_source_xds : xr.Dataset
    parallel_coords : dict
        GraphVIPER parallel coordinates (keys ``time`` and/or ``frequency``).
    compressor : numcodecs compressor or None
    double_precision : bool
        ``VISIBILITY`` complex128 / ``WEIGHT`` float64 if True, else complex64 / float32.
    overwrite : bool
        Replace an MSv4 named ``ms_name`` in ``ps_store``, or a ``ps_store``
        that is not a processing set. Without it either raises
        ``FileExistsError``.
    pointing_xds : xr.Dataset, optional
        Directions of the antennas; ``None`` writes none.

    Returns
    -------
    str
        Path of the MSv4 group (``<ps_store>/<ms_name>``).
    """
    import shutil

    import zarr
    from xradio._utils.zarr.config import ZARR_FORMAT
    from zarr.errors import BaseZarrError

    from astroviper.utils.io.image_store import (
        create_empty_data_variables_on_disk,
        visibility_data_variables_and_dims_double_precision,
        visibility_data_variables_and_dims_single_precision,
    )

    if os.path.exists(ps_store):
        try:
            root_type = zarr.open_group(ps_store, mode="r").attrs.get("type")
        except BaseZarrError:  # a directory or array, not a group
            root_type = None
        if root_type != "processing_set":
            if not overwrite:
                raise FileExistsError(
                    f"{ps_store} exists; pass overwrite=True to replace it."
                )
            shutil.rmtree(ps_store)
    ms_path = os.path.join(ps_store, ms_name)
    if os.path.exists(ms_path):
        if not overwrite:
            raise FileExistsError(
                f"{ms_path} exists; pass overwrite=True to replace it."
            )
        shutil.rmtree(ms_path)

    if not os.path.exists(ps_store):
        root = xr.DataTree()
        root.attrs["type"] = "processing_set"
        root.to_zarr(store=ps_store, mode="w", zarr_format=ZARR_FORMAT)

    ms_xdt = xr.DataTree(ms_xds)
    ms_xdt["antenna_xds"] = xr.DataTree(antenna_xds)
    ms_xdt["field_and_source_base_xds"] = xr.DataTree(field_and_source_xds)
    if pointing_xds is not None:
        ms_xdt["pointing_xds"] = xr.DataTree(pointing_xds)
    ms_xdt.to_zarr(store=ms_path, mode="w", zarr_format=ZARR_FORMAT)

    definitions = (
        visibility_data_variables_and_dims_double_precision
        if double_precision
        else visibility_data_variables_and_dims_single_precision
    )
    create_empty_data_variables_on_disk(
        ms_path,
        list(definitions.keys()),
        shape_dict=dict(ms_xds.sizes),
        parallel_coords=parallel_coords,
        compressor=compressor,
        double_precision=double_precision,
        data_variable_definitions=definitions,
    )
    return ms_path


def write_visibility_chunk_to_disk(
    ms_path: str, task_coords: dict, chunk_xds: xr.Dataset
) -> None:
    """Region-write the data variables of ``chunk_xds`` into an on-disk MSv4.

    Parameters
    ----------
    ms_path : str
        ``<ps_store>/<ms_name>`` created by :func:`create_empty_measurement_set_v4_on_disk`.
    task_coords : dict
        GraphVIPER task coordinates; ``task_coords[dim]["slice"]`` selects the
        region along each parallel dimension.
    chunk_xds : xr.Dataset
        In-memory chunk with (a subset of) ``VISIBILITY``, ``UVW``, ``WEIGHT``,
        ``FLAG`` whose dims match the on-disk arrays.
    """
    import zarr

    group = zarr.open_group(ms_path, mode="r+")
    for name, da in chunk_xds.data_vars.items():
        if name not in group:
            continue
        index = tuple(
            task_coords[dim]["slice"] if dim in task_coords else slice(None)
            for dim in da.dims
        )
        array = group[name]
        array[index] = np.asarray(da.values, dtype=array.dtype)
