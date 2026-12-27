"""Measurement Set v2 input of cube imaging, read through XRADIO's engine.

A Measurement Set v2 is imaged without converting it, through XRADIO's
``xradio_msv2`` xarray engine (:func:`xradio.measurement_set.open_msv2`):

* the distributed application opens the MSv2 lazily
  (:func:`open_processing_set_msv2`: metadata only, the main data
  variables are lazily indexed arrays), checks the data group to image
  (:func:`check_data_group_msv2`, before anything is written) and
  builds the graph mapping exactly as for a Zarr processing set;
* :func:`add_lazy_input_data` then gives every node task the lazily indexed
  selection of its data under the mapping key ``lazy_input_data``: per MSv4,
  the data group's four variables (``correlated_data``, ``flag``, ``weight``,
  ``uvw``) restricted to the task's ``data_selection``, with the coordinates
  the imaging reads (``frequency``, ``polarization`` and the baseline antenna
  names, shipped as small integer codes into a per-MSv4 name table, which
  keeps the graph payload small for arrays with many baselines) and, on
  request, the sub-datasets that describe the observation;
* the node task reads it with :func:`load_processing_set_msv2`,
  which rebuilds ``baseline_antenna1_name``, ``baseline_antenna2_name`` and
  ``field_name`` exactly.

Every value is read by the engine, so a Measurement Set v2 is imaged as the
processing set that :func:`xradio.measurement_set.convert_msv2_to_processing_set`
(with the same ``partition_scheme``) gives is imaged by the production loader:
the same MSv4 names and data groups, and the same values, frequencies,
correlations and baseline names. AstroVIPER has no MSv2 reader of its own.

The engine is optional: it exists only in XRADIO releases that carry it and
with XRADIO's casacore table backend (arcae from XRADIO 1.3.0,
``pip install 'astroviper[casacore]'``).
:func:`msv2_engine_available` tells whether it is there and
:func:`require_msv2_engine` raises an ``ImportError`` that names what is
missing. Module level imports only the standard library and the docstring
marker of :mod:`astroviper.utils.param_docs`, so importing this module never
needs the engine.

python-casacore holds the GIL, so MSv2 reads do not overlap within a process:
run dask with one thread per worker (``threads_per_worker=1``) or the MPI
backend.

The Zarr processing-set sibling of this path is
:mod:`astroviper.utils.io.chunk_io.zarr_chunks`.
"""

from __future__ import annotations

import os

from astroviper.utils.param_docs import shares_param_docs

#: Data-group roles the imaging reads, in the order the variables are kept.
_DATA_GROUP_ROLES = ("correlated_data", "flag", "weight", "uvw")

#: Coordinates the imaging reads; every other coordinate is dropped from the
#: per-task selections (which keeps the graph payload small).
_KEPT_COORDINATES = (
    "frequency",
    "polarization",
    "baseline_antenna1_name",
    "baseline_antenna2_name",
)

#: Coordinates that are kept too for a task that loads the sub-datasets.
_OBSERVATION_COORDINATES = ("time", "field_name")

#: The coordinates of names that the per-task selections carry as integer codes:
#: ``attrs`` key of the table of the names (sorted, each once) -> {name
#: coordinate: code coordinate}.
_NAME_CODES = {
    "baseline_antenna_name_table": {
        "baseline_antenna1_name": "baseline_antenna1_code",
        "baseline_antenna2_name": "baseline_antenna2_code",
    },
    "field_name_table": {"field_name": "field_code"},
}

#: XRADIO's environment variable for the default partition-cache mode.
_PARTITION_CACHE_ENV = "XRADIO_MSV2_PARTITION_CACHE"


def msv2_engine_available():
    """Whether XRADIO's ``xradio_msv2`` engine can be used.

    The check is a feature probe, not a version comparison:
    :func:`xradio.measurement_set.open_msv2` is exported only by the XRADIO
    releases that carry the engine, and only when XRADIO's casacore table
    backend (arcae from XRADIO 1.3.0) is installed.

    Returns
    -------
    tuple of (bool, str)
        ``(True, "")`` when :func:`xradio.measurement_set.open_msv2` exists,
        otherwise ``(False, reason)`` with a one-line reason (suitable for a
        ``pytest.mark.skipif`` reason).

    See Also
    --------
    require_msv2_engine : the same check, raising an ``ImportError``.
    """
    try:
        import xradio.measurement_set as measurement_set
    except ImportError as error:
        return False, f"xradio.measurement_set cannot be imported ({error})"
    if hasattr(measurement_set, "open_msv2"):
        return True, ""
    return False, (
        "XRADIO has no xradio.measurement_set.open_msv2 (the xradio_msv2 "
        "engine: an XRADIO release that carries it, with its casacore table "
        "backend, arcae from XRADIO 1.3.0)"
    )


def require_msv2_engine():
    """XRADIO's ``open_msv2``, or an ``ImportError`` that names what is missing.

    Returns
    -------
    callable
        :func:`xradio.measurement_set.open_msv2`.

    Raises
    ------
    ImportError
        If XRADIO has no ``open_msv2``: an XRADIO release without the
        ``xradio_msv2`` engine (1.2.4 and older), or no casacore backend. The
        message names the remedies, including converting the Measurement Set
        to a processing set instead.

    See Also
    --------
    msv2_engine_available : the same check, without raising.
    """
    available, reason = msv2_engine_available()
    if not available:
        raise ImportError(
            "Imaging a Measurement Set v2 directly needs XRADIO's xradio_msv2 "
            f"engine, but {reason}. Install an XRADIO release with the engine "
            "(XRADIO 1.2.4 and older do not have it) and its arcae backend (pip "
            "install 'astroviper[casacore]'), or convert the Measurement Set "
            "with xradio.measurement_set.convert_msv2_to_processing_set and "
            "image the processing set."
        )
    from xradio.measurement_set import open_msv2

    return open_msv2


def open_processing_set_msv2(ms_path, scan_intents=None, msv2_open_options=None):
    """Open a Measurement Set v2 lazily as a processing set.

    :func:`xradio.measurement_set.open_msv2` with lazily indexed (not dask)
    arrays: only the metadata is read; a data variable is read from the
    Measurement Set when it is indexed and computed, and then only the rows
    (and, with XRADIO's channel-sliced reads, the channels) of the selection.

    The defaults suit an imaging run, and ``msv2_open_options`` overrides
    them:

    * ``with_pointing=False``: the ``pointing_xds`` is left out. A task that
      needs it (``load_sub_datasets`` of :func:`add_lazy_input_data`) needs
      ``with_pointing=True``.
    * ``partition_cache="read"``, unless the environment variable
      ``XRADIO_MSV2_PARTITION_CACHE`` is set: the partitions stored in the MS
      by an earlier open are used, but the run never writes into its input
      Measurement Set (otherwise the engine's first open stores them there).
      With that environment variable, or a ``partition_cache`` in
      ``msv2_open_options``, XRADIO's mode applies, and ``"auto"`` or
      ``"rebuild"`` store the partitions in the Measurement Set.
    * the engine's ``partition_scheme`` (``[]``, as the converter's), so the
      MSv4 names and data equal those of a default conversion.

    Parameters
    ----------
    ms_path : str or os.PathLike
        Path of the Measurement Set v2 (made absolute, so that the node tasks
        read the same Measurement Set from any working directory).
    scan_intents : str or list of str, optional
        Keep only the MSv4s with one of these scan intents (as
        :func:`xradio.measurement_set.open_processing_set`). ``None``
        (default) keeps every MSv4.
    msv2_open_options : dict, optional
        Options of XRADIO's ``xradio_msv2`` engine (for example
        ``partition_scheme``, ``partition_cache``, ``skip_columns``,
        ``with_pointing``); they override the defaults above. ``None``
        (default): the defaults. ``array_backend`` and ``scan_intents`` are set
        here: ``check_driver_workflow`` refuses them.

    Returns
    -------
    xarray.DataTree
        The processing set: one child per MSv4, named as the converted
        processing set names it.

    Raises
    ------
    ValueError
        If no MSv4 is left (none has one of ``scan_intents``, or the
        Measurement Set has no visibilities).
    ImportError
        If XRADIO's ``xradio_msv2`` engine is not available (see
        :func:`require_msv2_engine`).
    """
    from astroviper.utils.io.measurement_set_v4 import require_measurement_sets

    options = dict(msv2_open_options or {})
    open_msv2 = require_msv2_engine()

    defaults = {"with_pointing": False}
    if _PARTITION_CACHE_ENV not in os.environ:
        defaults["partition_cache"] = "read"
    ms_path = os.path.abspath(os.path.expanduser(os.fspath(ms_path)))
    ps_xdt = open_msv2(
        ms_path,
        scan_intents=scan_intents,
        array_backend="xarray",
        **{**defaults, **options},
    )
    require_measurement_sets(
        ps_xdt,
        ms_path,
        scan_intents,
        lambda: open_msv2(ms_path, array_backend="xarray", **{**defaults, **options}),
    )
    for ms_xdt in ps_xdt.children.values():
        if "pointing_xds" in ms_xdt.children:
            # The engine names the whole table as its chunk. But its rows can be read in
            # parts of any size.
            beam = ms_xdt["pointing_xds"].dataset.get("POINTING_BEAM")
            if beam is not None:
                beam.encoding.pop("preferred_chunks", None)
    return ps_xdt


@shares_param_docs
def check_data_group_msv2(ps_xdt, processing_set_data_group_name):
    """Check that every MSv4 can be imaged with the data group.

    The checks of :func:`add_lazy_input_data`, on every MSv4 of the
    processing set: each must have the data group, the group must have the
    four roles the imaging reads (``correlated_data``, ``flag``, ``weight``,
    ``uvw``) and the MSv4 must have their variables. The distributed
    application runs them right after the open, so that these errors are
    raised before anything is written. Only metadata is read.

    Every MSv4 is checked, also one whose frequencies no task images (the
    data groups follow the Measurement Set's columns: ``base`` from DATA,
    ``corrected`` from CORRECTED_DATA, so its MSv4s rarely differ).

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Lazily opened processing set, as
        :func:`open_processing_set_msv2` returns it.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).

    Raises
    ------
    ValueError
        If an MSv4 has no such data group, or the group lacks a role the
        imaging reads (a single-dish MSv4 has no ``uvw``), or a variable of
        the group is missing from the MSv4.
    """
    for ms_name, ms_xdt in ps_xdt.children.items():
        _checked_data_group(ms_xdt, ms_name, processing_set_data_group_name)


@shares_param_docs
def add_lazy_input_data(
    ps_xdt,
    node_task_data_mapping,
    processing_set_data_group_name,
    load_sub_datasets=False,
    load_pointing_table=True,
    load_integration_times=False,
):
    """Add every node task's lazily indexed data to the graph mapping, in place.

    Each task of ``node_task_data_mapping`` gets the key ``"lazy_input_data"``:
    ``{ms_name: xarray.Dataset}``, one entry per MSv4 of its
    ``data_selection``. Each dataset holds

    * the four variables of the data group (``correlated_data``, ``flag``,
      ``weight``, ``uvw``), indexed with the task's selection (its
      ``frequency`` slice and, when present, its ``polarization`` index list
      and its times) but not read;
    * only the coordinates the imaging reads: ``frequency``,
      ``polarization``, and the baseline antenna names as integer codes
      (``baseline_antenna1_code`` and ``baseline_antenna2_code``, of the
      smallest unsigned integer type) into the MSv4's antenna-name table;
    * ``attrs``: ``{"data_groups": {processing_set_data_group_name: group},
      "baseline_antenna_name_table": names}``.

    With ``load_sub_datasets`` it also has the coordinates ``time`` and
    ``field_name`` (as ``field_code`` into ``attrs["field_name_table"]``), and
    the key gets one more entry ``"<ms_name>/<name>": xarray.Dataset`` for each
    sub-dataset, whole apart from the samples of the pointing table
    (:func:`~astroviper.utils.io.measurement_set_v4.select_pointing_samples`). The task
    reads the directions of the pointing table. The rest of the sub-datasets is in memory
    and goes through the graph with every task, above all the times of the samples,
    8 bytes each. All of them, for an image of one field, are 19 MB for an MSv4 of VLASS
    with 1.8 million of these times and 12 000 fields.

    The codes keep the graph payload small: GraphVIPER copies and pickles
    every task's parameters, and the names, repeated per baseline, would
    dominate it for arrays with many antennas.

    GraphVIPER's ``map`` forwards the key to every node task that declares a
    ``lazy_input_data`` parameter; the node task reads it with
    :func:`load_processing_set_msv2`, which rebuilds the names.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Lazily opened processing set, as
        :func:`open_processing_set_msv2` returns it.
    node_task_data_mapping : dict
        GraphVIPER node-task data mapping, with the final ``data_selection``
        of every task (frequency slice and correlation selection). An MSv4
        whose selection is ``None`` is taken whole, as the production loader
        does.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    load_sub_datasets : bool, optional
        If true, a task can load the sub-datasets
        (:func:`load_processing_set_msv2`): ``antenna_xds``, the field and source
        dataset of the data group and, if the processing set was opened with
        ``with_pointing=True`` and has one, ``pointing_xds``. Default ``False``.
    load_pointing_table : bool, optional
        If false, ``load_sub_datasets`` leaves out ``pointing_xds``, which only
        ``pointing="pointing_table"`` needs. Default ``True``.
    load_integration_times : bool, optional
        If true, the datasets also have the variable ``EFFECTIVE_INTEGRATION_TIME``
        (s), if the MSv4 has it. Default ``False``.

    Raises
    ------
    ValueError
        If a selected MSv4 has no such data group, or the group lacks a role
        the imaging reads (a single-dish MSv4 has no ``uvw``), or a variable
        of the group is missing from the MSv4.
    KeyError
        If ``load_sub_datasets`` is true and a selected MSv4 does not have its
        antenna or its field and source dataset.
    """
    from astroviper.utils.io.measurement_set_v4 import (
        select_main_dataset,
        select_pointing_samples,
    )

    kept_coordinates = _KEPT_COORDINATES
    if load_sub_datasets:
        kept_coordinates += _OBSERVATION_COORDINATES
    data_group_datasets = {}
    sub_datasets = {}
    for task in node_task_data_mapping.values():
        # Set on every task, as {} for a task that selects no MSv4: GraphVIPER's
        # map reuses one parameter dict across the tasks (it updates it with
        # each task, then deep-copies it), so a task without the key would
        # inherit the previous task's lazy_input_data.
        lazy_input_data = {}
        for ms_name, selection in task["data_selection"].items():
            if ms_name not in data_group_datasets:
                data_group_datasets[ms_name] = _data_group_dataset(
                    ps_xdt[ms_name],
                    ms_name,
                    processing_set_data_group_name,
                    kept_coordinates,
                    ("EFFECTIVE_INTEGRATION_TIME",) if load_integration_times else (),
                )
                sub_datasets[ms_name] = (
                    _observation_sub_datasets(
                        ps_xdt[ms_name],
                        ms_name,
                        processing_set_data_group_name,
                        load_pointing_table,
                    )
                    if load_sub_datasets
                    else {}
                )
            lazy_input_data[ms_name] = data_group_datasets[ms_name].isel(
                select_main_dataset(selection)
            )
            lazy_input_data.update(sub_datasets[ms_name])
            pointing_name = f"{ms_name}/pointing_xds"
            if pointing_name in lazy_input_data:
                lazy_input_data[pointing_name] = select_pointing_samples(
                    lazy_input_data[pointing_name],
                    (selection or {}).get("pointing_xds"),
                )
        task["lazy_input_data"] = lazy_input_data


def _checked_data_group(ms_xdt, ms_name, data_group_name):
    """One MSv4's data group, checked for what the imaging reads.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        One MSv4 of the lazily opened processing set.
    ms_name : str
        Its name (for the error messages).
    data_group_name : str
        Data group to image.

    Returns
    -------
    data_group : dict
        A copy of the data group.
    names : list of str
        Its variables of the roles the imaging reads, in the order of
        ``_DATA_GROUP_ROLES``.
    dataset : xarray.Dataset
        The MSv4's own (lazy) dataset.

    Raises
    ------
    ValueError
        If the group, one of its four roles or one of its variables is
        missing.
    """
    data_groups = ms_xdt.attrs.get("data_groups", {})
    if data_group_name not in data_groups:
        raise ValueError(
            f"Measurement set {ms_name} has no data group {data_group_name!r} "
            f"(it has {sorted(data_groups)}); choose another "
            "processing_set_data_group_name."
        )
    data_group = dict(data_groups[data_group_name])
    missing_roles = [role for role in _DATA_GROUP_ROLES if role not in data_group]
    if missing_roles:
        raise ValueError(
            f"Data group {data_group_name!r} of measurement set {ms_name} has no "
            f"{missing_roles}: imaging reads {list(_DATA_GROUP_ROLES)} (a "
            "single-dish measurement set cannot be imaged here)."
        )
    names = [data_group[role] for role in _DATA_GROUP_ROLES]
    dataset = ms_xdt.to_dataset(inherit=False)
    missing_variables = [name for name in names if name not in dataset.data_vars]
    if missing_variables:
        raise ValueError(
            f"Measurement set {ms_name} lacks the variables {missing_variables} "
            f"of its data group {data_group_name!r}."
        )
    return data_group, names, dataset


def _data_group_dataset(
    ms_xdt, ms_name, data_group_name, kept_coordinates, other_variables=()
):
    """The data group's variables of one MSv4, with the kept coordinates only.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        One MSv4 of the lazily opened processing set.
    ms_name : str
        Its name (for the error messages).
    data_group_name : str
        Data group to image.
    kept_coordinates : tuple of str
        Coordinates to keep.
    other_variables : tuple of str
        Variables to keep beside those of the data group, where the MSv4 has them.

    Returns
    -------
    xarray.Dataset
        Lazy dataset: these variables, the kept coordinates (the
        names as codes, see :func:`_encode_names`) and
        ``attrs["data_groups"] = {data_group_name: group}``.

    Raises
    ------
    ValueError
        If the group, one of its four roles or one of its variables is
        missing (see :func:`_checked_data_group`).
    """
    data_group, names, dataset = _checked_data_group(ms_xdt, ms_name, data_group_name)
    names += [name for name in other_variables if name in dataset.data_vars]
    dataset = dataset[names]
    dataset = dataset.drop_vars(
        [name for name in dataset.coords if name not in kept_coordinates]
    )
    # The attrs of this new, minimal per-task dataset are built here, as the
    # Zarr chunk loader builds its datasets' (not with data_group_tools, which
    # resolve and register groups on an existing dataset). The input MSv4's
    # attrs are not touched: data_group is a copy.
    dataset.attrs = {"data_groups": {data_group_name: data_group}}
    for table_name in _NAME_CODES:
        dataset = _encode_names(dataset, table_name)
    return dataset


def _observation_sub_datasets(ms_xdt, ms_name, data_group_name, load_pointing_table):
    """The sub-datasets that describe the observation of one MSv4, not read.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        One MSv4 of the lazily opened processing set.
    ms_name : str
        Its name.
    data_group_name : str
        Data group that names the field and source dataset.
    load_pointing_table : bool
        If false, ``pointing_xds`` is left out.

    Returns
    -------
    dict
        ``{"<ms_name>/<name>": xarray.Dataset}`` for the names of
        :func:`~astroviper.utils.io.measurement_set_v4.observation_sub_dataset_names`,
        which raises a ``KeyError`` if one is missing.
    """
    from astroviper.utils.io.measurement_set_v4 import observation_sub_dataset_names

    sub_datasets = {}
    for name in observation_sub_dataset_names(
        ms_name,
        ms_xdt.attrs["data_groups"][data_group_name],
        ms_xdt.children,
        load_pointing_table,
    ):
        sub_xds = ms_xdt[name].to_dataset(inherit=False)
        if "time" in sub_xds.dims:  # the axis of the main dataset
            sub_xds = sub_xds.assign_coords(time=ms_xdt["time"].variable)
        sub_datasets[f"{ms_name}/{name}"] = sub_xds
    return sub_datasets


def _encode_names(dataset, table_name):
    """Replace coordinates of names by integer codes.

    Each name coordinate becomes a code coordinate of the smallest unsigned
    integer type into one table of the sorted unique names of all, stored in
    ``attrs[table_name]``. A code coordinate keeps the name coordinate's dtype
    and attributes in its own attributes, so that :func:`_decode_names`
    rebuilds it exactly.

    Parameters
    ----------
    dataset : xarray.Dataset
        A dataset with zero, one or more of the name coordinates.
    table_name : str
        Key of ``_NAME_CODES``, which tells the coordinates.

    Returns
    -------
    xarray.Dataset
        The dataset with codes (unchanged without name coordinates).
    """
    import numpy as np
    import xarray as xr

    code_names = _NAME_CODES[table_name]
    names = [name for name in code_names if name in dataset.coords]
    if not names:
        return dataset
    values = [dataset[name].values for name in names]
    table, codes = np.unique(
        np.concatenate([value.ravel() for value in values]), return_inverse=True
    )
    codes = codes.astype(np.min_scalar_type(max(table.size - 1, 0)))
    code_coordinates = {}
    start = 0
    for name, value in zip(names, values, strict=True):
        coordinate = dataset[name]
        code_coordinates[code_names[name]] = xr.Variable(
            coordinate.dims,
            codes[start : start + value.size].reshape(value.shape),
            attrs={
                "name_dtype": coordinate.dtype.str,
                "name_attrs": dict(coordinate.attrs),
            },
        )
        start += value.size
    dataset = dataset.drop_vars(names).assign_coords(code_coordinates)
    dataset.attrs[table_name] = table
    return dataset


def _decode_names(dataset, table_name):
    """Rebuild the coordinates of names from their codes.

    The inverse of :func:`_encode_names`: the names, their dtype and attributes
    are those of the coordinates that were encoded.

    Parameters
    ----------
    dataset : xarray.Dataset
        A computed per-task dataset.
    table_name : str
        As for :func:`_encode_names`.

    Returns
    -------
    xarray.Dataset
        The dataset with name coordinates and without the codes and the name
        table (unchanged without a name table).
    """
    import numpy as np
    import xarray as xr

    if table_name not in dataset.attrs:
        return dataset
    table = np.asarray(dataset.attrs[table_name])
    name_coordinates = {}
    for name, code_name in _NAME_CODES[table_name].items():
        if code_name not in dataset.coords:
            continue
        code = dataset[code_name]
        name_coordinates[name] = xr.Variable(
            code.dims,
            table[code.values].astype(code.attrs["name_dtype"]),
            attrs=dict(code.attrs["name_attrs"]),
        )
    dataset = dataset.drop_vars(
        list(_NAME_CODES[table_name].values()), errors="ignore"
    ).assign_coords(name_coordinates)
    dataset.attrs = {
        key: value for key, value in dataset.attrs.items() if key != table_name
    }
    return dataset


@shares_param_docs
def load_processing_set_msv2(lazy_input_data, load_sub_datasets=False):
    """Read a node task's lazily indexed data into a processing set.

    Each dataset is computed into a new one (the lazy datasets in the task's
    parameters stay unread, so nothing is held for the task's life), and its
    baseline antenna names are rebuilt exactly from their codes. The data
    variables are made NumPy arrays that are C-contiguous and writeable (the
    imaging weights are computed in place in ``WEIGHT``); an array is copied
    only when it is not already so.

    Parameters
    ----------
    lazy_input_data : dict
        ``{ms_name: xarray.Dataset}`` of one task, from
        :func:`add_lazy_input_data`.
    load_sub_datasets : bool, optional
        If true, each MSv4 also gets the sub-datasets that describe its
        observation: ``antenna_xds``, the field and source dataset of the data
        group and, if the data have one, ``pointing_xds`` with its
        ``POINTING_BEAM``; and the coordinate ``field_name`` on ``time``. The
        selection of the main dataset does not cut the sub-datasets: one on the
        axis ``time`` gets an axis of its own (``time_pointing``,
        ``time_field_and_source``) if the task selects times. Default ``False``.

    Returns
    -------
    xarray.DataTree
        One child per MSv4, as
        :func:`~astroviper.utils.io.chunk_io.load_processing_set`
        returns it: the four data-group variables, the coordinates
        ``frequency``, ``polarization``, ``baseline_antenna1_name`` and
        ``baseline_antenna2_name`` (the MSv4's own values: the converted
        processing set's) and ``attrs["data_groups"]``.

    Raises
    ------
    ValueError
        If ``load_sub_datasets`` is true and ``lazy_input_data`` was made
        without the sub-datasets.
    xradio.measurement_set.MSv2ChangedError
        If the Measurement Set changed after it was opened (see
        :func:`is_fatal_load_error`).
    """
    import numpy as np
    import xarray as xr

    from astroviper.utils.io.measurement_set_v4 import add_sub_dataset

    nodes, sub_datasets = {}, {}
    for path, lazy_dataset in lazy_input_data.items():
        if "/" in path:  # <ms_name>/<name of the sub-dataset>
            sub_datasets[path] = lazy_dataset
            continue
        dataset = lazy_dataset.compute()
        for table_name in _NAME_CODES:
            dataset = _decode_names(dataset, table_name)
        for name, variable in dataset.data_vars.items():
            values = variable.values
            if not (values.flags.c_contiguous and values.flags.writeable):
                dataset[name] = variable.copy(data=np.array(values, order="C"))
        nodes[path] = dataset
    ps_xdt = xr.DataTree.from_dict(nodes)
    if load_sub_datasets:
        if nodes and not sub_datasets:
            raise ValueError(
                "lazy_input_data has no sub-datasets: add_lazy_input_data adds them "
                "with load_sub_datasets=True."
            )
        for path, lazy_dataset in sub_datasets.items():
            ms_name, name = path.split("/")
            add_sub_dataset(ps_xdt[ms_name], name, lazy_dataset.compute())
    return ps_xdt


def is_fatal_load_error(error):
    """Whether a node task's data-load error must abort the run.

    A node task skips a chunk whose data cannot be read, but an
    ``xradio.measurement_set.MSv2ChangedError`` means the Measurement Set
    changed after the distributed application opened it: the graph no longer
    describes it, so every remaining task would be inconsistent.

    Parameters
    ----------
    error : BaseException
        The exception raised while loading a task's data.

    Returns
    -------
    bool
        ``True`` for an ``MSv2ChangedError``; ``False`` for any other error,
        and always when XRADIO has no ``xradio_msv2`` engine.
    """
    try:
        from xradio.measurement_set import MSv2ChangedError
    except ImportError:
        return False
    return isinstance(error, MSv2ChangedError)
