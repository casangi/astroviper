"""Pytest plugin for test sessions that run under a kernel selection.

Usage, from the repository root::

    python -m pytest -p tests.kernels_plugin --kernels=hogbom=fast <paths>

Options (``pytest -p tests.kernels_plugin --help``):

* ``--kernels=<kernel>=<impl>[,...]`` (required): the selection, with
  explicit tokens only (a bare ``<impl>`` default is refused, so the session
  states exactly which kernels it is about), such as
  ``dft=fast,hogbom=gpu,asp=fast``;
* ``--kernels-path=shims|parameter`` (default ``shims``): how the selection
  reaches the code, below;
* ``--kernels-trace=DIR`` (default: a fresh temporary directory): the trace
  directory, which every selected call writes to, in this process and in the
  Dask workers that the tests start;
* ``--kernels-gpu-min-size=N`` (default 0): the GPU floor of every kernel
  selected as ``gpu``, so that by default the GPU runs the tests' planes,
  which are mostly below its own default floor;
* ``--kernels-gpu-memory-limit=LIMIT`` (default: none): a byte count or a
  percentage such as ``25%`` of the device memory.

They make the session's ``kernels`` value (see :mod:`astroviper._kernels`)::

    {"selection": <--kernels>, "trace": <--kernels-trace>,
     "gpu_min_size": {<kernel selected as gpu>: <--kernels-gpu-min-size>, ...},
     "gpu_memory_limit": <--kernels-gpu-memory-limit>}  # when it is given

``--kernels-path=shims`` (the default) rebinds the reference entries, so that
every call made with ``kernels=None`` runs the selection:

* an import hook (``sys.meta_path``), installed before the conftests load,
  rebinds the entries of each module of ``SHIMS`` right after the module
  runs, to a wrapper that runs the value (``astroviper._kernels._switch.wrap``);
* at ``pytest_configure`` the modules imported before the hook are rebound,
  and the copies of an original entry that ``astroviper`` and test modules
  hold by name are replaced, except in ``astroviper._kernels`` and the
  extension modules (``*_ext``), whose copies are the references that the
  implementations call;
* Dask workers install the same hook: the plugin adds a script to Dask's
  ``distributed.worker.preload`` configuration, which a nanny hands to every
  worker it starts.

Calls that pass ``kernels`` themselves run their own value.
``--kernels-path=parameter`` rebinds nothing: the value becomes the default of
the ``kernels`` parameter of the distributed applications of ``DRIVERS``, so
that every test that calls one runs the selection through the parameter
(schema, validation, ``input_params``, node tasks, processing functions and
call sites), in this process and in Dask workers alike. An edge between two
of them (delphi to the cube and PSF drivers, the simulate report to the PSF
driver) is not tested this way, since both defaults are the value.

A session passes only if the selected implementations really ran, not just
the reference behind them. The plugin:

* validates the value with ``parse_kernels`` after collection (so that the
  session imports its modules in the same order as one without the plugin);
* attributes each trace record, by its start time, to the test file that was
  running (setup, call or teardown), and prints the calls per file, kernel,
  entry, impl, path and error;
* fails the session when a collected file of ``MANIFEST`` made no call that
  executed the selected implementation of an entry it lists for a selected
  kernel (a call executes it on the paths of ``EXECUTED_PATHS``; a file that
  declines it by design, ``DECLINED_BY_DESIGN``, needs one call that reached
  it without raising, on any path), or when any record ran an implementation
  other than the session's selection (another selection leaked into the
  trace); with ``--kernels-path=parameter`` only the files of
  ``PARAMETER_PATH_REQUIRED`` are required, and the others are reported;
* provides the ``kernel_trace`` fixture for tests that assert the path taken
  by their own calls.
"""

import argparse
import bisect
import importlib
import inspect
import json
import re
import sys
import tempfile
import time
import weakref
from collections import Counter
from pathlib import Path

import pytest

_DA = "tests/unit/distributed_applications"
_NT = "tests/unit/node_tasks"
_PF = "tests/unit/processing_functions"
_DFT = {"dft": ("dft_predict",)}
_ASP_CUBE = {"asp": ("clean_cube",)}
_HOGBOM_CUBE = {"hogbom": ("clean_cube",)}
_HOGBOM_BOTH = {"hogbom": ("clean_cube", "clean_cube_many_threads")}
_FFT = {"fft": ("ifft_uv_to_lm", "fft_lm_to_uv")}
_RESPONSE = {"fft": ("subtract_convolution",)}
_GRID = {
    "grid": ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid")
}
_GRID_UV = {"grid": ("anti_alias_grid_uv_sampling",)}
_GRID_DEGRID = {"grid": ("anti_alias_degrid",)}
_WEIGHTS = {"weights": ("grid_imaging_weights", "degrid_imaging_weights")}
_DFT_IMAGE = {"dft_image": ("dft_image", "dft_image_uv_sampling")}
_DFT_IMAGE_UV = {"dft_image": ("dft_image_uv_sampling",)}
_VIS = {"vis": ("calculate_visibilities",)}
_AW = {"aw": ("aw_projection_grid", "aw_projection_degrid")}
_AW_IMAGE = {"aw_image": ("aw_projection_image", "aw_projection_predict")}
_BEAM_IMAGE = {"aw": ("aw_projection_grid",), "aw_image": ("aw_projection_image",)}
_BEAM_PREDICT = {
    "aw": ("aw_projection_degrid",),
    "aw_image": ("aw_projection_predict",),
}
_W_IMAGE = {"w_image": ("w_projection_image", "w_projection_predict")}

#: ``{test file: {kernel: entries}}``: the files whose calls (in process or in
#: Dask workers) execute these hooked entries, measured on the sharded
#: ``tests/unit`` run with every kernel switched to ``ref`` (and the component
#: file that the DFT's verification switches; for ``fft``, the files that test
#: the uv <-> lm transforms, feather and the response of a residual, measured under
#: ``fft=gpu``; for ``grid`` and
#: ``weights``, the sharded run with ``grid=ref,weights=ref`` of the tree with main
#: 3c2b3ec0; for ``dft_image``, the sharded run with ``dft_image=fast`` and a run
#: of the two component files that image by the DFT; for ``vis``, the files of the
#: simulator, of the exact prediction and of the weight matrix; for ``aw``, ``aw_image``
#: and ``w_image``, those of the gridders with beams or w layers, of their products and of
#: the images and predictions with these gridders). A switched session
#: fails when a collected file listed here executes none of the selected
#: implementation of one of its entries for an explicitly selected kernel (or,
#: for the files of ``DECLINED_BY_DESIGN``, reaches none). Other files are
#: counted and printed, not required.
MANIFEST = {
    f"{_DA}/imaging/test_config_preflight.py": {
        "grid": ("anti_alias_grid", "anti_alias_grid_uv_sampling")
    }
    | _WEIGHTS,
    f"{_DA}/imaging/test_continuum.py": _GRID | _HOGBOM_CUBE | _WEIGHTS,
    f"{_DA}/imaging/test_continuum_cube_agreement.py": _ASP_CUBE | _GRID | _HOGBOM_CUBE,
    f"{_DA}/imaging/test_continuum_dft.py": _DFT | _DFT_IMAGE | _GRID | _HOGBOM_CUBE,
    f"{_DA}/imaging/test_continuum_gridding_kernel.py": _GRID | _HOGBOM_CUBE,
    f"{_DA}/imaging/test_continuum_polarization.py": _GRID | _HOGBOM_CUBE | _WEIGHTS,
    f"{_DA}/imaging/test_early_imaging_capabilities.py": _GRID,
    f"{_DA}/imaging/test_feather.py": _FFT,
    f"{_DA}/imaging/test_image_cube_cycle_control_record.py": _GRID | _HOGBOM_CUBE,
    f"{_DA}/imaging/test_image_cube_mosaic.py": _BEAM_IMAGE,
    f"{_DA}/imaging/test_image_cube_single_field.py": _GRID | _HOGBOM_CUBE | _WEIGHTS,
    f"{_DA}/imaging/test_image_cube_single_field_beam_models.py": _AW | _AW_IMAGE,
    f"{_DA}/imaging/test_image_cube_single_field_delphi.py": _GRID
    | _HOGBOM_CUBE
    | _WEIGHTS,
    f"{_DA}/imaging/test_image_cube_single_field_dft.py": _DFT
    | _DFT_IMAGE
    | _GRID
    | _HOGBOM_CUBE,
    f"{_DA}/imaging/reports_generation/test_image_cube_single_field_report.py": _GRID
    | _HOGBOM_CUBE,
    f"{_DA}/imaging/test_point_spread_function_cube_single_field.py": _DFT_IMAGE_UV
    | _GRID_UV,
    f"{_DA}/imaging/test_restoring_beam.py": _GRID,
    f"{_DA}/simulation/test_simulate_processing_set.py": _DFT | _GRID_UV | _VIS,
    f"{_NT}/imaging/test_continuum.py": _ASP_CUBE,
    f"{_NT}/imaging/test_node_task_science.py": _GRID | _HOGBOM_CUBE,
    f"{_NT}/imaging/test_point_spread_function_cube_single_field.py": _GRID_UV,
    f"{_NT}/simulation/test_simulate_processing_set_node_task.py": _VIS,
    f"{_PF}/imaging/config_check/test_spatial_hessian.py": _GRID_UV,
    f"{_PF}/imaging/gridders/test_anti_alias_degrid_cpp.py": _GRID_DEGRID,
    f"{_PF}/imaging/gridders/test_anti_alias_grid_cpp.py": {
        "grid": ("anti_alias_grid", "anti_alias_degrid")
    },
    f"{_PF}/imaging/gridders/test_anti_alias_grid_uv_sampling_cpp.py": _GRID_UV,
    f"{_PF}/imaging/gridders/aw_projection/test_aw_projection_grid_cpp.py": _AW,
    f"{_PF}/imaging/gridders/aw_projection/test_gridder_aw_projection.py": _AW
    | _AW_IMAGE,
    f"{_PF}/imaging/gridders/w_projection/test_gridder_w_projection.py": _W_IMAGE,
    f"{_PF}/imaging/gridders/test_layered_gridders.py": _AW | _AW_IMAGE | _W_IMAGE,
    f"{_PF}/imaging/gridders/test_measurement_sets.py": _AW | _AW_IMAGE | _W_IMAGE,
    f"{_PF}/imaging/imaging_setup/imaging_weighting/test_grid_imaging_weights.py": _WEIGHTS,
    f"{_PF}/imaging/imaging_setup/imaging_weighting/test_grid_imaging_weights_cpp.py": _WEIGHTS,
    f"{_PF}/imaging/imaging_setup/imaging_weighting/test_weight_grid_mapping.py": _WEIGHTS,
    f"{_PF}/imaging/gridders/direct_fourier_transform/test_direct_fourier_transform_cpp.py": _DFT
    | _DFT_IMAGE,
    f"{_PF}/imaging/model_update/deconvolvers/test_aspclean.py": {
        "asp": ("clean", "clean_cube")
    },
    f"{_PF}/imaging/test_continuum.py": {"grid": ("anti_alias_grid",)},
    f"{_PF}/imaging/test_continuum_dft.py": _DFT | _DFT_IMAGE,
    f"{_PF}/imaging/test_continuum_variants.py": _ASP_CUBE | _HOGBOM_CUBE,
    f"{_PF}/imaging/model_update/test_deconvolution.py": _ASP_CUBE | _HOGBOM_BOTH,
    f"{_PF}/imaging/gridders/anti_alias/test_degrid_visibility_grid.py": _GRID_DEGRID,
    f"{_PF}/imaging/gridders/direct_fourier_transform/test_direct_fourier_transform.py": _DFT
    | _DFT_IMAGE
    | _GRID,
    f"{_PF}/imaging/test_exact_psf_subtraction.py": _GRID | _HOGBOM_BOTH | _WEIGHTS,
    f"{_PF}/imaging/test_feather.py": _FFT,
    f"{_PF}/imaging/test_image_cube_mosaic.py": _BEAM_IMAGE,
    f"{_PF}/imaging/test_image_cube_single_field.py": _AW | _AW_IMAGE,
    f"{_PF}/imaging/model_update/test_subtract_response.py": _RESPONSE,
    f"{_PF}/imaging/normalization/test_fft_ifft.py": _FFT,
    f"{_PF}/imaging/normalization/test_fft_plane_dimensions.py": _FFT,
    f"{_PF}/imaging/normalization/test_weight_matrix.py": _VIS,
    f"{_PF}/imaging/residual_update/test_degrid_sky_model.py": _BEAM_PREDICT,
    f"{_PF}/imaging/residual_update/test_get_visibility_grid.py": _GRID_DEGRID,
    f"{_PF}/imaging/residual_update/test_predict_sky_model.py": _BEAM_PREDICT,
    f"{_PF}/imaging/model_update/deconvolvers/test_hogbom_clean.py": _HOGBOM_BOTH,
    f"{_PF}/imaging/model_update/test_hogbom_many_threads.py": _HOGBOM_BOTH,
    f"{_PF}/imaging/model_update/deconvolvers/test_hogbom_stop_tests.py": _HOGBOM_BOTH,
    f"{_PF}/imaging/imaging_setup/imaging_weighting/test_imaging_weights.py": _WEIGHTS,
    f"{_PF}/imaging/model_update/test_iteration_history.py": _ASP_CUBE | _HOGBOM_BOTH,
    f"{_PF}/imaging/test_max_cycles_auto.py": _ASP_CUBE | _GRID | _HOGBOM_CUBE,
    f"{_PF}/imaging/residual_update/test_residual_update.py": _GRID,
    f"{_PF}/imaging/imaging_setup/test_weighting_frequency_policy.py": _WEIGHTS,
    f"{_PF}/imaging/imaging_setup/test_wide_field_products.py": _BEAM_IMAGE,
    f"{_PF}/imaging/utils/test_frequency_mapping.py": _GRID,
    f"{_PF}/simulation/test_calculate_visibilities.py": _VIS,
    f"{_PF}/simulation/test_extended_components.py": _VIS,
    f"{_PF}/simulation/test_limb_darkened_disk.py": _VIS,
    f"{_PF}/simulation/test_sky_components.py": _VIS,
    f"{_PF}/simulation/test_sky_image_visibilities.py": _DFT | _GRID_DEGRID | _VIS,
    f"{_PF}/simulation/test_w_term_and_gaussian_ring.py": _VIS,
    f"{_PF}/visibility_prediction/test_calculate_visibilities_cpp.py": _VIS,
    f"{_PF}/visibility_prediction/test_point_source_visibilities.py": _VIS,
    f"{_PF}/test_serialized_buffers.py": _GRID | _WEIGHTS,
    "tests/component/test_extended_source_simulated.py": _DFT | _DFT_IMAGE,
    "tests/component/test_single_channel_imaging_consistency.py": _DFT
    | _DFT_IMAGE
    | _HOGBOM_CUBE,
}

_HISTORY = (
    "its asp calls record the iteration history (record_iteration_history=True), "
    "which asp=gpu routes to asp=fast by design: an exact sum of squares at every "
    "iteration (asp-gpu DESIGN §9; measured under asp=gpu, L5 step 4)"
)
_DOUBLE = "its calls are in double precision, which vis=gpu hands over to vis=fast"

#: ``{(kernel, impl): {test file: reason}}``: files of ``MANIFEST`` whose calls
#: all decline that implementation by design (measured under that selection;
#: ``asp=gpu``: its calls that run no device step are routed to ``asp=fast``;
#: ``vis=gpu``: its calls in double precision are routed to ``vis=fast``):
#: their calls are parity evidence, so instead of an executed call they need
#: one call of the implementation that did not raise (on any path, declined
#: included), which shows that their calls go through the hook. The others
#: must execute it. ``dft=fast`` has none: the four files whose w != 0 calls
#: declined it execute them on path B.
DECLINED_BY_DESIGN = {
    ("asp", "gpu"): {
        f"{_PF}/imaging/model_update/test_iteration_history.py": _HISTORY,
        f"{_PF}/imaging/test_max_cycles_auto.py": _HISTORY,
    },
    ("vis", "gpu"): {
        file: _DOUBLE for file, kernels in MANIFEST.items() if "vis" in kernels
    },
}


#: Files of ``MANIFEST`` that ``--kernels-path=parameter`` requires: those
#: whose calls go through a distributed application. The calls of the others
#: are the processing functions' own, with ``kernels=None``: they are reported.
PARAMETER_PATH_REQUIRED = (f"{_DA}/", "tests/component/")

_IMAGING = "astroviper.processing_functions.imaging"

#: ``{module: ((kernel, entries), ...)}``: the modules whose reference entries
#: ``--kernels-path=shims`` rebinds, which are the shims of the kernels'
#: reference extensions, and ``normalization.fourier_transform`` and the modules of the
#: gridders with w layers, whose entries are their own functions
#: (``astroviper._kernels._switch``'s ``_REGISTRY``,
#: ``_PYTHON_REFERENCE`` and ``_ENTRIES``), with the kernels whose entries each
#: one holds: the dft shim holds those of ``dft`` and ``dft_image``, whose
#: references share its extension.
SHIMS = {
    f"{_IMAGING}.gridders.direct_fourier_transform.direct_fourier_transform_cpp": (
        ("dft", ("dft_predict",)),
        ("dft_image", ("dft_image", "dft_image_uv_sampling")),
    ),
    f"{_IMAGING}.model_update.deconvolvers.hogbom": (
        ("hogbom", ("clean_cube", "clean_cube_many_threads")),
    ),
    f"{_IMAGING}.model_update.deconvolvers.aspclean": (
        ("asp", ("clean", "clean_cube")),
    ),
    f"{_IMAGING}.normalization.fourier_transform": (
        ("fft", ("ifft_uv_to_lm", "fft_lm_to_uv", "subtract_convolution")),
    ),
    f"{_IMAGING}.gridders.anti_alias.anti_alias_grid_cpp": (
        (
            "grid",
            ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid"),
        ),
    ),
    f"{_IMAGING}.imaging_setup.imaging_weighting.grid_imaging_weights_cpp": (
        ("weights", ("grid_imaging_weights", "degrid_imaging_weights")),
    ),
    "astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp": (
        ("vis", ("calculate_visibilities",)),
    ),
    f"{_IMAGING}.gridders.aw_projection.aw_projection_grid_cpp": (
        ("aw", ("aw_projection_grid", "aw_projection_degrid")),
    ),
    f"{_IMAGING}.gridders.aw_projection.aw_projection_image": (
        ("aw_image", ("aw_projection_image", "aw_projection_predict")),
    ),
    f"{_IMAGING}.gridders.w_projection.gridder_w_projection": (
        ("w_image", ("w_projection_image", "w_projection_predict")),
    ),
}

_APPLICATIONS = "astroviper.distributed_applications"

#: ``(module, function)`` of the distributed applications whose ``kernels``
#: default ``--kernels-path=parameter`` sets.
DRIVERS = (
    (f"{_APPLICATIONS}.imaging.feather", "feather"),
    (
        f"{_APPLICATIONS}.imaging.image_continuum_single_field",
        "image_continuum_single_field",
    ),
    (f"{_APPLICATIONS}.imaging.image_cube_mosaic", "image_cube_mosaic"),
    (f"{_APPLICATIONS}.imaging.image_cube_single_field", "image_cube_single_field"),
    (
        f"{_APPLICATIONS}.imaging.image_cube_single_field_delphi",
        "image_cube_single_field_delphi",
    ),
    (
        f"{_APPLICATIONS}.imaging.point_spread_function_cube_single_field",
        "point_spread_function_cube_single_field",
    ),
    (f"{_APPLICATIONS}.simulation.simulate_processing_set", "simulate_processing_set"),
)

_STATE = "kernels_plugin_state"  # the name of the session's KernelsPlugin


def _explicit_selection(text):
    """``{kernel: impl}`` of the tokens of ``--kernels``; refuses bare defaults."""
    selection = {}
    for token in text.split(","):
        kernel, equals, name = token.partition("=")
        if not equals or kernel in ("", "*"):
            raise pytest.UsageError(
                f"--kernels={text!r}: the kernels plugin needs explicit "
                "<kernel>=<impl> tokens, not a default"
            )
        selection[kernel] = name
    return selection


def _size_argument(text):
    """The value of ``--kernels-gpu-min-size``: an integer >= 0."""
    if not re.fullmatch(r"[0-9]+", text):
        raise argparse.ArgumentTypeError(f"{text!r}: expected an integer >= 0")
    return int(text)


def _memory_limit_argument(text):
    """The value of ``--kernels-gpu-memory-limit`` as ``kernels`` takes it: a
    byte count is an ``int``, anything else (a percentage such as ``25%``)
    stays the ``str`` given; ``parse_kernels`` checks it."""
    return int(text) if re.fullmatch(r"[0-9]+", text) else text


def session_value(text, trace_dir, gpu_min_size=0, gpu_memory_limit=None):
    """The session's ``kernels`` value (see the module docstring).

    Parameters
    ----------
    text : str
        ``--kernels``: explicit ``<kernel>=<impl>`` tokens.
    trace_dir : str
        The trace directory.
    gpu_min_size : int
        The GPU floor of every kernel that ``text`` selects as ``gpu``.
    gpu_memory_limit : int, str or None
        ``kernels["gpu_memory_limit"]``; ``None`` leaves the key out.
    """
    floors = {
        kernel: gpu_min_size
        for kernel, name in _explicit_selection(text).items()
        if name == "gpu"
    }
    value = {"selection": text, "trace": trace_dir, "gpu_min_size": floors}
    if gpu_memory_limit is not None:
        value["gpu_memory_limit"] = gpu_memory_limit
    return value


def _records(trace_dir, since):
    """``(records, undecodable)``: the trace records of every process that
    started at or after ``since``, and the number of lines that are not a
    record (such as a line cut short by a killed process)."""
    records, undecodable = [], 0
    for path in sorted(Path(trace_dir).glob("kernels-*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    recent = record["t_start"] >= since
                except (ValueError, KeyError, TypeError):
                    undecodable += 1
                    continue
                if recent:
                    records.append(record)
    return records, undecodable


#: The paths that execute an implementation which reports its path per call
#: (``astroviper._kernels._switch.report_path``); any other implementation
#: executes on the path named after it. A ``dft=fast`` call executes it on
#: path ``"S"`` or ``"B"``; one that ``declined`` ran the reference behind the
#: fast entry's checks: parity evidence, not an execution of the fast kernel.
#: A ``hogbom=gpu``, ``fft=gpu``, ``asp=gpu``, ``grid=gpu``, ``dft=gpu``,
#: ``weights=gpu``, ``vis=gpu``, ``aw_image=gpu`` or ``w_image=gpu`` call that was
#: ``routed`` or ``declined`` ran on the CPU (an ``asp=gpu`` call is ``"gpu"`` only
#: when a plane ran device
#: steps, INTEGRATION P5; a ``grid=gpu`` degrid whose later rows the CPU ran is
#: still ``"gpu"``; a ``dft=gpu`` call executes it on the device, path ``"gpu"``
#: or ``"gpu_s"``, and one on ``"B"`` was run by ``dft=fast``, with a plane on
#: another engine than R; L4b's G7, M: gpu_s in 6 of the 8 MANIFEST DFT files).
#: ``grid=ref1`` reports no path: each of its calls executes it, on path
#: ``"ref1"``. A ``dft_image=fast`` call executes it on path ``"I"`` (engine IR)
#: or ``"X"`` (engine XA, where the grid folds; L9b's G7, M: 7 MANIFEST entries
#: ran on "X" only); one that ``declined`` ran the reference. A
#: ``dft_image=gpu`` call executes it on the device, path ``"gpu"``; a
#: ``routed`` one ran the fast imager's engine IR on the CPU (or the reference),
#: a ``declined`` one the reference (R2i's G7, M: "gpu" for every entry of the 8
#: MANIFEST imager files).
EXECUTED_PATHS = {
    ("dft", "fast"): ("S", "B"),
    ("hogbom", "gpu"): ("gpu",),
    ("fft", "gpu"): ("gpu",),
    ("asp", "gpu"): ("gpu",),
    ("grid", "gpu"): ("gpu",),
    ("dft", "gpu"): ("gpu", "gpu_s"),
    ("dft_image", "fast"): ("I", "X"),
    ("weights", "gpu"): ("gpu",),
    ("dft_image", "gpu"): ("gpu",),
    ("vis", "gpu"): ("gpu",),
    ("aw_image", "gpu"): ("gpu",),
    ("w_image", "gpu"): ("gpu",),
}


def _reached(record, selection):
    """Whether a traced call of the implementation that ``selection``
    (``{kernel: impl}``) selects for its kernel returned without raising, on
    any of its paths."""
    return record.get("error") is None and record["impl"] == selection.get(
        record["kernel"]
    )


def _executed(record, selection):
    """Whether a traced call ran, without raising, the implementation that
    ``selection`` (``{kernel: impl}``) selects for its kernel."""
    name = selection.get(record["kernel"])
    paths = EXECUTED_PATHS.get((record["kernel"], name), (name,))
    return _reached(record, selection) and record["path"] in paths


def _attribute(records, intervals):
    """Test file running at the start of each record (``None`` between tests).

    ``intervals`` are the ``(start, end, file)`` of the tests in run order.
    """
    starts = [start for start, _, _ in intervals]
    files = []
    for record in records:
        i = bisect.bisect_right(starts, record["t_start"]) - 1
        inside = i >= 0 and record["t_start"] <= intervals[i][1]
        files.append(intervals[i][2] if inside else None)
    return files


def summarize(records, explicit, effective, intervals, collected):
    """The session's verdict on its trace records.

    Parameters
    ----------
    records : list of dict
        Trace records of the session.
    explicit, effective : dict
        ``{kernel: impl}`` the session names, and the full selection it makes.
    intervals : list of tuple
        ``(start, end, file)`` of each test run, in run order.
    collected : set of str
        Collected test files, relative to the root directory.

    Returns
    -------
    counts : Counter
        Calls per ``(file, kernel, entry, impl, path, error)``.
    missing : list of str
        ``"<file>: <kernel>.<entry>=<impl>"`` for each manifest entry of a
        collected file, for an explicitly selected kernel, that no call
        executed (that no call reached, for a file of
        ``DECLINED_BY_DESIGN``).
    foreign : Counter
        Calls per ``(kernel, impl)`` of an implementation the session does
        not select.
    """
    files = _attribute(records, intervals)
    counts = Counter(
        (f, r["kernel"], r["entry"], r["impl"], r["path"], r.get("error"))
        for f, r in zip(files, records, strict=True)
    )
    executed, reached = Counter(), Counter()
    for f, r in zip(files, records, strict=True):
        executed[f, r["kernel"], r["entry"]] += _executed(r, effective)
        reached[f, r["kernel"], r["entry"]] += _reached(r, effective)

    def satisfied(path, kernel, entry):
        by_design = path in DECLINED_BY_DESIGN.get((kernel, explicit[kernel]), ())
        return (reached if by_design else executed)[path, kernel, entry] > 0

    missing = [
        f"{path}: {kernel}.{entry}={explicit[kernel]}"
        for path in sorted(collected & MANIFEST.keys())
        for kernel, entries in MANIFEST[path].items()
        if kernel in explicit
        for entry in entries
        if not satisfied(path, kernel, entry)
    ]
    foreign = Counter(
        (r["kernel"], r["impl"])
        for r in records
        if r["impl"] != effective.get(r["kernel"])
    )
    return counts, missing, foreign


_finder = None  # this process's import hook (_Finder), once installed
_made = weakref.WeakSet()  # the wrappers that rebound an entry
_originals = {}  # id(original entry) -> (original, its wrapper)
_undo = []  # (module, name, previous value) of each rebinding, in order


def _set(module, name, value):
    _undo.append((module, name, getattr(module, name)))
    setattr(module, name, value)


def _rebind(module, value):
    """Rebind the entries of ``module``, a module of ``SHIMS``, to wrappers that
    run ``value``, those of each kernel that it holds. An invalid value rebinds
    nothing: the session refuses it after collection."""
    from astroviper._kernels import parse_kernels
    from astroviper._kernels._switch import wrap

    try:
        parse_kernels(value)
    except (TypeError, ValueError):
        return
    for kernel, entries in SHIMS[module.__name__]:
        for entry in entries:
            original = getattr(module, entry)
            if original in _made:
                continue
            wrapper = wrap(value, kernel, original)
            _made.add(wrapper)
            _originals[id(original)] = (original, wrapper)
            _set(module, entry, wrapper)


class _Loader:
    """The loader of a module of ``SHIMS``, which rebinds the module's entries
    right after the module runs; the rest is the wrapped loader's."""

    def __init__(self, loader, value):
        self._loader = loader
        self._value = value

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _rebind(module, self._value)


class _Finder:
    """The import hook of ``--kernels-path=shims``: for a module of ``SHIMS``,
    the spec that the other finders give, with its loader wrapped. It imports
    nothing itself."""

    def __init__(self, value):
        self.value = value

    def find_spec(self, name, path, target=None):
        if name not in SHIMS:
            return None
        for finder in sys.meta_path:
            find_spec = getattr(finder, "find_spec", None)
            if finder is self or find_spec is None:
                continue
            spec = find_spec(name, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _Loader(spec.loader, self.value)
                return spec
        return None


def _install_finder(value):
    global _finder
    if _finder is None:
        _finder = _Finder(value)
        sys.meta_path.insert(0, _finder)


def _swept(name, module, tests):
    """Whether the copies of original entries that ``module`` holds are
    replaced: in ``astroviper`` and the test modules (under ``tests``), but not
    in ``astroviper._kernels`` nor in an extension module (``*_ext``), whose
    copies are the references that the implementations call (``fast/dft``'s
    ``_reference_predict`` is the extension's own ``dft_predict``: its wrapper
    there would make a declined ``dft=fast`` call recurse)."""
    parts = name.split(".")
    if parts[0] == "astroviper":
        return parts[:2] != ["astroviper", "_kernels"] and not parts[-1].endswith(
            "_ext"
        )
    try:
        return Path(module.__file__).resolve().is_relative_to(tests)
    except (AttributeError, TypeError, OSError):
        return False


def _rebind_imported(value):
    """Rebind the modules of ``SHIMS`` that are imported already, then replace
    the copies of their original entries that other modules hold by name
    (``_swept``)."""
    for name in SHIMS:
        module = sys.modules.get(name)
        if module is not None:
            _rebind(module, value)
    if not _originals:
        return
    tests = Path(__file__).resolve().parent
    for name, module in list(sys.modules.items()):
        namespace = getattr(module, "__dict__", None)
        if name in SHIMS or not isinstance(namespace, dict):
            continue
        if not _swept(name, module, tests):
            continue
        for attribute, held in list(namespace.items()):
            pair = _originals.get(id(held))
            if pair is not None and pair[0] is held:
                _set(module, attribute, pair[1])


def install(value):
    """Make this process run ``value`` as ``--kernels-path=shims`` does: the
    import hook, then the modules imported already. The Dask workers' preload
    calls it; a process that has the hook already (the session's own, or a
    worker that runs in it) is left as it is."""
    if _finder is None:
        _install_finder(value)
        _rebind_imported(value)


def _restore():
    """Undo the rebindings and remove the import hook."""
    global _finder
    while _undo:
        module, name, previous = _undo.pop()
        setattr(module, name, previous)
    _originals.clear()
    if _finder in sys.meta_path:
        sys.meta_path.remove(_finder)
    _finder = None


def _preload_script(value):
    """The Dask worker preload of ``--kernels-path=shims``: the text of a
    script that puts this repository on ``sys.path`` and calls ``install`` with
    the session's value, written out literally."""
    root = str(Path(__file__).resolve().parents[1])
    return (
        "import sys\n"
        f"if {root!r} not in sys.path:\n"
        f"    sys.path.insert(0, {root!r})\n"
        "from tests.kernels_plugin import install\n"
        f"install({value!r})\n"
    )


class KernelsPlugin:
    def __init__(self, value, path="shims"):
        self.value = value
        self.path = path
        self.selection = _explicit_selection(value["selection"])
        self.effective = None
        self.trace_dir = value["trace"]
        self.started = time.time()
        self.root = None
        self.collected = set()
        self.intervals = []
        self.counts = Counter()
        self.missing = []
        self.reported = []
        self.foreign = Counter()
        self.undecodable = 0
        self._dask_config = None
        self._defaults = []  # (driver function, its previous kernels default)

    def pytest_configure(self, config):
        if self.path != "shims":
            return
        _rebind_imported(self.value)
        import dask.config

        preloads = dask.config.get("distributed.worker.preload", default=None) or []
        script = _preload_script(self.value)
        self._dask_config = dask.config.set(
            {"distributed.worker.preload": [*preloads, script]}
        )

    def pytest_unconfigure(self, config):
        if self._dask_config is not None:
            self._dask_config.__exit__(None, None, None)
        while self._defaults:
            function, previous = self._defaults.pop()
            function.__kwdefaults__["kernels"] = previous
        if self.path == "shims":
            _restore()

    def _set_driver_defaults(self):
        """Make the value the ``kernels`` default of each driver of ``DRIVERS``
        (the function under its decorators, which apply no defaults)."""
        for module_name, name in DRIVERS:
            module = importlib.import_module(module_name)
            function = inspect.unwrap(getattr(module, name))
            defaults = function.__kwdefaults__
            if not defaults or "kernels" not in defaults:
                raise pytest.UsageError(
                    f"kernels plugin: {module_name}.{name} has no keyword-only "
                    "kernels parameter"
                )
            self._defaults.append((function, defaults["kernels"]))
            defaults["kernels"] = self.value

    def _required(self, item):
        """Whether a ``missing`` item (``"<file>: ..."``) fails the session."""
        return self.path != "parameter" or item.startswith(PARAMETER_PATH_REQUIRED)

    def _relative(self, path):
        try:
            return Path(path).relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def pytest_collection_finish(self, session):
        from astroviper._kernels import parse_kernels

        try:
            self.effective = dict(parse_kernels(self.value).selection)
        except (TypeError, ValueError) as e:
            raise pytest.UsageError(f"kernels plugin: {e}") from None
        if self.path == "parameter":
            self._set_driver_defaults()
        self.root = session.config.rootpath
        self.collected = {self._relative(item.path) for item in session.items}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        start = time.time()
        yield
        self.intervals.append((start, time.time(), self._relative(item.path)))

    def pytest_sessionfinish(self, session):
        if self.effective is None:  # the selection is invalid
            return
        records, self.undecodable = _records(self.trace_dir, self.started)
        self.counts, missing, self.foreign = summarize(
            records, self.selection, self.effective, self.intervals, self.collected
        )
        self.missing = [item for item in missing if self._required(item)]
        self.reported = [item for item in missing if not self._required(item)]
        failed = self.missing or self.foreign
        if failed and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        write = terminalreporter.write_line
        terminalreporter.section("kernels plugin")
        write(f"--kernels-path={self.path}, kernels={self.value!r}")
        for key, n in sorted(self.counts.items(), key=lambda kv: str(kv[0])):
            path, kernel, entry, name, taken, error = key
            raised = f" error={error}" if error else ""
            write(
                f"  {path or '(between tests)'}: {kernel}.{entry} "
                f"impl={name} path={taken}{raised}: {n} calls"
            )
        if self.undecodable:
            write(f"  {self.undecodable} undecodable trace lines skipped", yellow=True)
        for (kernel, name), n in sorted(self.foreign.items()):
            write(
                f"FAILED: {n} calls ran {kernel}={name}, which this session "
                "does not select",
                red=True,
            )
        for item in self.missing:
            write(f"FAILED: no call executed {item}", red=True)
        for item in self.reported:
            write(
                f"not required with --kernels-path=parameter: no call executed {item}",
                yellow=True,
            )


def pytest_addoption(parser):
    group = parser.getgroup(
        "kernels", "AstroVIPER kernel selection (tests/kernels_plugin.py)"
    )
    group.addoption(
        "--kernels",
        metavar="SELECTION",
        default=None,
        help="the kernel selection the session runs, in explicit "
        "<kernel>=<impl> tokens, such as dft=fast,hogbom=gpu,asp=fast (required)",
    )
    group.addoption(
        "--kernels-path",
        choices=("shims", "parameter"),
        default="shims",
        help="shims (default): rebind the reference entries in this process and "
        "in Dask workers, so that every call with kernels=None runs the "
        "selection; parameter: make the selection the kernels default of the "
        "distributed applications, so that it runs through the parameter",
    )
    group.addoption(
        "--kernels-trace",
        metavar="DIR",
        default=None,
        help="the trace directory, kernels['trace'] (default: a new temporary "
        "directory)",
    )
    group.addoption(
        "--kernels-gpu-min-size",
        metavar="N",
        type=_size_argument,
        default=0,
        help="kernels['gpu_min_size'] of every kernel selected as gpu (default 0, "
        "so that the GPU runs the tests' small planes)",
    )
    group.addoption(
        "--kernels-gpu-memory-limit",
        metavar="LIMIT",
        type=_memory_limit_argument,
        default=None,
        help="kernels['gpu_memory_limit']: a byte count or a percentage such as "
        "25%% of the device memory (default: no limit beyond CuPy's own)",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config, parser, args):
    """Make the session's value and, for ``--kernels-path=shims``, install the
    import hook before the conftests import anything."""
    options = early_config.known_args_namespace
    if options.help or options.version:
        return
    if not options.kernels:
        raise pytest.UsageError(
            "the kernels plugin needs --kernels=<kernel>=<impl>[,<kernel>=<impl>...]"
        )
    value = session_value(
        options.kernels,
        options.kernels_trace or tempfile.mkdtemp(prefix="kernels-trace-"),
        options.kernels_gpu_min_size,
        options.kernels_gpu_memory_limit,
    )
    if options.kernels_path == "shims":
        _install_finder(value)
    early_config.pluginmanager.register(
        KernelsPlugin(value, options.kernels_path), _STATE
    )


@pytest.fixture
def kernel_trace(request):
    """``kernel_trace()`` returns the trace records written since the test began."""
    trace_dir = request.config.pluginmanager.get_plugin(_STATE).trace_dir
    since = time.time()
    return lambda: _records(trace_dir, since)[0]
