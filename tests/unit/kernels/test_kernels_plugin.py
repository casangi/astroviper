"""Tests of the kernels pytest plugin's verdict, on synthetic trace records."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import kernels_plugin
from tests.kernels_plugin import (
    DECLINED_BY_DESIGN,
    EXECUTED_PATHS,
    MANIFEST,
    KernelsPlugin,
    _records,
    summarize,
)

LISTED = "tests/unit/node_tasks/imaging/test_node_task_science.py"  # hogbom.clean_cube
OTHER = "tests/unit/processing_functions/imaging/test_other.py"
EFFECTIVE = {"dft": "ref", "hogbom": "fast", "asp": "ref"}


def _record(t, impl="fast", path=None, error=None, entry="clean_cube"):
    return {
        "kernel": "hogbom",
        "entry": entry,
        "impl": impl,
        "path": impl if path is None else path,
        "error": error,
        "t_start": t,
    }


INTERVALS = [(10.0, 20.0, LISTED), (30.0, 40.0, OTHER)]


def _verdict(*records, collected=(LISTED, OTHER)):
    return summarize(
        list(records), {"hogbom": "fast"}, EFFECTIVE, INTERVALS, set(collected)
    )


def test_the_manifest_lists_existing_files_and_hooked_entries():
    from astroviper._kernels._switch import _ENTRIES, _REGISTRY

    for path, kernels in MANIFEST.items():
        assert (Path(__file__).parents[3] / path).is_file(), path
        for kernel, entries in kernels.items():
            assert set(entries) <= set(_ENTRIES[kernel]), (path, kernel)
    for kernel, name in DECLINED_BY_DESIGN.keys() | EXECUTED_PATHS.keys():
        assert name in _REGISTRY[kernel]
    for (kernel, _), files in DECLINED_BY_DESIGN.items():
        assert all(kernel in MANIFEST[path] for path in files)


DFT_FILE = "tests/unit/processing_functions/imaging/test_direct_fourier_transform.py"
BY_DESIGN = (
    "tests/unit/processing_functions/imaging/gridders/"
    "test_direct_fourier_transform_cpp.py"
)


@pytest.mark.parametrize(
    "path, executed", [("S", True), ("declined", False), ("fast", False)]
)
def test_dft_fast_executes_on_path_s_only(path, executed):
    record = {"kernel": "dft", "entry": "dft_predict", "impl": "fast", "path": path}
    record |= {"error": None, "t_start": 15.0}
    selection = {"dft": "fast"}
    assert kernels_plugin._executed(record, selection) is executed
    _, missing, foreign = summarize(
        [record], selection, selection, [(10.0, 20.0, DFT_FILE)], {DFT_FILE}
    )
    assert (missing == [], foreign) == (executed, {})


@pytest.mark.parametrize(
    "path, executed", [("gpu", True), ("routed", False), ("declined", False)]
)
def test_hogbom_gpu_executes_on_path_gpu_only(path, executed):
    """A routed or declined hogbom=gpu call ran on the CPU."""
    record = _record(15.0, impl="gpu", path=path)
    selection = {"hogbom": "gpu"}
    assert kernels_plugin._executed(record, selection) is executed
    _, missing, _ = summarize([record], selection, selection, INTERVALS, {LISTED})
    assert (missing == []) is executed


@pytest.mark.parametrize(
    "path, executed", [("gpu", True), ("routed", False), ("declined", False)]
)
def test_fft_gpu_executes_on_path_gpu_only(path, executed):
    """A routed or declined fft=gpu call ran the reference, on the CPU."""
    record = _record(15.0, impl="gpu", path=path, entry="ifft_uv_to_lm")
    record["kernel"] = "fft"
    assert kernels_plugin._executed(record, {"fft": "gpu"}) is executed


ASP_FILE = "tests/unit/processing_functions/imaging/test_aspclean.py"


@pytest.mark.parametrize(
    "path, executed", [("gpu", True), ("routed", False), ("declined", False)]
)
def test_asp_gpu_executes_on_path_gpu_only(path, executed):
    """An asp=gpu call executes it only when a plane ran device steps (path
    "gpu", INTEGRATION P5); a routed call ran asp=fast, a declined one the
    reference."""
    record = _record(15.0, impl="gpu", path=path, entry="clean")
    record["kernel"] = "asp"
    selection = {"asp": "gpu"}
    assert kernels_plugin._executed(record, selection) is executed
    _, missing, _ = summarize(
        [record], selection, selection, [(10.0, 20.0, ASP_FILE)], {ASP_FILE}
    )
    assert (f"{ASP_FILE}: asp.clean=gpu" not in missing) is executed


HISTORY_FILE = "tests/unit/processing_functions/imaging/test_iteration_history.py"


@pytest.mark.parametrize("error, satisfied", [(None, True), ("ValueError", False)])
def test_asp_gpu_files_routed_by_design_need_a_call_that_reached_it(error, satisfied):
    """The measured asp files whose asp calls all record the iteration history
    (routed by design under asp=gpu) need one asp=gpu call that did not
    raise, on any path."""
    assert set(DECLINED_BY_DESIGN["asp", "gpu"]) == {
        HISTORY_FILE,
        "tests/unit/processing_functions/imaging/test_max_cycles_auto.py",
    }
    record = _record(15.0, impl="gpu", path="routed", error=error)
    record["kernel"] = "asp"
    selection = {"asp": "gpu"}
    _, missing, _ = summarize(
        [record], selection, selection, [(10.0, 20.0, HISTORY_FILE)], {HISTORY_FILE}
    )
    assert (missing == []) is satisfied


@pytest.mark.parametrize(
    "name, executed, foreign",
    [("ref1", True, {}), ("ref", False, {("grid", "ref"): 1})],
)
def test_grid_ref1_executes_on_its_name(name, executed, foreign):
    """grid=ref1 reports no path, so its calls execute on path "ref1"; a
    grid=ref call in a grid=ref1 session ran another selection."""
    record = _record(15.0, impl=name, entry="anti_alias_grid")
    record["kernel"] = "grid"
    selection = {"grid": "ref1"}
    assert kernels_plugin._executed(record, selection) is executed
    assert summarize([record], selection, selection, INTERVALS, set())[2] == foreign


def _dft(path, error=None):
    """A ``dft=fast`` record of the file running at t = 15."""
    record = {"kernel": "dft", "entry": "dft_predict", "impl": "fast", "path": path}
    return record | {"error": error, "t_start": 15.0}


@pytest.mark.parametrize(
    "records, missing",
    [
        ([], [BY_DESIGN, DFT_FILE]),
        ([_dft("declined", "RuntimeError")], [BY_DESIGN, DFT_FILE]),
        ([_dft("declined")], [DFT_FILE]),
        ([_dft("S")], [DFT_FILE]),
    ],
    ids=["no-call", "raised", "declined", "S"],
)
def test_files_declined_by_design_need_a_call_that_reached_fast(records, missing):
    """Such a file needs no executed call but one ``dft=fast`` call that did not
    raise, on any path (its calls go through the hook); under ``dft=ref`` it
    needs an executed call, like every listed file."""
    assert BY_DESIGN in DECLINED_BY_DESIGN["dft", "fast"]
    intervals = [(10.0, 20.0, BY_DESIGN), (30.0, 40.0, DFT_FILE)]
    collected = {BY_DESIGN, DFT_FILE}
    fast, ref = {"dft": "fast"}, {"dft": "ref"}
    verdict = summarize(records, fast, fast, intervals, collected)[1]
    assert verdict == [f"{p}: dft.dft_predict=fast" for p in missing]
    verdict = summarize([], ref, ref, intervals, collected)[1]
    assert verdict == [f"{p}: dft.dft_predict=ref" for p in (BY_DESIGN, DFT_FILE)]


def test_an_executed_call_in_the_listed_file_passes():
    counts, missing, foreign = _verdict(_record(15.0))
    assert (missing, foreign) == ([], {})
    assert counts == {(LISTED, "hogbom", "clean_cube", "fast", "fast", None): 1}


@pytest.mark.parametrize(
    "record",
    [
        _record(35.0),  # in another file
        _record(25.0),  # between tests
        _record(15.0, error="RuntimeError"),  # raised
        _record(15.0, path="declined"),  # declined: the reference ran it
        _record(15.0, entry="clean_cube_many_threads"),  # another entry
    ],
    ids=["other-file", "between-tests", "raised", "declined", "other-entry"],
)
def test_calls_that_do_not_count(record):
    _, missing, foreign = _verdict(record)
    assert missing == [f"{LISTED}: hogbom.clean_cube=fast"]
    assert foreign == {}


def test_a_reference_record_does_not_satisfy_fast_and_is_foreign():
    _, missing, foreign = _verdict(_record(15.0, impl="ref"))
    assert missing == [f"{LISTED}: hogbom.clean_cube=fast"]
    assert foreign == {("hogbom", "ref"): 1}


def test_files_not_collected_or_not_listed_are_not_required():
    assert _verdict(collected=(OTHER,))[1] == []
    assert summarize([], {"dft": "ref"}, EFFECTIVE, INTERVALS, {LISTED})[1] == []


def test_records_skip_undecodable_and_old_lines(tmp_path):
    lines = [
        json.dumps(_record(5.0)),
        json.dumps(_record(15.0)),
        '{"kernel": "hogbom", "t_sta',
        "",
        "[]",
    ]
    (tmp_path / "kernels-host-1.jsonl").write_text("\n".join(lines))
    (tmp_path / "unrelated.jsonl").write_text("garbage\n")
    records, undecodable = _records(tmp_path, since=10.0)
    assert records == [_record(15.0)]
    assert undecodable == 3


def _session(exitstatus=pytest.ExitCode.OK):
    return SimpleNamespace(exitstatus=exitstatus)


def test_session_fails_on_a_missing_or_foreign_call(tmp_path):
    plugin = KernelsPlugin({"hogbom": "ref"}, str(tmp_path))
    plugin.effective = {"dft": "ref", "hogbom": "ref", "asp": "ref"}
    plugin.collected = {LISTED}
    t = plugin.started + 1
    plugin.intervals = [(t, t + 10, LISTED)]
    trace = tmp_path / "kernels-host-1.jsonl"

    trace.write_text(json.dumps(_record(t + 1, impl="ref")) + "\n")
    session = _session()
    plugin.pytest_sessionfinish(session)
    assert session.exitstatus == pytest.ExitCode.OK

    trace.write_text(json.dumps(_record(t + 1, impl="fast")) + "\n")
    session = _session()
    plugin.pytest_sessionfinish(session)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert plugin.foreign == {("hogbom", "fast"): 1}
    assert plugin.missing == [f"{LISTED}: hogbom.clean_cube=ref"]


@pytest.mark.parametrize("value", ["hogbom=fsat", "pol=ref", "hogbom=ref,dft=gpu"])
def test_collection_rejects_an_invalid_selection(monkeypatch, tmp_path, value):
    monkeypatch.setenv(kernels_plugin.ENV, value)
    plugin = KernelsPlugin(kernels_plugin._explicit_selection(value), str(tmp_path))
    with pytest.raises(pytest.UsageError, match="kernels plugin: "):
        plugin.pytest_collection_finish(SimpleNamespace())


@pytest.mark.parametrize("value", ["ref", "*=ref", "hogbom=ref,fast", " "])
def test_bare_defaults_are_refused(value):
    with pytest.raises(pytest.UsageError, match="explicit <kernel>=<impl>"):
        kernels_plugin._explicit_selection(value)


@pytest.mark.parametrize(
    "value, name, floor, expected",
    [
        ("hogbom=gpu", kernels_plugin.GPU_FLOOR_ENV, None, "0"),
        ("hogbom=gpu", kernels_plugin.GPU_FLOOR_ENV, "4096", "4096"),
        ("hogbom=fast", kernels_plugin.GPU_FLOOR_ENV, None, None),
        ("hogbom=gpu", kernels_plugin.GPU_FFT_FLOOR_ENV, None, None),
        ("fft=gpu", kernels_plugin.GPU_FFT_FLOOR_ENV, None, "0"),
        ("fft=gpu", kernels_plugin.GPU_FFT_FLOOR_ENV, "4096", "4096"),
        ("fft=ref", kernels_plugin.GPU_FFT_FLOOR_ENV, None, None),
        ("fft=gpu", kernels_plugin.GPU_FLOOR_ENV, None, None),
        # the floors of the gpu kernels still to land, by the _knobs scheme
        ("grid=gpu", kernels_plugin.GPU_FLOORS["grid"], None, "0"),
        ("grid=gpu", kernels_plugin.GPU_FLOORS["grid"], "33554432", "33554432"),
        ("grid=ref1", kernels_plugin.GPU_FLOORS["grid"], None, None),
        ("dft=gpu", kernels_plugin.GPU_FLOORS["dft"], None, "0"),
        ("asp=gpu", kernels_plugin.GPU_FLOORS["asp"], None, "0"),
        ("dft=fast,asp=gpu", kernels_plugin.GPU_FLOORS["grid"], None, None),
    ],
)
def test_a_gpu_session_runs_the_tests_planes_on_the_gpu(
    monkeypatch, tmp_path, value, name, floor, expected
):
    """The floor of each selected gpu kernel (GPU_FLOORS) is 0 unless set:
    the tests' calls are mostly below the default floor, which would route
    them to the CPU."""
    monkeypatch.setenv(kernels_plugin.ENV, value)
    monkeypatch.setenv(kernels_plugin.TRACE_ENV, str(tmp_path))
    for variable in kernels_plugin.GPU_FLOORS.values():
        monkeypatch.setenv(variable, "unset below")  # restored after the test
        monkeypatch.delenv(variable)
    if floor is not None:
        monkeypatch.setenv(name, floor)
    manager = SimpleNamespace(register=lambda plugin, plugin_name: None)
    kernels_plugin.pytest_configure(SimpleNamespace(pluginmanager=manager))
    assert os.environ.get(name) == expected


def test_the_floors_are_the_knobs_floors():
    """The plugin writes out the floors of ``_knobs`` (it imports nothing of
    AstroVIPER before collection); they must be the same."""
    from astroviper._kernels import _knobs

    assert kernels_plugin.GPU_FLOORS == _knobs.GPU_FLOORS


def test_the_gridder_rows_were_measured_under_grid_ref():
    """The 29 files whose calls ran the gridder entries in the sharded
    ``grid=ref`` run of the unit suite, each with the entries
    it called."""
    rows = {path: k["grid"] for path, k in MANIFEST.items() if "grid" in k}
    assert len(rows) == 29
    entries = {e for listed in rows.values() for e in listed}
    assert entries == {
        "anti_alias_grid",
        "anti_alias_grid_uv_sampling",
        "anti_alias_degrid",
    }
