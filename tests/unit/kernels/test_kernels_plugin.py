"""Tests of the kernels pytest plugin.

Its verdict on synthetic trace records, its options and session value, and
two pytest sessions in fresh interpreters: one on the shims path, whose test
process and Dask workers run the selection through rebound reference entries,
and one on the parameter path, whose distributed applications run it through
their ``kernels`` default.
"""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import kernels_plugin
from tests.kernels_plugin import (
    DECLINED_BY_DESIGN,
    DRIVERS,
    EXECUTED_PATHS,
    MANIFEST,
    SHIMS,
    KernelsPlugin,
    _records,
    session_value,
    summarize,
)
from tests.unit.kernels.conftest import ALL_REF, TINY_FFT

ROOT = Path(__file__).parents[3]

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


DFT_FILE = (
    "tests/unit/processing_functions/imaging/gridders/direct_fourier_transform/"
    "test_direct_fourier_transform.py"
)
BY_DESIGN = (
    "tests/unit/processing_functions/imaging/gridders/direct_fourier_transform/"
    "test_direct_fourier_transform_cpp.py"
)


@pytest.mark.parametrize(
    "path, executed",
    [("S", True), ("B", True), ("declined", False), ("fast", False)],
)
def test_dft_fast_executes_on_paths_s_and_b(path, executed):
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


ASP_FILE = (
    "tests/unit/processing_functions/imaging/model_update/deconvolvers/test_aspclean.py"
)
#: A gridder file of the MANIFEST and the entry it lists.
GRID_FILE = (
    "tests/unit/processing_functions/imaging/gridders/test_anti_alias_degrid_cpp.py"
)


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


@pytest.mark.parametrize(
    "path, executed",
    [
        ("gpu", True),
        ("gpu_s", True),
        ("S", False),
        ("B", False),
        ("routed", False),
        ("declined", False),
    ],
)
def test_dft_gpu_executes_on_the_device_only(path, executed):
    """A dft=gpu call executes it only on the device (path "gpu", or "gpu_s"
    for a path S call); on "B" dft=fast ran it (a plane on another engine
    than R; a dft=gpu call is never "S"), a routed call dft=fast's extension
    on the CPU, a declined one the reference."""
    record = _record(15.0, impl="gpu", path=path, entry="dft_predict")
    record["kernel"] = "dft"
    selection = {"dft": "gpu"}
    assert kernels_plugin._executed(record, selection) is executed
    _, missing, _ = summarize(
        [record], selection, selection, [(10.0, 20.0, DFT_FILE)], {DFT_FILE}
    )
    assert (f"{DFT_FILE}: dft.dft_predict=gpu" not in missing) is executed


@pytest.mark.parametrize(
    "path, executed",
    [("I", True), ("X", True), ("declined", False), ("fast", False)],
)
def test_dft_image_fast_executes_on_paths_i_and_x(path, executed):
    """A dft_image=fast call executes it on path "I" (engine IR) or "X"
    (engine XA, where the grid folds); a declined one ran the reference."""
    record = _record(15.0, impl="fast", path=path, entry="dft_image")
    record["kernel"] = "dft_image"
    selection = {"dft_image": "fast"}
    assert kernels_plugin._executed(record, selection) is executed
    _, missing, foreign = summarize(
        [record], selection, selection, [(10.0, 20.0, BY_DESIGN)], {BY_DESIGN}
    )
    assert (f"{BY_DESIGN}: dft_image.dft_image=fast" not in missing) is executed
    assert f"{BY_DESIGN}: dft_image.dft_image_uv_sampling=fast" in missing
    assert foreign == {}


@pytest.mark.parametrize(
    "path, executed", [("gpu", True), ("routed", False), ("declined", False)]
)
def test_dft_image_gpu_executes_on_path_gpu_only(path, executed):
    """A dft_image=gpu call executes it only on the device (path "gpu", its
    CPU band of a shared call included); a routed call ran the fast imager's
    engine IR on the CPU (or the reference, when IR declined it), a declined
    one the reference."""
    record = _record(15.0, impl="gpu", path=path, entry="dft_image")
    record["kernel"] = "dft_image"
    selection = {"dft_image": "gpu"}
    assert kernels_plugin._executed(record, selection) is executed
    _, missing, foreign = summarize(
        [record], selection, selection, [(10.0, 20.0, BY_DESIGN)], {BY_DESIGN}
    )
    assert (f"{BY_DESIGN}: dft_image.dft_image=gpu" not in missing) is executed
    assert f"{BY_DESIGN}: dft_image.dft_image_uv_sampling=gpu" in missing
    assert foreign == {}


HISTORY_FILE = (
    "tests/unit/processing_functions/imaging/model_update/test_iteration_history.py"
)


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
    "path, executed", [("gpu", True), ("routed", False), ("declined", False)]
)
def test_grid_gpu_executes_on_path_gpu_only(path, executed):
    """A routed or declined grid=gpu call ran on the CPU path (grid=fast,
    ref1 or the reference)."""
    assert MANIFEST[GRID_FILE] == {"grid": ("anti_alias_degrid",)}
    record = _record(15.0, impl="gpu", path=path, entry="anti_alias_degrid")
    record["kernel"] = "grid"
    selection = {"grid": "gpu"}
    assert kernels_plugin._executed(record, selection) is executed
    intervals = [(10.0, 20.0, GRID_FILE)]
    _, missing, _ = summarize([record], selection, selection, intervals, {GRID_FILE})
    assert (missing == []) is executed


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
        ([_dft("B")], [DFT_FILE]),
    ],
    ids=["no-call", "raised", "declined", "S", "B"],
)
def test_files_declined_by_design_need_a_call_that_reached_fast(
    monkeypatch, records, missing
):
    """Such a file needs no executed call but one ``dft=fast`` call that did not
    raise, on any path (its calls go through the hook); under ``dft=ref`` it
    needs an executed call, like every listed file. No file is declined by
    design now, so the rule is checked on a synthetic entry."""
    monkeypatch.setitem(DECLINED_BY_DESIGN, ("dft", "fast"), {BY_DESIGN: "synthetic"})
    intervals = [(10.0, 20.0, BY_DESIGN), (30.0, 40.0, DFT_FILE)]
    collected = {BY_DESIGN, DFT_FILE}
    fast, ref = {"dft": "fast"}, {"dft": "ref"}
    verdict = summarize(records, fast, fast, intervals, collected)[1]
    assert verdict == [f"{p}: dft.dft_predict=fast" for p in sorted(missing)]
    verdict = summarize([], ref, ref, intervals, collected)[1]
    assert verdict == [
        f"{p}: dft.dft_predict=ref" for p in sorted((BY_DESIGN, DFT_FILE))
    ]


@pytest.mark.parametrize(
    "path, missing", [("B", []), ("S", []), ("declined", [BY_DESIGN])]
)
def test_the_w_term_files_must_execute_dft_fast(monkeypatch, path, missing):
    """The files whose calls have w != 0 were declined by design until path B;
    now a ``"B"`` call executes ``dft=fast`` there, and a declined one does
    not count. ``dft=fast`` has no ``DECLINED_BY_DESIGN`` entry; another
    kernel's entry (here a synthetic one, for the same file) changes
    nothing."""
    assert ("dft", "fast") not in DECLINED_BY_DESIGN
    monkeypatch.setitem(DECLINED_BY_DESIGN, ("asp", "gpu"), {BY_DESIGN: "synthetic"})
    fast = {"dft": "fast"}
    verdict = summarize(
        [_dft(path)], fast, fast, [(10.0, 20.0, BY_DESIGN)], {BY_DESIGN}
    )[1]
    assert verdict == [f"{p}: dft.dft_predict=fast" for p in missing]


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
    plugin = KernelsPlugin(session_value("hogbom=ref", str(tmp_path)))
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


DRIVER_FILE = (
    "tests/unit/distributed_applications/imaging/test_image_cube_single_field.py"
)


def test_the_parameter_path_requires_the_files_that_call_a_driver(tmp_path):
    """With --kernels-path=parameter a listed file under PARAMETER_PATH_REQUIRED
    must execute the selection; another listed file (here a node task's,
    whose calls pass no kernels) is reported, and fails only the shims path."""
    assert DRIVER_FILE in MANIFEST and LISTED in MANIFEST
    effective = {"dft": "ref", "hogbom": "ref", "asp": "ref", "fft": "ref"}
    plugins = {}
    for path in ("parameter", "shims"):
        plugin = plugins[path] = KernelsPlugin(
            session_value("hogbom=ref", str(tmp_path)), path
        )
        plugin.effective = effective
        plugin.collected = {LISTED, DRIVER_FILE}
        plugin.started = plugins["parameter"].started
    t = plugins["parameter"].started + 1
    for plugin in plugins.values():
        plugin.intervals = [(t, t + 10, LISTED), (t + 20, t + 30, DRIVER_FILE)]
    unlisted = f"{LISTED}: hogbom.clean_cube=ref"
    driver = f"{DRIVER_FILE}: hogbom.clean_cube=ref"

    session = _session()
    plugins["parameter"].pytest_sessionfinish(session)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    assert (plugins["parameter"].missing, plugins["parameter"].reported) == (
        [driver],
        [unlisted],
    )

    trace = tmp_path / "kernels-host-1.jsonl"
    trace.write_text(json.dumps(_record(t + 21, impl="ref")) + "\n")
    for path, exitstatus, missing, reported in [
        ("parameter", pytest.ExitCode.OK, [], [unlisted]),
        ("shims", pytest.ExitCode.TESTS_FAILED, [unlisted], []),
    ]:
        session = _session()
        plugins[path].pytest_sessionfinish(session)
        assert session.exitstatus == exitstatus, path
        assert (plugins[path].missing, plugins[path].reported) == (missing, reported)


@pytest.mark.parametrize("path", ["shims", "parameter"])
@pytest.mark.parametrize(
    "value, options, message",
    [
        ("hogbom=fsat", {}, "token 'hogbom=fsat': unknown implementation 'fsat'"),
        ("pol=ref", {}, "token 'pol=ref': kernel 'pol' is reserved"),
        ("hogbom=ref,fft=fast", {}, "'fft' has no implementation 'fast'"),
        ("Hogbom=ref", {}, "token 'Hogbom=ref': expected '<impl>' or"),
        ("hogbom =ref", {}, "lowercase, without spaces"),
        ("hogbom=ref,hogbom=fast", {}, "kernel 'hogbom' is named twice"),
        (
            "hogbom=gpu",
            {"gpu_memory_limit": "4GiB"},
            "kernels['gpu_memory_limit']='4GiB': expected a byte count > 0",
        ),
        ("hogbom=gpu", {"gpu_memory_limit": 0}, "kernels['gpu_memory_limit']=0"),
    ],
)
def test_collection_rejects_an_invalid_value(tmp_path, path, value, options, message):
    """``parse_kernels`` refuses it after collection, before any driver default
    is set."""
    plugin = KernelsPlugin(session_value(value, str(tmp_path), **options), path)
    with pytest.raises(pytest.UsageError) as refused:
        plugin.pytest_collection_finish(SimpleNamespace())
    assert str(refused.value).startswith("kernels plugin: kernels")
    assert message in str(refused.value)
    assert (plugin.effective, plugin._defaults) == (None, [])


@pytest.mark.parametrize(
    "value", ["ref", "*=ref", "hogbom=ref,fast", " ", "=ref", "fast,hogbom=gpu"]
)
def test_bare_defaults_are_refused(value):
    with pytest.raises(pytest.UsageError, match="explicit <kernel>=<impl>"):
        kernels_plugin._explicit_selection(value)


@pytest.mark.parametrize(
    "text, options, expected",
    [
        ("hogbom=gpu", {}, {"gpu_min_size": {"hogbom": 0}}),
        ("fft=gpu", {}, {"gpu_min_size": {"fft": 0}}),
        ("dft=gpu", {}, {"gpu_min_size": {"dft": 0}}),
        ("dft=gpu", {"gpu_min_size": 10**9}, {"gpu_min_size": {"dft": 10**9}}),
        ("dft_image=gpu", {}, {"gpu_min_size": {"dft_image": 0}}),
        (
            "dft_image=gpu",
            {"gpu_min_size": 20_000_000},
            {"gpu_min_size": {"dft_image": 20_000_000}},
        ),
        (
            "hogbom=gpu,fft=gpu",
            {"gpu_min_size": 4096},
            {"gpu_min_size": {"hogbom": 4096, "fft": 4096}},
        ),
        ("hogbom=fast,fft=ref", {"gpu_min_size": 4096}, {"gpu_min_size": {}}),
        (
            "dft=fast,hogbom=gpu,asp=fast",
            {"gpu_memory_limit": 6442450944},
            {"gpu_min_size": {"hogbom": 0}, "gpu_memory_limit": 6442450944},
        ),
        (
            "fft=gpu",
            {"gpu_memory_limit": "25%"},
            {"gpu_min_size": {"fft": 0}, "gpu_memory_limit": "25%"},
        ),
        # grid=ref1 is not a gpu implementation: no floor
        ("grid=ref1,hogbom=gpu", {}, {"gpu_min_size": {"hogbom": 0}}),
        ("grid=ref1", {"gpu_min_size": 4096}, {"gpu_min_size": {}}),
        ("grid=gpu", {}, {"gpu_min_size": {"grid": 0}}),
        ("weights=gpu", {}, {"gpu_min_size": {"weights": 0}}),
        ("vis=gpu", {}, {"gpu_min_size": {"vis": 0}}),
        ("weights=fast", {"gpu_min_size": 4096}, {"gpu_min_size": {}}),
        (
            "grid=gpu,hogbom=gpu",
            {"gpu_min_size": 4096},
            {"gpu_min_size": {"grid": 4096, "hogbom": 4096}},
        ),
    ],
)
def test_the_session_value(text, options, expected):
    """The GPU floor of a kernel selected as gpu is 0 unless
    --kernels-gpu-min-size gives another: the tests' planes are mostly below
    the default floors, which would route their calls to the CPU."""
    from astroviper._kernels import parse_kernels

    value = session_value(text, "/trace", **options)
    assert value == {"selection": text, "trace": "/trace"} | expected
    choice = parse_kernels(value)
    assert dict(choice.gpu_min_size) == expected["gpu_min_size"]
    assert choice.gpu_memory_limit == expected.get("gpu_memory_limit")


def test_the_option_values():
    assert kernels_plugin._size_argument("0") == 0
    assert kernels_plugin._size_argument("16384") == 16384
    for text in ("-1", "1e3", "", " 1", "+1", "0x10"):
        with pytest.raises(
            argparse.ArgumentTypeError, match="expected an integer >= 0"
        ):
            kernels_plugin._size_argument(text)
    limit = kernels_plugin._memory_limit_argument
    assert (limit("6442450944"), limit("25%"), limit("4GiB")) == (
        6442450944,
        "25%",
        "4GiB",
    )


def test_the_shims_are_the_switch_s():
    """``SHIMS`` names, for each kernel, the module that holds its reference
    entries: its reference extension's package (a shim), or the module itself
    for a self-hooked kernel, with the switch's entries; a module that holds
    the entries of several kernels (the dft shim: ``dft`` and ``dft_image``)
    lists each, in the switch's order."""
    from astroviper._kernels._switch import _ENTRIES, _PYTHON_REFERENCE, _REGISTRY

    expected = {}
    for kernel, implementations in _REGISTRY.items():
        reference = implementations["ref"]
        module = (
            reference if kernel in _PYTHON_REFERENCE else reference.rpartition(".")[0]
        )
        expected[module] = expected.get(module, ()) + ((kernel, _ENTRIES[kernel]),)
    assert SHIMS == expected
    shared = (
        f"{kernels_plugin._IMAGING}.gridders.direct_fourier_transform"
        ".direct_fourier_transform_cpp"
    )
    assert [kernel for kernel, _ in SHIMS[shared]] == ["dft", "dft_image"]


#: Public functions of the distributed applications that take ``kernels`` but
#: are not drivers, and why.
NOT_DRIVERS = {
    "astroviper.distributed_applications.imaging.image_continuum_single_field"
    ".run_continuum_imaging": "the body of a continuum driver, which passes it its kernels",
    "astroviper.distributed_applications.imaging.image_cube_single_field"
    ".run_cube_imaging": "the body of a cube driver, which passes it its kernels",
    "astroviper.distributed_applications.simulation.simulate_processing_set_report"
    ".simulate_processing_set_report": "the simulate driver passes it its kernels",
}


def test_the_parameter_path_sets_the_default_of_every_driver():
    """``DRIVERS`` lists every public function of the distributed applications
    with a keyword-only ``kernels`` (read statically), except NOT_DRIVERS."""
    src = ROOT / "src"
    found = set()
    for path in sorted((src / "astroviper/distributed_applications").rglob("*.py")):
        module = ".".join(path.relative_to(src).with_suffix("").parts)
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if (
                isinstance(node, ast.FunctionDef)
                and not node.name.startswith("_")
                and any(a.arg == "kernels" for a in node.args.kwonlyargs)
            ):
                found.add(f"{module}.{node.name}")
    assert found == {f"{m}.{n}" for m, n in DRIVERS} | NOT_DRIVERS.keys()


def test_the_worker_preload_is_a_script_that_installs_the_value(tmp_path):
    value = session_value("hogbom=gpu", str(tmp_path), 7, "25%")
    script = kernels_plugin._preload_script(value)
    # Dask runs a preload with a space in it as script text, not as a module.
    assert " " in script and not script.endswith(".py")
    (call,) = (
        node
        for node in ast.walk(ast.parse(script))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "install"
    )
    assert ast.literal_eval(call.args[0]) == value
    assert repr(str(ROOT.resolve())) in script


#: A fresh interpreter's pytest session. ``argv[1]`` is a JSON object:
#: ``root`` (put on ``sys.path``, for ``-p tests.kernels_plugin``), ``early``
#: (modules imported before the session starts, as an earlier plugin may; one
#: that is not built is passed over) and ``args`` (pytest's arguments).
SESSION = r"""
import json
import sys

ARGS = json.loads(sys.argv[1])
sys.path.insert(0, ARGS["root"])
for name in ARGS["early"]:
    try:
        __import__(name)
    except ImportError:
        pass
import pytest

sys.exit(pytest.main(ARGS["args"]))
"""


def _inner_session(run_python, directory, source, options, early=()):
    """``source`` as the one test file of a pytest session under the plugin with
    ``options``, in a fresh interpreter; the ``CompletedProcess``."""
    directory.mkdir()
    (directory / "pytest.ini").write_text("[pytest]\n")
    test = directory / "test_inner.py"
    test.write_text(source)
    args = [str(test), "-p", "tests.kernels_plugin", *options, "-q", "-rA"]
    args += ["-p", "no:cacheprovider", f"--basetemp={directory / 'basetemp'}"]
    payload = json.dumps({"root": str(ROOT), "early": list(early), "args": args})
    return run_python("-c", SESSION, payload, check=False, PYTEST_ADDOPTS="")


def _lines(trace_dir):
    """``{pid: [(kernel, entry, impl, path, error, thread)]}`` of a trace."""
    out = {}
    for r in _records(trace_dir, 0)[0]:
        line = (r["kernel"], r["entry"], r["impl"], r["path"], r["error"], r["thread"])
        out.setdefault(r["pid"], []).append(line)
    return out


@pytest.mark.parametrize(
    "options, message",
    [
        ([], "the kernels plugin needs --kernels=<kernel>=<impl>"),
        (["--kernels=fast"], "--kernels='fast': the kernels plugin needs explicit"),
        (
            ["--kernels=hogbom=fsat"],
            "kernels plugin: kernels['selection']='hogbom=fsat', token 'hogbom=fsat'",
        ),
        (["--kernels=hogbom=ref", "--kernels-gpu-min-size=-1"], "expected an integer"),
        (
            ["--kernels=hogbom=gpu", "--kernels-gpu-memory-limit=4GiB"],
            "kernels plugin: kernels['gpu_memory_limit']='4GiB': expected",
        ),
        (
            ["--kernels=hogbom=fsat", "--kernels-path=parameter"],
            "kernels plugin: kernels['selection']='hogbom=fsat', token 'hogbom=fsat'",
        ),
    ],
    ids=["missing", "bare", "invalid", "floor", "memory-limit", "invalid-parameter"],
)
def test_a_session_with_an_invalid_option_is_refused(
    run_python, tmp_path, options, message
):
    done = _inner_session(
        run_python, tmp_path / "session", "def test_nothing():\n    pass\n", options
    )
    assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
    assert message in done.stderr
    assert "1 passed" not in done.stdout


def test_the_options_are_in_the_help(run_python, tmp_path):
    done = _inner_session(run_python, tmp_path / "session", "", ["--help"])
    assert done.returncode == 0, done.stdout + done.stderr
    for option in (
        "--kernels=SELECTION",
        "--kernels-path={shims,parameter}",
        "--kernels-trace=DIR",
        "--kernels-gpu-min-size=N",
        "--kernels-gpu-memory-limit=LIMIT",
    ):
        assert option in done.stdout


#: The test file of the shims-path session: its first test records which
#: entries of the test process are rebound and calls hogbom and the FFT through
#: them; its second starts a real ToolVIPER ``local_client`` (two worker
#: processes) and does the same in each worker, on its event loop, plus one
#: ``hogbom.clean_cube`` task (the test process's wrapper, which Dask pickles by
#: reference: the worker's own runs).
SHIMS_SESSION = r'''
import json
import os
import sys
import threading

import cloudpickle

ARGS = json.loads(__ARGS__)

# Dask runs the functions below in its workers too: pickled by value, so that
# a worker does not import this file.
cloudpickle.register_pickle_by_value(sys.modules[__name__])
__TINY_FFT__

def tiny_hogbom_inputs():
    import numpy as np

    residual = np.zeros((1, 1, 1, 8, 8))
    residual[..., 4, 4] = 1.0
    return {
        "residual_cube": residual,
        "psf_cube": residual.copy(),
        "model_cube": np.zeros_like(residual),
        "max_iter_per_cycle_updated": np.full((1, 1, 1), 5, np.int32),
        "gain": 0.5,
        "threshold_per_cycle": np.zeros((1, 1, 1)),
    }


def state():
    """Which entries of this process are rebound; then one hogbom.clean_cube
    call through its shim."""
    from importlib import import_module

    imaging = "astroviper.processing_functions.imaging"
    feather = import_module(f"{imaging}.feather")
    fft = import_module(f"{imaging}.normalization.fourier_transform")
    aspclean = import_module(f"{imaging}.model_update.deconvolvers.aspclean")
    hogbom = import_module(f"{imaging}.model_update.deconvolvers.hogbom")
    dft = import_module(
        f"{imaging}.gridders.direct_fourier_transform.direct_fourier_transform_cpp"
    )

    def wraps(shim, entry, original):
        function = getattr(shim, entry)
        return function is not original and function.__wrapped__ is original

    ext = dft._direct_fourier_transform_ext
    rebound = {
        "dft.dft_predict": wraps(dft, "dft_predict", ext.dft_predict),
        "asp.clean": wraps(aspclean, "clean", aspclean._aspclean_ext.clean),
        "asp.clean_cube": wraps(
            aspclean, "clean_cube", aspclean._aspclean_ext.clean_cube
        ),
    }
    for entry in ("clean_cube", "clean_cube_many_threads"):
        original = getattr(hogbom._hogbom_ext, entry)
        rebound[f"hogbom.{entry}"] = wraps(hogbom, entry, original)
    for entry in ("dft_image", "dft_image_uv_sampling"):  # the same shim as dft's
        rebound[f"dft_image.{entry}"] = wraps(dft, entry, getattr(ext, entry))
    for entry in ("ifft_uv_to_lm", "fft_lm_to_uv"):
        function = getattr(fft, entry)
        own = getattr(function, "__wrapped__", function)
        rebound[f"fft.{entry}"] = (
            function.__globals__ is not vars(fft) and own.__globals__ is vars(fft)
        )
        rebound[f"feather.{entry}"] = getattr(feather, entry) is function
    fast_dft = sys.modules.get("astroviper._kernels.fast.dft")
    if fast_dft is not None:  # the extension's own entry, which it falls back to
        rebound["fast.dft._reference_predict"] = (
            fast_dft._reference_predict is ext.dft_predict
        )
    hogbom.clean_cube(**tiny_hogbom_inputs())
    return {"pid": os.getpid(), "thread": threading.get_ident(), "rebound": rebound}


def test_the_test_process():
    out = state()
    tiny_fft()
    with open(ARGS["process"], "w") as f:
        json.dump(out, f)


def test_dask_workers():
    import dask.config
    from toolviper.dask.client import local_client

    from astroviper.processing_functions.imaging.model_update.deconvolvers import hogbom

    client = local_client(
        cores=2, memory_limit="1GiB", dask_local_dir=ARGS["dask_dir"],
        dashboard_address=None,
    )
    try:
        workers = list(client.run(state).values())
        task = client.submit(hogbom.clean_cube, **tiny_hogbom_inputs(), pure=False)
        iterations = int(task.result()["iterations_performed"].sum())
        address = next(iter(client.who_has(task)[task.key]))
        task_pid = client.run(os.getpid, workers=[address])[address]
    finally:
        cluster = client.cluster
        client.close()
        cluster.close()
    preloads = dask.config.get("distributed.worker.preload")
    with open(ARGS["workers"], "w") as f:
        json.dump({
            "workers": workers,
            "task_pid": task_pid,
            "iterations": iterations,
            "preloads": [p for p in preloads if "kernels_plugin" in p],
        }, f)
'''

#: The entries that ``state()`` reports in every process.
REBOUND = [
    "dft.dft_predict",
    "dft_image.dft_image",
    "dft_image.dft_image_uv_sampling",
    "asp.clean",
    "asp.clean_cube",
    "hogbom.clean_cube",
    "hogbom.clean_cube_many_threads",
    "fft.ifft_uv_to_lm",
    "feather.ifft_uv_to_lm",
    "fft.fft_lm_to_uv",
    "feather.fft_lm_to_uv",
]


def test_the_shims_path_runs_the_selection_in_process_and_in_dask_workers(
    run_python, tmp_path
):
    """The test process imports ``fourier_transform``, feather, the shims and the fast
    DFT module before the session (so ``pytest_configure`` rebinds them and
    sweeps feather's copies, but not ``fast.dft``'s reference); the workers
    import them after the preload's hook. Every call is traced with the
    session's value, in the process that made it."""
    try:
        import astroviper._kernels.fast.dft  # noqa: F401
    except ImportError:
        fast_dft = []
    else:
        fast_dft = ["fast.dft._reference_predict"]
    trace = tmp_path / "trace"
    paths = {key: str(tmp_path / f"{key}.json") for key in ("process", "workers")}
    paths["dask_dir"] = str(tmp_path / "dask")
    source = SHIMS_SESSION.replace("__ARGS__", repr(json.dumps(paths)))
    source = source.replace("__TINY_FFT__", TINY_FFT)
    options = [f"--kernels={ALL_REF}", f"--kernels-trace={trace}"]
    options += ["--kernels-gpu-memory-limit=6442450944"]
    early = [
        "astroviper.processing_functions.imaging.feather",
        "astroviper._kernels.fast.dft",
    ]
    done = _inner_session(run_python, tmp_path / "session", source, options, early)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 passed" in done.stdout and "kernels plugin" in done.stdout

    process = json.loads(Path(paths["process"]).read_text())
    assert process["rebound"] == dict.fromkeys(REBOUND + fast_dft, True)
    result = json.loads(Path(paths["workers"]).read_text())
    value = {"selection": ALL_REF, "trace": str(trace), "gpu_min_size": {}}
    value["gpu_memory_limit"] = 6442450944
    (preload,) = result["preloads"]
    assert f"install({value!r})" in preload
    workers = result["workers"]
    assert len({w["pid"] for w in workers} - {process["pid"]}) == 2
    for worker in workers:
        assert worker["rebound"] == dict.fromkeys(REBOUND, True)
    assert result["iterations"] > 0

    ref = ("ref", "ref", None)
    lines = _lines(trace)
    assert set(lines) == {process["pid"]} | {w["pid"] for w in workers}
    assert sorted(line[:5] for line in lines[process["pid"]]) == [
        ("fft", "fft_lm_to_uv", *ref),
        ("fft", "ifft_uv_to_lm", *ref),
        ("hogbom", "clean_cube", *ref),
    ]
    assert result["task_pid"] in {w["pid"] for w in workers}
    for worker in workers:
        on_loop, in_tasks = [], []
        for line in lines[worker["pid"]]:
            (on_loop if line[5] == worker["thread"] else in_tasks).append(line[:5])
        assert on_loop == [("hogbom", "clean_cube", *ref)]
        task = worker["pid"] == result["task_pid"]
        assert in_tasks == ([("hogbom", "clean_cube", *ref)] if task else [])


#: The test file of the parameter-path session: the drivers' ``kernels``
#: defaults, whether a shim entry is rebound and the worker preloads, then one
#: small simulate_processing_set run of a sky model image (which it predicts by
#: DFT; its analytic sources reach no kernel) with its default.
PARAMETER_SESSION = r"""
import inspect
import json
import os
from importlib import import_module

ARGS = json.loads(__ARGS__)


def test_a_driver_runs_the_selection_through_its_default(tmp_path):
    import dask.config
    import numpy as np
    from astropy.coordinates import SkyCoord
    from xradio.image import make_empty_sky_image, write_image

    from astroviper.processing_functions.imaging.model_update.deconvolvers import hogbom
    from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
    from astroviper.processing_functions.simulation.telescope_layout import read_telescope_layout
    from tests.kernels_plugin import DRIVERS

    drivers = {name: getattr(import_module(module), name) for module, name in DRIVERS}
    defaults = {
        name: inspect.signature(driver).parameters["kernels"].default
        for name, driver in drivers.items()
    }
    phase = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
    phase_center = np.array([phase.ra.rad, phase.dec.rad])
    arcsec = np.pi / (180 * 3600)
    image = make_empty_sky_image(
        phase_center=phase_center,
        image_size=[64, 64],
        cell_size=[-10 * arcsec, 10 * arcsec],
        frequency_coords=[3.2e9],
        pol_coords=["I"],
        time_coords=[0],
        direction_reference="icrs",
    )
    sky = np.zeros((1, 1, 1, 64, 64))
    sky[0, 0, 0, 40, 20] = 2.0  # one point: its DFT prediction is the kernel call
    image["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    store = str(tmp_path / "model.img.zarr")
    write_image(image, store, out_format="zarr", overwrite=True)
    drivers["simulate_processing_set"](
        ps_store=str(tmp_path / "sim.ps.zarr"),
        antenna_xds=read_telescope_layout("vla.d", antenna_selection=list(range(8))),
        time_params={
            "time_start": "2019-10-03T19:00:00.000", "time_delta": 1800.0,
            "n_samples": 4,
        },
        frequency_params={
            "freq_start": 3e9, "freq_delta": 0.2e9, "n_channels": 3,
            "channel_width": 1e7, "spectral_window_name": "SBand",
        },
        polarization=["RR", "LL"],
        phase_center_ra_dec=phase_center[None],
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(8, int),
        sky_model_image=store,
        noise_params=None,
        n_time_chunks=2,
        n_frequency_chunks=3,
        overwrite=True,
    )
    preloads = dask.config.get("distributed.worker.preload", default=None) or []
    with open(ARGS["out"], "w") as f:
        json.dump({
            "defaults": defaults,
            "rebound": hogbom.clean_cube is not hogbom._hogbom_ext.clean_cube,
            "preloads": [p for p in preloads if "kernels_plugin" in p],
        }, f)
"""


def test_the_parameter_path_runs_the_selection_through_the_drivers_default(
    run_python, tmp_path
):
    """Every driver's ``kernels`` default is the session's value, nothing is
    rebound and no worker preload is set; a driver called without ``kernels``
    runs the selection (its DFT calls are traced). With no kernel selected as
    gpu, ``--kernels-gpu-min-size`` adds no floor."""
    trace = tmp_path / "trace"
    out = tmp_path / "out.json"
    source = PARAMETER_SESSION.replace("__ARGS__", repr(json.dumps({"out": str(out)})))
    options = [f"--kernels={ALL_REF}", "--kernels-path=parameter"]
    options += [f"--kernels-trace={trace}", "--kernels-gpu-min-size=7"]
    options += ["--kernels-gpu-memory-limit=25%"]
    done = _inner_session(run_python, tmp_path / "session", source, options)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed" in done.stdout and "--kernels-path=parameter" in done.stdout

    result = json.loads(out.read_text())
    value = {"selection": ALL_REF, "trace": str(trace), "gpu_min_size": {}}
    value["gpu_memory_limit"] = "25%"
    assert result["defaults"] == {name: value for _, name in DRIVERS}
    assert (result["rebound"], result["preloads"]) == (False, [])
    lines = [line[:5] for pid_lines in _lines(trace).values() for line in pid_lines]
    assert lines and set(lines) == {("dft", "dft_predict", "ref", "ref", None)}


def test_the_gridder_rows_were_measured_under_grid_ref():
    """The 31 files whose calls ran the gridder entries in the sharded
    ``grid=ref,weights=ref`` run of the unit suite (main 3c2b3ec0), each with the
    entries it called."""
    rows = {path: k["grid"] for path, k in MANIFEST.items() if "grid" in k}
    assert len(rows) == 31
    entries = {e for listed in rows.values() for e in listed}
    assert entries == {
        "anti_alias_grid",
        "anti_alias_grid_uv_sampling",
        "anti_alias_degrid",
    }


def test_the_weights_rows_were_measured_under_weights_ref():
    """The 12 files whose calls ran both imaging-weight entries in the same
    sharded run."""
    rows = {path: k["weights"] for path, k in MANIFEST.items() if "weights" in k}
    assert len(rows) == 12
    assert set(rows.values()) == {("grid_imaging_weights", "degrid_imaging_weights")}


def test_the_dft_image_rows_were_measured_under_dft_image_fast():
    """The 8 files whose calls ran the DFT imager's entries in the sharded
    ``dft_image=fast`` run of the unit suite and in a run of the component
    files (on path "I"; on "I" or "X" since engine XA, L9b's G7): both
    entries in each, except the point spread function driver's file, which
    images only the uv sampling."""
    rows = {path: k["dft_image"] for path, k in MANIFEST.items() if "dft_image" in k}
    assert len(rows) == 8
    psf = "tests/unit/distributed_applications/imaging/"
    psf += "test_point_spread_function_cube_single_field.py"
    assert rows.pop(psf) == ("dft_image_uv_sampling",)
    assert set(rows.values()) == {("dft_image", "dft_image_uv_sampling")}
