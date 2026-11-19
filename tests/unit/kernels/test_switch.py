"""Tests of the ``ASTROVIPER_KERNELS`` grammar, registry, dispatch and trace.

The in-process tests drive ``astroviper._kernels._switch`` directly; whatever
the shims of this session look like, they wrap the reference entries
themselves. A fake ``hogbom=fast`` implementation (this module's
``clean_cube``) shows the grammar and the call-time switching with a second
implementation. Import-time behaviour runs in subprocesses.
"""

import functools
import importlib
import json
import logging
import os
import re
import socket
import sys
import textwrap
import threading
from importlib import import_module

import numpy as np
import pytest

from astroviper._kernels import _switch
from astroviper._kernels.__main__ import main as check_main
from astroviper._kernels._switch import ENV, RESERVED, TRACE_ENV, dispatch, impl, parse
from astroviper.processing_functions.imaging.deconvolvers.hogbom import _hogbom_ext
from tests.unit.kernels.conftest import ALL_REF, SELF_HOOKED, SHIMS

ALL_REFERENCE = {
    "dft": "ref",
    "hogbom": "ref",
    "asp": "ref",
    "fft": "ref",
    "grid": "ref",
}


def clean_cube(*args, **kwargs):
    """The fake ``hogbom=fast`` entry."""
    return "fast"


@pytest.fixture
def fake_fast(monkeypatch):
    """Register this module as ``hogbom=fast`` for one test."""
    monkeypatch.setitem(_switch._REGISTRY["hogbom"], "fast", __name__)
    monkeypatch.setattr(_switch, "_resolved", {})
    parse.cache_clear()
    yield
    parse.cache_clear()


@pytest.fixture
def fake_module(monkeypatch, tmp_path):
    """``fake_module(name, source=None)`` registers module ``name`` as
    ``hogbom=fast``, written from ``source`` (``None``: no such module)."""
    names = []
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_switch, "_resolved", {})
    monkeypatch.setattr(_switch, "_logged", set())

    def register(name, source=None):
        if source is not None:
            (tmp_path / f"{name}.py").write_text(textwrap.dedent(source))
            importlib.invalidate_caches()
        monkeypatch.setitem(_switch._REGISTRY["hogbom"], "fast", name)
        parse.cache_clear()
        names.append(name)
        return name

    yield register
    for name in names:
        sys.modules.pop(name, None)
    parse.cache_clear()


def _hogbom_inputs():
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


@pytest.mark.parametrize(
    "value",
    [
        "",
        "ref",
        " Ref ",
        "*=ref",
        "dft=ref, HOGBOM = ref,asp=ref",
        "ref,dft=ref",
        "grid=ref",
        "ref1,ref",
    ],
)
def test_reference_selections(value):
    assert parse(value) == ALL_REFERENCE


@pytest.mark.parametrize(
    "value, dft, hogbom, asp, fft, grid",
    [
        ("fast", "fast", "fast", "fast", "ref", "fast"),
        ("*=FAST", "fast", "fast", "fast", "ref", "fast"),
        ("hogbom=fast", "ref", "fast", "ref", "ref", "ref"),
        ("fast,hogbom=ref", "fast", "ref", "fast", "ref", "fast"),
        ("hogbom=ref,fast", "fast", "fast", "fast", "ref", "fast"),
        ("ref,hogbom=fast,dft=ref", "ref", "fast", "ref", "ref", "ref"),
        ("fast,dft=ref", "ref", "fast", "fast", "ref", "fast"),
        ("asp=fast", "ref", "ref", "fast", "ref", "ref"),
        ("fast,asp=ref", "fast", "fast", "ref", "ref", "fast"),
        ("gpu", "ref", "gpu", "ref", "gpu", "ref"),
        ("fast,hogbom=gpu", "fast", "gpu", "fast", "ref", "fast"),
        ("fft=gpu", "ref", "ref", "ref", "gpu", "ref"),
        ("gpu,fft=ref", "ref", "gpu", "ref", "ref", "ref"),
        ("fast,fft=gpu,hogbom=gpu", "fast", "gpu", "fast", "gpu", "fast"),
        ("grid=ref1", "ref", "ref", "ref", "ref", "ref1"),
        ("ref1", "ref", "ref", "ref", "ref", "ref1"),
        ("*=ref1,grid=ref", "ref", "ref", "ref", "ref", "ref"),
        ("fast,ref1", "fast", "fast", "fast", "ref", "ref1"),
        ("GRID = Ref1,gpu", "ref", "gpu", "ref", "gpu", "ref1"),
        ("fast,hogbom=gpu,fft=gpu,grid=ref", "fast", "gpu", "fast", "gpu", "ref"),
        ("grid=fast", "ref", "ref", "ref", "ref", "fast"),
        ("fast,grid=ref", "fast", "fast", "fast", "ref", "ref"),
    ],
)
def test_defaults_overrides_and_later_tokens_win(
    fake_fast, value, dft, hogbom, asp, fft, grid
):
    expected = {"dft": dft, "hogbom": hogbom, "asp": asp, "fft": fft, "grid": grid}
    assert parse(value) == expected


@pytest.mark.parametrize(
    "value, message",
    [
        ("dtf=ref", "unknown kernel 'dtf'; kernels: asp, dft, fft, grid, hogbom"),
        (
            "dft=fsat",
            "unknown implementation 'fsat'; implementations: fast, gpu, ref, ref1",
        ),
        (
            "asp=gpu",
            "'asp' has no implementation 'gpu'; its implementations: fast, ref",
        ),
        ("hogbom=ref1", "'hogbom' has no implementation 'ref1'"),
        (
            "fft=fast",
            "'fft' has no implementation 'fast'; its implementations: gpu, ref",
        ),
        ("dft=ref:avx2", "variants (':...') are not supported"),
        ("grid=ref1:t1", "variants (':...') are not supported"),
        ("ref:x", "variants (':...') are not supported"),
        *[(f"{k}=ref", f"kernel {k!r} is reserved") for k in RESERVED],
        *[
            (v, "expected '<impl>' or '<kernel>=<impl>'")
            for v in (
                "dft=",
                "=ref",
                "dft==ref",
                "dft=ref=ref",
                "ref,",
                ",",
                " ",
                "ref,,dft=ref",
            )
        ],
    ],
)
def test_invalid_selections_raise(value, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        parse(value)


def test_a_bare_implementation_that_no_kernel_registers_raises(monkeypatch):
    """Every implementation name has a kernel now (``ref1``: ``grid``), so the
    error is shown with ``grid=ref1`` taken out of the registry."""
    monkeypatch.delitem(_switch._REGISTRY["grid"], "ref1")
    parse.cache_clear()
    try:
        with pytest.raises(ValueError, match=re.escape("no kernel implements 'ref1'")):
            parse("ref1")
    finally:
        parse.cache_clear()


def test_selection_is_read_only_and_cached():
    selection = parse("ref")
    with pytest.raises(TypeError):
        selection["dft"] = "fast"
    assert parse("ref") is selection


def test_registry_holds_the_reference_pairs():
    assert {k: set(v) for k, v in _switch._REGISTRY.items()} == {
        "dft": {"ref", "fast"},
        "hogbom": {"ref", "fast", "gpu"},
        "asp": {"ref", "fast"},
        "fft": {"ref", "gpu"},
        "grid": {"ref", "fast", "ref1"},
    }
    for kernel, (shim, ext, entries) in SHIMS.items():
        assert _switch._ENTRIES[kernel] == entries
        for entry in entries:
            assert impl(kernel, entry, "ref") is getattr(
                import_module(f"{shim}.{ext}"), entry
            )
    assert tuple(SELF_HOOKED) == _switch._SELF_HOOKED
    for kernel, (name, entries, _) in SELF_HOOKED.items():
        assert _switch._ENTRIES[kernel] == entries
        assert _switch._REGISTRY[kernel]["ref"] == name
        for entry in entries:
            reference = getattr(import_module(name), entry)
            assert impl(kernel, entry, "ref") is getattr(
                reference, "__wrapped__", reference
            )
    ref1 = import_module("astroviper._kernels.fast.grid_ref1")
    for entry in _switch._ENTRIES["grid"]:
        assert impl("grid", entry, "ref1") is getattr(ref1, entry)


def test_registry_finds_the_fast_gridder():
    """``grid=fast`` is the package of the fast gridder, whose entries have
    the reference's names (skipped where the fast kernels are not built)."""
    fast = pytest.importorskip("astroviper._kernels.fast.grid")
    for entry in _switch._ENTRIES["grid"]:
        assert impl("grid", entry, "fast") is getattr(fast, entry)


def test_impl_finds_the_reference_behind_a_self_hooked_modules_wrapper(
    monkeypatch,
):
    """A module that hooks its own functions holds the wrappers: the
    reference is the function a wrapper wraps, not the wrapper (which would
    call itself)."""
    monkeypatch.setenv(ENV, "fft=ref")
    monkeypatch.setattr(_switch, "_resolved", {})
    name, entries, _ = SELF_HOOKED["fft"]
    module = import_module(name)
    for entry in entries:
        function = getattr(module, entry)
        function = getattr(function, "__wrapped__", function)
        monkeypatch.setattr(module, entry, dispatch("fft", function))
        assert impl("fft", entry, "ref") is function
    plane = np.zeros((8, 8))
    plane[4, 3] = 1.0
    np.testing.assert_allclose(
        module.ifft_uv_to_lm(module.fft_lm_to_uv(plane)), plane, rtol=0, atol=1e-15
    )


def _spy(function):
    """A spy on ``function`` with its names, as a test installs one."""

    @functools.wraps(function)
    def spy(*args, **kwargs):
        return function(*args, **kwargs)

    return spy


def test_a_self_hooked_reference_is_the_modules_own_function(monkeypatch):
    """dispatch() records the function a self-hooked module defines, and impl()
    returns it whatever the module's attribute holds at its first call (a
    test's spy, which may call the hooked entry it replaced); without a record
    a replacement of the attribute is returned but never kept, and a wrapper
    there stands for the function it wraps. A spy given to dispatch() is not
    recorded, even with the entry's names (functools.wraps)."""
    monkeypatch.setenv(ENV, "fft=ref")
    monkeypatch.setattr(_switch, "_resolved", {})
    monkeypatch.setattr(_switch, "_originals", {})
    name, entries, _ = SELF_HOOKED["fft"]
    module = import_module(name)
    for entry in entries:
        own = getattr(module, entry)
        own = getattr(own, "__wrapped__", own)
        spy = _spy(own)
        with monkeypatch.context() as patched:  # no record: the attribute, not kept
            patched.setattr(module, entry, spy)
            assert impl("fft", entry, "ref") is spy
            assert ("fft", entry, "ref") not in _switch._resolved
            patched.setattr(module, entry, dispatch("fft", spy))
            assert impl("fft", entry, "ref") is spy and not _switch._originals
        with monkeypatch.context() as patched:
            patched.setattr(module, entry, dispatch("fft", own))  # recorded
            assert _switch._originals == {("fft", entry): own}
            patched.setattr(module, entry, spy)  # replaced before the first call
            assert impl("fft", entry, "ref") is own
            _switch._resolved.clear()
            patched.setattr(_switch, "_originals", {})
            patched.setattr(module, entry, dispatch("fft", spy))  # a spy's wrapper
            assert impl("fft", entry, "ref") is spy
        _switch._originals.clear()
        _switch._resolved.clear()
        assert impl("fft", entry, "ref") is own  # the attribute, or a wrapper's own
        assert _switch._resolved[("fft", entry, "ref")] is own


def test_impl_rejects_unhooked_entries_and_unregistered_pairs():
    with pytest.raises(ValueError, match="not a hooked entry"):
        impl("hogbom", "clean", "ref")
    with pytest.raises(ValueError, match="has no implementation 'gpu'"):
        impl("asp", "clean", "gpu")


def test_dispatch_wrapper_carries_the_shim_names(monkeypatch):
    monkeypatch.setenv(ENV, ALL_REF)
    cases = [(k, shim, e) for k, (shim, _, e) in SHIMS.items()]
    cases += [(k, name, e) for k, (name, e, _) in SELF_HOOKED.items()]
    for kernel, shim, entries in cases:
        for entry in entries:
            function = impl(kernel, entry, "ref")
            wrapper = dispatch(kernel, function)
            assert wrapper.__wrapped__ is function
            assert wrapper.__module__ == shim
            assert wrapper.__name__ == wrapper.__qualname__ == entry
            assert wrapper.__doc__ == function.__doc__


def test_dispatch_validates_at_install(monkeypatch):
    monkeypatch.setenv(ENV, "hogbom=fsat")
    with pytest.raises(ValueError, match="unknown implementation 'fsat'"):
        dispatch("hogbom", _hogbom_ext.clean_cube)
    monkeypatch.setenv(ENV, "ref")
    with pytest.raises(ValueError, match="'clean' is not a hooked entry"):
        dispatch("hogbom", _hogbom_ext.clean)


def test_ref_runs_the_reference_bitwise(monkeypatch):
    monkeypatch.setenv(ENV, "hogbom=ref")
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    direct, switched = _hogbom_inputs(), _hogbom_inputs()
    expected = _hogbom_ext.clean_cube(**direct)
    result = wrapper(**switched)
    assert result.keys() == expected.keys()
    for key, value in expected.items():
        assert np.array_equal(result[key], value)
    for key in ("residual_cube", "model_cube"):
        assert direct[key].tobytes() == switched[key].tobytes()


def test_selection_is_read_at_each_call(monkeypatch, fake_fast):
    monkeypatch.setenv(ENV, "ref")
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    assert isinstance(wrapper(**_hogbom_inputs()), dict)
    monkeypatch.setenv(ENV, "hogbom=fast")
    assert wrapper(**_hogbom_inputs()) == "fast"
    monkeypatch.delenv(ENV)
    assert isinstance(wrapper(**_hogbom_inputs()), dict)
    monkeypatch.setenv(ENV, "hogbom=fsat")
    with pytest.raises(ValueError, match="unknown implementation 'fsat'"):
        wrapper(**_hogbom_inputs())


def test_trace_lines(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, "hogbom=ref")
    monkeypatch.setenv(TRACE_ENV, str(tmp_path))
    monkeypatch.setattr(_switch, "_traced", set())
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    inputs = _hogbom_inputs()
    wrapper(inputs.pop("residual_cube"), **inputs)
    wrapper(**_hogbom_inputs())

    (path,) = tmp_path.iterdir()
    assert re.fullmatch(
        rf"kernels-{re.escape(socket.gethostname())}-\d+\.jsonl", path.name
    )
    first, second = map(json.loads, path.read_text().splitlines())
    assert {k: first[k] for k in ("kernel", "entry", "impl", "path", "error")} == {
        "kernel": "hogbom",
        "entry": "clean_cube",
        "impl": "ref",
        "path": "ref",
        "error": None,
    }
    assert (first["first_call"], second["first_call"]) == (True, False)
    assert first["t_start"] <= first["t_end"] <= second["t_start"]
    assert first["t_end"] == first["t_start"] + first["wall_s"]
    assert first["wall_s"] >= 0 and first["rusage_cpu_s"] >= 0
    assert first["cpu_scope"] == "process"
    assert (first["host"], first["pid"]) == (socket.gethostname(), os.getpid())
    assert first["thread"] == threading.get_ident()
    assert first["shapes"]["0"] == second["shapes"]["residual_cube"] == [1, 1, 1, 8, 8]
    assert first["shapes"]["max_iter_per_cycle_updated"] == [1, 1, 1]
    assert first["dtypes"]["max_iter_per_cycle_updated"] == "int32"
    assert "gain" not in first["shapes"]


def test_trace_lines_list_arrays_not_types(monkeypatch, tmp_path):
    """A NumPy scalar type given as an argument (``fft_lm_to_uv``'s
    ``complex_dtype``) has ``shape`` and ``dtype`` attributes, as a class: the
    line lists the arrays only, and is written."""
    monkeypatch.setenv(ENV, "fft=ref")
    monkeypatch.setenv(TRACE_ENV, str(tmp_path))
    wrapper = dispatch("fft", impl("fft", "fft_lm_to_uv", "ref"))
    wrapper(np.ones((4, 6)), complex_dtype=np.complex64, fft_backend="scipy")
    (path,) = tmp_path.iterdir()
    (record,) = map(json.loads, path.read_text().splitlines())
    assert (record["shapes"], record["dtypes"]) == ({"0": [4, 6]}, {"0": "float64"})


def test_trace_records_the_reported_path(fake_module, monkeypatch, tmp_path):
    """A path an implementation reports names its own traced call only, not a
    call of another thread, an enclosing call or a call of another kernel; the
    fields it reports join the line but replace none of its keys."""
    fake_module(
        "_kernels_fake_paths",
        """
        from astroviper._kernels._switch import report_path

        def clean_cube(path=None, inner=None, fail=False, kernel="hogbom", **fields):
            if path:
                report_path(kernel, path, **fields)
            if inner:
                inner(path="inner")
            if fail:
                raise RuntimeError(path)

        clean_cube_many_threads = clean_cube
        """,
    )
    monkeypatch.setenv(ENV, "hogbom=fast")
    monkeypatch.setenv(TRACE_ENV, str(tmp_path / "trace"))
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    wrapper(path="S")
    impl("hogbom", "clean_cube", "fast")(path="untraced")
    worker = threading.Thread(target=lambda: _switch.report_path("hogbom", "thread"))
    worker.start()
    worker.join()
    wrapper()
    with pytest.raises(RuntimeError):
        wrapper(path="declined", fail=True)
    wrapper(path="outer", inner=wrapper)
    wrapper(path="S", kernel="dft", device_s=1.0)  # an untraced dft call's report
    wrapper(path="gpu", device_s=2.5, wall_s="kept")
    (path,) = (tmp_path / "trace").iterdir()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["path"], r["error"]) for r in records] == [
        ("S", None),
        ("fast", None),
        ("declined", "RuntimeError"),
        ("inner", None),
        ("outer", None),
        ("fast", None),
        ("gpu", None),
    ]
    assert [r.get("device_s") for r in records] == [None] * 6 + [2.5]
    assert isinstance(records[-1]["wall_s"], float)


def test_trace_records_a_raising_call(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, "hogbom=ref")
    monkeypatch.setenv(TRACE_ENV, str(tmp_path))
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    with pytest.raises(TypeError):
        wrapper(residual_cube=np.zeros((2, 2)))
    (path,) = tmp_path.iterdir()
    (record,) = map(json.loads, path.read_text().splitlines())
    assert (record["impl"], record["path"], record["error"]) == (
        "ref",
        "ref",
        "TypeError",
    )


def test_unwritable_trace_never_changes_the_outcome(monkeypatch, tmp_path, caplog):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv(ENV, "hogbom=ref")
    monkeypatch.setenv(TRACE_ENV, str(blocker))
    monkeypatch.setattr(_switch, "_trace_failed", set())
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    direct, switched = _hogbom_inputs(), _hogbom_inputs()
    expected = _hogbom_ext.clean_cube(**direct)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        result = wrapper(**switched)
        with pytest.raises(TypeError):  # the call's own exception, not OSError
            wrapper(residual_cube=np.zeros((2, 2)))
    assert result.keys() == expected.keys()
    for key, value in expected.items():
        assert np.asarray(result[key]).tobytes() == np.asarray(value).tobytes()
    for key in ("residual_cube", "model_cube"):
        assert direct[key].tobytes() == switched[key].tobytes()
    (warning,) = caplog.records
    assert "cannot write trace lines" in warning.getMessage()


def test_impl_imports_without_holding_the_lock(fake_module):
    """An implementation module may resolve the reference while it imports."""
    fake_module(
        "_kernels_fake_reentrant",
        """
        from astroviper._kernels._switch import impl

        reference = impl("hogbom", "clean_cube", "ref")
        clean_cube = clean_cube_many_threads = reference
        """,
    )
    found = []
    worker = threading.Thread(
        target=lambda: found.append(impl("hogbom", "clean_cube", "fast")), daemon=True
    )
    worker.start()
    worker.join(timeout=30)
    assert not worker.is_alive(), "impl() deadlocked on a re-entrant import"
    assert found == [_hogbom_ext.clean_cube]


def test_missing_module_raises_import_error(fake_module, monkeypatch, capsys):
    module = fake_module("_kernels_fake_not_built")
    message = f"hogbom=fast: module {module} is not available"
    with pytest.raises(ImportError, match=re.escape(message)):
        impl("hogbom", "clean_cube", "fast")
    monkeypatch.setenv(ENV, "hogbom=fast")
    wrapper = dispatch("hogbom", _hogbom_ext.clean_cube)
    with pytest.raises(ImportError, match=re.escape(message)):
        wrapper(**_hogbom_inputs())
    assert check_main(["--check"]) == 1
    assert f"ASTROVIPER_KERNELS check failed: {message}" in capsys.readouterr().err


def test_import_error_inside_a_module_is_not_relabelled(fake_module):
    fake_module("_kernels_fake_broken", "import _kernels_fake_missing_dependency\n")
    with pytest.raises(ModuleNotFoundError) as caught:
        impl("hogbom", "clean_cube", "fast")
    assert caught.value.name == "_kernels_fake_missing_dependency"
    assert "is not available" not in str(caught.value)


def test_missing_extension_of_a_package_raises_import_error(fake_module, tmp_path):
    """A registered package whose compiled extension (a submodule) was not
    built, as in a build without the fast kernels."""
    package = fake_module("_kernels_fake_package")
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text(
        f"from {package}._fast_ext import clean_cube\n"
    )
    importlib.invalidate_caches()
    with pytest.raises(ImportError) as caught:
        impl("hogbom", "clean_cube", "fast")
    assert str(caught.value) == (
        f"hogbom=fast: module {package} is not available "
        "(not built, or skipped at configure time for the compiler, its "
        "floating-point flags or the module's compile probe; see the build's "
        "'AstroVIPER: skipping' messages)"
    )
    assert caught.value.__cause__.name == f"{package}._fast_ext"


def test_info_logged_once_per_kernel_and_impl_with_isa(fake_module, caplog):
    module = fake_module(
        "_kernels_fake_isa",
        """
        ISA = "avx2"

        def clean_cube(*args, **kwargs):
            return "fast"

        clean_cube_many_threads = clean_cube
        """,
    )
    with caplog.at_level(logging.INFO, logger="astroviper.kernels"):
        for entry in ("clean_cube", "clean_cube_many_threads", "clean_cube"):
            impl("hogbom", entry, "fast")
    assert [r.getMessage() for r in caplog.records] == [
        f"kernel hogbom=fast from {module} (ISA avx2)"
    ]


def test_check_command_checks_the_trace_dir(monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv(ENV, "hogbom=ref")
    monkeypatch.setenv(TRACE_ENV, str(blocker))
    assert check_main(["--check"]) == 1
    assert "ASTROVIPER_KERNELS check failed: " in capsys.readouterr().err
    monkeypatch.setenv(TRACE_ENV, str(tmp_path / "trace"))
    assert check_main(["--check"]) == 0
    assert list((tmp_path / "trace").iterdir()) == []
    monkeypatch.delenv(ENV)
    assert check_main(["--check"]) == 0
    assert "is set but ASTROVIPER_KERNELS is not" in capsys.readouterr().err


def test_typo_fails_at_shim_import(run_python):
    shim = SHIMS["hogbom"][0]
    done = run_python(
        "-c", f"import {shim}", check=False, ASTROVIPER_KERNELS="hogbom=fsat"
    )
    assert done.returncode != 0
    expected = (
        "ValueError: ASTROVIPER_KERNELS='hogbom=fsat', token 'hogbom=fsat': unknown"
    )
    assert expected in done.stderr


def test_check_command(run_python):
    out = run_python("-m", "astroviper._kernels", "--check", ASTROVIPER_KERNELS=ALL_REF)
    last = out.strip().splitlines()[-1]
    assert last == (
        f"ASTROVIPER_KERNELS={ALL_REF!r} (hooked): "
        "dft=ref, hogbom=ref, asp=ref, fft=ref, grid=ref"
    )
    out = run_python("-m", "astroviper._kernels", "--check", ASTROVIPER_KERNELS="ref1")
    assert out.strip().splitlines()[-1] == (
        "ASTROVIPER_KERNELS='ref1' (hooked): "
        "dft=ref, hogbom=ref, asp=ref, fft=ref, grid=ref1"
    )
    done = run_python(
        "-m",
        "astroviper._kernels",
        "--check",
        check=False,
        ASTROVIPER_KERNELS="asp=gpu",
    )
    assert done.returncode == 1
    assert "ASTROVIPER_KERNELS check failed: " in done.stderr
    assert "'asp' has no implementation 'gpu'" in done.stderr


def test_hooked_entries_pickle_by_reference(run_python):
    shims = [shim for shim, _, _ in SHIMS.values()]
    shims += [name for name, _, _ in SELF_HOOKED.values()]
    names = [f"{shim}.{e}" for shim, _, entries in SHIMS.values() for e in entries]
    names += [
        f"{name}.{e}" for name, entries, _ in SELF_HOOKED.values() for e in entries
    ]
    code = "\n".join(
        ["import pickle", *(f"import {shim}" for shim in shims)]
        + [
            f"assert {n}.__wrapped__ and pickle.loads(pickle.dumps({n})) is {n}"
            for n in names
        ]
    )
    run_python("-c", code, ASTROVIPER_KERNELS=ALL_REF)
