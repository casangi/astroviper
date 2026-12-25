"""Tests of the kernel switch: the ``kernels`` value (its strict grammar, the
dict form and its options, and every error of its invalid values, as the
package docstring of ``astroviper._kernels`` describes them), ``resolve``,
``wrap``, ``check``, ``impl``'s options, the caches and the trace.

The in-process tests drive ``astroviper._kernels._switch`` directly; whatever
the shims of this session look like, they wrap the reference entries
themselves. A fake ``hogbom=fast`` implementation (this module's
``clean_cube``) shows the grammar and the switching with a second
implementation, and a fake ``hogbom=gpu`` module the options. The command
line runs in a subprocess.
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
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _switch, check, resolve
from astroviper._kernels.__main__ import main as check_main
from astroviper._kernels._switch import RESERVED, impl
from astroviper.processing_functions.imaging.model_update.deconvolvers.hogbom import (
    _hogbom_ext,
)
from tests.unit.kernels.conftest import ALL_REF, SELF_HOOKED, SHIMS

ALL_REFERENCE = {
    "dft": "ref",
    "hogbom": "ref",
    "asp": "ref",
    "fft": "ref",
    "grid": "ref",
    "weights": "ref",
    "dft_image": "ref",
    "vis": "ref",
    "aw": "ref",
    "aw_image": "ref",
    "w_image": "ref",
}


def clean_cube(*args, **kwargs):
    """The fake ``hogbom=fast`` entry."""
    return "fast"


@pytest.fixture
def fake_fast(monkeypatch):
    """Register this module as ``hogbom=fast`` for one test."""
    monkeypatch.setitem(_switch._REGISTRY["hogbom"], "fast", __name__)
    for name in ("_resolved", "_bound", "_choices", "_plans"):
        monkeypatch.setattr(_switch, name, {})


@pytest.fixture
def fake_module(monkeypatch, tmp_path):
    """``fake_module(name, source=None)`` registers module ``name`` as
    ``hogbom=fast``, written from ``source`` (``None``: no such module)."""
    names = []
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("_resolved", "_bound", "_choices", "_plans"):
        monkeypatch.setattr(_switch, name, {})
    monkeypatch.setattr(_switch, "_logged", set())

    def register(name, source=None):
        if source is not None:
            (tmp_path / f"{name}.py").write_text(textwrap.dedent(source))
            importlib.invalidate_caches()
        monkeypatch.setitem(_switch._REGISTRY["hogbom"], "fast", name)
        _switch._choices.clear()
        _switch._plans.clear()
        names.append(name)
        return name

    yield register
    for name in names:
        sys.modules.pop(name, None)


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


def _traced(selection, trace_dir, kernel="hogbom", entry="clean_cube"):
    """The entry that ``resolve`` gives for ``selection`` with a trace."""
    return resolve({"selection": selection, "trace": str(trace_dir)}, kernel, entry)


def test_registry_holds_the_reference_pairs():
    assert {k: set(v) for k, v in _switch._REGISTRY.items()} == {
        "dft": {"ref", "fast", "gpu"},
        "hogbom": {"ref", "fast", "gpu"},
        "asp": {"ref", "fast", "gpu"},
        "fft": {"ref", "gpu"},
        "grid": {"ref", "fast", "gpu", "ref1"},
        "weights": {"ref", "fast", "gpu"},
        "dft_image": {"ref", "fast", "gpu"},
        "vis": {"ref", "fast", "gpu"},
        "aw": {"ref", "fast"},
        "aw_image": {"ref", "gpu"},
        "w_image": {"ref", "gpu"},
    }
    for kernel, (shim, ext, entries) in SHIMS.items():
        assert _switch._ENTRIES[kernel] == entries
        for entry in entries:
            assert impl(kernel, entry, "ref") is getattr(
                import_module(f"{shim}.{ext}"), entry
            )
    assert tuple(SELF_HOOKED) == _switch._PYTHON_REFERENCE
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
    fast = pytest.importorskip(
        "astroviper._kernels.fast.grid", exc_type=ModuleNotFoundError
    )
    for entry in _switch._ENTRIES["grid"]:
        assert impl("grid", entry, "fast") is getattr(fast, entry)


def _spy(function):
    """A spy on ``function`` with its names, as a test installs one."""

    @functools.wraps(function)
    def spy(*args, **kwargs):
        return function(*args, **kwargs)

    return spy


def test_a_self_hooked_reference_is_the_modules_own_function(monkeypatch):
    """wrap() records the function a self-hooked module defines, and impl()
    returns it whatever the module's attribute holds at its first call (a
    test's spy, which may call the entry it replaced); without a record a
    replacement of the attribute is returned but never kept, and a wrapper
    there stands for the function it wraps. A spy given to wrap() is not
    recorded, even with the entry's names (functools.wraps)."""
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
            patched.setattr(module, entry, _switch.wrap("fft=ref", "fft", spy))
            assert impl("fft", entry, "ref") is spy and not _switch._originals
        with monkeypatch.context() as patched:
            patched.setattr(module, entry, _switch.wrap("fft=ref", "fft", own))
            assert _switch._originals == {("fft", entry): own}  # recorded
            patched.setattr(module, entry, spy)  # replaced before the first call
            assert impl("fft", entry, "ref") is own
            _switch._resolved.clear()
            patched.setattr(_switch, "_originals", {})
            wrapped_spy = _switch.wrap("fft=ref", "fft", spy)  # a spy's wrapper
            patched.setattr(module, entry, wrapped_spy)
            assert impl("fft", entry, "ref") is spy
        _switch._originals.clear()
        _switch._resolved.clear()
        assert impl("fft", entry, "ref") is own  # the attribute, or a wrapper's own
        assert _switch._resolved[("fft", entry, "ref")] is own


def test_impl_rejects_unhooked_entries_and_unregistered_pairs():
    message = "is not an entry of kernel .hogbom.; its entries: clean_cube, clean_cube_"
    with pytest.raises(ValueError, match=message):
        impl("hogbom", "clean", "ref")
    with pytest.raises(ValueError, match="has no implementation 'ref1'"):
        impl("asp", "clean", "ref1")


def test_trace_lines(monkeypatch, tmp_path):
    monkeypatch.setattr(_switch, "_traced", set())
    traced = _traced("hogbom=ref", tmp_path)
    inputs = _hogbom_inputs()
    traced(inputs.pop("residual_cube"), **inputs)
    traced(**_hogbom_inputs())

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


def test_trace_lines_list_arrays_not_types(tmp_path):
    """A NumPy scalar type given as an argument (``fft_lm_to_uv``'s
    ``complex_dtype``) has ``shape`` and ``dtype`` attributes, as a class: the
    line lists the arrays only, and is written."""
    traced = _traced("fft=ref", tmp_path, "fft", "fft_lm_to_uv")
    traced(np.ones((4, 6)), complex_dtype=np.complex64, fft_backend="scipy")
    (path,) = tmp_path.iterdir()
    (record,) = map(json.loads, path.read_text().splitlines())
    assert (record["shapes"], record["dtypes"]) == ({"0": [4, 6]}, {"0": "float64"})


def test_trace_records_the_reported_path(fake_module, tmp_path):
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
    traced = _traced("hogbom=fast", tmp_path / "trace")
    traced(path="S")
    impl("hogbom", "clean_cube", "fast")(path="untraced")
    worker = threading.Thread(target=lambda: _switch.report_path("hogbom", "thread"))
    worker.start()
    worker.join()
    traced()
    with pytest.raises(RuntimeError):
        traced(path="declined", fail=True)
    traced(path="outer", inner=traced)
    traced(path="S", kernel="dft", device_s=1.0)  # an untraced dft call's report
    traced(path="gpu", device_s=2.5, wall_s="kept")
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


def test_trace_records_a_raising_call(tmp_path):
    traced = _traced("hogbom=ref", tmp_path)
    with pytest.raises(TypeError):
        traced(residual_cube=np.zeros((2, 2)))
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
    monkeypatch.setattr(_switch, "_trace_failed", set())
    traced = _traced("hogbom=ref", blocker)
    direct, switched = _hogbom_inputs(), _hogbom_inputs()
    expected = _hogbom_ext.clean_cube(**direct)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        result = traced(**switched)
        with pytest.raises(TypeError):  # the call's own exception, not OSError
            traced(residual_cube=np.zeros((2, 2)))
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


def test_missing_module_raises_import_error(fake_module, capsys):
    module = fake_module("_kernels_fake_not_built")
    message = f"hogbom=fast: module {module} is not available"
    with pytest.raises(ImportError, match=re.escape(message)):
        impl("hogbom", "clean_cube", "fast")
    wrapper = _switch.wrap("hogbom=fast", "hogbom", _hogbom_ext.clean_cube)
    with pytest.raises(ImportError, match=re.escape(f"kernels: {message}")):
        wrapper(**_hogbom_inputs())
    assert check_main(["--check", "hogbom=fast"]) == 1
    assert f"kernels check failed: kernels: {message}" in capsys.readouterr().err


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


def test_check_command_checks_the_trace_dir(tmp_path, capsys):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    value = json.dumps({"selection": "hogbom=ref", "trace": str(blocker)})
    assert check_main(["--check", value]) == 1
    assert "kernels check failed: kernels['trace']=" in capsys.readouterr().err
    value = json.dumps({"selection": "hogbom=ref", "trace": str(tmp_path / "trace")})
    assert check_main(["--check", value]) == 0
    assert list((tmp_path / "trace").iterdir()) == []


def test_check_command(run_python):
    out = run_python("-m", "astroviper._kernels", "--check", ALL_REF)
    last = out.strip().splitlines()[-1]
    assert last == (
        f"kernels={ALL_REF!r}: asp=ref, aw=ref, aw_image=ref, dft=ref, dft_image=ref, fft=ref, "
        "grid=ref, hogbom=ref, vis=ref, w_image=ref, weights=ref"
    )
    done = run_python("-m", "astroviper._kernels", "--check", "asp=ref1", check=False)
    assert done.returncode == 1
    assert "kernels check failed: " in done.stderr
    assert "'asp' has no implementation 'ref1'" in done.stderr
    done = run_python("-m", "astroviper._kernels", "--check", check=False)
    assert done.returncode == 2  # argparse: --check takes a value
    assert "--check: expected one argument" in done.stderr


# ---------------------------------------------------------------- the kernels value
@pytest.fixture
def fresh(monkeypatch):
    """Empty caches of the switch for one test (their values depend on the
    registry, which a test may change)."""
    for name in ("_resolved", "_bound", "_choices", "_plans", "_originals"):
        monkeypatch.setattr(_switch, name, {})
    monkeypatch.setattr(_switch, "_logged", set())


@pytest.fixture
def fake_impl(fresh, monkeypatch, tmp_path):
    """``fake_impl(name, source)`` registers module ``_kernels_fake_<name>``,
    written from ``source``, as ``hogbom=<name>``."""
    names = []
    monkeypatch.syspath_prepend(str(tmp_path))

    def register(name, source):
        module = f"_kernels_fake_{name}"
        (tmp_path / f"{module}.py").write_text(textwrap.dedent(source))
        importlib.invalidate_caches()
        monkeypatch.setitem(_switch._REGISTRY["hogbom"], name, module)
        names.append(module)
        return module

    yield register
    for module in names:
        sys.modules.pop(module, None)


#: A fake ``hogbom=gpu`` module: its entries return ``"gpu"``, and those that
#: its ``bind`` makes return the options they were bound to.
FAKE_GPU = """
def clean_cube(*args, **kwargs):
    return "gpu"


clean_cube_many_threads = clean_cube


def bind(entry, *, gpu_min_size=None, gpu_memory_limit=None, force=None):
    def bound(*args, **kwargs):
        return {"entry": entry, "gpu_min_size": gpu_min_size,
                "gpu_memory_limit": gpu_memory_limit, "force": force}
    return bound
"""

#: The messages of the invalid values (exact), one value each.
INVALID_VALUES = [
    ([], TypeError, "kernels must be None, a str or a dict, not list"),
    (3, TypeError, "kernels must be None, a str or a dict, not int"),
    (
        "",
        ValueError,
        "kernels='': expected a selection such as 'fast' "
        "(None selects the reference kernels)",
    ),
    *[
        (
            value,
            ValueError,
            f"kernels={value!r}, token {token!r}: expected '<impl>' or "
            "'<kernel>=<impl>', lowercase, without spaces",
        )
        for value, token in [
            ("Fast", "Fast"),
            ("hogbom = gpu", "hogbom = gpu"),
            ("*=fast", "*=fast"),
            ("hogbom=gpu:g2", "hogbom=gpu:g2"),
            ("grid=ref1:t1", "grid=ref1:t1"),
            ("FAST", "FAST"),
            ("hogbom=GPU", "hogbom=GPU"),
            (" fast", " fast"),
            ("fast,", ""),
            (",fast", ""),
            ("ref,,dft=ref", ""),
            ("dft=", "dft="),
            ("=ref", "=ref"),
            ("dft==ref", "dft==ref"),
            ("dft=ref=ref", "dft=ref=ref"),
        ]
    ],
    (
        "fast,hogbom=gpux",
        ValueError,
        "kernels='fast,hogbom=gpux', token 'hogbom=gpux': unknown implementation "
        "'gpux'; implementations: fast, gpu, ref, ref1",
    ),
    (
        "hogbum=fast",
        ValueError,
        "kernels='hogbum=fast', token 'hogbum=fast': unknown kernel 'hogbum'; "
        "kernels: asp, aw, aw_image, dft, dft_image, fft, grid, hogbom, vis, w_image, weights",
    ),
    *[
        (
            f"{kernel}=fast",
            ValueError,
            f"kernels='{kernel}=fast', token '{kernel}=fast': kernel {kernel!r} is "
            "reserved, not implemented yet",
        )
        for kernel in RESERVED
    ],
    (
        "asp=ref1",
        ValueError,
        "kernels='asp=ref1', token 'asp=ref1': 'asp' has no implementation 'ref1'; "
        "its implementations: fast, gpu, ref",
    ),
    (
        "fft=fast",
        ValueError,
        "kernels='fft=fast', token 'fft=fast': 'fft' has no implementation 'fast'; "
        "its implementations: gpu, ref",
    ),
    (
        "aw=gpu",
        ValueError,
        "kernels='aw=gpu', token 'aw=gpu': 'aw' has no implementation 'gpu'; "
        "its implementations: fast, ref",
    ),
    (
        "weights=ref1",
        ValueError,
        "kernels='weights=ref1', token 'weights=ref1': 'weights' has no implementation "
        "'ref1'; its implementations: fast, gpu, ref",
    ),
    (
        "dft_image=ref1",
        ValueError,
        "kernels='dft_image=ref1', token 'dft_image=ref1': 'dft_image' has no "
        "implementation 'ref1'; its implementations: fast, gpu, ref",
    ),
    (
        "hogbom=gpu,fast",
        ValueError,
        "kernels='hogbom=gpu,fast', token 'fast': a bare implementation must be "
        "the first token",
    ),
    (
        "hogbom=gpu,hogbom=fast",
        ValueError,
        "kernels='hogbom=gpu,hogbom=fast': kernel 'hogbom' is named twice",
    ),
    (
        {"trce": "x"},
        ValueError,
        "kernels: unknown key 'trce'; keys: gpu_memory_limit, gpu_min_size, "
        "selection, trace",
    ),
    (
        {"selection": {"hogbom": "gpu"}},
        TypeError,
        "kernels['selection'] must be a str, not dict",
    ),
    (
        {"selection": ""},
        ValueError,
        "kernels['selection']='': expected a selection such as 'fast' "
        "(None selects the reference kernels)",
    ),
    (
        {"selection": "Fast"},
        ValueError,
        "kernels['selection']='Fast', token 'Fast': expected '<impl>' or "
        "'<kernel>=<impl>', lowercase, without spaces",
    ),
    (
        {"trace": Path("trace")},
        TypeError,
        f"kernels['trace'] must be None or a str, not {type(Path()).__name__}",
    ),
    ({"trace": ""}, ValueError, "kernels['trace']='': expected a directory path"),
    (
        {"gpu_min_size": 0},
        TypeError,
        "kernels['gpu_min_size'] must be a dict {kernel: int}, not int",
    ),
    *[
        (
            {"gpu_min_size": {kernel: 0}},
            ValueError,
            f"kernels['gpu_min_size']: kernel {kernel!r} has no gpu implementation; "
            "kernels with one: asp, aw_image, dft, dft_image, fft, grid, hogbom, vis, w_image, weights",
        )
        for kernel in ("hogbum",)
    ],
    (
        {"gpu_min_size": {"hogbom": -1}},
        ValueError,
        "kernels['gpu_min_size']['hogbom']=-1: expected an integer >= 0",
    ),
    (
        {"gpu_min_size": {"hogbom": True}},
        TypeError,
        "kernels['gpu_min_size']['hogbom']=True: expected an integer >= 0, not bool",
    ),
    (
        {"gpu_min_size": {"fft": 1.5}},
        TypeError,
        "kernels['gpu_min_size']['fft']=1.5: expected an integer >= 0, not float",
    ),
    *[
        (
            {"gpu_memory_limit": limit},
            ValueError,
            f"kernels['gpu_memory_limit']={limit!r}: expected a byte count > 0 (such "
            "as 6442450944) or a percentage of the device memory (such as '25%')",
        )
        for limit in (
            "4GiB",
            0,
            -1,
            "0%",
            "0.0%",
            "100.5%",
            "101%",
            "-5%",
            "25 %",
            " 25%",
            "25%%",
            "1e2%",
            "nan%",
            "6442450944",
            "",
        )
    ],
    *[
        (
            {"gpu_memory_limit": limit},
            TypeError,
            "kernels['gpu_memory_limit'] must be None, an int or a str, not "
            + type(limit).__name__,
        )
        for limit in (True, 1.5e9, [1])
    ],
]


@pytest.mark.parametrize(
    "value, error, message", INVALID_VALUES, ids=[repr(v[0]) for v in INVALID_VALUES]
)
def test_invalid_kernels_values_raise_the_documented_errors(
    fresh, value, error, message
):
    for function in (_switch.parse_kernels, check):
        with pytest.raises(error) as raised:
            function(value)
        assert type(raised.value) is error and str(raised.value) == message
    with pytest.raises(error, match=re.escape(message)):
        resolve(value, "hogbom", "clean_cube")
    with pytest.raises(error, match=re.escape(message)):
        _switch.wrap(value, "hogbom", _hogbom_ext.clean_cube)


def test_none_is_not_parsed():
    with pytest.raises(TypeError, match="kernels=None selects the reference kernels"):
        _switch.parse_kernels(None)


#: The registered kernels, in the order of the expected selections below.
KERNELS = (
    "dft", "hogbom", "asp", "fft", "grid", "weights", "dft_image", "vis", "aw",
    "aw_image", "w_image",
)  # fmt: skip


@pytest.mark.parametrize(
    "value, selection",
    [
        ("ref", "ref ref ref ref ref ref ref ref ref ref ref"),
        ("fast", "fast fast fast ref fast fast fast fast fast ref ref"),
        ("gpu", "gpu gpu gpu gpu gpu gpu gpu gpu ref gpu gpu"),
        ("gpu,fft=ref", "gpu gpu gpu ref gpu gpu gpu gpu ref gpu gpu"),
        ("asp=gpu", "ref ref gpu ref ref ref ref ref ref ref ref"),
        ("fast,asp=gpu", "fast fast gpu ref fast fast fast fast fast ref ref"),
        ("gpu,asp=fast", "gpu gpu fast gpu gpu gpu gpu gpu ref gpu gpu"),
        ("dft=gpu", "gpu ref ref ref ref ref ref ref ref ref ref"),
        ("gpu,dft=fast", "fast gpu gpu gpu gpu gpu gpu gpu ref gpu gpu"),
        ("fast,dft=gpu", "gpu fast fast ref fast fast fast fast fast ref ref"),
        ("fast,hogbom=gpu", "fast gpu fast ref fast fast fast fast fast ref ref"),
        (
            "fast,hogbom=gpu,fft=gpu",
            "fast gpu fast gpu fast fast fast fast fast ref ref",
        ),
        ("dft=fast", "fast ref ref ref ref ref ref ref ref ref ref"),
        ("ref,hogbom=fast", "ref fast ref ref ref ref ref ref ref ref ref"),
        (
            "hogbom=ref,dft=fast,asp=fast",
            "fast ref fast ref ref ref ref ref ref ref ref",
        ),
        ({}, "ref ref ref ref ref ref ref ref ref ref ref"),
        (
            {"selection": "fast,fft=gpu"},
            "fast fast fast gpu fast fast fast fast fast ref ref",
        ),
        ("grid=ref1", "ref ref ref ref ref1 ref ref ref ref ref ref"),
        ("ref1", "ref ref ref ref ref1 ref ref ref ref ref ref"),
        ("ref1,grid=ref", "ref ref ref ref ref ref ref ref ref ref ref"),
        ("fast,grid=ref1", "fast fast fast ref ref1 fast fast fast fast ref ref"),
        ("gpu,grid=ref1", "gpu gpu gpu gpu ref1 gpu gpu gpu ref gpu gpu"),
        (
            "fast,hogbom=gpu,fft=gpu,grid=ref",
            "fast gpu fast gpu ref fast fast fast fast ref ref",
        ),
        ("weights=ref", "ref ref ref ref ref ref ref ref ref ref ref"),
        ("grid=fast", "ref ref ref ref fast ref ref ref ref ref ref"),
        ("fast,grid=ref", "fast fast fast ref ref fast fast fast fast ref ref"),
        ("weights=fast", "ref ref ref ref ref fast ref ref ref ref ref"),
        ("fast,weights=ref", "fast fast fast ref fast ref fast fast fast ref ref"),
        ("grid=gpu", "ref ref ref ref gpu ref ref ref ref ref ref"),
        ("gpu,grid=ref", "gpu gpu gpu gpu ref gpu gpu gpu ref gpu gpu"),
        ("weights=gpu", "ref ref ref ref ref gpu ref ref ref ref ref"),
        ("gpu,weights=fast", "gpu gpu gpu gpu gpu fast gpu gpu ref gpu gpu"),
        ("dft_image=fast", "ref ref ref ref ref ref fast ref ref ref ref"),
        ("fast,dft_image=ref", "fast fast fast ref fast fast ref fast fast ref ref"),
        ("dft=fast,dft_image=fast", "fast ref ref ref ref ref fast ref ref ref ref"),
        ("gpu,dft_image=fast", "gpu gpu gpu gpu gpu gpu fast gpu ref gpu gpu"),
        ("dft_image=gpu", "ref ref ref ref ref ref gpu ref ref ref ref"),
        ("gpu,dft_image=ref", "gpu gpu gpu gpu gpu gpu ref gpu ref gpu gpu"),
        ("fast,dft_image=gpu", "fast fast fast ref fast fast gpu fast fast ref ref"),
        ("vis=fast", "ref ref ref ref ref ref ref fast ref ref ref"),
        ("fast,vis=ref", "fast fast fast ref fast fast fast ref fast ref ref"),
        ("vis=gpu", "ref ref ref ref ref ref ref gpu ref ref ref"),
        ("gpu,vis=fast", "gpu gpu gpu gpu gpu gpu gpu fast ref gpu gpu"),
        ("fast,vis=gpu", "fast fast fast ref fast fast fast gpu fast ref ref"),
        ("aw=fast", "ref ref ref ref ref ref ref ref fast ref ref"),
        ("fast,aw=ref", "fast fast fast ref fast fast fast fast ref ref ref"),
        ("gpu,aw=fast", "gpu gpu gpu gpu gpu gpu gpu gpu fast gpu gpu"),
        ("aw_image=gpu", "ref ref ref ref ref ref ref ref ref gpu ref"),
        (
            "fast,aw_image=gpu,w_image=gpu",
            "fast fast fast ref fast fast fast fast fast gpu gpu",
        ),
    ],
    ids=str,
)
def test_valid_selections(fresh, value, selection):
    """A leading bare implementation for every kernel that has it, then one
    kernel per token; kernels no token names stay ``ref``."""
    choice = _switch.parse_kernels(value)
    expected = dict(zip(KERNELS, selection.split(), strict=True))
    assert choice.selection == expected
    assert choice._fields == ("selection", "gpu_min_size", "gpu_memory_limit", "trace")
    assert (choice.gpu_min_size, choice.gpu_memory_limit, choice.trace) == (
        {},
        None,
        None,
    )


def test_the_dict_form_keeps_its_options_and_the_callers_dict(fresh, tmp_path):
    value = {
        "selection": "fast,hogbom=gpu",
        "gpu_min_size": {"hogbom": 0, "fft": 5},
        "gpu_memory_limit": "25%",
        "trace": str(tmp_path),
    }
    before = json.dumps(value, sort_keys=True)
    choice = _switch.parse_kernels(value)
    assert isinstance(choice, _switch.KernelChoice)
    assert choice.gpu_min_size == {"hogbom": 0, "fft": 5}
    assert (choice.gpu_memory_limit, choice.trace) == ("25%", str(tmp_path))
    assert json.dumps(value, sort_keys=True) == before
    with pytest.raises(TypeError):
        choice.selection["dft"] = "ref"
    with pytest.raises(TypeError):
        choice.gpu_min_size["hogbom"] = 1
    with pytest.raises(AttributeError):
        choice.trace = None
    # A floor of a kernel that is not selected as gpu is accepted.
    assert _switch.parse_kernels({"gpu_min_size": {"fft": 0}}).selection["fft"] == "ref"


@pytest.mark.parametrize(
    "value, limit",
    [
        (None, None),
        (1, ("bytes", 1)),
        (6442450944, ("bytes", 6442450944)),
        ("25%", ("fraction", 0.25)),
        ("100%", ("fraction", 1.0)),
        ("0.5%", ("fraction", 0.005)),
        ("12.5%", ("fraction", 0.125)),
    ],
)
def test_memory_limits(value, limit):
    assert _switch.memory_limit(value, "gpu_memory_limit") == limit
    assert _switch.parse_kernels({"gpu_memory_limit": value}).gpu_memory_limit == value


def test_choices_are_cached_per_value(fresh):
    assert _switch.parse_kernels("fast") is _switch.parse_kernels("fast")
    value = {"selection": "fast", "gpu_min_size": {"hogbom": 0}}
    choice = _switch.parse_kernels(value)
    same = {"gpu_min_size": {"hogbom": 0}, "selection": "fast"}
    assert _switch.parse_kernels(same) is choice
    value["gpu_min_size"]["hogbom"] = 1  # a changed dict is parsed again
    assert _switch.parse_kernels(value).gpu_min_size == {"hogbom": 1}
    assert _switch.parse_kernels({"selection": "fast"}) is not _switch.parse_kernels(
        "fast"
    )


def test_the_gpu_min_size_units_cover_the_gpu_kernels():
    with_gpu = {k for k, impls in _switch._REGISTRY.items() if "gpu" in impls}
    assert set(_switch.GPU_MIN_SIZE_UNITS) == with_gpu


def test_the_package_exports_the_api():
    import astroviper._kernels as kernels

    for name in ("check", "impl", "parse_kernels", "report_path", "resolve"):
        assert getattr(kernels, name) is getattr(_switch, name)


def test_kernels_argument():
    assert _switch.kernels_argument("fast,hogbom=gpu") == "fast,hogbom=gpu"
    value = '{"selection": "hogbom=gpu", "gpu_min_size": {"hogbom": 0}}'
    assert _switch.kernels_argument(value) == json.loads(value)
    with pytest.raises(ValueError, match=r"kernels='\{\"selection\"': not a JSON"):
        _switch.kernels_argument('{"selection"')


def test_ref_resolves_to_the_reference_entries_themselves(fresh):
    for kernel, entries in _switch._ENTRIES.items():
        for entry in entries:
            reference = impl(kernel, entry, "ref")
            assert resolve("ref", kernel, entry) is reference
            assert resolve({"selection": "ref"}, kernel, entry) is reference
            assert resolve({"gpu_min_size": {"fft": 0}}, kernel, entry) is reference
    assert resolve("fast,hogbom=ref", "hogbom", "clean_cube") is _hogbom_ext.clean_cube


def test_resolve_runs_the_selection(fake_fast, fresh):
    assert resolve("hogbom=fast", "hogbom", "clean_cube") is clean_cube
    assert resolve("fast", "hogbom", "clean_cube")() == "fast"
    with pytest.raises(ValueError, match="'clean' is not an entry of kernel"):
        resolve("ref", "hogbom", "clean")
    with pytest.raises(
        ValueError, match="'clean': unknown kernel 'pol'; kernels: asp, aw, aw_image"
    ):
        resolve("ref", "pol", "clean")


def test_resolve_binds_the_gpu_options_only(fake_impl):
    fake_impl("gpu", FAKE_GPU)
    module = import_module("_kernels_fake_gpu")
    bound = {"selection": "hogbom=gpu", "gpu_min_size": {"hogbom": 7}}
    assert resolve(bound, "hogbom", "clean_cube_many_threads")() == {
        "entry": "clean_cube_many_threads",
        "gpu_min_size": 7,
        "gpu_memory_limit": None,
        "force": None,
    }
    limited = {"selection": "hogbom=gpu", "gpu_memory_limit": "25%"}
    assert resolve(limited, "hogbom", "clean_cube")()["gpu_memory_limit"] == "25%"
    # Without options, and with options of another kernel: the module's entry.
    assert resolve("hogbom=gpu", "hogbom", "clean_cube") is module.clean_cube
    other = {"selection": "hogbom=gpu", "gpu_min_size": {"fft": 0}}
    assert resolve(other, "hogbom", "clean_cube") is module.clean_cube
    # gpu options do not reach another implementation.
    assert resolve(
        {"selection": "ref", "gpu_memory_limit": 5}, "hogbom", "clean_cube"
    ) is (_hogbom_ext.clean_cube)
    # The bound entry is impl()'s, cached with its options.
    entry = resolve(bound, "hogbom", "clean_cube")
    assert entry is impl("hogbom", "clean_cube", "gpu", gpu_min_size=7)
    assert entry is not impl("hogbom", "clean_cube", "gpu", gpu_min_size=8)


def test_resolve_is_cached_per_value_kernel_and_entry(fake_fast, fresh, monkeypatch):
    first = resolve("hogbom=fast", "hogbom", "clean_cube")
    assert ("hogbom=fast", "hogbom", "clean_cube") in _switch._plans

    def not_again(kernels):
        raise AssertionError("parsed again")

    monkeypatch.setattr(_switch, "parse_kernels", not_again)
    assert resolve("hogbom=fast", "hogbom", "clean_cube") is first
    with pytest.raises(AssertionError, match="parsed again"):
        resolve("hogbom=fast", "hogbom", "clean_cube_many_threads")


def test_impl_options(fake_impl):
    fake_impl("gpu", FAKE_GPU)
    with pytest.raises(TypeError) as raised:
        impl("hogbom", "clean_cube", "ref", isa="best")
    assert str(raised.value) == "hogbom=ref has no option 'isa'; it takes none"
    with pytest.raises(TypeError) as raised:
        impl("hogbom", "clean_cube", "gpu", isa="generic")
    assert str(raised.value) == (
        "hogbom=gpu has no option 'isa'; its options: force, gpu_memory_limit, "
        "gpu_min_size"
    )
    entry = impl("hogbom", "clean_cube", "gpu", gpu_min_size=0, gpu_memory_limit=9)
    assert (
        impl("hogbom", "clean_cube", "gpu", gpu_memory_limit=9, gpu_min_size=0) is entry
    )
    assert entry()["gpu_min_size"] == 0 and entry()["gpu_memory_limit"] == 9
    # An option value that cannot be hashed: bound, not cached.
    forced = impl("hogbom", "clean_cube", "gpu", force=["fail@3"])
    assert forced()["force"] == ["fail@3"]
    assert impl("hogbom", "clean_cube", "gpu", force=["fail@3"]) is not forced


def test_the_real_gpu_modules_take_their_options(fresh):
    """``gpu_min_size`` and ``gpu_memory_limit``, checked when bound; without
    options the module's own entry (importing them needs no CuPy)."""
    for kernel, entries in (
        ("hogbom", ("clean_cube",)),
        ("fft", ("ifft_uv_to_lm",)),
        ("grid", ("anti_alias_grid",)),
        ("dft", ("dft_predict",)),
        ("weights", ("grid_imaging_weights",)),
        ("dft_image", ("dft_image", "dft_image_uv_sampling")),
        ("vis", ("calculate_visibilities",)),
        ("aw_image", ("aw_projection_image", "aw_projection_predict")),
        ("w_image", ("w_projection_image", "w_projection_predict")),
    ):
        module = import_module(_switch._REGISTRY[kernel]["gpu"])
        for entry in entries:
            assert impl(kernel, entry, "gpu") is getattr(module, entry)
            bound = impl(kernel, entry, "gpu", gpu_min_size=0)
            assert bound is not getattr(module, entry)
            assert bound.__wrapped__ is getattr(module, entry)
            with pytest.raises(  # the _-prefixed test options first (dft's)
                TypeError, match=r"its options: (_\w+, )*gpu_memory_limit, gpu_min"
            ):
                impl(kernel, entry, "gpu", isa="best")
            with pytest.raises(ValueError) as raised:
                impl(kernel, entry, "gpu", gpu_min_size=-1)
            assert str(raised.value) == "gpu_min_size=-1: expected an integer >= 0"
            with pytest.raises(TypeError) as raised:
                impl(kernel, entry, "gpu", gpu_min_size=True)
            assert str(raised.value) == (
                "gpu_min_size=True: expected an integer >= 0, not bool"
            )
            with pytest.raises(ValueError) as raised:
                impl(kernel, entry, "gpu", gpu_memory_limit="4GiB")
            assert str(raised.value) == (
                "gpu_memory_limit='4GiB': expected a byte count > 0 (such as "
                "6442450944) or a percentage of the device memory (such as '25%')"
            )
            with pytest.raises(ValueError, match="is not an entry of"):
                module.bind("clean")


def test_impl_validates_each_options_type_whatever_was_cached():
    """``1``, ``1.0`` and ``True`` are equal and hash alike, but each is its
    own option value: an entry bound to one is never returned for another,
    so the implementation's checks do not depend on the calls before."""
    for kernel, entry in (("hogbom", "clean_cube"), ("fft", "ifft_uv_to_lm")):
        one = impl(kernel, entry, "gpu", gpu_min_size=1)
        impl(kernel, entry, "gpu", gpu_min_size=0)
        assert impl(kernel, entry, "gpu", gpu_min_size=1) is one
        for value, name in ((True, "bool"), (1.0, "float"), (False, "bool")):
            with pytest.raises(TypeError) as raised:
                impl(kernel, entry, "gpu", gpu_min_size=value)
            assert str(raised.value) == (
                f"gpu_min_size={value!r}: expected an integer >= 0, not {name}"
            )
        limited = impl(kernel, entry, "gpu", gpu_memory_limit=1)
        with pytest.raises(TypeError, match="not bool"):
            impl(kernel, entry, "gpu", gpu_memory_limit=True)
        assert impl(kernel, entry, "gpu", gpu_memory_limit=1) is limited


def test_the_entries_bound_to_options_are_bounded():
    """``impl`` keeps the entries it bound to options for at most
    ``_CACHE_MAX`` distinct options (a worker that sees a new
    ``gpu_min_size`` per task keeps no more), and the option-less entries as
    before."""
    module = import_module(_switch._REGISTRY["hogbom"]["gpu"])
    resolved = len(_switch._resolved)
    for floor in range(2 * _switch._CACHE_MAX + 7):
        bound = impl("hogbom", "clean_cube", "gpu", gpu_min_size=10**9 + floor)
        assert bound.__wrapped__ is module.clean_cube
        value = {"selection": "hogbom=gpu", "gpu_min_size": {"hogbom": 10**10 + floor}}
        assert resolve(value, "hogbom", "clean_cube").__wrapped__ is module.clean_cube
    assert len(_switch._resolved) <= resolved + 1  # the module's own entry, at most
    assert len(_switch._bound) <= _switch._CACHE_MAX
    assert len(_switch._plans) <= _switch._CACHE_MAX


def test_an_implementation_that_no_kernel_registers_yet(fresh, monkeypatch):
    """A name the grammar knows before any kernel registers it is refused as
    a bare token (none at PR #461: every implementation has a kernel)."""
    assert all(
        any(name in impls for impls in _switch._REGISTRY.values())
        for name in _switch.IMPLEMENTATIONS
    )
    names = (*_switch.IMPLEMENTATIONS, "next")
    monkeypatch.setattr(_switch, "IMPLEMENTATIONS", names)
    with pytest.raises(ValueError) as raised:
        _switch.parse_kernels("next")
    assert str(raised.value) == (
        "kernels='next', token 'next': no kernel implements 'next' yet"
    )


def test_resolve_names_kernels_for_a_module_that_is_not_built(fake_module, fresh):
    module = fake_module("_kernels_fake_not_built")
    with pytest.raises(ImportError) as raised:
        resolve("hogbom=fast", "hogbom", "clean_cube")
    assert str(raised.value) == (
        f"kernels: hogbom=fast: module {module} is not available (not built, or "
        "skipped at configure time for the compiler, its floating-point flags or "
        "the module's compile probe; see the build's 'AstroVIPER: skipping' "
        "messages)"
    )
    assert raised.value.name == module
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)
    with pytest.raises(
        ImportError, match=re.escape(f"kernels: hogbom=fast: module {module}")
    ):
        check("hogbom=fast")
    fake_module(
        "_kernels_fake_broken_value", "import _kernels_fake_missing_dependency\n"
    )
    with pytest.raises(ModuleNotFoundError) as raised:
        resolve("hogbom=fast", "hogbom", "clean_cube")
    assert raised.value.name == "_kernels_fake_missing_dependency"


def test_a_trace_set_by_the_value(fresh, fake_module, monkeypatch, tmp_path, caplog):
    """``ref`` and the other implementations are traced when ``trace`` is set,
    with the path an implementation reports; an unwritable trace never changes
    a call, and its warning names ``kernels['trace']``."""
    fake_module(
        "_kernels_fake_traced",
        """
        from astroviper._kernels._switch import report_path

        def clean_cube(*args, **kwargs):
            report_path("hogbom", "S")
            return "fast"

        clean_cube_many_threads = clean_cube
        """,
    )
    trace = tmp_path / "trace"
    traced = resolve({"selection": "ref", "trace": str(trace)}, "hogbom", "clean_cube")
    assert traced is not _hogbom_ext.clean_cube
    direct, switched = _hogbom_inputs(), _hogbom_inputs()
    expected = _hogbom_ext.clean_cube(**direct)
    result = traced(**switched)
    for key, value in expected.items():
        assert np.array_equal(result[key], value)
    for key in ("residual_cube", "model_cube"):
        assert direct[key].tobytes() == switched[key].tobytes()
    fast = resolve(
        {"selection": "hogbom=fast", "trace": str(trace)}, "hogbom", "clean_cube"
    )
    assert fast() == "fast"
    (path,) = trace.iterdir()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["kernel"], r["entry"], r["impl"], r["path"]) for r in records] == [
        ("hogbom", "clean_cube", "ref", "ref"),
        ("hogbom", "clean_cube", "fast", "S"),
    ]
    assert records[0]["shapes"]["residual_cube"] == [1, 1, 1, 8, 8]
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    unwritable = {"selection": "hogbom=fast", "trace": str(blocker)}
    monkeypatch.setattr(_switch, "_trace_failed", set())
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        assert resolve(unwritable, "hogbom", "clean_cube")() == "fast"
    (warning,) = caplog.records
    assert warning.getMessage().startswith(
        f"kernels['trace']={blocker}: cannot write trace lines"
    )


def test_wrap_carries_the_shim_names_and_runs_the_selection(fake_fast, fresh):
    cases = [(k, shim, e) for k, (shim, _, e) in SHIMS.items()]
    cases += [(k, name, e) for k, (name, e, _) in SELF_HOOKED.items()]
    for kernel, shim, entries in cases:
        for entry in entries:
            function = impl(kernel, entry, "ref")
            wrapper = _switch.wrap("ref", kernel, function)
            assert wrapper.__wrapped__ is function
            assert wrapper.__module__ == shim
            assert wrapper.__name__ == wrapper.__qualname__ == entry
            assert wrapper.__doc__ == function.__doc__
    value = {"selection": "hogbom=fast"}
    wrapper = _switch.wrap(value, "hogbom", _hogbom_ext.clean_cube)
    value["selection"] = "ref"  # the wrapper keeps the value it was given
    assert wrapper(**_hogbom_inputs()) == "fast"
    reference = _switch.wrap("ref", "hogbom", _hogbom_ext.clean_cube)
    direct, switched = _hogbom_inputs(), _hogbom_inputs()
    expected = _hogbom_ext.clean_cube(**direct)
    result = reference(**switched)
    for key, value in expected.items():
        assert np.array_equal(result[key], value)
    with pytest.raises(ValueError, match="'clean' is not an entry of kernel 'hogbom'"):
        _switch.wrap("ref", "hogbom", _hogbom_ext.clean)


def test_a_wrapped_self_hooked_reference_is_the_modules_own_function(
    fresh, monkeypatch
):
    """The plugin replaces ``fourier_transform``'s functions with wrappers: the
    reference stays the module's own function (not the wrapper, which would
    call itself, nor a spy set later), and the wrappers pickle by reference."""
    import pickle

    name, entries, _ = SELF_HOOKED["fft"]
    module = import_module(name)
    for entry in entries:
        own = getattr(module, entry)
        own = getattr(own, "__wrapped__", own)
        wrapper = _switch.wrap("fft=ref", "fft", own)
        monkeypatch.setattr(module, entry, wrapper)
        assert impl("fft", entry, "ref") is own
        assert pickle.loads(pickle.dumps(wrapper)) is wrapper
        monkeypatch.setattr(module, entry, _spy(wrapper))  # set after the hook
        assert resolve("fft=ref", "fft", entry) is own
    plane = np.zeros((8, 8))
    plane[4, 3] = 1.0
    np.testing.assert_allclose(
        module.ifft_uv_to_lm(module.fft_lm_to_uv(plane)), plane, rtol=0, atol=1e-15
    )


def test_wrapped_extension_entries_pickle_by_reference(fresh, monkeypatch):
    import pickle

    for kernel, (shim, _, entries) in SHIMS.items():
        module = import_module(shim)
        for entry in entries:
            wrapper = _switch.wrap("ref", kernel, impl(kernel, entry, "ref"))
            monkeypatch.setattr(module, entry, wrapper)
            assert pickle.loads(pickle.dumps(wrapper)) is wrapper


def test_check_validates_imports_and_checks_the_trace(fresh, tmp_path):
    choice = check({"selection": "ref", "trace": str(tmp_path / "trace")})
    assert choice.selection == ALL_REFERENCE
    assert list((tmp_path / "trace").iterdir()) == []
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    with pytest.raises(OSError) as raised:
        check({"trace": str(blocker)})
    assert str(raised.value).startswith(
        f"kernels['trace']={str(blocker)!r}: cannot write a trace file there: "
    )


def test_check_of_gpu_without_cupy(fresh, monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "cupy" else find_spec(name, *args),
    )
    with pytest.raises(RuntimeError) as raised:
        check("hogbom=gpu")
    assert str(raised.value) == (
        "kernels: hogbom=gpu: CuPy is not available (install the gpu extra, pip "
        "install 'astroviper[gpu]', on Linux x86-64 or aarch64): no module named 'cupy'"
    )


def test_check_command_of_a_value(fresh, tmp_path, capsys):
    assert check_main(["--check", "ref"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "kernels='ref': asp=ref, aw=ref, aw_image=ref, dft=ref, dft_image=ref, fft=ref, "
        "grid=ref, hogbom=ref, vis=ref, w_image=ref, weights=ref"
    )
    trace = tmp_path / "trace"
    value = json.dumps({"selection": "ref", "trace": str(trace)})
    assert check_main(["--check", value]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"kernels={value!r}: asp=ref, aw=ref, aw_image=ref, dft=ref, dft_image=ref, fft=ref, "
        "grid=ref, hogbom=ref, vis=ref, w_image=ref, weights=ref"
    )
    assert trace.is_dir()
    for value, reason in [
        (
            "asp=ref1",
            "kernels='asp=ref1', token 'asp=ref1': 'asp' has no implementation",
        ),
        ('{"selection": "ref", "trce": 1}', "kernels: unknown key 'trce'"),
        ('{"selection"', "not a JSON object"),
        ('{"trace": 5}', "kernels['trace'] must be None or a str, not int"),
    ]:
        assert check_main(["--check", value]) == 1
        err = capsys.readouterr().err
        assert err.startswith("kernels check failed: ") and reason in err, err
