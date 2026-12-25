"""The build manifest and ``python -m astroviper._kernels --report`` (#499).

CMake writes ``astroviper/_kernels/_build_info.py``: each fast kernel module built,
or skipped with its reason. These tests hold the manifest to what is installed,
and, with ``--kernels-expect-fast`` (the CI jobs of every supported platform),
require every module the platform should have: the eight fast modules on Linux
x86-64 and aarch64 and on macOS arm64, and asp=gpu's host module on Linux.
"""

import importlib
import importlib.util
import platform
import sys

import pytest

from astroviper._kernels.__main__ import DEV_MODULE, FAST_MODULES, main, report

MACHINE = platform.machine().lower()
LINUX = sys.platform.startswith("linux") and MACHINE in (
    "x86_64",
    "amd64",
    "aarch64",
    "arm64",
)
MACOS_ARM = sys.platform == "darwin" and MACHINE == "arm64"


def _info():
    try:
        from astroviper._kernels import _build_info
    except ImportError:
        return None
    return _build_info


def _found(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ImportError:
        return False


def test_report_names_every_kernel_module(capsys):
    assert main(["--report"]) == 0
    out = capsys.readouterr().out
    for kernel in FAST_MODULES:
        assert f"  {kernel}=fast: " in out
    assert "  asp=gpu host module: " in out
    assert "GPU kernels: " in out
    assert report()[0].startswith("astroviper ")


def test_the_manifest_matches_what_is_installed():
    info = _info()
    if info is None:
        pytest.skip(
            "no build manifest (_build_info): a build from before #499, or not by CMake"
        )
    names = {
        module.rpartition(".")[2]: module
        for module in [*FAST_MODULES.values(), DEV_MODULE]
    }
    assert not set(info.BUILT) & set(info.SKIPPED), "a module is both built and skipped"
    for name in info.BUILT:
        importlib.import_module(names[name])  # built: it imports
    for name, reason in info.SKIPPED.items():
        assert reason, name
        assert not _found(names[name]), f"{name} is skipped ({reason}) but installed"


def test_every_module_of_the_platform_is_built(request):
    """With ``--kernels-expect-fast``, a supported platform has all its modules."""
    if not request.config.getoption("--kernels-expect-fast"):
        pytest.skip("only with --kernels-expect-fast (the CI jobs)")
    if not (LINUX or MACOS_ARM):
        pytest.skip(
            f"{sys.platform} {MACHINE} is not a platform the fast kernels are built for by default"
        )
    expected = list(FAST_MODULES.values()) + ([DEV_MODULE] if LINUX else [])
    missing = [module for module in expected if not _found(module)]
    info = _info()
    reasons = dict(info.SKIPPED) if info else {}
    assert not missing, [
        f"{m}: {reasons.get(m.rpartition('.')[2], 'no reason recorded')}"
        for m in missing
    ]
