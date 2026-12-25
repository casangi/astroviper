"""
``python -m astroviper._kernels --check KERNELS``: validate a ``kernels`` value.

``KERNELS`` is a selection string (``fast,hogbom=gpu``) or the dict form as a
JSON object (``{"selection": "hogbom=gpu", "gpu_memory_limit": "25%"}``).
Runs :func:`astroviper._kernels.check`: validates the value, imports the
module of every selected implementation, runs the module's own
``check_environment()`` where it has one (``hogbom=gpu``, ``dft=gpu``,
``grid=gpu`` and ``weights=gpu``: CuPy, NVRTC and the CUDA headers;
``fft=gpu``, ``aw_image=gpu`` and ``w_image=gpu``: those and cuFFT; ``asp=gpu``:
those and its host module ``_aspclean_dev_ext``; ``dft_image=gpu``: those and the
fast imager,
``_dft_image_fast_ext``, built in this build's small-angle mode; ``vis=gpu``:
those and ``vis=fast``; no device is touched) and, when the value sets a
trace, checks that its directory can be written, so that a
typo, a missing module or an unwritable trace fails before a long run starts
(a driver may import the kernels only late, in its workers). Prints the
selection, or exits with status 1 and the reason on standard error.

``python -m astroviper._kernels --report``: what this installation holds and what
this host offers, touching no device: the platform and compiler of the build
and each fast kernel module, built or skipped with the reason (the build
manifest, ``_build_info``, which CMake writes); then CuPy, NVRTC and cuFFT, and
whether the host has an NVIDIA driver. pip cannot show anything when it installs
a wheel, so this is where a user learns that GPU kernels are not available
(``--check gpu`` then checks a selection). Exits with status 0.
"""

import argparse
import importlib
import importlib.util
import platform
import sys

from astroviper._kernels._switch import check, kernels_argument

#: the fast kernel modules by kernel, and asp=gpu's host module
FAST_MODULES = {
    "asp": "astroviper._kernels.fast.aspclean._aspclean_fast_ext",
    "dft": "astroviper._kernels.fast.dft._dft_fast_ext",
    "dft_image": "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
    "grid": "astroviper._kernels.fast.grid._grid_fast_ext",
    "hogbom": "astroviper._kernels.fast.hogbom._hogbom_fast_ext",
    "vis": "astroviper._kernels.fast.vis._vis_fast_ext",
    "aw": "astroviper._kernels.fast.aw._aw_fast_ext",
    "weights": "astroviper._kernels.fast.weights._weights_fast_ext",
}
DEV_MODULE = "astroviper._kernels.fast.aspclean._aspclean_dev_ext"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m astroviper._kernels")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--check",
        metavar="KERNELS",
        help="validate KERNELS (a selection string, or the dict form as a JSON "
        "object) and import every implementation it selects",
    )
    group.add_argument(
        "--report",
        action="store_true",
        help="what this installation's kernels and this host offer (no device is touched)",
    )
    args = parser.parse_args(argv)
    if args.report:
        print("\n".join(report()))
        return 0
    return _check_value(args.check)


def _module_state(module, skipped):
    """'built', 'not built: <reason>', or 'built, but its import fails: <error>'."""
    name = module.rpartition(".")[2]
    try:
        found = importlib.util.find_spec(module) is not None
    except ImportError as e:  # its package fails to import
        return f"not available: {e}"
    if not found:
        return "not built" + (f": {skipped[name]}" if name in skipped else "")
    try:
        importlib.import_module(module)
    except ImportError as e:
        return f"built, but its import fails: {e}"
    return "built"


def report():
    """The lines of ``--report``."""
    from importlib import metadata

    from astroviper._kernels.gpu import _runtime

    try:
        version = metadata.version("astroviper")
    except metadata.PackageNotFoundError:
        version = "(not installed)"
    lines = [
        f"astroviper {version} on {platform.system()} {platform.machine()}, Python {platform.python_version()}"
    ]
    try:
        from astroviper._kernels import _build_info as info
    except ImportError:
        info, skipped = None, {}
        lines.append(
            "build: no manifest (_build_info is written by the CMake build of this version and later)"
        )
    else:
        skipped = dict(info.SKIPPED)
        lines.append(
            f"build: {info.PLATFORM}, {info.COMPILER}, {info.BUILD_TYPE or 'no build type'}; "
            f"fast kernels {'on' if info.FAST_KERNELS else 'off'}"
        )
    for kernel, module in FAST_MODULES.items():
        lines.append(f"  {kernel}=fast: {_module_state(module, skipped)}")
    lines.append(f"  asp=gpu host module: {_module_state(DEV_MODULE, skipped)}")
    driver = _runtime.nvidia_driver()
    problems = []
    if importlib.util.find_spec("cupy") is None:
        problems.append(
            "CuPy is not installed (pip install 'astroviper[gpu]', on Linux x86-64 or aarch64)"
        )
        lines.append("GPU: CuPy not installed")
    else:
        for name, check_ in (
            ("NVRTC and CUDA headers", _runtime.check_environment),
            ("cuFFT", _runtime.check_cufft),
        ):
            try:
                check_()
                lines.append(f"GPU: {name} found")
            except RuntimeError as e:
                problems.append(f"{name} not found")
                lines.append(f"GPU: {name} not found: {e}")
    lines.append(f"GPU: NVIDIA driver {driver if driver else 'not found on this host'}")
    if driver is None:
        problems.append("no NVIDIA driver on this host")
    if problems:
        lines.append("GPU kernels: not available here (" + "; ".join(problems) + ")")
    else:
        lines.append(
            "GPU kernels: CuPy, NVRTC, cuFFT and a driver are present; "
            "python -m astroviper._kernels --check gpu checks a selection"
        )
    return lines


def _check_value(text):
    """``--check KERNELS``: 0 and the selection on standard output, or 1 and
    the reason on standard error."""
    try:
        choice = check(kernels_argument(text))
    except (TypeError, ValueError, ImportError, OSError, RuntimeError) as e:
        print(f"kernels check failed: {e}", file=sys.stderr)
        return 1
    choices = ", ".join(f"{k}={n}" for k, n in sorted(choice.selection.items()))
    print(f"kernels={text!r}: {choices}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
