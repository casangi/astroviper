"""
``python -m astroviper._kernels --check KERNELS``: validate a ``kernels`` value.

``KERNELS`` is a selection string (``fast,hogbom=gpu``) or the dict form as a
JSON object (``{"selection": "hogbom=gpu", "gpu_memory_limit": "25%"}``).
Runs :func:`astroviper._kernels.check`: validates the value, imports the
module of every selected implementation, runs the module's own
``check_environment()`` where it has one (``hogbom=gpu``: CuPy, NVRTC and the
CUDA headers; ``fft=gpu``: those and cuFFT; no device is touched) and, when
the value sets a trace, checks that its directory can be written, so that a
typo, a missing module or an unwritable trace fails before a long run starts
(a driver may import the kernels only late, in its workers). Prints the
selection, or exits with status 1 and the reason on standard error.

``python -m astroviper._kernels --check`` (no value) checks the environment
switch instead, until it is removed: it parses ``ASTROVIPER_KERNELS``, imports
and checks every implementation it selects and, when
``ASTROVIPER_KERNELS_TRACE`` is set, checks that its directory can be written.
Warns when the trace is set without a selection: the shims are then not hooked
and write no trace.
"""

import argparse
import os
import sys

from astroviper._kernels._switch import (
    _ENTRIES,
    _REGISTRY,
    ENV,
    TRACE_ENV,
    _check_trace_dir,
    check,
    impl,
    kernels_argument,
    selected,
)

#: The value of ``--check`` without an argument: the environment switch.
_ENVIRONMENT = object()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m astroviper._kernels")
    parser.add_argument(
        "--check",
        nargs="?",
        const=_ENVIRONMENT,
        required=True,
        metavar="KERNELS",
        help="validate KERNELS (a selection string, or the dict form as a JSON "
        "object) and import every implementation it selects; without KERNELS, "
        f"validate {ENV} instead",
    )
    args = parser.parse_args(argv)
    if args.check is not _ENVIRONMENT:
        return _check_value(args.check)

    value = os.environ.get(ENV, "")
    trace_dir = os.environ.get(TRACE_ENV)
    try:
        selection = selected()
        for kernel, name in selection.items():
            for entry in _ENTRIES[kernel]:
                impl(kernel, entry, name)
            module = sys.modules[_REGISTRY[kernel][name]]
            getattr(module, "check_environment", lambda: None)()
        if trace_dir:
            _check_trace_dir(trace_dir)
    except (ValueError, ImportError, OSError, RuntimeError) as e:
        print(f"{ENV} check failed: {e}", file=sys.stderr)
        return 1
    if trace_dir and not value:
        print(
            f"warning: {TRACE_ENV} is set but {ENV} is not: the shims are not "
            "hooked and no call is traced",
            file=sys.stderr,
        )
    choices = ", ".join(f"{kernel}={name}" for kernel, name in selection.items())
    state = "hooked" if value else "unset: shims not hooked"
    print(f"{ENV}={value!r} ({state}): {choices}")
    return 0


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
