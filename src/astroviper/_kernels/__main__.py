"""
``python -m astroviper._kernels --check KERNELS``: validate a ``kernels`` value.

``KERNELS`` is a selection string (``fast,hogbom=gpu``) or the dict form as a
JSON object (``{"selection": "hogbom=gpu", "gpu_memory_limit": "25%"}``).
Runs :func:`astroviper._kernels.check`: validates the value, imports the
module of every selected implementation, runs the module's own
``check_environment()`` where it has one (``hogbom=gpu``, ``dft=gpu``,
``grid=gpu`` and ``weights=gpu``: CuPy, NVRTC and the CUDA headers;
``fft=gpu``: those and cuFFT; ``asp=gpu``: those and its host module
``_aspclean_dev_ext``; ``dft_image=gpu``: those and the fast imager,
``_dft_image_fast_ext``, built in this build's small-angle mode; no device is
touched) and, when the value sets a
trace, checks that its directory can be written, so that a
typo, a missing module or an unwritable trace fails before a long run starts
(a driver may import the kernels only late, in its workers). Prints the
selection, or exits with status 1 and the reason on standard error.
"""

import argparse
import sys

from astroviper._kernels._switch import check, kernels_argument


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m astroviper._kernels")
    parser.add_argument(
        "--check",
        required=True,
        metavar="KERNELS",
        help="validate KERNELS (a selection string, or the dict form as a JSON "
        "object) and import every implementation it selects",
    )
    args = parser.parse_args(argv)
    return _check_value(args.check)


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
