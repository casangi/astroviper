"""
The names of the kernels' floors and knobs, and their readers.

Every variable that tunes or tests an implementation follows one scheme (the
package docstring lists the variables in use):

``ASTROVIPER_KERNELS_GPU_<KERNEL>_<KNOB>``
    A setting of the ``gpu`` implementation of ``<kernel>``; its floor
    (:data:`GPU_FLOORS`) is ``..._MIN_<UNIT>``: calls below it run on the CPU,
    and 0 sends every call the GPU can take to the GPU. ``hogbom=gpu``'s floor
    keeps the name it shipped with, ``ASTROVIPER_KERNELS_GPU_MIN_PIXELS``.
``ASTROVIPER_KERNELS_TEST_<KERNEL>_<KNOB>``
    A test-only override of an implementation (a forced path or failure, a
    slower exact core): never needed outside the tests.

``ASTROVIPER_KERNELS``, ``ASTROVIPER_KERNELS_TRACE`` and
``ASTROVIPER_KERNELS_ISA`` are the switch's own. The kernels plugin
(``tests/kernels_plugin.py``) sets every floor of a selected ``gpu``
implementation to 0, unless it is set, so that a switched test session runs
the tests' small calls on the GPU.

Only the standard library is imported here.
"""

import os

PREFIX = "ASTROVIPER_KERNELS"


def gpu_name(kernel, knob):
    """``ASTROVIPER_KERNELS_GPU_<KERNEL>_<KNOB>``."""
    return f"{PREFIX}_GPU_{kernel.upper()}_{knob.upper()}"


def override_name(kernel, knob):
    """``ASTROVIPER_KERNELS_TEST_<KERNEL>_<KNOB>``, a test-only override
    (the name does not start with ``test``, which pytest would collect)."""
    return f"{PREFIX}_TEST_{kernel.upper()}_{knob.upper()}"


#: The floor of the ``gpu`` implementation of each kernel, the ones still to
#: land included (``grid``, ``dft``, ``asp``), so that their names are fixed.
GPU_FLOORS = {
    "hogbom": f"{PREFIX}_GPU_MIN_PIXELS",
    "fft": gpu_name("fft", "min_pixels"),
    "grid": gpu_name("grid", "min_updates"),
    "dft": gpu_name("dft", "min_terms"),
    "asp": gpu_name("asp", "min_pixels"),
}


def count(name, default, unit):
    """The variable ``name`` as a count ``>= 0`` (``int``), or ``default`` when
    it is unset. Any other value raises ``ValueError``:
    ``"<name>='<value>': expected a <unit> count >= 0"``, the message of the
    floors of ``hogbom=gpu`` and ``fft=gpu``."""
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise ValueError(f"{name}={value!r}: expected a {unit} count >= 0")
    return number


def floor(kernel, default, unit):
    """The floor of the ``gpu`` implementation of ``kernel``
    (:data:`GPU_FLOORS`), read by :func:`count`."""
    return count(GPU_FLOORS[kernel], default, unit)


def knob(name, default, parse, expected):
    """The variable ``name`` read by ``parse`` (``default`` when it is unset).
    ``ValueError`` naming the variable and ``expected`` (what it accepts) when
    ``parse`` raises ``ValueError`` or ``TypeError``."""
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return parse(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={value!r}: expected {expected}") from None
