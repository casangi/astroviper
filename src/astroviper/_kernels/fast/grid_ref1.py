"""
The reference gridder at one thread, selected by ``kernels="grid=ref1"``.

``anti_alias_grid``, ``anti_alias_grid_uv_sampling`` and ``anti_alias_degrid``
call the reference binding (``gridders/anti_alias/anti_alias_grid_cpp``) with the
arguments they are given, except ``processing_function_threads``, which is 1:
given at its position (15, 14 and 13) or by keyword, or added when it is
absent. One thread adds the samples to each grid word in their order, so the
grid and the normalization do not depend on the thread count the caller asked
for, nor on the run; the reference with more threads adds them in whatever
order its threads take, and its grids change from run to run. This is the
oracle of ``grid=fast`` and ``grid=gpu``, and the arm that makes a session's
gridding reproducible with the reference's own code, at the speed of one
thread. It is pure Python and does not need the fast build.

A call is changed only where the reference takes its thread count: a value
that is not a ``float`` and is an integer (``operator.index``) or else
converts by ``int()`` (pybind11's fallback, as for a NumPy ``float32`` or
``bool``), within the range of a C ``int``. Any other call goes to the
reference as given, so it raises the reference's own exception: the count
given both by position and by keyword, too many positional arguments, a
count that the binding refuses (a ``float``, a string, ``None``, a NaN, a
value outside ``int``). When the binding refuses the changed call's
arguments, the call is made as given to raise the reference's message, which
names the arguments it was given; the binding refuses arguments before it
runs anything.

The trace path of every call is ``"ref1"``, the implementation's name.
"""

import operator

from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as _reference,
)

__all__ = ["anti_alias_degrid", "anti_alias_grid", "anti_alias_grid_uv_sampling"]

#: The reference's thread-count argument.
THREADS = "processing_function_threads"
#: The binding's message when no signature matches the arguments (pybind11).
_REFUSED = "incompatible function arguments"
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1


def _taken(value):
    """Whether the reference binding takes ``value`` as its ``int`` thread
    count, as pybind11's caster does: not a ``float`` (refused), an integer
    (``__index__``), or else what ``int()`` makes of a number (``__int__``),
    within the range of ``int``."""
    if isinstance(value, float):
        return False
    try:
        number = operator.index(value)
    except Exception:
        if not hasattr(type(value), "__int__"):
            return False
        try:
            number = int(value)
        except Exception:
            return False
    return _INT_MIN <= number <= _INT_MAX


def _one_thread(function, position, args, kwargs):
    """Call ``function`` with its thread count (positional index ``position``)
    set to 1, as the module docstring describes."""
    call_args, call_kwargs = list(args), dict(kwargs)
    if len(args) == position + 1 and THREADS not in kwargs:
        changed = _taken(args[position])
        if changed:
            call_args[position] = 1
    elif len(args) <= position and THREADS in kwargs:
        changed = _taken(kwargs[THREADS])
        if changed:
            call_kwargs[THREADS] = 1
    else:
        changed = len(args) <= position
        if changed:
            call_kwargs[THREADS] = 1
    try:
        return function(*call_args, **call_kwargs)
    except TypeError as error:
        if changed and _REFUSED in str(error):
            function(*args, **kwargs)
        raise


def anti_alias_grid(*args, **kwargs):
    """``anti_alias_grid`` of the reference at one thread (see the module)."""
    return _one_thread(_reference.anti_alias_grid, 15, args, kwargs)


def anti_alias_grid_uv_sampling(*args, **kwargs):
    """``anti_alias_grid_uv_sampling`` of the reference at one thread."""
    return _one_thread(_reference.anti_alias_grid_uv_sampling, 14, args, kwargs)


def anti_alias_degrid(*args, **kwargs):
    """``anti_alias_degrid`` of the reference at one thread."""
    return _one_thread(_reference.anti_alias_degrid, 13, args, kwargs)
