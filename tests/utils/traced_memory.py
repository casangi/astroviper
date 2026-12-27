"""Memory that a call allocates, for tests that compare it with a budget."""

import gc
import tracemalloc
from collections.abc import Callable
from typing import Any


def traced_memory(function: Callable[[], Any]) -> tuple[int, int]:
    """Return the memory that a call allocates and the memory that it does not release.

    The garbage collector is off during the call, so memory in a reference cycle
    counts as not released. NumPy reports its arrays to ``tracemalloc``; memory of C++
    code is not counted.

    Parameters
    ----------
    function : Callable
        Called twice without arguments; the first call, which imports modules and fills
        caches, is not measured. Its result is dropped.

    Returns
    -------
    peak, held : int
        Bytes at the highest point of the call and after it.
    """
    function()
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    tracemalloc.start()
    try:
        function()
        held, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if gc_was_enabled:
            gc.enable()
    return peak, held
