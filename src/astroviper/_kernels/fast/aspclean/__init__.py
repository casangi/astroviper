"""
Fast Asp (Coral) model update, selected by ``kernels="asp=fast"``.

``clean`` and ``clean_cube`` are those of the reference
(``model_update.deconvolvers.aspclean``, PR #410 semantics with
``asp_min_mask_coverage``):
the same parameters, defaults, checks, exceptions and results. The residual,
the model and every value of the returned dict (the components, the
residual-shaped fits, the iteration history and every count) have the
reference's bits, at any number of threads; only the wall times in ``timing``
differ. The algorithm, its control flow and every floating-point expression
are the reference's; what changes is how the work is done:

* the 2-D transforms run pocketfft's own 1-D plans line by line, as the
  reference's calls do, but only on the rows that are not zero on input or
  are read on output, fused with the products of the spectra and with the
  passes that use the rows of the inverse transforms (peak searches, residual
  updates, noise samples), and threaded over blocks of rows and columns;
* the smoothed residuals of the search are never stored: each row is searched
  as it is made;
* elementwise passes run on all threads, and sums stay serial, in the
  reference's order, but one: after a Hogbom-mode point update, one pass on
  all threads gives the masked peak, the next scale-0 search and the sum of
  squares that the divergence test reads, with a bound on its distance to the
  serial sum; the test decides on it only where every sum within the bound
  decides alike, otherwise on the serial sum of the same residual, or the
  plane runs again from its inputs without that pass (so the bits are still
  the reference's).

A call whose PSF or model holds a value that is not finite or of magnitude
2^64 or more, or whose residual holds one of magnitude 2^64 or more or one that
is not finite where the reference searches (the mask above 0.99, or anywhere
without a mask), is declined after the checks: the reference runs it with the
same arguments, so its bits are the reference's, NaNs included, at the call's
thread count, and the kernel switch traces it with path ``"declined"``. On
such values pocketfft's SIMD lanes and its scalar path (the reference's on
some lines) can give a NaN another sign bit or payload, as can two compilations
of one sum. So is a call whose model overlaps its residual without being the
same array (the reference updates the two in one order). In a cube only the
planes that need the reference run it, each alone, with the share of the
threads that the reference's cube driver gives a plane; the other planes run
here, and the call is traced with path ``"fast"``. The reference runs the
whole cube when every plane needs it, or when some do and the PSF or the mask
overlaps the residual or the model.

The PSF and the mask are read in place at any address; a residual or model at
an address that is not a multiple of its item size (Dask may hand a worker
one) is updated through an aligned copy of its bytes, written back in place.

Floating-point environment: each task on the transforms' thread pool runs in
the calling thread's floating-point control state (on x86-64 MXCSR: rounding,
flush-to-zero, denormals-are-zero), so the bits do not depend on the thread
count in any environment. They are the reference's in the default
environment, and whenever every thread has the same one. With flush-to-zero
or denormals-are-zero set on the calling thread only (a library built with
``-ffast-math`` does that when it is loaded), they are the reference's at 1
thread; the reference's own bits at more threads can then change, as its
transforms run on its pool, in the pool's state. Directed rounding on the
calling thread only is not supported: the reference's bits change with its
thread count there.

The module is built for the baseline instruction set only (``ISA`` is
``"generic"``), which both values of the ``isa`` option of :func:`bind`
select.
"""

import functools

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it (``from <package> import <module>`` would
# raise a plain ImportError, which ``pytest.importorskip`` does not skip).
import astroviper._kernels.fast.aspclean._aspclean_fast_ext as _ext
from astroviper._kernels.fast import check_isa
from astroviper._kernels.fast.aspclean._aspclean_fast_ext import ISA, clean, clean_cube

__all__ = ["ISA", "bind", "clean", "clean_cube"]


def bind(entry, *, isa="best", _force=None):
    """Entry ``entry`` of this module with the routines that ``isa`` names.

    Parameters
    ----------
    entry : str
        ``"clean"`` or ``"clean_cube"``.
    isa : str
        ``"best"`` (the default) or ``"generic"``: both are the baseline
        routines here, the only ones the module has.
    _force : dict or None
        Tests only: the test knobs of the box pass (the pass that, after a
        Hogbom-mode point update, gives the masked peak, the next scale-0
        search and the sum of squares with a bound), keys ``radius_scale`` (a
        finite number >= 1: every box pass's bound times it, so that the
        divergence test decides on the serial sum or replays the plane),
        ``replay_at`` (an int >= 0, 0 off: the k-th divergence decision on a
        box pass's sum replays the plane from its snapshot), ``snapshot_fails``
        (a bool: no replay snapshot can be allocated, as when memory runs out,
        so the plane runs without the box pass) and ``byte_mask`` (a bool,
        True by default: the box pass reads the scale-0 mask as bytes where
        they stand for its values exactly; False: its double rows). None:
        none. The results are the reference's bits with any knobs.

    Returns
    -------
    callable
        The entry itself (the extension's, with the reference's parameters,
        docstring and exceptions) when ``_force`` is None; otherwise a function
        with the entry's arguments and results that runs it with the knobs.

    Raises
    ------
    ValueError
        For another entry, another ``isa``, or a key or value of ``_force``
        that it does not take (naming it).
    TypeError
        For a ``_force`` that is neither None nor a dict.
    """
    function = {"clean": clean, "clean_cube": clean_cube}.get(entry)
    if function is None:
        raise ValueError(f"{entry!r} is not an entry of {__name__}: clean, clean_cube")
    check_isa(isa)
    if _force is None:
        return function
    if not isinstance(_force, dict):
        raise TypeError(f"_force must be a dict or None, not {type(_force).__name__}")
    knobs = _ext._parse_force(_force)

    @functools.wraps(function)
    def forced(*args, **kwargs):
        return _ext._with_force(knobs, entry, *args, **kwargs)[0]

    return forced
