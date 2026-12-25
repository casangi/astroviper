"""
Fast gridder and degridder with the beams of the antennas and the w term, selected by
``kernels="aw=fast"``.

``aw_projection_grid`` and ``aw_projection_degrid`` take the arguments of the reference
(``gridders/aw_projection/aw_projection_grid_cpp``): one w layer, with the table of a round
beam or of Jones matrices, any selection of Mueller elements, circular or linear receptors.

Precision. It follows the dtype of ``grid``, as in the reference. The samples, their cells
and their places in the table are those of the reference, in double precision. The table, the
phases and the sums over the cells are in the precision of the grid. The largest difference
from the reference is, of the largest value of the result:

* for a complex64 grid 1e-6. Measured: 2e-7 for 1,000 samples and 7e-7 for the 303,264 samples
  of a channel of VLASS. This is true for up to some hundred samples in a cell. With more, the
  rounding of their sum is larger than that, by as much as in the reference. The docstring of its
  ``aw_projection_grid`` says how it grows, and why it does not limit the restored image;
* for a complex128 grid 1e-13. Measured: 3e-15.

The bits of the result do not depend on ``processing_function_threads`` or on the instruction
set, and are the same in every run.

What makes it fast:

* The phase is the product of a factor of the row and one of the column.
* The cells of a row that are in the support are found by an equation, and only the last one
  at each end is tested. The kernel is calculated for 8 cells at a time.
* A cell of a table of Jones matrices needs 1 kB of the table, and two neighbours are several
  nodes apart. The samples with the same nodes of w' are calculated in groups of up to 256, one
  block of cells after the other. The same block of all these samples needs nearly the same part
  of the table, which stays in the cache.

A call that the reference refuses goes to the reference, which raises its error. So does a call
whose output shares memory with an input, and one whose table has more than 2^31 numbers for one
w'. The path of such a call in the trace is ``"declined"``. Nothing is written before.

Threads and memory. The samples are placed, sorted and calculated in batches of 16,384, which
take at most 20 MB. The threads of the gridder take one strip of the grid after the other, and add
all samples to it in the same order. Those of the degridder take 256 samples at a time. Each
thread needs 1.1 MB with Jones matrices, and 10 kB with a round beam.

Speed (Ryzen 9 5900X, 4 threads, the fastest of several runs beside other programs): 70,200
samples of VLASS in four planes, with 800 cells for each sample and all 16 Mueller elements, take
0.6 s to grid and 0.4 s to degrid in complex64 (the reference: 2.7 s and 2.3 s), and 0.9 s and
0.7 s in complex128 (3.2 s and 4.5 s). With a round beam 303,264 samples take 0.6 s and 0.4 s
(2.5 s and 1.5 s). Other programs that use the memory slow the reference more: its 2.7 s became
9 s. The baseline routines take 1.3 to 2 times as long. With Jones matrices it is faster only for a
thousand samples or more: 36 samples take as long as in the reference.
"""

import functools

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it.
import astroviper._kernels.fast.aw._aw_fast_ext as _fast
from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.fast import check_isa
from astroviper._kernels.fast.aw._aw_fast_ext import ISA

__all__ = ["DECLINED", "ISA", "aw_projection_degrid", "aw_projection_grid", "bind"]

#: The path of a call that the reference ran.
DECLINED = "declined"


def aw_projection_grid(*args, **kwargs):
    """``aw_projection_grid`` of the reference, with the same arguments: adds the
    visibilities of a w layer to ``grid`` and their weights to ``normalization``."""
    _run("aw_projection_grid", "best", args, kwargs)


def aw_projection_degrid(*args, **kwargs):
    """``aw_projection_degrid`` of the reference, with the same arguments: adds the
    samples of a w layer from ``grid`` to ``visibility``."""
    _run("aw_projection_degrid", "best", args, kwargs)


def bind(entry, *, isa="best"):
    """Entry ``entry`` of this module with the routines that ``isa`` names.

    Parameters
    ----------
    entry : str
        ``"aw_projection_grid"`` or ``"aw_projection_degrid"``.
    isa : str
        ``"best"`` (the default): the routines for the best instruction set of the
        CPU, which is ``ISA``; ``"generic"``: the baseline ones. Both give the same
        bits.

    Returns
    -------
    callable
        The entry, with the reference's arguments.

    Raises
    ------
    ValueError
        For another entry or another ``isa``.
    """
    entries = {
        "aw_projection_grid": aw_projection_grid,
        "aw_projection_degrid": aw_projection_degrid,
    }
    if entry not in entries:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: {', '.join(sorted(entries))}"
        )
    if check_isa(isa) == "best":
        return entries[entry]

    @functools.wraps(entries[entry])
    def bound(*args, **kwargs):
        _run(entry, isa, args, kwargs)

    return bound


def _run(entry, isa, args, kwargs):
    """One call of the kernel, or of the reference if the kernel declines it."""
    try:
        getattr(_fast, entry)(isa, *args, **kwargs)
        return
    except (_fast.Declined, TypeError):  # TypeError: not the arguments of the reference
        pass
    report_path("aw", DECLINED)
    impl("aw", entry, "ref")(*args, **kwargs)
