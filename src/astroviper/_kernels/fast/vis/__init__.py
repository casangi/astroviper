"""
Fast visibilities of point sources, selected by ``kernels="vis=fast"``.

``calculate_visibilities`` takes the arguments of the reference
(``processing_functions/visibility_prediction/visibility_kernel_cpp``) and adds to
``visibility`` the same direct sum over the sources: a beam, a pointing and angles
of their own for each antenna, any selection of Mueller elements, and the effects of a
measurement (the velocity of the array, the mean over a channel or the smoothing of
channels, and the mean over an integration).

Precision. It follows the dtype of ``visibility``:

* complex128: the result differs from the reference's by at most 1e-12 of the sum
  of the absolute fluxes of the sources;
* complex64, which the reference refuses: out to 10 degrees from the phase centre the
  visibilities of a source of 1 Jy have an error of at most 1e-6 Jy, and of 2e-7 Jy
  rms over the times and baselines (measured: 3e-7 and 6e-8, with the means over a
  channel and an integration 5e-7 and 6e-8, for smoothed channels 8e-7 and 1.1e-7).
  The errors of many sources add up like independent ones, so they grow like the
  square root of the number of sources: only the sums over blocks of 128 sources are
  in single precision, everything before and after them in double. At most they are
  1e-6 of the sum of the absolute fluxes, as for one source (measured: 4.0e-7, for
  equal sources at one place, whose errors are the same).

The bits of a visibility do not depend on ``processing_function_threads``, on the
instruction set or on the other times and channels of the call.

``direction_offset`` can also be the phase centres, ``[n_time | 1, 2]`` in rad, and with an
``array_velocity`` it must be. Then the offsets of the sources are calculated for one time
and 128 sources after the other, and there is no array of times x sources, which for a
mosaic takes longer to make than the sum. Without a velocity they agree with
``direction_offset()`` of ``coordinate_transforms`` to 4e-16.

What makes it fast:

* The Jones matrices and the phases are calculated for antennas, not for baselines.
  What remains for a baseline are products and sums, for 8 sources at a time.
  Antennas with the same beam model, pointing, elevation and angles share their
  matrices. The phase of an antenna needs uvw that are differences between antennas:
  this is tested at each time and channel, to 1e-7 wavelengths (an error of a phase
  of at most 1.6e-7 rad out to 10 degrees from the phase centre, and of 1.7e-6 rad
  anywhere). Where it does not hold, and always for complex128, each baseline has its
  own phases, which takes 1.6 times as long.
* The means over a channel, a smoothed one too, and over an integration need the beams at up
  to five places of the mean antennas only. What the changes of two of them give together is
  the same for all baselines between their antennas, and is calculated once. The phases of the
  antennas have what moves the fringe, and each baseline has what makes it weaker. Where a
  phase turns by more than ``kMostTurns`` in a channel and an integration, each baseline has
  its own phases.
* A thread takes up to 8 channels of a time together, which share the directions, the
  angles and most of the phases.
* The functions J_(n+1)(k) / k of the aperture models come from one table over k,
  for all models, frequencies and elevations (0.7 MB, made in 2 ms at the first
  call). Its error is below 1e-15. For k >= 256, a radial order above 15 and the
  symmetric models the code of the reference (``beam_model_cpp``) is called.

A call that the reference would refuse (a wrong dtype, layout or shape, an index out
of range) goes to the reference, which raises its error; so does a ``visibility`` that
shares memory with an input. In place of a complex64 ``visibility`` the reference gets
zeros of complex128, and its result is added. The path of such a call in the trace is
``"declined"``. Nothing is written before.

Threads. They share the times and channels, or, if a call has more than 512 sources
for each of these, the blocks of sources. For an aperture model of 66 terms each thread
needs 16 kB for each antenna and 90 bytes for each baseline, for each further channel that
it takes together 4 kB and 64 bytes, and for the means 2 kB and 512 bytes. Four mean
antennas take 0.2 MB more.

Speed (12 cores, 8 threads): 10,000 sources with an aperture model of 66 terms, 351
baselines, 864 times and four correlations with all 16 Mueller elements take 2.2 s in
complex64 with AVX2. The baseline routines take 2.2 times as long, complex128 1.7
times, and the reference 13 times. All effects of a measurement take 1.4 times as long if
each antenna has its own pointing, and 1.9 times if the antennas share their matrices.

``_vis_fast_ext`` also has ``radial_table`` and ``antenna_uvw``, for the tests and
for ``vis=gpu``.
"""

import functools

import numpy as np

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it.
import astroviper._kernels.fast.vis._vis_fast_ext as _fast
from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.fast import check_isa
from astroviper._kernels.fast.vis._vis_fast_ext import DECLINED, ISA

__all__ = ["DECLINED", "ISA", "bind", "calculate_visibilities"]


def calculate_visibilities(visibility, *args, **kwargs):
    """``calculate_visibilities`` of the reference, with the same arguments: adds
    the visibilities of the sources to ``visibility``, which may be complex64."""
    _run("best", visibility, args, kwargs)


def bind(entry, *, isa="best"):
    """Entry ``entry`` of this module with the routines that ``isa`` names.

    Parameters
    ----------
    entry : str
        ``"calculate_visibilities"``.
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
    if entry != "calculate_visibilities":
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: calculate_visibilities"
        )
    if check_isa(isa) == "best":
        return calculate_visibilities

    @functools.wraps(calculate_visibilities)
    def bound(visibility, *args, **kwargs):
        _run(isa, visibility, args, kwargs)

    return bound


def _run(isa, visibility, args, kwargs):
    """One call of the kernel, or of the reference if the kernel declines it."""
    try:
        path = _fast.calculate_visibilities(isa, visibility, *args, **kwargs)
    except TypeError:  # not the arguments of the reference
        path = DECLINED
    if path != DECLINED:
        return
    report_path("vis", DECLINED)
    args, kwargs = _with_offsets(args, kwargs)
    reference = impl("vis", "calculate_visibilities", "ref")
    if getattr(visibility, "dtype", None) != np.complex64:
        reference(visibility, *args, **kwargs)
        return
    # The reference does not take complex64, but shall judge the other arguments.
    total = np.zeros(visibility.shape, np.complex128)
    reference(total, *args, **kwargs)
    visibility += total


def _with_offsets(args, kwargs):
    """The arguments after ``visibility`` for the reference: without an ``array_velocity``
    it takes the offsets of the sources, not the phase centres."""
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        direction_offset,
    )

    names = ("direction_offset", "point_source_ra_dec")
    place = 6  # of the first one of the two
    of_call = dict(zip(names, args[place:], strict=False)) | kwargs
    phase_center = of_call.get("direction_offset")
    if np.shape(phase_center)[1:] != (2,) or kwargs.get("array_velocity") is not None:
        return args, kwargs
    offset = direction_offset(phase_center[:, None], of_call["point_source_ra_dec"])
    if "direction_offset" in kwargs:
        return args, kwargs | {"direction_offset": offset}
    return (*args[:place], offset, *args[place + 1 :]), kwargs
