"""
Run-time selection between the reference kernels and alternative ones.

The reference C++ extensions stay the default and are never modified. A
``kernels`` value selects other implementations of the compute kernels:
:func:`resolve` gives the function that runs an entry as the value selects,
:func:`check` validates a value and imports what it selects, before a long
run, and :func:`impl` is the direct API of tests and benchmarks.

Kernels, their entries and their implementations (registered so far):

=============  ================================  ===============
kernel         entries                           implementations
=============  ================================  ===============
``dft``        ``dft_predict``                   ``ref``, ``fast``, ``gpu``
``hogbom``     ``clean_cube``,                   ``ref``, ``fast``, ``gpu``
               ``clean_cube_many_threads``
``asp``        ``clean``, ``clean_cube``         ``ref``, ``fast``, ``gpu``
``fft``        ``ifft_uv_to_lm``,                ``ref``, ``gpu``
               ``fft_lm_to_uv``,
               ``subtract_convolution``,
               ``subtract_weighted_convolutions``
``grid``       ``anti_alias_grid``,              ``ref``, ``fast``, ``gpu``, ``ref1``
               ``anti_alias_grid_uv_sampling``,
               ``anti_alias_degrid``
``weights``    ``grid_imaging_weights``,         ``ref``, ``fast``, ``gpu``
               ``degrid_imaging_weights``
``dft_image``  ``dft_image``,                    ``ref``, ``fast``, ``gpu``
               ``dft_image_uv_sampling``
``vis``        ``calculate_visibilities``        ``ref``, ``fast``, ``gpu``
``aw``         ``aw_projection_grid``,           ``ref``, ``fast``
               ``aw_projection_degrid``
``aw_image``   ``aw_projection_image``,          ``ref``, ``gpu``
               ``aw_projection_predict``
``w_image``    ``w_projection_image``,           ``ref``, ``gpu``
               ``w_projection_predict``
=============  ================================  ===============

``fast`` and ``gpu`` give the reference's results bit for bit, except
``dft=fast``, ``dft=gpu`` (which writes ``dft=fast``'s bytes), ``fft=gpu``,
``dft_image=fast``, ``dft_image=gpu`` (which writes the bytes of
``dft_image=fast``'s engine IR), ``vis=fast``, ``vis=gpu``, ``aw=fast``,
``aw_image=gpu`` and ``w_image=gpu``, which agree with it to rounding, and
``grid=fast`` and ``grid=gpu``, which give, on the calls they take,
``grid=ref1``'s grids and normalizations bit for bit (the reference
gridder at one thread; the reference's grids at more than one thread change
from run to run), and the reference's degridded visibilities. A call they decline
runs the reference as given, on ``processing_function_threads`` threads
(``_kernels.fast.grid`` lists the rules). ``grid=fast`` reads ``vis_data`` and
``weight`` in single or double precision with any strides, as the reference
does; ``grid=gpu`` declines a float32 ``weight`` (natural weighting of data
converted from an MSv2) and cube imaging's strided per-channel ``vis_data``.
``dft=fast`` gives the reference's bits on the planes that its path B
computes with engine R; its path S and its engine O, which path B's engine
rule takes for dense mirror-symmetric planes, agree to rounding.
``weights=fast`` and ``weights=gpu`` give the reference's bits at any
``processing_function_threads`` (the reference ignores it). The ``fft``
entries are the uv <-> lm transforms of
``processing_functions/imaging/normalization/fourier_transform.py``: their
callers in ``normalization/normalize_image.py`` (the image, PSF and model
transforms) and in ``feather.py`` call them by these names. With
``subtract_convolution``, from the same module, ``model_update/subtract_response.py``
subtracts the response to many components from a residual image. For Taylor terms,
``subtract_weighted_convolutions`` sums the responses in Fourier space. The ``grid``
entries are those of the gridder shim,
``gridders/anti_alias/anti_alias_grid_cpp``, the ``weights`` entries those
of the imaging-weight shim,
``imaging_setup/imaging_weighting/grid_imaging_weights_cpp``, and the
``dft_image`` entries (the DFT imaging) those of the DFT shim,
``gridders/direct_fourier_transform/direct_fourier_transform_cpp``, beside
``dft_predict``.
``dft_image=fast`` (``_kernels.fast.dft_image``) gives the reference's
normalizations bit for bit. Where the image grid folds (its l and m
values pair into mirror classes, as on xradio's centred grids) and a
call has at least ``XA_MIN_SAMPLES`` kept samples per plane with a
kept sample, it runs engine XA, whose images agree with the
reference's to rounding (within a stated bound; not its bits). Other
calls run engine IR, whose images are the reference's bit for bit on
every call without a kept sample with w != 0; on its small-angle
tiles it evaluates the w term with the function that the reference's
Taylor polynomial truncates (small-angle mode ``"P"``), which agrees
to rounding. A call that the reference would not run as given, or
that it cannot take, runs the reference.
The ``vis`` entry (the visibilities of point sources with the beam and the
pointing of each antenna) is that of
``processing_functions/visibility_prediction/visibility_kernel_cpp``. ``vis=fast``
(``_kernels.fast.vis``) takes a ``visibility`` of complex128, where it agrees
with the reference to 1e-12 of the sum of the absolute fluxes, and one of
complex64, which the reference refuses, with an error below 1e-6 Jy for a
source of 1 Jy out to 10 degrees from the phase centre. ``vis=gpu``
(``_kernels.gpu.vis``) has the same bound for complex64, as long as the phase of the
source turns by at most 4 over a channel and over an integration, and hands complex128,
in which the simulator and the weight matrix calculate, over to ``vis=fast``.
Both also take the phase centres as ``direction_offset`` and calculate the offsets
of the sources from them, so that a mosaic needs no array of times x sources.
The ``aw`` entries (one w layer of the gridder with the beams of the antennas, and
its adjoint) are those of ``gridders/aw_projection/aw_projection_grid_cpp``.
``aw=fast`` (``_kernels.fast.aw``) agrees with the reference to 1e-6 of the largest
value for a complex64 grid, and to 1e-13 for a complex128 one.
The ``aw_image`` and ``w_image`` entries are the functions of the gridders
``aw_projection`` (and ``a_projection``) and ``w_projection`` for the images and the
visibilities of some Measurement Sets, with all their w layers, FFTs and factors of
the pixels: ``gridders/aw_projection/aw_projection_image.py`` and
``gridders/w_projection/gridder_w_projection.py``. Their reference is Python code
that calls ``aw`` or ``grid`` and ``fft``. ``aw_image=gpu`` (``_kernels.gpu.aw_image``)
agrees with it to 5e-6 of the largest pixel, rms 1e-6, for images in single precision,
and to 1e-12 for those in double precision; ``w_image=gpu`` (``_kernels.gpu.w_image``)
to 1e-9 before the rounding of the image.

``grid=ref1`` (``_kernels.fast.grid_ref1``) runs the reference gridder with
``processing_function_threads=1`` wherever the binding takes the count it is
given (a count it refuses still raises the reference's error): its grids and
normalizations do not change with the thread count nor from run to run, as
the reference's do at more than one thread, and it runs at the speed of one
thread.

The ``kernels`` value
---------------------
``None`` selects the reference kernels and is never parsed. A **string** is
a selection::

    selection := token { "," token }
    token     := <impl>              (allowed only as the first token)
               | <kernel>=<impl>
    <impl>    := ref | fast | gpu | ref1
    <kernel>  := dft | hogbom | asp | fft | grid | weights | dft_image | vis | aw
               | aw_image | w_image

A leading bare ``<impl>`` selects it for every kernel that has it (so
``"fast"`` selects ``dft=fast``, ``hogbom=fast``, ``asp=fast``, ``grid=fast``,
``weights=fast``, ``dft_image=fast``, ``vis=fast`` and ``aw=fast``, ``"gpu"`` selects ``dft=gpu``,
``hogbom=gpu``, ``asp=gpu``, ``fft=gpu``, ``grid=gpu``, ``weights=gpu``,
``dft_image=gpu``, ``vis=gpu``, ``aw_image=gpu`` and ``w_image=gpu``, and ``"ref1"``
selects ``grid=ref1``); each
``<kernel>=<impl>`` then sets one kernel; kernels that no token names stay
``ref``. The grammar is strict: lowercase, no spaces, no kernel named twice,
and ``""`` is refused. A bare token covers the kernels registered when it is
read, so the meaning of ``"fast"`` grows as kernels gain a ``fast``
implementation; a selection that must stay the same names each of its kernels
(``"dft=fast,hogbom=gpu,asp=fast,fft=gpu"``). ``"ref"`` routes through the
switch to the reference entries themselves (traced only when a trace is
set). Examples: ``"fast"``, ``"fast,hogbom=gpu"``,
``"fast,hogbom=gpu,fft=gpu"``, ``"dft=fast"``.

A **dict** holds the selection and the options; a missing key takes its
default, any other key is refused, and the dict is never modified:

``"selection"`` (str, default ``"ref"``)
    The selection string above.
``"gpu_min_size"`` (dict ``{kernel: int >= 0}``, default ``{}``)
    For a kernel with a ``gpu`` implementation, the size below which a call
    of it runs on the CPU, in the kernel's unit (``GPU_MIN_SIZE_UNITS`` of
    ``_switch``): ``hogbom``, the pixels that the largest plane with a budget
    searches (default 2,359,296 = 1536**2); ``fft``, the pixels of a plane
    (default 16,384 = 128**2); ``asp``, the pixels of a plane (default 16,384 =
    128**2); ``grid``, the stencil updates of a call (its visibilities,
    n_time x n_baseline x n_chan x n_pol, polarizations counted, x
    support**2; default 156,000,000); ``dft``, the terms of a call (its
    samples x the image's pixels, n_l n_m; default 1,000,000,000 = 10**9);
    ``weights``, the samples of a call (n_time x n_baseline x n_vis_chan;
    default 6,000,000); ``dft_image``, the terms of a call (its kept samples x
    the image's pixels, n_l n_m, polarizations not counted; default
    20,000,000); ``vis``, the sources x the visibilities of a call (n_time x
    n_baseline x n_chan, polarizations not counted; default 2,000,000);
    ``aw_image`` and ``w_image``, the cells of the uv grids of all images and w
    layers, plus the cells of all samples in them (default 4,194,304 = 2**22). ``0``
    sends every call the GPU can take to the GPU. An entry for a kernel not
    selected as ``gpu`` has no effect.
``"gpu_memory_limit"`` (int, str or None, default None)
    The most device memory a ``gpu`` call may use, counting what CuPy's memory
    pool of the process already holds: a byte count ``> 0`` or ``"<p>%"``
    (``0 < p <= 100``) of the device's memory (at least one byte). A call
    whose device memory does not fit in it or in the free device memory,
    once what the GPU kernels keep between their calls (such as the cuFFT
    plans of ``fft=gpu``) is dropped, runs on the CPU, decided before it
    writes anything: ``fft`` with the reference, counting
    the work area of the call's cuFFT plan; ``hogbom`` with ``hogbom=fast``;
    ``asp`` with ``asp=fast``, its slots first cut to those that fit
    (``"no_slot"`` when none does); ``grid`` on its CPU path (``grid=fast``,
    or ``grid=ref1`` and, for the degrid, the reference when it is not built);
    ``dft`` with ``dft=fast`` (the reference for the calls that it declines);
    ``weights`` with ``weights=fast`` (the reference when it is not built);
    ``dft_image`` with ``dft_image=fast``'s engine IR (the reference for the
    calls that it declines); ``vis`` with ``vis=fast``; ``aw_image`` and
    ``w_image`` with the reference, and with the ``aw``, ``grid`` and ``fft``
    that the value selects.
    CuPy's own pool limit, when set, applies as well; the pool's limit itself
    is never changed, so other CuPy code of the process is not limited by
    this option. None: no limit beyond CuPy's.
``"trace"`` (str or None, default None)
    A directory: each call appends one JSON line to
    ``<trace>/kernels-<host>-<pid>.jsonl`` (see below). The directory is made
    by :func:`check` (and so by ``config_check``) or at the first write.

Invalid values raise ``TypeError`` (a wrong type) or ``ValueError`` (a wrong
value) whose message names ``kernels``, the token or the key, and the valid
choices. A selected implementation whose module is not built raises
``ImportError`` from :func:`resolve` and :func:`check`.
``python -m astroviper._kernels --check KERNELS`` (the string, or the dict as
a JSON object) runs :func:`check`.

With ``hogbom=fast`` a call may put several threads on one plane, where the
reference ``clean_cube`` runs one per plane, and it never starts more threads
than the CPUs it may run on. ``asp=fast`` (see ``_kernels.fast.aspclean``)
runs a call's transforms, its elementwise passes and, in its Hogbom runs, the
masked peak, the next scale-0 search and the sum of squares of the divergence
test on at most the call's ``processing_function_threads`` threads, with the
reference's bits at any thread count. ``hogbom=gpu`` (CuPy, see
``_kernels.gpu.hogbom``) runs the calls below its ``gpu_min_size`` or that do
not fit in device memory with ``hogbom=fast`` (the reference when that is not
built), and a call that fails on the GPU may have cleaned its first planes.
``fft=gpu`` (CuPy's cuFFT, see ``_kernels.gpu.fft``) runs on the CPU, with the
reference, the calls below its ``gpu_min_size`` or that do not fit in device
memory. It keeps the cuFFT plans of its last plane shapes on the device, which
a GPU call (of another kernel) that would not fit otherwise drops first.
``asp=gpu`` (see ``_kernels.gpu.aspclean``) runs the Hogbom runs of the fast
Asp model update and, by its placement table, FFT passes of the model update
on the GPU, bit for bit the reference: the calls whose planes have fewer
pixels than its ``gpu_min_size``, that no device slot fits, and the others it
routes (the iteration history, a busy device, a floating-point state other
than the default, ...) run with ``asp=fast``. Its host module,
``_aspclean_dev_ext``, is built with the fast kernels on Linux (x86-64 and
AArch64; macOS has no CUDA). On a host other than x86-64, ``hogbom=gpu`` runs
the calls whose inputs are not all finite on ``hogbom=fast`` (routed
``"fp_environment"``: the device makes x86's NaN results).
``grid=gpu`` (see ``_kernels.gpu.grid``) runs on its CPU path the calls that
it routes there (``_kernels.gpu.grid`` lists the reasons: below the floor, a
``pol_map`` other than ``arange`` of 1, 2 or 4, a support above 32, too many
channels for a chunk, does not fit, the transfer rule, a NaN, the device busy)
and the calls that it declines (those the reference would not run as given).
``weights=gpu`` (see ``_kernels.gpu.weights``) runs on its CPU path,
``weights=fast``, the calls that it routes there (below the floor, a
floating-point state other than the default, too many channels for a chunk,
does not fit, the device busy) and runs the reference on the calls that it
declines (those the reference would not run as given or to its end); without
``weights=fast`` built it runs every call on the reference. ``weights=gpu``
runs on the GPU on x86-64 hosts only (the device makes x86's NaN results); on
other hosts its calls run on ``weights=fast`` (routed ``"fp_environment"``).
``dft=gpu`` (see ``_kernels.gpu.dft``) runs on the GPU the calls that
``dft=fast`` runs on its path S (``gpu_s``: path S's operations, its bytes)
and on its path B with every model plane on engine R (the reference's
arithmetic), and writes ``dft=fast``'s bytes on every call: the others (a
plane on another engine, the calls the reference must run) and the calls
below its ``gpu_min_size``, with too few samples per model plane for their
threads or, on FP64-limited GPUs (the RTX 3090's class), predicted faster on
the CPU by its cost model (the GPU takes a call only when predicted at least
10 % faster) (path S: too few multiply-adds for its threads, at most the
physical cores), that do not fit or that find the device busy run with
``dft=fast``. Without ``dft=fast`` built (its module, ``_dft_fast_ext``) it
writes the reference's bytes on every call: the calls that the GPU takes run
on the GPU (w = 0 ones too), the others on the reference (logged once).
A call on the GPU may give its last rows to a CPU thread meanwhile
(``dft=fast``'s path B or S, the same bytes). It keeps two pinned host
buffers between calls (at most 92 MB), which a GPU call that would not fit
otherwise frees.
``dft_image=gpu`` (see ``_kernels.gpu.dft_image``) needs ``dft_image=fast``
(its module, ``_dft_image_fast_ext``) and writes the bytes of its engine IR
on every call: the calls below its ``gpu_min_size``, that the GPU would not
run faster, that do not fit or that find the device busy run with that
engine IR on the CPU, and the calls that the fast imager declines (those the
reference must run) with the reference. A call on the GPU may give its last
rows to a CPU thread meanwhile (engine IR, the same bytes).
``vis=gpu`` (see ``_kernels.gpu.vis``) needs ``vis=fast`` (its module,
``_vis_fast_ext``), which runs the calls in complex128, those below its
``gpu_min_size``, those with a beam model that the GPU does not take and those
that do not fit. It keeps a table of Bessel functions on the device (0.3 MB),
which a GPU call that would not fit otherwise drops.
``aw_image=gpu`` and ``w_image=gpu`` (see ``_kernels.gpu.aw_image`` and
``_kernels.gpu.w_image``) keep nothing on the device between calls. A call has one
image, one plane with the uv grid of a w layer and the work area of its FFT there.
The reference runs the calls below their ``gpu_min_size`` and those that do not fit.
It is Python code around ``aw``, ``grid`` and ``fft``, so select a fast one for it,
as in ``"fast,aw_image=gpu"``.

The trace
---------
Each traced call appends one JSON line: kernel, entry, impl, path (the path
the implementation reported for the call, such as ``"S"`` or ``"declined"``
for ``dft=fast``, else the impl), error (the exception type name, or null),
t_start and t_end (epoch seconds, ``t_end = t_start + wall_s``), wall_s,
rusage_cpu_s with ``cpu_scope="process"`` (the process-wide CPU time of the
call), first_call, host, pid, thread, and the shapes and dtypes of the array
arguments. A line that cannot be written is logged once and dropped; it never
changes the call's result.

The fast modules choose their instruction set per call: ``impl(kernel,
entry, "fast", isa="generic")`` (``bind(entry, isa="generic")`` of
``astroviper._kernels.fast.<kernel>``) gives the entry with the baseline
routines instead of the best ones the CPU supports (they give the same bits);
any other value than ``"best"`` and ``"generic"`` raises ``ValueError``.

Where the value goes
--------------------
``kernels`` is a documented parameter of the drivers, node tasks and
processing functions that lead to a kernel call, and nothing else selects a
kernel (no environment variable is read). The drivers copy it into their
nodes' parameters, so the selection travels with each call's arguments: Dask
and MPI workers receive it with their tasks, and each call decides on its own
(a worker that ran a selected call carries nothing into a default call). The
call sites resolve their entry only when ``kernels`` is not None: with the
default they call the reference entries directly and nothing from this
package is imported.

Whole test suites run under a selection with the test plugin,
``pytest -p tests.kernels_plugin --kernels=<kernel>=<impl>,...``: it rebinds
the reference entries to wrappers of :func:`resolve` in the test process and
in Dask workers, or, with ``--kernels-path=parameter``, sets the drivers'
default of ``kernels`` instead (see ``tests/kernels_plugin.py``).
"""

from astroviper._kernels._switch import (
    check,
    impl,
    parse_kernels,
    report_path,
    resolve,
)

__all__ = [
    "check",
    "impl",
    "parse_kernels",
    "report_path",
    "resolve",
]
