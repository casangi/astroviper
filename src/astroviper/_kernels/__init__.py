"""
Run-time selection between the reference kernels and alternative ones.

The reference C++ extensions stay the default and are never modified. A
``kernels`` value selects other implementations of the compute kernels:
:func:`resolve` gives the function that runs an entry as the value selects,
:func:`check` validates a value and imports what it selects, before a long
run, and :func:`impl` is the direct API of tests and benchmarks.

Kernels, their entries and their implementations (registered so far):

==========  ================================  ===============
kernel      entries                           implementations
==========  ================================  ===============
``dft``     ``dft_predict``                   ``ref``, ``fast``
``hogbom``  ``clean_cube``,                   ``ref``, ``fast``, ``gpu``
            ``clean_cube_many_threads``
``asp``     ``clean``, ``clean_cube``         ``ref``, ``fast``
``fft``     ``ifft_uv_to_lm``,                ``ref``, ``gpu``
            ``fft_lm_to_uv``
==========  ================================  ===============

``fast`` and ``gpu`` give the reference's results bit for bit, except
``dft=fast`` and ``fft=gpu``, which agree with it to rounding. The ``fft``
entries are the uv <-> lm transforms of
``processing_functions/imaging/fft_normalize_anti_alias_gridder.py``: its
callers there (the image, PSF and model transforms) and in ``feather.py``
call them by these names.

The ``kernels`` value
---------------------
``None`` selects the reference kernels and is never parsed. A **string** is
a selection::

    selection := token { "," token }
    token     := <impl>              (allowed only as the first token)
               | <kernel>=<impl>
    <impl>    := ref | fast | gpu | ref1
    <kernel>  := dft | hogbom | asp | fft

A leading bare ``<impl>`` selects it for every kernel that has it (so
``"gpu"`` selects ``hogbom=gpu`` and ``fft=gpu``); each ``<kernel>=<impl>``
then sets one kernel; kernels that no token names stay ``ref``. The grammar is
strict: lowercase, no spaces, no kernel named twice, and ``""`` is refused. A
bare token covers the kernels registered when it is read, so the meaning of
``"fast"`` grows as kernels gain a ``fast`` implementation. ``"ref"`` routes
through the switch to the reference entries themselves (traced only when a
trace is set). Examples: ``"fast"``, ``"fast,hogbom=gpu"``,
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
    (default 16,384 = 128**2). ``0`` sends every call the GPU can take to the
    GPU. An entry for a kernel not selected as ``gpu`` has no effect.
``"gpu_memory_limit"`` (int, str or None, default None)
    The most device memory a ``gpu`` call may use, counting what CuPy's memory
    pool of the process already holds: a byte count ``> 0`` or ``"<p>%"``
    (``0 < p <= 100``) of the device's memory. A call whose estimate does not
    fit, once the cuFFT plans that ``fft=gpu`` keeps are dropped, runs on the
    CPU (``fft``) or raises ``RuntimeError`` having written nothing
    (``hogbom``). CuPy's own pool limit, when set, applies as well; the
    pool's limit itself is never changed, so other CuPy code of the process
    is not limited by this option. None: no limit beyond CuPy's.
``"trace"`` (str or None, default None)
    A directory: each call appends one JSON line to
    ``<trace>/kernels-<host>-<pid>.jsonl`` (see below). The directory is made
    at the first write.

Invalid values raise ``TypeError`` (a wrong type) or ``ValueError`` (a wrong
value) whose message names ``kernels``, the token or the key, and the valid
choices. A selected implementation whose module is not built raises
``ImportError`` from :func:`resolve` and :func:`check`.
``python -m astroviper._kernels --check KERNELS`` (the string, or the dict as
a JSON object) runs :func:`check`.

With ``hogbom=fast`` a call may put several threads on one plane, where the
reference ``clean_cube`` runs one per plane, and it never starts more threads
than the CPUs it may run on. ``hogbom=gpu`` (CuPy, see ``_kernels.gpu.hogbom``)
runs the calls below its ``gpu_min_size`` with ``hogbom=fast`` (the reference
when that is not built), and a call that fails on the GPU may have cleaned its
first planes. ``fft=gpu`` (CuPy's cuFFT, see ``_kernels.gpu.fft``) runs on
the CPU, with the reference, the calls below its ``gpu_min_size`` or that do
not fit in device memory. It keeps the cuFFT plans of its last plane shapes on
the device, which a GPU call (of either kernel) that would not fit otherwise
drops first.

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

The environment switch (until it is removed)
--------------------------------------------
When ``ASTROVIPER_KERNELS`` is set (and non-empty) at the import of a hooked
extension shim, the shim's hooked entries are replaced by wrappers
(:func:`dispatch`) that run, at each call, the implementation the variable
selects at that moment, in the lenient grammar of ``_switch.parse``
(case-insensitive, whitespace ignored, ``*=<impl>``, later tokens win), with
``ASTROVIPER_KERNELS_TRACE=<dir>`` as the trace.
``ASTROVIPER_KERNELS_GPU_MIN_PIXELS`` and
``ASTROVIPER_KERNELS_GPU_FFT_MIN_PIXELS`` set the GPU floors of the calls
whose ``gpu_min_size`` is not set, and ``CUPY_GPU_MEMORY_LIMIT`` is applied
to CuPy's memory pool when the device is opened. When it is unset at import,
the shim is unchanged: nothing from this package is imported. ``python -m
astroviper._kernels --check`` validates the variables.
"""

from astroviper._kernels._switch import (
    check,
    dispatch,
    impl,
    parse_kernels,
    report_path,
    resolve,
    selected,
)

__all__ = [
    "check",
    "dispatch",
    "impl",
    "parse_kernels",
    "report_path",
    "resolve",
    "selected",
]
