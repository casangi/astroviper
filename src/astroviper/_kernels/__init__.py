"""
Run-time selection between the reference kernels and alternative ones.

The reference C++ extensions stay the default and are never modified. When
``ASTROVIPER_KERNELS`` is set (and non-empty) at the import of a hooked
extension shim, the shim's hooked entries are replaced by wrappers that run,
at each call, the implementation the variable selects at that moment. When it
is unset at import, the shim is unchanged: nothing from this package is
imported and nothing can switch later in that process.

``ASTROVIPER_KERNELS``
    Comma-separated, case-insensitive, whitespace ignored, later tokens win.
    ``<impl>`` (or ``*=<impl>``) selects ``<impl>`` for every kernel that has
    it; ``<kernel>=<impl>`` for one kernel; unnamed kernels stay ``ref``.
    So a bare ``gpu`` selects ``hogbom=gpu`` and, since ``fft=gpu`` and
    ``grid=gpu`` exist, ``fft=gpu`` and ``grid=gpu`` too (``gpu,fft=ref``
    keeps the transforms on the CPU), and a
    bare ``ref1`` selects ``grid=ref1``. A bare token takes in every kernel
    that registers its implementation, later ones included, so it selects
    more as implementations land; a selection that must stay the same names
    its kernels (``fast,hogbom=gpu,fft=gpu,grid=ref``).
    ``ref`` installs the wrappers but runs the reference (the overhead
    control). Anything invalid raises ``ValueError`` naming the options.
    ``python -m astroviper._kernels --check`` validates the value and imports
    every selected implementation up front.

Hooked kernels and entries (implementations registered so far):

==========  ================================  ===============
kernel      entries                           implementations
==========  ================================  ===============
``dft``     ``dft_predict``                   ``ref``, ``fast``
``hogbom``  ``clean_cube``,                   ``ref``, ``fast``, ``gpu``
            ``clean_cube_many_threads``
``asp``     ``clean``, ``clean_cube``         ``ref``, ``fast``
``fft``     ``ifft_uv_to_lm``,                ``ref``, ``gpu``
            ``fft_lm_to_uv``
``grid``    ``anti_alias_grid``,              ``ref``, ``gpu``, ``ref1``
            ``anti_alias_grid_uv_sampling``,
            ``anti_alias_degrid``
==========  ================================  ===============

The ``fft`` entries are the uv <-> lm transforms of
``processing_functions/imaging/fft_normalize_anti_alias_gridder.py``, which
hooks its own two functions: its callers there (the image, PSF and model
transforms) and in ``feather.py`` call them by these names. The ``grid``
entries are those of the gridder shim, ``gridders/anti_alias_grid_cpp``.

``grid=ref1`` (``_kernels.fast.grid_ref1``) runs the reference gridder with
``processing_function_threads=1`` wherever the binding takes the count it is
given (a count it refuses still raises the reference's error): its grids and
normalizations do not change with the thread count nor from run to run, as
the reference's do at more than one thread, and it runs at the speed of one
thread.

With ``hogbom=fast`` a call may put several threads on one plane, where the
reference ``clean_cube`` runs one per plane, and it never starts more threads
than the CPUs it may run on. ``hogbom=gpu`` (CuPy, see ``_kernels.gpu.hogbom``)
runs the calls whose planes search fewer than
``ASTROVIPER_KERNELS_GPU_MIN_PIXELS`` pixels with ``hogbom=fast`` (the
reference when that is not built), keeps to ``CUPY_GPU_MEMORY_LIMIT`` on the
device, and a call that fails there may have cleaned its first planes.
``fft=gpu`` (CuPy's cuFFT, see ``_kernels.gpu.fft``) agrees with the reference
to the rounding of an FFT, not bit for bit; it runs on the CPU, with the
reference, the calls whose planes have fewer than
``ASTROVIPER_KERNELS_GPU_FFT_MIN_PIXELS`` pixels or that do not fit in
``CUPY_GPU_MEMORY_LIMIT``. It keeps the cuFFT plans of its last plane shapes
on the device, which a GPU call (of any of these kernels) that would not fit
otherwise drops first.
``grid=gpu`` (CuPy, see ``_kernels.gpu.grid``) writes ``grid=ref1``'s grids
and normalizations, and the reference's degridded visibilities, bit for bit.
It runs on the CPU, with ``grid=fast`` (``grid=ref1``, or for the degrid
the reference, when that is not built), the calls that it routes there
(``_kernels.gpu.grid`` lists the reasons): those of fewer than
``ASTROVIPER_KERNELS_GPU_GRID_MIN_UPDATES`` stencil updates or of no
visibility, those whose ``pol_map`` is not ``arange`` of 1, 2 or 4
polarizations, whose support is above 32 or whose rows have more channels
than a chunk holds, those that do not fit in ``CUPY_GPU_MEMORY_LIMIT``,
those whose grid cells would cost more to move than the GPU saves, those in
which the GPU would make a NaN, and those that find the device busy; and
the calls that it declines (those that the reference would not run exactly
as given) on that CPU path, which then runs the reference as given.

``ASTROVIPER_KERNELS_TRACE=<dir>``
    Each wrapped call appends one JSON line to
    ``<dir>/kernels-<host>-<pid>.jsonl``: kernel, entry, impl, path (the
    path the implementation reported for the call, such as ``"S"`` or
    ``"declined"`` for ``dft=fast``, else the impl), error
    (the exception type name, or null), t_start and t_end (epoch seconds,
    ``t_end = t_start + wall_s``), wall_s, rusage_cpu_s with
    ``cpu_scope="process"`` (the process-wide CPU time of the call),
    first_call, host, pid, thread, and the shapes and dtypes of the array
    arguments. A line that cannot be written is logged once and dropped; it
    never changes the call's result. Only hooked shims trace: setting the
    trace without ``ASTROVIPER_KERNELS`` traces nothing.

``ASTROVIPER_KERNELS_ISA=generic``
    A test override read once per process, at the import of a fast module:
    its baseline instruction-set routines instead of the best ones the CPU
    supports (they give the same bits). Any other value is an error.

``ASTROVIPER_KERNELS_GPU_<KERNEL>_<KNOB>``, ``ASTROVIPER_KERNELS_TEST_<KERNEL>_<KNOB>``
    The scheme of every other variable (``_kernels._knobs``): a setting of
    the ``gpu`` implementation of a kernel, and a test-only override. A
    ``gpu`` floor is ``..._MIN_<UNIT>``: calls below it run on the CPU, and 0
    sends every call the GPU can take to the GPU. ``hogbom=gpu``'s floor keeps
    the name it shipped with, ``ASTROVIPER_KERNELS_GPU_MIN_PIXELS``;
    ``fft=gpu``'s is ``ASTROVIPER_KERNELS_GPU_FFT_MIN_PIXELS``, and the
    gridder's, the DFT's and Asp's are ``..._GPU_GRID_MIN_UPDATES``,
    ``..._GPU_DFT_MIN_TERMS`` and ``..._GPU_ASP_MIN_PIXELS``.

Processes inherit the selection only through their environment: set the
variable before a Dask cluster starts. A worker that imported a shim with it
unset runs the reference.
"""

from astroviper._kernels._switch import dispatch, impl, selected

__all__ = ["dispatch", "impl", "selected"]
