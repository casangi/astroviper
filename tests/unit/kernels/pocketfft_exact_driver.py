"""A CuPy executor of the exact pocketfft port's launch schedules (asp=gpu stage 2).

Test code. The port's kernels (``gpu/cuda/pocketfft_exact.cu``, compiled after
the prelude ``cuda/exact_fp.cuh``) run the launches that the host plan code
lists (``fast/aspclean/include/pocketfft_plans.hpp``), reached through the
private entries ``_pocketfft_column_schedule`` and ``_pocketfft_column_kernels``
of the fast Asp module until asp=gpu's second module exists. This module runs
those launches as listed, with CuPy, under the device lock, for the tests
(``test_pocketfft_gpu.py``) and the benchmarks; asp=gpu's C++ executor runs the
same schedules through the driver API.

* :meth:`Engine.c2c_columns`: the complex column engine, ``cfftp::pass_all`` on
  each of the ``m`` columns of a C-ordered ``[n][m]`` complex128 array, forward
  or backward, with a factor ``fct``; out of place (the input is not written) or
  in place.
* :meth:`Engine.r2c_rows`, :meth:`Engine.c2r_rows`: the real row engine,
  ``pocketfft::r2c`` (forward) and ``pocketfft::c2r`` (backward) of the lines of
  a C-ordered array, one block per line, with the line in shared memory or, for
  long lines or when forced, in a global work array (the schedule's
  ``_pocketfft_row_schedule`` layout).
* :meth:`Engine.constants`: the pass constants the device's kernels use, by
  name, for the test that they are the host's.
"""

import numpy as np

from astroviper._kernels.gpu import _runtime

#: The source in ``gpu/cuda`` and its prelude.
SOURCE, PRELUDE = "pocketfft_exact", "exact_fp.cuh"
#: Threads per block of every launch.
THREADS = 256
#: The kernel that writes the device's pass constants, and their names in the
#: order it writes them.
CONSTANTS_KERNEL = "pocketfft_constants"
DEVICE_CONSTANTS = (
    "pass3.tw1r", "pass3.tw1i",
    "pass5.tw1r", "pass5.tw1i", "pass5.tw2r", "pass5.tw2i",
    "pass7.tw1r", "pass7.tw1i", "pass7.tw2r", "pass7.tw2i", "pass7.tw3r", "pass7.tw3i",
    "pass8.hsqt2",
    "pass11.tw1r", "pass11.tw1i", "pass11.tw2r", "pass11.tw2i", "pass11.tw3r",
    "pass11.tw3i", "pass11.tw4r", "pass11.tw4i", "pass11.tw5r", "pass11.tw5i",
    "radf3.taur", "radf3.taui", "radf4.hsqt2",
    "radf5.tr11", "radf5.ti11", "radf5.tr12", "radf5.ti12",
    "radb3.taur", "radb3.taui", "radb3.2taui", "radb4.sqrt2",
    "radb5.tr11", "radb5.ti11", "radb5.tr12", "radb5.ti12",
)  # fmt: skip
#: The schedules' buffers and their ``scale`` codes (``pocketfft_plans.hpp``).
IN, OUT, SCRATCH = 0, 1, 2
SCALE_NEVER, SCALE_UNLESS_ONE, SCALE_ALWAYS = 0, 1, 2
#: A row schedule's buffers: the line and its scratch.
LINE, LINE_SCRATCH = 0, 1
#: Dynamic shared memory a kernel takes without opting in.
DEFAULT_SHARED_BYTES = 48 * 1024


def fast_module():
    """The fast Asp module, which holds the plans and the oracles."""
    from astroviper._kernels.fast.aspclean import _aspclean_fast_ext

    return _aspclean_fast_ext


def kernel_names(ext=None):
    """Every name expression of ``pocketfft_exact.cu``: the column engine's and
    the row engine's kernels (as the host lists them) and
    :data:`CONSTANTS_KERNEL`."""
    ext = fast_module() if ext is None else ext
    return (
        *ext._pocketfft_column_kernels(),
        *ext._pocketfft_row_kernels(),
        CONSTANTS_KERNEL,
    )


def scale_flag(scale, fct):
    """Whether a launch of the schedule code ``scale`` multiplies by ``fct``:
    the header's ``fct != 1.`` for :data:`SCALE_UNLESS_ONE`."""
    if scale == SCALE_ALWAYS:
        return 1
    return int(scale == SCALE_UNLESS_ONE and fct != 1.0)


class Engine:
    """The port's kernels on ``device`` (a ``_runtime.Device``), compiled at
    construction under the device lock; schedules and their device tables are
    kept per (n, forward, in_place) for the columns and per (n, forward,
    force_global) for the rows."""

    def __init__(self, device=None, ext=None):
        self.device = _runtime.require_device() if device is None else device
        self.ext = fast_module() if ext is None else ext
        self.names = kernel_names(self.ext)
        cp = self.device.cp
        with self.device.lock, cp.cuda.Device(self.device.id):
            self.functions = self.device.module(SOURCE, self.names, prelude=PRELUDE)
            properties = cp.cuda.runtime.getDeviceProperties(self.device.id)
            #: The device's dynamic shared memory per block, opted in: the row
            #: schedules' limit of the shared layout.
            self.shared_bytes = int(properties["sharedMemPerBlockOptin"])
            self._null = cp.empty(0, np.float64)
        key = (SOURCE, tuple(self.names), False, PRELUDE)
        #: Seconds of the module's compile (NVRTC, or CuPy's cache) in this process.
        self.compile_s = self.device.compile_s.get(key, 0.0)
        self._schedules = {}
        self._opted_in = set()

    def schedule(self, n, forward, in_place=False):
        """The host's column schedule for lines of length ``n`` (a dict, see
        ``_pocketfft_column_schedule``) with ``"device_twiddles"``, its complex
        table on the device. ValueError for a length that stays on the host."""
        key = (n, forward, in_place)
        s = self._schedules.get(key)
        if s is None:
            s = dict(self.ext._pocketfft_column_schedule(n, forward, in_place))
            cp = self.device.cp
            with cp.cuda.Device(self.device.id), self.device.stream:
                s["device_twiddles"] = cp.asarray(s["twiddles"])
            self._schedules[key] = s
        return s

    def run_columns(self, s, buffers, m, fct):
        """Launch the schedule ``s`` on ``buffers`` (``{IN, OUT, SCRATCH}`` to
        CuPy arrays of ``[n][m]`` complex128; IN is OUT in place) on the current
        stream. The caller holds the device lock."""
        if m == 0:
            return
        twiddles = s["device_twiddles"]
        for j, name in enumerate(s["kernel"]):
            kernel = self.functions[name]
            src, dst = buffers[int(s["src"][j])], buffers[int(s["dst"][j])]
            flag = np.int32(scale_flag(int(s["scale"][j]), fct))
            total = m * int(s["items"][j])
            grid = (total + THREADS - 1) // THREADS
            if int(s["ip"][j]) == 0:  # the final step
                args = (src, dst, np.int64(total), np.float64(fct), flag)
            else:
                wa = twiddles[int(s["tw"][j]) :]
                ido, l1 = np.int32(s["ido"][j]), np.int32(s["l1"][j])
                args = (src, dst, wa, ido, l1, np.int32(m), np.float64(fct), flag)
            kernel((grid,), (THREADS,), args)

    def c2c_columns(self, x, forward, fct, in_place=False, keep=None):
        """``cfftp::pass_all`` along the columns of ``x`` (a C-ordered
        ``[n][m]`` complex128 NumPy array), forward or backward, with the
        factor ``fct``: a new NumPy array. ``in_place``: the transform runs in
        the device copy of ``x`` (the header's buffers), else out of place.
        ``keep``: a list that gets the device input after the call (out of
        place it must be ``x``)."""
        if x.dtype != np.complex128 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError("x must be a C-ordered 2-D complex128 array")
        n, m = x.shape
        s = self.schedule(n, forward, in_place)
        device, cp = self.device, self.device.cp
        with device.lock, cp.cuda.Device(device.id), device.stream:
            data = cp.asarray(x)
            out = data if in_place else cp.empty_like(data)
            buffers = {IN: data, OUT: out}
            if s["uses_scratch"]:
                buffers[SCRATCH] = cp.empty_like(data)
            self.run_columns(s, buffers, m, float(fct))
            result = out.get()
            if keep is not None:
                keep.append(data.get())
            device.stream.synchronize()
        return result

    def row_schedule(self, n, forward, force_global=False):
        """The host's row schedule for lines of length ``n`` (a dict, see
        ``_pocketfft_row_schedule``; forward r2c, else c2r) with the device's
        shared memory per block as the limit of the shared layout, and its
        tables on the device: ``"device_twiddles"`` and ``"device_steps"``.
        ValueError for a length off the row engine. The caller holds the
        device lock, on the device and its stream."""
        key = ("rows", n, forward, force_global)
        s = self._schedules.get(key)
        if s is None:
            s = dict(
                self.ext._pocketfft_row_schedule(
                    n, forward, self.shared_bytes, force_global
                )
            )
            cp = self.device.cp
            s["device_twiddles"] = cp.asarray(s["twiddles"])
            s["device_steps"] = cp.asarray(s["steps"])
            self._schedules[key] = s
        return s

    def run_rows(self, s, src, dst, lines, fct, work=None, threads=None):
        """Launch the row schedule ``s`` on ``lines`` lines, one block each:
        ``src`` and ``dst`` CuPy arrays (r2c ``[lines][n]`` float64 to
        ``[lines][n/2+1]`` complex128, c2r the reverse), ``work`` a float64
        array of ``lines * s["work_doubles"]`` for the global layout,
        ``threads`` the block size (the schedule's by default; the bits do not
        depend on it). On the current stream; the caller holds the device
        lock."""
        if lines == 0:
            return
        name = s["kernel"]
        kernel = self.functions[name]
        shared = int(s["shared_bytes"])
        if shared > DEFAULT_SHARED_BYTES and name not in self._opted_in:
            kernel.max_dynamic_shared_size_bytes = self.shared_bytes
            self._opted_in.add(name)
        if int(s["work_doubles"]) and (
            work is None or work.size < lines * int(s["work_doubles"])
        ):
            raise ValueError("the global row layout needs a work array of 2 n per line")
        args = (
            src,
            dst,
            s["device_twiddles"],
            s["device_steps"],
            np.int32(len(s["ip"])),
            np.int32(s["n"]),
            np.int32(s["result"]),
            np.float64(fct),
            np.int32(scale_flag(int(s["scale"]), fct)),
            self._null if work is None else work,
        )
        block = int(s["threads"]) if threads is None else int(threads)
        kernel((lines,), (block,), args, shared_mem=shared)

    def _rows(self, x, n, forward, fct, force_global, keep, threads):
        device, cp = self.device, self.device.cp
        lines = x.shape[0]
        with device.lock, cp.cuda.Device(device.id), device.stream:
            s = self.row_schedule(n, forward, force_global)
            data = cp.asarray(x)
            if forward:
                out = cp.empty((lines, n // 2 + 1), np.complex128)
            else:
                out = cp.empty((lines, n), np.float64)
            work = None
            if int(s["work_doubles"]):
                work = cp.empty(lines * int(s["work_doubles"]), np.float64)
            self.run_rows(s, data, out, lines, float(fct), work, threads)
            result = out.get()
            if keep is not None:
                keep.append(data.get())
            device.stream.synchronize()
        return result

    def r2c_rows(self, x, fct, force_global=False, keep=None, threads=None):
        """``pocketfft::r2c`` (forward) of the lines of ``x`` (a C-ordered
        ``[L][n]`` float64 NumPy array) with the factor ``fct``: a new
        ``[L][n/2+1]`` complex128 array. ``force_global``: the global layout
        whatever ``n``. ``keep``: a list that gets the device input after the
        call (it must be ``x``). ``threads``: the block size."""
        if x.dtype != np.float64 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError("x must be a C-ordered 2-D float64 array")
        return self._rows(x, x.shape[1], True, fct, force_global, keep, threads)

    def c2r_rows(self, x, n, fct, force_global=False, keep=None, threads=None):
        """``pocketfft::c2r`` (backward) of the half spectra of ``x`` (a
        C-ordered ``[L][n/2+1]`` complex128 NumPy array) to lines of length
        ``n``, with the factor ``fct``: a new ``[L][n]`` float64 array; the
        other arguments as :meth:`r2c_rows`."""
        if x.dtype != np.complex128 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError("x must be a C-ordered 2-D complex128 array")
        if n < 1 or x.shape[1] != n // 2 + 1:
            raise ValueError("x must have n/2 + 1 columns")
        return self._rows(x, n, False, fct, force_global, keep, threads)

    def constants(self):
        """The device's pass constants by name (:data:`DEVICE_CONSTANTS`)."""
        device, cp = self.device, self.device.cp
        with device.lock, cp.cuda.Device(device.id), device.stream:
            out = cp.zeros(len(DEVICE_CONSTANTS), np.float64)
            self.functions[CONSTANTS_KERNEL]((1,), (1,), (out,))
            values = out.get()
            device.stream.synchronize()
        return dict(zip(DEVICE_CONSTANTS, values.tolist(), strict=True))
