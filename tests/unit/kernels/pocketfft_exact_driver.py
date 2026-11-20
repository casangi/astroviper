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
)  # fmt: skip
#: The schedules' buffers and their ``scale`` codes (``pocketfft_plans.hpp``).
IN, OUT, SCRATCH = 0, 1, 2
SCALE_NEVER, SCALE_UNLESS_ONE, SCALE_ALWAYS = 0, 1, 2


def fast_module():
    """The fast Asp module, which holds the plans and the oracles."""
    from astroviper._kernels.fast.aspclean import _aspclean_fast_ext

    return _aspclean_fast_ext


def kernel_names(ext=None):
    """Every name expression of ``pocketfft_exact.cu``: the column engine's
    kernels (as the host lists them) and :data:`CONSTANTS_KERNEL`."""
    ext = fast_module() if ext is None else ext
    return (*ext._pocketfft_column_kernels(), CONSTANTS_KERNEL)


def scale_flag(scale, fct):
    """Whether a launch of the schedule code ``scale`` multiplies by ``fct``:
    the header's ``fct != 1.`` for :data:`SCALE_UNLESS_ONE`."""
    if scale == SCALE_ALWAYS:
        return 1
    return int(scale == SCALE_UNLESS_ONE and fct != 1.0)


class Engine:
    """The port's kernels on ``device`` (a ``_runtime.Device``), compiled at
    construction under the device lock; schedules and their device twiddle
    tables are kept per (n, forward, in_place)."""

    def __init__(self, device=None, ext=None):
        self.device = _runtime.require_device() if device is None else device
        self.ext = fast_module() if ext is None else ext
        self.names = kernel_names(self.ext)
        cp = self.device.cp
        with self.device.lock, cp.cuda.Device(self.device.id):
            self.functions = self.device.module(SOURCE, self.names, prelude=PRELUDE)
        key = (SOURCE, tuple(self.names), False, PRELUDE)
        #: Seconds of the module's compile (NVRTC, or CuPy's cache) in this process.
        self.compile_s = self.device.compile_s.get(key, 0.0)
        self._schedules = {}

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

    def constants(self):
        """The device's pass constants by name (:data:`DEVICE_CONSTANTS`)."""
        device, cp = self.device, self.device.cp
        with device.lock, cp.cuda.Device(device.id), device.stream:
            out = cp.zeros(len(DEVICE_CONSTANTS), np.float64)
            self.functions[CONSTANTS_KERNEL]((1,), (1,), (out,))
            values = out.get()
            device.stream.synchronize()
        return dict(zip(DEVICE_CONSTANTS, values.tolist(), strict=True))
