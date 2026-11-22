"""A CuPy executor of the exact pocketfft port's launch schedules (asp=gpu stage 2).

Test code. The port's kernels (``gpu/cuda/pocketfft_exact.cu``, compiled after
the prelude ``cuda/exact_fp.cuh``) run the launches that the host plan code
lists (``fast/aspclean/include/pocketfft_plans.hpp``), reached through the
private entries ``_pocketfft_column_schedule``, ``_pocketfft_row_schedule``,
``_pocketfft_grid_schedule`` and the rest of asp=gpu's second module,
``_aspclean_dev_ext`` (only that module has them). This module runs
those launches as listed, with CuPy, under the device lock, for the tests
(``test_pocketfft_gpu.py``) and the benchmarks; asp=gpu's C++ executor runs the
same schedules through the driver API.

* :meth:`Engine.c2c_columns`: the complex column engine, ``cfftp::pass_all`` on
  each of the ``m`` columns of a C-ordered ``[n][m]`` complex128 array, forward
  or backward, with a factor ``fct``; out of place (the input is not written) or
  in place.
* :meth:`Engine.r2c_rows`, :meth:`Engine.c2r_rows`: the real row engine,
  ``pocketfft::r2c`` (forward) and ``pocketfft::c2r`` (backward) of the lines of
  a C-ordered array, each line one block's, with the line in shared memory (one
  block per line) or, for long lines or when forced, in a global work array of
  2 n doubles per block (the schedule's ``_pocketfft_row_schedule`` layout),
  with at most the blocks the device holds at once looping over the lines
  (:meth:`Engine.row_blocks`), so that the work does not grow with the lines.
* :meth:`Engine.rfft2_half`, :meth:`Engine.irfft2_half`: the 2-D transforms of
  the reference's ``asp_fft.hpp`` (``_pocketfft_grid_schedule``): the rows'
  and the columns' launches on three buffers (the default), or, when the
  caller opts in (``allow_block``), one block for a grid whose half spectrum
  takes at most 48 KiB (slower than the launches on the RTX 3090: B4), or the
  host (the oracle) for a grid with a length off the device; forward with zero
  rows pruned (the caller's flags or the device's row test,
  :meth:`Engine.zero_rows`; the zero-row spectrum :meth:`Engine.zero_spectrum`),
  backward on a range of rows.
  :meth:`Engine.rfft2_half_device` and :meth:`Engine.irfft2_half_device` run
  them on device arrays (benchmarks).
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
#: The device's zero-row test of the 2-D forward's pruning.
ZERO_ROWS_KERNEL = "pocketfft_zero_rows"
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
#: A row schedule's buffer: the line (1 is its scratch).
LINE = 0
#: A 2-D schedule's buffers: the image, the half spectrum, a second one.
GRID_IMAGE, GRID_SPECTRUM, GRID_WORK = 0, 1, 2
#: Dynamic shared memory a kernel takes without opting in.
DEFAULT_SHARED_BYTES = 48 * 1024
#: The words of :meth:`Engine.r2c_rows`' and :meth:`Engine.c2r_rows`' output
#: before the launch: a signalling NaN, which no transform of finite values
#: gives, so that a word the launch leaves unwritten differs from the header's
#: even when the pool hands back a block that holds an earlier call's output.
UNWRITTEN = 0x7FF0_DEAD_BEEF_0001


def dev_module():
    """asp=gpu's second module (``_aspclean_dev_ext``), which holds the plans
    and the oracles (the fast module ``_aspclean_fast_ext`` does not)."""
    from astroviper._kernels.fast.aspclean import _aspclean_dev_ext

    return _aspclean_dev_ext


def kernel_names(ext=None):
    """Every name expression of ``pocketfft_exact.cu``: the column engine's, the
    row engine's and the 2-D kernels (as the host lists them) and
    :data:`CONSTANTS_KERNEL`."""
    ext = dev_module() if ext is None else ext
    return (
        *ext._pocketfft_column_kernels(),
        *ext._pocketfft_row_kernels(),
        *ext._pocketfft_grid_kernels(),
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
    kept per (n, forward, in_place) for the columns, per (n, forward,
    force_global) for the rows and per grid, and the zero-row spectra per (n,
    fct), until :meth:`clear` (the tests' fixture calls it at teardown). This
    cache is the test driver's: it is not registered with
    ``_runtime.register_cache``, so ``Device.reclaim`` does not free it."""

    def __init__(self, device=None, ext=None):
        self.device = _runtime.require_device() if device is None else device
        self.ext = dev_module() if ext is None else ext
        self.names = kernel_names(self.ext)
        cp = self.device.cp
        with self.device.lock, cp.cuda.Device(self.device.id):
            self.functions = self.device.module(SOURCE, self.names, prelude=PRELUDE)
            properties = cp.cuda.runtime.getDeviceProperties(self.device.id)
            #: The device's dynamic shared memory per block, opted in: the row
            #: schedules' limit of the shared layout.
            self.shared_bytes = int(properties["sharedMemPerBlockOptin"])
            #: Empty arrays: null pointers for the kernels' optional arguments.
            self._null = cp.empty(0, np.float64)
            self._null_flags = cp.empty(0, np.uint8)
            self._null_spectrum = cp.empty(0, np.complex128)
        if any(a.data.ptr for a in (self._null, self._null_flags, self._null_spectrum)):
            raise RuntimeError("an empty CuPy array is not a null pointer")
        key = (SOURCE, tuple(self.names), False, PRELUDE)
        #: Seconds of the module's compile (NVRTC, or CuPy's cache) in this process.
        self.compile_s = self.device.compile_s.get(key, 0.0)
        self._schedules = {}
        self._opted_in = set()

    def clear(self):
        """Drop the kept schedules, their device tables and the zero-row
        spectra (their device memory returns to the pool). The caller holds
        the device lock or knows that no call runs."""
        self._schedules.clear()

    def schedule(self, n, forward, in_place=False):
        """The host's column schedule for lines of length ``n`` (a dict, see
        ``_pocketfft_column_schedule``) with ``"device_twiddles"``, its complex
        table on the device. ValueError for a length that stays on the host.
        The caller holds the device lock."""
        key = (n, forward, in_place)
        s = self._schedules.get(key)
        if s is None:
            s = dict(self.ext._pocketfft_column_schedule(n, forward, in_place))
            cp = self.device.cp
            with cp.cuda.Device(self.device.id), self.device.stream:
                s["device_twiddles"] = cp.asarray(s["twiddles"])
            self._schedules[key] = s
        return s

    def run_columns(self, s, buffers, m, fct, src=None, dst=None):
        """Launch the schedule ``s`` on ``buffers`` (``{IN, OUT, SCRATCH}`` to
        CuPy arrays of ``[n][m]`` complex128; IN is OUT in place) on the current
        stream; ``src`` and ``dst`` the keys of ``buffers`` that each launch reads
        and writes (the schedule's ``"src"`` and ``"dst"`` by default; a 2-D
        schedule's ``"column_src"`` and ``"column_dst"``). The caller holds the
        device lock."""
        if m == 0:
            return
        twiddles = s["device_twiddles"]
        src = s["src"] if src is None else src
        dst = s["dst"] if dst is None else dst
        for j, name in enumerate(s["kernel"]):
            kernel = self.functions[name]
            a, b = buffers[int(src[j])], buffers[int(dst[j])]
            flag = np.int32(scale_flag(int(s["scale"][j]), fct))
            total = m * int(s["items"][j])
            grid = (total + THREADS - 1) // THREADS
            if int(s["ip"][j]) == 0:  # the final step
                args = (a, b, np.int64(total), np.float64(fct), flag)
            else:
                wa = twiddles[int(s["tw"][j]) :]
                ido, l1 = np.int32(s["ido"][j]), np.int32(s["l1"][j])
                args = (a, b, wa, ido, l1, np.int32(m), np.float64(fct), flag)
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
        device, cp = self.device, self.device.cp
        with device.lock, cp.cuda.Device(device.id), device.stream:
            s = self.schedule(n, forward, in_place)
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

    def row_blocks(self, s, lines, threads=None):
        """The blocks of a launch of the row schedule ``s`` on ``lines`` lines
        at ``threads`` threads per block (the schedule's by default): one per
        line in the shared layout; in the global layout at most the blocks of
        the kernel that the device holds at once (``Device.max_blocks``), each
        looping over the lines ``b, b + blocks, ...``, so that the work array,
        ``row_blocks * s["work_doubles"]`` doubles (16 n bytes per block), is
        bounded by the device and not by ``lines``. Any count of at least one
        gives the same bits. The caller holds the device lock."""
        if lines == 0:
            return 0
        if not int(s["work_doubles"]):
            return lines
        block = int(s["threads"]) if threads is None else int(threads)
        kernel = self.functions[s["kernel"]]
        return min(lines, self.device.max_blocks(kernel, block))

    def run_rows(
        self, s, src, dst, lines, fct, work=None, threads=None, skip=None, zero=None
    ):
        """Launch the row schedule ``s`` on ``lines`` lines in
        :meth:`row_blocks` blocks: ``src`` and ``dst`` CuPy arrays (r2c
        ``[lines][n]`` float64 to ``[lines][n/2+1]`` complex128, c2r the
        reverse), ``work`` a float64 array of at least ``row_blocks *
        s["work_doubles"]`` for the global layout (:meth:`row_work`),
        ``threads`` the block size (the schedule's by default; the bits do not
        depend on it). r2c: ``skip`` (a uint8 CuPy array of ``lines`` flags, or
        None) marks the rows that get ``zero``, the zero-row spectrum
        (:meth:`zero_spectrum` of ``fct``), instead of a transform. On the
        current stream; the caller holds the device lock."""
        if lines == 0:
            return
        name = s["kernel"]
        kernel = self.functions[name]
        shared = int(s["shared_bytes"])
        if shared > DEFAULT_SHARED_BYTES and name not in self._opted_in:
            kernel.max_dynamic_shared_size_bytes = self.shared_bytes
            self._opted_in.add(name)
        block = int(s["threads"]) if threads is None else int(threads)
        blocks = self.row_blocks(s, lines, block)
        if int(s["work_doubles"]) and (
            work is None or work.size < blocks * int(s["work_doubles"])
        ):
            raise ValueError(
                "the global row layout needs a work array of 2 n per block"
            )
        args = (
            src,
            dst,
            s["device_twiddles"],
            s["device_steps"],
            np.int32(len(s["ip"])),
            np.int32(s["n"]),
            np.int32(lines),
            np.int32(s["result"]),
            np.float64(fct),
            np.int32(scale_flag(int(s["scale"]), fct)),
            self._null if work is None else work,
        )
        if s["forward"]:
            if (skip is None) != (zero is None):
                raise ValueError("skip and zero go together")
            args += (
                self._null_flags if skip is None else skip,
                self._null_spectrum if zero is None else zero,
            )
        kernel((blocks,), (block,), args, shared_mem=shared)

    @staticmethod
    def _zero_rows_flags(zero_rows, lines):
        """The caller's ``zero_rows`` checked: None, ``"detect"``, or a bool
        NumPy array of ``lines`` flags."""
        if zero_rows is None or (isinstance(zero_rows, str) and zero_rows == "detect"):
            return zero_rows
        if isinstance(zero_rows, str):
            raise ValueError('zero_rows must be None, "detect" or one flag per row')
        flags = np.ascontiguousarray(zero_rows, dtype=bool)
        if flags.shape != (lines,):
            raise ValueError("zero_rows must hold one flag per row")
        return flags

    def _skip(self, zero_rows, x):
        """The device flags of ``zero_rows`` (checked) for the CuPy rows ``x``:
        None, the device's zero-row test, or the caller's flags uploaded."""
        if zero_rows is None:
            return None
        if isinstance(zero_rows, str):
            return self.zero_rows(x)
        return self.device.cp.asarray(zero_rows.view(np.uint8))

    def _rows(self, x, n, forward, fct, force_global, keep, threads, zero_rows=None):
        device, cp = self.device, self.device.cp
        lines = x.shape[0]
        zero_rows = self._zero_rows_flags(zero_rows, lines)
        with device.lock, cp.cuda.Device(device.id), device.stream:
            s = self.row_schedule(n, forward, force_global)
            data = cp.asarray(x)
            if forward:
                out = cp.empty((lines, n // 2 + 1), np.complex128)
            else:
                out = cp.empty((lines, n), np.float64)
            if out.size:
                out.view(np.uint64).fill(UNWRITTEN)
            work = self.row_work(s, lines, threads)
            skip = self._skip(zero_rows, data) if forward else None
            zero = None if skip is None else self.zero_spectrum(n, float(fct))
            self.run_rows(s, data, out, lines, float(fct), work, threads, skip, zero)
            result = out.get()
            if keep is not None:
                keep.append(data.get())
            device.stream.synchronize()
        return result

    def r2c_rows(
        self, x, fct, force_global=False, keep=None, threads=None, zero_rows=None
    ):
        """``pocketfft::r2c`` (forward) of the lines of ``x`` (a C-ordered
        ``[L][n]`` float64 NumPy array) with the factor ``fct``: a new
        ``[L][n/2+1]`` complex128 array. ``force_global``: the global layout
        whatever ``n``. ``keep``: a list that gets the device input after the
        call (it must be ``x``). ``threads``: the block size. ``zero_rows``:
        None, ``"detect"`` or ``L`` flags, as :meth:`rfft2_half`: the lines
        of +0 get :meth:`zero_spectrum` of ``fct`` instead of a transform.
        The output's words are :data:`UNWRITTEN` until the launch writes
        them."""
        if x.dtype != np.float64 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError("x must be a C-ordered 2-D float64 array")
        n = x.shape[1]
        return self._rows(x, n, True, fct, force_global, keep, threads, zero_rows)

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

    # ------------------------------------------------------------------ 2-D
    def grid_schedule(self, nx, ny, forward, allow_block=False, force_global=False):
        """The host's 2-D schedule of a ``[ny][nx]`` grid (a dict, see
        ``_pocketfft_grid_schedule``; forward rfft2_half, else irfft2_half; the
        one-block path only with ``allow_block``) with
        the device's shared memory per block as its limit and, off the host, the
        tables of its ``"rows"`` and ``"columns"`` on the device
        (``"device_twiddles"``, ``"device_steps"``). The caller holds the device
        lock, on the device and its stream."""
        key = ("grid", nx, ny, forward, allow_block, force_global)
        s = self._schedules.get(key)
        if s is None:
            s = dict(
                self.ext._pocketfft_grid_schedule(
                    nx, ny, forward, self.shared_bytes, allow_block, force_global
                )
            )
            if s["path"] != "host":
                cp = self.device.cp
                for part in ("rows", "columns"):
                    t = dict(s[part])
                    t["device_twiddles"] = cp.asarray(t["twiddles"])
                    t["device_steps"] = cp.asarray(t["steps"])
                    s[part] = t
            self._schedules[key] = s
        return s

    def zero_rows(self, x):
        """The device's zero-row test of a C-ordered ``[ny][nx]`` float64 CuPy
        array: a uint8 CuPy array of ``ny`` flags, 1 where every element of the
        row has the bits of +0. The caller holds the device lock."""
        cp = self.device.cp
        ny, nx = x.shape
        flags = cp.empty(ny, np.uint8)
        if ny:
            kernel = self.functions[ZERO_ROWS_KERNEL]
            kernel((ny,), (THREADS,), (x, np.int32(nx), flags))
        return flags

    def zero_spectrum(self, n, fct=1.0):
        """The zero-row spectrum of rows of length ``n``: the row engine's r2c
        of one zero row with the factor ``fct`` (a ``[n/2+1]`` complex128 CuPy
        array), computed once per (n, fct) on the device and kept. The caller
        holds the device lock, on the device and its stream."""
        key = ("zero", n, float(fct).hex())
        z = self._schedules.get(key)
        if z is None:
            cp = self.device.cp
            s = self.row_schedule(n, True)
            work = self.row_work(s, 1)
            z = cp.empty((1, n // 2 + 1), np.complex128)
            self.run_rows(s, cp.zeros((1, n), np.float64), z, 1, float(fct), work)
            z = z.reshape(-1)
            self._schedules[key] = z
        return z

    def row_work(self, s, lines, threads=None):
        """The work array of a launch of the row schedule ``s`` on ``lines``
        lines at ``threads`` threads per block: a float64 CuPy array of
        :meth:`row_blocks` times ``s["work_doubles"]`` (the global layout), or
        None (the shared layout, or no line). The caller holds the device
        lock."""
        blocks = self.row_blocks(s, lines, threads)
        if not int(s["work_doubles"]) or blocks == 0:
            return None
        return self.device.cp.empty(blocks * int(s["work_doubles"]), np.float64)

    def _block(self, s, src, dst, extra):
        name = s["kernel"]
        kernel = self.functions[name]
        shared = int(s["block_shared_bytes"])
        if shared > DEFAULT_SHARED_BYTES and name not in self._opted_in:
            kernel.max_dynamic_shared_size_bytes = self.shared_bytes
            self._opted_in.add(name)
        threads = int(s["block_threads"])
        if kernel.max_threads_per_block < threads:
            raise RuntimeError(
                f"{name} takes at most {kernel.max_threads_per_block} threads"
            )
        rows, columns, fct = s["rows"], s["columns"], float(s["row_fct"])
        row_args = (
            rows["device_twiddles"],
            rows["device_steps"],
            np.int32(len(rows["ip"])),
            np.int32(rows["result"]),
            np.float64(fct),
            np.int32(scale_flag(int(rows["scale"]), fct)),
        )
        # the columns' fct is 1 both ways: no multiply unless the scale is "always"
        column_args = (
            columns["device_twiddles"],
            columns["device_steps"],
            np.int32(len(columns["kernel"])),
            np.float64(1.0),
            np.int32(0),
        )
        size = (np.int32(s["nx"]), np.int32(s["ny"]))
        if s["forward"]:
            args = (src, dst, *size, *row_args, *column_args, *extra)
        else:
            args = (src, dst, *size, *extra, *row_args, *column_args)
        kernel((1,), (threads,), args, shared_mem=shared)

    def rfft2_half_device(self, s, x, out, work=None, skip=None):
        """aspfft::rfft2_half of the C-ordered ``[ny][nx]`` float64 CuPy array
        ``x`` into ``out`` (``[ny][nx/2+1]`` complex128) by the 2-D schedule
        ``s`` (path "launches" or "block"); ``work`` an array like ``out`` when
        ``s["uses_work"]``; ``skip`` a uint8 CuPy array of ``ny`` flags of zero
        rows (or None: no row is skipped). On the current stream; the caller
        holds the device lock. Returns ``out``."""
        nx, ny = int(s["nx"]), int(s["ny"])
        zero = None if skip is None else self.zero_spectrum(nx, 1.0)
        if s["path"] == "block":
            nulls = (self._null_flags, self._null_spectrum)
            self._block(s, x, out, nulls if skip is None else (skip, zero))
            return out
        if s["path"] != "launches":
            raise ValueError("the grid stays on the host: " + s["reason"])
        if s["uses_work"] and work is None:
            raise ValueError("this grid needs a work spectrum")
        buffers = {GRID_IMAGE: x, GRID_SPECTRUM: out, GRID_WORK: work}
        rows = s["rows"]
        dst = buffers[int(s["rows_dst"])]
        work_rows = self.row_work(rows, ny)
        self.run_rows(rows, x, dst, ny, 1.0, work_rows, skip=skip, zero=zero)
        columns, hx = s["columns"], int(s["hx"])
        self.run_columns(columns, buffers, hx, 1.0, s["column_src"], s["column_dst"])
        return out

    def irfft2_half_device(self, s, spec, out, work=None, rows=None):
        """aspfft::irfft2_half of the C-ordered ``[ny][nx/2+1]`` complex128 CuPy
        array ``spec`` (clobbered on the path "launches": the column-transformed
        spectrum, as the reference leaves it, for an even number of column
        passes, an intermediate pass's result for an odd number; the caller must
        not read it afterwards; not written on the path "block") into ``out``,
        the rows ``rows = (r0, r1)`` of the image
        (all by default): a ``[r1 - r0][nx]`` float64 CuPy array; ``work`` and
        the rest as :meth:`rfft2_half_device`. Returns ``out``."""
        ny = int(s["ny"])
        r0, r1 = (0, ny) if rows is None else rows
        if s["path"] == "block":
            self._block(s, spec, out, (np.int32(r0), np.int32(r1)))
            return out
        if s["path"] != "launches":
            raise ValueError("the grid stays on the host: " + s["reason"])
        if s["uses_work"] and work is None:
            raise ValueError("this grid needs a work spectrum")
        buffers = {GRID_SPECTRUM: spec, GRID_WORK: work}
        columns, hx = s["columns"], int(s["hx"])
        self.run_columns(columns, buffers, hx, 1.0, s["column_src"], s["column_dst"])
        src = buffers[int(s["rows_src"])][r0:r1]
        lines, fct = r1 - r0, float(s["row_fct"])
        work_rows = self.row_work(s["rows"], lines)
        self.run_rows(s["rows"], src, out, lines, fct, work_rows)
        return out

    def grid_buffers(self, s):
        """``(out, work)`` for a 2-D schedule ``s``: the forward's spectrum (None
        backward) and the work spectrum when the schedule uses one (else
        None)."""
        cp = self.device.cp
        shape = (int(s["ny"]), int(s["hx"]))
        out = cp.empty(shape, np.complex128) if s["forward"] else None
        work = cp.empty(shape, np.complex128) if s.get("uses_work") else None
        return out, work

    def rfft2_half(
        self,
        x,
        zero_rows=None,
        allow_block=False,
        force_global=False,
        info=None,
        keep=None,
    ):
        """aspfft::rfft2_half of ``x`` (a C-ordered ``[ny][nx]`` float64 NumPy
        array): a new ``[ny][nx/2+1]`` complex128 array, on the device or, for a
        grid with a length off the device, by the reference header on the host.
        ``zero_rows``: None (no pruning), ``"detect"`` (the device's row test)
        or ``ny`` booleans (the caller's flags of rows of +0 only); those rows
        get the zero-row spectrum. ``allow_block``: whether a small grid may run
        as one block (opt-in; off by default, as the schedule's);
        ``force_global``: the rows in the global layout. ``info``:
        a dict that gets ``"path"`` (host, launches or block), ``"reason"`` and
        ``"skipped"`` (rows pruned). ``keep``: a list that gets the device input
        after the call (the host input on the host)."""
        if x.dtype != np.float64 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError("x must be a C-ordered 2-D float64 array")
        ny, nx = x.shape
        zero_rows = self._zero_rows_flags(zero_rows, ny)
        skipped = 0
        if ny == 0 or nx == 0:
            s = {"path": "host", "reason": "an empty grid"}
        else:
            device, cp = self.device, self.device.cp
            with device.lock, cp.cuda.Device(device.id), device.stream:
                s = self.grid_schedule(nx, ny, True, allow_block, force_global)
                if s["path"] != "host":
                    d_x = cp.asarray(x)
                    skip = self._skip(zero_rows, d_x)
                    out, work = self.grid_buffers(s)
                    self.rfft2_half_device(s, d_x, out, work, skip)
                    result = out.get()
                    skipped = 0 if skip is None else int(skip.sum(dtype=np.int64).get())
                    if keep is not None:
                        keep.append(d_x.get())
                    device.stream.synchronize()
        if s["path"] == "host":
            result = self.ext._pocketfft_rfft2_half(x)
            if keep is not None:
                keep.append(x.copy())
        if info is not None:
            info.update(path=s["path"], reason=s["reason"], skipped=skipped)
        return result

    def irfft2_half(
        self,
        spec,
        nx,
        rows=None,
        allow_block=False,
        force_global=False,
        info=None,
        keep=None,
    ):
        """aspfft::irfft2_half of ``spec`` (a C-ordered ``[ny][nx/2+1]``
        complex128 NumPy array, not written: the device transforms a copy) to an
        image of width ``nx``: a new ``[r1 - r0][nx]`` float64 array of its rows
        ``rows = (r0, r1)`` (all by default), on the device or on the host as
        :meth:`rfft2_half`; ``info`` gets ``"path"`` and ``"reason"``.
        ``keep``: a list that gets the device copy of ``spec`` after the call
        (clobbered on the path "launches", see :meth:`irfft2_half_device`; the
        host input on the host)."""
        if spec.dtype != np.complex128 or spec.ndim != 2 or not spec.flags.c_contiguous:
            raise ValueError("spec must be a C-ordered 2-D complex128 array")
        if nx < 1 or spec.shape[1] != nx // 2 + 1:
            raise ValueError("spec must have nx/2 + 1 columns")
        ny = spec.shape[0]
        r0, r1 = (0, ny) if rows is None else (int(rows[0]), int(rows[1]))
        if not 0 <= r0 <= r1 <= ny:
            raise ValueError("rows must be (r0, r1) with 0 <= r0 <= r1 <= ny")
        if ny == 0:
            s = {"path": "host", "reason": "an empty grid"}
        else:
            device, cp = self.device, self.device.cp
            with device.lock, cp.cuda.Device(device.id), device.stream:
                s = self.grid_schedule(nx, ny, False, allow_block, force_global)
                if s["path"] != "host":
                    d_spec = cp.asarray(spec)
                    _, work = self.grid_buffers(s)
                    out = cp.empty((r1 - r0, nx), np.float64)
                    self.irfft2_half_device(s, d_spec, out, work, (r0, r1))
                    result = out.get()
                    if keep is not None:
                        keep.append(d_spec.get())
                    device.stream.synchronize()
        if s["path"] == "host":
            whole = self.ext._pocketfft_irfft2_half(spec, nx, ny)
            result = np.ascontiguousarray(whole[r0:r1])
            if keep is not None:
                keep.append(spec.copy())
        if info is not None:
            info.update(path=s["path"], reason=s["reason"])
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
