"""FFTs in the library that ``fft_backend`` names.

``"numpy"`` runs ``numpy.fft``, ``"scipy"`` ``scipy.fft`` and ``"pyfftw"`` FFTW through
pyFFTW. The transforms take ``scipy.fft``'s arguments, its ``workers`` named
``processing_function_threads``, and ``fft_backend``. The shifts, their fold into sign
checkerboards on even axes, the sample frequencies and ``next_fast_len`` do not depend on
the library. The module depends on nothing else in AstroVIPER. The C++ kernels
transform with pocketfft through ``processing_functions/include/fft.hpp``.
"""

import contextlib

import numpy as np
import scipy.fft
from numpy.fft import fftfreq, fftshift, ifftshift, rfftfreq
from scipy.fft import next_fast_len

__all__ = [
    "check_fft_backend",
    "fft2",
    "ifft2",
    "rfft2",
    "irfft2",
    "fft",
    "ifft",
    "rfft",
    "irfft",
    "set_workers",
    "fftshift",
    "ifftshift",
    "fftfreq",
    "rfftfreq",
    "next_fast_len",
    "fold_shift_checkerboard",
]

_NUMPY_LINES = 8
_FFTW_FLAGS = ("FFTW_ESTIMATE", "FFTW_UNALIGNED")


def check_fft_backend(backend):
    """Require a supported and locally importable FFT implementation.

    Parameters
    ----------
    backend : {'numpy', 'scipy', 'pyfftw'}
        FFT implementation to validate and import.

    Returns
    -------
    module
        The FFT module of the library: ``numpy.fft``, ``scipy.fft`` or
        ``pyfftw.interfaces.scipy_fft``.

    Raises
    ------
    ValueError
        The backend name is unsupported.
    ImportError
        The selected FFT implementation is not installed.
    """
    from importlib import import_module

    if backend not in ("numpy", "scipy", "pyfftw"):
        raise ValueError(
            f"Unknown FFT backend {backend!r}; fft_backend must be 'numpy', 'scipy' "
            "or 'pyfftw'."
        )
    return import_module(
        {
            "numpy": "numpy.fft",
            "scipy": "scipy.fft",
            "pyfftw": "pyfftw.interfaces.scipy_fft",
        }[backend]
    )


def _library(fft_backend):
    """The FFT module of ``fft_backend``, checked by ``check_fft_backend``; under
    ``"pyfftw"`` the plan cache is enabled, so that repeated transforms of one shape
    reuse their plans."""
    library = check_fft_backend(fft_backend)
    if fft_backend == "pyfftw":
        import pyfftw

        pyfftw.interfaces.cache.enable()
    return library


def fold_shift_checkerboard(arr, axes, centred=False):
    """Multiply ``arr`` in place by a separable checkerboard of signs along ``axes``.

    On an even axis of length ``n`` the roll by ``n/2`` of an ``fftshift`` /
    ``ifftshift`` is a pointwise multiply by ``c[k] = (-1)**k`` in the other
    domain, for the forward and the inverse transform ``F`` alike:
    ``F(ifftshift(x)) == c * F(x)`` and ``fftshift(F(y)) == F(c * y)``. The
    two shifts of a centred transform fold to::

        fftshift(F(ifftshift(x))) == c_centred * F(c * x)

    with ``c_centred[k] = (-1)**(k - n/2) = (-1)**(n/2) * c[k]``, the
    checkerboard that is ``+1`` at the centre pixel ``k = n/2``, where
    ``fftshift`` puts the origin. ``centred=False`` multiplies by ``c`` along
    each axis (before the transform), ``centred=True`` by ``c_centred`` (after
    it). ``c`` on both sides would be off by ``(-1)**(n0/2 + n1/2)``: the
    negated transform when that sum is odd (e.g. a 90 x 120 plane).

    Each checkerboard is a 1-D sign broadcast per axis (no full 2-D kernel),
    which avoids the two full-array roll-copies the shifts would make; the
    centring only flips that 1-D sign, so it costs no extra pass. ``arr``
    keeps its dtype (the real sign array broadcasts without upcasting a
    complex array).

    Parameters
    ----------
    arr : numpy.ndarray
        Array to multiply; its ``axes`` are even. Changed in place.
    axes : tuple of int
        Axes of the checkerboard.
    centred : bool, optional
        ``False`` (default) multiplies by ``c``, ``True`` by ``c_centred``.

    Returns
    -------
    None
    """
    sign_dtype = arr.real.dtype
    for ax in axes:
        n = arr.shape[ax]
        sign = np.ones(n, dtype=sign_dtype)
        sign[1::2] = -1.0
        if centred and (n // 2) % 2:
            sign = -sign
        shape = [1] * arr.ndim
        shape[ax] = n
        arr *= sign.reshape(shape)


def _fftw_threads(processing_function_threads):
    """The count as scipy.fft reads it: ``0`` is refused and a negative ``n`` is
    ``os.cpu_count() + 1 + n``; ``None`` is the count of ``scipy.fft.set_workers``."""
    if processing_function_threads is None:
        return scipy.fft.get_workers()
    with scipy.fft.set_workers(processing_function_threads):
        return scipy.fft.get_workers()


def _fftw_transform2(x, axes, processing_function_threads, inverse):
    """fft2 or ifft2 of the complex array ``x``, in place, with direct
    ``pyfftw.FFTW`` plans; pyFFTW's interface takes up to three more arrays.

    FFTW needs the natural alignment of the type. An array without it, as Dask
    hands over after spilling, goes through one aligned line, axis by axis.
    """
    import pyfftw

    options = {
        "direction": "FFTW_BACKWARD" if inverse else "FFTW_FORWARD",
        "flags": ("FFTW_ESTIMATE",),
        "threads": _fftw_threads(processing_function_threads),
    }
    if x.flags.aligned:
        pyfftw.FFTW(x, x, axes=axes, **options)()
        return x
    for axis in axes:
        lines = np.moveaxis(x, axis, -1)
        scratch = pyfftw.empty_aligned(lines.shape[-1], dtype=x.dtype)
        plan = pyfftw.FFTW(scratch, scratch, **options)
        for index in np.ndindex(lines.shape[:-1]):
            np.copyto(scratch, lines[index])
            plan()
            np.copyto(lines[index], scratch)
        del plan, scratch
    return x


def _fftw_rfft2(x, processing_function_threads, s=None):
    """rfft2 of a plane with direct ``pyfftw.FFTW`` plans: the rows into a new half
    spectrum (zero padded to ``s``; through one aligned row, on one thread, when ``x`` is
    not aligned), then its columns in place."""
    import pyfftw

    threads = _fftw_threads(processing_function_threads)
    if s is not None:
        padded = np.zeros(s, dtype=x.dtype)
        padded[: x.shape[0], : x.shape[1]] = x
        x = padded
    ny, nx = x.shape
    spectrum = np.empty((ny, nx // 2 + 1), dtype=np.result_type(x.dtype, np.complex64))
    if x.flags.aligned:
        pyfftw.FFTW(
            x, spectrum, axes=(-1,), flags=_FFTW_FLAGS, threads=threads
        ).execute()
    else:
        row = pyfftw.empty_aligned(nx, dtype=x.dtype)
        plan = pyfftw.FFTW(row, spectrum[0], flags=_FFTW_FLAGS, threads=1)
        for j in range(ny):
            np.copyto(row, x[j])
            plan(output_array=spectrum[j])
        del plan, row
    pyfftw.FFTW(
        spectrum, spectrum, axes=(-2,), flags=_FFTW_FLAGS, threads=threads
    ).execute()
    return spectrum


def _fftw_irfft2(x, s, processing_function_threads):
    """irfft2 of a half spectrum to the plane shape ``s`` with direct ``pyfftw.FFTW``
    plans: the columns of a copy in place, then the rows into a new plane, scaled by
    ``1 / (s[0] s[1])``."""
    import pyfftw

    threads = _fftw_threads(processing_function_threads)
    work = np.array(x, dtype=np.result_type(x.dtype, np.complex64))
    pyfftw.FFTW(
        work,
        work,
        axes=(-2,),
        direction="FFTW_BACKWARD",
        flags=_FFTW_FLAGS,
        threads=threads,
    ).execute()
    out = np.empty(s, dtype=work.real.dtype)
    pyfftw.FFTW(
        work,
        out,
        axes=(-1,),
        direction="FFTW_BACKWARD",
        flags=_FFTW_FLAGS,
        threads=threads,
    ).execute()
    del work
    out *= 1.0 / (s[0] * s[1])
    return out


def _numpy_lines(function, x, out, axis, other, **kwargs):
    """numpy.fft's 1-D ``function`` along ``axis`` of ``x``, into ``out`` (``x`` itself or a
    new array).

    Plane by plane (the planes of ``other`` and ``axis``): when ``x`` and ``out`` are aligned,
    numpy is given ``_NUMPY_LINES`` lines of the plane at a time; otherwise each line goes
    through one aligned row, as numpy would copy every block it is given into aligned memory.
    """
    sources = np.moveaxis(x, (other, axis), (-2, -1))
    targets = np.moveaxis(out, (other, axis), (-2, -1))
    if x.flags.aligned and out.flags.aligned:
        for plane in np.ndindex(sources.shape[:-2]):
            source, target = sources[plane], targets[plane]
            for start in range(0, source.shape[0], _NUMPY_LINES):
                block = slice(start, start + _NUMPY_LINES)
                function(source[block], out=target[block], **kwargs)
        return out
    row = np.empty(sources.shape[-1], dtype=x.dtype)
    for plane in np.ndindex(sources.shape[:-2]):
        source, target = sources[plane], targets[plane]
        for j in range(source.shape[0]):
            np.copyto(row, source[j])
            if out is x:
                function(row, out=row, **kwargs)
                np.copyto(target[j], row)
            else:
                function(row, out=target[j], **kwargs)
    return out


def _transform_lines(
    x, lines, axes, overwrite_x, processing_function_threads, fft_backend, inverse
):
    """fft2 (``inverse=False``) or ifft2 of a complex array of which only some ``lines``
    count (see :func:`fft2`), by 1-D transforms in place."""
    library = _library(fft_backend)
    function = library.ifft if inverse else library.fft
    out = x if overwrite_x else np.array(x)
    first, second = axes
    for axis, other, slices in ((first, second, lines[0]), (second, first, lines[1])):
        for part in slices:
            index = [slice(None)] * x.ndim
            index[other] = part
            some = out[tuple(index)]
            if some.size == 0:
                continue
            if fft_backend == "numpy":
                _numpy_lines(function, some, some, axis, other)
            elif fft_backend == "pyfftw":
                _fftw_transform2(some, (axis,), processing_function_threads, inverse)
            else:
                transformed = function(
                    some,
                    axis=axis,
                    overwrite_x=True,
                    workers=processing_function_threads,
                )
                if not np.may_share_memory(transformed, some):
                    some[...] = transformed
    return out


def _transform2(
    x,
    s,
    axes,
    norm,
    overwrite_x,
    processing_function_threads,
    fft_backend,
    inverse,
    lines,
):
    """fft2 (``inverse=False``) or ifft2 in the library ``fft_backend`` names."""
    if lines is not None:
        if x.dtype.kind != "c" or s is not None or norm is not None:
            raise ValueError("lines needs a complex x, and neither s nor norm.")
        return _transform_lines(
            x,
            lines,
            axes,
            overwrite_x,
            processing_function_threads,
            fft_backend,
            inverse,
        )
    library = _library(fft_backend)
    if fft_backend == "numpy":
        if s is None and x.dtype.kind == "c":
            function = library.ifft if inverse else library.fft
            first, second = axes
            out = x if overwrite_x else np.empty(x.shape, dtype=x.dtype)
            _numpy_lines(function, x, out, second, first, norm=norm)
            return _numpy_lines(function, out, out, first, second, norm=norm)
        transform = library.ifft2 if inverse else library.fft2
        return transform(x, s=s, axes=axes, norm=norm)
    if fft_backend == "pyfftw" and s is None and norm is None and x.dtype.kind == "c":
        work = x if overwrite_x else np.array(x)
        return _fftw_transform2(work, axes, processing_function_threads, inverse)
    transform = library.ifft2 if inverse else library.fft2
    return transform(
        x,
        s=s,
        axes=axes,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def fft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
    lines=None,
):
    """Two-dimensional FFT in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Input array.
    s, axes, norm
        As ``scipy.fft.fft2``; ``axes`` names two axes.
    overwrite_x : bool, optional
        As ``scipy.fft.fft2``: ``x`` may be destroyed. Under ``"numpy"`` a complex
        ``x`` without ``s`` is transformed by numpy's 1-D transforms, 8 lines of a
        plane at a time, or one aligned row at a time when ``x`` is not aligned: in
        place with ``overwrite_x``, else into one new array. Under ``"pyfftw"`` a
        complex ``x`` without ``s`` and ``norm`` is transformed by direct
        ``pyfftw.FFTW`` plans, one aligned line at a time when ``x`` is not aligned:
        in place with ``overwrite_x``, else in one new array.
    processing_function_threads : int, optional
        Threads, as ``scipy.fft`` takes its ``workers``: ``0`` is refused, a
        negative ``n`` (down to ``-os.cpu_count()``) is ``os.cpu_count() + 1 + n``,
        and ``None`` is the count of ``scipy.fft.set_workers``, 1 outside it.
        numpy.fft takes no count: under ``"numpy"`` the transform runs one thread
        whatever the count.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.
    lines : tuple of sequences of slice, optional
        For a complex ``x`` that is zero in many lines, or a transform of which only some
        lines are needed, without ``s`` and ``norm``. The transforms along ``axes[0]`` run
        first, for the indices ``lines[0]`` along ``axes[1]``: all others must be zero. Then
        those along ``axes[1]`` run, for the indices ``lines[1]`` along ``axes[0]``. Only
        these lines of the result are the transform; the values of the others have no
        meaning.

    Returns
    -------
    numpy.ndarray
        The transform; with ``overwrite_x`` it may be held in the memory of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names, or ``lines`` does not fit.
    ImportError
        The library is not installed.
    """
    return _transform2(
        x,
        s,
        axes,
        norm,
        overwrite_x,
        processing_function_threads,
        fft_backend,
        inverse=False,
        lines=lines,
    )


def ifft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
    lines=None,
):
    """Two-dimensional inverse FFT in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Input array.
    s, axes, norm
        As ``scipy.fft.ifft2``; ``axes`` names two axes.
    overwrite_x : bool, optional
        As ``scipy.fft.ifft2``: ``x`` may be destroyed. Under ``"numpy"`` a complex
        ``x`` without ``s`` is transformed by numpy's 1-D transforms, 8 lines of a
        plane at a time, or one aligned row at a time when ``x`` is not aligned: in
        place with ``overwrite_x``, else into one new array. Under ``"pyfftw"`` a
        complex ``x`` without ``s`` and ``norm`` is transformed by direct
        ``pyfftw.FFTW`` plans, one aligned line at a time when ``x`` is not aligned:
        in place with ``overwrite_x``, else in one new array.
    processing_function_threads : int, optional
        Threads, as ``scipy.fft`` takes its ``workers``: ``0`` is refused, a
        negative ``n`` (down to ``-os.cpu_count()``) is ``os.cpu_count() + 1 + n``,
        and ``None`` is the count of ``scipy.fft.set_workers``, 1 outside it.
        numpy.fft takes no count: under ``"numpy"`` the transform runs one thread
        whatever the count.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.
    lines : tuple of sequences of slice, optional
        As ``fft2``.

    Returns
    -------
    numpy.ndarray
        The transform; with ``overwrite_x`` it may be held in the memory of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names, or ``lines`` does not fit.
    ImportError
        The library is not installed.
    """
    return _transform2(
        x,
        s,
        axes,
        norm,
        overwrite_x,
        processing_function_threads,
        fft_backend,
        inverse=True,
        lines=lines,
    )


def rfft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
):
    """Two-dimensional FFT of a real array in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Real input array.
    s, axes, norm, overwrite_x
        As ``scipy.fft.rfft2``. Under ``"numpy"`` a 2-D ``x`` on axes ``(-2, -1)``
        without ``s`` is transformed by numpy's 1-D transforms, 8 lines at a time, or
        one aligned row at a time when ``x`` is not aligned: its rows into a new half
        spectrum, whose columns are then transformed in place. Under ``"pyfftw"`` such
        an ``x``, also zero padded to a larger ``s``, without ``norm``, is transformed
        by direct ``pyfftw.FFTW`` plans: the rows into a new half spectrum (an ``x``
        that is not aligned through one aligned row, on one thread), then its columns
        in place.
    processing_function_threads : int, optional
        As ``fft2``.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    numpy.ndarray
        The half spectrum, complex in the precision of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names.
    ImportError
        The library is not installed.
    """
    library = _library(fft_backend)
    plane = x.ndim == 2 and tuple(axes) == (-2, -1)
    if fft_backend == "numpy":
        if plane and s is None:
            spectrum = np.empty(
                (x.shape[0], x.shape[1] // 2 + 1),
                dtype=np.result_type(x.dtype, np.complex64),
            )
            _numpy_lines(library.rfft, x, spectrum, -1, -2, norm=norm)
            return _numpy_lines(library.fft, spectrum, spectrum, -2, -1, norm=norm)
        return library.rfft2(x, s=s, axes=axes, norm=norm)
    padded = s is not None and len(s) == 2 and s[0] >= x.shape[0] and s[1] >= x.shape[1]
    if fft_backend == "pyfftw" and plane and norm is None and (s is None or padded):
        return _fftw_rfft2(x, processing_function_threads, s)
    return library.rfft2(
        x,
        s=s,
        axes=axes,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def irfft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
):
    """Two-dimensional inverse FFT to a real array in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Half spectrum.
    s, axes, norm, overwrite_x
        As ``scipy.fft.irfft2``. Under ``"pyfftw"`` a 2-D ``x`` on axes ``(-2, -1)``
        whose shape is that of the half spectrum of ``s``, without ``norm``, is
        transformed by direct ``pyfftw.FFTW`` plans: the columns of a copy in place,
        then the rows into the new plane.
    processing_function_threads : int, optional
        As ``fft2``.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    numpy.ndarray
        The real transform, in the precision of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names.
    ImportError
        The library is not installed.
    """
    library = _library(fft_backend)
    if fft_backend == "numpy":
        return library.irfft2(x, s=s, axes=axes, norm=norm)
    if (
        fft_backend == "pyfftw"
        and s is not None
        and norm is None
        and x.ndim == 2
        and tuple(axes) == (-2, -1)
        and x.shape == (s[0], s[1] // 2 + 1)
    ):
        return _fftw_irfft2(x, tuple(s), processing_function_threads)
    return library.irfft2(
        x,
        s=s,
        axes=axes,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def fft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
):
    """One-dimensional FFT in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Input array.
    n, axis, norm, overwrite_x
        As ``scipy.fft.fft``. With ``overwrite_x`` and no ``n``, a complex 2-D ``x``
        is transformed in place under ``"numpy"``, as by ``ifft``.
    processing_function_threads : int, optional
        As ``fft2``.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    numpy.ndarray
        The transform; with ``overwrite_x`` it may be held in the memory of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names.
    ImportError
        The library is not installed.
    """
    library = _library(fft_backend)
    if fft_backend == "numpy":
        if overwrite_x and n is None and x.dtype.kind == "c" and x.ndim == 2:
            other = -1 if axis in (-2, 0) else -2
            return _numpy_lines(library.fft, x, x, axis, other, norm=norm)
        return library.fft(x, n=n, axis=axis, norm=norm)
    return library.fft(
        x,
        n=n,
        axis=axis,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def ifft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
):
    """One-dimensional inverse FFT in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Input array.
    n, axis, norm, overwrite_x
        As ``scipy.fft.ifft``. With ``overwrite_x`` and no ``n``, a complex 2-D ``x``
        is transformed in place under ``"numpy"`` by numpy's 1-D transform, 8 lines at
        a time, or one aligned row at a time when ``x`` is not aligned; under
        ``"pyfftw"`` a complex aligned ``x`` with ``norm="forward"`` by an in-place
        ``pyfftw.FFTW`` plan.
    processing_function_threads : int, optional
        As ``fft2``.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    numpy.ndarray
        The transform; with ``overwrite_x`` it may be held in the memory of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names.
    ImportError
        The library is not installed.
    """
    library = _library(fft_backend)
    complex_x = x.dtype.kind == "c"
    if fft_backend == "numpy":
        if overwrite_x and n is None and complex_x and x.ndim == 2:
            other = -1 if axis in (-2, 0) else -2
            return _numpy_lines(library.ifft, x, x, axis, other, norm=norm)
        return library.ifft(x, n=n, axis=axis, norm=norm)
    if (
        fft_backend == "pyfftw"
        and overwrite_x
        and n is None
        and norm == "forward"
        and complex_x
        and x.flags.aligned
    ):
        import pyfftw

        pyfftw.FFTW(
            x,
            x,
            axes=(axis,),
            direction="FFTW_BACKWARD",
            flags=_FFTW_FLAGS,
            threads=_fftw_threads(processing_function_threads),
        ).execute()
        return x
    return library.ifft(
        x,
        n=n,
        axis=axis,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def rfft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
):
    """One-dimensional FFT of a real array in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Real input array.
    n, axis, norm, overwrite_x
        As ``scipy.fft.rfft``. A 2-D ``x`` along its last axis is transformed under
        ``"numpy"`` 8 lines at a time, as by ``irfft``.
    processing_function_threads : int, optional
        As ``fft2``.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    numpy.ndarray
        The half spectrum, complex in the precision of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names.
    ImportError
        The library is not installed.
    """
    library = _library(fft_backend)
    if fft_backend == "numpy":
        if x.ndim == 2 and axis in (-1, 1):
            n_points = x.shape[1] if n is None else n
            out = np.empty(
                (x.shape[0], n_points // 2 + 1),
                dtype=np.result_type(x.dtype, np.complex64),
            )
            return _numpy_lines(library.rfft, x, out, -1, -2, n=n, norm=norm)
        return library.rfft(x, n=n, axis=axis, norm=norm)
    return library.rfft(
        x,
        n=n,
        axis=axis,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def irfft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    processing_function_threads=None,
    *,
    fft_backend,
):
    """One-dimensional inverse FFT to a real array in the library ``fft_backend`` names.

    Parameters
    ----------
    x : numpy.ndarray
        Half spectrum.
    n, axis, norm, overwrite_x
        As ``scipy.fft.irfft``. With ``n``, a 2-D ``x`` along its last axis is
        transformed under ``"numpy"`` by numpy's 1-D transform into a new array, 8
        lines at a time, or one aligned row at a time when ``x`` is not aligned; under
        ``"pyfftw"`` a complex aligned ``x`` of ``n // 2 + 1`` points along ``axis``,
        with ``norm="forward"``, by a direct ``pyfftw.FFTW`` plan into a new array.
    processing_function_threads : int, optional
        As ``fft2``.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    numpy.ndarray
        The real transform, in the precision of ``x``.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names.
    ImportError
        The library is not installed.
    """
    library = _library(fft_backend)
    if fft_backend == "numpy":
        if n is not None and x.ndim == 2 and axis in (-1, 1):
            out = np.empty((x.shape[0], n), dtype=x.real.dtype)
            return _numpy_lines(library.irfft, x, out, -1, -2, n=n, norm=norm)
        return library.irfft(x, n=n, axis=axis, norm=norm)
    if (
        fft_backend == "pyfftw"
        and n is not None
        and norm == "forward"
        and x.dtype.kind == "c"
        and x.flags.aligned
        and x.shape[axis] == n // 2 + 1
    ):
        import pyfftw

        shape = list(x.shape)
        shape[axis] = n
        out = np.empty(shape, dtype=x.real.dtype)
        pyfftw.FFTW(
            x,
            out,
            axes=(axis,),
            direction="FFTW_BACKWARD",
            flags=_FFTW_FLAGS,
            threads=_fftw_threads(processing_function_threads),
        ).execute()
        return out
    return library.irfft(
        x,
        n=n,
        axis=axis,
        norm=norm,
        overwrite_x=overwrite_x,
        workers=processing_function_threads,
    )


def set_workers(processing_function_threads, *, fft_backend):
    """Context manager: the count of the transforms called inside it without one.

    Parameters
    ----------
    processing_function_threads : int
        Threads; under ``"scipy"`` and ``"pyfftw"`` ``scipy.fft.set_workers``'s
        context, which ``scipy.fft``, pyFFTW's interface and the direct plans read.
        numpy.fft takes no count: under ``"numpy"`` the context changes nothing.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library.

    Returns
    -------
    contextlib.AbstractContextManager
        The context.

    Raises
    ------
    ValueError
        ``fft_backend`` is not one of the three names, or, outside ``"numpy"``, the
        count is ``0`` or below ``-os.cpu_count()``.
    """
    _library(fft_backend)
    if fft_backend == "numpy":
        return contextlib.nullcontext()
    return scipy.fft.set_workers(processing_function_threads)
