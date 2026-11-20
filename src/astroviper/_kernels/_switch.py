"""
The kernel switch: the ``kernels`` value (its grammar and options), the
registry, the resolution of an entry, the trace, and the
``ASTROVIPER_KERNELS`` hooks (``dispatch``) until they are removed.

Only the standard library is imported here, so that a hooked shim costs no
third-party import, and no AstroVIPER code imports CuPy unless a ``gpu``
kernel runs (third-party packages, zarr among them, may import it themselves).
"""

import functools
import json
import logging
import os
import re
import resource
import socket
import tempfile
import threading
import time
import types
import weakref
from importlib import import_module
from types import MappingProxyType
from typing import NamedTuple

#: Selects the implementation of each kernel (see the package docstring).
ENV = "ASTROVIPER_KERNELS"
#: Directory that receives one JSON line per hooked call when set.
TRACE_ENV = "ASTROVIPER_KERNELS_TRACE"

#: Every implementation name the grammar knows.
IMPLEMENTATIONS = ("ref", "fast", "gpu", "ref1")
#: Kernel names that are planned but not hooked yet; selecting one is an error.
RESERVED = ("grid", "pol", "dft_image", "mtmfs", "vis", "ring", "psf_fit", "pb")

_IMAGING = "astroviper.processing_functions.imaging"

#: Hooked entries of each kernel: the names its shim rebinds.
_ENTRIES = {
    "dft": ("dft_predict",),
    "hogbom": ("clean_cube", "clean_cube_many_threads"),
    "asp": ("clean", "clean_cube"),
    "fft": ("ifft_uv_to_lm", "fft_lm_to_uv"),
}
#: Kernels whose reference entries are Python functions of the module that
#: hooks them, which is then their shim (the others' shims are the packages of
#: their reference extensions): when hooked, the module holds the wrappers, and
#: their reference is the function that dispatch() recorded (see impl()).
_SELF_HOOKED = ("fft",)

#: Valid (kernel, implementation) pairs: the module that provides the kernel's
#: entries under the same names and signatures. A static table, extended as
#: each implementation lands; availability is checked at the first call.
_REGISTRY = {
    "dft": {
        "ref": f"{_IMAGING}.gridders.direct_fourier_transform_cpp"
        "._direct_fourier_transform_ext",
        "fast": "astroviper._kernels.fast.dft",
    },
    "hogbom": {
        "ref": f"{_IMAGING}.deconvolvers.hogbom._hogbom_ext",
        "fast": "astroviper._kernels.fast.hogbom",
        "gpu": "astroviper._kernels.gpu.hogbom",
    },
    "asp": {
        "ref": f"{_IMAGING}.deconvolvers.aspclean._aspclean_ext",
        "fast": "astroviper._kernels.fast.aspclean",
    },
    "fft": {
        "ref": f"{_IMAGING}.fft_normalize_anti_alias_gridder",
        "gpu": "astroviper._kernels.gpu.fft",
    },
}

#: The unit of ``kernels["gpu_min_size"][kernel]`` for each kernel with a
#: ``gpu`` implementation: its calls below that size run on the CPU.
GPU_MIN_SIZE_UNITS = {
    "hogbom": "pixels a plane searches",
    "fft": "pixels per plane",
}
#: The keys of the dict form of ``kernels``.
KEYS = ("gpu_memory_limit", "gpu_min_size", "selection", "trace")

_logger = logging.getLogger("astroviper.kernels")
# Guards the bookkeeping below; never held across an import or a kernel call.
_lock = threading.Lock()
_resolved = {}  # (kernel, entry, impl) -> callable
_logged = set()  # (kernel, impl) announced on the logger
_traced = set()  # (kernel, entry, impl) that wrote a trace line
_trace_failed = set()  # trace directories whose write failure was logged
_reported = threading.local()  # .value = (kernel, path): see report_path()
_wrappers = weakref.WeakSet()  # the wrappers that dispatch() and wrap() made
_originals = {}  # (kernel, entry) -> a _SELF_HOOKED module's own function
_choices = {}  # cache key of a kernels value -> its KernelChoice
_plans = {}  # (cache key, kernel, entry) -> (impl, its options, traced wrapper)
_CACHE_MAX = 256  # entries kept by each of the two caches above


def _names(names):
    return ", ".join(sorted(names))


def _own(kernel, entry, function):
    """Whether ``function`` is the function ``entry`` that the reference
    module of ``kernel``, a ``_SELF_HOOKED`` kernel, defines: not a wrapper,
    nor a replacement of the module's attribute (such as a test's spy)."""
    return (
        type(function) is types.FunctionType
        and function.__name__ == entry
        and function.__globals__.get("__name__") == _REGISTRY[kernel]["ref"]
    )


@functools.lru_cache(maxsize=8)
def parse(value):
    """Selection made by an ``ASTROVIPER_KERNELS`` value.

    Parameters
    ----------
    value : str
        Comma-separated tokens, case-insensitive, whitespace ignored. A bare
        ``<impl>`` (or ``*=<impl>``) selects ``<impl>`` for every kernel that
        has it; ``<kernel>=<impl>`` selects it for one kernel. Later tokens
        win. ``""`` selects the reference everywhere.

    Returns
    -------
    MappingProxyType
        Read-only ``{kernel: impl}`` over every registered kernel; kernels no
        token names stay ``"ref"``.

    Raises
    ------
    ValueError
        Naming the valid options, for a malformed token, a ``:variant``
        suffix, an unknown or reserved kernel, an unknown implementation, or a
        pair that is not registered.
    """
    selection = dict.fromkeys(_REGISTRY, "ref")
    if not value:
        return MappingProxyType(selection)

    def error(token, reason):
        return ValueError(f"{ENV}={value!r}, token {token!r}: {reason}")

    for raw in value.split(","):
        token = "".join(raw.split()).lower()
        if ":" in token:
            raise error(token, "variants (':...') are not supported")
        kernel, equals, name = token.rpartition("=")
        if not name or "=" in kernel or (equals and not kernel):
            raise error(token, "expected '<impl>' or '<kernel>=<impl>'")
        if name not in IMPLEMENTATIONS:
            raise error(
                token,
                f"unknown implementation {name!r}; "
                f"implementations: {_names(IMPLEMENTATIONS)}",
            )
        if kernel in ("", "*"):
            kernels = [k for k, impls in _REGISTRY.items() if name in impls]
            if not kernels:
                raise error(token, f"no kernel implements {name!r} yet")
        elif kernel in RESERVED:
            raise error(token, f"kernel {kernel!r} is reserved, not implemented yet")
        elif kernel not in _REGISTRY:
            raise error(
                token, f"unknown kernel {kernel!r}; kernels: {_names(_REGISTRY)}"
            )
        elif name not in _REGISTRY[kernel]:
            raise error(
                token,
                f"{kernel!r} has no implementation {name!r}; "
                f"its implementations: {_names(_REGISTRY[kernel])}",
            )
        else:
            kernels = [kernel]
        selection.update(dict.fromkeys(kernels, name))
    return MappingProxyType(selection)


def selected():
    """Selection ``{kernel: impl}`` that ``ASTROVIPER_KERNELS`` makes now."""
    return parse(os.environ.get(ENV, ""))


#: A token of a selection: ``<impl>`` or ``<kernel>=<impl>``, lowercase.
_TOKEN = re.compile(r"(?:[a-z][a-z0-9_]*=)?[a-z][a-z0-9_]*")
#: A percentage of the device memory: ``"<p>%"``.
_PERCENT = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?%")


class KernelChoice(NamedTuple):
    """The validated choice that a ``kernels`` value makes (see
    :func:`parse_kernels`). Read-only."""

    #: ``{kernel: impl}`` over every registered kernel.
    selection: MappingProxyType
    #: The kernels that the selection's ``<kernel>=<impl>`` tokens name.
    named: tuple
    #: ``{kernel: int}``: the floors the value gives (the other kernels keep
    #: their module's default).
    gpu_min_size: MappingProxyType
    #: ``None``, a byte count or a percentage string, as the value gives it.
    gpu_memory_limit: int | str | None
    #: The trace directory, or None.
    trace: str | None


def _parse_selection(value, label):
    """``(selection, named)`` of the selection string ``value`` (the strict
    grammar of the package docstring); ``label`` names it in the errors."""
    if value == "":
        raise ValueError(
            f"{label}='': expected a selection such as 'fast' "
            "(None selects the reference kernels)"
        )
    selection = dict.fromkeys(_REGISTRY, "ref")
    named = []
    for position, token in enumerate(value.split(",")):

        def error(reason, token=token):
            return ValueError(f"{label}={value!r}, token {token!r}: {reason}")

        if not _TOKEN.fullmatch(token):
            raise error(
                "expected '<impl>' or '<kernel>=<impl>', lowercase, without spaces"
            )
        kernel, _, name = token.rpartition("=")
        if name not in IMPLEMENTATIONS:
            raise error(
                f"unknown implementation {name!r}; "
                f"implementations: {_names(IMPLEMENTATIONS)}"
            )
        if not kernel:
            if position:
                raise error("a bare implementation must be the first token")
            kernels = [k for k, impls in _REGISTRY.items() if name in impls]
            if not kernels:
                raise error(f"no kernel implements {name!r} yet")
        elif kernel in RESERVED:
            raise error(f"kernel {kernel!r} is reserved, not implemented yet")
        elif kernel not in _REGISTRY:
            raise error(f"unknown kernel {kernel!r}; kernels: {_names(_REGISTRY)}")
        elif name not in _REGISTRY[kernel]:
            raise error(
                f"{kernel!r} has no implementation {name!r}; "
                f"its implementations: {_names(_REGISTRY[kernel])}"
            )
        elif kernel in named:
            raise ValueError(f"{label}={value!r}: kernel {kernel!r} is named twice")
        else:
            named.append(kernel)
            kernels = [kernel]
        selection.update(dict.fromkeys(kernels, name))
    return MappingProxyType(selection), tuple(named)


def memory_limit(value, label):
    """The device memory limit that ``value`` sets: ``None`` (no limit),
    ``("bytes", n)`` or ``("fraction", f)`` (of the device's memory).

    ``value`` is ``None``, a byte count ``> 0`` (an int) or ``"<p>%"`` with
    ``0 < p <= 100``; ``label`` names it in the errors (``TypeError`` for
    another type, ``ValueError`` for another value)."""
    if value is None:
        return None
    if type(value) is bool or not isinstance(value, (int, str)):
        raise TypeError(
            f"{label} must be None, an int or a str, not {type(value).__name__}"
        )
    if isinstance(value, int):
        if value > 0:
            return ("bytes", int(value))
    elif _PERCENT.fullmatch(value) and 0.0 < float(value[:-1]) <= 100.0:
        return ("fraction", float(value[:-1]) / 100.0)
    raise ValueError(
        f"{label}={value!r}: expected a byte count > 0 (such as 6442450944) "
        "or a percentage of the device memory (such as '25%')"
    )


def _parse(kernels):
    """The KernelChoice of ``kernels`` (a str or a dict), uncached."""
    if isinstance(kernels, str):
        selection, named = _parse_selection(kernels, "kernels")
        return KernelChoice(selection, named, MappingProxyType({}), None, None)
    if not isinstance(kernels, dict):
        raise TypeError(
            f"kernels must be None, a str or a dict, not {type(kernels).__name__}"
        )
    unknown = [key for key in kernels if key not in KEYS]
    if unknown:
        raise ValueError(f"kernels: unknown key {unknown[0]!r}; keys: {_names(KEYS)}")
    value = kernels.get("selection", "ref")
    if not isinstance(value, str):
        raise TypeError(
            f"kernels['selection'] must be a str, not {type(value).__name__}"
        )
    selection, named = _parse_selection(value, "kernels['selection']")
    floors = kernels.get("gpu_min_size", {})
    if not isinstance(floors, dict):
        raise TypeError(
            "kernels['gpu_min_size'] must be a dict {kernel: int}, "
            f"not {type(floors).__name__}"
        )
    with_gpu = [k for k, impls in _REGISTRY.items() if "gpu" in impls]
    for kernel, floor in floors.items():
        if kernel not in with_gpu:
            raise ValueError(
                f"kernels['gpu_min_size']: kernel {kernel!r} has no gpu "
                f"implementation; kernels with one: {_names(with_gpu)}"
            )
        expected = (
            f"kernels['gpu_min_size'][{kernel!r}]={floor!r}: expected an integer >= 0"
        )
        if type(floor) is bool or not isinstance(floor, int):
            raise TypeError(f"{expected}, not {type(floor).__name__}")
        if floor < 0:
            raise ValueError(expected)
    limit = kernels.get("gpu_memory_limit")
    memory_limit(limit, "kernels['gpu_memory_limit']")
    trace = kernels.get("trace")
    if trace is not None and not isinstance(trace, str):
        raise TypeError(
            f"kernels['trace'] must be None or a str, not {type(trace).__name__}"
        )
    if trace == "":
        raise ValueError("kernels['trace']='': expected a directory path")
    floors = MappingProxyType({k: int(v) for k, v in floors.items()})
    return KernelChoice(selection, named, floors, limit, trace)


def _key(kernels):
    """The cache key of a ``kernels`` value: the string itself, or the dict's
    canonical JSON; None when it has none (an invalid value)."""
    if isinstance(kernels, str):
        return str(kernels)
    if isinstance(kernels, dict):
        try:
            return ("dict", json.dumps(kernels, sort_keys=True))
        except (TypeError, ValueError):
            return None
    return None


def _cache(cache, key, value):
    with _lock:
        if len(cache) >= _CACHE_MAX:
            cache.clear()
        return cache.setdefault(key, value)


def parse_kernels(kernels):
    """The validated kernel choice of a ``kernels`` value (not None).

    Parameters
    ----------
    kernels : str or dict
        A selection string or the dict form (see the package docstring).

    Returns
    -------
    KernelChoice
        Read-only record: ``selection`` (``{kernel: impl}`` over every
        registered kernel), ``named`` (the kernels the tokens name),
        ``gpu_min_size`` (``{kernel: int}``, overrides only),
        ``gpu_memory_limit`` (``None``, a byte count or a percentage string,
        as given) and ``trace`` (``str`` or ``None``). Cached per distinct
        value; the caller's dict is not modified.

    Raises
    ------
    TypeError, ValueError
        As listed in the package docstring; every message names ``kernels``.
    """
    key = _key(kernels)
    choice = _choices.get(key) if key is not None else None
    if choice is None:
        if kernels is None:
            raise TypeError(
                "kernels=None selects the reference kernels and is not parsed: "
                "parse_kernels takes a str or a dict"
            )
        choice = _parse(kernels)
        if key is not None:
            choice = _cache(_choices, key, choice)
    return choice


def _options(choice, kernel, name):
    """The options of ``choice`` that apply to implementation ``name`` of
    ``kernel``: ``gpu_min_size`` and ``gpu_memory_limit`` for ``gpu``, without
    the ones it does not give."""
    if name != "gpu":
        return {}
    options = {
        "gpu_min_size": choice.gpu_min_size.get(kernel),
        "gpu_memory_limit": choice.gpu_memory_limit,
    }
    return {k: v for k, v in options.items() if v is not None}


def _target(kernel, entry, name, options):
    """``impl(kernel, entry, name, **options)``, whose ``ImportError`` for a
    module that is not built names ``kernels``."""
    try:
        return impl(kernel, entry, name, **options)
    except ImportError as e:
        module_name = _REGISTRY[kernel][name]
        if e.name != module_name or not str(e).startswith(f"{kernel}={name}: "):
            raise
        raise ImportError(f"kernels: {e}", name=module_name) from e.__cause__


def resolve(kernels, kernel, entry):
    """The function that runs ``entry`` of ``kernel`` as ``kernels`` selects.

    Called by the processing functions at their kernel call sites, and only
    when ``kernels`` is not None, so that the default path imports nothing
    from this package. Returns the selected implementation's entry with the
    reference's signature, bound to the options that apply to it
    (``gpu_min_size`` and ``gpu_memory_limit`` for ``gpu``), wrapped to append
    one trace line per call when ``trace`` is set; for ``"ref"`` without a
    trace, the reference entry itself. Validated and cached per ``(kernels,
    kernel, entry)``.

    Raises
    ------
    TypeError, ValueError
        An invalid ``kernels`` (see :func:`parse_kernels`), or an ``entry``
        that is not one of ``kernel``.
    ImportError
        The selected implementation is not built.
    """
    return _resolve(_key(kernels), kernels, kernel, entry)


def _resolve(key, kernels, kernel, entry):
    plan = _plans.get((key, kernel, entry)) if key is not None else None
    if plan is None:
        choice = parse_kernels(kernels)
        if entry not in _ENTRIES.get(kernel, ()):
            raise ValueError(f"{entry!r} is not a hooked entry of kernel {kernel!r}")
        name = choice.selection[kernel]
        options = _options(choice, kernel, name)
        _target(kernel, entry, name, options)  # an ImportError now, not at a call
        traced = None
        if choice.trace is not None:
            traced = _tracing(choice.trace, kernel, entry, name, options)
        plan = (name, options, traced)
        if key is not None:
            plan = _cache(_plans, (key, kernel, entry), plan)
    name, options, traced = plan
    return traced if traced is not None else _target(kernel, entry, name, options)


def _tracing(trace_dir, kernel, entry, name, options):
    """A function that runs the entry of ``resolve`` and traces each call."""

    def traced(*args, **kwargs):
        target = _target(kernel, entry, name, options)
        return _call_traced(
            trace_dir, kernel, entry, name, target, args, kwargs, "kernels['trace']"
        )

    return traced


def kernels_argument(text):
    """The ``kernels`` value that a command-line argument gives: the dict
    form when ``text`` is a JSON object (it starts with ``{``), else the
    selection string itself. ``ValueError`` for invalid JSON."""
    if not text.startswith("{"):
        return text
    try:
        return json.loads(text)
    except ValueError as e:
        raise ValueError(f"kernels={text!r}: not a JSON object: {e}") from e


def _check_trace_dir(trace_dir):
    """Raise ``OSError`` unless a trace file can be created in ``trace_dir``."""
    os.makedirs(trace_dir, exist_ok=True)
    with tempfile.TemporaryFile(dir=trace_dir, prefix="kernels-check-"):
        pass


def check(kernels):
    """Validate ``kernels`` and get what it selects ready, before a long run.

    Imports every selected implementation (with its options), runs its
    module's ``check_environment()`` where it has one (``gpu``: CuPy, NVRTC,
    the CUDA headers, cuFFT for ``fft``; no device is touched) and checks that
    a trace file can be created in ``trace``. ``config_check`` and
    ``python -m astroviper._kernels --check KERNELS`` call it.

    Returns
    -------
    KernelChoice
        As :func:`parse_kernels` returns it.

    Raises
    ------
    TypeError, ValueError
        An invalid ``kernels``; ``ValueError`` also for an invalid setting
        that a module checks.
    ImportError
        A selected implementation is not built.
    RuntimeError
        A selected implementation cannot run here (for ``gpu``: CuPy, NVRTC,
        the CUDA headers or cuFFT is missing).
    OSError
        The trace directory cannot be written.
    """
    choice = parse_kernels(kernels)
    for kernel, name in choice.selection.items():
        options = _options(choice, kernel, name)
        for entry in _ENTRIES[kernel]:
            _target(kernel, entry, name, options)
        module = import_module(_REGISTRY[kernel][name])
        try:
            getattr(module, "check_environment", lambda: None)()
        except RuntimeError as e:
            raise RuntimeError(f"kernels: {kernel}={name}: {e}") from e
        except ValueError as e:
            raise ValueError(f"kernels: {kernel}={name}: {e}") from e
    if choice.trace is not None:
        try:
            _check_trace_dir(choice.trace)
        except OSError as e:
            raise OSError(
                f"kernels['trace']={choice.trace!r}: cannot write a trace file "
                f"there: {e}"
            ) from e
    return choice


def wrap(kernels, kernel, function):
    """A wrapper of ``function``, a reference entry of ``kernel``, that runs at
    each call the implementation that ``kernels`` selects (:func:`resolve`).

    For the test plugin, which rebinds the reference entries with it. The
    wrapper is named like the shim attribute (``__module__`` = the shim,
    ``__name__`` = ``__qualname__`` = the entry), so that Dask pickles it by
    reference, with the entry's ``__doc__`` and ``__wrapped__`` =
    ``function``. ``kernels`` is validated now and copied, so that a later
    change of the caller's dict changes nothing. For a ``_SELF_HOOKED``
    kernel, the module's own function is recorded as its ``ref`` entry (see
    :func:`impl`)."""
    entry = function.__name__
    if entry not in _ENTRIES.get(kernel, ()):
        raise ValueError(f"{entry!r} is not a hooked entry of kernel {kernel!r}")
    parse_kernels(kernels)
    if isinstance(kernels, dict):
        kernels = {k: dict(v) if isinstance(v, dict) else v for k, v in kernels.items()}
    key = _key(kernels)
    _record_original(kernel, entry, function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return _resolve(key, kernels, kernel, entry)(*args, **kwargs)

    return _as_shim_attribute(wrapper, kernel, entry)


def _record_original(kernel, entry, function):
    """Record ``function`` as the ``ref`` entry of a ``_SELF_HOOKED`` kernel
    when it is the function its module defines."""
    if kernel in _SELF_HOOKED and _own(kernel, entry, function):
        with _lock:  # the latest definition (a reloaded module's) wins
            _originals[(kernel, entry)] = function
            _resolved.pop((kernel, entry, "ref"), None)


def _as_shim_attribute(wrapper, kernel, entry):
    """``wrapper``, named like the shim attribute it replaces."""
    # The shim's names, so that pickling by reference (Dask) finds the wrapper
    # (a pybind11 entry's own __qualname__ is not an attribute path).
    reference = _REGISTRY[kernel]["ref"]
    wrapper.__module__ = (
        reference if kernel in _SELF_HOOKED else reference.rpartition(".")[0]
    )
    wrapper.__qualname__ = entry
    _wrappers.add(wrapper)
    return wrapper


def _bind(kernel, name, module, entry, options):
    """``module.bind(entry, **options)``, or ``TypeError`` for an option that
    the implementation does not take, naming those it takes."""
    bind = getattr(module, "bind", None)
    takes = sorted(getattr(bind, "__kwdefaults__", None) or ())
    unknown = [option for option in options if option not in takes]
    if unknown:
        its = f"its options: {_names(takes)}" if takes else "it takes none"
        raise TypeError(f"{kernel}={name} has no option {unknown[0]!r}; {its}")
    return bind(entry, **options)


def impl(kernel, entry, name, **options):
    """Entry ``entry`` of implementation ``name`` of ``kernel``.

    The direct API for tests and benchmarks, which works whether or not the
    shims are hooked. Raises ``ValueError`` for an unregistered combination
    and ``ImportError`` when the implementation's module is not available.

    ``options`` are the implementation's documented keyword options, passed
    to its module's ``bind(entry, **options)``: ``gpu_min_size`` and
    ``gpu_memory_limit`` for every ``gpu`` implementation, ``isa`` (``"best"``
    or ``"generic"``) for every ``fast`` one. An option the implementation
    does not take raises ``TypeError`` naming those it takes. The result is
    cached per ``(kernel, entry, name)`` and options (options of a value that
    cannot be hashed are not cached); without options it is the module's
    attribute.

    The ``ref`` entry of a ``_SELF_HOOKED`` kernel is the function its module
    defines, as :func:`dispatch` or :func:`wrap` recorded it when the module's
    entry was hooked, so it does not depend on what the module's attribute
    holds at the first call (a test may have replaced it). Without a record
    (the module is not hooked) it is the module's attribute, or the function
    that a wrapper there wraps; a replacement of it is returned but not kept.
    """
    key = (kernel, entry, name)
    if options:
        key += (tuple(sorted(options.items())),)
        try:
            hash(key)
        except TypeError:
            key = None
    function = _resolved.get(key) if key is not None else None
    if function is not None:
        return function
    if entry not in _ENTRIES.get(kernel, ()):
        raise ValueError(f"{entry!r} is not a hooked entry of kernel {kernel!r}")
    module_name = _REGISTRY[kernel].get(name)
    if module_name is None:
        raise ValueError(f"{kernel!r} has no implementation {name!r}")
    # Outside _lock: the import system serialises the import of each module,
    # and an implementation module may itself call impl() while it imports.
    try:
        module = import_module(module_name)
    except ImportError as e:
        # The module, or the compiled extension of a package (a submodule
        # that cannot be found), was not built; other errors stay as they are.
        missing_extension = isinstance(e, ModuleNotFoundError) and (
            e.name or ""
        ).startswith(module_name + ".")
        if e.name != module_name and not missing_extension:
            raise
        raise ImportError(
            f"{kernel}={name}: module {module_name} is not available "
            "(not built, or skipped at configure time for the compiler, its "
            "floating-point flags or the module's compile probe; see the build's "
            "'AstroVIPER: skipping' messages)",
            name=module_name,
        ) from e
    keep = key is not None
    if options:
        function = _bind(kernel, name, module, entry, options)
    elif kernel in _SELF_HOOKED and name == "ref":
        function = _originals.get((kernel, entry))
        if function is None:
            function = getattr(module, entry)
            if function in _wrappers:  # one whose function dispatch() did not record
                function = function.__wrapped__
            keep = _own(kernel, entry, function)
    else:
        function = getattr(module, entry)
    with _lock:
        if keep:
            function = _resolved.setdefault(key, function)
        announce = (kernel, name) not in _logged
        _logged.add((kernel, name))
    if announce:
        isa = getattr(module, "ISA", None)
        _logger.info(
            "kernel %s=%s from %s%s",
            kernel,
            name,
            module_name,
            f" (ISA {isa})" if isa else "",
        )
    return function


def dispatch(kernel, function):
    """Wrap a hooked reference entry so that each call runs the selection.

    Called by the shim hooks at import, and only when ``ASTROVIPER_KERNELS``
    is set and non-empty. The value is validated now, so a typo fails at the
    first shim import. Each call re-reads the variable (the parse is cached),
    so a process can switch between calls.

    Parameters
    ----------
    kernel : str
        Registered kernel name.
    function : callable
        The reference entry the shim imported from its extension (for a
        ``_SELF_HOOKED`` kernel, the function its module defines, which is
        recorded as the kernel's ``ref`` entry: see :func:`impl`).

    Returns
    -------
    callable
        A wrapper named like the shim attribute (``__module__`` = the shim,
        ``__name__`` = ``__qualname__`` = the entry), with the entry's
        ``__doc__`` and ``__wrapped__`` = ``function``.
    """
    entry = function.__name__
    if entry not in _ENTRIES.get(kernel, ()):
        raise ValueError(f"{entry!r} is not a hooked entry of kernel {kernel!r}")
    selected()
    _record_original(kernel, entry, function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        name = selected()[kernel]
        target = impl(kernel, entry, name)
        trace_dir = os.environ.get(TRACE_ENV)
        if not trace_dir:
            return target(*args, **kwargs)
        return _call_traced(trace_dir, kernel, entry, name, target, args, kwargs)

    return _as_shim_attribute(wrapper, kernel, entry)


def report_path(kernel, path, **fields):
    """Report the path that the running call of a hooked entry of ``kernel`` takes.

    For implementations with more than one path, such as ``dft=fast`` (``"S"``
    or ``"declined"``): called once per call, once the path is known and before
    the part that may raise for the call's arguments (the reference's run of a
    declined call), so that the call's trace line has this ``path`` instead of
    the implementation's name. A call that raises before it reports is traced
    with the implementation's name and the error. The report is kept per
    thread and belongs to the innermost traced call, if that call is of
    ``kernel``: the trace clears it before each call and restores the
    enclosing call's afterwards, so a report never reaches another call, a
    call of another kernel or another thread. Outside a traced call it has no
    effect. ``fields`` (JSON values, such as a ``gpu`` call's ``device_s``)
    join the trace line after the switch's own keys, which they cannot
    replace; a later report of the same call replaces an earlier one.
    """
    _reported.value = (kernel, path, fields)


def _arrays(args, kwargs):
    """``{argument: array}`` for the array arguments (positional by index), not
    the classes among them (a NumPy scalar type, such as a ``complex_dtype``,
    has ``shape`` and ``dtype`` attributes too)."""
    named = {str(i): a for i, a in enumerate(args)} | kwargs
    return {
        k: a
        for k, a in named.items()
        if not isinstance(a, type) and hasattr(a, "shape") and hasattr(a, "dtype")
    }


def _cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _call_traced(trace_dir, kernel, entry, name, target, args, kwargs, label=TRACE_ENV):
    """Run ``target`` and append its trace line to ``<trace_dir>``.

    The call's result or exception is returned or raised unchanged: a trace
    line that cannot be written is logged once per directory and dropped
    (the warning names the directory as ``label``, the setting that gave it).
    ``path`` is the path the implementation reported (``report_path``), else
    its name. ``error`` is the type name of the exception the call raised, or
    ``None``. ``rusage_cpu_s`` is the process-wide CPU time of the call
    (``cpu_scope="process"``: it includes the C++ worker threads, and any
    other thread running meanwhile). ``t_end`` is ``t_start + wall_s``: one
    monotonic interval, anchored at the epoch time of the call's start.
    """
    error = None
    enclosing = getattr(_reported, "value", None)
    _reported.value = None
    cpu0, t0, p0 = _cpu_seconds(), time.time(), time.perf_counter()
    try:
        return target(*args, **kwargs)
    except BaseException as e:
        error = type(e).__name__
        raise
    finally:
        wall, cpu = time.perf_counter() - p0, _cpu_seconds() - cpu0
        reported, _reported.value = _reported.value, enclosing
        if not (reported and reported[0] == kernel):
            reported = (kernel, name, {})
        path, fields = reported[1:]
        try:
            arrays = _arrays(args, kwargs)
            with _lock:
                first = (kernel, entry, name) not in _traced
                _traced.add((kernel, entry, name))
            host, pid = socket.gethostname(), os.getpid()
            record = {
                "kernel": kernel,
                "entry": entry,
                "impl": name,
                "path": path,
                "error": error,
                "t_start": t0,
                "t_end": t0 + wall,
                "wall_s": wall,
                "rusage_cpu_s": cpu,
                "cpu_scope": "process",
                "first_call": first,
                "host": host,
                "pid": pid,
                "thread": threading.get_ident(),
                "shapes": {k: list(a.shape) for k, a in arrays.items()},
                "dtypes": {k: str(a.dtype) for k, a in arrays.items()},
            }
            record |= {k: v for k, v in fields.items() if k not in record}
            line = json.dumps(record) + "\n"
            os.makedirs(trace_dir, exist_ok=True)
            path = os.path.join(trace_dir, f"kernels-{host}-{pid}.jsonl")
            with _lock, open(path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as e:  # never let the trace change the call's outcome
            with _lock:
                report = trace_dir not in _trace_failed
                _trace_failed.add(trace_dir)
            if report:
                _logger.warning(
                    "%s=%s: cannot write trace lines (%s: %s); "
                    "the kernel calls are not traced",
                    label,
                    trace_dir,
                    type(e).__name__,
                    e,
                )
