"""
Fast CPU kernels (C++ extensions) selected by ``kernels="fast"``.

They are alternatives to the reference extensions, which stay untouched: the
switch in ``astroviper._kernels`` routes a call site's reference entry to the
module here that implements the same entry with the same signature.

Layout, one subdirectory per kernel::

    fast/<kernel>/CMakeLists.txt   astroviper_add_fast_kernel_module(...)
    fast/<kernel>/probe.cpp        compile probe of the features it needs
    fast/<kernel>/include/         headers (reference headers are only read)
    fast/<kernel>/src/             generic sources, plus *_avx2.cpp units
    fast/<kernel>/python/bindings.cpp
    fast/<kernel>/__init__.py      re-exports the entries of the extension,
                                   and bind(entry, *, isa="best")
    fast/common/                   headers shared by the modules: strict_fp.hpp,
                                   which every unit and probe must include (the
                                   floating-point guard), isa.hpp (the
                                   instruction set, chosen per call) and
                                   pyaccept.hpp (a binding's checks that the
                                   reference would run a call as given)

The instruction set is an option of each call: ``bind(entry, isa="generic")``
of a module gives its entry ``entry`` running the baseline routines, and
``isa="best"`` (the default, the module's own entry) the best ones the CPU
supports, which the module's ``ISA`` names. Both give the same bits.

One module here is not an extension: ``grid_ref1.py``, ``grid=ref1``, the
reference gridder at one thread, pure Python, which needs no fast build.

The modules are built only with ``ASTROVIPER_BUILD_FAST_KERNELS=ON`` (the
default on Linux x86_64 and aarch64 with GCC >= 14 or Clang >= 19, and on macOS
arm64 with Apple Clang >= 17), and only by GCC, Clang
or Apple Clang with flags under which strict_fp.hpp compiles, that is flags
that round every floating-point operation as written; each one also needs its
compile probe to pass (``cmake/AstroviperKernels.cmake``). Selecting a kernel
whose module was not built raises ``ImportError`` at its first call.
"""

#: The values of the ``isa`` option of the fast entries.
ISAS = ("best", "generic")


def check_isa(isa):
    """``isa`` if it is a value of the ``isa`` option (``ISAS``).

    Raises
    ------
    ValueError
        For any other value, naming the valid ones (the message of the
        extensions' own check, ``fast/common/isa.hpp``).
    """
    if type(isa) is not str or isa not in ISAS:
        raise ValueError(
            f"isa={isa!r}: expected 'best' (the best instruction set of the CPU) "
            "or 'generic' (the baseline routines)"
        )
    return isa
