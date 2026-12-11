"""The calling thread's floating-point control state, for the tests that run kernels in another state.

Those tests run the kernels in a fresh interpreter whose code (a string) includes :data:`SOURCE`. It defines
``mxcsr(value=None)``, which reads, and with ``value`` first sets, the thread's control word through glibc's
fegetmode / fesetmode, and names the state bits:

==================  =========================  ==========================================
name                x86-64 MXCSR               AArch64 FPCR
==================  =========================  ==========================================
``FLUSH``           FTZ | DAZ (0x8040)         FZ (bit 24): results and operands
``FLUSH_RESULTS``   FTZ (0x8000)               FZ (bit 24)
``FLUSH_INPUTS``    DAZ (0x0040)               None (FIZ needs FEAT_AFP; not every core)
``TOWARD_ZERO``     RC = 3 (0x6000)            RMode = 3 (3 << 22)
``UP``              RC = 2 (0x4000)            RMode = 1 (1 << 22)
==================  =========================  ==========================================

glibc's femode_t holds the x87 control word and MXCSR (at byte 4) on x86-64, and FPCR (at byte 0) on AArch64.
The name ``mxcsr`` is kept from the x86-64-only version of these tests.
"""

import platform
import sys

MACHINE = platform.machine().lower()
X86_64 = MACHINE in ("x86_64", "amd64")
AARCH64 = MACHINE in ("aarch64", "arm64")
#: Whether the control word can be set here (glibc on x86-64 or AArch64).
SUPPORTED = sys.platform.startswith("linux") and (X86_64 or AARCH64)
SKIP_REASON = "sets the floating-point control word through glibc's femode_t (Linux x86-64 or AArch64)"

SOURCE = '''
import ctypes as _ctypes
import platform as _platform

_libm = _ctypes.CDLL("libm.so.6")
_mode = _ctypes.create_string_buffer(16)
if _platform.machine().lower() in ("aarch64", "arm64"):
    _OFFSET = 0  # glibc AArch64 femode_t: FPCR
    _FLAGS = 0  # FPCR holds no exception flags (FPSR does)
    FLUSH, FLUSH_RESULTS, FLUSH_INPUTS = 1 << 24, 1 << 24, None
    TOWARD_ZERO, UP = 3 << 22, 1 << 22
else:
    _OFFSET = 4  # glibc x86-64 femode_t: x87 control word, MXCSR at 4
    _FLAGS = 0x3F  # MXCSR's sticky exception flags (IE, DE, ZE, OE, UE, PE): status, not control
    FLUSH, FLUSH_RESULTS, FLUSH_INPUTS = 0x8040, 0x8000, 0x0040
    TOWARD_ZERO, UP = 0x6000, 0x4000


def mxcsr(value=None):
    """The calling thread's control word (x86-64 MXCSR, AArch64 FPCR); with ``value``, set it first."""
    _libm.fegetmode(_mode)
    if value is not None:
        _mode[_OFFSET:_OFFSET + 4] = int(value).to_bytes(4, "little")
        _libm.fesetmode(_mode)
        _libm.fegetmode(_mode)
    return int.from_bytes(_mode.raw[_OFFSET:_OFFSET + 4], "little")


def with_overflow_trap(word):
    """``word`` with the overflow exception trapping: x86-64 clears OM (0x400); AArch64 sets OFE (bit 10)."""
    return word | (1 << 10) if _OFFSET == 0 else word & ~0x400


def settable(word):
    """Whether this core keeps ``word``'s control bits (AArch64 cores without trapping ignore the trap enables).
    x86-64's MXCSR also holds sticky exception flags, which any arithmetic may set: they are not compared."""
    before = mxcsr()
    kept = (mxcsr(word) & ~_FLAGS) == (word & ~_FLAGS)
    mxcsr(before)
    return kept
'''
