"""The PTX audit of the exact GPU kernels (grid, dft, asp; INTEGRATION.md P7).

From ``test_hogbom_gpu``'s check of its generated code (``NOT_EXACT``), as one
helper: :func:`module_ptx` compiles ``cuda/<name>.cu`` (with its prelude) to
PTX as CuPy compiles it, by NVRTC with our options and CuPy's own
(``-ftz=true``), for an architecture, with no device; :func:`violations` lists
what makes the PTX inexact. Without CuPy or NVRTC the tests that use them skip.

An exact kernel's PTX has no ``.ftz``; no float instruction that is fused,
approximate or of unfixed NaN or subnormal results (:data:`NOT_EXACT`: the
source does ``|x|`` and the like on the bits) unless a kernel allows it by its
full text (such as ``div.rn.f64``, the correctly rounded division); every
float add, subtract and multiply rounds to nearest (``.rn``); and, for a
kernel that names them, only the float conversions it allows (such as
``cvt.rn.f32.f64``). Each statement is checked (:func:`statements`): NVRTC
copies inline asm into the PTX as written, so a brace-scoped block such as
the prelude's ``{ .reg .pred q; setp.gt.f32 ...; selp.u32 ...; }``, or a
line of several statements, is checked statement by statement.
"""

import importlib.resources
import re

import pytest

from astroviper._kernels.gpu import _runtime

#: NVRTC 13's oldest architecture, an RTX 3090's, and two of the newest (whose
#: back end turns integer tests of a number's bits into float ones).
ARCHS = (75, 86, 100, 120)
#: Float operations that are fused or approximate, or whose NaN or subnormal
#: results PTX does not fix (``test_hogbom_gpu.NOT_EXACT``).
NOT_EXACT = ("fma", "mad", "div", "rcp", "sqrt", "rsqrt", "ex2", "lg2", "sin", "cos")
NOT_EXACT += ("abs", "neg", "min", "max")
#: The options CuPy adds to ours when it compiles a RawModule.
CUPY_OPTIONS = ("-ftz=true", "--device-as-default-execution-space")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
#: What ends a PTX statement. Inline asm keeps its text as written, so one
#: line may hold a brace-scoped block or several statements.
_STATEMENT_END = re.compile(r"[;{}\n]")
#: A statement's instruction, after an optional label and predicate guard.
_INSTRUCTION = re.compile(r"(?:[$%\w]+:\s*)?(?:@!?[$%\w]+\s+)?([a-z][\w.]*)(?:\s|$)")
_FLOAT = re.compile(r"\.f(16|32|64)\b")


def nvrtc():
    """CuPy's NVRTC binding; skips the test without CuPy or NVRTC."""
    cp = pytest.importorskip("cupy", reason="no CuPy")
    try:
        cp.cuda.nvrtc.getVersion()
    except Exception as e:  # cuda.pathfinder's DynamicLibNotFoundError
        pytest.skip(f"no NVRTC: {e}")
    return cp.cuda.nvrtc


def compile_ptx(source, filename, name_expressions, arch):
    """The PTX of ``source`` for ``compute_<arch>``, its kernels
    ``name_expressions``, compiled by NVRTC with the options CuPy gives a
    RawModule of ours (``_runtime.OPTIONS`` and :data:`CUPY_OPTIONS`)."""
    binding = nvrtc()
    program = binding.createProgram(source, filename, [], [])
    try:
        for name in name_expressions:
            binding.addNameExpression(program, name)
        options = (*_runtime.OPTIONS, *CUPY_OPTIONS, f"-arch=compute_{arch}")
        binding.compileProgram(program, options)
        ptx = binding.getPTX(program)
    finally:
        binding.destroyProgram(program)
    return ptx.decode() if isinstance(ptx, bytes) else ptx


def module_ptx(name, name_expressions, arch, prelude=None):
    """The PTX of ``cuda/<name>.cu`` as ``Device.module`` compiles it (after
    ``prelude``, see ``_runtime.module_source``)."""
    source = _runtime.module_source(name, prelude)
    return compile_ptx(source, f"{name}.cu", name_expressions, arch)


def statements(ptx):
    """The statements of ``ptx``, comments removed: its text split at every
    ``;``, ``{``, ``}`` and line end, so that each statement of a
    brace-scoped inline-asm block, and the second statement of a line, is
    one."""
    pieces = _STATEMENT_END.split(_COMMENT.sub(" ", ptx))
    return [piece.strip() for piece in pieces if piece.strip()]


def float_ops(ptx):
    """The float instructions of ``ptx`` (an operand type ``.f16``, ``.f32``
    or ``.f64``), one per statement (:func:`statements`), each split at its
    dots: ``["add", "rn", "f32"]``."""
    ops = []
    for statement in statements(ptx):
        match = _INSTRUCTION.match(statement)
        if match and _FLOAT.search(match.group(1)):
            ops.append(match.group(1).split("."))
    return ops


def with_prelude(source, filename, prelude="exact_fp.cuh"):
    """``source`` after the prelude (a header of ``cuda/``, or a tuple of them
    in order), composed as ``_runtime.module_source`` composes a file of
    ``cuda/`` (``test_gpu_runtime_rules`` checks that)."""
    cuda = importlib.resources.files("astroviper._kernels.gpu").joinpath("cuda")
    headers = prelude if isinstance(prelude, tuple) else (prelude,)
    header = "".join(cuda.joinpath(h).read_text(encoding="utf-8") for h in headers)
    return f'{header}#line 1 "{filename}"\n{source}'


#: A kernel that calls every helper of the prelude (``cuda/exact_fp.cuh``):
#: per element ``i``, from the floats ``f[3i:3i+3]`` = (a, b, c) and the
#: doubles ``d[3i:3i+3]`` = (x, y, z), it writes ``yf[5i:5i+5]`` = a + b, a * b,
#: a - b * c, float(x), |a|; ``yd[5i:5i+5]`` = x + y, x * y, x - y * z,
#: double(a), |x|; and the bits of ``flags[i]``: finite (a, x), not +-0
#: (a, x), a > b, a < b, a <= b, x > y, x < y, x <= y, order key 0 (a, x).
PRELUDE_PROBE = """
__global__ void exact_fp_probe(const float* f, const double* d, float* yf, double* yd,
                               unsigned int* flags, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = f[3 * i], b = f[3 * i + 1], c = f[3 * i + 2];
    const double x = d[3 * i], y = d[3 * i + 1], z = d[3 * i + 2];
    yf[5 * i + 0] = add_rn(a, b);
    yf[5 * i + 1] = mul_rn(a, b);
    yf[5 * i + 2] = sub_mul_rn(a, b, c);
    yf[5 * i + 3] = from_f64<float>(x);
    yf[5 * i + 4] = abs_t(a);
    yd[5 * i + 0] = add_rn(x, y);
    yd[5 * i + 1] = mul_rn(x, y);
    yd[5 * i + 2] = sub_mul_rn(x, y, z);
    yd[5 * i + 3] = to_f64(a);
    yd[5 * i + 4] = abs_t(x);
    flags[i] = (unsigned int)finite_t(a) | (unsigned int)finite_t(x) << 1
             | (unsigned int)nonzero_t(a) << 2 | (unsigned int)nonzero_t(x) << 3
             | (unsigned int)gt(a, b) << 4 | (unsigned int)lt(a, b) << 5 | (unsigned int)le(a, b) << 6
             | (unsigned int)gt(x, y) << 7 | (unsigned int)lt(x, y) << 8 | (unsigned int)le(x, y) << 9
             | (unsigned int)(key_t(a) == 0) << 10 | (unsigned int)(key_t(x) == 0) << 11;
}
"""
#: The probe's float conversions: double(a) and the rounding float(x).
PRELUDE_PROBE_CVT = ("cvt.f64.f32", "cvt.rn.f32.f64")

#: The preludes of the exact direct Fourier transform kernels, in order.
DFT_PRELUDES = ("exact_fp.cuh", "dft_phasor.cuh")
#: A kernel that calls every routine of ``cuda/dft_phasor.cuh`` after
#: :data:`DFT_PRELUDES`: for ``i < n_t``, ``cs[4i:4i+4]`` = the cosine and
#: sine of the turns ``t[i]`` by G1 (``cos_sin<1>``), then by G2
#: (``cos_sin<2>``); for ``i < n_p``, ``p[3i:3i+3]`` = ``dmul_emu(a[i], b[i])``,
#: ``mulx<true>`` and ``mulx<false>`` (``__dmul_rn``) of the same operands,
#: and ``emulated[i]`` the branch the first two took (bit 0 ``dmul_emu``'s,
#: bit 1 ``mulx<true>``'s: set where the integer pipe formed the product). It
#: has no float conversion.
DFT_PHASOR_PROBE = """
__global__ void dft_phasor_probe(const double* t, long long n_t, double* cs, const double* a,
                                 const double* b, long long n_p, double* p, unsigned int* emulated) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n_t) {
        dft_phasor::cos_sin<1>(t[i], cs[4 * i], cs[4 * i + 1]);
        dft_phasor::cos_sin<2>(t[i], cs[4 * i + 2], cs[4 * i + 3]);
    }
    if (i < n_p) {
        bool by_emu = false, by_mulx = false;
        p[3 * i] = dft_phasor::dmul_emu(a[i], b[i], &by_emu);
        p[3 * i + 1] = dft_phasor::mulx<true>(a[i], b[i], &by_mulx);
        p[3 * i + 2] = dft_phasor::mulx<false>(a[i], b[i]);
        emulated[i] = (unsigned int)by_emu | (unsigned int)by_mulx << 1;
    }
}
"""


def violations(ptx, allow=(), cvt=None):
    """What makes ``ptx`` inexact, as a list of strings (empty: exact):
    ``.ftz`` anywhere, a float instruction of :data:`NOT_EXACT` whose full
    text is not in ``allow``, an add, sub or mul without ``.rn``, and, when
    ``cvt`` (full texts such as ``"cvt.rn.f32.f64"``) is given, any other
    float conversion."""
    found = [".ftz"] if ".ftz" in ptx else []
    for op in float_ops(ptx):
        text = ".".join(op)
        if op[0] in NOT_EXACT and text not in allow:
            found.append(text)
        elif op[0] in ("add", "sub", "mul") and "rn" not in op:
            found.append(text)
        elif op[0] == "cvt" and cvt is not None and text not in cvt:
            found.append(text)
    return sorted(set(found))
