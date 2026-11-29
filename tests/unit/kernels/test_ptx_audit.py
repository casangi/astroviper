"""Tests of the shared PTX audit (``ptx_audit``) and of the CUDA prelude's code.

* The audit is ``test_hogbom_gpu``'s check: the same instruction list and
  architectures, and the PTX of ``cuda/hogbom_exact.cu`` and
  ``cuda/fft_shift.cu`` passes it on every architecture, as their own tests
  require.
* It finds what it is for: a kernel of plain float expressions compiled as
  CuPy compiles it has flushed (``.ftz``), fused, approximate and
  sign-operation instructions, and conversions outside an allowed set; an
  allowed correctly rounded division passes. It checks every statement: one
  inside a brace-scoped inline-asm block, or after another on the same line,
  is found as one on a line of its own (as text, and as NVRTC copies such
  inline asm into the PTX); comments are not code.
* A kernel that calls every helper of ``cuda/exact_fp.cuh`` after the prelude
  has exact PTX on every architecture, with only the two conversions it asks
  for; one that calls every routine of ``cuda/dft_phasor.cuh`` (G1, G2,
  ``dmul_emu``) after both preludes has exact PTX on every architecture, with
  no conversion. (Without CuPy or NVRTC the compiling tests skip.)
"""

import pytest

from astroviper._kernels.gpu import fft, hogbom
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_hogbom_gpu as hogbom_tests


def test_the_audit_is_the_hogbom_check():
    assert ptx_audit.NOT_EXACT == hogbom_tests.NOT_EXACT
    assert ptx_audit.ARCHS == hogbom_tests.ARCHS


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_shipped_kernels_pass_the_audit(arch):
    names = hogbom._CHUNK_KERNELS + hogbom._SUMMARY_KERNELS
    assert ptx_audit.violations(ptx_audit.module_ptx("hogbom_exact", names, arch)) == []
    assert (
        ptx_audit.violations(ptx_audit.module_ptx("fft_shift", fft._KERNELS, arch))
        == []
    )


INEXACT = """
__global__ void inexact(const float* f, const double* d, float* yf, double* yd) {
    yf[0] = f[0] + f[1];               // add.rn.ftz.f32 under -ftz=true
    yf[1] = __fmaf_rn(f[0], f[1], f[2]);
    yf[2] = f[0] / f[1];
    yd[0] = fabs(d[0]);
    yd[1] = d[0] / d[1];               // div.rn.f64: correctly rounded
    yf[3] = (float)d[2];
}
"""


@pytest.mark.parametrize("arch", (86, 120))
def test_the_audit_finds_inexact_code(arch):
    ptx = ptx_audit.compile_ptx(INEXACT, "inexact.cu", ("inexact",), arch)
    found = ptx_audit.violations(ptx, allow=("div.rn.f64",), cvt=())
    assert ".ftz" in found
    for prefix in ("fma.", "div.", "abs.f64", "cvt."):
        assert any(v.startswith(prefix) for v in found), (prefix, found)
    assert "div.rn.f64" not in found
    assert "div.rn.f64" in ptx_audit.violations(ptx)


#: (PTX text, what the audit finds in it with ``cvt.rn.f32.f64`` the only
#: allowed conversion). The plain lines are the controls.
STATEMENTS = [
    ("\tfma.rn.f32 %f1, %f2, %f3, %f4;\n", ["fma.rn.f32"]),
    ("\tadd.f32 %f1, %f2, %f3;\n", ["add.f32"]),
    ("\t{ fma.rn.f32 %f1, %f2, %f3, %f4; }\n", ["fma.rn.f32"]),
    ("\t{ .reg .f32 t; add.f32 t, %f2, %f3; mov.f32 %f1, t; }\n", ["add.f32"]),
    ("\tmul.rn.f32 %f1, %f2, %f3; add.f32 %f1, %f1, %f2;\n", ["add.f32"]),
    ("\tmul.rn.f32 %f1, %f2, %f3; mad.rn.f32 %f1, %f1, %f2, %f3;\n", ["mad.rn.f32"]),
    ("\t{ abs.f32 %f1, %f2; }\n", ["abs.f32"]),
    ("\t{ cvt.rz.f32.f64 %f1, %fd1; }\n", ["cvt.rz.f32.f64"]),
    ("\t{ .reg .pred q; @q mul.f64 %fd1, %fd2, %fd3; }\n", ["mul.f64"]),
    ("\t@!%p1 neg.f64 %fd1, %fd2;\n", ["neg.f64"]),
    ("$L__BB0_2: sub.f32 %f1, %f2, %f3;\n", ["sub.f32"]),
    ("\t{ add.rn.ftz.f32 %f1, %f2, %f3; }\n", [".ftz"]),
    # exact code, and instructions in comments only
    ("\t{ .reg .pred q; setp.gt.f32 q, %f1, %f2; selp.u32 %r1, 1, 0, q; }\n", []),
    ("\tadd.rn.f32 %f1, %f2, %f3; mul.rn.f64 %fd1, %fd2, %fd3;\n", []),
    ("\t{ cvt.rn.f32.f64 %f1, %fd1; }\n", []),
    ("\t// fma.rn.f32 %f1, %f2, %f3, %f4;\n", []),
    ("\t/* add.f32 %f1, %f2, %f3; */ add.rn.f32 %f1, %f2, %f3;\n", []),
]


@pytest.mark.parametrize("ptx, found", STATEMENTS)
def test_the_audit_checks_every_statement(ptx, found):
    assert ptx_audit.violations(ptx, cvt=("cvt.rn.f32.f64",)) == found


#: Inline asm in the forms of the prelude: a brace-scoped block, and two
#: statements in one string (NVRTC copies each onto one PTX line).
INEXACT_ASM = r"""
__global__ void inexact_asm(const float* f, const double* d, float* y, double* z) {
    float r; double s;
    asm("{ fma.rn.f32 %0, %1, %2, %3; }" : "=f"(r) : "f"(f[0]), "f"(f[1]), "f"(f[2]));
    y[0] = r;
    asm("{ .reg .f32 t; mul.f32 t, %1, %2; mov.f32 %0, t; }" : "=f"(r) : "f"(f[0]), "f"(f[1]));
    y[1] = r;
    asm("mov.f32 %0, %1; mad.rn.f32 %0, %0, %2, %3;" : "=f"(r) : "f"(f[0]), "f"(f[1]), "f"(f[2]));
    y[2] = r;
    asm("{ abs.f32 %0, %1; }" : "=f"(r) : "f"(f[3]));
    y[3] = r;
    asm("{ cvt.rz.f32.f64 %0, %1; }" : "=f"(r) : "d"(d[0]));
    y[4] = r;
    asm("mov.f64 %0, %1; add.f64 %0, %0, %2;" : "=d"(s) : "d"(d[1]), "d"(d[2]));
    z[0] = s;
}
"""


@pytest.mark.parametrize("arch", (86, 120))
def test_the_audit_finds_inexact_inline_asm(arch):
    ptx = ptx_audit.compile_ptx(INEXACT_ASM, "inexact_asm.cu", ("inexact_asm",), arch)
    found = ptx_audit.violations(ptx, cvt=("cvt.rn.f32.f64",))
    expected = {"fma.rn.f32", "mul.f32", "mad.rn.f32", "abs.f32"}
    expected |= {"cvt.rz.f32.f64", "add.f64"}
    assert expected <= set(found), (found, ptx)


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_prelude_helpers_compile_exactly(arch):
    source = ptx_audit.with_prelude(ptx_audit.PRELUDE_PROBE, "exact_fp_probe.cu")
    ptx = ptx_audit.compile_ptx(source, "exact_fp_probe.cu", ("exact_fp_probe",), arch)
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f32", "mul.rn.f32", "sub.rn.f32"} <= ops
    assert ptx_audit.violations(ptx, cvt=ptx_audit.PRELUDE_PROBE_CVT) == []


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_dft_phasor_routines_compile_exactly(arch):
    """G1, G2 and ``dmul_emu`` of ``cuda/dft_phasor.cuh``, after both preludes:
    only ``.rn`` double additions, subtractions and multiplications among the
    float instructions, no sign operation, no conversion, nothing in single
    precision."""
    source = ptx_audit.with_prelude(
        ptx_audit.DFT_PHASOR_PROBE, "dft_phasor_probe.cu", ptx_audit.DFT_PRELUDES
    )
    ptx = ptx_audit.compile_ptx(
        source, "dft_phasor_probe.cu", ("dft_phasor_probe",), arch
    )
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "sub.rn.f64", "mul.rn.f64"} <= ops
    assert not any(op.endswith((".f32", ".f16")) for op in ops), ops
    assert ptx_audit.violations(ptx, cvt=()) == []
