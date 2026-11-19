"""Tests of the shared PTX audit (``ptx_audit``) and of the CUDA prelude's code.

* The audit is ``test_hogbom_gpu``'s check: the same instruction list and
  architectures, and the PTX of ``cuda/hogbom_exact.cu`` and
  ``cuda/fft_shift.cu`` passes it on every architecture, as their own tests
  require.
* It finds what it is for: a kernel of plain float expressions compiled as
  CuPy compiles it has flushed (``.ftz``), fused, approximate and
  sign-operation instructions, and conversions outside an allowed set; an
  allowed correctly rounded division passes.
* A kernel that calls every helper of ``cuda/exact_fp.cuh`` after the prelude
  has exact PTX on every architecture, with only the two conversions it asks
  for. (Without CuPy or NVRTC these skip.)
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


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_prelude_helpers_compile_exactly(arch):
    source = ptx_audit.with_prelude(ptx_audit.PRELUDE_PROBE, "exact_fp_probe.cu")
    ptx = ptx_audit.compile_ptx(source, "exact_fp_probe.cu", ("exact_fp_probe",), arch)
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f32", "mul.rn.f32", "sub.rn.f32"} <= ops
    assert ptx_audit.violations(ptx, cvt=ptx_audit.PRELUDE_PROBE_CVT) == []
