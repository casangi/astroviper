// Exact IEEE helpers for the GPU kernels: the prelude that astroviper._kernels.gpu._runtime.Device.module(...,
// prelude="exact_fp.cuh") puts before a kernel source (CuPy's cache is keyed by the whole text), so that every exact
// kernel uses one copy of them.
//
// CuPy compiles with -ftz=true and _runtime.OPTIONS adds --fmad=false. These helpers keep every float operation exact
// under those options: arithmetic is __d*_rn or PTX .rn without .ftz, conversions are PTX cvt without .ftz, and the
// tests of a number's bits (NaN, finite, zero, |x|) work on its bits moved by PTX, which NVVM cannot turn into float
// operations (NVRTC 13 does that for integer tests of the bits for compute_100 and later). NaN results follow SSE2's
// rule (the NaN operand quieted, the left one first, else the default NaN) where sse_nan is applied.
//
// The block between the two rules below is cuda/hogbom_exact.cu's section "IEEE operations, never flushed", byte for
// byte (tests/unit/kernels/test_gpu_runtime_rules.py pins it); hogbom_exact.cu keeps its own copy and is compiled
// without this prelude. A kernel source that uses the prelude must not define these names again; it may typedef u64
// again.
#ifndef ASTROVIPER_EXACT_FP_CUH
#define ASTROVIPER_EXACT_FP_CUH

typedef unsigned long long u64;

// ===================================================================================================== the helpers
// ------------------------------------------------------------------------------------- IEEE operations, never flushed
// The bits of a number, moved by PTX that NVVM cannot see into: NVRTC 13 turns integer tests of the bits into float
// operations for compute_100 and later (abs.ftz.f32, setp.equ.ftz.f32, abs.f64), which flush subnormals under CuPy's
// -ftz=true or leave the bits of a NaN unspecified.
__device__ __forceinline__ unsigned int bits_of(float a) {
    unsigned int u; asm("mov.b32 %0, %1;" : "=r"(u) : "f"(a)); return u; }
__device__ __forceinline__ float of_bits(unsigned int u) {
    float a; asm("mov.b32 %0, %1;" : "=f"(a) : "r"(u)); return a; }
__device__ __forceinline__ u64 bits_of(double a) { u64 u; asm("mov.b64 %0, %1;" : "=l"(u) : "d"(a)); return u; }
__device__ __forceinline__ double of_bits(u64 u) { double a; asm("mov.b64 %0, %1;" : "=d"(a) : "l"(u)); return a; }
__device__ __forceinline__ bool nan_bits(unsigned int u) { return (u & 0x7fffffffu) > 0x7f800000u; }
__device__ __forceinline__ bool nan_bits(u64 u) { return (u & 0x7fffffffffffffffull) > 0x7ff0000000000000ull; }
// c = a op b with SSE2's NaN: a NaN operand quieted (a before b), else the default NaN (inf - inf, 0 x inf).
__device__ __forceinline__ float sse_nan(float a, float b, float c) {
    if (!nan_bits(bits_of(c))) return c;
    const unsigned int ua = bits_of(a), ub = bits_of(b);
    return of_bits(nan_bits(ua) ? ua | 0x00400000u : nan_bits(ub) ? ub | 0x00400000u : 0xffc00000u); }
__device__ __forceinline__ double sse_nan(double a, double b, double c) {
    if (!nan_bits(bits_of(c))) return c;
    const u64 ua = bits_of(a), ub = bits_of(b), quiet = 0x0008000000000000ull;
    return of_bits(nan_bits(ua) ? ua | quiet : nan_bits(ub) ? ub | quiet : 0xfff8000000000000ull); }
__device__ __forceinline__ double mul_rn(double a, double b) { return sse_nan(a, b, __dmul_rn(a, b)); }
__device__ __forceinline__ double add_rn(double a, double b) { return sse_nan(a, b, __dadd_rn(a, b)); }
__device__ __forceinline__ float mul_rn(float a, float b) {
    float c; asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b)); return sse_nan(a, b, c); }
__device__ __forceinline__ float add_rn(float a, float b) {
    float c; asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b)); return sse_nan(a, b, c); }
// v - pv * w, the subtraction of a component. The float one checks only its result for a NaN, which is rare, and
// gets SSE2's NaN out of line (w's before pv's, as the reference's build multiplies them, then v's), so that the loop
// that subtracts the footprint stays short. The check still costs a float plane whose iteration this loop dominates
// (a mask that leaves few pixels to scan) about 1/6 of its time (M). The double one keeps the GPU's NaN, SSE2's for
// one NaN operand: a check, even a select, costs a double plane 1 to 18 % of its time (M, 4000^2).
__device__ __forceinline__ double sub_mul_rn(double v, double pv, double w) { return __dsub_rn(v, __dmul_rn(pv, w)); }
__device__ __noinline__ float sse_sub_mul_nan(float v, float pv, float w, float p, float c) {
    return sse_nan(v, sse_nan(w, pv, p), c); }
__device__ __forceinline__ float sub_mul_rn(float v, float pv, float w) {
    float p, c;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(p) : "f"(pv), "f"(w));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(v), "f"(p));
    return nan_bits(bits_of(c)) ? sse_sub_mul_nan(v, pv, w, p, c) : c; }
__device__ __forceinline__ double to_f64(double a) { return a; }
__device__ __forceinline__ double to_f64(float a) { double c; asm("cvt.f64.f32 %0, %1;" : "=d"(c) : "f"(a)); return c; }
template <typename T> __device__ __forceinline__ T from_f64(double a);  // exact for values that were T
template <> __device__ __forceinline__ double from_f64<double>(double a) { return a; }
template <> __device__ __forceinline__ float from_f64<float>(double a) {
    float c; asm("cvt.rn.f32.f64 %0, %1;" : "=f"(c) : "d"(a)); return c; }
__device__ __forceinline__ double abs_t(double a) { return of_bits(bits_of(a) & 0x7fffffffffffffffull); }
__device__ __forceinline__ float abs_t(float a) { return of_bits(bits_of(a) & 0x7fffffffu); }
__device__ __forceinline__ bool finite_t(double a) {
    return (bits_of(a) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull; }
__device__ __forceinline__ bool finite_t(float a) { return (bits_of(a) & 0x7f800000u) != 0x7f800000u; }
// Not +-0: nonzero, or NaN (|NaN| is NaN, and adding it is not a no-op).
__device__ __forceinline__ bool nonzero_t(double a) { return (bits_of(a) & 0x7fffffffffffffffull) != 0; }
__device__ __forceinline__ bool nonzero_t(float a) { return (bits_of(a) & 0x7fffffffu) != 0; }
__device__ __forceinline__ bool gt(double a, double b) { return a > b; }
__device__ __forceinline__ bool lt(double a, double b) { return a < b; }
__device__ __forceinline__ bool le(double a, double b) { return a <= b; }
__device__ __forceinline__ bool gt(float a, float b) {
    unsigned int p; asm("{ .reg .pred q; setp.gt.f32 q, %1, %2; selp.u32 %0, 1, 0, q; }" : "=r"(p) : "f"(a), "f"(b));
    return p != 0; }
__device__ __forceinline__ bool lt(float a, float b) {
    unsigned int p; asm("{ .reg .pred q; setp.lt.f32 q, %1, %2; selp.u32 %0, 1, 0, q; }" : "=r"(p) : "f"(a), "f"(b));
    return p != 0; }
__device__ __forceinline__ bool le(float a, float b) {
    unsigned int p; asm("{ .reg .pred q; setp.le.f32 q, %1, %2; selp.u32 %0, 1, 0, q; }" : "=r"(p) : "f"(a), "f"(b));
    return p != 0; }
// The order key of a = |v|: its bits; a NaN gets 0.
__device__ __forceinline__ u64 key_t(double a) {
    const u64 k = bits_of(a); return k > 0x7ff0000000000000ull ? 0ull : k; }
__device__ __forceinline__ u64 key_t(float a) {
    const unsigned int k = bits_of(a); return k > 0x7f800000u ? 0ull : (u64)k; }
template <typename T> __device__ __forceinline__ T from_key(u64 k);
template <> __device__ __forceinline__ double from_key<double>(u64 k) { return of_bits(k); }
template <> __device__ __forceinline__ float from_key<float>(u64 k) { return of_bits((unsigned int)k); }
// ===================================================================================================== end
#endif  // ASTROVIPER_EXACT_FP_CUH
