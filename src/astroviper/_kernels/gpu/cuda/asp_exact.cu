// The device step of asp=gpu (astroviper._kernels.gpu.aspclean): one Hogbom-mode iteration of the fast Asp model update
// on a plane whose residual the GPU holds. Compiled by NVRTC after the prelude cuda/exact_fp.cuh
// (Device.module(..., prelude="exact_fp.cuh")) and launched from C++ (_aspclean_dev_ext, include/asp_device.hpp) through
// the CUDA driver: asp_point_step<T> then asp_point_finish, then a copy of the 64-byte result.
//
// What one step computes, as the fast kernel's host loops do (asp_clean_fast.cpp; the reference's asp_clean.cpp):
//  * the point update over the overlap [i0, i1) x [j0, j1) of the component's shifted PSF:
//      r(i, j) = T(double(r(i, j)) - sf * psf(i + di, j + dj)),
//    a rounded multiply and then a rounded subtract (__dmul_rn, __dsub_rn: never fused), with the PSF as doubles (the
//    fast's psfd_) and, for float32, the conversions of the prelude (PTX cvt without .ftz: CuPy compiles with
//    -ftz=true, under which a C cast would flush a subnormal);
//  * over the scale-0 mask box [bi0, bi1] x [bj0, bj1] (inclusive), after the update: v = double(r) * m with m the
//    mask byte as 1.0 or 0.0 (the host checked that the mask is exactly those doubles), x = v * v, the sum of the x,
//    and the largest and the smallest v, each with the lowest linear index j * nx + i at which it is reached;
//  * v at (0, 0) when the box holds it (the search's start when the box is the whole image);
//  * a flag when an updated pixel or an x is not finite: the host then replays the plane (a NaN made on the GPU is
//    the GPU's default NaN, not SSE2's).
// The extrema are exact: "the larger value, and of equal values (-0 = +0) the lower index" is associative and
// commutative, so any tree of it returns the value and the lowest index of the maximum, which the host turns into
// the serial scans' results with their start rules (DESIGN §4 P3, Lemma L1). The sum is a tree sum (a thread's
// columns in order, then fixed trees), not the reference's serial order: only the certified divergence test reads
// it, with the radius of include/asp_device.hpp (Sum).
//
// asp_point_step<T>: one block of STEP_THREADS threads per row in [r0, r0 + gridDim.x), the rows from the first
// that the overlap or the box covers to the last (a row between them, in neither, does nothing). Thread t takes the
// row's columns t, t + STEP_THREADS, ... in order: each pixel's update and its box terms are in one thread. A fixed
// tree reduces the block to the row's partials (48 bytes, box rows only).
// asp_point_finish: one block of FINISH_THREADS threads; each takes its rows in increasing order, then a fixed tree;
// it writes the result and resets the flag word for the next step.

typedef long long i64;

#define STEP_THREADS 256
#define FINISH_THREADS 1024

// The partials of one row of the box (include/asp_device.hpp: kRowBytes).
struct RowPartial {
    double mx, mn, s;
    i64 kmx, kmn;  // -1: no candidate
    i64 pad;
};
// The result of a step, copied to the host (include/asp_device.hpp: StepWords).
struct StepOut {
    double mx, mn, s, v00;
    i64 kmx, kmn;
    unsigned int flag;  // a value that is not finite was made: the step's acc, copied by the finish
    unsigned int acc;   // set by asp_point_step, reset by asp_point_finish
    i64 pad;
};
static_assert(sizeof(RowPartial) == 48, "RowPartial is 48 bytes");
static_assert(sizeof(StepOut) == 64, "StepOut is 64 bytes");

__device__ __forceinline__ double minus_inf() { return of_bits(0xfff0000000000000ull); }
__device__ __forceinline__ double plus_inf() { return of_bits(0x7ff0000000000000ull); }

// (m, k) becomes the better of itself and (v, vk): a candidate (index >= 0) beats none, then the larger (smaller)
// value wins, and of equal values the lower index.
__device__ __forceinline__ void take_max(double& m, i64& k, double v, i64 vk) {
    if (vk >= 0 && (k < 0 || v > m || (v == m && vk < k))) { m = v; k = vk; }
}
__device__ __forceinline__ void take_min(double& m, i64& k, double v, i64 vk) {
    if (vk >= 0 && (k < 0 || v < m || (v == m && vk < k))) { m = v; k = vk; }
}

template <typename T>
__global__ void __launch_bounds__(STEP_THREADS)
asp_point_step(T* __restrict__ r, const double* __restrict__ psf, const unsigned char* __restrict__ mask, int nx,
               int i0, int i1, int j0, int j1, int di, int dj, double sf, int bi0, int bi1, int bj0, int bj1, int r0,
               RowPartial* __restrict__ rows, StepOut* __restrict__ out) {
    const int j = r0 + (int)blockIdx.x;
    const bool overlapRow = j >= j0 && j < j1 && i1 > i0;
    const bool boxRow = j >= bj0 && j <= bj1;
    if (!overlapRow && !boxRow) return;  // a row between the overlap's and the box's: the whole block leaves
    int c0 = 0x7fffffff, c1 = 0;
    if (overlapRow) { c0 = i0; c1 = i1; }
    if (boxRow) { c0 = min(c0, bi0); c1 = max(c1, bi1 + 1); }
    const i64 bw = (i64)bi1 - bi0 + 1;
    T* rrow = r + (i64)j * nx;
    double mx = minus_inf(), mn = plus_inf(), s = 0.0;
    i64 kmx = -1, kmn = -1;
    bool bad = false;
    for (int i = c0 + (int)threadIdx.x; i < c1; i += STEP_THREADS) {
        const bool inOverlap = overlapRow && i >= i0 && i < i1;
        const bool inBox = boxRow && i >= bi0 && i <= bi1;
        if (!inOverlap && !inBox) continue;  // a gap between the overlap's columns and the box's
        T t = rrow[i];
        if (inOverlap) {
            const double p = psf[(i64)(j + dj) * nx + (i + di)];
            t = from_f64<T>(__dsub_rn(to_f64(t), __dmul_rn(sf, p)));
            rrow[i] = t;
            bad = bad || !finite_t(t);
        }
        if (inBox) {
            const double m = mask[(i64)(j - bj0) * bw + (i - bi0)] != 0 ? 1.0 : 0.0;
            const double v = __dmul_rn(to_f64(t), m);
            const double x = __dmul_rn(v, v);
            bad = bad || !finite_t(x);
            s = __dadd_rn(s, x);
            const i64 k = (i64)j * nx + i;
            if (v > mx) { mx = v; kmx = k; }  // this thread's columns increase: its first strict extreme
            if (v < mn) { mn = v; kmn = k; }
            if (k == 0) out->v00 = v;
        }
    }
    if (bad) atomicOr(&out->acc, 1u);
    if (!boxRow) return;  // a block is one row: the whole block leaves
    __shared__ double smx[STEP_THREADS], smn[STEP_THREADS], ss[STEP_THREADS];
    __shared__ i64 skx[STEP_THREADS], skn[STEP_THREADS];
    const int t = (int)threadIdx.x;
    smx[t] = mx; smn[t] = mn; ss[t] = s; skx[t] = kmx; skn[t] = kmn;
    __syncthreads();
    for (int w = STEP_THREADS / 2; w > 0; w >>= 1) {
        if (t < w) {
            take_max(smx[t], skx[t], smx[t + w], skx[t + w]);
            take_min(smn[t], skn[t], smn[t + w], skn[t + w]);
            ss[t] = __dadd_rn(ss[t], ss[t + w]);
        }
        __syncthreads();
    }
    if (t == 0) {
        RowPartial p;
        p.mx = smx[0]; p.mn = smn[0]; p.s = ss[0]; p.kmx = skx[0]; p.kmn = skn[0]; p.pad = 0;
        rows[j - bj0] = p;
    }
}

__global__ void __launch_bounds__(FINISH_THREADS)
asp_point_finish(const RowPartial* __restrict__ rows, int nrows, StepOut* __restrict__ out) {
    double mx = minus_inf(), mn = plus_inf(), s = 0.0;
    i64 kmx = -1, kmn = -1;
    for (int q = (int)threadIdx.x; q < nrows; q += FINISH_THREADS) {  // this thread's rows, in order
        const RowPartial p = rows[q];
        take_max(mx, kmx, p.mx, p.kmx);
        take_min(mn, kmn, p.mn, p.kmn);
        s = __dadd_rn(s, p.s);
    }
    __shared__ double smx[FINISH_THREADS], smn[FINISH_THREADS], ss[FINISH_THREADS];
    __shared__ i64 skx[FINISH_THREADS], skn[FINISH_THREADS];
    const int t = (int)threadIdx.x;
    smx[t] = mx; smn[t] = mn; ss[t] = s; skx[t] = kmx; skn[t] = kmn;
    __syncthreads();
    for (int w = FINISH_THREADS / 2; w > 0; w >>= 1) {
        if (t < w) {
            take_max(smx[t], skx[t], smx[t + w], skx[t + w]);
            take_min(smn[t], skn[t], smn[t + w], skn[t + w]);
            ss[t] = __dadd_rn(ss[t], ss[t + w]);
        }
        __syncthreads();
    }
    if (t == 0) {
        out->mx = smx[0]; out->mn = smn[0]; out->s = ss[0];
        out->kmx = skx[0]; out->kmn = skn[0];
        out->flag = out->acc;
        out->acc = 0u;
    }
}

// ======================================================================================= stage 2: the setup passes
// The elementwise kernels of asp=gpu's setup passes (include/asp_gpu_exec.hpp, DESIGN §6.2), launched from C++
// (src/asp_gpu_exec.cpp) with 256 threads per block and one thread per element of a 64-bit linear index; the
// transforms around them are cuda/pocketfft_exact.cu's (the exact pocketfft port). Each value is the fast's
// (asp_clean_fast.cpp) bit for bit: copies move bits (integer loads and stores), arithmetic is the fast's expression
// with correctly rounded operations (__dmul_rn, __dadd_rn, __dsub_rn, __ddiv_rn: never fused, never flushed), and
// decisions are integer or IEEE comparisons. They are templates on their element type, instantiated at double (the
// boxes at the mask bytes, unsigned char), so that only a module that names them compiles them: the step's module
// above and its PTX audit stay as they were.
//  * asp_pad_psf: setup()'s padded PSF grid ([padNy][padNx] doubles): the row pj = (j - ny/2) mod padNy holds PSF row
//    j with psfd(i, j) at the column (i - nx/2) mod padNx and +0 elsewhere (std::fill_n(dst, padNx, 0.0)); the rows
//    without a PSF row are not written (the transform skips them: they get the zero-row spectrum).
//  * asp_scale_product: convolveScalesRows' product on the [ny][hx] half spectrum of (re, im) pairs, P = mul(F[ky][kx],
//    mul(X[kx], Y[ky])) with aspfft2::vmul's formula (a.r b.r - a.i b.i, a.r b.i + a.i b.r) in its operand order.
//  * asp_scale_threshold: setInitScaleMasks' scale mask s >= 1 as bytes over the whole [ny][nx] plane: on the rows
//    [r0, r1), whose convolution is rows ([r1 - r0][nx]), v / scaleSum > least && maskMat_ > 0.99 (the scale-0 byte:
//    initScaleMasks_[0] is maskMat_ > 0.99, which no border touches); 0 on the other rows (the fast's Mat starts at +0
//    and is written on [blc1, trc1] only); then 0 inside each of the nrect borders (zeroBox, inclusive (b0, b1, t0, t1)
//    boxes already clamped by verify_box; zeroing is idempotent, so their order does not matter).
//  * asp_scale_boxes: the box of a scale mask (setInitScaleMasks' last loop): over [i0, i1] x [j0, j1] (inclusive),
//    the least and the largest i and j of a byte that is not 0, by integer atomics into box = (i0, j0, i1, j1), which
//    the host sets to (nx, ny, -1, -1) first: min and max of integers, so any order of the blocks gives the same box.
//    One block per row j0 + blockIdx.x.

// aspfft2::vmul of one lane on (re, im): (a.r b.r - a.i b.i, a.r b.i + a.i b.r), each product rounded, then the sum.
__device__ __forceinline__ void asp_cmul(double ar, double ai, double br, double bi, double& cr, double& ci) {
    cr = __dsub_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi));
    ci = __dadd_rn(__dmul_rn(ar, bi), __dmul_rn(ai, br));
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_pad_psf(const R* __restrict__ psfd, int nx, int ny, R* __restrict__ image, int padNx, int padNy) {
    static_assert(sizeof(R) == sizeof(u64), "the padded grid holds doubles");
    const u64* src = reinterpret_cast<const u64*>(psfd);
    u64* dst = reinterpret_cast<u64*>(image);
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)padNx * ny) return;
    const int j = (int)(t / padNx), q = (int)(t % padNx);
    const int pj = ((j - ny / 2) % padNy + padNy) % padNy;
    const int i = (q + nx / 2) % padNx;  // the PSF column that lands at q, when i < nx (padNx >= nx)
    dst[(i64)pj * padNx + q] = i < nx ? src[(i64)j * nx + i] : 0ull;
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_scale_product(const R* __restrict__ F, const R* __restrict__ X, const R* __restrict__ Y, R* __restrict__ P,
                  int hx, int ny) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)hx * ny) return;
    const int ky = (int)(t / hx), kx = (int)(t % hx);
    R gr, gi, pr, pi;
    asp_cmul(X[2 * kx], X[2 * kx + 1], Y[2 * ky], Y[2 * ky + 1], gr, gi);
    asp_cmul(F[2 * t], F[2 * t + 1], gr, gi, pr, pi);
    P[2 * t] = pr;
    P[2 * t + 1] = pi;
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_scale_threshold(const R* __restrict__ rows, int nx, int ny, int r0, int r1, R scaleSum, R least,
                    const unsigned char* __restrict__ mask0, const int* __restrict__ rects, int nrect,
                    unsigned char* __restrict__ out) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)nx * ny) return;
    const int j = (int)(t / nx), i = (int)(t % nx);
    unsigned char b = 0;
    if (j >= r0 && j < r1 && mask0[t] != 0)
        b = __ddiv_rn(rows[(i64)(j - r0) * nx + i], scaleSum) > least ? 1 : 0;
    for (int k = 0; k < nrect; ++k) {
        const int* r = rects + 4 * k;
        if (i >= r[0] && i <= r[2] && j >= r[1] && j <= r[3]) b = 0;
    }
    out[t] = b;
}

template <typename M>
__global__ void __launch_bounds__(256)
asp_scale_boxes(const M* __restrict__ masks, int nx, int i0, int j0, int i1, int j1, int* __restrict__ box) {
    const int j = j0 + (int)blockIdx.x;
    if (j > j1) return;
    int lo = 0x7fffffff, hi = -1;
    for (int i = i0 + (int)threadIdx.x; i <= i1; i += (int)blockDim.x)
        if (masks[(i64)j * nx + i] != 0) {
            lo = min(lo, i);
            hi = max(hi, i);
        }
    if (hi >= 0) {
        atomicMin(box, lo);
        atomicMin(box + 1, j);
        atomicMax(box + 2, hi);
        atomicMax(box + 3, j);
    }
}

// ============================================================================= stage 2: the passes on the residual
// The elementwise kernels of asp=gpu's passes "search", "noise" and "scale_update" (include/asp_gpu_exec.hpp, DESIGN
// §6.2), launched as the setup passes' (256 threads per block); templates for the same reason.
//  * asp_widen: double(r) of a float32 residual (the prelude's cvt.f64.f32, exact), the input of the transforms that
//    the fast loads with static_cast<double>.
//  * asp_row_extrema: row_extrema of asp_clean_fast.cpp on one row of a scale's convolution per block: over the
//    columns [i0, i1], v = row[i] * m with m the scale mask's byte as 1.0 or 0.0 (the host's Mat of the mask holds
//    exactly those doubles), the largest and the smallest v, each at its lowest column (the serial scan's first
//    strict extreme: "the larger value, and of equal values (-0 = +0) the lower index" is associative and commutative,
//    DESIGN Lemma L1), and v at i0; the host merges the rows in their order (merge_extrema).
//  * asp_gather: estimateScaleNoise's samples: vals[m] = the convolution at the pixel idx[m], from the rows that the
//    inverse made (the first at the pixel `base`); copies move bits.
//  * asp_update_product: scaleUpdate's product on the padded half spectrum, mul(mul(ay[ky], X[kx]), psf[ky][kx]) with
//    aspfft2::vmul's formula in its operand order.
//  * asp_scale_apply: scaleUpdate's row consumer for i < nx, j < ny: model += T(sf * (gy[j] * rx[i])) (a T add: PTX
//    add.rn.f32 for float32, never flushed), residual = T(double(residual) - sf * row_j[i]); a value made that is not
//    finite sets the flag word (the step result's acc: the next measure reports it, and the plane replays).

// One row's extrema (include/asp_gpu_exec.hpp: RowExtremaWords).
struct RowExtremaOut {
    double mx, mn, v0;
    i64 mxI, mnI;  // -1: no candidate
    i64 pad;
};
static_assert(sizeof(RowExtremaOut) == 48, "RowExtremaOut is 48 bytes");

template <typename T>
__global__ void __launch_bounds__(256)
asp_widen(const T* __restrict__ r, long long n, double* __restrict__ out) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    out[t] = to_f64(r[t]);
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_row_extrema(const R* __restrict__ rows, int nx, int i0, int i1, const unsigned char* __restrict__ mask, int r0,
                RowExtremaOut* __restrict__ out) {
    const int r = (int)blockIdx.x;
    const R* row = rows + (i64)r * nx;
    const unsigned char* mrow = mask + (i64)(r0 + r) * nx;
    double mx = minus_inf(), mn = plus_inf(), v0 = 0.0;
    i64 kmx = -1, kmn = -1;
    for (int i = i0 + (int)threadIdx.x; i <= i1; i += (int)blockDim.x) {
        const double m = mrow[i] != 0 ? 1.0 : 0.0;
        const double v = __dmul_rn(row[i], m);
        if (i == i0) v0 = v;  // thread 0's first column
        if (v > mx) { mx = v; kmx = i; }  // this thread's columns increase: its first strict extreme
        if (v < mn) { mn = v; kmn = i; }
    }
    __shared__ double smx[256], smn[256];
    __shared__ i64 skx[256], skn[256];
    const int t = (int)threadIdx.x;
    smx[t] = mx; smn[t] = mn; skx[t] = kmx; skn[t] = kmn;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (t < w) {
            take_max(smx[t], skx[t], smx[t + w], skx[t + w]);
            take_min(smn[t], skn[t], smn[t + w], skn[t + w]);
        }
        __syncthreads();
    }
    if (t == 0) {
        RowExtremaOut o;
        o.mx = smx[0]; o.mn = smn[0]; o.v0 = v0; o.mxI = skx[0]; o.mnI = skn[0]; o.pad = 0;
        out[r] = o;
    }
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_gather(const R* __restrict__ rows, long long base, const long long* __restrict__ idx, long long count,
           R* __restrict__ vals) {
    static_assert(sizeof(R) == sizeof(u64), "the samples are doubles");
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    reinterpret_cast<u64*>(vals)[t] = reinterpret_cast<const u64*>(rows)[idx[t] - base];
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_update_product(const R* __restrict__ psf, const R* __restrict__ X, const R* __restrict__ ay, R* __restrict__ P,
                   int hp, int py) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)hp * py) return;
    const int ky = (int)(t / hp), kx = (int)(t % hp);
    R gr, gi, pr, pi;
    asp_cmul(ay[2 * ky], ay[2 * ky + 1], X[2 * kx], X[2 * kx + 1], gr, gi);
    asp_cmul(gr, gi, psf[2 * t], psf[2 * t + 1], pr, pi);
    P[2 * t] = pr;
    P[2 * t + 1] = pi;
}

// a + b of T, rounded once (float32: PTX add.rn.f32, which no -ftz flushes).
__device__ __forceinline__ double asp_add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float asp_add(float a, float b) {
    float c; asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b)); return c; }

template <typename T>
__global__ void __launch_bounds__(256)
asp_scale_apply(const double* __restrict__ rows, int padNx, int nx, int ny, double sf, const double* __restrict__ gy,
                const double* __restrict__ rx, T* __restrict__ r, T* __restrict__ model,
                unsigned int* __restrict__ flag) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)nx * ny) return;
    const int j = (int)(t / nx), i = (int)(t % nx);
    const T m = asp_add(model[t], from_f64<T>(__dmul_rn(sf, __dmul_rn(gy[j], rx[i]))));
    model[t] = m;
    const T v = from_f64<T>(__dsub_rn(to_f64(r[t]), __dmul_rn(sf, rows[(i64)j * padNx + i])));
    r[t] = v;
    if (!finite_t(m) || !finite_t(v)) atomicOr(flag, 1u);
}

// ================================================================================ stage 2: the residual phase
// The kernels of asp=gpu's "residual_phase" pass (residualComponentPhase's boxConvolve on the box grid lx x ly):
//  * asp_box_pad: the grid rows j < by of lx doubles: the box image's row j (bx values), then +0 (boxConvolve's r2c
//    load: std::copy then std::fill with 0.0); the rows j >= by are not written (the transform takes the zero-row
//    spectrum for them); copies move bits.
//  * asp_spectrum_mul: F = vmul(F, Pp) per element of the half spectrum (boxConvolve's product, a = F, b = Pp).
//  * asp_box_crop: the columns i < bx of the inverse's rows j < by into the box (std::copy of row, row + bx).
template <typename R>
__global__ void __launch_bounds__(256)
asp_box_pad(const R* __restrict__ in, int bx, int by, int lx, R* __restrict__ out) {
    static_assert(sizeof(R) == sizeof(u64), "the box images are doubles");
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)lx * by) return;
    const int j = (int)(t / lx), i = (int)(t % lx);
    reinterpret_cast<u64*>(out)[t] = i < bx ? reinterpret_cast<const u64*>(in)[(i64)j * bx + i] : 0ull;
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_spectrum_mul(R* F, const R* __restrict__ P, long long n) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    R cr, ci;
    asp_cmul(F[2 * t], F[2 * t + 1], P[2 * t], P[2 * t + 1], cr, ci);
    F[2 * t] = cr;
    F[2 * t + 1] = ci;
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_box_crop(const R* __restrict__ rows, int bx, int by, int lx, R* __restrict__ out) {
    static_assert(sizeof(R) == sizeof(u64), "the box images are doubles");
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)bx * by) return;
    const int j = (int)(t / bx), i = (int)(t % bx);
    reinterpret_cast<u64*>(out)[t] = reinterpret_cast<const u64*>(rows)[(i64)j * lx + i];
}

// ==================================================================== stage 2: the padded convolve and the objective
//  * asp_box_place: the padded grid's rows [j0, j0 + by) of padNx doubles: acc's row j - j0 at the columns [i0, i0 +
//    bx), +0 elsewhere (paddedConvolve's load in the residual phase's write-back: std::fill_n then std::copy).
//  * asp_residual_sub: the write-back's row consumer, residual(i, j) = T(double(residual(i, j)) - row_j[i]) for i < nx,
//    j < ny (dirtySet(i, j, dirtyAt(i, j) - row[i])); a value made that is not finite sets the flag word.
//  * asp_objective_spectra: FastObjective's products on the [ly][hx] half spectrum, with gg = vmul(Gx[kx], Gy[ky]):
//    SA = vscale(vmul(gg, p), norm), SD = vscale(vmul(vsub(vadd(vmul(Hx[kx], Gy[ky]), vmul(Gx[kx], Hy[ky])), gg), p),
//    dnorm) (aspfft2's vmul, vadd, vsub, vscale in their operand order, each operation rounded once).
template <typename R>
__global__ void __launch_bounds__(256)
asp_box_place(const R* __restrict__ acc, int bx, int by, int i0, int j0, int padNx, R* __restrict__ image) {
    static_assert(sizeof(R) == sizeof(u64), "the padded grid holds doubles");
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)padNx * by) return;
    const int j = (int)(t / padNx), q = (int)(t % padNx);
    const u64 v = (q >= i0 && q < i0 + bx) ? reinterpret_cast<const u64*>(acc)[(i64)j * bx + (q - i0)] : 0ull;
    reinterpret_cast<u64*>(image)[(i64)(j0 + j) * padNx + q] = v;
}

template <typename T>
__global__ void __launch_bounds__(256)
asp_residual_sub(const double* __restrict__ rows, int padNx, int nx, int ny, T* __restrict__ r,
                 unsigned int* __restrict__ flag) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)nx * ny) return;
    const int j = (int)(t / nx), i = (int)(t % nx);
    const T v = from_f64<T>(__dsub_rn(to_f64(r[t]), rows[(i64)j * padNx + i]));
    r[t] = v;
    if (!finite_t(v)) atomicOr(flag, 1u);
}

template <typename R>
__global__ void __launch_bounds__(256)
asp_objective_spectra(const R* __restrict__ psf, const R* __restrict__ Gx, const R* __restrict__ Hx,
                      const R* __restrict__ Gy, const R* __restrict__ Hy, R norm, R dnorm, R* __restrict__ SA,
                      R* __restrict__ SD, int hx, int ly) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (i64)hx * ly) return;
    const int ky = (int)(t / hx), kx = (int)(t % hx);
    const R gxr = Gx[2 * kx], gxi = Gx[2 * kx + 1], hxr = Hx[2 * kx], hxi = Hx[2 * kx + 1];
    const R gyr = Gy[2 * ky], gyi = Gy[2 * ky + 1], hyr = Hy[2 * ky], hyi = Hy[2 * ky + 1];
    const R pr = psf[2 * t], pi = psf[2 * t + 1];
    R ggr, ggi, ar, ai, br, bi, cr, ci;
    asp_cmul(gxr, gxi, gyr, gyi, ggr, ggi);  // gg = vmul(gxk, gyk)
    asp_cmul(ggr, ggi, pr, pi, ar, ai);      // vmul(gg, p)
    SA[2 * t] = __dmul_rn(ar, norm);
    SA[2 * t + 1] = __dmul_rn(ai, norm);
    asp_cmul(hxr, hxi, gyr, gyi, ar, ai);  // vmul(hxk, gyk)
    asp_cmul(gxr, gxi, hyr, hyi, br, bi);  // vmul(gxk, hyk)
    const R sr = __dsub_rn(__dadd_rn(ar, br), ggr), si = __dsub_rn(__dadd_rn(ai, bi), ggi);  // vsub(vadd(.), gg)
    asp_cmul(sr, si, pr, pi, cr, ci);                                                      // vmul(., p)
    SD[2 * t] = __dmul_rn(cr, dnorm);
    SD[2 * t + 1] = __dmul_rn(ci, dnorm);
}
