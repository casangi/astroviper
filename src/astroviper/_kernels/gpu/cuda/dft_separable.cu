// gpu_s, dft=fast's path S on the GPU (astroviper._kernels.gpu._dft_s): the device kernels, compiled by NVRTC at the
// first call after the preludes cuda/exact_fp.cuh and cuda/dft_phasor.cuh (Device.module(..., prelude=("exact_fp.cuh",
// "dft_phasor.cuh")); _runtime.OPTIONS adds --fmad=false).
//
// Each element is path S's operation sequence (fast/dft/src/dft_s_kernels.inc, dft_s_generic.cpp, the write of
// include/dft_call.hpp), in its order, each operation one IEEE binary64 operation rounded to nearest even:
// dft_phasor::mul, add and sub (__dmul_rn, __dadd_rn, __dsub_rn), round_to_integer, cos_sin<VAR> (G1, or G2: G1's
// bits) and mulx<E> (dmul_emu, __dmul_rn's bits on the integer pipe, or __dmul_rn), never contracted. No other float
// operation, no division and no square root of a double: the weights of the packed rows (the model over n) and the
// turns' scale come from the host (_pack, _dft_s.scaled), and integers index everything. A number's bits move only
// through the prelude's bits_of and of_bits.
//
// * s_column_phasors<VAR>: per folded column f and sample k, cos and sin of the turns v_k m_f reduced exactly before
//   their one rounding (dft_s_kernels.inc's split and reduced_turns, in its column_phasors, a = v, b = m),
//   stored at [f n + k].
// * s_gemm<EMU>: T(r, k) for the packed rows r of [r0, r1) = the sequential sum over the folded columns f in order,
//   from +0.0, of the products A(r, f) B(f, k) (dft_s_generic.cpp's multiply), A read in _pack's micro-panel order
//   [((r / 6) F + f) 6 + r % 6]. A 64 x 64 tile of T per block of 256 threads, 4 x 4 elements per thread, through
//   shared memory in k-steps of 16 columns; the sum of each element runs over every column in order (a k-step adds
//   only its columns < F), so the tiling changes no bit. The thread's column j of its 4 x 4 forms its products with
//   mulx<bit j of EMU>: bit for bit __dmul_rn either way. With zero (s_tile_flags' flags of the band, or null), a
//   k-step whose 64 x 16 weights of the block's row tile are all +-0 is skipped (GD4 §6.3): each of its products is
//   +-0 (|cos|, |sin| <= 1, the weights finite), and an element starts at +0.0 and is never -0 (RN(x + y) is -0 only
//   when x and y are), so RN(t + +-0) = t: no bit changes. The flag is the block's, so no thread diverges.
// * s_tile_flags: per 64-row tile of the packed rows [r0, r1) (as s_gemm's blocks tile them) and k-step of 16 folded
//   columns, 1 when every weight there is +-0, else 0: integer operations on the bits (nonzero_t), no float operation.
// * s_accumulate<VAR>: per sample k, for the packed rows r of [r0, r1) in order (kept row i = r / C, component c =
//   r % C): the row phasor of u_k l_i (a = u, b = l), computed once per kept row, then x_re += c t_re - s t_im and
//   x_im += c t_im + s t_re of component c (dft_s_kernels.inc's row_phasors and add_row). X lives in device memory across the bands.
// * s_finalize: per sample k and visibility polarization p, its correlation of the components with their signs, from
//   +0.0 (dft_call.hpp's write_samples), stored at [(k n_pol + p) 2 + 0 or 1].

namespace dft_s {

using dft_phasor::add;
using dft_phasor::mul;
using dft_phasor::sub;

constexpr double kSplitter = 134217729.0;  // 2^27 + 1
constexpr int kTileRows = 6;                // the rows of _pack's micro-panels (dft_s_kernels.hpp kTileRows)
constexpr int kTile = 64;                   // the edge of s_gemm's output tile
constexpr int kStep = 16;                   // s_gemm's columns per k-step
static_assert(kStep == 16, "k_steps shifts by 4");

// The one division of this file, of integers.
__device__ __forceinline__ long long idiv(long long a, long long b) { return a / b; }

// The k-steps of F folded columns: ceil(F / kStep).
__device__ __forceinline__ long long k_steps(long long F) { return (F + kStep - 1) >> 4; }

// x = hi + lo exactly (Veltkamp's split, dft_s_kernels.inc's split).
__device__ __forceinline__ void split(double x, double& hi, double& lo) {
    const double t = mul(kSplitter, x);
    hi = sub(t, sub(t, x));
    lo = sub(x, hi);
}

// The turns a b reduced by whole turns before their one rounding (dft_s_kernels.inc's reduced_turns), in its tree.
__device__ __forceinline__ double reduced_turns(double a, double a_hi, double a_lo, double b, double b_hi,
                                                double b_lo) {
    const double p = mul(a, b);
    const double e = add(add(add(sub(mul(a_hi, b_hi), p), mul(a_hi, b_lo)), mul(a_lo, b_hi)), mul(a_lo, b_lo));
    return add(sub(p, dft_phasor::round_to_integer(p)), e);
}

// The thread's column J of s_gemm: acc[i][J] = acc[i][J] + a[i] b, the product by mulx<bit J of EMU>.
template <int EMU, int J>
__device__ __forceinline__ void mac_column(double (&acc)[4][4], const double (&a)[4], double b) {
    constexpr bool kEmu = ((EMU >> J) & 1) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][J] = add(acc[i][J], dft_phasor::mulx<kEmu>(a[i], b));
}

}  // namespace dft_s

// One thread per sample k; the blocks of gridDim.y stride over the folded columns.
template <int VAR>
__global__ void __launch_bounds__(256) s_column_phasors(const double* __restrict__ v, long long n,
                                                        const double* __restrict__ m_a, long long F,
                                                        double* __restrict__ cos_out, double* __restrict__ sin_out) {
    const long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double v_k = v[k];
    double v_hi, v_lo;
    dft_s::split(v_k, v_hi, v_lo);
    for (long long f = blockIdx.y; f < F; f += gridDim.y) {
        const double m_f = m_a[f];
        double m_hi, m_lo, c, s;
        dft_s::split(m_f, m_hi, m_lo);
        dft_phasor::cos_sin<VAR>(dft_s::reduced_turns(v_k, v_hi, v_lo, m_f, m_hi, m_lo), c, s);
        cos_out[f * n + k] = c;
        sin_out[f * n + k] = s;
    }
}

// Block (x, y): the samples [64 x, 64 x + 64) of the packed rows [r0 + 64 y, r0 + 64 y + 64), within [r0, r1); zero
// (or null): its row tile's flags at [y k_steps(F) + s], s the k-step.
template <int EMU>
__global__ void __launch_bounds__(256) s_gemm(const double* __restrict__ A, long long F, long long r0, long long r1,
                                              const double* __restrict__ B, long long n, double* __restrict__ T,
                                              const unsigned char* __restrict__ zero) {
    using dft_s::kStep;
    using dft_s::kTile;
    __shared__ double a_tile[kStep][kTile];
    __shared__ double b_tile[kStep][kTile];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const long long row0 = r0 + (long long)blockIdx.y * kTile, col0 = (long long)blockIdx.x * kTile;
    // The element this thread loads per k-step: row and sample (t & 63) of the tile, columns (t >> 6) + 4 q.
    const long long r_load = row0 + (t & 63), k_load = col0 + (t & 63);
    const long long panel = dft_s::idiv(r_load, dft_s::kTileRows), lane = r_load - panel * dft_s::kTileRows;
    const bool r_in = r_load < r1, k_in = k_load < n;
    double acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;
    }
    const unsigned char* const skip = zero == nullptr ? nullptr : zero + blockIdx.y * dft_s::k_steps(F);
    long long s = 0;
    for (long long f0 = 0; f0 < F; f0 += kStep, ++s) {
        if (skip != nullptr && skip[s] != 0) continue;  // every product +-0: no element changes (the block's flag)
        const long long left = F - f0;
        const int depth = left < kStep ? (int)left : kStep;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int ff = (t >> 6) + 4 * q;
            const long long f = f0 + ff;
            a_tile[ff][t & 63] = (ff < depth && r_in) ? A[(panel * F + f) * dft_s::kTileRows + lane] : 0.0;
            b_tile[ff][t & 63] = (ff < depth && k_in) ? B[f * n + k_load] : 0.0;
        }
        __syncthreads();
        for (int ff = 0; ff < depth; ++ff) {
            double a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = a_tile[ff][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = b_tile[ff][tx + 16 * j];
            dft_s::mac_column<EMU, 0>(acc, a, b[0]);
            dft_s::mac_column<EMU, 1>(acc, a, b[1]);
            dft_s::mac_column<EMU, 2>(acc, a, b[2]);
            dft_s::mac_column<EMU, 3>(acc, a, b[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const long long r = row0 + ty + 16 * i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long long k = col0 + tx + 16 * j;
            if (r < r1 && k < n) T[(r - r0) * n + k] = acc[i][j];
        }
    }
}

// Block (s, y): flags[y gridDim.x + s] for the row tile y of [r0, r1) (its rows r0 + 64 y to r0 + 64 y + 63 below r1)
// and the k-step s (the folded columns 16 s to 16 s + 15 below F); each thread tests the 4 weights that s_gemm's
// thread loads, the block's verdict by __syncthreads_or.
__global__ void __launch_bounds__(256) s_tile_flags(const double* __restrict__ A, long long F, long long r0,
                                                    long long r1, unsigned char* __restrict__ flags) {
    using dft_s::kStep;
    using dft_s::kTile;
    const int t = threadIdx.x;
    const long long r = r0 + (long long)blockIdx.y * kTile + (t & 63);
    const long long panel = dft_s::idiv(r, dft_s::kTileRows), lane = r - panel * dft_s::kTileRows;
    int nonzero = 0;
    if (r < r1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const long long f = (long long)blockIdx.x * kStep + (t >> 6) + 4 * q;
            if (f < F && nonzero_t(A[(panel * F + f) * dft_s::kTileRows + lane])) nonzero = 1;
        }
    }
    nonzero = __syncthreads_or(nonzero);
    if (t == 0) flags[(long long)blockIdx.y * gridDim.x + blockIdx.x] = nonzero ? 0 : 1;
}

// One thread per sample k: T_re and T_im hold the packed rows [r0, r1) (row r at (r - r0) n), X_re and X_im the
// components (component c at c n).
template <int VAR>
__global__ void __launch_bounds__(256) s_accumulate(const double* __restrict__ u, long long n,
                                                    const double* __restrict__ l_kept, const double* __restrict__ T_re,
                                                    const double* __restrict__ T_im, long long r0, long long r1,
                                                    long long C, double* __restrict__ X_re,
                                                    double* __restrict__ X_im) {
    const long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double u_k = u[k];
    double u_hi, u_lo, cs = 0.0, sn = 0.0;
    dft_s::split(u_k, u_hi, u_lo);
    long long i = dft_s::idiv(r0, C), c = r0 - i * C, row = -1;
    for (long long r = r0; r < r1; ++r) {
        if (i != row) {
            const double l_i = l_kept[i];
            double l_hi, l_lo;
            dft_s::split(l_i, l_hi, l_lo);
            dft_phasor::cos_sin<VAR>(dft_s::reduced_turns(u_k, u_hi, u_lo, l_i, l_hi, l_lo), cs, sn);
            row = i;
        }
        const double tre = T_re[(r - r0) * n + k], tim = T_im[(r - r0) * n + k];
        const long long x = c * n + k;
        X_re[x] = dft_s::add(X_re[x], dft_s::sub(dft_s::mul(cs, tre), dft_s::mul(sn, tim)));
        X_im[x] = dft_s::add(X_im[x], dft_s::add(dft_s::mul(cs, tim), dft_s::mul(sn, tre)));
        if (++c == C) {
            c = 0;
            ++i;
        }
    }
}

// One thread per sample k; corr_idx[2 p + 0 or 1] the component of polarization p's real or imaginary part (-1:
// none), corr_sign[2 p + 0 or 1] its sign.
__global__ void __launch_bounds__(256) s_finalize(const double* __restrict__ X_re, const double* __restrict__ X_im,
                                                  long long n, const long long* __restrict__ corr_idx,
                                                  const double* __restrict__ corr_sign, long long n_pol,
                                                  double* __restrict__ out) {
    const long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (k >= n) return;
    for (long long p = 0; p < n_pol; ++p) {
        const long long i_re = corr_idx[2 * p], i_im = corr_idx[2 * p + 1];
        double re = 0.0, im = 0.0;
        if (i_re >= 0) {
            const double sign = corr_sign[2 * p];
            re = dft_s::mul(sign, X_re[i_re * n + k]);
            im = dft_s::mul(sign, X_im[i_re * n + k]);
        }
        if (i_im >= 0) {  // i X = -X_im + i X_re
            const double sign = corr_sign[2 * p + 1];
            re = dft_s::sub(re, dft_s::mul(sign, X_im[i_im * n + k]));
            im = dft_s::add(im, dft_s::mul(sign, X_re[i_im * n + k]));
        }
        out[(k * n_pol + p) * 2] = re;
        out[(k * n_pol + p) * 2 + 1] = im;
    }
}
