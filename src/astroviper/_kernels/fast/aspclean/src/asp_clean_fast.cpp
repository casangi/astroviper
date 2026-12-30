// Fast CPU implementation of the Asp (Coral) model update.
//
// The algorithm, its control flow and every floating-point expression that
// feeds a decision or an output are those of the reference, asp_clean.cpp of
// deconvolvers/aspclean at e0c0d126 (casangi/astroviper#410,
// asp_min_mask_coverage), so the model, the residual, the components and the
// history are the same bits. A call with a value that is not finite (or of
// magnitude 2^64 or more) where the transforms would read it is the
// reference's to run (needs_reference): only on such values can a NaN's sign
// bit or payload differ. What changes is how the work is done:
//  * the 2-D transforms are those of asp_fft2.hpp: pocketfft's own 1-D plans
//    (bit-identical lines), pruned to the rows that are non-zero on input or
//    read on output, fused with the products of the spectra and with the
//    passes that consume the inverse rows (peak searches, residual updates,
//    noise samples), and threaded over row and column blocks;
//  * the search convolves the residual with the initial scales only on the
//    rows of their mask boxes and searches each row as it is made: the
//    smoothed residuals are never stored;
//  * the elementwise passes (point and scale updates, residual-shaped
//    components and their Jacobian, model updates) run on all threads; the
//    peak searches run on row blocks and merge the per-row extrema in scan
//    order (the first pixel that reaches an extreme, as the serial scan);
//  * the share of a Gaussian on the mask (maskCoverage) makes its row sums in
//    parallel and adds them serially, in the reference's order;
//  * every other sum stays serial, in the reference's order: their rounding
//    feeds the stop tests and the fits; but the sum of squares that a
//    Hogbom-mode point iteration hands the divergence test (lane U1): one
//    threaded pass over the scale-0 box gives the masked extrema, the next
//    scale-0 search and that sum, added by rows, with a radius that bounds
//    its distance to the reference's serial sum; the test
//    (aspdev::CertifiedStopTest) decides only when every sum in the radius
//    decides alike, and otherwise takes the serial sum of the residual it
//    reads (unchanged since the pass), or the plane is run again from its
//    inputs without the pass (clean_plane), so the bits are the reference's;
//  * the Levenberg-Marquardt fit of the residual-shaped components reuses the
//    misfit of a point it has evaluated (the same inputs give the same bits);
//  * work buffers persist across iterations.

#include "asp_clean_fast.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "asp_fft.hpp"
#include "asp_fft2.hpp"
#include "asp_lbfgs.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"
#include "strict_fp.hpp"
#include "asp_certified.hpp"
#if ASP_DEVICE
#include "asp_device.hpp"
#endif

namespace aspclean_fast {

// Lane U1, tests only: the calling thread's knobs and counts (_aspclean_fast_ext._with_force; null: none).
namespace {
thread_local CertifiedCall* tl_certified_call = nullptr;
}  // namespace

CertifiedCall* certified_call() { return tl_certified_call; }
CertifiedCallScope::CertifiedCallScope(CertifiedCall* call) : previous_(tl_certified_call) { tl_certified_call = call; }
CertifiedCallScope::~CertifiedCallScope() { tl_certified_call = previous_; }

namespace {

using aspfft::cd;
using aspfft2::Buf;
using aspfft2::cv;
using cpx = aspfft2::cx;
using aspfft2::VL;
using aspfft2::parallel_for;
using aspfft2::threads_for;
namespace pd = pocketfft::detail;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kSqrtTwoPi = 2.5066282746310002;
constexpr double kMaskThreshold = 0.99;
constexpr double kElemGrain = 32768.0;  // elementwise work per thread

struct Mat {
    int nx = 0, ny = 0;
    std::vector<double> d;
    Mat() = default;
    Mat(int nx_, int ny_) : nx(nx_), ny(ny_), d(static_cast<std::size_t>(nx_) * ny_, 0.0) {}
    double& operator()(int i, int j) { return d[static_cast<std::size_t>(j) * nx + i]; }
    double operator()(int i, int j) const { return d[static_cast<std::size_t>(j) * nx + i]; }
    std::size_t size() const { return d.size(); }
};

struct Box {
    int i0 = 0, j0 = 0, i1 = -1, j1 = -1;
};

// static_cast<int>(v) as the reference's compiled code computes it, where v
// can lie outside the range of int: the scale sizes of asp_psf_width or of
// the width of a PSF much wider than the image (2^31 / 3 px and more), and a
// fitted scale that runs away (1e36 for PSFs near 2^64). The reference's cast
// is undefined there; compiled, it is the target's conversion instruction,
// whose result this returns in defined C++: INT_MIN on x86 (cvttsd2si's
// integer indefinite, NaN too), the saturated value on AArch64 (fcvtzs, NaN
// 0). Elsewhere it is the reference's cast itself.
inline int compiled_int(double v) {
    if (v > -2147483649.0 && v < 2147483648.0) return static_cast<int>(v);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    return std::numeric_limits<int>::min();
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (std::isnan(v)) return 0;
    return v < 0.0 ? std::numeric_limits<int>::min() : std::numeric_limits<int>::max();
#else
    return static_cast<int>(v);
#endif
}

// v modulo 2^32 as an int: the reference's int arithmetic on the values of
// compiled_int, which overflows there (undefined; compiled, it wraps).
inline int wrapped(long long v) { return static_cast<int>(static_cast<unsigned int>(v)); }

void verify_box(int& blc0, int& blc1, int& trc0, int& trc1, int nx, int ny) {
    blc0 = std::max(0, std::min(blc0, nx - 1));
    blc1 = std::max(0, std::min(blc1, ny - 1));
    trc0 = std::max(blc0, std::min(trc0, nx - 1));
    trc1 = std::max(blc1, std::min(trc1, ny - 1));
}

std::vector<double> gaussian_profile(int n, int c, double sigma, int lo, int hi) {
    std::vector<double> row(static_cast<std::size_t>(n), 0.0);
    lo = std::max(lo, 0);
    hi = std::min(hi, n - 1);
    if (sigma == 0.0) {
        if (c >= 0 && c < n) row[static_cast<std::size_t>(c)] = 1.0;
        return row;
    }
    const double inv2s2 = 0.5 / (sigma * sigma);
    for (int i = lo; i <= hi; ++i) {
        const double d = static_cast<double>(i - c);
        row[static_cast<std::size_t>(i)] = std::exp(-d * d * inv2s2);
    }
    return row;
}

double lap(std::chrono::steady_clock::time_point& start) {
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - start).count();
    start = now;
    return dt;
}

int good_fft_size(int n) {
    return static_cast<int>(pocketfft::detail::util::good_size_cmplx(static_cast<std::size_t>(std::max(n, 1))));
}

struct FftThreads {
    int total = 1;
    const std::atomic<int>* active = nullptr;
    std::size_t get() const {
        const int n = active ? std::max(1, active->load(std::memory_order_relaxed)) : 1;
        return static_cast<std::size_t>(std::max(1, total / n));
    }
};

// PSF Gaussian width (mean FWHM in pixels) that seeds the initial scales: the
// reference's psf_gaussian_width, verbatim.
double psf_gaussian_width(const double* psf, int nx, int ny) {
    // Locate the PSF peak (expected near the centre, value ~ 1).
    int px = nx / 2, py = ny / 2;
    double peak = astroviper::scalar_load(psf, static_cast<std::size_t>(py) * nx + px);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const double v = astroviper::scalar_load(psf, static_cast<std::size_t>(j) * nx + i);
            if (v > peak) { peak = v; px = i; py = j; }
        }
    if (peak <= 0.0) return std::max(1.0, 2.5 * std::abs(astroviper::scalar_load(psf, 0)) + 1.0);

    // Quadratic-in-log least-squares fit of the main lobe:
    //   ln(psf/peak) ~ a0 + a1 dx + a2 dy + a3 dx^2 + a4 dx dy + a5 dy^2
    const double cutoff = 0.35;  // CASA psfcutoff
    const int win = std::max(4, std::min(nx, ny) / 4);
    double A[6][7] = {{0}};  // augmented normal equations
    int npts = 0;
    for (int dj = -win; dj <= win; ++dj) {
        const int j = py + dj;
        if (j < 0 || j >= ny) continue;
        for (int di = -win; di <= win; ++di) {
            const int i = px + di;
            if (i < 0 || i >= nx) continue;
            const double val = astroviper::scalar_load(psf, static_cast<std::size_t>(j) * nx + i) / peak;
            if (val <= cutoff) continue;
            const double dx = di, dy = dj;
            const double basis[6] = {1.0, dx, dy, dx * dx, dx * dy, dy * dy};
            const double lz = std::log(val);
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) A[r][c] += basis[r] * basis[c];
                A[r][6] += basis[r] * lz;
            }
            ++npts;
        }
    }

    auto fwhm_fallback = [&]() {
        // Count main-lobe pixels above half maximum along the peak row/column.
        int wx = 1, wy = 1;
        for (int i = px + 1; i < nx && astroviper::scalar_load(psf, static_cast<std::size_t>(py) * nx + i) / peak > 0.5; ++i) ++wx;
        for (int i = px - 1; i >= 0 && astroviper::scalar_load(psf, static_cast<std::size_t>(py) * nx + i) / peak > 0.5; --i) ++wx;
        for (int j = py + 1; j < ny && astroviper::scalar_load(psf, static_cast<std::size_t>(j) * nx + px) / peak > 0.5; ++j) ++wy;
        for (int j = py - 1; j >= 0 && astroviper::scalar_load(psf, static_cast<std::size_t>(j) * nx + px) / peak > 0.5; --j) ++wy;
        return std::ceil((wx + wy) / 2.0);
    };

    if (npts < 6) return std::max(1.0, fwhm_fallback());

    // Gaussian elimination with partial pivoting on the 6x6 system.
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        for (int r = col + 1; r < 6; ++r)
            if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        if (std::fabs(A[piv][col]) < 1e-12) return std::max(1.0, fwhm_fallback());
        for (int c = 0; c < 7; ++c) std::swap(A[col][c], A[piv][c]);
        for (int r = 0; r < 6; ++r) {
            if (r == col) continue;
            const double f = A[r][col] / A[col][col];
            for (int c = col; c < 7; ++c) A[r][c] -= f * A[col][c];
        }
    }
    const double a3 = A[3][6] / A[3][3];
    const double a4 = A[4][6] / A[4][4];
    const double a5 = A[5][6] / A[5][5];

    // psf ~ exp(a3 dx^2 + a4 dx dy + a5 dy^2) = exp(-(M)) with
    // M = [[-a3, -a4/2], [-a4/2, -a5]] positive definite for a peak.
    const double Mxx = -a3, Myy = -a5, Mxy = -a4 / 2.0;
    const double tr = Mxx + Myy;
    const double det = Mxx * Myy - Mxy * Mxy;
    const double disc = std::sqrt(std::max(0.0, tr * tr / 4.0 - det));
    const double mu1 = tr / 2.0 + disc;
    const double mu2 = tr / 2.0 - disc;
    if (!(mu1 > 0.0 && mu2 > 0.0)) return std::max(1.0, fwhm_fallback());

    // sigma_i = 1/sqrt(2 mu_i); FWHM_i = 2 sqrt(2 ln2) sigma_i.
    const double k = 2.0 * std::sqrt(2.0 * std::log(2.0));
    const double fwhm1 = k / std::sqrt(2.0 * mu1);
    const double fwhm2 = k / std::sqrt(2.0 * mu2);
    return std::max(1.0, std::ceil((fwhm1 + fwhm2) / 2.0));
}

// ---------------------------------------------------------------------------
// Masked extrema of find_max_abs_mask_box (reference), by rows. The serial
// scan keeps the first pixel in row-major order that beats the running
// extreme (strict comparisons, NaN never), from 0 at (0, 0) (or the value at
// (0, 0) when the box is the whole image). Each row's first strict extreme,
// merged in row order with the same strict test, is the same pixel.
// ---------------------------------------------------------------------------
struct RowExtrema {
    double mx = -std::numeric_limits<double>::infinity();
    double mn = std::numeric_limits<double>::infinity();
    int mxI = -1, mnI = -1;
};

template <typename V>
inline RowExtrema row_extrema(const V* arow, const double* wrow, int i0, int i1) {
    RowExtrema e;
    for (int i = i0; i <= i1; ++i) {
        const double v = static_cast<double>(arow[i]) * wrow[i];
        if (v > e.mx) { e.mx = v; e.mxI = i; }
        if (v < e.mn) { e.mn = v; e.mnI = i; }
    }
    return e;
}

// Merge of the rows j0.. of a box into find_max_abs_mask_box's result.
inline void merge_extrema(const RowExtrema* rows, int j0, int nrows, double start, double& maxAbs, int& posI,
                          int& posJ) {
    double mn = start, mx = start;
    int mnI = 0, mnJ = 0, mxI = 0, mxJ = 0;
    for (int r = 0; r < nrows; ++r) {
        const RowExtrema& e = rows[r];
        if (e.mxI >= 0 && e.mx > mx) { mx = e.mx; mxI = e.mxI; mxJ = j0 + r; }
        if (e.mnI >= 0 && e.mn < mn) { mn = e.mn; mnI = e.mnI; mnJ = j0 + r; }
    }
    maxAbs = mx; posI = mxI; posJ = mxJ;
    if (std::abs(mn) > std::abs(mx)) { maxAbs = mn; posI = mnI; posJ = mnJ; }
}

template <typename V>
void find_max_abs_mask_box(const V* a, const Mat& w, const Box& box, double& maxAbs, int& posI, int& posJ,
                           std::size_t nthreads, std::vector<RowExtrema>& scratch) {
    const int nx = w.nx, ny = w.ny;
    double start = 0.0;
    if (box.i0 == 0 && box.j0 == 0 && box.i1 == nx - 1 && box.j1 == ny - 1)
        start = static_cast<double>(a[0]) * w(0, 0);
    const int nrows = std::max(0, box.j1 - box.j0 + 1);
    scratch.resize(static_cast<std::size_t>(nrows));
    const double work = double(nrows) * std::max(0, box.i1 - box.i0 + 1);
    parallel_for(threads_for(nthreads, work, kElemGrain), static_cast<std::size_t>(nrows),
                 [&](std::size_t b, std::size_t e) {
                     for (std::size_t r = b; r < e; ++r) {
                         const int j = box.j0 + static_cast<int>(r);
                         scratch[r] = row_extrema(a + static_cast<std::size_t>(j) * nx,
                                                  w.d.data() + static_cast<std::size_t>(j) * nx, box.i0, box.i1);
                     }
                 });
    merge_extrema(scratch.data(), box.j0, nrows, start, maxAbs, posI, posJ);
}

// ---------------------------------------------------------------------------
// The box pass (lane U1): in one threaded pass over the rows of the scale-0
// box, the values that peakResidualMasked and the next scale-0
// find_max_abs_mask_box take from the same v = double(a) * w, and the box's
// sum of v * v.
//  * Extrema: each row's first strict maximum and minimum with its column
//    (as row_extrema), merged in row order. From peakResidualMasked's start
//    (+0, strict) they are its maxVal and minVal; from find_max_abs_mask_box's
//    start, its result (asp-gpu DESIGN §4 P3, Lemma L1): the serial scans'
//    bits, ties and signed zeros included.
//  * The sum: each row's v * v added from +0 in column order, the rows' sums
//    added in row order on the calling thread. Every term passes through at
//    most n - 1 additions, so the reference's serial sum of the same n terms
//    lies within 4 n u of this sum (aspdev::Sum, whose comment has the bound,
//    proved for n <= 2^33: clean_plane_fast's eligibility).
//    A row is one thread's whatever the thread count, so the extrema, the sum
//    and its radius are the same bits at any number of threads.
//  * The mask (U1.2): w's rows, or the same rows as bytes (ByteMask), read as
//    the literals 1.0 and +0.0 that they stand for: then v = double(a) *
//    (b ? 1.0 : 0.0) is double(a) * w, the same multiplication of the same
//    operands, in 9 bytes per pixel instead of 16.
// ---------------------------------------------------------------------------
struct BoxPass {
    double maxVal = 0.0, minVal = 0.0;  // peakResidualMasked's (start +0)
    double search = 0.0;                // find_max_abs_mask_box's maxAbs, at (searchI, searchJ)
    int searchI = 0, searchJ = 0;
    double sum = 0.0, radius = 0.0;  // the box's sum of squares, and its radius (aspdev::Sum)
};

inline double mask_value(double w) { return w; }
inline double mask_value(std::uint8_t b) { return b ? 1.0 : 0.0; }

// The box rows of a scale-0 mask as bytes (nx per row): 1 for 1.0, 0 for +0.0.
struct ByteMask {
    std::vector<std::uint8_t> b;
    int j0 = 0, nx = 0;
    const std::uint8_t* row(int j) const { return b.data() + static_cast<std::size_t>(j - j0) * nx; }
};

// `out` from w's values in box, if each is the bits of 1.0 or of +0.0 (so the
// bytes stand for them exactly), else false. With maskThreshold_ > 0 (always:
// 0.99) setInitScaleMasks writes only those two literals into the scale-0 mask
// and zeroBox +0.0; the check keeps any other mask on the double rows.
inline bool byte_mask(const Mat& w, const Box& box, ByteMask& out) {
    const int nrows = std::max(0, box.j1 - box.j0 + 1);
    out.j0 = box.j0;
    out.nx = w.nx;
    out.b.assign(static_cast<std::size_t>(nrows) * static_cast<std::size_t>(w.nx), 0);
    constexpr std::uint64_t kOne = 0x3FF0000000000000ull;
    for (int j = box.j0; j <= box.j1; ++j) {
        const double* wrow = w.d.data() + static_cast<std::size_t>(j) * w.nx;
        std::uint8_t* brow = out.b.data() + static_cast<std::size_t>(j - box.j0) * w.nx;
        for (int i = box.i0; i <= box.i1; ++i) {
            std::uint64_t bits;
            std::memcpy(&bits, wrow + i, sizeof bits);
            if (bits != kOne && bits != 0) return false;
            brow[i] = bits == kOne;
        }
    }
    return true;
}

// rowOf(j): row j of the mask (double or byte items), read at the box's columns.
template <typename V, typename RowOf>
BoxPass box_pass(const V* a, RowOf rowOf, int nx, int ny, const Box& box, std::size_t nthreads,
                 std::vector<RowExtrema>& rows, std::vector<double>& sums) {
    const int nrows = std::max(0, box.j1 - box.j0 + 1);
    const int ncols = std::max(0, box.i1 - box.i0 + 1);
    rows.resize(static_cast<std::size_t>(nrows));
    sums.resize(static_cast<std::size_t>(nrows));
    parallel_for(threads_for(nthreads, double(nrows) * ncols, kElemGrain), static_cast<std::size_t>(nrows),
                 [&](std::size_t b, std::size_t e) {
                     for (std::size_t r = b; r < e; ++r) {
                         const int j = box.j0 + static_cast<int>(r);
                         const V* arow = a + static_cast<std::size_t>(j) * nx;
                         const auto* wrow = rowOf(j);
                         RowExtrema ex;
                         double s = 0.0;
                         for (int i = box.i0; i <= box.i1; ++i) {
                             const double v = static_cast<double>(arow[i]) * mask_value(wrow[i]);
                             s += v * v;
                             if (v > ex.mx) { ex.mx = v; ex.mxI = i; }
                             if (v < ex.mn) { ex.mn = v; ex.mnI = i; }
                         }
                         rows[r] = ex;
                         sums[r] = s;
                     }
                 });
    BoxPass p;
    double sum = 0.0;
    for (int r = 0; r < nrows; ++r) {
        const RowExtrema& e = rows[static_cast<std::size_t>(r)];
        if (e.mxI >= 0 && e.mx > p.maxVal) p.maxVal = e.mx;
        if (e.mnI >= 0 && e.mn < p.minVal) p.minVal = e.mn;
        sum += sums[static_cast<std::size_t>(r)];
    }
    double start = 0.0;
    if (box.i0 == 0 && box.j0 == 0 && box.i1 == nx - 1 && box.j1 == ny - 1)
        start = static_cast<double>(a[0]) * mask_value(rowOf(0)[0]);
    merge_extrema(rows.data(), box.j0, nrows, start, p.search, p.searchI, p.searchJ);
    p.sum = sum;
    // 4 n u is exact (n < 2^53); its product with the sum rounds once (aspdev::Sum's proof allows for it)
    p.radius = (4.0 * (static_cast<double>(nrows) * static_cast<double>(ncols)) * 0x1p-53) * sum;
    return p;
}

// Whether the calling thread's floating-point state is the default one, the
// only one under which the radius of a box pass's sum is proved (rounding to
// nearest, no flush to zero, no denormals-are-zero; x86-64 MXCSR) and every
// exception is masked (the box pass's own arithmetic, the radius and the
// interval ends, then never traps where the reference's serial bookkeeping
// would not). On other hosts the box pass is not used. kFpControlBits (FTZ 0x8000,
// RC 0x6000, DAZ 0x0040) is aspdev::kFpStateBits of asp_device.hpp, the dev
// module's device route, which this module cannot include (a test pins the two
// equal); kFpExceptionMasks are PM, UM, OM, ZM, DM and IM (0x1000 to 0x0080).
// On AArch64 the same holds with FPCR: kFpcrControlBits (FZ, RMode, DN, and
// FEAT_AFP's AH and FIZ) clear, which is aspdev::kFpcrStateBits (a test pins
// the two equal), and no trap enabled (kFpcrTrapEnables: IOE, DZE, OFE, UFE,
// IXE, IDE).
constexpr unsigned int kFpControlBits = 0xE040u;
constexpr unsigned int kFpExceptionMasks = 0x1F80u;
constexpr std::uint64_t kFpcrControlBits = 0x03C00003u;
constexpr std::uint64_t kFpcrTrapEnables = 0x9F00u;
inline bool default_fp_state() {
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned int csr = aspfft2::fp_state();
    return (csr & kFpControlBits) == 0 && (csr & kFpExceptionMasks) == kFpExceptionMasks;
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr & kFpcrControlBits) == 0 && (fpcr & kFpcrTrapEnables) == 0;
#else
    return false;
#endif
}

// ---------------------------------------------------------------------------
// 2-D forward transform of a real image (aspfft::rfft2_half, bit for bit) into
// `out` ([ny][nx/2 + 1]); rows for which data(j) is false are +0 rows and get
// the zero-row spectrum, the others are written by load(j, dst).
// ---------------------------------------------------------------------------
template <typename Data, typename Load>
void forward2d(int nx, int ny, std::size_t nthreads, Data&& data, Load&& load, cpx* out) {
    const std::size_t hx = static_cast<std::size_t>(nx) / 2 + 1;
    std::vector<int> rows;
    rows.reserve(static_cast<std::size_t>(ny));
    for (int j = 0; j < ny; ++j)
        if (data(j)) rows.push_back(j);
    const std::vector<cpx>& z = aspfft2::zero_row(static_cast<std::size_t>(nx));
    for (int j = 0; j < ny; ++j)
        if (!data(j)) std::copy(z.begin(), z.end(), out + static_cast<std::size_t>(j) * hx);
    aspfft2::r2c_rows(static_cast<std::size_t>(nx), rows.size(), nthreads,
                      [&](std::size_t r, double* dst) { load(rows[r], dst); },
                      [&](std::size_t r) { return out + static_cast<std::size_t>(rows[r]) * hx; });
    auto plan = pd::get_plan<pd::pocketfft_c<double>>(static_cast<std::size_t>(ny));
    aspfft2::column_blocks(hx, static_cast<std::size_t>(ny), 1, nthreads,
                           [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                               cv* F = bufs[0].data();
                               aspfft2::gather(out, hx, k0, nl, 0, static_cast<std::size_t>(ny), F);
                               plan->exec(F, 1.0, true);
                               aspfft2::scatter(F, 0, static_cast<std::size_t>(ny), out, hx, k0, nl);
                           });
}

// PSF cutout spectra of the objective (PsfCutoutSpectra of the reference),
// cached per grid with the same eviction (8 entries, oldest first).
struct CutoutSpectra {
    const double* psf = nullptr;
    int nx = 0, ny = 0;
    const FftThreads* threads = nullptr;
    std::deque<std::pair<std::pair<int, int>, Buf<cpx>>> cache;

    const cpx* get(int lx, int ly) {
        for (auto& entry : cache)
            if (entry.first.first == lx && entry.first.second == ly) return entry.second.data();
        const int cxp = nx / 2, cyp = ny / 2;
        const int hx = (lx - 1) / 2, hy = (ly - 1) / 2;
        Buf<cpx> spec(static_cast<std::size_t>(lx / 2 + 1) * ly);
        // grid row (dj + ly) % ly holds PSF row cy + dj for |dj| <= hy inside the PSF image
        std::vector<int> srcRow(static_cast<std::size_t>(ly), -1);
        for (int dj = -hy; dj <= hy; ++dj) {
            const int pj = cyp + dj;
            if (pj < 0 || pj >= ny) continue;
            srcRow[static_cast<std::size_t>((dj + ly) % ly)] = pj;
        }
        forward2d(lx, ly, threads->get(), [&](int r) { return srcRow[static_cast<std::size_t>(r)] >= 0; },
                  [&](int r, double* dst) {
                      std::fill_n(dst, lx, 0.0);
                      const double* prow = psf + static_cast<std::size_t>(srcRow[static_cast<std::size_t>(r)]) * nx;
                      for (int di = -hx; di <= hx; ++di) {
                          const int pi = cxp + di;
                          if (pi < 0 || pi >= nx) continue;
                          dst[(di + lx) % lx] = prow[pi];
                      }
                  },
                  spec.data());
        if (cache.size() >= 8) cache.pop_front();
        cache.emplace_back(std::make_pair(lx, ly), std::move(spec));
        return cache.back().second.data();
    }
};

// Work buffers of the objective (persist across evaluations).
struct ObjWork {
    Buf<cpx> UA, UD;
    Buf<double> CA, CD;
};

// ---------------------------------------------------------------------------
// The per-Aspen objective (AspObjective of the reference): the same values;
// (Aspen (*) psf) and its scale derivative are computed only on the grid rows
// and columns the sum reads, with both spectra built and inverted column
// block by column block.
// ---------------------------------------------------------------------------
template <typename T>
struct FastObjective {
    const T* dirty;
    CutoutSpectra& psfCutouts;
    const Buf<cpx>& psfXfrPad;
    int padNx, padNy;
    int nx, ny;
    int cx, cy;
    double inv_rescale;
    const FftThreads& threads;
    ObjWork& ws;
#if ASP_DEVICE
    // asp=gpu: makes the host's psfXfrPad when the device holds it (empty: the host has it), before its padded branch.
    std::function<void()> needPsfXfrPad;
    // asp=gpu's "objective" pass (empty: none): whether the device takes an evaluation on the grid lx x ly (padded:
    // the padded branch) with nr x nc rows and columns to sum, decided before the host's PSF spectrum is taken (a
    // padded evaluation on the device needs no host psfXfrPad, R3); then its transforms on the device, CA and CD made
    // there (true; it throws DeviceFailure when it cannot run after deviceTakes said it would).
    std::function<bool(int, int, bool, int, int)> deviceTakes;
    std::function<bool(const aspdev::ObjectiveGrid&, Buf<double>&, Buf<double>&)> deviceSpectra;
#endif

    double operator()(const std::vector<double>& x, std::vector<double>& grad) const {
        const double amp = x[0];
        double asc = std::fabs(x[1]);
        if (!std::isfinite(amp) || asc < 1e-3) asc = 1e-3;

        const double sigma5 = 5.0 * asc / 2.0;
        // The reference's box, also for a scale beyond the range of int
        // (compiled_int, wrapped): then maxI (maxJ) is INT_MIN on x86, and the
        // box is empty.
        const int minI = std::max(0, compiled_int(cx - sigma5));
        const int maxI = std::min(nx - 1, compiled_int(cx + sigma5));
        const int minJ = std::max(0, compiled_int(cy - sigma5));
        const int maxJ = std::min(ny - 1, compiled_int(cy + sigma5));
        const int bx = wrapped(static_cast<long long>(maxI) - minI + 1);
        const int by = wrapped(static_cast<long long>(maxJ) - minJ + 1);
        int lx = good_fft_size(wrapped(2LL * bx - 1)), ly = good_fft_size(wrapped(2LL * by - 1));
        const bool padded = static_cast<double>(lx) * ly >= static_cast<double>(padNx) * padNy;
        int ox = -minI, oy = -minJ, px = 0, py = 0;
        if (padded) {
            lx = padNx; ly = padNy; ox = 0; oy = 0; px = minI; py = minJ;
        }
#if ASP_DEVICE
        // asp=gpu: whether the "objective" pass takes this evaluation, before the PSF spectrum is taken (R3)
        const int deviceNr = maxJ > minJ ? maxJ - minJ : 0, deviceNc = maxI > minI ? maxI - minI : 0;
        const bool onDevice =
            deviceNr > 0 && deviceNc > 0 && deviceTakes && deviceTakes(lx, ly, padded, deviceNr, deviceNc);
        if (padded && needPsfXfrPad && !onDevice) needPsfXfrPad();
#endif
        const cpx* psfFT = padded ? psfXfrPad.data() : psfCutouts.get(lx, ly);
        const int hx = lx / 2 + 1;

        const double inv_s2 = 1.0 / (asc * asc);
        const double inv2s2 = 0.5 * inv_s2;
        std::vector<double> gx(lx, 0.0), gy(ly, 0.0), hxv(lx, 0.0), hy(ly, 0.0);
        for (int i = minI; i <= maxI; ++i) {
            const double d = static_cast<double>(i - cx);
            const int k = px + i - minI;
            gx[k] = std::exp(-d * d * inv2s2);
            hxv[k] = d * d * inv_s2 * gx[k];
        }
        for (int j = minJ; j <= maxJ; ++j) {
            const double d = static_cast<double>(j - cy);
            const int k = py + j - minJ;
            gy[k] = std::exp(-d * d * inv2s2);
            hy[k] = d * d * inv_s2 * gy[k];
        }
        const std::vector<cd> Gx = aspfft::rfft1d_half(gx);
        const std::vector<cd> Hx = aspfft::rfft1d_half(hxv);
        const std::vector<cd> Gy = aspfft::fft1d_forward(gy);
        const std::vector<cd> Hy = aspfft::fft1d_forward(hy);

        const double norm = 1.0 / (kSqrtTwoPi * asc);
        const double dnorm = norm / asc;
        // The sum reads grid rows j + oy, j in [minJ, maxJ), and columns
        // i + ox, i in [minI, maxI) (none for an empty box).
        const int r0 = minJ + oy, nr = maxJ > minJ ? maxJ - minJ : 0;
        const int c0 = minI + ox, nc = maxI > minI ? maxI - minI : 0;
        const std::size_t nthreads = threads.get();
#if ASP_DEVICE
        if (onDevice &&
            deviceSpectra(aspdev::ObjectiveGrid{lx, ly, padded, psfFT, &Gx, &Hx, &Gy, &Hy, norm, dnorm, r0, nr, c0, nc},
                          ws.CA, ws.CD)) {
        } else  // asp=gpu's "objective" pass made CA and CD
#endif
        if (nr > 0 && nc > 0) {
            ws.UA.resize(static_cast<std::size_t>(nr) * hx);
            ws.UD.resize(static_cast<std::size_t>(nr) * hx);
            auto plan = pd::get_plan<pd::pocketfft_c<double>>(static_cast<std::size_t>(ly));
            aspfft2::column_blocks(
                static_cast<std::size_t>(hx), static_cast<std::size_t>(ly), 2, nthreads,
                [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                    cv* SA = bufs[0].data();
                    cv* SD = bufs[1].data();
                    const cv gxk = aspfft2::vlanes(Gx.data(), k0, nl);
                    const cv hxk = aspfft2::vlanes(Hx.data(), k0, nl);
                    for (int ky = 0; ky < ly; ++ky) {
                        const cv gyk = aspfft2::vbroadcast(Gy[static_cast<std::size_t>(ky)]);
                        const cv hyk = aspfft2::vbroadcast(Hy[static_cast<std::size_t>(ky)]);
                        const cv p = aspfft2::vlanes(psfFT + static_cast<std::size_t>(ky) * hx, k0, nl);
                        const cv gg = aspfft2::vmul(gxk, gyk);
                        SA[ky] = aspfft2::vscale(aspfft2::vmul(gg, p), norm);
                        SD[ky] = aspfft2::vscale(
                            aspfft2::vmul(aspfft2::vsub(aspfft2::vadd(aspfft2::vmul(hxk, gyk), aspfft2::vmul(gxk, hyk)), gg), p),
                            dnorm);
                    }
                    plan->exec(SA, 1.0, false);
                    plan->exec(SD, 1.0, false);
                    aspfft2::scatter(SA, static_cast<std::size_t>(r0), static_cast<std::size_t>(r0 + nr), ws.UA.data(),
                                     static_cast<std::size_t>(hx), k0, nl);
                    aspfft2::scatter(SD, static_cast<std::size_t>(r0), static_cast<std::size_t>(r0 + nr), ws.UD.data(),
                                     static_cast<std::size_t>(hx), k0, nl);
                });
            ws.CA.resize(static_cast<std::size_t>(nr) * nc);
            ws.CD.resize(static_cast<std::size_t>(nr) * nc);
            const double fct = 1.0 / (static_cast<double>(lx) * static_cast<double>(ly));
            aspfft2::c2r_rows(
                static_cast<std::size_t>(lx), static_cast<std::size_t>(2 * nr), fct, nthreads,
                [&](std::size_t r) {
                    return r < static_cast<std::size_t>(nr) ? ws.UA.data() + r * hx
                                                            : ws.UD.data() + (r - nr) * hx;
                },
                [&](std::size_t r, const double* row) {
                    double* dst = r < static_cast<std::size_t>(nr) ? ws.CA.data() + r * nc
                                                                   : ws.CD.data() + (r - nr) * nc;
                    std::copy(row + c0, row + c0 + nc, dst);
                });
        }

        double func = 0.0, dA = 0.0, dS = 0.0;
        for (int j = minJ; j < maxJ; ++j) {
            const double* arow = ws.CA.data() + static_cast<std::size_t>(j - minJ) * nc;
            const double* drow2 = ws.CD.data() + static_cast<std::size_t>(j - minJ) * nc;
            const T* drow = dirty + static_cast<std::size_t>(j) * nx;
            for (int i = minI; i < maxI; ++i) {
                const double aspConvPsf = arow[i - minI];
                const double dAspConvPsf = drow2[i - minI];
                const double res = static_cast<double>(drow[i]) * inv_rescale - amp * aspConvPsf;
                func += res * res;
                dA += -2.0 * res * aspConvPsf;
                dS += -2.0 * amp * res * dAspConvPsf;
            }
        }
        grad[0] = dA;
        grad[1] = dS;
        return func;
    }
};

// ---------------------------------------------------------------------------
// The fast cleaner.
// ---------------------------------------------------------------------------
template <typename T>
class Cleaner {
public:
    Cleaner(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nx, int ny, double gain, double threshold,
            int max_iter_per_cycle_updated, double asp_fused_threshold, double asp_psf_width, int asp_largest_scale,
            int asp_stop_point_mode, int asp_scale_normalization_method, bool asp_stop_after_hogbom_run,
            bool verbose, const deconvolvers::DivergenceControl<double>& divergence, const FftThreads& fft_threads,
            const AspOptions& options = AspOptions{})
        : residual_(residual), model_(model), psf_(psf), mask_(mask), nx_(nx), ny_(ny), gain_(gain),
          threshold_(threshold), maxNiter_(max_iter_per_cycle_updated), fusedThreshold_(asp_fused_threshold),
          userLargestScale_(static_cast<double>(asp_largest_scale)), stopPointMode_(asp_stop_point_mode),
          normMethod_(asp_scale_normalization_method), stopAfterHogbomRun_(asp_stop_after_hogbom_run),
          verbose_(verbose), psfWidthInput_(asp_psf_width), divergence_(divergence), fftThreads_(fft_threads),
          options_(options) {}

    AspResult run() {
        auto t0 = std::chrono::steady_clock::now();
        setup();
        timing_.t_setup = lap(t0) - timing_.t_search - timing_.t_fit;
        AspResult res = timing_;
        if (noClean_) {
            res.psf_width = psfWidth_;
            res.peak_residual = 0.0;
            res.model_flux = modelSum();
            return res;
        }
        const int retval = aspclean();
#if ASP_DEVICE
        if (dev_ && dev_->on_device()) dev_->leave();  // the end of the model update: the residual back (DESIGN §5)
        ensureHostModel();                             // and the model, when a device scale update left it there
#endif
        const double t_setup = res.t_setup;
        res = timing_;
        res.t_setup = t_setup;
        res.retval = retval;
        res.stop_code = stopCode_;
        res.iterations = iteration_;
        res.peak_residual = peakResidual_;
        res.model_flux = modelSum();
        res.switched_to_hogbom = switchedToHogbom_;
        res.n_hogbom_runs = fusedThreshold_ < 0 ? 0 : static_cast<int>(nthHogbom_);
        res.psf_width = psfWidth_;
        res.components = components_;
        res.scale_noise = noiseScale_;
        return res;
    }

    // Lane U1: the plane's Hogbom-mode point iterations take the box pass (box_pass) instead of the serial
    // bookkeeping, with a certified sum of squares; clean_plane calls this for an eligible plane of the fast
    // module only. `call` (null: none) holds the tests' knobs and counts (_aspclean_fast_ext._with_force).
    void certify(CertifiedCall* call) {
        certified_ = true;
        call_ = call;
        if (call_ && call_->force.radius_scale > 1.0) radiusScale_ = call_->force.radius_scale;
    }
#if ASP_DEVICE

    // The plane's device mode (clean_plane), which the device sites below drive.
    void attach(aspdev::PlaneDevice<T>* device) { dev_ = device; }

    // The setup probe (the dev module's _pass_check, tests): setup(), then what the setup passes made as the host
    // holds it (its host copies of what the device made, made now when the setup itself did not need them).
    aspdev::SetupProbe probeSetup() {
        aspdev::SetupProbe p;
        probe_ = &p;  // the noise samples and the setup's search
        setup();
        probe_ = nullptr;
        p.noise = noiseScale_;
        p.padNx = padNx_;
        p.padNy = padNy_;
        p.noClean = noClean_;
        p.scales = static_cast<int>(initScaleMasks_.size());
        p.psfDevice = psfXfrDevice_;
        p.masksDevice = masksDevice_;
        p.psfHostCopy = psfXfrHost_;
        p.masksHostCopy = masksHost_;
        ensureHostPsfXfrPad();
        ensureHostScaleMasks();
        p.psfXfr.resize(psfXfrPad_.size());
        if (!p.psfXfr.empty()) std::memcpy(p.psfXfr.data(), psfXfrPad_.data(), psfXfrPad_.size() * sizeof(cpx));
        for (const Mat& m : initScaleMasks_) p.masks.push_back(m.d);
        for (const Box& b : initScaleMaskBoxes_) p.boxes.push_back({b.i0, b.j0, b.i1, b.j1});
        if (dev_) p.stats = dev_->stats();
        return p;
    }

    // The update probe (the dev module's _update_check, tests): setup(), then per component k (posI, posJ, scale >=
    // 0.4, factor) aspclean()'s scale branch (the profiles, their 1-D spectra and scaleUpdate), its
    // peakResidualMasked and a search of every initial scale, each one's values recorded; then the exact bounding-box
    // sum (the lazy one, from the device's rows when the device holds the residual) and the residual and the model
    // as the host holds them at the end of a model update.
    aspdev::UpdateProbe probeUpdate(const std::vector<std::array<double, 4>>& components) {
        aspdev::UpdateProbe p;
        setup();
        if (noClean_) throw std::invalid_argument("_update_check: the mask leaves nothing to clean");
        nInitScales_ = static_cast<int>(initScaleSizes_.size());
        for (const std::array<double, 4>& c : components) {
            const int posI = static_cast<int>(c[0]), posJ = static_cast<int>(c[1]);
            const double usedScale = c[2], scaleFactor = c[3];
            const std::vector<double> rx = gaussian_profile(nx_, posI, usedScale, 0, nx_ - 1);
            const std::vector<double> ry = gaussian_profile(ny_, posJ, usedScale, 0, ny_ - 1);
            std::vector<double> gx(padNx_, 0.0), gy(padNy_, 0.0);
            std::copy(rx.begin(), rx.end(), gx.begin());
            std::copy(ry.begin(), ry.end(), gy.begin());
            const std::vector<cd> X = aspfft::rfft1d_half(gx);
            const std::vector<cd> Y = aspfft::fft1d_forward(gy);
            const double norm = 1.0 / (kSqrtTwoPi * usedScale);
            scaleUpdate(X, Y, rx, ry, norm, scaleFactor);
            p.peak.push_back(peakResidualMasked());
            p.peakSigned.push_back(peakSigned_);
            p.sum.push_back(sumSquares_);
            p.radius.push_back(sumSquaresErr_);
            std::vector<double> maxima(nInitScales_, 0.0);
            std::vector<int> posMaxI(nInitScales_, 0), posMaxJ(nInitScales_, 0);
            searchScales(maxima, posMaxI, posMaxJ);
            p.maxima.push_back(maxima);
            p.posI.push_back(posMaxI);
            p.posJ.push_back(posMaxJ);
        }
        p.deviceAtEnd = dev_ && dev_->on_device();
        exactBboxSumSquares();
        p.bboxSum = bboxSumSquares_;
        if (dev_ && dev_->on_device()) dev_->leave();
        ensureHostModel();
        const std::size_t bytes = sizeof(T) * static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        p.residual.resize(bytes);
        p.model.resize(bytes);
        std::memcpy(p.residual.data(), residual_, bytes);
        std::memcpy(p.model.data(), model_, bytes);
        if (dev_) p.stats = dev_->stats();
        return p;
    }
#endif

private:
    T* residual_;
    T* model_;
    Unaligned<T> psf_;   // read once, at setup
    Unaligned<T> mask_;  // read once, at setup; null: no mask
    int nx_, ny_;

    double gain_, threshold_;
    int maxNiter_;
    double fusedThreshold_;
    double userLargestScale_;
    int stopPointMode_;
    int normMethod_;
    bool stopAfterHogbomRun_;
    bool verbose_;
    double psfWidthInput_;
    deconvolvers::DivergenceControl<double> divergence_;
    FftThreads fftThreads_;
    AspOptions options_;
    std::vector<double> noiseScale_;
    double maxSignificance_ = 0.0;
    bool lastSearchAllScales_ = false;

    double psfWidth_ = 0.0;
    std::vector<double> psfd_;
    int padNx_ = 0, padNy_ = 0;
    Buf<cpx> psfXfrPad_;  // [padNy][padNx / 2 + 1]
    CutoutSpectra psfCutouts_;
    std::vector<double> initScaleSizes_;
    int nInitScales_ = 5;
    // Reads use spans into the dataset on cache hits, or local FFT results
    // when recomputing. No spectrum is copied on a cache hit.
    std::vector<std::vector<cd>> ownedX_, ownedY_;
    aspclean::ScaleSetup::Views initScaleXfrX_, initScaleXfrY_;
    std::vector<Mat> initScaleMasks_;
    std::vector<Box> initScaleMaskBoxes_;
    Mat maskMat_;
    double maskThreshold_ = kMaskThreshold;
    bool noClean_ = false;
    int blc0_ = 0, blc1_ = 0, trc0_ = 0, trc1_ = 0;

    // work buffers
    Buf<cpx> spec_;                       // [ny][nx/2 + 1] forward spectrum of a search / noise / mask image
    std::vector<Buf<cpx>> rowSpec_;       // per scale: inverse-transformed columns, the rows a pass reads
    Buf<cpx> padSpec_;                    // [rows][padNx/2 + 1] of a padded inverse
    std::vector<std::vector<RowExtrema>> rowExtrema_;
    ObjWork objWork_;
    // noise samples (estimateScaleNoise): per scale, the sampled pixels in scan order
    std::vector<std::vector<std::size_t>> noiseIdx_;
    std::vector<std::vector<std::size_t>> noiseRowStart_;  // per scale: offsets into noiseIdx_ by row
    bool noiseIdxReady_ = false;
    // residual-shaped components: box transforms
    Buf<cpx> boxSpec_, boxRows_;

    double strengthOptimum_ = 0.0;
    int optimumScale_ = 0;
    double optimumScaleSize_ = 0.0;
    int posOptI_ = 0, posOptJ_ = 0;

    double peakResidual_ = 1000.0, prevPeakResidual_ = 0.0;
    double peakSigned_ = 0.0;
    double nMasked_ = 0.0;
    bool switchedToHogbom_ = false;
    unsigned int numHogbomIter_ = 0, nthHogbom_ = 0;
    std::deque<int> numIterNoGoodAspen_;
    unsigned int numNoChange_ = 0;
    bool stopAtLargeScaleNegative_ = false;
    bool didStopPointMode_ = false;
    int iteration_ = 0, startingIter_ = 0;
    int stopCode_ = deconvolvers::STOP_NONE;
    double maximumResidual_ = 0.0, totalFlux_ = 0.0;
    std::vector<double> goodAspActiveSet_, goodAspAmplitude_;
#if ASP_DEVICE
    aspdev::CertifiedStopTest stopTest_;  // PlaneStopTest<double> on sums with a radius
#else
    aspdev::CertifiedStopTest stopTest_;  // PlaneStopTest<double> on exact sums; U1's box pass gives it a radius
#endif
    double sumSquares_ = 0.0;
    double bboxSumSquares_ = 0.0;
    // Lane U1 (certify(); the box pass, the restore, checkDivergence and the cached scale-0 search below).
    bool certified_ = false;
    CertifiedCall* call_ = nullptr;
    double radiusScale_ = 1.0;      // tests only (_force radius_scale)
    double sumRadius_ = 0.0;        // radius of sumSquares_ (aspdev::Sum); 0: the serial loop's exact sum
    bool sumsPending_ = false;      // the last pass was a box pass: bboxSumSquares_ is not made, sumSquares_ has a radius
    std::int64_t inexactDecisions_ = 0;
    int scale0Iteration_ = -1;      // iteration_ of the box pass whose scale-0 search result is held below
    double scale0Max_ = 0.0;
    int scale0I_ = 0, scale0J_ = 0;
    std::vector<double> boxRowSums_;
    ByteMask mask0Bytes_;           // U1.2: the scale-0 mask's box rows as bytes (made at the first box pass)
    int mask0BytesState_ = 0;       // 0: not made yet; 1: the box pass reads them; -1: it reads the double rows
#if ASP_DEVICE
    double sumSquaresErr_ = 0.0;      // radius of sumSquares_ (aspdev::Sum); 0: exact
    double bboxSumSquaresErr_ = 0.0;  // radius of bboxSumSquares_; 0: exact
    // The plane's device mode (asp=gpu, DESIGN §5; null: none), driven at the device sites: the Hogbom-mode
    // passes of the current run (the plane enters the device at the run's second point update), the last device
    // step's result, and the generation counters that tie the scale-0 search to it.
    aspdev::PlaneDevice<T>* dev_ = nullptr;
    unsigned int hogbomPasses_ = 0;
    aspdev::StepResult step_;
    std::uint64_t stepGen_ = 0;                                            // device steps made
    std::uint64_t searchGen_ = std::numeric_limits<std::uint64_t>::max();  // the step peakResidualMasked took

    // Before the plane's first write to its residual or model: the replay snapshot (DESIGN P6).
    void beforeWrite() {
        if (dev_) dev_->before_write();
    }
    // DEVICE -> HOST (DESIGN §5): the residual back into the host buffer, then the host's serial
    // peakResidualMasked makes both sums exact (its peak and peakSigned_ are the device's: Lemma L1).
    void ensureHost() {
        if (!dev_ || !dev_->on_device()) return;
        dev_->leave();
        static_cast<void>(peakResidualMasked());
    }
    // A Hogbom-mode point update on the device, from a run's second point update on (hogbomPasses_ >= 1): HOST
    // -> DEVICE when the plane is on the host, then the host's modelAdd and the device step, in the reference's
    // order. False, with nothing done, when the plane stays on the host: the host update then runs. A run whose
    // residual a stage-2 pass left on the device enters it too (counted as a run; nothing goes up). With a pass
    // placed (stage 2), a run's first point update is the device's too when the device's copy of the residual is
    // valid (it enters without an upload, R6); with none (stage 1), the host's.
    bool runEntered_ = false;  // the current Hogbom run has entered the device (reset by switchedToHogbom)
    bool devicePointUpdate(double scaleFactor) {
        if (!dev_ || !switchedToHogbom_) return false;
        const bool first = hogbomPasses_ < 1;
        if (first && !dev_->places_any()) return false;
        beforeWrite();
        if (!dev_->on_device() || !runEntered_) {
            const Box& b = initScaleMaskBoxes_[0];
            if (!dev_->enter(psfd_.data(), initScaleMasks_[0].d.data(), aspdev::BoxIndex{b.i0, b.j0, b.i1, b.j1},
                             psf_.bytes, first))
                return false;
            runEntered_ = true;
        }
        ensureHostModel();        // a device scale update may hold it
        hostWrites(false, true);  // the model's host copy: modelAdd
        modelAdd(posOptI_, posOptJ_, scaleFactor);
        step_ = dev_->step(posOptI_, posOptJ_, scaleFactor);
        ++stepGen_;
        return true;
    }
    // peakResidualMasked of the residual on the device (DESIGN §5, one iteration, step 4): the last step's
    // extrema give the peak and peakSigned_ (masked_peak), sumSquares_ is its device sum with the radius, and
    // bboxSumSquares_ is inexact (the device does not compute it: its readers require_exact). The step's
    // extrema are then the scale-0 search's (searchGen_), for getActiveSetAspen on the same residual.
    double devicePeakResidualMasked() {
        sumSquares_ = step_.sum.value;
        sumSquaresErr_ = step_.sum.radius;
        bboxSumSquares_ = std::numeric_limits<double>::quiet_NaN();
        bboxSumSquaresErr_ = std::numeric_limits<double>::infinity();
        searchGen_ = stepGen_;
        return aspdev::masked_peak(step_, peakSigned_);
    }
    // The host is about to write the residual and/or the model: the device's copies are then stale (residency).
    void hostWrites(bool residual, bool model) {
        if (dev_) dev_->host_writes(residual, model);
    }

    // asp=gpu stage 2, the setup passes (DESIGN §6.2): what the device made for this plane stays in its slot. The
    // padded PSF spectrum (psfXfrDevice_): psfXfrPad_ is made on the host only for a host consumer (scaleUpdate,
    // paddedConvolve, the objective's padded branch: ensureHostPsfXfrPad). The scale masks s >= 1 (masksDevice_), as
    // bytes: their Mats of 0.0 and 1.0 are made only for the host's search of the scales (ensureHostScaleMasks).
    bool psfXfrDevice_ = false, psfXfrHost_ = false;
    bool masksDevice_ = false, masksHost_ = false;

    // The "psf" pass, when the call places it for the padded grid, the engine supports that grid and the plane has
    // (or takes) a slot whose buffers hold it; false: the host makes psfXfrPad_ (the fast's lines).
    bool devicePsfXfrPad() {
        const double pixels = static_cast<double>(padNx_) * static_cast<double>(padNy_);
        if (!dev_ || !dev_->places(aspdev::Pass::kPsf, pixels) ||
            !aspdev::pass_grid_supported(aspdev::Pass::kPsf, nx_, ny_))
            return false;
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kPsf, pixels);
        if (!slot || !aspdev::psf_pass(*slot, psfd_.data(), nx_, ny_, padNx_, padNy_)) return false;
        dev_->pass_done(aspdev::Pass::kPsf, t0);
        psfXfrDevice_ = true;
        return true;
    }
    void ensureHostPsfXfrPad() {
        if (!psfXfrDevice_ || psfXfrHost_) return;
        psfXfrPad_.resize((static_cast<std::size_t>(padNx_) / 2 + 1) * static_cast<std::size_t>(padNy_));
        aspdev::psf_download(dev_->exec_slot(), padNx_, padNy_, psfXfrPad_.data());
        psfXfrHost_ = true;
    }

    // Whether the "masks" pass runs on the device (setInitScaleMasks, after blc/trc and before any scale mask): the
    // call places it for the image grid, the engine supports that grid, there is a scale s >= 1, and the plane has (or
    // takes) a slot whose buffers hold the pass.
    bool deviceMasksPlaced() {
        const double pixels = static_cast<double>(nx_) * static_cast<double>(ny_);
        if (!dev_ || nInitScales_ < 2 || nInitScales_ > aspdev::kMaxScales ||
            !dev_->places(aspdev::Pass::kMasks, pixels) || !aspdev::pass_grid_supported(aspdev::Pass::kMasks, nx_, ny_))
            return false;
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kMasks, pixels);
        return slot && aspdev::masks_fit(*slot, nx_, ny_, nInitScales_, trc1_ - blc1_ + 1);
    }
    // The "masks" pass: the scale masks s >= 1 with their borders and boxes (setInitScaleMasks' lines for s >= 1).
    void deviceScaleMasks(const std::vector<double>& scaleSums, const std::vector<double>& leasts) {
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        std::vector<int> borders(static_cast<std::size_t>(nInitScales_), 0);
        for (int s = 0; s < nInitScales_; ++s) borders[static_cast<std::size_t>(s)] = compiled_int(initScaleSizes_[s] * 1.5);
        aspdev::MaskInputs in;
        in.nx = nx_;
        in.ny = ny_;
        in.scales = nInitScales_;
        in.blc0 = blc0_;
        in.blc1 = blc1_;
        in.trc0 = trc0_;
        in.trc1 = trc1_;
        in.mask = maskMat_.d.data();
        in.mask0 = initScaleMasks_[0].d.data();
        in.scaleSum = scaleSums.data();
        in.least = leasts.data();
        in.border = borders.data();
        in.X = initScaleXfrX_.data();
        in.Y = initScaleXfrY_.data();
        std::vector<std::array<int, 4>> boxes;
        if (!aspdev::masks_pass(dev_->exec_slot(), in, boxes))  // masks_fit said it runs
            throw aspdev::DeviceFailure("asp device: the masks pass did not run on the slot that holds it");
        for (int s = 1; s < nInitScales_; ++s) {
            const std::array<int, 4>& b = boxes[static_cast<std::size_t>(s - 1)];
            initScaleMaskBoxes_[static_cast<std::size_t>(s)] = Box{b[0], b[1], b[2], b[3]};
        }
        dev_->pass_done(aspdev::Pass::kMasks, t0);
        masksDevice_ = true;
    }
    // The host's Mats of the scale masks s >= 1 (exact 0.0 and 1.0, from the device's bytes), once.
    void ensureHostScaleMasks() {
        if (!masksDevice_ || masksHost_) return;
        const int scales = static_cast<int>(initScaleMasks_.size());
        const std::size_t n = static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        std::vector<unsigned char> bytes(n * static_cast<std::size_t>(scales - 1));
        aspdev::masks_download(dev_->exec_slot(), n, scales, bytes.data());
        for (int s = 1; s < scales; ++s) {
            Mat m(nx_, ny_);
            const unsigned char* b = bytes.data() + n * static_cast<std::size_t>(s - 1);
            for (std::size_t k = 0; k < n; ++k) m.d[k] = b[k] != 0 ? 1.0 : 0.0;
            initScaleMasks_[static_cast<std::size_t>(s)] = std::move(m);
        }
        masksHost_ = true;
    }

    // asp=gpu stage 2, the passes on the residual (DESIGN §6.2): "noise", "search" and "scale_update" run on the
    // plane's slot, on the residual's device copy (made valid there: deviceResident), when the call places them for
    // their grid and the slot's buffers hold them; else the fast's lines run. A device scale update leaves the
    // residual and the model on the device (their host copies stale): peakResidualMasked then takes the device's
    // measure (devicePeakResidualMasked), the search the measure's scale-0 extrema (Lemma L1), and the runlong tests
    // the exact bounding-box sum made from the device's rows (exactBboxSumSquares); every host reader of the residual
    // or the model brings its copy back first (ensureHost, ensureHostModel).
    bool psfXfrUploaded_ = false;          // the host's psfXfrPad_ is in the slot (a device update, psf on the host)
    bool masksUploaded_ = false;           // the host's scale masks are in the slot (a device search, masks on the host)
    aspdev::SetupProbe* probe_ = nullptr;  // the setup probe's (tests): the noise samples and the last search

    static constexpr int kElemBytes = static_cast<int>(sizeof(T));

    // The residual's device copy made valid on the plane's slot (PlaneDevice::resident); false: the pass stays on the
    // host.
    bool deviceResident() {
        const Box& b = initScaleMaskBoxes_[0];
        return dev_->resident(psfd_.data(), initScaleMasks_[0].d.data(), aspdev::BoxIndex{b.i0, b.j0, b.i1, b.j1},
                              psf_.bytes);
    }
    // The model's host copy (after a device scale update the device holds it), before a host write or read.
    void ensureHostModel() {
        if (dev_) dev_->ensure_host_model();
    }
    aspdev::ScaleRows scaleRows(int scales, const std::vector<int>& rb, const std::vector<int>& re) const {
        aspdev::ScaleRows in;
        in.nx = nx_;
        in.ny = ny_;
        in.scales = scales;
        in.elemBytes = kElemBytes;
        in.X = initScaleXfrX_.data();
        in.Y = initScaleXfrY_.data();
        in.rb = rb.data();
        in.re = re.data();
        in.residualStamp = dev_ ? dev_->residual_stamp() : 0;  // the noise pass's spectrum for the search (R7)
        return in;
    }

    // The "noise" pass: estimateScaleNoise's samples of the convolutions with the scales s >= 1 on the rows [rb[s],
    // re[s]) into vals (the host's scale-0 samples and medians stay); false: the host's convolveScalesRows runs. The
    // sample indices go up once per slot (noiseIdxStamp_: they depend on the mask only, R4).
    std::uint64_t noiseIdxStamp_ = 0;
    bool deviceNoise(std::vector<std::vector<double>>& vals, const std::vector<int>& rb, const std::vector<int>& re) {
        const double pixels = static_cast<double>(nx_) * static_cast<double>(ny_);
        const int ns = static_cast<int>(initScaleSizes_.size());
        if (!dev_ || ns < 2 || ns > aspdev::kMaxScales || !dev_->places(aspdev::Pass::kNoise, pixels) ||
            !aspdev::pass_grid_supported(aspdev::Pass::kNoise, nx_, ny_))
            return false;
        std::size_t samples = 0;
        for (int s = 1; s < ns; ++s)
            if (re[s] > rb[s]) samples += noiseIdx_[s].size();
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kNoise, pixels);
        if (!slot || !aspdev::noise_fit(*slot, nx_, ny_, ns, samples, kElemBytes) || !deviceResident()) return false;
        if (noiseIdxStamp_ == 0) noiseIdxStamp_ = aspdev::next_stamp();  // noiseIdx_ is fixed once made
        if (!aspdev::noise_pass(dev_->exec_slot(), scaleRows(ns, rb, re), noiseIdx_, vals, noiseIdxStamp_))
            throw aspdev::DeviceFailure("asp device: the noise pass did not run on the slot that holds it");
        dev_->pass_done(aspdev::Pass::kNoise, t0);
        return true;
    }

    // searchScales' device side: the stage-1 Hogbom-mode search (scale 0 from the last device step), or the "search"
    // pass (the scales s >= 1 on the device; scale 0 from the device's last measure or step when the device holds the
    // residual, else the host's); false: the host searches, the residual brought back first.
    bool deviceSearch(std::vector<double>& maxima, std::vector<int>& posMaxI, std::vector<int>& posMaxJ) {
        if (!dev_) return false;
        const bool fromStep = dev_->on_device() && searchGen_ == stepGen_;
        if (nInitScales_ <= 1 && fromStep && switchedToHogbom_) {
            // A Hogbom-mode search (scale 0) of the residual whose extrema peakResidualMasked took from the last
            // device step (Lemma L1)
            aspdev::search_extrema(step_, dev_->whole_image(), nx_, maxima[0], posMaxI[0], posMaxJ[0]);
            return true;
        }
        const double pixels = static_cast<double>(nx_) * static_cast<double>(ny_);
        std::optional<aspdev::ExecSlot> slot;
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        if (nInitScales_ > 1 && nInitScales_ <= aspdev::kMaxScales && dev_->places(aspdev::Pass::kSearch, pixels) &&
            aspdev::pass_grid_supported(aspdev::Pass::kSearch, nx_, ny_))
            slot = dev_->pass_slot(aspdev::Pass::kSearch, pixels);
        if (!slot || !aspdev::search_fit(*slot, nx_, ny_, nInitScales_, kElemBytes) || !deviceResident()) {
            // the host's search of more scales, or of one in Asp mode (its next switch test reads the exact
            // bounding-box sum), reads the residual on the host
            ensureHost();
            return false;
        }
        const std::size_t n = static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        if (!masksDevice_ && !masksUploaded_) {  // the host's scale masks s >= 1, as bytes, once
            std::vector<unsigned char> bytes(n * static_cast<std::size_t>(nInitScales_ - 1));
            for (int s = 1; s < nInitScales_; ++s) {
                const std::vector<double>& m = initScaleMasks_[static_cast<std::size_t>(s)].d;
                unsigned char* b = bytes.data() + n * static_cast<std::size_t>(s - 1);
                for (std::size_t k = 0; k < n; ++k) b[k] = m[k] != 0.0 ? 1 : 0;
            }
            if (!aspdev::masks_upload(*slot, n, nInitScales_, bytes.data()))
                throw aspdev::DeviceFailure("asp device: the scale masks do not fit the slot that holds the search");
            masksUploaded_ = true;
        }
        if (fromStep) {
            aspdev::search_extrema(step_, dev_->whole_image(), nx_, maxima[0], posMaxI[0], posMaxJ[0]);
        } else {
            // the device holds the residual, but peakResidualMasked took no measure since its last write (e.g. after
            // a device write-back with the significance off): it comes back for the host's scale-0 search
            ensureHost();
            if (static_cast<int>(rowExtrema_.size()) < 1) rowExtrema_.resize(1);
            find_max_abs_mask_box(residual_, initScaleMasks_[0], initScaleMaskBoxes_[0], maxima[0], posMaxI[0],
                                  posMaxJ[0], nthreads(), rowExtrema_[0]);
        }
        std::vector<int> rb(nInitScales_, 0), re(nInitScales_, 0), i0(nInitScales_, 0), i1(nInitScales_, -1);
        for (int s = 1; s < nInitScales_; ++s) {
            const Box& b = initScaleMaskBoxes_[s];
            if (b.i1 < b.i0) continue;
            rb[s] = b.j0;
            re[s] = b.j1 + 1;
            i0[s] = b.i0;
            i1[s] = b.i1;
        }
        std::vector<std::vector<aspdev::RowExtremaWords>> rows;
        if (!aspdev::search_pass(dev_->exec_slot(), scaleRows(nInitScales_, rb, re), i0.data(), i1.data(), rows))
            throw aspdev::DeviceFailure("asp device: the search pass did not run on the slot that holds it");
        std::vector<RowExtrema> merged;
        for (int s = 1; s < nInitScales_; ++s) {
            const Box& b = initScaleMaskBoxes_[s];
            if (b.i1 < b.i0) { maxima[s] = 0.0; posMaxI[s] = 0; posMaxJ[s] = 0; continue; }
            const std::vector<aspdev::RowExtremaWords>& w = rows[static_cast<std::size_t>(s)];
            merged.assign(w.size(), RowExtrema{});
            for (std::size_t r = 0; r < w.size(); ++r)
                merged[r] = RowExtrema{w[r].mx, w[r].mn, static_cast<int>(w[r].mxI), static_cast<int>(w[r].mnI)};
            const bool whole = b.i0 == 0 && b.j0 == 0 && b.i1 == nx_ - 1 && b.j1 == ny_ - 1;
            const double start = whole ? w[0].v0 : 0.0;  // row[0] * mask_s(0, 0), the fast's start
            merge_extrema(merged.data(), b.j0, re[s] - rb[s], start, maxima[s], posMaxI[s], posMaxJ[s]);
        }
        dev_->pass_done(aspdev::Pass::kSearch, t0);
        return true;
    }

    // The "scale_update" pass: scaleUpdate on the slot's residual and model (their host copies stale after it), then
    // the measure that the next peakResidualMasked takes; false: the host's scaleUpdate runs.
    bool deviceScaleUpdate(const std::vector<cd>& X, const std::vector<cd>& Y, const std::vector<double>& rx,
                           const std::vector<double>& ry, double norm, double scaleFactor) {
        const double pixels = static_cast<double>(padNx_) * static_cast<double>(padNy_);
        if (!dev_ || !dev_->places(aspdev::Pass::kScaleUpdate, pixels) ||
            !aspdev::pass_grid_supported(aspdev::Pass::kScaleUpdate, nx_, ny_))
            return false;
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kScaleUpdate, pixels);
        if (!slot || !aspdev::scale_update_fit(*slot, nx_, ny_, padNx_, padNy_, kElemBytes)) return false;
        beforeWrite();  // the replay snapshot, at the plane's first write (the host copies are valid then)
        if (!deviceResident() || !dev_->ensure_device_model()) return false;
        if (!psfXfrDevice_ && !psfXfrUploaded_) {  // the host made psfXfrPad_: into the slot, once
            if (!aspdev::psf_upload(*slot, padNx_, padNy_, psfXfrPad_.data()))
                throw aspdev::DeviceFailure("asp device: the PSF spectrum does not fit the slot that holds the update");
            psfXfrUploaded_ = true;
        }
        std::vector<cd> ay(static_cast<std::size_t>(padNy_));
        for (int ky = 0; ky < padNy_; ++ky) ay[static_cast<std::size_t>(ky)] = norm * Y[static_cast<std::size_t>(ky)];
        std::vector<double> gy(static_cast<std::size_t>(ny_));
        for (int j = 0; j < ny_; ++j) gy[static_cast<std::size_t>(j)] = norm * ry[static_cast<std::size_t>(j)];
        aspdev::UpdateInputs in;
        in.nx = nx_;
        in.ny = ny_;
        in.padNx = padNx_;
        in.padNy = padNy_;
        in.elemBytes = kElemBytes;
        in.scaleFactor = scaleFactor;
        in.X = &X;
        in.ay = &ay;
        in.gy = &gy;
        in.rx = &rx;
        if (!aspdev::scale_update_pass(dev_->exec_slot(), in))
            throw aspdev::DeviceFailure("asp device: the scale update did not run on the slot that holds it");
        dev_->device_wrote(true, true);
        step_ = dev_->measure();  // the box's extrema and sum after the update (and the pass's flag word)
        ++stepGen_;
        dev_->pass_done(aspdev::Pass::kScaleUpdate, t0);
        return true;
    }

    // The exact bounding-box sum of squares (DESIGN §6.2, the lazy sum): peakResidualMasked's serial bboxSumSquares_
    // loop over the residual, the device's rows of the bounding box brought down first when the device holds it.
    void exactBboxSumSquares() {
        std::vector<T> rows;
        const bool device = dev_ && dev_->on_device();
        if (device) dev_->residual_rows(blc1_, trc1_ + 1, rows);
        bboxSumSquares_ = 0.0;
        for (int j = blc1_; j <= trc1_; ++j) {
            const T* drow = device ? rows.data() + static_cast<std::size_t>(j - blc1_) * nx_
                                   : residual_ + static_cast<std::size_t>(j) * nx_;
            for (int i = blc0_; i <= trc0_; ++i) {
                const double d = static_cast<double>(drow[i]);
                bboxSumSquares_ += d * d;
            }
        }
        bboxSumSquaresErr_ = 0.0;
        if (device) dev_->lazy_sum();
    }

    // asp=gpu stage 2's "residual_phase" pass (step 3, D-L6b-14): residualComponentPhase's box convolutions on the
    // plane's slot when the call places them for the box grid (lx ly pixels) and the slot's arena holds them; every
    // other line of the phase (component() with its tanh, r, the Jacobian's scaling, every sum, the fit) stays the
    // host's. The phase's cutout spectrum goes up at its first box convolution and stays in the arena for the others
    // (boxPsfReady_, reset at the phase's start: nothing else uses the arena inside the phase).
    bool boxPsfReady_ = false;
    bool deviceBoxConvolve(const cpx* psfFT, int bx, int by, int lx, int ly, const double* const* in,
                           double* const* out, int count) {
        const double pixels = static_cast<double>(lx) * static_cast<double>(ly);
        if (!dev_ || !dev_->places(aspdev::Pass::kResidualPhase, pixels)) return false;
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kResidualPhase, pixels);
        if (!slot || !aspdev::box_fit(*slot, bx, by, lx, ly)) return false;
        static_assert(sizeof(cpx) == sizeof(std::complex<double>), "the cutout spectrum is complex128");
        const auto* p = boxPsfReady_ ? nullptr : reinterpret_cast<const std::complex<double>*>(psfFT);
        if (!aspdev::box_convolve_pass(*slot, bx, by, lx, ly, p, in, out, count))
            throw aspdev::DeviceFailure("asp device: the box convolution did not run on the slot that holds it");
        boxPsfReady_ = true;
        dev_->pass_done(aspdev::Pass::kResidualPhase, t0);
        return true;
    }

    // The phase probe (the dev module's _phase_check, tests): setup(), then residualComponentPhase(), its values, and
    // the residual and the model as the host holds them at the end of a model update.
public:
    aspdev::PhaseProbe probePhase() {
        aspdev::PhaseProbe p;
        setup();
        if (noClean_) throw std::invalid_argument("_phase_check: the mask leaves nothing to clean");
        p.status = residualComponentPhase();
        p.iterations = iteration_;
        p.components = timing_.n_residual_components;
        p.evaluations = timing_.n_residual_fit_evaluations;
        p.fits = timing_.residual_fits;
        p.peak = peakResidualMasked();
        p.peakSigned = peakSigned_;
        p.sum = sumSquares_;
        p.radius = sumSquaresErr_;
        p.deviceAtEnd = dev_ && dev_->on_device();
        exactBboxSumSquares();
        p.bboxSum = bboxSumSquares_;
        if (dev_ && dev_->on_device()) dev_->leave();
        ensureHostModel();
        const std::size_t bytes = sizeof(T) * static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        p.residual.resize(bytes);
        p.model.resize(bytes);
        std::memcpy(p.residual.data(), residual_, bytes);
        std::memcpy(p.model.data(), model_, bytes);
        if (dev_) p.stats = dev_->stats();
        return p;
    }

    // The objective probe (the dev module's _objective_check, tests): setup(), then the setup search's objective
    // (its position, rescale 1) at each point (amp, scale): its value and gradient, and whether the evaluation took
    // the padded branch (FastObjective's own test, repeated here).
    aspdev::ObjectiveProbe probeObjective(const std::vector<std::array<double, 2>>& points) {
        aspdev::ObjectiveProbe p;
        setup();
        if (noClean_) throw std::invalid_argument("_objective_check: the mask leaves nothing to clean");
        ensureHost();
        FastObjective<T> obj{residual_, psfCutouts_, psfXfrPad_, padNx_, padNy_, nx_, ny_,
                             posOptI_, posOptJ_, 1.0, fftThreads_, objWork_};
        if (psfXfrDevice_ && !psfXfrHost_) obj.needPsfXfrPad = [this] { ensureHostPsfXfrPad(); };
        if (dev_)
            obj.deviceSpectra = [this](const aspdev::ObjectiveGrid& g, Buf<double>& CA, Buf<double>& CD) {
                return deviceObjective(g, CA, CD);
            };
        if (dev_)
            obj.deviceTakes = [this](int lx, int ly, bool padded, int nr, int nc) {
                return deviceObjectiveTakes(lx, ly, padded, nr, nc);
            };
        for (const std::array<double, 2>& x : points) {
            std::vector<double> grad(2);
            p.value.push_back(obj({x[0], x[1]}, grad));
            p.grad0.push_back(grad[0]);
            p.grad1.push_back(grad[1]);
            double asc = std::fabs(x[1]);
            if (!std::isfinite(x[0]) || asc < 1e-3) asc = 1e-3;
            const double sigma5 = 5.0 * asc / 2.0;
            const int minI = std::max(0, compiled_int(posOptI_ - sigma5));
            const int maxI = std::min(nx_ - 1, compiled_int(posOptI_ + sigma5));
            const int minJ = std::max(0, compiled_int(posOptJ_ - sigma5));
            const int maxJ = std::min(ny_ - 1, compiled_int(posOptJ_ + sigma5));
            const int bx = wrapped(static_cast<long long>(maxI) - minI + 1);
            const int by = wrapped(static_cast<long long>(maxJ) - minJ + 1);
            const int lx = good_fft_size(wrapped(2LL * bx - 1)), ly = good_fft_size(wrapped(2LL * by - 1));
            p.padded.push_back(static_cast<double>(lx) * ly >= static_cast<double>(padNx_) * padNy_ ? 1 : 0);
        }
        p.posI = posOptI_;
        p.posJ = posOptJ_;
        p.psfHostCopy = psfXfrHost_;
        if (dev_) p.stats = dev_->stats();
        return p;
    }

private:
    // asp=gpu stage 2's "padded_convolve" and "objective" passes (step 4). The padded PSF spectrum on the slot: the
    // psf pass's, or the host's uploaded once (D-L6b-11); false when the slot's buffer cannot hold it.
    bool devicePsfXfr(const aspdev::ExecSlot& slot) {
        if (psfXfrDevice_ || psfXfrUploaded_) return true;
        if (!aspdev::psf_upload(slot, padNx_, padNy_, psfXfrPad_.data())) return false;
        psfXfrUploaded_ = true;
        return true;
    }

    // The residual phase's write-back convolution on the device ("padded_convolve"), then the measure that the next
    // peakResidualMasked takes; false: the host's paddedConvolve runs.
    bool devicePaddedConvolve(const Box& box, int bx, int by, const std::vector<double>& acc) {
        const double pixels = static_cast<double>(padNx_) * static_cast<double>(padNy_);
        if (!dev_ || !dev_->places(aspdev::Pass::kPaddedConvolve, pixels) ||
            !aspdev::pass_grid_supported(aspdev::Pass::kPaddedConvolve, nx_, ny_))
            return false;
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kPaddedConvolve, pixels);
        aspdev::PaddedInputs in;
        in.nx = nx_;
        in.ny = ny_;
        in.padNx = padNx_;
        in.padNy = padNy_;
        in.elemBytes = kElemBytes;
        in.i0 = box.i0;
        in.j0 = box.j0;
        in.bx = bx;
        in.by = by;
        in.acc = acc.data();
        if (!slot || !aspdev::padded_fit(*slot, in) || !deviceResident()) return false;
        if (!devicePsfXfr(*slot))
            throw aspdev::DeviceFailure("asp device: the PSF spectrum does not fit the slot that holds the write-back");
        if (!aspdev::padded_convolve_pass(dev_->exec_slot(), in))
            throw aspdev::DeviceFailure("asp device: the write-back did not run on the slot that holds it");
        dev_->device_wrote(true, false);
        step_ = dev_->measure();  // the box's extrema and sum after the write-back (and the pass's flag word)
        ++stepGen_;
        dev_->pass_done(aspdev::Pass::kPaddedConvolve, t0);
        return true;
    }

    // The objective's cutout spectra on the device (the "objective" pass's cache): the host's spectrum of each grid
    // (CutoutSpectra::get, the fast's) uploaded once into the slot's cutouts buffer and kept while it fits (when the
    // next one does not, the cache starts again from the buffer's head); 0 when it cannot hold the grid's.
    struct CutoutEntry {
        int lx, ly;
        std::size_t offset;
    };
    std::vector<CutoutEntry> cutoutCache_;
    std::size_t cutoutEnd_ = 0;
    cudadrv::CUdeviceptr deviceCutout(const aspdev::ExecSlot& slot, int lx, int ly, const void* host) {
        const std::size_t bytes = 16 * (static_cast<std::size_t>(lx) / 2 + 1) * static_cast<std::size_t>(ly);
        const aspdev::Stage2Buffers& b = slot.buffers;
        for (const CutoutEntry& c : cutoutCache_)
            if (c.lx == lx && c.ly == ly) return b.cutouts + c.offset;
        if (b.cutouts == 0 || bytes > b.cutoutsBytes || host == nullptr) return 0;
        if (cutoutEnd_ + bytes > b.cutoutsBytes) {
            cutoutCache_.clear();
            cutoutEnd_ = 0;
        }
        const std::size_t at = cutoutEnd_;
        aspdev::spectrum_upload(slot, b.cutouts + at, host, bytes);
        cutoutCache_.push_back(CutoutEntry{lx, ly, at});
        cutoutEnd_ += (bytes + 255) / 256 * 256;
        return b.cutouts + at;
    }

    // Whether the "objective" pass takes an evaluation on the grid lx x ly (padded: the padded branch) with nr x nc
    // rows and columns to sum (FastObjective's deviceTakes, asked before the host's PSF spectrum is taken, R3): the
    // call places it for the grid, and the plane's slot holds its layout and the grid's PSF spectrum (the padded one:
    // the psf pass's, or the host's uploaded now; a cutout's: the cache can hold it).
    bool deviceObjectiveTakes(int lx, int ly, bool padded, int nr, int nc) {
        const double pixels = static_cast<double>(lx) * static_cast<double>(ly);
        if (!dev_ || !dev_->places(aspdev::Pass::kObjective, pixels)) return false;
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kObjective, pixels);
        if (!slot || !aspdev::objective_fit(*slot, lx, ly, nr, nc)) return false;
        if (padded) return devicePsfXfr(*slot);
        const std::size_t bytes = 16 * (static_cast<std::size_t>(lx) / 2 + 1) * static_cast<std::size_t>(ly);
        return slot->buffers.cutouts != 0 && bytes <= slot->buffers.cutoutsBytes;
    }

    // An objective evaluation's transforms on the device ("objective"), which deviceObjectiveTakes took: a pass that
    // then cannot run throws DeviceFailure (the plane replays; a padded evaluation has no host psfXfrPad then, R3).
    bool deviceObjective(const aspdev::ObjectiveGrid& g, Buf<double>& CA, Buf<double>& CD) {
        const double pixels = static_cast<double>(g.lx) * static_cast<double>(g.ly);
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kObjective, pixels);
        cudadrv::CUdeviceptr psf = 0;
        if (slot && aspdev::objective_fit(*slot, g.lx, g.ly, g.nr, g.nc)) {
            if (!g.padded) psf = deviceCutout(*slot, g.lx, g.ly, g.psfFT);
            else if (devicePsfXfr(*slot)) psf = slot->buffers.psfXfr;
        }
        if (psf == 0) throw aspdev::DeviceFailure("asp device: the objective did not run on the slot that took it");
        const std::size_t n = static_cast<std::size_t>(g.nr) * static_cast<std::size_t>(g.nc);
        CA.resize(n);
        CD.resize(n);
        aspdev::ObjectiveInputs in;
        in.lx = g.lx;
        in.ly = g.ly;
        in.Gx = g.Gx;
        in.Hx = g.Hx;
        in.Gy = g.Gy;
        in.Hy = g.Hy;
        in.norm = g.norm;
        in.dnorm = g.dnorm;
        in.r0 = g.r0;
        in.nr = g.nr;
        in.c0 = g.c0;
        in.nc = g.nc;
        in.psf = psf;
        if (!aspdev::objective_pass(dev_->exec_slot(), in, CA.data(), CD.data()))
            throw aspdev::DeviceFailure("asp device: the objective did not run on the slot that holds it");
        dev_->pass_done(aspdev::Pass::kObjective, t0);
        return true;
    }
#endif
    AspResult timing_;
    std::vector<double> components_;

    std::size_t nthreads() const { return fftThreads_.get(); }

    double dirtyAt(int i, int j) const { return static_cast<double>(residual_[static_cast<std::size_t>(j) * nx_ + i]); }
    void dirtySet(int i, int j, double v) { residual_[static_cast<std::size_t>(j) * nx_ + i] = static_cast<T>(v); }
    void modelAdd(int i, int j, double v) { model_[static_cast<std::size_t>(j) * nx_ + i] += static_cast<T>(v); }
    double modelSum() const {
        double s = 0.0;
        for (std::size_t k = 0; k < static_cast<std::size_t>(nx_) * ny_; ++k) s += static_cast<double>(model_[k]);
        return s;
    }

    double computeThreshold() const { return std::max(0.0 * maximumResidual_, threshold_); }

    // -----------------------------------------------------------------------
    // Convolution of an image with the initial scales s in [1, nInit), on the
    // rows [rb[s], re[s]) of each, as aspfft::rfft2_half of the image followed
    // by convolveInitScale (reference), bit for bit; use(s, j, row) gets each
    // row. data(j) false marks a +0 row of the image, load(j, dst) writes the
    // others. Scales are fused into one column pass when their rows fit the
    // budget, else the spectrum is kept and each scale makes its own pass.
    // -----------------------------------------------------------------------
    template <typename Data, typename Load, typename Use>
    void convolveScalesRows(int nInit, Data&& data, Load&& load, const std::vector<int>& rb,
                            const std::vector<int>& re, Use&& use) {
        const std::size_t hx = static_cast<std::size_t>(nx_) / 2 + 1;
        const std::size_t ny = static_cast<std::size_t>(ny_);
        const std::size_t nt = nthreads();
        if (static_cast<int>(rowSpec_.size()) < nInit) rowSpec_.resize(static_cast<std::size_t>(nInit));
        std::size_t totalRows = 0;
        for (int s = 1; s < nInit; ++s) totalRows += static_cast<std::size_t>(std::max(0, re[s] - rb[s]));
        if (totalRows == 0) return;
        spec_.resize(hx * ny);
        // x pass of the image rows
        std::vector<int> rows;
        rows.reserve(ny);
        for (int j = 0; j < ny_; ++j)
            if (data(j)) rows.push_back(j);
        {
            const std::vector<cpx>& z = aspfft2::zero_row(static_cast<std::size_t>(nx_));
            for (int j = 0; j < ny_; ++j)
                if (!data(j)) std::copy(z.begin(), z.end(), spec_.data() + static_cast<std::size_t>(j) * hx);
        }
        aspfft2::r2c_rows(static_cast<std::size_t>(nx_), rows.size(), nt,
                          [&](std::size_t r, double* dst) { load(rows[r], dst); },
                          [&](std::size_t r) { return spec_.data() + static_cast<std::size_t>(rows[r]) * hx; });
        auto plan = pd::get_plan<pd::pocketfft_c<double>>(ny);
        const bool fused = totalRows * hx * sizeof(cpx) <= (std::size_t(96) << 20);
        auto productInverse = [&](int s, std::size_t k0, std::size_t nl, const cv* F, cv* P) {
            const cv xs = aspfft2::vlanes(initScaleXfrX_[static_cast<std::size_t>(s)].data(), k0, nl);
            const auto& Y = initScaleXfrY_[static_cast<std::size_t>(s)];
            for (std::size_t ky = 0; ky < ny; ++ky)
                P[ky] = aspfft2::vmul(F[ky], aspfft2::vmul(xs, aspfft2::vbroadcast(Y[ky])));
            plan->exec(P, 1.0, false);
            aspfft2::scatter(P, static_cast<std::size_t>(rb[s]), static_cast<std::size_t>(re[s]),
                             rowSpec_[static_cast<std::size_t>(s)].data(), hx, k0, nl);
        };
        std::vector<int> scales;
        for (int s = 1; s < nInit; ++s)
            if (re[s] > rb[s]) {
                scales.push_back(s);
                rowSpec_[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(re[s] - rb[s]) * hx);
            }
        const double fct = 1.0 / (static_cast<double>(nx_) * static_cast<double>(ny_));
        auto rowPass = [&](const std::vector<int>& which) {
            std::vector<std::size_t> start(which.size() + 1, 0);
            for (std::size_t q = 0; q < which.size(); ++q)
                start[q + 1] = start[q] + static_cast<std::size_t>(re[which[q]] - rb[which[q]]);
            auto locate = [&](std::size_t r, int& s, int& j) {
                std::size_t q = 0;
                while (r >= start[q + 1]) ++q;
                s = which[q];
                j = rb[s] + static_cast<int>(r - start[q]);
            };
            aspfft2::c2r_rows(
                static_cast<std::size_t>(nx_), start.back(), fct, nt,
                [&](std::size_t r) {
                    int s, j;
                    locate(r, s, j);
                    return rowSpec_[static_cast<std::size_t>(s)].data() + static_cast<std::size_t>(j - rb[s]) * hx;
                },
                [&](std::size_t r, const double* row) {
                    int s, j;
                    locate(r, s, j);
                    use(s, j, row);
                });
        };
        if (fused) {
            aspfft2::column_blocks(hx, ny, 2, nt, [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                cv* F = bufs[0].data();
                cv* P = bufs[1].data();
                aspfft2::gather(spec_.data(), hx, k0, nl, 0, ny, F);
                plan->exec(F, 1.0, true);
                for (int s : scales) productInverse(s, k0, nl, F, P);
            });
            rowPass(scales);
        } else {
            aspfft2::column_blocks(hx, ny, 1, nt, [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                cv* F = bufs[0].data();
                aspfft2::gather(spec_.data(), hx, k0, nl, 0, ny, F);
                plan->exec(F, 1.0, true);
                aspfft2::scatter(F, 0, ny, spec_.data(), hx, k0, nl);
            });
            for (int s : scales) {
                aspfft2::column_blocks(hx, ny, 2, nt, [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                    cv* F = bufs[0].data();
                    cv* P = bufs[1].data();
                    aspfft2::gather(spec_.data(), hx, k0, nl, 0, ny, F);
                    productInverse(s, k0, nl, F, P);
                });
                rowPass(std::vector<int>{s});
            }
        }
    }

    // -----------------------------------------------------------------------
    // Exact linear convolution of `count` box images (bx x by, row-major) with
    // the PSF cutout spectrum psfFT on the lx x ly grid, evaluated on the box:
    // boxConvolve (reference) with adjoint false, for several inputs at once.
    // -----------------------------------------------------------------------
    void boxConvolve(const cpx* psfFT, int bx, int by, int lx, int ly, const double* const* in, double* const* out,
                     int count) {
#if ASP_DEVICE
        if (deviceBoxConvolve(psfFT, bx, by, lx, ly, in, out, count)) return;  // asp=gpu's "residual_phase" pass
#endif
        const std::size_t hx = static_cast<std::size_t>(lx) / 2 + 1;
        const std::size_t nrows = static_cast<std::size_t>(count) * by;
        const std::size_t nt = nthreads();
        boxSpec_.resize(nrows * hx);
        boxRows_.resize(nrows * hx);
        aspfft2::r2c_rows(
            static_cast<std::size_t>(lx), nrows, nt,
            [&](std::size_t r, double* dst) {
                const std::size_t m = r / by, j = r % by;
                const double* src = in[m] + j * bx;
                std::copy(src, src + bx, dst);
                std::fill(dst + bx, dst + lx, 0.0);
            },
            [&](std::size_t r) { return boxSpec_.data() + r * hx; });
        const std::vector<cpx>& z = aspfft2::zero_row(static_cast<std::size_t>(lx));
        auto plan = pd::get_plan<pd::pocketfft_c<double>>(static_cast<std::size_t>(ly));
        aspfft2::column_blocks(hx, static_cast<std::size_t>(ly), 2, nt,
                               [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                                   cv* F = bufs[0].data();
                                   cv* Pp = bufs[1].data();
                                   aspfft2::gather(psfFT, hx, k0, nl, 0, static_cast<std::size_t>(ly), Pp);
                                   for (int m = 0; m < count; ++m) {
                                       aspfft2::gather(boxSpec_.data() + static_cast<std::size_t>(m) * by * hx, hx, k0,
                                                       nl, 0, static_cast<std::size_t>(by), F);
                                       aspfft2::gather_zero(z, k0, nl, static_cast<std::size_t>(by),
                                                            static_cast<std::size_t>(ly), F);
                                       plan->exec(F, 1.0, true);
                                       for (int ky = 0; ky < ly; ++ky) F[ky] = aspfft2::vmul(F[ky], Pp[ky]);
                                       plan->exec(F, 1.0, false);
                                       aspfft2::scatter(F, 0, static_cast<std::size_t>(by),
                                                        boxRows_.data() + static_cast<std::size_t>(m) * by * hx, hx,
                                                        k0, nl);
                                   }
                               });
        const double fct = 1.0 / (static_cast<double>(lx) * static_cast<double>(ly));
        aspfft2::c2r_rows(
            static_cast<std::size_t>(lx), nrows, fct, nt, [&](std::size_t r) { return boxRows_.data() + r * hx; },
            [&](std::size_t r, const double* row) {
                const std::size_t m = r / by, j = r % by;
                std::copy(row, row + bx, out[m] + j * bx);
            });
    }

    // -----------------------------------------------------------------------
    // Convolution of an image held on rows [j0, j0 + nrows) of the padded grid
    // (data at columns [i0, i0 + ncols), +0 elsewhere) with the PSF on the
    // padded grid, as rfft2_half + product with psfXfrPad_ + irfft2_half
    // (reference); use(j, row) gets the rows j < ny of the result.
    // -----------------------------------------------------------------------
    template <typename Load, typename Use>
    void paddedConvolve(int j0, int nrows, Load&& load, Use&& use) {
#if ASP_DEVICE
        ensureHostPsfXfrPad();  // a host consumer of psfXfrPad_
        hostWrites(true, false);  // use() writes the residual on the host (the write-back's host path, R1)
#endif
        const std::size_t hx = static_cast<std::size_t>(padNx_) / 2 + 1;
        const std::size_t nt = nthreads();
        Buf<cpx>& S = spec_;
        S.resize(static_cast<std::size_t>(nrows) * hx);
        aspfft2::r2c_rows(static_cast<std::size_t>(padNx_), static_cast<std::size_t>(nrows), nt,
                          [&](std::size_t r, double* dst) { load(j0 + static_cast<int>(r), dst); },
                          [&](std::size_t r) { return S.data() + r * hx; });
        const std::vector<cpx>& z = aspfft2::zero_row(static_cast<std::size_t>(padNx_));
        padSpec_.resize(static_cast<std::size_t>(ny_) * hx);
        auto plan = pd::get_plan<pd::pocketfft_c<double>>(static_cast<std::size_t>(padNy_));
        aspfft2::column_blocks(hx, static_cast<std::size_t>(padNy_), 1, nt,
                               [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                                   cv* F = bufs[0].data();
                                   aspfft2::gather_zero(z, k0, nl, 0, static_cast<std::size_t>(j0), F);
                                   aspfft2::gather_from(S.data(), hx, 0, k0, nl, static_cast<std::size_t>(j0),
                                                        static_cast<std::size_t>(j0 + nrows), F);
                                   aspfft2::gather_zero(z, k0, nl, static_cast<std::size_t>(j0 + nrows),
                                                        static_cast<std::size_t>(padNy_), F);
                                   plan->exec(F, 1.0, true);
                                   for (int ky = 0; ky < padNy_; ++ky)
                                       F[ky] = aspfft2::vmul(F[ky], aspfft2::vlanes(psfXfrPad_.data() +
                                                                                        static_cast<std::size_t>(ky) * hx,
                                                                                    k0, nl));
                                   plan->exec(F, 1.0, false);
                                   aspfft2::scatter(F, 0, static_cast<std::size_t>(ny_), padSpec_.data(), hx, k0, nl);
                               });
        const double fct = 1.0 / (static_cast<double>(padNx_) * static_cast<double>(padNy_));
        aspfft2::c2r_rows(static_cast<std::size_t>(padNx_), static_cast<std::size_t>(ny_), fct, nt,
                          [&](std::size_t r) { return padSpec_.data() + r * hx; },
                          [&](std::size_t r, const double* row) { use(static_cast<int>(r), row); });
    }

    // -----------------------------------------------------------------------
    // One-time setup (reference setup()).
    // -----------------------------------------------------------------------
    void setup() {
        psfd_.resize(static_cast<std::size_t>(nx_) * ny_);
        parallel_for(threads_for(nthreads(), double(psfd_.size()), 4 * kElemGrain), static_cast<std::size_t>(ny_),
                     [&](std::size_t b, std::size_t e) {
                         for (std::size_t k = b * nx_; k < e * nx_; ++k) psfd_[k] = static_cast<double>(psf_[k]);
                     });
        padNx_ = good_fft_size((3 * nx_ + 1) / 2);
        padNy_ = good_fft_size((3 * ny_ + 1) / 2);
#if ASP_DEVICE
        if (!devicePsfXfrPad())  // asp=gpu's "psf" pass (DESIGN §6.2): psfXfrPad_ on the device, else the host's below
#endif
        {
            // PSF centre (nx/2, ny/2) at the origin of the padded grid: grid row
            // pj = (j - ny/2) mod padNy holds PSF row j.
            std::vector<int> srcRow(static_cast<std::size_t>(padNy_), -1);
            for (int j = 0; j < ny_; ++j) srcRow[static_cast<std::size_t>(((j - ny_ / 2) % padNy_ + padNy_) % padNy_)] = j;
            const std::size_t hxp = static_cast<std::size_t>(padNx_) / 2 + 1;
            psfXfrPad_.resize(hxp * padNy_);
            forward2d(padNx_, padNy_, nthreads(), [&](int r) { return srcRow[static_cast<std::size_t>(r)] >= 0; },
                      [&](int r, double* dst) {
                          std::fill_n(dst, padNx_, 0.0);
                          const double* prow = psfd_.data() + static_cast<std::size_t>(srcRow[static_cast<std::size_t>(r)]) * nx_;
                          for (int i = 0; i < nx_; ++i) dst[((i - nx_ / 2) % padNx_ + padNx_) % padNx_] = prow[i];
                      },
                      psfXfrPad_.data());
        }
        psfCutouts_.psf = psfd_.data();
        psfCutouts_.nx = nx_;
        psfCutouts_.ny = ny_;
        psfCutouts_.threads = &fftThreads_;
        psfCutouts_.cache.clear();

        if (options_.scale_setup)
            options_.scale_setup->initialize(psfWidth_, nInitScales_, initScaleSizes_, initScaleXfrX_, initScaleXfrY_,
                                             [&] { computeScaleBasis(); });
        else
            computeScaleBasis();
        setInitScaleMasks();
        if (noClean_) return;

        if (options_.asp_scale_significance || options_.asp_residual_components)
            estimateScaleNoise();
        std::vector<double> scaleSizes = getActiveSetAspen();
        scaleSizes.push_back(0.0);
        defineAspScales(scaleSizes);
    }

    void computeScaleBasis() {
        // An empty plane has no PSF to measure (the reference reads past the
        // end of it, and crashes): it takes the floor width.
        if (psfWidthInput_ > 0.0) psfWidth_ = psfWidthInput_;
        else psfWidth_ = psfd_.empty() ? 1.0 : psf_gaussian_width(psfd_.data(), nx_, ny_);
        if (psfWidth_ < 1.0) psfWidth_ = 1.0;

        setInitScaleXfrs();
    }

    // Robust noise of the residual and of its convolution with each initial
    // scale (reference estimateScaleNoise): the same samples in the same order.
    void estimateScaleNoise() {
#if ASP_DEVICE
        ensureHost();  // its scale-0 samples are the residual's values on the host
#endif
        const int ns = static_cast<int>(initScaleSizes_.size());
        noiseScale_.assign(ns, std::numeric_limits<double>::infinity());
        const std::size_t n_all = static_cast<std::size_t>(nx_) * ny_;
        const std::size_t stride = std::max<std::size_t>(1, n_all / 400000);
        if (!noiseIdxReady_) {
            // The pixels sampled at each scale (they depend on the mask only).
            noiseIdx_.assign(ns, {});
            noiseRowStart_.assign(ns, std::vector<std::size_t>(static_cast<std::size_t>(ny_) + 1, 0));
            for (int s = 0; s < ns; ++s) {
                // The reference's border, also for a scale beyond the range
                // of int (then every pixel is skipped).
                const int border = wrapped(static_cast<long long>(compiled_int(3.0 * initScaleSizes_[s])) + 1);
                const int xEnd = wrapped(static_cast<long long>(nx_) - border);
                const int yEnd = wrapped(static_cast<long long>(ny_) - border);
                std::vector<std::size_t>& idx = noiseIdx_[s];
                std::vector<std::size_t>& rs = noiseRowStart_[s];
                for (std::size_t k = 0; k < n_all; k += stride) {
                    const int i = static_cast<int>(k % nx_), j = static_cast<int>(k / nx_);
                    if (i < border || j < border || i >= xEnd || j >= yEnd) continue;
                    if (maskMat_(i, j) > 1e-6) continue;
                    idx.push_back(k);
                    rs[static_cast<std::size_t>(j) + 1] += 1;
                }
                for (int j = 0; j < ny_; ++j) rs[static_cast<std::size_t>(j) + 1] += rs[static_cast<std::size_t>(j)];
            }
            noiseIdxReady_ = true;
        }
        std::vector<std::vector<double>> vals(static_cast<std::size_t>(ns));
        for (int s = 0; s < ns; ++s) vals[s].resize(noiseIdx_[s].size());
        // scale 0: the residual itself
        for (std::size_t m = 0; m < noiseIdx_[0].size(); ++m) vals[0][m] = static_cast<double>(residual_[noiseIdx_[0][m]]);
        if (ns > 1) {
            std::vector<int> rb(ns, 0), re(ns, 0);
            for (int s = 1; s < ns; ++s) {
                if (noiseIdx_[s].size() < 100) continue;  // no noise from this scale: skip its transform
                rb[s] = static_cast<int>(noiseIdx_[s].front() / nx_);
                re[s] = static_cast<int>(noiseIdx_[s].back() / nx_) + 1;
            }
#if ASP_DEVICE
            if (!deviceNoise(vals, rb, re))  // asp=gpu's "noise" pass (DESIGN §6.2), else the host's convolution
#endif
            convolveScalesRows(
                ns, [](int) { return true; },
                [&](int j, double* dst) {
                    const T* src = residual_ + static_cast<std::size_t>(j) * nx_;
                    for (int i = 0; i < nx_; ++i) dst[i] = static_cast<double>(src[i]);
                },
                rb, re,
                [&](int s, int j, const double* row) {
                    const std::vector<std::size_t>& idx = noiseIdx_[s];
                    const std::vector<std::size_t>& rs = noiseRowStart_[s];
                    const std::size_t base = static_cast<std::size_t>(j) * nx_;
                    for (std::size_t m = rs[static_cast<std::size_t>(j)]; m < rs[static_cast<std::size_t>(j) + 1]; ++m)
                        vals[s][m] = row[idx[m] - base];
                });
        }
#if ASP_DEVICE
        if (probe_) probe_->noiseSamples = vals;  // the setup probe (tests): the samples before their medians
#endif
        parallel_for(std::min<std::size_t>(nthreads(), static_cast<std::size_t>(ns)), static_cast<std::size_t>(ns),
                     [&](std::size_t b, std::size_t e) {
                         for (std::size_t s = b; s < e; ++s) {
                             std::vector<double>& v = vals[s];
                             if (v.size() < 100) continue;
                             auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
                             std::nth_element(v.begin(), mid, v.end());
                             const double med = *mid;
                             for (double& x : v) x = std::fabs(x - med);
                             std::nth_element(v.begin(), mid, v.end());
                             noiseScale_[s] = 1.4826 * (*mid);
                         }
                     });
    }

    // The residual-shaped component phase (reference residualComponentPhase).
    int residualComponentPhase() {
#if ASP_DEVICE
        ensureHost();          // it reads the residual's box on the host
        boxPsfReady_ = false;  // a new cutout spectrum for the device's box convolutions
#endif
        auto clock = std::chrono::steady_clock::now();
        const Box& box = initScaleMaskBoxes_[0];
        if (box.i1 < box.i0) return deconvolvers::STOP_NONE;
        const int bx = box.i1 - box.i0 + 1, by = box.j1 - box.j0 + 1;
        const int lx = good_fft_size(2 * bx - 1), ly = good_fft_size(2 * by - 1);
        Buf<cpx> psfFTcopy(static_cast<std::size_t>(lx / 2 + 1) * ly);  // a copy: the cache may evict it
        {
            const cpx* p = psfCutouts_.get(lx, ly);
            std::copy(p, p + psfFTcopy.size(), psfFTcopy.data());
        }
        const cpx* psfFT = psfFTcopy.data();
        const std::size_t nb = static_cast<std::size_t>(bx) * by;
        const std::size_t nt = nthreads();
        const std::size_t ntElem = threads_for(nt, double(nb), kElemGrain);
        std::vector<double> R(nb), inMask(nb), acc(nb, 0.0), C(nb), dCdT(nb), dCde(nb), CP(nb), r(nb);
        for (int j = 0; j < by; ++j)
            for (int i = 0; i < bx; ++i) {
                const std::size_t k = static_cast<std::size_t>(j) * bx + i;
                R[k] = dirtyAt(box.i0 + i, box.j0 + j);
                inMask[k] = initScaleMasks_[0](box.i0 + i, box.j0 + j) != 0.0 ? 1.0 : 0.0;
            }
        double floor = (!noiseScale_.empty() && std::isfinite(noiseScale_[0]))
                           ? options_.asp_residual_component_noise_floor * noiseScale_[0] : 0.0;
        if (options_.asp_residual_component_floor_at_threshold) floor = std::max(floor, threshold_);
        const double flo = options_.asp_residual_component_min_fraction;
        const double fhi = options_.asp_residual_component_max_fraction;
        const double elo = options_.asp_residual_component_min_epsilon_fraction;
        const double ehi = options_.asp_residual_component_max_epsilon_fraction;
        const double llo = std::log(elo), lhi = std::log(ehi);
        std::vector<double> J1(nb), J2(nb);
        double frac = std::min(std::max(0.7, flo), fhi);
        double logEps = std::min(std::max(std::log(1.0), llo), lhi);
        int status = deconvolvers::STOP_NONE;
        // The point (frac, log eps_frac) whose C, CP, r and f the buffers hold. The reference evaluates the
        // misfit again at the point of a trial it has just accepted (to get the Jacobian there) and once more
        // for the final component: the same inputs, so the same bits. Here those repeats take C (*) psf, r
        // and f from the buffers; only the Jacobian columns are transformed.
        bool memoValid = false;
        double memoFr = 0.0, memoLe = 0.0, memoF = 0.0;
        auto samePoint = [&](double fr, double le) {
            return memoValid && std::memcmp(&fr, &memoFr, sizeof fr) == 0 && std::memcmp(&le, &memoLe, sizeof le) == 0;
        };
        while (iteration_ < maxNiter_) {
            memoValid = false;  // R changes with every component
            double A = 0.0, peak = 0.0, sumSquares = 0.0;
            std::size_t kPeak = 0;
            for (std::size_t k = 0; k < nb; ++k) {
                if (inMask[k] == 0.0) continue;
                sumSquares += R[k] * R[k];
                const double v = options_.asp_residual_component_positive_only ? R[k] : std::fabs(R[k]);
                if (v > A) { A = v; peak = R[k]; kPeak = k; }
            }
            if (A <= options_.asp_residual_component_switch_factor * threshold_) break;
            if (stopTest_.check_divergence(A, sumSquares, divergence_) != deconvolvers::STOP_NONE) {
                status = deconvolvers::STOP_DIVERGED;
                break;
            }
            const double s = peak > 0 ? 1.0 : -1.0;
            auto component = [&](double fr, double epsf, bool derivatives, bool& floorActive) {
                const double T0 = fr * A;
                floorActive = floor > T0;
                const double level = std::max(T0, floor), eps = epsf * A;
                parallel_for(ntElem, nb, [&](std::size_t b, std::size_t e) {
                    for (std::size_t k = b; k < e; ++k) {
                        const double sR = s * R[k];
                        if (inMask[k] == 0.0 || sR < level) {
                            C[k] = 0.0;
                            if (derivatives) { dCdT[k] = 0.0; dCde[k] = 0.0; }
                            continue;
                        }
                        const double u = (sR - level) / eps;
                        const double th = std::tanh(u);
                        C[k] = R[k] * th;
                        if (derivatives) {
                            const double sech2 = 1.0 - th * th;
                            dCdT[k] = -R[k] * sech2 / eps;
                            dCde[k] = -R[k] * sech2 * u / eps;
                        }
                    }
                });
            };
            auto misfit = [&](double fr, double le, bool jacobian) {
                bool floorActive = false;
                const double epsf = std::exp(le);
                double f = 0.0;
                if (jacobian && samePoint(fr, le)) {
                    // C (made again, the same bits), CP, r and f are those of the evaluation at this point
                    component(fr, epsf, true, floorActive);
                    const double* in[2] = {dCdT.data(), dCde.data()};
                    double* out[2] = {J1.data(), J2.data()};
                    boxConvolve(psfFT, bx, by, lx, ly, in, out, 2);
                    f = memoF;
                } else {
                    component(fr, epsf, jacobian, floorActive);
                    if (jacobian) {
                        const double* in[3] = {C.data(), dCdT.data(), dCde.data()};
                        double* out[3] = {CP.data(), J1.data(), J2.data()};
                        boxConvolve(psfFT, bx, by, lx, ly, in, out, 3);
                    } else {
                        const double* in[1] = {C.data()};
                        double* out[1] = {CP.data()};
                        boxConvolve(psfFT, bx, by, lx, ly, in, out, 1);
                    }
                    for (std::size_t k = 0; k < nb; ++k) {
                        r[k] = inMask[k] * (R[k] - CP[k]);
                        f += r[k] * r[k];
                    }
                    memoValid = true;
                    memoFr = fr;
                    memoLe = le;
                    memoF = f;
                }
                if (jacobian) {
                    const double c1 = floorActive ? 0.0 : -A, c2 = -epsf * A;
                    parallel_for(ntElem, nb, [&](std::size_t b, std::size_t e) {
                        for (std::size_t k = b; k < e; ++k) {
                            J1[k] = inMask[k] * c1 * J1[k];
                            J2[k] = inMask[k] * c2 * J2[k];
                        }
                    });
                }
                ++timing_.n_residual_fit_evaluations;
                return f;
            };
            double f = misfit(frac, logEps, true);
            double lambda = 1e-3;
            const int fitIterations = options_.asp_residual_component_fit_iterations;
            for (int it = 0; it < fitIterations; ++it) {
                double a11 = 0, a12 = 0, a22 = 0, g1 = 0, g2 = 0;
                for (std::size_t k = 0; k < nb; ++k) {
                    a11 += J1[k] * J1[k]; a12 += J1[k] * J2[k]; a22 += J2[k] * J2[k];
                    g1 += J1[k] * r[k]; g2 += J2[k] * r[k];
                }
                bool accepted = false;
                for (int tries = 0; tries < 8 && !accepted; ++tries) {
                    const double m11 = a11 * (1 + lambda) + 1e-30, m22 = a22 * (1 + lambda) + 1e-30;
                    const double det = m11 * m22 - a12 * a12;
                    if (!(std::fabs(det) > 0)) { lambda *= 10; continue; }
                    const double d1 = -(m22 * g1 - a12 * g2) / det, d2 = -(m11 * g2 - a12 * g1) / det;
                    const double nf = std::min(std::max(frac + d1, flo), fhi);
                    const double nl = std::min(std::max(logEps + d2, llo), lhi);
                    const double fTrial = misfit(nf, nl, false);
                    if (fTrial < f) {
                        const double rel = (f - fTrial) / std::max(f, 1e-300);
                        frac = nf; logEps = nl; f = fTrial; accepted = true;
                        lambda = std::max(lambda / 3.0, 1e-9);
                        if (rel < 1e-7) it = fitIterations;
                    } else {
                        lambda *= 5.0;
                    }
                }
                if (!accepted) break;
                if (it + 1 < fitIterations) f = misfit(frac, logEps, true);
            }
            if (options_.record_components) {
                const double rec[6] = {peak, frac, std::exp(logEps), 0.0, 0.0, f};
                timing_.residual_fits.insert(timing_.residual_fits.end(), rec, rec + 6);
            }
            if (!samePoint(frac, logEps)) {  // else C and CP already hold the final component
                bool floorActive = false;
                component(frac, std::exp(logEps), false, floorActive);
                const double* in[1] = {C.data()};
                double* out[1] = {CP.data()};
                boxConvolve(psfFT, bx, by, lx, ly, in, out, 1);
            }
            double fNone = 0.0, fComp = 0.0;
            for (std::size_t k = 0; k < nb; ++k) {
                if (inMask[k] == 0.0) continue;
                fNone += R[k] * R[k];
                const double d = R[k] - gain_ * CP[k];
                fComp += d * d;
            }
            if (!(fComp < fNone * (1.0 - 1e-6))) break;
            double flux = 0.0, sumSquaresAfter = 0.0;
            for (std::size_t k = 0; k < nb; ++k) {
                acc[k] += gain_ * C[k];
                flux += gain_ * C[k];
                R[k] -= gain_ * CP[k];
                sumSquaresAfter += inMask[k] * R[k] * R[k];
            }
            recordComponent(peak, nMasked_ > 0 ? std::sqrt(sumSquaresAfter / nMasked_) : 0.0,
                            box.i0 + static_cast<int>(kPeak % bx), box.j0 + static_cast<int>(kPeak / bx), -1.0,
                            flux);
            ++iteration_;
            ++timing_.n_residual_components;
        }
        bool any = false;
        for (double v : acc) any = any || v != 0.0;
        if (any) {
#if ASP_DEVICE
            beforeWrite();  // the residual phase's write-back: a first write (DESIGN P6)
            ensureHostModel();
            hostWrites(false, true);  // modelAdd below; the residual is written by the device or paddedConvolve (R1)
#endif
            parallel_for(threads_for(nt, double(nb), kElemGrain), static_cast<std::size_t>(by),
                         [&](std::size_t b, std::size_t e) {
                             for (std::size_t j = b; j < e; ++j)
                                 for (int i = 0; i < bx; ++i)
                                     modelAdd(box.i0 + i, box.j0 + static_cast<int>(j), acc[j * bx + i]);
                         });
#if ASP_DEVICE
            if (!devicePaddedConvolve(box, bx, by, acc))  // asp=gpu's "padded_convolve" pass, else the host's
#endif
            paddedConvolve(
                box.j0, by,
                [&](int pj, double* dst) {
                    std::fill_n(dst, padNx_, 0.0);
                    std::copy(acc.data() + static_cast<std::size_t>(pj - box.j0) * bx,
                              acc.data() + static_cast<std::size_t>(pj - box.j0 + 1) * bx, dst + box.i0);
                },
                [&](int j, const double* row) {
                    for (int i = 0; i < nx_; ++i) dirtySet(i, j, dirtyAt(i, j) - row[i]);
                });
        }
        timing_.t_residual_components += lap(clock);
        return status;
    }

    static bool measuredNoise(double noise) { return std::isfinite(noise) && noise > 0.0; }

    double significanceLimit() const {
        if (options_.asp_significance > 0.0) return options_.asp_significance;
        return threshold_ / noiseScale_[0];
    }

    bool significanceReached() const {
        if (!measuredNoise(noiseScale_[0])) return false;
        return maxSignificance_ >= significanceLimit();
    }

    void setInitScales() {
        if (userLargestScale_ < 0.0) {
            initScaleSizes_ = {0.0, psfWidth_, 2.0 * psfWidth_, 4.0 * psfWidth_, 8.0 * psfWidth_};
            return;
        }
        double uls = userLargestScale_;
        if (uls > std::min(nx_ / 10, ny_ / 10)) uls = std::ceil(std::min(nx_ / 10, ny_ / 10));
        const int numscale = static_cast<int>(std::floor(uls / psfWidth_));
        if (numscale == 0) {
            if (uls > 0.0) initScaleSizes_ = {0.0, uls, psfWidth_};
            else initScaleSizes_ = {0.0};
            nInitScales_ = static_cast<int>(initScaleSizes_.size());
        } else {
            initScaleSizes_ = {0.0};
            int scale = 1;
            while (((psfWidth_ * std::pow(2.0, scale - 1)) < uls) && (scale < 5)) {
                initScaleSizes_.push_back(psfWidth_ * std::pow(2.0, scale - 1));
                ++scale;
            }
            if (scale <= 4) initScaleSizes_.push_back(uls);
            nInitScales_ = static_cast<int>(initScaleSizes_.size());
        }
        userLargestScale_ = uls;
    }

    void setInitScaleXfrs() {
        nInitScales_ = 5;
        setInitScales();
        ownedX_.resize(nInitScales_);
        ownedY_.resize(nInitScales_);
        initScaleXfrX_.assign(nInitScales_, {});
        initScaleXfrY_.assign(nInitScales_, {});
        auto wrapped_profile = [](int n, double sigma) {
            std::vector<double> row(static_cast<std::size_t>(n));
            const double inv2s2 = 0.5 / (sigma * sigma);
            for (int q = 0; q < n; ++q) {
                const double d = static_cast<double>(q < n - n / 2 ? q : q - n);
                row[static_cast<std::size_t>(q)] = std::exp(-d * d * inv2s2);
            }
            return row;
        };
        for (int s = 1; s < nInitScales_; ++s) {
            const double size = initScaleSizes_[s];
            ownedX_[s] = aspfft::rfft1d_half(wrapped_profile(nx_, size));
            ownedY_[s] = aspfft::fft1d_forward(wrapped_profile(ny_, size));
            const double norm = 1.0 / (kSqrtTwoPi * size);
            for (cd& v : ownedY_[s]) v *= norm;
            initScaleXfrX_[s] = ownedX_[s];
            initScaleXfrY_[s] = ownedY_[s];
        }
    }

    // Share of the flux of the Gaussian at (ci, cj) on the mask (reference
    // maskCoverage, PR #410). The same bits as the reference's serial loops:
    // the reference makes each row sum of the mask box serially, row = +0 then
    // row += maskMat_(i, j) * rx[i] for i = blc0_..trc0_ in order, and adds
    // the rows serially, onMask = +0 then onMask += ry[j] * row for j =
    // blc1_..trc1_ in order. Here the row sums are made by that same loop
    // (the same operands in the same order; -ffp-contract=off, so no fused
    // multiply-add, and doubles are not widened on x86-64) on blocks of rows
    // in parallel, and kept; then the sum over the rows is the reference's
    // serial loop over the kept row sums. Which thread makes a row sum, and
    // when, does not change its value, so the share has the reference's bits
    // for every thread count. Rows are independent and only the order of the
    // operations inside a row and across the rows sets the rounding, so this
    // is the only change: no row is skipped (a zero profile value times a
    // mask value that is not finite is NaN, which the reference propagates),
    // and the two normalising sums stay std::accumulate over the whole
    // profiles, as in the reference.
    double maskCoverage(int ci, int cj, double sigma) const {
        const std::vector<double> rx = gaussian_profile(nx_, ci, sigma, 0, nx_ - 1);
        const std::vector<double> ry = gaussian_profile(ny_, cj, sigma, 0, ny_ - 1);
        const std::size_t nrows = static_cast<std::size_t>(std::max(0, trc1_ - blc1_ + 1));
        std::vector<double> rowSum(nrows);
        const double work = double(nrows) * std::max(0, trc0_ - blc0_ + 1);
        parallel_for(threads_for(nthreads(), work, kElemGrain), nrows, [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r) {
                const int j = blc1_ + static_cast<int>(r);
                double row = 0.0;
                for (int i = blc0_; i <= trc0_; ++i)
                    row += maskMat_(i, j) * rx[static_cast<std::size_t>(i)];
                rowSum[r] = row;
            }
        });
        double onMask = 0.0;
        for (int j = blc1_; j <= trc1_; ++j)
            onMask += ry[static_cast<std::size_t>(j)] * rowSum[static_cast<std::size_t>(j - blc1_)];
        return onMask / (std::accumulate(rx.begin(), rx.end(), 0.0) *
                         std::accumulate(ry.begin(), ry.end(), 0.0));
    }

    // setInitScaleMasks (reference, with PR #410: a scale s > 0 keeps the mask
    // pixels where (mask (*) scale) / (the sum of the scale) is above
    // asp_min_mask_coverage and the mask is above the search threshold). The
    // scale masks are read only inside the bounding box [blc, trc] of the mask
    // (the search boxes, the peak and the residual-shaped components all lie
    // in it), so their convolutions are made on its rows only; elsewhere they
    // stay 0. Since #410 the reference's are 0 there too: outside the rows of
    // the box the mask is at most 1e-6 (or not a number), so it is not above
    // the search threshold, and the scale masks are subsets of the scale-0
    // mask (before their borders are zeroed).
    void setInitScaleMasks() {
        maskMat_ = Mat(nx_, ny_);
        double maxMask = -1e30;
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) {
                const double v = mask_ ? static_cast<double>(mask_[static_cast<std::size_t>(j) * nx_ + i]) : 1.0;
                maskMat_(i, j) = v;
                if (v > maxMask) maxMask = v;
            }
        noClean_ = (maxMask < maskThreshold_);
        if (noClean_) return;

        blc0_ = 0; blc1_ = 0; trc0_ = nx_ - 1; trc1_ = ny_ - 1;
        int xbeg = nx_ - 1, ybeg = ny_ - 1, xend = 0, yend = 0;
        bool any = false;
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i)
                if (maskMat_(i, j) > 0.000001) {
                    any = true;
                    xbeg = std::min(xbeg, i); ybeg = std::min(ybeg, j);
                    xend = std::max(xend, i); yend = std::max(yend, j);
                }
        if (any) { blc0_ = xbeg; blc1_ = ybeg; trc0_ = xend; trc1_ = yend; }

        // The sum of each scale and the least share it must keep on the mask
        // (reference, PR #410; scale 0: the delta, the search threshold).
        std::vector<double> scaleSums(static_cast<std::size_t>(nInitScales_));
        std::vector<double> leasts(static_cast<std::size_t>(nInitScales_));
        for (int s = 0; s < nInitScales_; ++s) {
            const double scaleSum =
                s == 0 ? 1.0 : initScaleXfrX_[s][0].real() * initScaleXfrY_[s][0].real();
            const double least = s == 0 ? maskThreshold_ : options_.asp_min_mask_coverage;
            scaleSums[static_cast<std::size_t>(s)] = scaleSum;
            leasts[static_cast<std::size_t>(s)] = least;
        }

#if ASP_DEVICE
        // asp=gpu's "masks" pass (DESIGN §6.2): the scale masks s >= 1, their borders and their boxes on the device (at
        // the end); the host makes scale 0, the others' mask test, and keeps no Mat of the others until its search of
        // the scales needs them.
        const bool deviceMasks = deviceMasksPlaced();
        const int hostScales = deviceMasks ? 1 : nInitScales_;
        initScaleMasks_.assign(nInitScales_, Mat());
        for (int s = 0; s < hostScales; ++s) initScaleMasks_[static_cast<std::size_t>(s)] = Mat(nx_, ny_);
#else
        initScaleMasks_.assign(nInitScales_, Mat(nx_, ny_));
#endif
        {
            // scale 0 on the whole image: conv = maskMat_.d (mask (*) delta)
            const double scaleSum = scaleSums[0], least = leasts[0];
            for (int j = 0; j < ny_; ++j)
                for (int i = 0; i < nx_; ++i) {
                    double v = maskMat_(i, j);
                    if (maskThreshold_ > 0)
                        v = (v / scaleSum > least && maskMat_(i, j) > maskThreshold_) ? 1.0 : 0.0;
                    initScaleMasks_[0](i, j) = v;
                }
        }
#if ASP_DEVICE
        if (hostScales > 1) {
#else
        if (nInitScales_ > 1) {
#endif
            std::vector<char> rowData(static_cast<std::size_t>(ny_), 0);
            for (int j = 0; j < ny_; ++j)
                rowData[static_cast<std::size_t>(j)] =
                    !aspfft2::all_positive_zero(maskMat_.d.data() + static_cast<std::size_t>(j) * nx_,
                                                static_cast<std::size_t>(nx_));
            std::vector<int> rb(nInitScales_, blc1_), re(nInitScales_, trc1_ + 1);
            convolveScalesRows(
                nInitScales_, [&](int j) { return rowData[static_cast<std::size_t>(j)] != 0; },
                [&](int j, double* dst) {
                    std::copy(maskMat_.d.data() + static_cast<std::size_t>(j) * nx_,
                              maskMat_.d.data() + static_cast<std::size_t>(j + 1) * nx_, dst);
                },
                rb, re,
                [&](int s, int j, const double* row) {
                    // row = (mask (*) scale s) on image row j, the reference's conv bits
                    const double scaleSum = scaleSums[static_cast<std::size_t>(s)];
                    const double least = leasts[static_cast<std::size_t>(s)];
                    double* m = initScaleMasks_[s].d.data() + static_cast<std::size_t>(j) * nx_;
                    for (int i = 0; i < nx_; ++i) {
                        double v = row[i];
                        if (maskThreshold_ > 0)
                            v = (v / scaleSum > least && maskMat_(i, j) > maskThreshold_) ? 1.0 : 0.0;
                        m[i] = v;
                    }
                });
        }

#if ASP_DEVICE
        for (int s = 0; s < hostScales; ++s) {
#else
        for (int s = 0; s < nInitScales_; ++s) {
#endif
            // The reference's border, also for a scale beyond the range of
            // int (then INT_MIN on x86: no border is zeroed).
            const int border = compiled_int(initScaleSizes_[s] * 1.5);
            Mat& m = initScaleMasks_[s];
            auto zeroBox = [&](int b0, int b1, int t0, int t1) {
                verify_box(b0, b1, t0, t1, nx_, ny_);
                for (int j = b1; j <= t1; ++j)
                    for (int i = b0; i <= t0; ++i) m(i, j) = 0.0;
            };
            if (border > 0) {
                zeroBox(0, 0, nx_ - 1, border);
                zeroBox(0, ny_ - border - 1, nx_ - 1, ny_ - 1);
                zeroBox(0, border, border, ny_ - border - 1);
                zeroBox(nx_ - border - 1, border, nx_ - 1, ny_ - border - 1);
            }
        }

        initScaleMaskBoxes_.assign(nInitScales_, Box{});
#if ASP_DEVICE
        for (int s = 0; s < hostScales; ++s) {
#else
        for (int s = 0; s < nInitScales_; ++s) {
#endif
            Box box{nx_, ny_, -1, -1};
            for (int j = blc1_; j <= trc1_; ++j)
                for (int i = blc0_; i <= trc0_; ++i)
                    if (initScaleMasks_[s](i, j) != 0.0) {
                        box.i0 = std::min(box.i0, i); box.j0 = std::min(box.j0, j);
                        box.i1 = std::max(box.i1, i); box.j1 = std::max(box.j1, j);
                    }
            initScaleMaskBoxes_[s] = box;
        }
#if ASP_DEVICE
        if (deviceMasks) deviceScaleMasks(scaleSums, leasts);
#endif
    }

    void defineAspScales(std::vector<double>& scaleSizes) { std::sort(scaleSizes.begin(), scaleSizes.end()); }

    void switchedToHogbom(bool runlong) {
        switchedToHogbom_ = true;
        if (fusedThreshold_ < 0) switchedToHogbom_ = false;
        nthHogbom_ += 1;
        numIterNoGoodAspen_.clear();
        numHogbomIter_ = 51;
        if (runlong) numHogbomIter_ = 510;
#if ASP_DEVICE
        hogbomPasses_ = 0;  // a new run: its second point update enters the device
        runEntered_ = false;
#endif
    }

    // The masked extrema of the residual (scale 0) and of its convolutions
    // with the other initial scales, on their mask boxes (the search of
    // maxDirtyConvInitScales).
    void searchScales(std::vector<double>& maxima, std::vector<int>& posMaxI, std::vector<int>& posMaxJ) {
#if ASP_DEVICE
        // The device's search (deviceSearch: stage 1's Hogbom-mode scale-0 search from the last device step, or the
        // "search" pass), else the host's, the residual on the host.
        if (deviceSearch(maxima, posMaxI, posMaxJ)) return;
#endif
        if (static_cast<int>(rowExtrema_.size()) < nInitScales_) rowExtrema_.resize(static_cast<std::size_t>(nInitScales_));
        if (!cachedScale0(maxima[0], posMaxI[0], posMaxJ[0]))  // lane U1: this iteration's box pass
            find_max_abs_mask_box(residual_, initScaleMasks_[0], initScaleMaskBoxes_[0], maxima[0], posMaxI[0],
                                  posMaxJ[0], nthreads(), rowExtrema_[0]);
        if (nInitScales_ <= 1) return;
#if ASP_DEVICE
        ensureHostScaleMasks();  // the host's search of the scales reads their masks
#endif
        std::vector<int> rb(nInitScales_, 0), re(nInitScales_, 0);
        for (int s = 1; s < nInitScales_; ++s) {
            const Box& b = initScaleMaskBoxes_[s];
            if (b.i1 < b.i0) continue;
            rb[s] = b.j0;
            re[s] = b.j1 + 1;
            rowExtrema_[s].assign(static_cast<std::size_t>(re[s] - rb[s]), RowExtrema{});
        }
        std::vector<double> start(nInitScales_, 0.0);
        convolveScalesRows(
            nInitScales_, [](int) { return true; },
            [&](int j, double* dst) {
                const T* src = residual_ + static_cast<std::size_t>(j) * nx_;
                for (int i = 0; i < nx_; ++i) dst[i] = static_cast<double>(src[i]);
            },
            rb, re,
            [&](int s, int j, const double* row) {
                const Box& b = initScaleMaskBoxes_[s];
                rowExtrema_[s][static_cast<std::size_t>(j - rb[s])] =
                    row_extrema(row, initScaleMasks_[s].d.data() + static_cast<std::size_t>(j) * nx_, b.i0, b.i1);
                if (j == 0 && b.i0 == 0 && b.j0 == 0 && b.i1 == nx_ - 1 && b.j1 == ny_ - 1)
                    start[s] = row[0] * initScaleMasks_[s](0, 0);
            });
        for (int s = 1; s < nInitScales_; ++s) {
            const Box& b = initScaleMaskBoxes_[s];
            if (b.i1 < b.i0) { maxima[s] = 0.0; posMaxI[s] = 0; posMaxJ[s] = 0; continue; }
            merge_extrema(rowExtrema_[s].data(), b.j0, re[s] - rb[s], start[s], maxima[s], posMaxI[s], posMaxJ[s]);
        }
    }

    void maxDirtyConvInitScales(double& strengthOptimum, int& optimumScale, int& posI, int& posJ) {
        std::vector<double> maxima(nInitScales_, 0.0);
        std::vector<int> posMaxI(nInitScales_, 0), posMaxJ(nInitScales_, 0);
        searchScales(maxima, posMaxI, posMaxJ);
#if ASP_DEVICE
        if (probe_) {  // the setup probe (tests): the last search's extrema per scale
            probe_->maxima = maxima;
            probe_->posI = posMaxI;
            probe_->posJ = posMaxJ;
        }
#endif
        for (int s = 0; s < nInitScales_; ++s) {
            if (normMethod_ == 2 && s > 0) {
                const double normalization = std::sqrt(kTwoPi * initScaleSizes_[s]);
                maxima[s] /= normalization;
            }
        }
        for (int s = 0; s < nInitScales_; ++s) {
            if (std::abs(maxima[s]) > std::abs(strengthOptimum)) {
                optimumScale = s;
                strengthOptimum = maxima[s];
                posI = posMaxI[s];
                posJ = posMaxJ[s];
            }
        }
        lastSearchAllScales_ = nInitScales_ > 1;
        if (options_.asp_scale_significance && nInitScales_ > 1 && !noiseScale_.empty()) {
            maxSignificance_ = 0.0;
            int sigScale = -1;
            for (int s = 1; s < nInitScales_; ++s) {
                if (!measuredNoise(noiseScale_[s])) continue;
                const double sig = std::abs(maxima[s]) / noiseScale_[s];
                if (sig > maxSignificance_) { maxSignificance_ = sig; sigScale = s; }
            }
            if (std::abs(maxima[0]) < threshold_ && sigScale > 0 && significanceReached()) {
                optimumScale = sigScale;
                strengthOptimum = maxima[sigScale];
                posI = posMaxI[sigScale];
                posJ = posMaxJ[sigScale];
            }
        }
        if (optimumScale > 0) {
            const double normalization = std::sqrt(
                kTwoPi / (std::pow(1.0 / psfWidth_, 2) + std::pow(1.0 / initScaleSizes_[optimumScale], 2)));
            if (normMethod_ == 2) strengthOptimum *= std::sqrt(kTwoPi * initScaleSizes_[optimumScale]);
            strengthOptimum /= normalization;
        }
    }

    std::vector<double> getActiveSetAspen() {
        if (!switchedToHogbom_ &&
            std::accumulate(numIterNoGoodAspen_.begin(), numIterNoGoodAspen_.end(), 0) >= 5) {
            switchedToHogbom(false);
            timing_.n_switch_point_scales += switchedToHogbom_;
        }
        nInitScales_ = switchedToHogbom_ ? 1 : static_cast<int>(initScaleSizes_.size());
        auto clock = std::chrono::steady_clock::now();

        double strengthOptimum = 0.0;
        int optimumScale = 0, posI = 0, posJ = 0;
        goodAspActiveSet_.clear();
        goodAspAmplitude_.clear();
        maxDirtyConvInitScales(strengthOptimum, optimumScale, posI, posJ);

        strengthOptimum_ = strengthOptimum;
        posOptI_ = posI;
        posOptJ_ = posJ;
        optimumScale_ = optimumScale;
        optimumScaleSize_ = initScaleSizes_[optimumScale];

        timing_.t_search += lap(clock);
        if (optimumScale_ == 0) return {};

        double rescale = std::fabs(strengthOptimum / psfWidth_);
        if (!(rescale > 0.0) || !std::isfinite(rescale)) rescale = 1.0;
        FastObjective<T> obj{residual_, psfCutouts_, psfXfrPad_, padNx_, padNy_, nx_, ny_,
                             posI, posJ, 1.0 / rescale, fftThreads_, objWork_};
#if ASP_DEVICE
        if (psfXfrDevice_ && !psfXfrHost_) obj.needPsfXfrPad = [this] { ensureHostPsfXfrPad(); };
        ensureHost();  // the fit's objective (and dirtyAt below) read the residual on the host
        if (dev_)      // asp=gpu's "objective" pass: the evaluations' transforms on the device
            obj.deviceSpectra = [this](const aspdev::ObjectiveGrid& g, Buf<double>& CA, Buf<double>& CD) {
                return deviceObjective(g, CA, CD);
            };
        if (dev_)
            obj.deviceTakes = [this](int lx, int ly, bool padded, int nr, int nc) {
                return deviceObjectiveTakes(lx, ly, padded, nr, nc);
            };
#endif
        std::vector<double> x = {strengthOptimum / rescale, initScaleSizes_[optimumScale]};
        std::vector<double> sc = {std::fabs(strengthOptimum) / rescale, initScaleSizes_[optimumScale]};
        asplbfgs::Options opt;  // m=1, maxits=5, eps*=1e-3 -> matches ALGLIB call
        const asplbfgs::Report fitReport = asplbfgs::minimize(
            x, sc, [&obj](const std::vector<double>& xx, std::vector<double>& gg) { return obj(xx, gg); }, opt);
        timing_.t_fit += lap(clock);
        timing_.n_fits += 1;
        timing_.n_fit_evaluations += fitReport.evaluations;

        double amp = x[0] * rescale;
        double scale = std::fabs(x[1]);
        // The fit can widen a Gaussian past the scale the search tested: cut
        // it back; the amplitude that fits is where the gradient, linear in
        // the amplitude, vanishes. (Reference, PR #410, verbatim. obj is this
        // file's objective: a pure function of its argument and of the
        // residual, which nothing changes between the fit and here; it keeps
        // no memo of earlier evaluations, and its cutout cache, plans and
        // per-thread buffers are keyed by the grid or rewritten before they
        // are read. Like the reference, the two evaluations are not counted
        // in n_fit_evaluations, and their time goes to t_fit.)
        const double least = options_.asp_min_mask_coverage;
        if (maskCoverage(posI, posJ, scale) < least) {
            const double tested = initScaleSizes_[optimumScale];
            double lo = tested < scale && maskCoverage(posI, posJ, tested) >= least ? tested : 0.0;
            double hi = scale;
            for (int step = 0; step < 12; ++step) {
                const double mid = 0.5 * (lo + hi);
                if (maskCoverage(posI, posJ, mid) < least)
                    hi = mid;
                else
                    lo = mid;
            }
            scale = lo;
            std::vector<double> gradAt0(2), gradAt1(2);
            obj({0.0, scale}, gradAt0);
            obj({1.0, scale}, gradAt1);
            amp = gradAt0[0] / (gradAt0[0] - gradAt1[0]) * rescale;
            timing_.t_fit += lap(clock);
        }
        if (scale < 0.4) {
            scale = 0.0;
            amp = dirtyAt(posOptI_, posOptJ_);  // avoid divergence from huge amp
        }
        goodAspAmplitude_.push_back(amp);
        goodAspActiveSet_.push_back(scale);
        strengthOptimum_ = amp;
        optimumScaleSize_ = scale;
        return goodAspActiveSet_;
    }

    double peakResidualMasked() {
#if ASP_DEVICE
        if (dev_ && dev_->on_device()) return devicePeakResidualMasked();
#endif
        // The reference's serial loop. Its two running sums are kept in locals and stored at the end: the same
        // additions in the same order, but held in registers (as double members they may alias the double mask
        // rows read here, and for T = double the residual's items too, so each addition would go through memory;
        // measured 3x slower for either T, NOTES_u1 "Aliasing check").
        double minVal = 0.0;
        double maxVal = 0.0;
        double sumSquares = 0.0;
        double bboxSumSquares = 0.0;
        const Box& box = initScaleMaskBoxes_[0];
        for (int j = blc1_; j <= trc1_; ++j) {
            const bool inRows = (j >= box.j0 && j <= box.j1);
            const T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
            const double* mrow = initScaleMasks_[0].d.data() + static_cast<std::size_t>(j) * nx_;
            for (int i = blc0_; i <= trc0_; ++i) {
                const double d = static_cast<double>(drow[i]);
                bboxSumSquares += d * d;
                if (inRows && i >= box.i0 && i <= box.i1) {
                    const double v = d * mrow[i];
                    sumSquares += v * v;
                    if (v > maxVal) maxVal = v;
                    if (v < minVal) minVal = v;
                }
            }
        }
        sumSquares_ = sumSquares;
        bboxSumSquares_ = bboxSumSquares;
        sumRadius_ = 0.0;  // lane U1: both sums are the reference's
        sumsPending_ = false;
        peakSigned_ = std::fabs(maxVal) >= std::fabs(minVal) ? maxVal : minVal;
#if ASP_DEVICE
        sumSquaresErr_ = 0.0;  // the serial sums above are the reference's
        bboxSumSquaresErr_ = 0.0;
#endif
        return std::max(std::fabs(maxVal), std::fabs(minVal));
    }

    // -----------------------------------------------------------------------
    // Lane U1 (asp-gpu DESIGN §19 U1; eval/phase4/impl/NOTES_u1.md "Step 1 design").
    // -----------------------------------------------------------------------
    void count(std::atomic<std::int64_t> CertifiedStats::* counter) const {
        if (call_) (call_->stats.*counter).fetch_add(1, std::memory_order_relaxed);
    }

    // peakResidualMasked after a Hogbom-mode point update of a certified plane: the box pass gives its value and
    // peakSigned_ (exact), sumSquares_ with its radius, and the next scale-0 search (held for this iteration).
    // bboxSumSquares_ is not made (NaN, pending): its readers (the runlong tests, through rms) run in Asp mode, and
    // the first search with !switchedToHogbom_ after this pass restores both sums first (cachedScale0), on the
    // residual this pass read. The stop after a Hogbom run and the history, which read the sums otherwise, keep a
    // plane off this path (clean_plane).
    double boxPassPeak() {
        const Box& box = initScaleMaskBoxes_[0];
        if (rowExtrema_.empty()) rowExtrema_.resize(1);
        const Mat& w = initScaleMasks_[0];
        if (mask0BytesState_ == 0) {  // the plane's first box pass (a test's _force byte_mask=False: the double rows)
            mask0BytesState_ = (!call_ || call_->force.byte_mask) && byte_mask(w, box, mask0Bytes_) ? 1 : -1;
            if (mask0BytesState_ > 0) count(&CertifiedStats::byte_mask_planes);
        }
        const BoxPass p =
            mask0BytesState_ > 0
                ? box_pass(residual_, [&](int j) { return mask0Bytes_.row(j); }, nx_, ny_, box, nthreads(),
                           rowExtrema_[0], boxRowSums_)
                : box_pass(residual_, [&](int j) { return w.d.data() + static_cast<std::size_t>(j) * nx_; }, nx_,
                           ny_, box, nthreads(), rowExtrema_[0], boxRowSums_);
        peakSigned_ = std::fabs(p.maxVal) >= std::fabs(p.minVal) ? p.maxVal : p.minVal;
        sumSquares_ = p.sum;
        sumRadius_ = p.radius * radiusScale_;
        bboxSumSquares_ = std::numeric_limits<double>::quiet_NaN();
        sumsPending_ = true;
        scale0Iteration_ = iteration_;
        scale0Max_ = p.search;
        scale0I_ = p.searchI;
        scale0J_ = p.searchJ;
        count(&CertifiedStats::box_passes);
        return std::max(std::fabs(p.maxVal), std::fabs(p.minVal));
    }

    // Both sums made the reference's again: its serial loop on the residual the box pass read (nothing has written
    // it since: the callers below are the search of the same iteration and the next iteration's divergence test).
    // The peak and peakSigned_ it sets are the box pass's (Lemma L1). Returns whether it ran (sums were pending).
    bool restoreSums() {
        if (!sumsPending_) return false;
        static_cast<void>(peakResidualMasked());
        count(&CertifiedStats::restores);
        return true;
    }

    // The scale-0 search of searchScales from the box pass of this iteration (one use; Lemma L1 makes it
    // find_max_abs_mask_box's result). A search with !switchedToHogbom_ restores the sums first: the next
    // iteration's rms and its runlong tests read the bounding-box sum.
    bool cachedScale0(double& maxAbs, int& posI, int& posJ) {
        if (sumsPending_ && !switchedToHogbom_) restoreSums();
        if (scale0Iteration_ != iteration_) return false;
        scale0Iteration_ = -1;
        maxAbs = scale0Max_;
        posI = scale0I_;
        posJ = scale0J_;
        count(&CertifiedStats::cached_searches);
        return true;
    }

    // The main loop's divergence test. On an exact sum it is the reference's (PlaneStopTest<double>, decision for
    // decision). On a box pass's sum, CertifiedStopTest decides when every sum within the radius decides alike;
    // when it cannot (Uncertain, its state unchanged), the serial sum of the residual the pass read (unchanged)
    // decides; when even that cannot, because the lowest sum so far is known only within a radius, Uncertain goes
    // to clean_plane, which runs the plane again from its inputs without the box pass.
    int checkDivergence() {
        const double peak = std::abs(peakResidual_);
        if (sumRadius_ == 0.0) return stopTest_.check_divergence(peak, aspdev::Sum{sumSquares_, 0.0}, divergence_);
        ++inexactDecisions_;
        count(&CertifiedStats::inexact_decisions);
        const bool replay = call_ && call_->force.replay_at > 0 && inexactDecisions_ == call_->force.replay_at;
        if (!replay) {
            try {
                return stopTest_.check_divergence(peak, aspdev::Sum{sumSquares_, sumRadius_}, divergence_);
            } catch (const aspdev::Uncertain&) {
            }
        }
        // A box pass's sum is pending here (only the serial loop clears sumRadius_), so this makes it the serial sum.
        if (restoreSums()) count(&CertifiedStats::resolve_restores);
        if (sumRadius_ == 0.0) count(&CertifiedStats::resolved);
        if (replay) throw aspdev::Uncertain("asp=fast: a replay forced by the test option _force (replay_at)");
        return stopTest_.check_divergence(peak, aspdev::Sum{sumSquares_, 0.0}, divergence_);
    }

    void recordComponent(double peak, double rms, int i, int j, double scale, double flux) {
        if (!options_.record_iteration_history) return;
        timing_.history_peak.push_back(peak);
        timing_.history_rms.push_back(rms);
        timing_.history_l.push_back(j);
        timing_.history_m.push_back(i);
        timing_.history_scale.push_back(scale);
        timing_.history_flux.push_back(flux);
    }
    double maskedRms() const { return nMasked_ > 0 ? std::sqrt(sumSquares_ / nMasked_) : 0.0; }

    // The model update (reference aspclean()).
    int aspclean() {
        double totalFlux = 0.0;
        int converged = 0;
        int stopPointModeCounter = 0;
        double initRMSResidual = 1000.0;

        iteration_ = startingIter_;
        if (options_.record_iteration_history) {
            const Box& box = initScaleMaskBoxes_[0];
            for (int j = box.j0; j <= box.j1; ++j)
                for (int i = box.i0; i <= box.i1; ++i) nMasked_ += initScaleMasks_[0](i, j) != 0.0;
        }
        if (options_.asp_residual_components) {
            if (residualComponentPhase() == deconvolvers::STOP_DIVERGED) {
                stopCode_ = deconvolvers::STOP_DIVERGED;
                peakResidual_ = peakResidualMasked();
                return -3;
            }
            startingIter_ = iteration_;
            if (options_.asp_scale_significance) estimateScaleNoise();
            std::vector<double> scaleSizes = getActiveSetAspen();
            scaleSizes.push_back(0.0);
            defineAspScales(scaleSizes);
        }

        peakResidual_ = peakResidualMasked();
        const int num = std::max(1, (trc0_ - blc0_) * (trc1_ - blc1_));
        auto rmsResidual = [&]() { return bboxSumSquares_ / num; };
        initRMSResidual = rmsResidual();
#if ASP_DEVICE
        if (bboxSumSquaresErr_ != 0.0) {  // a device measure (after a device write-back) left it inexact: the lazy sum
            exactBboxSumSquares();
            initRMSResidual = rmsResidual();
        }
        const double initRMSRadius = bboxSumSquaresErr_;  // the radius of the sum each RMS is taken from
#endif

        auto clock = std::chrono::steady_clock::now();
        for (int ii = startingIter_; ii < maxNiter_; ++ii) {
            ++iteration_;
            lap(clock);
            const auto iterationStart = clock;
#if ASP_DEVICE
            // a bounding-box sum the device left inexact (after a device measure) is made exact at its readers, the
            // runlong tests (DESIGN §6.2, the lazy sum): nothing changes the residual between its peakResidualMasked
            // and them
            double rms = rmsResidual();
            double rmsRadius = bboxSumSquaresErr_;
            auto exactRms = [&]() {
                if (rmsRadius == 0.0) return;
                exactBboxSumSquares();
                rms = rmsResidual();
                rmsRadius = bboxSumSquaresErr_;
            };
#else
            const double rms = rmsResidual();
#endif
            double usedScale = switchedToHogbom_ ? 0.0 : optimumScaleSize_;
            timing_.t_bookkeeping += lap(clock);

            if (normMethod_ == 1) {
                if (!switchedToHogbom_ &&
                    (std::abs(peakResidual_) < fusedThreshold_ ||
                     ((std::abs(strengthOptimum_) < (5e-4 * fusedThreshold_)) && (numNoChange_ >= 2)))) {
#if ASP_DEVICE
                    exactRms();
                    aspdev::require_exact("the runlong test", initRMSRadius, rmsRadius);
#endif
                    bool runlong = (initRMSResidual > rms && initRMSResidual / rms < 1.5);
                    switchedToHogbom(runlong);
                    timing_.n_switch_fused += switchedToHogbom_;
                    if (numNoChange_ >= 2) numNoChange_ = 0;
                }
                if (!switchedToHogbom_ && numNoChange_ >= 2) {
                    numNoChange_ = 0;
#if ASP_DEVICE
                    exactRms();
                    aspdev::require_exact("the runlong test", initRMSRadius, rmsRadius);
#endif
                    bool runlong = (initRMSResidual > rms && initRMSResidual / rms < 1.5);
                    switchedToHogbom(runlong);
                    timing_.n_switch_no_change += switchedToHogbom_;
                }
            }

            if (!switchedToHogbom_) {
                if (numIterNoGoodAspen_.size() >= 10) numIterNoGoodAspen_.pop_front();
                numIterNoGoodAspen_.push_back(optimumScaleSize_ == 0 ? 1 : 0);
            }

            totalFlux += (strengthOptimum_ * gain_);
            totalFlux_ = totalFlux;
            if (ii == startingIter_) maximumResidual_ = std::abs(peakResidual_);

            bool significantScale = false;
            if (options_.asp_scale_significance && std::abs(peakResidual_) < computeThreshold() &&
                !noiseScale_.empty()) {
                if (!lastSearchAllScales_ || switchedToHogbom_) {
                    switchedToHogbom_ = false;
                    numHogbomIter_ = 0;
                    getActiveSetAspen();
                }
                significantScale = optimumScale_ > 0 && significanceReached();
                if (significantScale) usedScale = optimumScaleSize_;
            }
            if (std::abs(peakResidual_) < computeThreshold() && !significantScale) {
                converged = 1;
                stopCode_ = deconvolvers::STOP_THRESHOLD;
                switchedToHogbom_ = false;
                break;
            }
#if ASP_DEVICE
            if (stopTest_.check_divergence(std::abs(peakResidual_), aspdev::Sum{sumSquares_, sumSquaresErr_},
                                           divergence_) != deconvolvers::STOP_NONE) {
#else
            if (checkDivergence() != deconvolvers::STOP_NONE) {
#endif
                converged = -3;
                stopCode_ = deconvolvers::STOP_DIVERGED;
                switchedToHogbom_ = false;
                break;
            }
            if (std::abs(strengthOptimum_) < (1e-6 * fusedThreshold_)) {
                converged = 1;
                stopCode_ = deconvolvers::STOP_ALGORITHM;
                switchedToHogbom_ = false;
                break;
            }
            if ((nInitScales_ > 1) && stopAtLargeScaleNegative_ && optimumScale_ == (nInitScales_ - 1) &&
                strengthOptimum_ < 0.0) {
                converged = -2;
                stopCode_ = deconvolvers::STOP_ALGORITHM;
                break;
            }
            if (stopPointMode_ > 0) {
                stopPointModeCounter = (optimumScale_ == 0) ? stopPointModeCounter + 1 : 0;
                if (stopPointModeCounter >= stopPointMode_) {
                    didStopPointMode_ = true;
                    converged = -1;
                    stopCode_ = deconvolvers::STOP_ALGORITHM;
                    break;
                }
            }
            const double iterationGain =
                (significantScale && options_.asp_significance_gain > 0.0) ? options_.asp_significance_gain : gain_;
            const double scaleFactor = iterationGain * strengthOptimum_;
            const double peakBefore = peakSigned_;
            double componentFlux = scaleFactor;
            if (options_.record_components) {
                components_.push_back(static_cast<double>(posOptI_));
                components_.push_back(static_cast<double>(posOptJ_));
                components_.push_back(usedScale);
                components_.push_back(scaleFactor);
            }
            lap(clock);
#if ASP_DEVICE
            if (usedScale == 0.0 && devicePointUpdate(scaleFactor)) {
                timing_.t_update_point += lap(clock);
                timing_.n_point_components += 1;
            } else if (usedScale == 0.0) {
                ensureHost();
                ensureHostModel();
                beforeWrite();
                hostWrites(true, true);
#else
            if (usedScale == 0.0) {
#endif
                modelAdd(posOptI_, posOptJ_, scaleFactor);
                const int di = nx_ / 2 - posOptI_, dj = ny_ / 2 - posOptJ_;
                const int i0 = std::max(0, -di), i1 = std::min(nx_, nx_ - di);
                const int j0 = std::max(0, -dj), j1 = std::min(ny_, ny_ - dj);
                if (j1 > j0) {
                    parallel_for(threads_for(nthreads(), double(j1 - j0) * std::max(0, i1 - i0), kElemGrain),
                                 static_cast<std::size_t>(j1 - j0), [&](std::size_t b, std::size_t e) {
                                     for (std::size_t r = b; r < e; ++r) {
                                         const int j = j0 + static_cast<int>(r);
                                         const double* prow = psfd_.data() + static_cast<std::size_t>(j + dj) * nx_;
                                         T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
                                         for (int i = i0; i < i1; ++i)
                                             drow[i] = static_cast<T>(static_cast<double>(drow[i]) -
                                                                      scaleFactor * prow[i + di]);
                                     }
                                 });
                }
                timing_.t_update_point += lap(clock);
                timing_.n_point_components += 1;
            } else {
                const std::vector<double> rx = gaussian_profile(nx_, posOptI_, usedScale, 0, nx_ - 1);
                const std::vector<double> ry = gaussian_profile(ny_, posOptJ_, usedScale, 0, ny_ - 1);
                std::vector<double> gx(padNx_, 0.0), gy(padNy_, 0.0);
                std::copy(rx.begin(), rx.end(), gx.begin());
                std::copy(ry.begin(), ry.end(), gy.begin());
                const std::vector<cd> X = aspfft::rfft1d_half(gx);
                const std::vector<cd> Y = aspfft::fft1d_forward(gy);
                const double norm = 1.0 / (kSqrtTwoPi * usedScale);
                componentFlux = scaleFactor * norm * std::accumulate(rx.begin(), rx.end(), 0.0) *
                                std::accumulate(ry.begin(), ry.end(), 0.0);
                scaleUpdate(X, Y, rx, ry, norm, scaleFactor);
                timing_.t_update_scale += lap(clock);
                timing_.n_scale_components += 1;
            }

            prevPeakResidual_ = peakResidual_;
            // lane U1: after a Hogbom-mode point update of a certified plane, the box pass
            peakResidual_ = certified_ && switchedToHogbom_ && usedScale == 0.0 ? boxPassPeak() : peakResidualMasked();
            recordComponent(peakBefore, maskedRms(), posOptI_, posOptJ_, usedScale, componentFlux);
            timing_.t_bookkeeping += lap(clock);
            const double noChange = options_.asp_no_change_tolerance > 0.0
                                        ? options_.asp_no_change_tolerance * std::fabs(prevPeakResidual_)
                                        : 1e-4;
            if (!switchedToHogbom_ && std::fabs(peakResidual_ - prevPeakResidual_) < noChange) numNoChange_ += 1;

            if (switchedToHogbom_) {
#if ASP_DEVICE
                ++hogbomPasses_;
#endif
                if (numHogbomIter_ == 0) {
                    switchedToHogbom_ = false;
#if ASP_DEVICE
                    if (stopAfterHogbomRun_)
                        aspdev::require_exact("the stop after a Hogbom run", initRMSRadius, rmsRadius);
#endif
                    if (stopAfterHogbomRun_ && !(initRMSResidual > rms && initRMSResidual / rms < 1.5)) {
                        converged = 1;
                        stopCode_ = deconvolvers::STOP_ALGORITHM;
                        break;
                    }
                } else {
                    numHogbomIter_ -= 1;
                }
            }

            std::vector<double> tempScaleSizes = getActiveSetAspen();
            tempScaleSizes.push_back(0.0);
            defineAspScales(tempScaleSizes);
            if (significantScale) {
                timing_.n_significance_components += 1;
                timing_.t_significance +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - iterationStart).count();
            }
        }
        if (!converged && maxNiter_ > startingIter_) stopCode_ = deconvolvers::STOP_MAX_ITER;
        if (!converged && verbose_) std::fprintf(stderr, "[aspclean] failed to reach stopping threshold\n");
        return converged;
    }

    // The residual update of a scale component (reference: the separable
    // spectrum times the PSF spectrum on the padded grid, inverted; model and
    // residual updated on the image), with only the image rows inverted and
    // each row applied as it is made.
    void scaleUpdate(const std::vector<cd>& X, const std::vector<cd>& Y, const std::vector<double>& rx,
                     const std::vector<double>& ry, double norm, double scaleFactor) {
#if ASP_DEVICE
        if (deviceScaleUpdate(X, Y, rx, ry, norm, scaleFactor)) return;  // asp=gpu's "scale_update" pass (DESIGN §6.2)
        ensureHost();
        ensureHostModel();
        beforeWrite();
        hostWrites(true, true);
        ensureHostPsfXfrPad();  // a host consumer of psfXfrPad_
#endif
        const std::size_t hx = static_cast<std::size_t>(padNx_) / 2 + 1;
        const std::size_t nt = nthreads();
        padSpec_.resize(static_cast<std::size_t>(ny_) * hx);
        auto plan = pd::get_plan<pd::pocketfft_c<double>>(static_cast<std::size_t>(padNy_));
        aspfft2::column_blocks(hx, static_cast<std::size_t>(padNy_), 1, nt,
                               [&](std::size_t k0, std::size_t nl, std::vector<Buf<cv>>& bufs) {
                                   cv* P = bufs[0].data();
                                   const cv xk = aspfft2::vlanes(X.data(), k0, nl);
                                   for (int ky = 0; ky < padNy_; ++ky) {
                                       const cd ay = norm * Y[static_cast<std::size_t>(ky)];
                                       const cv p =
                                           aspfft2::vlanes(psfXfrPad_.data() + static_cast<std::size_t>(ky) * hx, k0, nl);
                                       P[ky] = aspfft2::vmul(aspfft2::vmul(aspfft2::vbroadcast(ay), xk), p);
                                   }
                                   plan->exec(P, 1.0, false);
                                   aspfft2::scatter(P, 0, static_cast<std::size_t>(ny_), padSpec_.data(), hx, k0, nl);
                               });
        const double fct = 1.0 / (static_cast<double>(padNx_) * static_cast<double>(padNy_));
        aspfft2::c2r_rows(static_cast<std::size_t>(padNx_), static_cast<std::size_t>(ny_), fct, nt,
                          [&](std::size_t r) { return padSpec_.data() + r * hx; },
                          [&](std::size_t r, const double* row) {
                              const int j = static_cast<int>(r);
                              const double gyj = norm * ry[static_cast<std::size_t>(j)];
                              T* mrow = model_ + static_cast<std::size_t>(j) * nx_;
                              T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
                              for (int i = 0; i < nx_; ++i) {
                                  mrow[i] += static_cast<T>(scaleFactor * (gyj * rx[static_cast<std::size_t>(i)]));
                                  drow[i] = static_cast<T>(static_cast<double>(drow[i]) - scaleFactor * row[i]);
                              }
                          });
    }
};

// ---------------------------------------------------------------------------
// Lane U1: a plane of the fast module (clean_plane's own branch; the dev
// module's cleaners never take the box pass). An eligible plane runs with the
// box pass (Cleaner::certify): no iteration history and no stop after a
// Hogbom run (both read the sums of squares otherwise), Hogbom runs possible
// (asp_fused_threshold >= 0), a model that is not the residual, a budget, a
// search region, at most 2^33 pixels (aspdev::Sum's bound is proved for
// n u <= 2^-20; nx ny bounds the box's n) and the calling thread in the
// default floating-point state (default_fp_state: the radius's proof, and no
// unmasked exception). When a divergence
// decision is still open on the serial sum (the lowest sum so far is known
// only within a radius: checkDivergence), its residual and model are restored
// from the snapshot taken here and a cleaner without the box pass runs it
// again: today's asp=fast, whose bits are the reference's. The snapshot
// (2 b N bytes) is taken only when a decision can read a sum
// (max_iter_divergence >= 0, or a test's replay_at), by a threaded copy into
// uninitialized storage, and freed before the replay or when the plane ends;
// a failed allocation (nothrow, before any write) runs the plane as an
// ineligible one.
// ---------------------------------------------------------------------------
template <typename T>
AspResult clean_plane_fast(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nx, int ny, double gain,
                           double threshold_per_cycle, int max_iter_per_cycle_updated, double asp_fused_threshold,
                           double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                           int asp_scale_normalization_method, bool asp_stop_after_hogbom_run, bool verbose,
                           const deconvolvers::DivergenceControl<double>& divergence, const FftThreads& fft_threads,
                           const AspOptions& options) {
    CertifiedCall* const call = certified_call();
    if (call) call->stats.planes.fetch_add(1, std::memory_order_relaxed);
    auto run = [&](bool certified) {
        Cleaner<T> cleaner(residual, model, psf, mask, nx, ny, gain, threshold_per_cycle, max_iter_per_cycle_updated,
                           asp_fused_threshold, asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                           asp_scale_normalization_method, asp_stop_after_hogbom_run, verbose, divergence,
                           fft_threads, options);
        if (certified) cleaner.certify(call);
        return cleaner.run();
    };
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    bool region = !mask;
    for (std::size_t k = 0; !region && k < n; ++k) region = static_cast<double>(mask[k]) >= kMaskThreshold;
    const bool eligible = model != residual && !asp_stop_after_hogbom_run && !options.record_iteration_history &&
                          !(asp_fused_threshold < 0) && max_iter_per_cycle_updated > 0 && region &&
                          static_cast<double>(n) <= 0x1p33 && default_fp_state();
    if (!eligible) return run(false);
    const std::size_t snapshot_elements = 2 * n;  // residual and model
    const std::size_t snapshot_bytes = snapshot_elements * sizeof(T);
    const auto release_snapshot = [call, snapshot_bytes](T* data) noexcept {
        delete[] data;
        if (call) call->stats.live_snapshot_bytes.fetch_sub(snapshot_bytes, std::memory_order_relaxed);
    };
    std::unique_ptr<T[], decltype(release_snapshot)> snapshot(nullptr, release_snapshot);
    if (divergence.max_iter_divergence >= 0 || (call && call->force.replay_at > 0)) {
        // Uninitialized (the threaded copy below is the first touch of its pages) and nothrow: taken before the
        // plane's first write, so a failed allocation (or a test's snapshot_fails) runs today's code instead.
        if (!(call && call->force.snapshot_fails)) snapshot.reset(new (std::nothrow) T[snapshot_elements]);
        if (!snapshot) return run(false);
        if (call) {
            auto& stats = call->stats;
            const auto live = stats.live_snapshot_bytes.fetch_add(snapshot_bytes, std::memory_order_relaxed) + snapshot_bytes;
            auto peak = stats.peak_snapshot_bytes.load(std::memory_order_relaxed);
            while (peak < live && !stats.peak_snapshot_bytes.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {
                // Another plane updated the peak; compare against its value.
            }
        }
        constexpr std::size_t kChunk = std::size_t(1) << 20;
        const std::size_t chunks = (n + kChunk - 1) / kChunk;
        T* const copy = snapshot.get();
        parallel_for(threads_for(fft_threads.get(), double(2 * n), 8 * kElemGrain), chunks,
                     [&](std::size_t b, std::size_t e) {
                         for (std::size_t c = b; c < e; ++c) {
                             const std::size_t k0 = c * kChunk, m = std::min(kChunk, n - k0);
                             std::memcpy(copy + k0, residual + k0, m * sizeof(T));
                             std::memcpy(copy + n + k0, model + k0, m * sizeof(T));
                         }
                     });
        if (call) call->stats.snapshots.fetch_add(1, std::memory_order_relaxed);
    }
    if (call) call->stats.certified_planes.fetch_add(1, std::memory_order_relaxed);
    try {
        return run(true);
    } catch (const aspdev::Uncertain&) {
        if (!snapshot) throw;  // not reached: without a snapshot no decision is left open
        std::memcpy(residual, snapshot.get(), n * sizeof(T));
        std::memcpy(model, snapshot.get() + n, n * sizeof(T));
        snapshot.reset();
        if (call) call->stats.replays.fetch_add(1, std::memory_order_relaxed);
        return run(false);
    }
}

template <typename T>
AspResult clean_plane(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nx, int ny, double gain,
                      double threshold_per_cycle, int max_iter_per_cycle_updated, double asp_fused_threshold,
                      double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                      int asp_scale_normalization_method, bool asp_stop_after_hogbom_run, bool verbose,
                      const deconvolvers::DivergenceControl<double>& divergence, const FftThreads& fft_threads,
                      const AspOptions& options = AspOptions{}) {
    std::vector<std::pair<std::size_t, T>> nonFinite;
    if (mask) {
        const std::size_t n = static_cast<std::size_t>(nx) * ny;
        for (std::size_t k = 0; k < n; ++k)
            if (!(static_cast<double>(mask[k]) > kMaskThreshold) && !std::isfinite(residual[k])) {
                nonFinite.emplace_back(k, residual[k]);
                residual[k] = T(0);
            }
    }
#if ASP_DEVICE
    // asp=gpu (DESIGN §5, P6): the plane may hold a slot of the thread's table during its Hogbom runs. It keeps
    // its residual and model as they are at its first write; on Uncertain, NonFinite or DeviceFailure they are
    // restored and a cleaner without a device runs the plane again, here, so its bits are the fast's. The device
    // takes no plane whose model is its residual (the host's modelAdd would write the residual's stale host
    // copy), and no call that reads a sum of squares at every iteration (the history) or at the end of each
    // Hogbom run (the stop after a Hogbom run), or that has no Hogbom runs (a negative fused threshold).
    // A plane with no budget, or whose mask has no value of 0.99 or more (noClean_), never writes: it takes no slot,
    // not even at a device pass of its setup.
    bool region = !mask;
    for (std::size_t k = 0, n = static_cast<std::size_t>(nx) * ny; !region && k < n; ++k)
        region = static_cast<double>(mask[k]) >= kMaskThreshold;
    aspdev::PlaneDevice<T> device(aspdev::thread_table(), residual, model, nx, ny,
                                  model != residual && !asp_stop_after_hogbom_run &&
                                      !options.record_iteration_history && !(asp_fused_threshold < 0) &&
                                      max_iter_per_cycle_updated > 0 && region);
    AspResult result;
    try {
        Cleaner<T> cleaner(residual, model, psf, mask, nx, ny, gain, threshold_per_cycle, max_iter_per_cycle_updated,
                           asp_fused_threshold, asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                           asp_scale_normalization_method, asp_stop_after_hogbom_run, verbose, divergence,
                           fft_threads, options);
        cleaner.attach(&device);
        result = cleaner.run();
    } catch (const aspdev::Replay& why) {
        device.replay(why);
        Cleaner<T> cleaner(residual, model, psf, mask, nx, ny, gain, threshold_per_cycle, max_iter_per_cycle_updated,
                           asp_fused_threshold, asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                           asp_scale_normalization_method, asp_stop_after_hogbom_run, verbose, divergence,
                           fft_threads, options);
        result = cleaner.run();
    }
#else
    // Lane U1: the box pass where the plane is eligible, with its replay (clean_plane_fast).
    const AspResult result = clean_plane_fast<T>(residual, model, psf, mask, nx, ny, gain, threshold_per_cycle,
                                                 max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                                                 asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                                                 asp_stop_after_hogbom_run, verbose, divergence, fft_threads, options);
#endif
    for (const auto& [k, value] : nonFinite) residual[k] = value;
    return result;
}

// Whether one of the n items of `a` is not finite or of magnitude 2^64 or
// more, that is, has a biased exponent e of at least bias + 64: exactly then
// does e + (2^bits - bias - 64), added in the exponent field, carry into the
// top bit of the word. An and, an add and an or per item, which vectorise;
// `threads` share the items.
template <typename T>
bool any_wild(Unaligned<T> a, std::size_t n, std::size_t threads) {
    static_assert(std::numeric_limits<T>::is_iec559 && (sizeof(T) == 4 || sizeof(T) == 8));
    using U = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    constexpr int kExponentBits = sizeof(T) == 8 ? 11 : 8;
    constexpr int kFractionBits = std::numeric_limits<T>::digits - 1;
    constexpr U kBias = (U(1) << (kExponentBits - 1)) - 1;
    constexpr U kExponent = ((U(1) << kExponentBits) - 1) << kFractionBits;
    constexpr U kCarry = ((U(1) << kExponentBits) - kBias - 64) << kFractionBits;
    std::atomic<bool> wild{false};
    parallel_for(threads_for(threads, double(n), 8 * kElemGrain), n, [&](std::size_t b, std::size_t e) {
        U any = 0;
        for (std::size_t k = b; k < e; ++k) {
            U bits;
            std::memcpy(&bits, a.bytes + k * sizeof(T), sizeof(T));
            any |= (bits & kExponent) + kCarry;
        }
        if (any >> (8 * sizeof(U) - 1)) wild.store(true, std::memory_order_relaxed);
    });
    return wild.load(std::memory_order_relaxed);
}

}  // namespace

void check_controls(double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                    int asp_scale_normalization_method, double asp_min_mask_coverage) {
    if (asp_psf_width != -1.0 && !(std::isfinite(asp_psf_width) && asp_psf_width > 0.0))
        throw std::invalid_argument("asp_psf_width must be positive, or -1 to estimate it");
    if (asp_largest_scale < -1)
        throw std::invalid_argument("asp_largest_scale must be at least 0, or -1 for the default scales");
    if (asp_stop_point_mode == 0 || asp_stop_point_mode < -1)
        throw std::invalid_argument("asp_stop_point_mode must be positive, or -1 to disable it");
    if (asp_scale_normalization_method != 1 && asp_scale_normalization_method != 2)
        throw std::invalid_argument("asp_scale_normalization_method must be 1 or 2");
    if (!(asp_min_mask_coverage >= 0.0 && asp_min_mask_coverage < 1.0))
        throw std::invalid_argument("asp_min_mask_coverage must be at least 0 and below 1");
}

namespace {

// Whether the residual holds a wild value (any_wild) that the model update
// reads: a value that is not finite outside the search region is zero during
// the model update (clean_plane), as in the reference.
template <typename T>
bool residual_needs_reference(Unaligned<T> residual, Unaligned<T> mask, std::size_t n, std::size_t threads) {
    if (!any_wild(residual, n, threads)) return false;
    for (std::size_t k = 0; k < n; ++k) {
        const double r = static_cast<double>(residual[k]);
        if (std::isfinite(r) ? !(std::fabs(r) < 0x1p64)
                             : (!mask || static_cast<double>(mask[k]) > kMaskThreshold))
            return true;
    }
    return false;
}

}  // namespace

template <typename T>
bool needs_reference(Unaligned<T> residual, Unaligned<T> model, Unaligned<T> psf, Unaligned<T> mask,
                     std::size_t n, std::size_t npsf, int threads) {
    const std::size_t nt = static_cast<std::size_t>(std::max(1, threads));
    return any_wild(psf, npsf, nt) || any_wild(model, n, nt) || residual_needs_reference(residual, mask, n, nt);
}

template <typename T>
int planes_needing_reference(Unaligned<T> residual, Unaligned<T> model, Unaligned<T> psf, Unaligned<T> mask, int nt,
                             int nf, int np_img, int np_psf, std::size_t plane, int threads,
                             unsigned char* declined) {
    const std::size_t nth = static_cast<std::size_t>(std::max(1, threads));
    const int npsf = std::max(0, nt * nf * np_psf), nplanes = std::max(0, nt * nf * np_img);
    std::vector<unsigned char> psfWild(static_cast<std::size_t>(npsf));
    for (int q = 0; q < npsf; ++q) psfWild[q] = any_wild(psf.at(static_cast<std::size_t>(q) * plane), plane, nth);
    int count = 0;
    for (int p = 0; p < nplanes; ++p) {
        const int q = p / np_img * np_psf + (np_psf == 1 ? 0 : p % np_img);  // its PSF plane
        const std::size_t off = static_cast<std::size_t>(p) * plane;
        declined[p] = psfWild[q] || any_wild(model.at(off), plane, nth) ||
                      residual_needs_reference(residual.at(off), mask.at(off), plane, nth);
        count += declined[p];
    }
    return count;
}

template <typename T>
AspResult aspclean_plane(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nx, int ny, double gain,
                         double threshold_per_cycle, int max_iter_per_cycle_updated, double asp_fused_threshold,
                         double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                         int asp_scale_normalization_method, bool asp_stop_after_hogbom_run, bool verbose,
                         const deconvolvers::DivergenceControl<double>& divergence, int fft_threads,
                         const AspOptions& options) {
    check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                   options.asp_min_mask_coverage);
    return clean_plane<T>(residual, model, psf, mask, nx, ny, gain, threshold_per_cycle, max_iter_per_cycle_updated,
                          asp_fused_threshold, asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                          asp_scale_normalization_method, asp_stop_after_hogbom_run, verbose, divergence,
                          FftThreads{std::max(1, fft_threads), nullptr}, options);
}

template <typename T>
void aspclean_cube(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nt, int nf, int np_img,
                   int np_psf, int nx, int ny, double gain, const double* threshold_per_cycle,
                   const int* max_iter_per_cycle_updated, double asp_fused_threshold, double asp_psf_width,
                   int asp_largest_scale, int asp_stop_point_mode, int asp_scale_normalization_method,
                   bool asp_stop_after_hogbom_run, int processing_function_threads,
                   const deconvolvers::DivergenceControl<double>& divergence, AspResult* results,
                   const AspOptions& options, const ReferencePlanes& reference) {
    check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                   options.asp_min_mask_coverage);
    const int nplanes = nt * nf * np_img;
    if (nplanes <= 0) return;
    const std::size_t plane = static_cast<std::size_t>(ny) * nx;
    const int nthreads = std::max(1, std::min(processing_function_threads, nplanes));
    std::atomic<int> active(nthreads);
    const FftThreads fft_threads{std::max(1, processing_function_threads), &active};
    std::atomic<int> next(0);
    CertifiedCall* const call = certified_call();  // lane U1, tests only: the caller's knobs and counts
#if ASP_DEVICE
    // The calling thread's table (asp=gpu), for the workers' planes: each takes a free slot at its first write
    // and returns it at its end (aspdev::PlaneDevice).
    const std::shared_ptr<aspdev::DeviceTable> table = aspdev::call_table();
#endif
    auto worker = [&]() {
#if ASP_DEVICE
        const aspdev::ThreadTable scope(table);
#endif
        const CertifiedCallScope certified(call);
        int p;
        while ((p = next.fetch_add(1)) < nplanes) {
            // A plane that needs the reference, with the threads that the
            // reference's driver gives the transforms of a plane at its start.
            if (reference.declined && reference.declined[p]) {
                results[p] = reference.run(p, static_cast<int>(fft_threads.get()));
                continue;
            }
            const int tt = p / (nf * np_img);
            const int nn = (p / np_img) % nf;
            const int pp = p % np_img;
            const int pidx = (np_psf == 1) ? 0 : pp;
            const std::size_t img_off = ((static_cast<std::size_t>(tt) * nf + nn) * np_img + pp) * plane;
            const std::size_t psf_off = ((static_cast<std::size_t>(tt) * nf + nn) * np_psf + pidx) * plane;
            auto plane_options = options;
            if (options.scale_setup)
                plane_options.scale_setup += (tt * nf + nn) * np_psf + pidx;
            results[p] = clean_plane<T>(residual + img_off, model + img_off, psf.at(psf_off), mask.at(img_off), nx,
                                        ny, gain, threshold_per_cycle[p], max_iter_per_cycle_updated[p],
                                        asp_fused_threshold,
                                        asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                                        asp_scale_normalization_method, asp_stop_after_hogbom_run, false, divergence,
                                        fft_threads, plane_options);
        }
        active.fetch_sub(1, std::memory_order_relaxed);
    };
    astroviper::run_threads(nthreads, [&](int) { worker(); });
}

#if ASP_DEVICE
// The setup probe of the dev module's _pass_check (tests; asp_device.hpp): a cleaner with clean's defaults but for
// the options, with `table` attached through a PlaneDevice (none for a null table: the fast's host code).
template <typename T>
aspdev::SetupProbe probe_setup(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                               const aspdev::ProbeOptions& o, std::shared_ptr<aspdev::DeviceTable> table) {
    AspOptions options;
    options.asp_min_mask_coverage = o.minMaskCoverage;
    options.asp_scale_significance = o.scaleSignificance;
    const deconvolvers::DivergenceControl<double> divergence{-1, 1.0, 1.0};
    const FftThreads threads{std::max(1, o.threads), nullptr};
    const bool attached = table != nullptr;
    aspdev::PlaneDevice<T> device(std::move(table), residual, model, nx, ny, true);
    Cleaner<T> cleaner(residual, model, Unaligned<T>{reinterpret_cast<const unsigned char*>(psf)},
                       Unaligned<T>{reinterpret_cast<const unsigned char*>(mask)}, nx, ny, 0.1, 0.0, 100, 0.0,
                       o.psfWidth, o.largestScale, -1, 1, false, false, divergence, threads, options);
    if (attached) cleaner.attach(&device);
    return cleaner.probeSetup();
}
template aspdev::SetupProbe probe_setup<float>(float*, float*, const float*, const float*, int, int,
                                               const aspdev::ProbeOptions&, std::shared_ptr<aspdev::DeviceTable>);
template aspdev::SetupProbe probe_setup<double>(double*, double*, const double*, const double*, int, int,
                                                const aspdev::ProbeOptions&, std::shared_ptr<aspdev::DeviceTable>);

// The update probe of the dev module's _update_check (tests; asp_device.hpp): probe_setup's cleaner, then
// Cleaner::probeUpdate on `components` ((posI, posJ, scale, factor) each).
template <typename T>
aspdev::UpdateProbe probe_update(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                                 const aspdev::ProbeOptions& o, std::shared_ptr<aspdev::DeviceTable> table,
                                 const std::vector<std::array<double, 4>>& components) {
    AspOptions options;
    options.asp_min_mask_coverage = o.minMaskCoverage;
    options.asp_scale_significance = o.scaleSignificance;
    const deconvolvers::DivergenceControl<double> divergence{-1, 1.0, 1.0};
    const FftThreads threads{std::max(1, o.threads), nullptr};
    const bool attached = table != nullptr;
    aspdev::PlaneDevice<T> device(std::move(table), residual, model, nx, ny, true);
    Cleaner<T> cleaner(residual, model, Unaligned<T>{reinterpret_cast<const unsigned char*>(psf)},
                       Unaligned<T>{reinterpret_cast<const unsigned char*>(mask)}, nx, ny, 0.1, 0.0, 100, 0.0,
                       o.psfWidth, o.largestScale, -1, 1, false, false, divergence, threads, options);
    if (attached) cleaner.attach(&device);
    return cleaner.probeUpdate(components);
}
template aspdev::UpdateProbe probe_update<float>(float*, float*, const float*, const float*, int, int,
                                                 const aspdev::ProbeOptions&, std::shared_ptr<aspdev::DeviceTable>,
                                                 const std::vector<std::array<double, 4>>&);
template aspdev::UpdateProbe probe_update<double>(double*, double*, const double*, const double*, int, int,
                                                  const aspdev::ProbeOptions&, std::shared_ptr<aspdev::DeviceTable>,
                                                  const std::vector<std::array<double, 4>>&);

// The phase probe of the dev module's _phase_check (tests; asp_device.hpp): a cleaner with the residual components
// on (record_components too), the given threshold and budget, then Cleaner::probePhase.
template <typename T>
aspdev::PhaseProbe probe_phase(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                               const aspdev::ProbeOptions& o, std::shared_ptr<aspdev::DeviceTable> table) {
    AspOptions options;
    options.asp_min_mask_coverage = o.minMaskCoverage;
    options.asp_scale_significance = o.scaleSignificance;
    options.asp_residual_components = true;
    options.record_components = true;
    options.asp_residual_component_positive_only = o.positiveOnly;
    const deconvolvers::DivergenceControl<double> divergence{-1, 1.0, 1.0};
    const FftThreads threads{std::max(1, o.threads), nullptr};
    const bool attached = table != nullptr;
    aspdev::PlaneDevice<T> device(std::move(table), residual, model, nx, ny, true);
    Cleaner<T> cleaner(residual, model, Unaligned<T>{reinterpret_cast<const unsigned char*>(psf)},
                       Unaligned<T>{reinterpret_cast<const unsigned char*>(mask)}, nx, ny, 0.1, o.threshold,
                       o.maxIter, 0.0, o.psfWidth, o.largestScale, -1, 1, false, false, divergence, threads, options);
    if (attached) cleaner.attach(&device);
    return cleaner.probePhase();
}
template aspdev::PhaseProbe probe_phase<float>(float*, float*, const float*, const float*, int, int,
                                               const aspdev::ProbeOptions&, std::shared_ptr<aspdev::DeviceTable>);
template aspdev::PhaseProbe probe_phase<double>(double*, double*, const double*, const double*, int, int,
                                                const aspdev::ProbeOptions&, std::shared_ptr<aspdev::DeviceTable>);

// The objective probe of the dev module's _objective_check (tests; asp_device.hpp): probe_setup's cleaner, then
// Cleaner::probeObjective on `points` ((amp, scale) each).
template <typename T>
aspdev::ObjectiveProbe probe_objective(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                                       const aspdev::ProbeOptions& o, std::shared_ptr<aspdev::DeviceTable> table,
                                       const std::vector<std::array<double, 2>>& points) {
    AspOptions options;
    options.asp_min_mask_coverage = o.minMaskCoverage;
    options.asp_scale_significance = o.scaleSignificance;
    const deconvolvers::DivergenceControl<double> divergence{-1, 1.0, 1.0};
    const FftThreads threads{std::max(1, o.threads), nullptr};
    const bool attached = table != nullptr;
    aspdev::PlaneDevice<T> device(std::move(table), residual, model, nx, ny, true);
    Cleaner<T> cleaner(residual, model, Unaligned<T>{reinterpret_cast<const unsigned char*>(psf)},
                       Unaligned<T>{reinterpret_cast<const unsigned char*>(mask)}, nx, ny, 0.1, o.threshold,
                       o.maxIter, 0.0, o.psfWidth, o.largestScale, -1, 1, false, false, divergence, threads, options);
    if (attached) cleaner.attach(&device);
    return cleaner.probeObjective(points);
}
template aspdev::ObjectiveProbe probe_objective<float>(float*, float*, const float*, const float*, int, int,
                                                       const aspdev::ProbeOptions&,
                                                       std::shared_ptr<aspdev::DeviceTable>,
                                                       const std::vector<std::array<double, 2>>&);
template aspdev::ObjectiveProbe probe_objective<double>(double*, double*, const double*, const double*, int, int,
                                                        const aspdev::ProbeOptions&,
                                                        std::shared_ptr<aspdev::DeviceTable>,
                                                        const std::vector<std::array<double, 2>>&);
#endif
template bool needs_reference<float>(Unaligned<float>, Unaligned<float>, Unaligned<float>, Unaligned<float>,
                                      std::size_t, std::size_t, int);
template bool needs_reference<double>(Unaligned<double>, Unaligned<double>, Unaligned<double>, Unaligned<double>,
                                       std::size_t, std::size_t, int);
template int planes_needing_reference<float>(Unaligned<float>, Unaligned<float>, Unaligned<float>, Unaligned<float>,
                                              int, int, int, int, std::size_t, int, unsigned char*);
template int planes_needing_reference<double>(Unaligned<double>, Unaligned<double>, Unaligned<double>,
                                               Unaligned<double>, int, int, int, int, std::size_t, int, unsigned char*);
template AspResult aspclean_plane<float>(float*, float*, Unaligned<float>, Unaligned<float>, int, int, double, double,
                                         int, double, double, int, int, int, bool, bool,
                                         const deconvolvers::DivergenceControl<double>&, int, const AspOptions&);
template AspResult aspclean_plane<double>(double*, double*, Unaligned<double>, Unaligned<double>, int, int, double,
                                          double, int, double, double, int, int, int, bool, bool,
                                          const deconvolvers::DivergenceControl<double>&, int, const AspOptions&);
template void aspclean_cube<float>(float*, float*, Unaligned<float>, Unaligned<float>, int, int, int, int, int, int,
                                   double, const double*, const int*, double, double, int, int, int, bool, int,
                                   const deconvolvers::DivergenceControl<double>&, AspResult*, const AspOptions&,
                                   const ReferencePlanes&);
template void aspclean_cube<double>(double*, double*, Unaligned<double>, Unaligned<double>, int, int, int, int, int,
                                    int, double, const double*, const int*, double, double, int, int, int, bool, int,
                                    const deconvolvers::DivergenceControl<double>&, AspResult*, const AspOptions&,
                                    const ReferencePlanes&);

// Lane U1, tests only (_aspclean_fast_ext._pass_check): the box pass on given values, beside the reference's serial
// lines on them (peakResidualMasked's loop over the bounding box, then find_max_abs_mask_box's serial scan), so T5u
// can compare the two bit for bit and check the radius; with `useBytes`, the box pass reads the mask as
// bytes (U1.2), which needs a mask of 1.0 and +0.0 in the box.
template <typename T>
PassCheck pass_check(const T* residual, const double* mask0, int nx, int ny, const int box[4], const int bbox[4],
                     int threads, bool useBytes) {
    Mat w(nx, ny);
    std::copy(mask0, mask0 + static_cast<std::size_t>(nx) * ny, w.d.begin());
    const Box b{box[0], box[1], box[2], box[3]};
    std::vector<RowExtrema> rows;
    std::vector<double> sums;
    const std::size_t nt = static_cast<std::size_t>(std::max(1, threads));
    ByteMask bm;
    if (useBytes && !byte_mask(w, b, bm))
        throw std::invalid_argument("_pass_check: byte_mask=True needs a mask of 1.0 and +0.0 in the box");
    const BoxPass p =
        useBytes ? box_pass(residual, [&](int j) { return bm.row(j); }, nx, ny, b, nt, rows, sums)
              : box_pass(residual, [&](int j) { return w.d.data() + static_cast<std::size_t>(j) * nx; }, nx, ny, b, nt,
                         rows, sums);
    PassCheck out;
    out.peak = std::max(std::fabs(p.maxVal), std::fabs(p.minVal));
    out.peak_signed = std::fabs(p.maxVal) >= std::fabs(p.minVal) ? p.maxVal : p.minVal;
    out.search = p.search;
    out.search_i = p.searchI;
    out.search_j = p.searchJ;
    out.sum = p.sum;
    out.radius = p.radius;
    out.terms = static_cast<double>(std::max(0, b.j1 - b.j0 + 1)) * std::max(0, b.i1 - b.i0 + 1);
    // the reference's lines (peakResidualMasked, asp_clean.cpp's serial loop), as asp_clean_fast.cpp runs them
    double minVal = 0.0, maxVal = 0.0, sumSquares = 0.0, bboxSumSquares = 0.0;
    for (int j = bbox[1]; j <= bbox[3]; ++j) {
        const bool inRows = (j >= b.j0 && j <= b.j1);
        const T* drow = residual + static_cast<std::size_t>(j) * nx;
        const double* mrow = w.d.data() + static_cast<std::size_t>(j) * nx;
        for (int i = bbox[0]; i <= bbox[2]; ++i) {
            const double d = static_cast<double>(drow[i]);
            bboxSumSquares += d * d;
            if (inRows && i >= b.i0 && i <= b.i1) {
                const double v = d * mrow[i];
                sumSquares += v * v;
                if (v > maxVal) maxVal = v;
                if (v < minVal) minVal = v;
            }
        }
    }
    out.serial_peak = std::max(std::fabs(maxVal), std::fabs(minVal));
    out.serial_peak_signed = std::fabs(maxVal) >= std::fabs(minVal) ? maxVal : minVal;
    out.serial_sum = sumSquares;
    out.serial_bbox_sum = bboxSumSquares;
    std::vector<RowExtrema> scratch;
    find_max_abs_mask_box(residual, w, b, out.serial_search, out.serial_search_i, out.serial_search_j, 1, scratch);
    return out;
}

template PassCheck pass_check<float>(const float*, const double*, int, int, const int[4], const int[4], int, bool);
template PassCheck pass_check<double>(const double*, const double*, int, int, const int[4], const int[4], int,
                                     bool);

}  // namespace aspclean_fast
