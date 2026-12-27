// Fast CPU implementation of the Asp (Coral) model update.
//
// The algorithm, its control flow and every floating-point expression that
// feeds a decision or an output are those of the reference, asp_clean.cpp of
// deconvolvers/aspclean, so the model, the residual, the components and the
// history are the same bits. A call with a value that is not finite (or of
// magnitude 2^64 or more) where the transforms would read it is the
// reference's to run (needs_reference): only on such values can a NaN's sign
// bit or payload differ. What the cleaner stores is the reference's too
// (asp_storage.hpp, and the text at the class Cleaner there). What changes is
// how the work is done:
//  * the transforms of the columns run two columns at a time in pocketfft's
//    vectors (asp_lanes.hpp), and one pass over the columns makes all the
//    products that need them: the scales of a search or of the masks, the two
//    convolutions of an evaluation of a fit;
//  * the rows of an inverse transform go to the pass that reads them on the
//    thread that made them (residual updates, peak searches, scale masks);
//    only rows whose values are added up go in order, one at a time;
//  * the scale masks are made on the rows of the mask's bounding box alone;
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
//    misfit of a point it has evaluated (the same inputs give the same bits).

#include "asp_clean_fast.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "asp_certified.hpp"
#include "asp_lanes.hpp"
#include "asp_lbfgs.hpp"
#include "asp_snapshot.hpp"
#include "asp_storage.hpp"
#include "fft_passes.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"
#include "strict_fp.hpp"
#include "thread_pool.hpp"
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

using aspclean::Box;
using aspclean::Buf;
using aspclean::cd;
using aspclean::CleanMask;
using aspclean::FftThreads;
using aspclean::good_fft_size;
using aspclean::kMaskThreshold;
using aspclean::NonFiniteOutside;
using aspclean::PlaneInputs;
using aspclean::PsfSpectra;
using aspclean::ScaleBits;
using aspclean::Spectrum;
using aspclean::weight;
using astroviper::pool::parallel_for;
using astroviper::pool::threads_for;
using astroviper::scalar_load;
using astroviper::fft::fft1d_forward;
using astroviper::fft::rfft1d_half;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kSqrtTwoPi = 2.5066282746310002;
constexpr double kElemGrain = 32768.0;  // elementwise work per thread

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

// PSF Gaussian width (mean FWHM in pixels) that seeds the initial scales: the
// reference's psf_gaussian_width, verbatim.
template <typename T>
double psf_gaussian_width(const T* psf, int nx, int ny) {
    auto at = [&](int i, int j) {
        return static_cast<double>(astroviper::scalar_load(psf, static_cast<std::size_t>(j) * nx + i));
    };
    // Locate the PSF peak (expected near the centre, value ~ 1).
    int px = nx / 2, py = ny / 2;
    double peak = at(px, py);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const double v = at(i, j);
            if (v > peak) { peak = v; px = i; py = j; }
        }
    if (peak <= 0.0) return std::max(1.0, 2.5 * std::abs(at(0, 0)) + 1.0);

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
            const double val = at(i, j) / peak;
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
        for (int i = px + 1; i < nx && at(i, py) / peak > 0.5; ++i) ++wx;
        for (int i = px - 1; i >= 0 && at(i, py) / peak > 0.5; --i) ++wx;
        for (int j = py + 1; j < ny && at(px, j) / peak > 0.5; ++j) ++wy;
        for (int j = py - 1; j >= 0 && at(px, j) / peak > 0.5; --j) ++wy;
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
// The reference's peak search (PeakSearch), by rows. The serial scan keeps the
// first pixel in row-major order that beats the running extreme (strict
// comparisons, NaN never), from 0 at (0, 0) (or the value at (0, 0) when the
// box is the whole image). Each row's first strict extreme, merged in row
// order with the same strict test, is the same pixel.
// ---------------------------------------------------------------------------
struct RowExtrema {
    double mx = -std::numeric_limits<double>::infinity();
    double mn = std::numeric_limits<double>::infinity();
    int mxI = -1, mnI = -1;
};

// Of the columns [i0, i1] of a row times the mask of scale s, whose bits are given.
template <typename V>
inline RowExtrema row_extrema(const V* arow, const ScaleBits* bits, int s, int i0, int i1) {
    RowExtrema e;
    for (int i = i0; i <= i1; ++i) {
        const double v = static_cast<double>(arow[i]) * weight(bits[i], s);
        if (v > e.mx) { e.mx = v; e.mxI = i; }
        if (v < e.mn) { e.mn = v; e.mnI = i; }
    }
    return e;
}

inline bool whole_image(const Box& box, int nx, int ny) {
    return box.i0 == 0 && box.j0 == 0 && box.i1 == nx - 1 && box.j1 == ny - 1;
}

// Merge of the rows j0.. of a box into the search's result.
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

// The search of scale 0: `masks` holds the bits of the scale masks, [ny][nx].
template <typename V>
void find_max_abs_mask_box(const V* a, const ScaleBits* masks, int nx, int ny, const Box& box, double& maxAbs,
                           int& posI, int& posJ, int nthreads, std::vector<RowExtrema>& scratch) {
    double start = 0.0;
    if (whole_image(box, nx, ny)) start = static_cast<double>(a[0]) * weight(masks[0], 0);
    const int nrows = std::max(0, box.j1 - box.j0 + 1);
    scratch.resize(static_cast<std::size_t>(nrows));
    const double work = double(nrows) * std::max(0, box.i1 - box.i0 + 1);
    parallel_for(threads_for(nthreads, work, kElemGrain), static_cast<std::size_t>(nrows),
                 [&](std::size_t b, std::size_t e) {
                     for (std::size_t r = b; r < e; ++r) {
                         const std::size_t row = (static_cast<std::size_t>(box.j0) + r) * nx;
                         scratch[r] = row_extrema(a + row, masks + row, 0, box.i0, box.i1);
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
//    proved for n <= 2^33: clean_plane's eligibility).
//    A row is one thread's whatever the thread count, so the extrema, the sum
//    and its radius are the same bits at any number of threads.
// ---------------------------------------------------------------------------
struct BoxPass {
    double maxVal = 0.0, minVal = 0.0;  // peakResidualMasked's (start +0)
    double search = 0.0;                // find_max_abs_mask_box's maxAbs, at (searchI, searchJ)
    int searchI = 0, searchJ = 0;
    double sum = 0.0, radius = 0.0;  // the box's sum of squares, and its radius (aspdev::Sum)
};

template <typename V>
BoxPass box_pass(const V* a, const ScaleBits* masks, int nx, int ny, const Box& box, int nthreads,
                 std::vector<RowExtrema>& rows, std::vector<double>& sums) {
    const int nrows = std::max(0, box.j1 - box.j0 + 1);
    const int ncols = std::max(0, box.i1 - box.i0 + 1);
    rows.resize(static_cast<std::size_t>(nrows));
    sums.resize(static_cast<std::size_t>(nrows));
    parallel_for(threads_for(nthreads, double(nrows) * ncols, kElemGrain), static_cast<std::size_t>(nrows),
                 [&](std::size_t b, std::size_t e) {
                     for (std::size_t r = b; r < e; ++r) {
                         const std::size_t row = (static_cast<std::size_t>(box.j0) + r) * nx;
                         const V* arow = a + row;
                         const ScaleBits* bits = masks + row;
                         RowExtrema ex;
                         double s = 0.0;
                         for (int i = box.i0; i <= box.i1; ++i) {
                             const double v = static_cast<double>(arow[i]) * weight(bits[i], 0);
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
    if (whole_image(box, nx, ny)) start = static_cast<double>(a[0]) * weight(masks[0], 0);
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
    const unsigned int csr = astroviper::pool::fp_state();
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
// The per-Aspen objective (AspObjective of the reference): the same values.
// ---------------------------------------------------------------------------
template <typename T>
struct FastObjective {
    const T* dirty;
    int padNx, padNy;
    int nx, ny;
    int cx, cy;
    double inv_rescale;
    const FftThreads& threads;
    Buf<cd>& work;
    std::function<Spectrum(int, int, bool)> psfOn;  // the PSF's half spectrum on the grid lx x ly (true: the padded one)
    Spectrum psfFT = nullptr;                       // of the grid of the last evaluation
    int psfNx = 0, psfNy = 0;
#if ASP_DEVICE
    // asp=gpu's "objective" pass (empty: none): whether the device takes an evaluation on the grid lx x ly (padded:
    // the padded branch) with nr x nc rows and columns to sum, decided before the host's PSF spectrum is taken (an
    // evaluation on the device needs it on the host only for the slot's first copy of it, R3); then the evaluation's
    // transforms on the device, whose rows of both convolutions go to use(j0, j1, rows, derivative rows) in the order
    // of j (it throws DeviceFailure when it cannot run after deviceTakes said it would).
    std::function<bool(int, int, bool, int, int)> deviceTakes = {};
    std::function<void(const aspdev::ObjectiveGrid&, const aspdev::UseRowPairs&)> deviceRows = {};
#endif

    double operator()(const std::vector<double>& x, std::vector<double>& grad) {
        const double amp = x[0];
        double asc = std::fabs(x[1]);
        if (!std::isfinite(amp) || asc < 1e-3) asc = 1e-3;

        const double sigma5 = 5.0 * asc / 2.0;
        const int minI = std::max(0, compiled_int(cx - sigma5));
        const int maxI = std::min(nx - 1, compiled_int(cx + sigma5));
        const int minJ = std::max(0, compiled_int(cy - sigma5));
        const int maxJ = std::min(ny - 1, compiled_int(cy + sigma5));
        // The sums run over the pixels [minI, maxI) x [minJ, maxJ): none for a scale that
        // has run away beyond the range of int.
        if (maxI <= minI || maxJ <= minJ) {
            grad[0] = grad[1] = 0.0;
            return 0.0;
        }
        const int cols = maxI - minI, rows = maxJ - minJ;
        int lx = good_fft_size(2 * cols + 1), ly = good_fft_size(2 * rows + 1);
        const bool padded = static_cast<double>(lx) * ly >= static_cast<double>(padNx) * padNy;
        int ox = -minI, oy = -minJ, px = 0, py = 0;
        if (padded) {
            lx = padNx; ly = padNy; ox = 0; oy = 0; px = minI; py = minJ;
        }
        const int nthreads = threads.get();
#if ASP_DEVICE
        const bool onDevice = deviceTakes && deviceTakes(lx, ly, padded, rows, cols);
        if (!onDevice && (lx != psfNx || ly != psfNy)) {
#else
        if (lx != psfNx || ly != psfNy) {
#endif
            psfFT.reset();  // before the next one is made
            psfFT = psfOn(lx, ly, padded);
            psfNx = lx;
            psfNy = ly;
        }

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
        const std::vector<cd> Gx = rfft1d_half(gx, 1);
        const std::vector<cd> Hx = rfft1d_half(hxv, 1);
        const std::vector<cd> Gy = fft1d_forward(gy, 1);
        const std::vector<cd> Hy = fft1d_forward(hy, 1);

        const double norm = 1.0 / (kSqrtTwoPi * asc);
        const double dnorm = norm / asc;
        double func = 0.0, dA = 0.0, dS = 0.0;
        // Row j of the sums, from the values there of (Aspen (*) psf) and of its scale derivative.
        auto sumRow = [&](int j, const double* aspConvPsf, const double* dAspConvPsf) {
            const T* drow = dirty + static_cast<std::size_t>(j + minJ) * nx + minI;
            for (int i = 0; i < cols; ++i) {
                const double res = static_cast<double>(drow[i]) * inv_rescale - amp * aspConvPsf[i];
                func += res * res;
                dA += -2.0 * res * aspConvPsf[i];
                dS += -2.0 * amp * res * dAspConvPsf[i];
            }
        };
#if ASP_DEVICE
        if (onDevice) {
            deviceRows(aspdev::ObjectiveGrid{lx, ly, padded, &Gx, &Hx, &Gy, &Hy, norm, dnorm, minJ + oy, rows,
                                             minI + ox, cols},
                       [&](int j0, int j1, const double* a, const double* d) {
                           for (int j = j0; j < j1; ++j)
                               sumRow(j, a + static_cast<std::size_t>(j - j0) * cols,
                                      d + static_cast<std::size_t>(j - j0) * cols);
                       });
            grad[0] = dA;
            grad[1] = dS;
            return func;
        }
#endif
        // The convolution is stored on the pixels of the sums, its derivative goes into them row by row. The
        // transforms of the rows of both are made in one pass over the columns where they fit into the memory that
        // the searches use, else one after the other.
        const int hx = lx / 2 + 1;
        const std::size_t nSpec = static_cast<std::size_t>(hx) * rows;
        const std::size_t nConv = (static_cast<std::size_t>(cols) * rows + 1) / 2;
        const bool together = nConv + 2 * nSpec <= 2 * static_cast<std::size_t>(nx / 2 + 1) * ny;
        work.resize(nConv + (together ? 2 : 1) * nSpec);
        double* conv = reinterpret_cast<double*>(work.data());
        cd* const convSpec = work.data() + nConv;
        cd* const derivativeSpec = together ? convSpec + nSpec : convSpec;
        auto columns = [&](bool convolution, bool derivative) {
            lanes::column_pass(hx, ly, 1, nthreads, [&](int k0, int count, lanes::Lanes* column, const auto& plan) {
                const lanes::Lanes gxk = lanes::load(Gx.data() + k0, count), hxk = lanes::load(Hx.data() + k0, count);
                // product(ky) times the PSF's spectrum and `factor`, transformed: its rows of the sums, to spec.
                auto transform = [&](auto product, double factor, cd* spec) {
                    const cd* psfColumn = psfFT->data() + k0;
                    for (int ky = 0; ky < ly; ++ky, psfColumn += hx)
                        column[ky] = product(ky) * lanes::load(psfColumn, count) * factor;
                    plan.exec(column, 1.0, false);
                    lanes::store_column(column + minJ + oy, rows, count, spec + k0, hx);
                };
                if (convolution) transform([&](int ky) { return gxk * lanes::broadcast(Gy[ky]); }, norm, convSpec);
                if (derivative)
                    transform(
                        [&](int ky) {
                            const lanes::Lanes gyk = lanes::broadcast(Gy[ky]), hyk = lanes::broadcast(Hy[ky]);
                            return hxk * gyk + gxk * hyk - gxk * gyk;
                        },
                        dnorm, derivativeSpec);
            });
        };
        const double fct = 1.0 / (static_cast<double>(lx) * static_cast<double>(ly));
        columns(true, together);
        astroviper::fft::irfft_rows(convSpec, lx, rows, fct, nthreads, [&](int j, const double* row) {
            std::copy_n(row + minI + ox, cols, conv + static_cast<std::size_t>(j) * cols);
        });
        if (!together) columns(false, true);
        astroviper::fft::irfft_rows_in_order(derivativeSpec, lx, rows, fct, nthreads, [&](int j, const double* row) {
            sumRow(j, conv + static_cast<std::size_t>(j) * cols, row + minI + ox);
        });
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
    Cleaner(T* residual, T* model, const T* psf, const CleanMask<T>& mask, int nx, int ny, PsfSpectra<T>& psf_spectra,
            double gain, double threshold, int max_iter_per_cycle_updated, double asp_fused_threshold,
            double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode, int asp_scale_normalization_method,
            bool asp_stop_after_hogbom_run, bool verbose, const deconvolvers::DivergenceControl<double>& divergence,
            const FftThreads& fft_threads, const AspOptions& options)
        : residual_(residual), model_(model), psf_(psf), mask_(mask), nx_(nx), ny_(ny), psfSpectra_(psf_spectra),
          gain_(gain), threshold_(threshold), maxNiter_(max_iter_per_cycle_updated),
          fusedThreshold_(asp_fused_threshold), userLargestScale_(static_cast<double>(asp_largest_scale)),
          stopPointMode_(asp_stop_point_mode), normMethod_(asp_scale_normalization_method),
          stopAfterHogbomRun_(asp_stop_after_hogbom_run), verbose_(verbose), psfWidthInput_(asp_psf_width),
          divergence_(divergence), fftThreads_(fft_threads), options_(options) {}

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
    // module only. `call` (null: none) holds the tests' knobs and counts (_aspclean_fast_ext._with_force);
    // `snapshot` (null: no decision can be left open) is taken before the plane's first write: where there is no
    // memory for it, the plane takes no box pass.
    void certify(CertifiedCall* call, Snapshot<T>* snapshot) {
        certified_ = true;
        call_ = call;
        snapshot_ = snapshot;
        if (call_ && call_->force.radius_scale > 1.0) radiusScale_ = call_->force.radius_scale;
    }
    bool certified() const { return certified_; }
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
        p.scales = noClean_ ? 0 : static_cast<int>(initScaleSizes_.size());
        p.psfDevice = psfXfrDevice_;
        p.masksDevice = masksDevice_;
        p.psfHostCopy = psfXfrDevice_ && psfPadded_ != nullptr;
        p.masksHostCopy = masksHost_;
        const cd* psfFT = psfOnPaddedGrid();
        p.psfXfr.assign(psfFT, psfFT + (static_cast<std::size_t>(padNx_) / 2 + 1) * static_cast<std::size_t>(padNy_));
        ensureHostScaleMasks();
        for (int s = 0; s < p.scales; ++s) {
            std::vector<double> mask(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_));
            for (std::size_t k = 0; k < mask.size(); ++k) mask[k] = weight(scaleMasks_[k], s);
            p.masks.push_back(std::move(mask));
        }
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
            const std::vector<cd> X = rfft1d_half(gx, 1);
            const std::vector<cd> Y = fft1d_forward(gy, 1);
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
    const T* psf_;
    CleanMask<T> mask_;
    int nx_, ny_;
    PsfSpectra<T>& psfSpectra_;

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
    std::vector<double> scaleResponse_;  // setScaleResponses()
    double smoothedOptimum_ = 0.0;       // the residual (*) the scale of the last search, at its place
    int peakI_ = 0, peakJ_ = 0;          // the strongest pixel of the residual in the last search
    // The last search took its scale for the significance, with the peak below
    // the threshold.
    bool takenForSignificance_ = false;

    double psfWidth_ = 0.0;
    int padNx_ = 0, padNy_ = 0;
    Spectrum psfPadded_;  // of the PSF on the padded grid, [padNy][padNx / 2 + 1]: psfOnPaddedGrid()
    std::vector<double> initScaleSizes_;
    int nInitScales_ = 5;
    std::vector<std::vector<cd>> initScaleXfrX_, initScaleXfrY_;
    Buf<ScaleBits> scaleMasks_;  // [ny][nx], the bits of the scales
    std::vector<Box> initScaleMaskBoxes_;
    bool noClean_ = false;
    int blc0_ = 0, blc1_ = 0, trc0_ = 0, trc1_ = 0;

    // The spectra of the searches, fits and updates. It stays between them: fresh
    // pages from the system cost about as much as a transform.
    Buf<cd> work_;
    std::vector<RowExtrema> rowExtrema_;  // of the rows of a search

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
    aspdev::CertifiedStopTest stopTest_;  // PlaneStopTest<double> on sums that the box pass or the device gives a radius
    double sumSquares_ = 0.0;
    double bboxSumSquares_ = 0.0;
    // Lane U1 (certify(); the box pass, the restore, checkDivergence and the cached scale-0 search below).
    bool certified_ = false;
    CertifiedCall* call_ = nullptr;
    Snapshot<T>* snapshot_ = nullptr;
    double radiusScale_ = 1.0;      // tests only (_force radius_scale)
    double sumRadius_ = 0.0;        // radius of sumSquares_ (aspdev::Sum); 0: the serial loop's exact sum
    bool sumsPending_ = false;      // the last pass was a box pass: bboxSumSquares_ is not made, sumSquares_ has a radius
    std::int64_t inexactDecisions_ = 0;
    int scale0Iteration_ = -1;      // iteration_ of the box pass whose scale-0 search result is held below
    double scale0Max_ = 0.0;
    int scale0I_ = 0, scale0J_ = 0;
    std::vector<double> boxRowSums_;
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

    // f(j) for the rows [j0, j1) of a pass, `cols` pixels each, several at once: what the device takes from the host
    // or gives back, a few rows at a time.
    template <typename F>
    void hostRows(int j0, int j1, int cols, F f) const {
        parallel_for(threads_for(nthreads(), double(j1 - j0) * cols, kElemGrain), static_cast<std::size_t>(j1 - j0),
                     [&](std::size_t b, std::size_t e) {
                         for (std::size_t r = b; r < e; ++r) f(j0 + static_cast<int>(r));
                     });
    }
    // The rows of the PSF as doubles, and what else the plane's device copies are made from.
    aspdev::LoadRows psfRows() const {
        return [this](int j0, int j1, double* rows) {
            hostRows(j0, j1, nx_, [&](int j) {
                const T* prow = psf_ + static_cast<std::size_t>(j) * nx_;
                double* row = rows + static_cast<std::size_t>(j - j0) * nx_;
                for (int i = 0; i < nx_; ++i) row[i] = static_cast<double>(scalar_load(prow, i));
            });
        };
    }
    aspdev::PlaneSource planeSource() const {
        const Box& b = initScaleMaskBoxes_[0];
        return {psfRows(), scaleMasks_.data(), aspdev::BoxIndex{b.i0, b.j0, b.i1, b.j1}, psf_};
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
            if (!dev_->enter(planeSource(), first)) return false;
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
    // padded PSF spectrum (psfXfrDevice_) comes to the host only for a host consumer (psfOnPaddedGrid), and so do the
    // scale masks s >= 1 (masksDevice_), whose bits are set only for the host's search of the scales
    // (ensureHostScaleMasks).
    bool psfXfrDevice_ = false;
    bool masksDevice_ = false, masksHost_ = false;

    // The "psf" pass, when the call places it for the padded grid, the engine supports that grid and the plane has
    // (or takes) a slot whose buffers hold it; else the host makes the spectrum.
    void devicePsfXfrPad() {
        const double pixels = static_cast<double>(padNx_) * static_cast<double>(padNy_);
        if (!dev_ || !dev_->places(aspdev::Pass::kPsf, pixels) ||
            !aspdev::pass_grid_supported(aspdev::Pass::kPsf, nx_, ny_))
            return;
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kPsf, pixels);
        if (!slot || !aspdev::psf_pass(*slot, psfRows(), nx_, ny_, padNx_, padNy_)) return;
        dev_->pass_done(aspdev::Pass::kPsf, t0);
        psfXfrDevice_ = true;
    }

    // The device's padded PSF spectrum as the host's (psfOnPaddedGrid).
    void downloadPsfXfr() {
        auto host = std::make_shared<Buf<cd>>(static_cast<std::size_t>(padNx_ / 2 + 1) * padNy_);
        aspdev::psf_download(dev_->exec_slot(), padNx_, padNy_, host->data());
        psfPadded_ = std::move(host);
    }

    // Whether the "masks" pass runs on the device (setInitScaleMasks, after blc/trc and before the masks s >= 1): the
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
    // The "masks" pass: the scale masks s >= 1 with their borders and boxes (setInitScaleMasks' lines for s >= 1),
    // from the mask and the mask of scale 0, whose bits alone are set then.
    template <typename Border>
    void deviceScaleMasks(Border borderOf) {
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        std::vector<int> borders(static_cast<std::size_t>(nInitScales_), 0);
        std::vector<double> scaleSums(static_cast<std::size_t>(nInitScales_), 0.0);
        for (int s = 1; s < nInitScales_; ++s) {
            borders[static_cast<std::size_t>(s)] = borderOf(s);
            scaleSums[static_cast<std::size_t>(s)] = initScaleXfrX_[s][0].real() * initScaleXfrY_[s][0].real();
        }
        aspdev::MaskInputs in;
        in.nx = nx_;
        in.ny = ny_;
        in.scales = nInitScales_;
        in.blc0 = blc0_;
        in.blc1 = blc1_;
        in.trc0 = trc0_;
        in.trc1 = trc1_;
        in.mask = [this](int j0, int j1, double* rows) {
            hostRows(j0, j1, nx_, [&](int j) {
                const std::size_t begin = static_cast<std::size_t>(j) * nx_;
                double* row = rows + static_cast<std::size_t>(j - j0) * nx_;
                for (int i = 0; i < nx_; ++i) row[i] = mask_.at(begin + i);
            });
        };
        in.mask0 = scaleMasks_.data();
        in.scaleSum = scaleSums.data();
        in.least = options_.asp_min_mask_coverage;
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
    // The bits of the scale masks s >= 1 on the host, from the device's bytes, once.
    void ensureHostScaleMasks() {
        if (!masksDevice_ || masksHost_) return;
        aspdev::masks_download(dev_->exec_slot(), ny_, nx_, static_cast<int>(initScaleSizes_.size()),
                               [&](int s, int j0, int j1, const unsigned char* bytes) {
                                   ScaleBits* bits = scaleMasks_.data() + static_cast<std::size_t>(j0) * nx_;
                                   for (std::size_t k = 0; k < static_cast<std::size_t>(j1 - j0) * nx_; ++k)
                                       bits[k] |= static_cast<ScaleBits>((bytes[k] != 0) << s);
                               });
        masksHost_ = true;
    }

    // asp=gpu stage 2, the passes on the residual (DESIGN §6.2): "noise", "search" and "scale_update" run on the
    // plane's slot, on the residual's device copy (made valid there: deviceResident), when the call places them for
    // their grid and the slot's buffers hold them; else the fast's lines run. A device scale update leaves the
    // residual and the model on the device (their host copies stale): peakResidualMasked then takes the device's
    // measure (devicePeakResidualMasked), the search the measure's scale-0 extrema (Lemma L1), and the runlong tests
    // the exact bounding-box sum made from the device's rows (exactBboxSumSquares); every host reader of the residual
    // or the model brings its copy back first (ensureHost, ensureHostModel).
    bool psfXfrUploaded_ = false;          // the host's padded PSF spectrum is in the slot (psf on the host)
    bool masksUploaded_ = false;           // the host's scale masks are in the slot (a device search, masks on the host)
    aspdev::SetupProbe* probe_ = nullptr;  // the setup probe's (tests): the noise samples and the last search

    static constexpr int kElemBytes = static_cast<int>(sizeof(T));

    // The residual's device copy made valid on the plane's slot (PlaneDevice::resident); false: the pass stays on the
    // host.
    bool deviceResident() { return dev_->resident(planeSource()); }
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

    // The "noise" pass: estimateScaleNoise's samples of the convolutions with the scales s >= 1, samples[s] on the
    // rows [rb[s], re[s]), into vals (the host's scale-0 samples and the medians stay); false: the host convolves. The
    // samples' pixels go up once per slot (noiseIdxStamp_: they depend on the mask only, R4).
    std::uint64_t noiseIdxStamp_ = 0;
    bool deviceNoise(std::vector<std::vector<double>>& vals, const std::vector<std::size_t>& samples,
                     const std::vector<int>& rb, const std::vector<int>& re) {
        const double pixels = static_cast<double>(nx_) * static_cast<double>(ny_);
        const int ns = static_cast<int>(initScaleSizes_.size());
        if (!dev_ || ns < 2 || ns > aspdev::kMaxScales || !dev_->places(aspdev::Pass::kNoise, pixels) ||
            !aspdev::pass_grid_supported(aspdev::Pass::kNoise, nx_, ny_))
            return false;
        std::size_t total = 0;
        for (int s = 1; s < ns; ++s)
            if (re[s] > rb[s]) total += samples[s];
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kNoise, pixels);
        if (!slot || !aspdev::noise_fit(*slot, nx_, ny_, ns, total, kElemBytes) || !deviceResident()) return false;
        if (noiseIdxStamp_ == 0) noiseIdxStamp_ = aspdev::next_stamp();  // the samples' pixels never change
        vals.assign(static_cast<std::size_t>(ns), {});
        for (int s = 1; s < ns; ++s)
            if (re[s] > rb[s]) vals[static_cast<std::size_t>(s)].resize(samples[s]);
        const auto pixelsOf = [&](int s, std::int64_t* out) {
            for (int j = rb[s]; j < re[s]; ++j) noisePixels(s, j, [&](std::size_t k) { *out++ = static_cast<std::int64_t>(k); });
        };
        if (!aspdev::noise_pass(dev_->exec_slot(), scaleRows(ns, rb, re), pixelsOf, vals, noiseIdxStamp_))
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
        if (!masksDevice_ && !masksUploaded_) {  // the host's scale masks s >= 1, as bytes, once
            if (!aspdev::masks_upload(*slot, ny_, nx_, nInitScales_,
                                      [&](int s, int j0, int j1, unsigned char* bytes) {
                                          const ScaleBits* bits = scaleMaskRow(j0);
                                          for (std::size_t k = 0; k < static_cast<std::size_t>(j1 - j0) * nx_; ++k)
                                              bytes[k] = (bits[k] >> s) & 1;
                                      }))
                throw aspdev::DeviceFailure("asp device: the scale masks do not fit the slot that holds the search");
            masksUploaded_ = true;
        }
        if (fromStep) {
            aspdev::search_extrema(step_, dev_->whole_image(), nx_, maxima[0], posMaxI[0], posMaxJ[0]);
        } else {
            // the device holds the residual, but peakResidualMasked took no measure since its last write (e.g. after
            // a device write-back with the significance off): it comes back for the host's scale-0 search
            ensureHost();
            find_max_abs_mask_box(residual_, scaleMasks_.data(), nx_, ny_, initScaleMaskBoxes_[0], maxima[0],
                                  posMaxI[0], posMaxJ[0], nthreads(), rowExtrema_);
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
        for (int s = 1; s < nInitScales_; ++s) {
            const Box& b = initScaleMaskBoxes_[s];
            if (b.i1 < b.i0) { maxima[s] = 0.0; posMaxI[s] = 0; posMaxJ[s] = 0; continue; }
            const std::vector<aspdev::RowExtremaWords>& w = rows[static_cast<std::size_t>(s)];
            rowExtrema_.assign(w.size(), RowExtrema{});
            for (std::size_t r = 0; r < w.size(); ++r)
                rowExtrema_[r] = RowExtrema{w[r].mx, w[r].mn, static_cast<int>(w[r].mxI), static_cast<int>(w[r].mnI)};
            const double start = whole_image(b, nx_, ny_) ? w[0].v0 : 0.0;  // row[0] * mask_s(0, 0), the fast's start
            merge_extrema(rowExtrema_.data(), b.j0, re[s] - rb[s], start, maxima[s], posMaxI[s], posMaxJ[s]);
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
        if (!devicePsfXfr(*slot))
            throw aspdev::DeviceFailure("asp device: the PSF spectrum does not fit the slot that holds the update");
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
        double sum = 0.0;
        auto addRow = [&](const T* drow) {
            for (int i = blc0_; i <= trc0_; ++i) {
                const double d = static_cast<double>(drow[i]);
                sum += d * d;
            }
        };
        if (dev_ && dev_->on_device()) {
            dev_->residual_rows(blc1_, trc1_ + 1, addRow);
            dev_->lazy_sum();
        } else {
            for (int j = blc1_; j <= trc1_; ++j) addRow(residual_ + static_cast<std::size_t>(j) * nx_);
        }
        bboxSumSquares_ = sum;
        bboxSumSquaresErr_ = 0.0;
    }

    // asp=gpu stage 2's "residual_phase" pass (step 3, D-L6b-14): residualComponentPhase's box convolutions on the
    // plane's slot when the call places them for the box grid (lx ly pixels) and the slot's arena holds them; every
    // other line of the phase (component() with its tanh, r, the Jacobian's scaling, every sum, the fit) stays the
    // host's. deviceBoxPhase() decides for the whole phase, and puts the PSF's spectrum on the box grid into the arena,
    // where it stays for the phase's convolutions: nothing else uses the arena inside the phase, and the host keeps no
    // copy. A convolution that then cannot run throws DeviceFailure.
    bool deviceBoxPhase(int bx, int by, int lx, int ly) {
        const double pixels = static_cast<double>(lx) * static_cast<double>(ly);
        if (!dev_ || !dev_->places(aspdev::Pass::kResidualPhase, pixels)) return false;
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kResidualPhase, pixels);
        if (!slot || !aspdev::box_fit(*slot, bx, by, lx, ly)) return false;
        return aspdev::box_psf_upload(*slot, bx, by, lx, ly, psfSpectra_.on_grid(lx, ly, nthreads())->data());
    }
    // The convolution of the box image whose rows load(j, row) writes: its rows to make(j, row), several at once, and
    // then to sum(j, row) (if given) in the order of j.
    template <typename Load, typename Make, typename... Sum>
    void deviceBoxConvolve(int bx, int by, int lx, int ly, Load load, Make make, Sum... sum) {
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const bool ran = aspdev::box_convolve_pass(
            dev_->exec_slot(), bx, by, lx, ly,
            [&](int j0, int j1, double* rows) {
                hostRows(j0, j1, bx, [&](int j) { load(j, rows + static_cast<std::size_t>(j - j0) * bx); });
            },
            [&](int j0, int j1, const double* rows) {
                hostRows(j0, j1, bx, [&](int j) { make(j, rows + static_cast<std::size_t>(j - j0) * bx); });
                for (int j = j0; j < j1; ++j) (sum(j, rows + static_cast<std::size_t>(j - j0) * bx), ...);
            });
        if (!ran) throw aspdev::DeviceFailure("asp device: the box convolution did not run on the slot that holds it");
        dev_->pass_done(aspdev::Pass::kResidualPhase, t0);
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
        FastObjective<T> obj = objective(posOptI_, posOptJ_, 1.0);
        for (const std::array<double, 2>& x : points) {
            std::vector<double> grad(2);
            p.value.push_back(obj({x[0], x[1]}, grad));
            p.grad0.push_back(grad[0]);
            p.grad1.push_back(grad[1]);
            double asc = std::fabs(x[1]);
            if (!std::isfinite(x[0]) || asc < 1e-3) asc = 1e-3;
            const double sigma5 = 5.0 * asc / 2.0;
            const int cols = std::min(nx_ - 1, compiled_int(posOptI_ + sigma5)) - std::max(0, compiled_int(posOptI_ - sigma5));
            const int rows = std::min(ny_ - 1, compiled_int(posOptJ_ + sigma5)) - std::max(0, compiled_int(posOptJ_ - sigma5));
            const int lx = good_fft_size(2 * cols + 1), ly = good_fft_size(2 * rows + 1);
            p.padded.push_back(static_cast<double>(lx) * ly >= static_cast<double>(padNx_) * padNy_ ? 1 : 0);
        }
        p.posI = posOptI_;
        p.posJ = posOptJ_;
        p.psfHostCopy = psfXfrDevice_ && psfPadded_ != nullptr;
        if (dev_) p.stats = dev_->stats();
        return p;
    }

private:
    // asp=gpu stage 2's "padded_convolve" and "objective" passes (step 4). The padded PSF spectrum on the slot: the
    // psf pass's, or the host's uploaded once (D-L6b-11); false when the slot's buffer cannot hold it.
    bool devicePsfXfr(const aspdev::ExecSlot& slot) {
        if (psfXfrDevice_ || psfXfrUploaded_) return true;
        const Spectrum psfFT = psfPadded_ ? psfPadded_ : psfSpectra_.on_grid(padNx_, padNy_, nthreads());
        if (!aspdev::psf_upload(slot, padNx_, padNy_, psfFT->data())) return false;
        psfXfrUploaded_ = true;
        return true;
    }

    // The residual phase's write-back convolution of acc ([by][bx]) on the device ("padded_convolve"), then the
    // measure that the next peakResidualMasked takes; false: the host's lines run.
    bool devicePaddedConvolve(const Box& box, int bx, int by, const double* acc) {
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
        in.acc = acc;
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
    // uploaded once into the slot's cutouts buffer and kept while it fits (when the next one does not, the cache starts
    // again from the buffer's head); 0 when it cannot hold the grid's.
    struct CutoutEntry {
        int lx, ly;
        std::size_t offset;
    };
    std::vector<CutoutEntry> cutoutCache_;
    std::size_t cutoutEnd_ = 0;
    cudadrv::CUdeviceptr deviceCutout(const aspdev::ExecSlot& slot, int lx, int ly) {
        const std::size_t bytes = 16 * (static_cast<std::size_t>(lx) / 2 + 1) * static_cast<std::size_t>(ly);
        const aspdev::Stage2Buffers& b = slot.buffers;
        for (const CutoutEntry& c : cutoutCache_)
            if (c.lx == lx && c.ly == ly) return b.cutouts + c.offset;
        if (b.cutouts == 0 || bytes > b.cutoutsBytes) return 0;
        if (cutoutEnd_ + bytes > b.cutoutsBytes) {
            cutoutCache_.clear();
            cutoutEnd_ = 0;
        }
        const std::size_t at = cutoutEnd_;
        aspdev::spectrum_upload(slot, b.cutouts + at, psfSpectra_.on_grid(lx, ly, nthreads())->data(), bytes);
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

    // An objective evaluation's transforms on the device ("objective"), which deviceObjectiveTakes took, their rows to
    // `use`: a pass that then cannot run throws DeviceFailure (the plane replays).
    void deviceObjective(const aspdev::ObjectiveGrid& g, const aspdev::UseRowPairs& use) {
        const double pixels = static_cast<double>(g.lx) * static_cast<double>(g.ly);
        const aspdev::PassClock t0 = dev_->pass_clock();  // pass_s: the pass without its nested transfers (R2)
        const std::optional<aspdev::ExecSlot> slot = dev_->pass_slot(aspdev::Pass::kObjective, pixels);
        cudadrv::CUdeviceptr psf = 0;
        if (slot && aspdev::objective_fit(*slot, g.lx, g.ly, g.nr, g.nc)) {
            if (!g.padded) psf = deviceCutout(*slot, g.lx, g.ly);
            else if (devicePsfXfr(*slot)) psf = slot->buffers.psfXfr;
        }
        if (psf == 0) throw aspdev::DeviceFailure("asp device: the objective did not run on the slot that took it");
        if (!aspdev::objective_pass(dev_->exec_slot(), g, psf, use))
            throw aspdev::DeviceFailure("asp device: the objective did not run on the slot that holds it");
        dev_->pass_done(aspdev::Pass::kObjective, t0);
    }
#endif
    AspResult timing_;
    std::vector<double> components_;

    int nthreads() const { return fftThreads_.get(); }

    double dirtyAt(int i, int j) const { return static_cast<double>(residual_[static_cast<std::size_t>(j) * nx_ + i]); }
    void dirtySet(int i, int j, double v) { residual_[static_cast<std::size_t>(j) * nx_ + i] = static_cast<T>(v); }
    void modelAdd(int i, int j, double v) { model_[static_cast<std::size_t>(j) * nx_ + i] += static_cast<T>(v); }
    double modelSum() const {
        double s = 0.0;
        for (std::size_t k = 0; k < static_cast<std::size_t>(nx_) * ny_; ++k) s += static_cast<double>(model_[k]);
        return s;
    }

    const ScaleBits* scaleMaskRow(int j) const { return scaleMasks_.data() + static_cast<std::size_t>(j) * nx_; }

    double computeThreshold() const { return std::max(0.0 * maximumResidual_, threshold_); }

    // Before a write to the residual or the model: at the plane's first, the copy from which clean_plane can run it
    // again (asp=gpu: PlaneDevice's; asp=fast: lane U1's).
    void beforeWrite() {
#if ASP_DEVICE
        if (dev_) dev_->before_write(nthreads());
#else
        if (snapshot_ == nullptr || snapshot_->taken()) return;
        if (!(call_ && call_->force.snapshot_fails) && snapshot_->take(nthreads())) {
            count(&CertifiedStats::snapshots);
        } else {
            certified_ = false;
            snapshot_ = nullptr;
        }
#endif
    }

    // -----------------------------------------------------------------------
    // The convolutions, on work_: the same transforms, products and factors as
    // the reference's, line by line.
    // -----------------------------------------------------------------------

    // The circular convolutions of the image whose rows load(j, row) writes with the initial scales of which
    // `wanted` has rows: rows(s, spectra) gets the transforms of these rows of each, one scale after the other, for
    // irfft_rows() with imageFactor(). The half spectrum of the image is the first half of work_. One pass over its
    // columns makes the products and the transforms of as many scales as have place for their rows in the second
    // half.
    struct Rows {
        int first = 0, count = 0;
    };
    template <typename Load, typename Use>
    void convolveInitScales(Load load, const std::vector<Rows>& wanted, Use rows) {
        std::vector<int> scales;
        for (int s = 0; s < static_cast<int>(wanted.size()); ++s)
            if (wanted[s].count > 0) scales.push_back(s);
        if (scales.empty()) return;
        const int hx = nx_ / 2 + 1;
        work_.resize(2 * static_cast<std::size_t>(hx) * ny_);
        cd* const spec = work_.data();
        cd* const products = spec + static_cast<std::size_t>(hx) * ny_;
        astroviper::fft::rfft_rows(nx_, ny_, spec, nthreads(), load);
        for (std::size_t begin = 0, end = 0; begin < scales.size(); begin = end) {
            for (int count = 0; end < scales.size() && count + wanted[scales[end]].count <= ny_; ++end)
                count += wanted[scales[end]].count;
            lanes::column_pass(hx, ny_, 2, nthreads(), [&](int k0, int count, lanes::Lanes* buffers, const auto& plan) {
                lanes::Lanes *column = buffers, *product = buffers + ny_;
                lanes::load_column(spec + k0, hx, ny_, count, column);
                if (begin == 0) {  // the first pass transforms the columns, and keeps them if there are more
                    plan.exec(column, 1.0, true);
                    if (end < scales.size()) lanes::store_column(column, ny_, count, spec + k0, hx);
                }
                cd* to = products + k0;
                for (std::size_t q = begin; q < end; ++q) {
                    const lanes::Lanes x = lanes::load(initScaleXfrX_[scales[q]].data() + k0, count);
                    const cd* y = initScaleXfrY_[scales[q]].data();
                    for (int ky = 0; ky < ny_; ++ky) product[ky] = column[ky] * (x * lanes::broadcast(y[ky]));
                    plan.exec(product, 1.0, false);
                    const Rows& kept = wanted[scales[q]];
                    lanes::store_column(product + kept.first, kept.count, count, to, hx);
                    to += static_cast<std::size_t>(hx) * kept.count;
                }
            });
            const cd* from = products;
            for (std::size_t q = begin; q < end; ++q) {
                rows(scales[q], from);
                from += static_cast<std::size_t>(hx) * wanted[scales[q]].count;
            }
        }
    }
    double imageFactor() const { return 1.0 / (static_cast<double>(nx_) * static_cast<double>(ny_)); }
    // Row j of the residual in double precision, for convolveInitScales().
    auto residualRows() const {
        return [this](int j, double* row) {
            const T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
            for (int i = 0; i < nx_; ++i) row[i] = static_cast<double>(drow[i]);
        };
    }

    // The column passes of a convolution with the PSF on an lx x ly grid, in place on work_ ([kept][lx / 2 + 1]):
    // it holds the row transforms of the grid rows [first, first + rows), all others are rows of zeros, and gets
    // those of rows [0, kept) of the convolution.
    void convolveColumns(const cd* psfFT, int lx, int ly, int first, int rows, int kept) {
        const int hx = lx / 2 + 1;
        const std::vector<cd> zeroRow = rfft1d_half(std::vector<double>(static_cast<std::size_t>(lx), 0.0), 1);
        const cd* firstRow = work_.data() + first * static_cast<std::size_t>(hx);
        lanes::column_pass(hx, ly, 1, nthreads(), [&](int k0, int count, lanes::Lanes* column, const auto& plan) {
            std::fill_n(column, ly, lanes::load(zeroRow.data() + k0, count));
            lanes::load_column(firstRow + k0, hx, rows, count, column + first);
            plan.exec(column, 1.0, true);
            const cd* psfColumn = psfFT + k0;
            for (int ky = 0; ky < ly; ++ky, psfColumn += hx) column[ky] = column[ky] * lanes::load(psfColumn, count);
            plan.exec(column, 1.0, false);
            lanes::store_column(column, kept, count, work_.data() + k0, hx);
        });
    }

    // Rows [0, rows) of an inverse transform on an lx x ly grid from their transforms in work_: each goes to
    // make(j, row), on the thread that made it, and then to sum(j, row), one row at a time in the order of j.
    template <typename Make>
    void inverseRows(int lx, int ly, int rows, Make make) {
        astroviper::fft::irfft_rows(work_.data(), lx, rows, 1.0 / (static_cast<double>(lx) * static_cast<double>(ly)),
                                    nthreads(), make);
    }
    template <typename Make, typename Sum>
    void inverseRows(int lx, int ly, int rows, Make make, Sum sum) {
        astroviper::fft::irfft_rows_in_order(work_.data(), lx, rows,
                                             1.0 / (static_cast<double>(lx) * static_cast<double>(ly)), nthreads(),
                                             make, sum);
    }

    // The PSF's half spectrum on the padded grid of the residual updates, held until the next phase of
    // residual-shaped components or the end.
    const cd* psfOnPaddedGrid() {
#if ASP_DEVICE
        if (!psfPadded_ && psfXfrDevice_) downloadPsfXfr();  // asp=gpu's "psf" pass made it
#endif
        if (!psfPadded_) psfPadded_ = psfSpectra_.on_grid(padNx_, padNy_, nthreads());
        return psfPadded_->data();
    }

    // -----------------------------------------------------------------------
    // One-time setup (reference setup()).
    // -----------------------------------------------------------------------
    void setup() {
        padNx_ = PsfSpectra<T>::padded(nx_);
        padNy_ = PsfSpectra<T>::padded(ny_);
#if ASP_DEVICE
        devicePsfXfrPad();  // asp=gpu's "psf" pass (DESIGN §6.2): the PSF's padded spectrum on the device
#endif
        // An empty plane has no PSF to measure (the reference reads past the
        // end of it, and crashes): it takes the floor width.
        if (psfWidthInput_ > 0.0) psfWidth_ = psfWidthInput_;
        else psfWidth_ = nx_ < 1 || ny_ < 1 ? 1.0 : psf_gaussian_width(psf_, nx_, ny_);
        if (psfWidth_ < 1.0) psfWidth_ = 1.0;

        setInitScaleXfrs();
        setInitScaleMasks();
        if (noClean_) return;
        if (options_.asp_scale_significance) setScaleResponses();
        if (options_.asp_scale_significance || options_.asp_residual_components) estimateScaleNoise();
        std::vector<double> scaleSizes = getActiveSetAspen();
        scaleSizes.push_back(0.0);
        defineAspScales(scaleSizes);
    }

    // What a component of the width `size` with the amplitude 1 takes from the residual (*)
    // this Gaussian at its place: the sum over the image of the PSF times (the Gaussian (*)
    // itself), which is separable. The width 0 is a point.
    double responseOfWidth(double size) const {
        if (size == 0.0) return 1.0;
        if (3.0 * size >= std::min(nx_, ny_)) return 0.0;  // too wide for a measured noise: never taken
        const int reach = static_cast<int>(std::ceil(8.7 * size));  // beyond it the Gaussian is below 1e-16
        const int longest = std::min(2 * reach, std::max(nx_, ny_));
        std::vector<double> profile(2 * static_cast<std::size_t>(reach) + 1);
        for (int q = -reach; q <= reach; ++q)
            profile[static_cast<std::size_t>(q + reach)] = std::exp(-0.5 * q * q / (size * size));
        std::vector<double> twice(static_cast<std::size_t>(longest) + 1, 0.0);  // profile (*) profile
        for (int d = 0; d <= longest; ++d)
            for (int q = 0; q + d <= 2 * reach; ++q)
                twice[static_cast<std::size_t>(d)] += profile[static_cast<std::size_t>(q)] * profile[static_cast<std::size_t>(q + d)];
        const int ci = nx_ / 2, cj = ny_ / 2;
        double total = 0.0;
        for (int j = std::max(0, cj - longest); j <= std::min(ny_ - 1, cj + longest); ++j) {
            const T* prow = psf_ + static_cast<std::size_t>(j) * nx_;
            double row = 0.0;
            for (int i = std::max(0, ci - longest); i <= std::min(nx_ - 1, ci + longest); ++i)
                row += static_cast<double>(astroviper::scalar_load(prow, i)) * twice[static_cast<std::size_t>(std::abs(i - ci))];
            total += row * twice[static_cast<std::size_t>(std::abs(j - cj))];
        }
        return total / (kTwoPi * size * size);
    }

    // The residual (*) a Gaussian of the width `size` at the pixel (ci, cj).
    double smoothedAt(int ci, int cj, double size) const {
        if (size == 0.0) return dirtyAt(ci, cj);
        const int reach = static_cast<int>(std::ceil(8.7 * size));
        std::vector<double> profile(static_cast<std::size_t>(reach) + 1);
        for (int q = 0; q <= reach; ++q) profile[static_cast<std::size_t>(q)] = std::exp(-0.5 * q * q / (size * size));
        double total = 0.0;
        for (int j = std::max(0, cj - reach); j <= std::min(ny_ - 1, cj + reach); ++j) {
            const T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
            double row = 0.0;
            for (int i = std::max(0, ci - reach); i <= std::min(nx_ - 1, ci + reach); ++i)
                row += static_cast<double>(drow[i]) * profile[static_cast<std::size_t>(std::abs(i - ci))];
            total += row * profile[static_cast<std::size_t>(std::abs(j - cj))];
        }
        return total / (std::sqrt(kTwoPi) * size);
    }

    // By how much the gain of a component lowers the chi squared of the visibilities, up to
    // one factor: from the residual (*) the component's Gaussian at its place, and the
    // response to it.
    double chiSquaredGain(double amplitude, double smoothed, double response) const {
        const bool ownGain = takenForSignificance_ && options_.asp_significance_gain > 0.0;
        return amplitude * (2.0 * smoothed - (ownGain ? options_.asp_significance_gain : gain_) * amplitude * response);
    }

    // The response of each initial scale. A scale gets 0 if the PSF sees less than a tenth
    // of what it sees of a narrower one: hardly any baseline is short enough for it, and the
    // amplitude of its component would be a small error of the residual over a small response.
    void setScaleResponses() {
        scaleResponse_.assign(initScaleSizes_.size(), 0.0);
        double largest = 0.0;  // of the narrower scales
        for (std::size_t s = 1; s < scaleResponse_.size(); ++s) {
            const double response = responseOfWidth(initScaleSizes_[s]);
            if (response > 0.1 * largest) scaleResponse_[s] = response;
            largest = std::max(largest, response);
        }
    }

    // The noise of a smoothed residual also follows from the noise of the residual and the
    // PSF: exactly with natural weights, and with others it is smaller. Emission that is not
    // cleaned yet leaves a negative bowl around it, which can make the measured noise of a
    // wide scale several times too large. The smaller one of the two is taken, but only at
    // the final threshold: before, there is compact emission left, and wide components would
    // take its flux. A scale without a measured noise, too wide for the image, stays without
    // one.
    void limitScaleNoise() {
        if (!options_.threshold_reached || scaleResponse_.empty() || !measuredNoise(noiseScale_[0])) return;
        for (std::size_t s = 1; s < noiseScale_.size(); ++s)
            if (scaleResponse_[s] > 0.0 && measuredNoise(noiseScale_[s]))
                noiseScale_[s] = std::min(noiseScale_[s], noiseScale_[0] * std::sqrt(scaleResponse_[s]));
    }

    // The pixels k of row j that estimateScaleNoise samples at scale s: every stride-th pixel of the image, outside
    // the mask and a border of three scale sizes (the search convolutions are circular). A scale can be wider than
    // any int (a PSF much wider than the image): then no pixel is inside the border.
    template <typename F>
    void noisePixels(int s, int j, F f) const {
        const double width = 3.0 * initScaleSizes_[s];
        const int border = width < nx_ + ny_ ? static_cast<int>(width) + 1 : nx_ + ny_;
        if (j < border || j >= ny_ - border || nx_ - border <= border) return;
        const std::size_t stride = std::max<std::size_t>(1, static_cast<std::size_t>(nx_) * ny_ / 400000);
        const std::size_t begin = static_cast<std::size_t>(j) * nx_;
        for (std::size_t k = (begin + border + stride - 1) / stride * stride; k < begin + nx_ - border; k += stride)
            if (!(mask_.at(k) > 1e-6)) f(k);
    }

    // Robust noise of the residual and of its convolution with each initial
    // scale (reference estimateScaleNoise): the same samples in the same order.
    void estimateScaleNoise() {
#if ASP_DEVICE
        ensureHost();  // its scale-0 samples are the residual's values on the host
#endif
        const int ns = static_cast<int>(initScaleSizes_.size());
        noiseScale_.assign(ns, std::numeric_limits<double>::infinity());
        // The samples of each scale and their rows: a scale with fewer than 100 has no noise.
        std::vector<std::size_t> samples(ns, 0);
        std::vector<int> rb(ns, 0), re(ns, 0);
        for (int s = 0; s < ns; ++s) {
            for (int j = 0; j < ny_; ++j) {
                const std::size_t before = samples[s];
                noisePixels(s, j, [&](std::size_t) { ++samples[s]; });
                if (samples[s] == before) continue;
                if (before == 0) rb[s] = j;
                re[s] = j + 1;
            }
            if (samples[s] < 100) rb[s] = re[s] = 0;
        }
        // The noise of scale s from its samples, of which each row gives its own.
        std::vector<double> vals;
        auto sampleRow = [&](int s, int j, const auto* row) {
            noisePixels(s, j, [&](std::size_t k) {
                vals.push_back(static_cast<double>(row[k - static_cast<std::size_t>(j) * nx_]));
            });
        };
        auto measure = [&](int s) {
#if ASP_DEVICE
            if (probe_) probe_->noiseSamples[s] = vals;  // the setup probe (tests): the samples before their medians
#endif
            auto mid = vals.begin() + static_cast<std::ptrdiff_t>(vals.size() / 2);
            std::nth_element(vals.begin(), mid, vals.end());
            const double med = *mid;
            for (double& v : vals) v = std::fabs(v - med);
            std::nth_element(vals.begin(), mid, vals.end());
            noiseScale_[s] = 1.4826 * (*mid);
        };
#if ASP_DEVICE
        std::vector<std::vector<double>> deviceVals;  // the scales s >= 1 from asp=gpu's "noise" pass (DESIGN §6.2)
        const bool onDevice = deviceNoise(deviceVals, samples, rb, re);
        if (probe_) probe_->noiseSamples.assign(static_cast<std::size_t>(ns), {});
        for (int s = 1; s < ns && onDevice; ++s) {
            if (re[s] == 0) continue;
            vals = std::move(deviceVals[s]);
            measure(s);
            rb[s] = re[s] = 0;
        }
#endif
        std::vector<Rows> wanted(static_cast<std::size_t>(ns));
        for (int s = 0; s < ns; ++s) {
            if (re[s] == 0) continue;
            if (s > 0) {
                wanted[s] = {rb[s], re[s] - rb[s]};
                continue;
            }
            vals.clear();
            vals.reserve(samples[s]);
            for (int j = rb[s]; j < re[s]; ++j) sampleRow(s, j, residual_ + static_cast<std::size_t>(j) * nx_);
            measure(s);
        }
        convolveInitScales(residualRows(), wanted, [&](int s, const cd* spec) {
            vals.clear();
            vals.reserve(samples[s]);
            astroviper::fft::irfft_rows_in_order(spec, nx_, re[s] - rb[s], imageFactor(), nthreads(),
                                                 [&](int r, const double* row) { sampleRow(s, rb[s] + r, row); });
            measure(s);
        });
        limitScaleNoise();
    }

    // The residual-shaped component phase (reference residualComponentPhase).
    int residualComponentPhase() {
#if ASP_DEVICE
        ensureHost();  // it reads the residual's box on the host
#endif
        auto clock = std::chrono::steady_clock::now();
        const Box& box = initScaleMaskBoxes_[0];
        if (box.i1 < box.i0) return deconvolvers::STOP_NONE;
        const int bx = box.i1 - box.i0 + 1, by = box.j1 - box.j0 + 1;
        const int lx = good_fft_size(2 * bx - 1), ly = good_fft_size(2 * by - 1);
        const std::size_t nb = static_cast<std::size_t>(bx) * by;
        const int rowThreads = threads_for(nthreads(), double(nb), kElemGrain);
        // The arrays of this phase are the largest of a model update whose mask is wide, so what the searches keep
        // is given back first.
        work_.release();
        psfPadded_.reset();
        psfSpectra_.release();
        Spectrum psfFT;  // of the PSF on the grid of the box
#if ASP_DEVICE
        const bool onDevice = deviceBoxPhase(bx, by, lx, ly);  // the device then has it alone
        if (!onDevice)
#endif
            psfFT = psfSpectra_.on_grid(lx, ly, nthreads());
        Buf<double> R(nb), acc(nb), CP(nb), J1(nb);  // residual, components, C (*) psf, d(residual)/dfrac
        auto rowOf = [&](Buf<double>& a, int j) { return a.data() + static_cast<std::size_t>(j) * bx; };
        auto bitsOf = [&](int j) { return scaleMaskRow(box.j0 + j) + box.i0; };
        auto eachRow = [&](auto f) {
            parallel_for(rowThreads, static_cast<std::size_t>(by), [&](std::size_t b, std::size_t e) {
                for (std::size_t j = b; j < e; ++j) f(static_cast<int>(j));
            });
        };
        eachRow([&](int j) {
            std::fill_n(rowOf(acc, j), bx, 0.0);
            for (int i = 0; i < bx; ++i) rowOf(R, j)[i] = dirtyAt(box.i0 + i, box.j0 + j);
        });
        double floor = (!noiseScale_.empty() && std::isfinite(noiseScale_[0]))
                           ? options_.asp_residual_component_noise_floor * noiseScale_[0] : 0.0;
        if (options_.asp_residual_component_floor_at_threshold) floor = std::max(floor, threshold_);
        const double flo = options_.asp_residual_component_min_fraction;
        const double fhi = options_.asp_residual_component_max_fraction;
        const double elo = options_.asp_residual_component_min_epsilon_fraction;
        const double ehi = options_.asp_residual_component_max_epsilon_fraction;
        const double llo = std::log(elo), lhi = std::log(ehi);
        double frac = std::min(std::max(0.7, flo), fhi);
        double logEps = std::min(std::max(std::log(1.0), llo), lhi);
        int status = deconvolvers::STOP_NONE;
        // The point (frac, log eps_frac) whose misfit is memoF and whose C (*) psf CP holds. The reference
        // evaluates the misfit again at the point of a trial it has just accepted (to get the Jacobian there) and
        // the convolution once more for the final component: the same inputs, so the same bits.
        bool memoValid = false;
        double memoFr = 0.0, memoLe = 0.0, memoF = 0.0;
        auto samePoint = [&](double fr, double le) {
            return memoValid && std::memcmp(&fr, &memoFr, sizeof fr) == 0 && std::memcmp(&le, &memoLe, sizeof le) == 0;
        };
        while (iteration_ < maxNiter_) {
            memoValid = false;  // R changes with every component
            double A = 0.0, peak = 0.0, sumSquares = 0.0;
            std::size_t kPeak = 0;
            for (int j = 0; j < by; ++j) {
                const double* Rrow = rowOf(R, j);
                const ScaleBits* bits = bitsOf(j);
                for (int i = 0; i < bx; ++i) {
                    if (weight(bits[i], 0) == 0.0) continue;
                    sumSquares += Rrow[i] * Rrow[i];
                    const double v = options_.asp_residual_component_positive_only ? Rrow[i] : std::fabs(Rrow[i]);
                    if (v > A) { A = v; peak = Rrow[i]; kPeak = static_cast<std::size_t>(j) * bx + i; }
                }
            }
            if (A <= options_.asp_residual_component_switch_factor * threshold_) break;
            if (stopTest_.check_divergence(A, sumSquares, divergence_) != deconvolvers::STOP_NONE) {
                status = deconvolvers::STOP_DIVERGED;
                break;
            }
            const double s = peak > 0 ? 1.0 : -1.0;
            // Row j of the component C of (frac, eps_frac), or of its derivative by the level T or by the width eps.
            enum Part { VALUE, BY_LEVEL, BY_WIDTH };
            auto component = [&](double fr, double epsf, Part part, int j, double* out) {
                const double level = std::max(fr * A, floor), eps = epsf * A;
                const double* Rrow = rowOf(R, j);
                const ScaleBits* bits = bitsOf(j);
                for (int i = 0; i < bx; ++i) {
                    const double sR = s * Rrow[i];
                    if (weight(bits[i], 0) == 0.0 || sR < level) {
                        out[i] = 0.0;
                        continue;
                    }
                    const double u = (sR - level) / eps;
                    const double th = std::tanh(u);
                    const double sech2 = 1.0 - th * th;
                    out[i] = part == VALUE ? Rrow[i] * th : part == BY_LEVEL ? -Rrow[i] * sech2 / eps : -Rrow[i] * sech2 * u / eps;
                }
            };
            // The rows of (component (*) psf) on the box, for make(j, row) and sum(j, row) of inverseRows().
            auto convolve = [&](double fr, double epsf, Part part, auto... use) {
                auto load = [&](int j, double* row) { component(fr, epsf, part, j, row); };
#if ASP_DEVICE
                if (onDevice) {
                    deviceBoxConvolve(bx, by, lx, ly, load, use...);
                    return;
                }
#endif
                work_.resize(static_cast<std::size_t>(lx / 2 + 1) * by);
                astroviper::fft::rfft_rows(lx, by, work_.data(), nthreads(), [&](int j, double* row) {
                    load(j, row);
                    std::fill(row + bx, row + lx, 0.0);
                });
                convolveColumns(psfFT->data(), lx, ly, 0, by, by);
                inverseRows(lx, ly, by, use...);
            };
            auto storeCP = [&](int j, const double* conv) { std::copy_n(conv, bx, rowOf(CP, j)); };
            // misfit f = sum_mask r^2, r = R - C (*) psf on the mask, at (fr, le); with
            // jacobian also the normal equations of r and its derivatives
            // J1 = dr/dfrac and J2 = dr/dlog eps_frac.
            double a11 = 0, a12 = 0, a22 = 0, g1 = 0, g2 = 0;
            auto misfit = [&](double fr, double le, bool jacobian) {
                const double epsf = std::exp(le);
                if (!samePoint(fr, le)) {
                    double f = 0.0;
                    convolve(fr, epsf, VALUE, storeCP, [&](int j, const double* conv) {
                        const double* Rrow = rowOf(R, j);
                        const ScaleBits* bits = bitsOf(j);
                        for (int i = 0; i < bx; ++i) {
                            const double r = weight(bits[i], 0) * (Rrow[i] - conv[i]);
                            f += r * r;
                        }
                    });
                    memoValid = true;
                    memoFr = fr;
                    memoLe = le;
                    memoF = f;
                }
                if (jacobian) {
                    const double c1 = floor > fr * A ? 0.0 : -A, c2 = -epsf * A;
                    convolve(fr, epsf, BY_LEVEL, [&](int j, const double* conv) {
                        const ScaleBits* bits = bitsOf(j);
                        for (int i = 0; i < bx; ++i) rowOf(J1, j)[i] = weight(bits[i], 0) * c1 * conv[i];
                    });
                    a11 = a12 = a22 = g1 = g2 = 0;
                    convolve(fr, epsf, BY_WIDTH, [](int, const double*) {}, [&](int j, const double* conv) {
                        const double *Rrow = rowOf(R, j), *Crow = rowOf(CP, j), *j1 = rowOf(J1, j);
                        const ScaleBits* bits = bitsOf(j);
                        for (int i = 0; i < bx; ++i) {
                            const double w = weight(bits[i], 0);
                            const double r = w * (Rrow[i] - Crow[i]), j2 = w * c2 * conv[i];
                            a11 += j1[i] * j1[i]; a12 += j1[i] * j2; a22 += j2 * j2;
                            g1 += j1[i] * r; g2 += j2 * r;
                        }
                    });
                }
                ++timing_.n_residual_fit_evaluations;
                return memoF;
            };
            double f = misfit(frac, logEps, true);
            double lambda = 1e-3;
            const int fitIterations = options_.asp_residual_component_fit_iterations;
            for (int it = 0; it < fitIterations; ++it) {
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
            const double epsFrac = std::exp(logEps);
            if (options_.record_components) {
                const double rec[6] = {peak, frac, epsFrac, 0.0, 0.0, f};
                timing_.residual_fits.insert(timing_.residual_fits.end(), rec, rec + 6);
            }
            if (!samePoint(frac, logEps)) convolve(frac, epsFrac, VALUE, storeCP);
            double fNone = 0.0, fComp = 0.0;
            for (int j = 0; j < by; ++j) {
                const double *Rrow = rowOf(R, j), *Crow = rowOf(CP, j);
                const ScaleBits* bits = bitsOf(j);
                for (int i = 0; i < bx; ++i) {
                    if (weight(bits[i], 0) == 0.0) continue;
                    fNone += Rrow[i] * Rrow[i];
                    const double d = Rrow[i] - gain_ * Crow[i];
                    fComp += d * d;
                }
            }
            if (!(fComp < fNone * (1.0 - 1e-6))) break;
            // The component goes into acc and out of R; its rows are made again, before R changes there.
            double flux = 0.0, sumSquaresAfter = 0.0;
            const int block = std::max(1, static_cast<int>(kElemGrain) / bx);
            auto rowsOf = [&](int b, auto f) {
                for (int j = b * block; j < std::min(by, (b + 1) * block); ++j) f(j, static_cast<std::size_t>(j - b * block) * bx);
            };
            astroviper::pool::make_then_use(
                rowThreads, (by + block - 1) / block,
                [&] { return Buf<double>(static_cast<std::size_t>(block) * bx); },
                [&](int b, Buf<double>& C) {
                    rowsOf(b, [&](int j, std::size_t at) {
                        double *Crow = C.data() + at, *arow = rowOf(acc, j), *Rrow = rowOf(R, j);
                        const double* CProw = rowOf(CP, j);
                        component(frac, epsFrac, VALUE, j, Crow);
                        for (int i = 0; i < bx; ++i) {
                            arow[i] += gain_ * Crow[i];
                            Rrow[i] -= gain_ * CProw[i];
                        }
                    });
                },
                [&](int b, Buf<double>& C) {
                    rowsOf(b, [&](int j, std::size_t at) {
                        const double *Crow = C.data() + at, *Rrow = rowOf(R, j);
                        const ScaleBits* bits = bitsOf(j);
                        for (int i = 0; i < bx; ++i) {
                            flux += gain_ * Crow[i];
                            sumSquaresAfter += weight(bits[i], 0) * Rrow[i] * Rrow[i];
                        }
                    });
                });
            recordComponent(peak, nMasked_ > 0 ? std::sqrt(sumSquaresAfter / nMasked_) : 0.0,
                            box.i0 + static_cast<int>(kPeak % bx), box.j0 + static_cast<int>(kPeak / bx), -1.0,
                            flux);
            ++iteration_;
            ++timing_.n_residual_components;
        }
        R.release();
        CP.release();
        J1.release();
        psfFT.reset();
        psfSpectra_.release();
        astroviper::give_back_free_memory(static_cast<std::size_t>(nx_) * ny_ * sizeof(cd));  // of a small box
        if (std::any_of(acc.data(), acc.data() + nb, [](double v) { return v != 0.0; })) {
            beforeWrite();
#if ASP_DEVICE
            ensureHostModel();
            hostWrites(false, true);  // modelAdd below; the residual is written by the device or the host's pass (R1)
#endif
            eachRow([&](int j) {
                for (int i = 0; i < bx; ++i) modelAdd(box.i0 + i, box.j0 + j, rowOf(acc, j)[i]);
            });
#if ASP_DEVICE
            if (!devicePaddedConvolve(box, bx, by, acc.data())) {  // asp=gpu's "padded_convolve" pass, else the host's
                hostWrites(true, false);
#else
            {
#endif
                const std::size_t hx = padNx_ / 2 + 1;
                work_.resize(hx * ny_);
                astroviper::fft::rfft_rows(padNx_, by, work_.data() + box.j0 * hx, nthreads(), [&](int j, double* row) {
                    std::fill_n(row, padNx_, 0.0);
                    std::copy_n(rowOf(acc, j), bx, row + box.i0);
                });
                acc.release();
                convolveColumns(psfOnPaddedGrid(), padNx_, padNy_, box.j0, by, ny_);
                inverseRows(padNx_, padNy_, ny_, [&](int j, const double* row) {
                    for (int i = 0; i < nx_; ++i) dirtySet(i, j, dirtyAt(i, j) - row[i]);
                });
            }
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
            initScaleXfrX_[s] = rfft1d_half(wrapped_profile(nx_, size), 1);
            initScaleXfrY_[s] = fft1d_forward(wrapped_profile(ny_, size), 1);
            const double norm = 1.0 / (kSqrtTwoPi * size);
            for (cd& v : initScaleXfrY_[s]) v *= norm;
        }
    }

    // Share of the flux of the Gaussian at (ci, cj) on the mask (reference
    // maskCoverage). The same bits as the reference's serial loops: the
    // reference makes each row sum of the mask box serially, row = +0 then
    // row += mask(i, j) * rx[i] for i = blc0_..trc0_ in order, and adds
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
                const std::size_t begin = (static_cast<std::size_t>(blc1_) + r) * nx_;
                double row = 0.0;
                for (int i = blc0_; i <= trc0_; ++i) row += mask_.at(begin + i) * rx[static_cast<std::size_t>(i)];
                rowSum[r] = row;
            }
        });
        double onMask = 0.0;
        for (int j = blc1_; j <= trc1_; ++j)
            onMask += ry[static_cast<std::size_t>(j)] * rowSum[static_cast<std::size_t>(j - blc1_)];
        return onMask / (std::accumulate(rx.begin(), rx.end(), 0.0) *
                         std::accumulate(ry.begin(), ry.end(), 0.0));
    }

    // setInitScaleMasks (reference: a scale s > 0 keeps the mask pixels where
    // (mask (*) scale) / (the sum of the scale) is above asp_min_mask_coverage
    // and the mask is above the search threshold). The scale masks are read
    // only inside the bounding box [blc, trc] of the mask (the search boxes,
    // the peak and the residual-shaped components all lie in it), so their
    // convolutions are made on its rows only; elsewhere they are 0, as the
    // reference's are: outside the rows of the box the mask is at most 1e-6
    // (or not a number), so it is not above the search threshold.
    void setInitScaleMasks() {
        const std::size_t n_all = static_cast<std::size_t>(nx_) * ny_;
        double maxMask = -1e30;
        for (std::size_t k = 0; k < n_all; ++k) maxMask = std::max(maxMask, mask_.at(k));
        noClean_ = (maxMask < kMaskThreshold);
        if (noClean_) return;

        // Scale 0 (the delta): the mask itself, and the bounding box.
        scaleMasks_.resize(n_all);
        int xbeg = nx_ - 1, ybeg = ny_ - 1, xend = 0, yend = 0;
        bool any = false;
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) {
                const std::size_t k = static_cast<std::size_t>(j) * nx_ + i;
                const double v = mask_.at(k);
                scaleMasks_[k] = v > kMaskThreshold;
                if (v > 0.000001) {
                    any = true;
                    xbeg = std::min(xbeg, i); ybeg = std::min(ybeg, j);
                    xend = std::max(xend, i); yend = std::max(yend, j);
                }
            }
        blc0_ = 0; blc1_ = 0; trc0_ = nx_ - 1; trc1_ = ny_ - 1;
        if (any) { blc0_ = xbeg; blc1_ = ybeg; trc0_ = xend; trc1_ = yend; }

        // The border of a scale, whose mask is zero there, as the reference's compiled code computes it, also for a
        // scale beyond the range of int (then INT_MIN on x86: no border is zeroed).
        auto borderOf = [&](int s) { return compiled_int(initScaleSizes_[s] * 1.5); };
        initScaleMaskBoxes_.assign(nInitScales_, Box{});
#if ASP_DEVICE
        // asp=gpu's "masks" pass (DESIGN §6.2) makes the masks of the scales s >= 1, their borders and their boxes on
        // the device, from the mask and scale 0; their bits stay unset on the host until its search of the scales
        // needs them.
        const bool deviceMasks = deviceMasksPlaced();
        if (deviceMasks) deviceScaleMasks(borderOf);
        const int hostScales = deviceMasks ? 1 : nInitScales_;
#else
        const int hostScales = nInitScales_;
#endif
        std::vector<Rows> wanted(static_cast<std::size_t>(hostScales), Rows{blc1_, trc1_ - blc1_ + 1});
        wanted[0] = {};
        auto maskRow = [&](int j, double* row) {
            for (int i = 0; i < nx_; ++i) row[i] = mask_.at(static_cast<std::size_t>(j) * nx_ + i);
        };
        convolveInitScales(maskRow, wanted, [&](int s, const cd* spec) {
            const double scaleSum = initScaleXfrX_[s][0].real() * initScaleXfrY_[s][0].real();
            const double least = options_.asp_min_mask_coverage;
            const int rows = wanted[s].count;
            astroviper::fft::irfft_rows(spec, nx_, rows, imageFactor(), nthreads(), [&](int r, const double* row) {
                ScaleBits* bits = scaleMasks_.data() + static_cast<std::size_t>(blc1_ + r) * nx_;
                for (int i = 0; i < nx_; ++i)
                    if (row[i] / scaleSum > least && (bits[i] & 1)) bits[i] |= static_cast<ScaleBits>(1 << s);
            });
        });
        for (int s = 0; s < hostScales; ++s) {
            const int border = borderOf(s);
            auto zeroBox = [&](int b0, int b1, int t0, int t1) {
                verify_box(b0, b1, t0, t1, nx_, ny_);
                for (int j = b1; j <= t1; ++j)
                    for (int i = b0; i <= t0; ++i)
                        scaleMasks_[static_cast<std::size_t>(j) * nx_ + i] &= static_cast<ScaleBits>(~(1 << s));
            };
            if (border > 0) {
                zeroBox(0, 0, nx_ - 1, border);
                zeroBox(0, ny_ - border - 1, nx_ - 1, ny_ - 1);
                zeroBox(0, border, border, ny_ - border - 1);
                zeroBox(nx_ - border - 1, border, nx_ - 1, ny_ - border - 1);
            }
            Box box{nx_, ny_, -1, -1};
            for (int j = blc1_; j <= trc1_; ++j)
                for (int i = blc0_; i <= trc0_; ++i)
                    if (weight(scaleMaskRow(j)[i], s) != 0.0) {
                        box.i0 = std::min(box.i0, i); box.j0 = std::min(box.j0, j);
                        box.i1 = std::max(box.i1, i); box.j1 = std::max(box.j1, j);
                    }
            initScaleMaskBoxes_[s] = box;
        }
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
        if (!cachedScale0(maxima[0], posMaxI[0], posMaxJ[0]))  // lane U1: this iteration's box pass
            find_max_abs_mask_box(residual_, scaleMasks_.data(), nx_, ny_, initScaleMaskBoxes_[0], maxima[0],
                                  posMaxI[0], posMaxJ[0], nthreads(), rowExtrema_);
        if (nInitScales_ <= 1) return;
#if ASP_DEVICE
        ensureHostScaleMasks();  // the host's search of the scales reads their masks
#endif
        std::vector<Rows> wanted(static_cast<std::size_t>(nInitScales_));  // none for a scale with an empty mask
        for (int s = 1; s < nInitScales_; ++s) {
            const Box& b = initScaleMaskBoxes_[s];
            if (b.i1 >= b.i0) wanted[s] = {b.j0, b.j1 - b.j0 + 1};
        }
        convolveInitScales(residualRows(), wanted, [&](int s, const cd* spec) {
            const Box& b = initScaleMaskBoxes_[s];
            const int rows = wanted[s].count;
            rowExtrema_.resize(static_cast<std::size_t>(rows));
            double start = 0.0;
            astroviper::fft::irfft_rows(spec, nx_, rows, imageFactor(), nthreads(), [&](int r, const double* row) {
                const ScaleBits* bits = scaleMaskRow(b.j0 + r);
                rowExtrema_[static_cast<std::size_t>(r)] = row_extrema(row, bits, s, b.i0, b.i1);
                if (r == 0 && whole_image(b, nx_, ny_)) start = row[0] * weight(bits[0], s);
            });
            merge_extrema(rowExtrema_.data(), b.j0, rows, start, maxima[s], posMaxI[s], posMaxJ[s]);
        });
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
        const std::vector<double> smoothed = maxima;  // of the residual (*) each scale
        for (int s = 1; s < nInitScales_ && normMethod_ == 2; ++s) maxima[s] /= std::sqrt(kTwoPi * initScaleSizes_[s]);
        for (int s = 0; s < nInitScales_; ++s) {
            if (std::abs(maxima[s]) > std::abs(strengthOptimum)) {
                optimumScale = s;
                strengthOptimum = maxima[s];
                posI = posMaxI[s];
                posJ = posMaxJ[s];
            }
        }
        peakI_ = posMaxI[0];
        peakJ_ = posMaxJ[0];
        lastSearchAllScales_ = nInitScales_ > 1;
        takenForSignificance_ = false;
        if (options_.asp_scale_significance && nInitScales_ > 1 && !noiseScale_.empty()) {
            maxSignificance_ = 0.0;
            int sigScale = -1;
            for (int s = 1; s < nInitScales_; ++s) {
                // A scale without a measured noise has no significance. One that the PSF
                // hardly sees has no component.
                if (!measuredNoise(noiseScale_[s]) || !(scaleResponse_[s] > 0.0)) continue;
                const double sig = std::abs(smoothed[s]) / noiseScale_[s];
                if (sig > maxSignificance_) { maxSignificance_ = sig; sigScale = s; }
            }
            if (std::abs(maxima[0]) < threshold_ && sigScale > 0 && significanceReached()) {
                takenForSignificance_ = true;
                optimumScale = sigScale;
                strengthOptimum = maxima[sigScale];
                posI = posMaxI[sigScale];
                posJ = posMaxJ[sigScale];
            }
        }
        smoothedOptimum_ = smoothed[optimumScale];
        if (optimumScale > 0) {
            const double normalization = std::sqrt(
                kTwoPi / (std::pow(1.0 / psfWidth_, 2) + std::pow(1.0 / initScaleSizes_[optimumScale], 2)));
            if (normMethod_ == 2) strengthOptimum *= std::sqrt(kTwoPi * initScaleSizes_[optimumScale]);
            strengthOptimum /= normalization;
        }
    }

    // The objective of the fit of an Aspen at (ci, cj) to the residual times inv_rescale.
    FastObjective<T> objective(int ci, int cj, double inv_rescale) {
        FastObjective<T> obj{residual_, padNx_, padNy_, nx_, ny_, ci, cj, inv_rescale, fftThreads_, work_,
                             [this](int lx, int ly, bool padded) {
                                 if (!padded) return psfSpectra_.on_grid(lx, ly, nthreads());
                                 psfOnPaddedGrid();
                                 return psfPadded_;
                             }};
#if ASP_DEVICE
        if (dev_) {  // asp=gpu's "objective" pass: the evaluations' transforms on the device
            obj.deviceTakes = [this](int lx, int ly, bool padded, int nr, int nc) {
                return deviceObjectiveTakes(lx, ly, padded, nr, nc);
            };
            obj.deviceRows = [this](const aspdev::ObjectiveGrid& g, const aspdev::UseRowPairs& use) {
                deviceObjective(g, use);
            };
        }
#endif
        return obj;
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
#if ASP_DEVICE
        ensureHost();  // the fit's objective (and dirtyAt below) read the residual on the host
#endif
        FastObjective<T> obj = objective(posI, posJ, 1.0 / rescale);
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
        const double tested = initScaleSizes_[optimumScale];
        // The amplitude that fits with a given scale is where the gradient,
        // linear in the amplitude, vanishes.
        const auto amplitudeOf = [&](double sigma) {
            std::vector<double> gradAt0(2), gradAt1(2);
            obj({0.0, sigma}, gradAt0);
            obj({1.0, sigma}, gradAt1);
            return gradAt0[0] / (gradAt0[0] - gradAt1[0]) * rescale;
        };
        // The fit can widen a Gaussian past the scale the search tested: then it
        // is cut back. (Reference, verbatim. obj is this file's objective: a
        // pure function of its argument and of the residual, which nothing
        // changes between the fit and here; it keeps no memo of earlier
        // evaluations, and what it keeps of the last one (the PSF's spectrum)
        // is that of the grid. Like the reference, the two evaluations are not
        // counted in n_fit_evaluations, and their time goes to t_fit.)
        const double least = options_.asp_min_mask_coverage;
        if (maskCoverage(posI, posJ, scale) < least) {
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
            amp = amplitudeOf(scale);
            timing_.t_fit += lap(clock);
        }
        if (scale < 0.4) {  // a point: avoid divergence from huge amp
            scale = 0.0;
            amp = dirtyAt(posI, posJ);
        }
        // The fit minimizes the squares of the residual image. They give the baselines with
        // much weight a still larger part than the chi squared of the visibilities does. So
        // its component can raise the chi squared, or have an amplitude of nearly 0 at a
        // place where the smoothed residual is significant: then the search finds the same
        // place, or two in turn, again and again. A component must gain more than a tenth of
        // what the scale of the search does with the amplitude that lowers the chi squared
        // most. Else this scale is taken, or the strongest pixel where the PSF hardly sees
        // the scale.
        if (!scaleResponse_.empty() && measuredNoise(noiseScale_[0])) {
            const double known = scaleResponse_[optimumScale], response = responseOfWidth(scale);
            const double peak = dirtyAt(peakI_, peakJ_);
            const double least_gain = 0.1 * (known > 0.0 ? chiSquaredGain(smoothedOptimum_ / known, smoothedOptimum_, known)
                                                         : chiSquaredGain(peak, peak, 1.0));
            if (!(response > 0.0 && chiSquaredGain(amp, smoothedAt(posI, posJ, scale), response) > least_gain)) {
                if (known > 0.0) {
                    scale = tested;
                    amp = smoothedOptimum_ / known;
                } else {
                    scale = 0.0;
                    amp = peak;
                    posOptI_ = peakI_;
                    posOptJ_ = peakJ_;
                }
            }
            timing_.t_fit += lap(clock);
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
        // additions in the same order, but held in registers (as double members they may alias the residual's items
        // for T = double, and the mask's bytes for either T, so each addition would go through memory: measured 3x
        // slower, NOTES_u1 "Aliasing check").
        double minVal = 0.0;
        double maxVal = 0.0;
        double sumSquares = 0.0;
        double bboxSumSquares = 0.0;
        const Box& box = initScaleMaskBoxes_[0];
        for (int j = blc1_; j <= trc1_; ++j) {
            const bool inRows = (j >= box.j0 && j <= box.j1);
            const T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
            const ScaleBits* bits = scaleMaskRow(j);
            for (int i = blc0_; i <= trc0_; ++i) {
                const double d = static_cast<double>(drow[i]);
                bboxSumSquares += d * d;
                if (inRows && i >= box.i0 && i <= box.i1) {
                    const double v = d * weight(bits[i], 0);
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
        const BoxPass p = box_pass(residual_, scaleMasks_.data(), nx_, ny_, box, nthreads(), rowExtrema_, boxRowSums_);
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
                for (int i = box.i0; i <= box.i1; ++i) nMasked_ += scaleMaskRow(j)[i] & 1;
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
                hostWrites(true, true);
#else
            if (usedScale == 0.0) {
#endif
                beforeWrite();
                modelAdd(posOptI_, posOptJ_, scaleFactor);
                const int di = nx_ / 2 - posOptI_, dj = ny_ / 2 - posOptJ_;
                const int i0 = std::max(0, -di), i1 = std::min(nx_, nx_ - di);
                const int j0 = std::max(0, -dj), j1 = std::min(ny_, ny_ - dj);
                if (j1 > j0) {
                    parallel_for(threads_for(nthreads(), double(j1 - j0) * std::max(0, i1 - i0), kElemGrain),
                                 static_cast<std::size_t>(j1 - j0), [&](std::size_t b, std::size_t e) {
                                     for (std::size_t r = b; r < e; ++r) {
                                         const int j = j0 + static_cast<int>(r);
                                         const T* prow = psf_ + static_cast<std::size_t>(j + dj) * nx_;
                                         T* drow = residual_ + static_cast<std::size_t>(j) * nx_;
                                         for (int i = i0; i < i1; ++i)
                                             drow[i] = static_cast<T>(static_cast<double>(drow[i]) -
                                                                      scaleFactor * static_cast<double>(scalar_load(prow, i + di)));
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
                const std::vector<cd> X = rfft1d_half(gx, 1);
                const std::vector<cd> Y = fft1d_forward(gy, 1);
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
    // residual updated on the image), each row applied as it is made.
    void scaleUpdate(const std::vector<cd>& X, const std::vector<cd>& Y, const std::vector<double>& rx,
                     const std::vector<double>& ry, double norm, double scaleFactor) {
#if ASP_DEVICE
        if (deviceScaleUpdate(X, Y, rx, ry, norm, scaleFactor)) return;  // asp=gpu's "scale_update" pass (DESIGN §6.2)
        ensureHost();
        ensureHostModel();
#endif
        beforeWrite();
#if ASP_DEVICE
        hostWrites(true, true);
#endif
        const int hx = padNx_ / 2 + 1;
        const cd* psfFT = psfOnPaddedGrid();
        work_.resize(static_cast<std::size_t>(hx) * ny_);
        lanes::column_pass(hx, padNy_, 1, nthreads(), [&](int k0, int count, lanes::Lanes* column, const auto& plan) {
            const lanes::Lanes x = lanes::load(X.data() + k0, count);
            const cd* psfColumn = psfFT + k0;
            for (int ky = 0; ky < padNy_; ++ky, psfColumn += hx)
                column[ky] = lanes::broadcast(norm * Y[ky]) * x * lanes::load(psfColumn, count);
            plan.exec(column, 1.0, false);
            lanes::store_column(column, ny_, count, work_.data() + k0, hx);
        });
        inverseRows(padNx_, padNy_, ny_, [&](int j, const double* row) {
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
// The model update of a plane, which can be run again from its inputs.
//
// Lane U1 (the fast module; the dev module's cleaners never take the box
// pass): an eligible plane runs with the box pass (Cleaner::certify): no
// iteration history and no stop after a Hogbom run (both read the sums of
// squares otherwise), Hogbom runs possible (asp_fused_threshold >= 0), a model
// that is not the residual, a budget, a search region, at most 2^33 pixels
// (aspdev::Sum's bound is proved for n u <= 2^-20; nx ny bounds the box's n)
// and the calling thread in the default floating-point state
// (default_fp_state: the radius's proof, and no unmasked exception). When a
// divergence decision is still open on the serial sum (the lowest sum so far
// is known only within a radius: checkDivergence), its residual and model are
// restored from the snapshot and a cleaner without the box pass runs it again:
// its bits are the reference's. The snapshot (2 b N bytes, Cleaner::beforeWrite)
// is taken only when a decision can read a sum (max_iter_divergence >= 0, or a
// test's replay_at).
//
// asp=gpu (DESIGN §5, P6): the plane may hold a slot of the thread's table
// during its Hogbom runs. It keeps its residual and model as they are at its
// first write; on Uncertain, NonFinite or DeviceFailure they are restored and
// a cleaner without a device runs the plane again, here, so its bits are the
// fast's. The device takes no plane whose model is its residual (the host's
// modelAdd would write the residual's stale host copy), and no call that reads
// a sum of squares at every iteration (the history) or at the end of each
// Hogbom run (the stop after a Hogbom run), or that has no Hogbom runs (a
// negative fused threshold). A plane with no budget, or whose mask has no
// value of 0.99 or more (noClean_), never writes: it takes no slot, not even
// at a device pass of its setup.
//
// `shared`: the spectra of `psf` that other planes use too, or nullptr for a
// plane that makes its own.
// ---------------------------------------------------------------------------
template <typename T>
AspResult clean_plane(T* residual, T* model, const T* psf, const CleanMask<T>& mask, PsfSpectra<T>* shared, int nx,
                      int ny, double gain, double threshold_per_cycle, int max_iter_per_cycle_updated,
                      double asp_fused_threshold, double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                      int asp_scale_normalization_method, bool asp_stop_after_hogbom_run, bool verbose,
                      const deconvolvers::DivergenceControl<double>& divergence, const FftThreads& fft_threads,
                      const AspOptions& options) {
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    astroviper::give_back_free_memory(n * sizeof(cd));  // of the steps before, for the arrays of the plane
    const NonFiniteOutside<T> outside(residual, mask, n);
    const PlaneInputs<T> inputs(psf, mask, residual, model, n);
    if (inputs.psf() != psf) shared = nullptr;
    PsfSpectra<T> own(inputs.psf(), nx, ny);
    bool region = !inputs.mask().given();
    for (std::size_t k = 0; !region && k < n; ++k) region = inputs.mask().at(k) >= kMaskThreshold;
    const bool eligible = model != residual && !asp_stop_after_hogbom_run && !options.record_iteration_history &&
                          !(asp_fused_threshold < 0) && max_iter_per_cycle_updated > 0 && region;
    std::optional<Cleaner<T>> cleaner;
    auto new_cleaner = [&]() -> Cleaner<T>& {
        return cleaner.emplace(residual, model, inputs.psf(), inputs.mask(), nx, ny, shared != nullptr ? *shared : own,
                               gain, threshold_per_cycle, max_iter_per_cycle_updated, asp_fused_threshold,
                               asp_psf_width, asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                               asp_stop_after_hogbom_run, verbose, divergence, fft_threads, options);
    };
#if ASP_DEVICE
    aspdev::PlaneDevice<T> device(aspdev::thread_table(), residual, model, nx, ny, eligible);
    try {
        new_cleaner().attach(&device);
        return cleaner->run();
    } catch (const aspdev::Replay& why) {
        cleaner.reset();  // its arrays go before the plane runs again
        device.replay(why);
    }
#else
    CertifiedCall* const call = certified_call();
    auto count = [&](std::atomic<std::int64_t> CertifiedStats::* counter) {
        if (call) (call->stats.*counter).fetch_add(1, std::memory_order_relaxed);
    };
    count(&CertifiedStats::planes);
    Snapshot<T> snapshot(residual, model, n, call ? &call->stats.live_snapshot_bytes : nullptr,
                         call ? &call->stats.peak_snapshot_bytes : nullptr);
    try {
        new_cleaner();
        const bool open = divergence.max_iter_divergence >= 0 || (call && call->force.replay_at > 0);
        if (eligible && static_cast<double>(n) <= 0x1p33 && default_fp_state())
            cleaner->certify(call, open ? &snapshot : nullptr);
        const AspResult result = cleaner->run();
        if (cleaner->certified()) count(&CertifiedStats::certified_planes);
        return result;
    } catch (const aspdev::Uncertain&) {
        if (!snapshot.taken()) throw;  // not reached: without a snapshot no decision is left open
        count(&CertifiedStats::certified_planes);
        count(&CertifiedStats::replays);
        cleaner.reset();  // its arrays go before the plane runs again
        snapshot.restore();
    }
#endif
    return new_cleaner().run();
}

// Whether one of the n items of `a` is not finite or of magnitude 2^64 or
// more, that is, has a biased exponent e of at least bias + 64: exactly then
// does e + (2^bits - bias - 64), added in the exponent field, carry into the
// top bit of the word. An and, an add and an or per item, which vectorise;
// `threads` share the items.
template <typename T>
bool any_wild(const T* a, std::size_t n, std::size_t threads) {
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
            std::memcpy(&bits, reinterpret_cast<const unsigned char*>(a) + k * sizeof(T), sizeof(T));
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
bool residual_needs_reference(const T* residual, const CleanMask<T>& mask, std::size_t n, std::size_t threads) {
    if (!any_wild(residual, n, threads)) return false;
    for (std::size_t k = 0; k < n; ++k) {
        const double r = static_cast<double>(scalar_load(residual, k));
        if (std::isfinite(r) ? !(std::fabs(r) < 0x1p64) : mask.at(k) > kMaskThreshold)
            return true;
    }
    return false;
}

}  // namespace

template <typename T>
bool needs_reference(const T* residual, const T* model, const T* psf, const CleanMask<T>& mask, std::size_t n,
                     std::size_t npsf, int threads) {
    const std::size_t nt = static_cast<std::size_t>(std::max(1, threads));
    return any_wild(psf, npsf, nt) || any_wild(model, n, nt) || residual_needs_reference(residual, mask, n, nt);
}

template <typename T>
int planes_needing_reference(const T* residual, const T* model, const T* psf, const CleanMask<T>& mask, int nt, int nf,
                             int np_img, int np_psf, std::size_t plane, int threads, unsigned char* declined) {
    const std::size_t nth = static_cast<std::size_t>(std::max(1, threads));
    const int npsf = std::max(0, nt * nf * np_psf), nplanes = std::max(0, nt * nf * np_img);
    std::vector<unsigned char> psfWild(static_cast<std::size_t>(npsf));
    for (int q = 0; q < npsf; ++q) psfWild[q] = any_wild(psf + static_cast<std::size_t>(q) * plane, plane, nth);
    int count = 0;
    for (int p = 0; p < nplanes; ++p) {
        const int q = p / np_img * np_psf + (np_psf == 1 ? 0 : p % np_img);  // its PSF plane
        const std::size_t off = static_cast<std::size_t>(p) * plane;
        declined[p] = psfWild[q] || any_wild(model + off, plane, nth) ||
                      residual_needs_reference(residual + off, mask.plane(off), plane, nth);
        count += declined[p];
    }
    return count;
}

template <typename T>
AspResult aspclean_plane(T* residual, T* model, const T* psf, const CleanMask<T>& mask, int nx, int ny, double gain,
                         double threshold_per_cycle, int max_iter_per_cycle_updated, double asp_fused_threshold,
                         double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                         int asp_scale_normalization_method, bool asp_stop_after_hogbom_run, bool verbose,
                         const deconvolvers::DivergenceControl<double>& divergence, int fft_threads,
                         const AspOptions& options) {
    check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                   options.asp_min_mask_coverage);
    return clean_plane<T>(residual, model, psf, mask, nullptr, nx, ny, gain, threshold_per_cycle,
                          max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width, asp_largest_scale,
                          asp_stop_point_mode, asp_scale_normalization_method, asp_stop_after_hogbom_run, verbose,
                          divergence, FftThreads{std::max(1, fft_threads), nullptr}, options);
}

template <typename T>
void aspclean_cube(T* residual, T* model, const T* psf, const CleanMask<T>& mask, int nt, int nf, int np_img,
                   int np_psf, int nx, int ny, double gain, const double* threshold_per_cycle,
                   const int* max_iter_per_cycle_updated, const bool* threshold_reached, double asp_fused_threshold,
                   double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                   int asp_scale_normalization_method, bool asp_stop_after_hogbom_run,
                   int processing_function_threads, int n_planes_at_once,
                   const deconvolvers::DivergenceControl<double>& divergence, AspResult* results,
                   const AspOptions& options, const ReferencePlanes& reference) {
    check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                   options.asp_min_mask_coverage);
    const int nplanes = nt * nf * np_img;
    if (nplanes <= 0) return;
    const std::size_t plane = static_cast<std::size_t>(ny) * nx;
    const int nthreads = astroviper::thread_count(std::min(processing_function_threads, n_planes_at_once), nplanes);
    std::atomic<int> active(nthreads);
    const FftThreads fft_threads{std::max(1, processing_function_threads), &active};
    const std::size_t npsf = plane * nt * nf * np_psf, nimg = plane * nplanes;
    aspclean::CubePsfSpectra<T> spectra(
        psf, nt, nf, np_img, np_psf, nx, ny,
        aspclean::overlap(psf, npsf, residual, nimg) || aspclean::overlap(psf, npsf, model, nimg));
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
                results[p] = reference.run(p, fft_threads.get());
                spectra.done(p);
                continue;
            }
            const int tt = p / (nf * np_img);
            const int nn = (p / np_img) % nf;
            const int pp = p % np_img;
            const int pidx = (np_psf == 1) ? 0 : pp;
            const std::size_t img_off = ((static_cast<std::size_t>(tt) * nf + nn) * np_img + pp) * plane;
            const std::size_t psf_off = ((static_cast<std::size_t>(tt) * nf + nn) * np_psf + pidx) * plane;
            AspOptions of_plane = options;
            of_plane.threshold_reached = threshold_reached != nullptr && threshold_reached[p];
            results[p] = clean_plane<T>(residual + img_off, model + img_off, psf + psf_off, mask.plane(img_off),
                                        spectra.of(p), nx, ny, gain, threshold_per_cycle[p],
                                        max_iter_per_cycle_updated[p], asp_fused_threshold, asp_psf_width,
                                        asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                                        asp_stop_after_hogbom_run, false, divergence, fft_threads, of_plane);
            spectra.done(p);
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
    PsfSpectra<T> spectra(psf, nx, ny);
    Cleaner<T> cleaner(residual, model, psf, CleanMask<T>{mask, nullptr}, nx, ny, spectra, 0.1, 0.0, 100, 0.0,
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
    PsfSpectra<T> spectra(psf, nx, ny);
    Cleaner<T> cleaner(residual, model, psf, CleanMask<T>{mask, nullptr}, nx, ny, spectra, 0.1, 0.0, 100, 0.0,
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
    PsfSpectra<T> spectra(psf, nx, ny);
    Cleaner<T> cleaner(residual, model, psf, CleanMask<T>{mask, nullptr}, nx, ny, spectra, 0.1, o.threshold,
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
    PsfSpectra<T> spectra(psf, nx, ny);
    Cleaner<T> cleaner(residual, model, psf, CleanMask<T>{mask, nullptr}, nx, ny, spectra, 0.1, o.threshold,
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
template bool needs_reference<float>(const float*, const float*, const float*, const CleanMask<float>&, std::size_t,
                                     std::size_t, int);
template bool needs_reference<double>(const double*, const double*, const double*, const CleanMask<double>&,
                                      std::size_t, std::size_t, int);
template int planes_needing_reference<float>(const float*, const float*, const float*, const CleanMask<float>&, int,
                                             int, int, int, std::size_t, int, unsigned char*);
template int planes_needing_reference<double>(const double*, const double*, const double*, const CleanMask<double>&,
                                              int, int, int, int, std::size_t, int, unsigned char*);
template AspResult aspclean_plane<float>(float*, float*, const float*, const CleanMask<float>&, int, int, double,
                                         double, int, double, double, int, int, int, bool, bool,
                                         const deconvolvers::DivergenceControl<double>&, int, const AspOptions&);
template AspResult aspclean_plane<double>(double*, double*, const double*, const CleanMask<double>&, int, int, double,
                                          double, int, double, double, int, int, int, bool, bool,
                                          const deconvolvers::DivergenceControl<double>&, int, const AspOptions&);
template void aspclean_cube<float>(float*, float*, const float*, const CleanMask<float>&, int, int, int, int, int, int,
                                   double, const double*, const int*, const bool*, double, double, int, int, int, bool,
                                   int, int, const deconvolvers::DivergenceControl<double>&, AspResult*, const AspOptions&,
                                   const ReferencePlanes&);
template void aspclean_cube<double>(double*, double*, const double*, const CleanMask<double>&, int, int, int, int, int,
                                    int, double, const double*, const int*, const bool*, double, double, int, int, int,
                                    bool, int, int, const deconvolvers::DivergenceControl<double>&, AspResult*, const AspOptions&,
                                    const ReferencePlanes&);

// Lane U1, tests only (_aspclean_fast_ext._pass_check): the box pass on given values, beside the reference's serial
// lines on them (peakResidualMasked's loop over the bounding box, then find_max_abs_mask_box's serial scan), so T5u
// can compare the two bit for bit and check the radius.
template <typename T>
PassCheck pass_check(const T* residual, const bool* mask0, int nx, int ny, const int box[4], const int bbox[4],
                     int threads) {
    Buf<ScaleBits> masks(static_cast<std::size_t>(nx) * ny);
    for (std::size_t k = 0; k < masks.size(); ++k) masks[k] = scalar_load(mask0, k);
    const Box b{box[0], box[1], box[2], box[3]};
    std::vector<RowExtrema> rows;
    std::vector<double> sums;
    const std::size_t nt = static_cast<std::size_t>(std::max(1, threads));
    const BoxPass p = box_pass(residual, masks.data(), nx, ny, b, nt, rows, sums);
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
        const ScaleBits* bits = masks.data() + static_cast<std::size_t>(j) * nx;
        for (int i = bbox[0]; i <= bbox[2]; ++i) {
            const double d = static_cast<double>(drow[i]);
            bboxSumSquares += d * d;
            if (inRows && i >= b.i0 && i <= b.i1) {
                const double v = d * weight(bits[i], 0);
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
    find_max_abs_mask_box(residual, masks.data(), nx, ny, b, out.serial_search, out.serial_search_i,
                          out.serial_search_j, 1, rows);
    return out;
}

template PassCheck pass_check<float>(const float*, const bool*, int, int, const int[4], const int[4], int);
template PassCheck pass_check<double>(const double*, const bool*, int, int, const int[4], const int[4], int);

}  // namespace aspclean_fast
