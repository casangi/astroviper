// Implementation of the Adaptive Scale Pixel (Asp) deconvolver. Ported from
// CASA synthesis/MeasurementEquations/AspMatrixCleaner.cc (the active "gold"
// objective path) and synthesis/ImagerObjects/SDAlgorithmAAspClean.cc.
//
// casacore types are replaced with row-major [ny][nx] arrays (pixel (i, j) at
// j * nx + i, i the fast "x" axis, as a casacore Matrix of shape (nx, ny)) and
// raw pointers into the caller's (Python-owned) buffers; FFTServer is replaced
// by processing_functions/include/fft.hpp (pocketfft) and ALGLIB by
// asp_lbfgs.hpp.
//
// The algorithm is CASA's, but the convolutions are not computed the same way:
//  * CASA convolves on the image grid with circular FFTs, so the PSF response
//    of a component near an edge wraps around to the opposite edge. Here the
//    residual update subtracts the exact linear convolution with the
//    image-sized PSF (on a grid of 1.5 times the image), and the L-BFGS
//    objective convolves the Aspen's box with the PSF exactly on a grid of
//    two box sizes (or on the same padded grid, whichever is smaller).
//  * The Aspen and the scale images are separable, so their spectra are outer
//    products of 1-D transforms, and every image is real, so every 2-D
//    transform is a real one on half spectra. Its rows are used as they come
//    out: no smoothed residual or PSF response is stored as an image, and rows
//    that nothing reads are not computed.
//  * Point components (scale 0, and every Hogbom iteration) need no transform:
//    the residual loses the shifted PSF directly.
//  * The peak searches scan only the box where their mask can be nonzero.
//  * The masks of the scales are one bit each of one byte per pixel, and planes
//    with the same PSF share its spectra.
// None of this changes what is computed beyond rounding.

#include "../include/asp_clean.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fft_passes.hpp"
#include "../include/asp_lbfgs.hpp"
#include "../include/asp_storage.hpp"

namespace aspclean {

namespace {

// Complex product without the NaN recovery of std::complex's operator*
// (the operands here are always finite).
inline cd mul(const cd& a, const cd& b) {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kSqrtTwoPi = 2.5066282746310002;

// Recentre (fftshift) a real image so the corner-origin convolution result is
// moved back to the image centre: out(i,j) = in((i+cx)%nx, (j+cy)%ny).
template <typename V>
void flip_inplace(std::vector<V>& a, int nx, int ny) {
    const int cx = nx / 2, cy = ny / 2;
    std::vector<V> out(a.size());
    for (int j = 0; j < ny; ++j) {
        const int sj = (j + cy) % ny;
        for (int i = 0; i < nx; ++i) {
            const int si = (i + cx) % nx;
            astroviper::scalar_store(out, static_cast<std::size_t>(j) * nx + i, astroviper::scalar_load(a, static_cast<std::size_t>(sj) * nx + si));
        }
    }
    a.swap(out);
}

// out = flip( ifft2( xfrA .* xfrB ) ): the centred circular convolution of the
// two real images whose forward spectra are xfrA, xfrB.
void conv_from_spectra(const std::vector<cd>& xfrA, const std::vector<cd>& xfrB,
                       int nx, int ny, std::vector<double>& out) {
    std::vector<cd> prod(xfrA.size());
    for (std::size_t k = 0; k < prod.size(); ++k) prod[k] = xfrA[k] * xfrB[k];
    out.assign(static_cast<std::size_t>(nx) * ny, 0.0);
    astroviper::fft::irfft2_inverse(std::move(prod), nx, ny, out.data(), 1);
    flip_inplace(out, nx, ny);
}

// findMaxAbsMask (casacore minMaxMasked, then the larger in absolute value,
// signed value returned) of (image * mask of scale s) for an [ny][nx] image
// whose product with the mask is zero outside `box`: the same value and
// position as the scan of the whole image, from the rows of the box alone,
// given one after the other. The whole-image scan starts from pixel (0, 0) and
// keeps the first pixel (in scan order) that reaches the extreme value; a
// nonzero extreme lies in the box, and a zero one is reported at (0, 0) as the
// whole-image scan does whenever it matters (both extremes zero). The cleaner
// always runs with a mask present (CASA's driver always supplies a mask
// image, all-ones when "clean everywhere"), so only the masked finder is
// needed.
class PeakSearch {
public:
    PeakSearch(const Box& box, int nx, int ny, int s)
        : box_(box), wholeImage_(box.i0 == 0 && box.j0 == 0 && box.i1 == nx - 1 && box.j1 == ny - 1), s_(s) {}

    // Row j of the box: the nx values of the image and the mask bits there.
    template <typename V>
    void row(int j, const V* values, const ScaleBits* bits) {
        if (wholeImage_ && j == 0) mn_ = mx_ = static_cast<double>(astroviper::scalar_load(values, 0)) * weight(bits[0], s_);
        for (int i = box_.i0; i <= box_.i1; ++i) {
            const double v = static_cast<double>(astroviper::scalar_load(values, i)) * weight(bits[i], s_);
            if (v > mx_) { mx_ = v; mxI_ = i; mxJ_ = j; }
            if (v < mn_) { mn_ = v; mnI_ = i; mnJ_ = j; }
        }
    }

    void result(double& maxAbs, int& posI, int& posJ) const {
        maxAbs = mx_; posI = mxI_; posJ = mxJ_;
        if (std::abs(mn_) > std::abs(mx_)) { maxAbs = mn_; posI = mnI_; posJ = mnJ_; }
    }

private:
    Box box_;
    bool wholeImage_;
    int s_;
    double mn_ = 0.0, mx_ = 0.0;
    int mnI_ = 0, mnJ_ = 0, mxI_ = 0, mxJ_ = 0;
};

// Clamp a box [blc, trc] (inclusive) into the image, keeping blc <= trc
// (casacore LCBox::verify equivalent for our 2-D use).
void verify_box(int& blc0, int& blc1, int& trc0, int& trc1, int nx, int ny) {
    blc0 = std::max(0, std::min(blc0, nx - 1));
    blc1 = std::max(0, std::min(blc1, ny - 1));
    trc0 = std::max(blc0, std::min(trc0, nx - 1));
    trc1 = std::max(blc1, std::min(trc1, ny - 1));
}

// ---------------------------------------------------------------------------
// Separable Gaussian helpers. A Gaussian (or delta) centred on a pixel is the
// outer product of a row profile and a column profile, so its 2-D DFT is the
// outer product of the two 1-D transforms: no 2-D forward FFT is needed for
// any scale or Aspen image.
// ---------------------------------------------------------------------------

// Row profile exp(-(i - c)^2 / (2 sigma^2)) for i in [lo, hi] (inclusive,
// clamped to [0, n)), zero elsewhere; sigma == 0 gives a delta at c.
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

// Seconds since `start`; `start` is reset to now.
double lap(std::chrono::steady_clock::time_point& start) {
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - start).count();
    start = now;
    return dt;
}

// ---------------------------------------------------------------------------
// Objective for the per-Aspen (amplitude, scale) optimization. This is the
// "gold" objfunc_alglib for a single active Aspen (AspLen == 1): minimize
// sum_box (dirty / rescale - amp * (Aspen (*) psf))^2, where `rescale` is
// CASA's itsRescale (|strength| / psfWidth): the optimizer works on the
// rescaled amplitude amp = strength / rescale (about psfWidth in size), which
// balances the two variables for the scaled L-BFGS.
//
// The Aspen is CASA's box-truncated Gaussian (zero beyond 2.5 sigma) and the
// residual sum and gradients run over that box with exclusive upper bounds,
// exactly as in the original. What differs is only how (Aspen (*) psf) and
// (dAspen/dscale (*) psf) are obtained: the truncated Gaussian is separable
// and its scale derivative is a sum of three separable terms, so both spectra
// come from four 1-D transforms, and each convolution is one inverse real
// transform of a half spectrum. The first convolution is stored on the pixels
// of the sums, the second goes into them row by row.
// ---------------------------------------------------------------------------
template <typename T>
struct AspObjective {
    const T* dirty;                // current residual, [ny][nx]
    PsfSpectra<T>& psfSpectra;
    int padNx, padNy;              // the padded grid of the residual update
    int nx, ny;
    int cx, cy;                    // Aspen centre (positionOptimum)
    double inv_rescale;            // 1 / itsRescale
    const FftThreads& threads;     // FFT threads
    Buf<cd>& work;
    Spectrum psfFT = nullptr;      // of the PSF on the grid of the last evaluation
    int psfNx = 0, psfNy = 0;

    double operator()(const std::vector<double>& x, std::vector<double>& grad) {
        const double amp = x[0];
        double asc = std::fabs(x[1]);
        if (!std::isfinite(amp) || asc < 1e-3) asc = 1e-3;  // keep finite

        const double sigma5 = 5.0 * asc / 2.0;
        const int minI = std::max(0, static_cast<int>(cx - sigma5));
        const int maxI = std::min(nx - 1, static_cast<int>(cx + sigma5));
        const int minJ = std::max(0, static_cast<int>(cy - sigma5));
        const int maxJ = std::min(ny - 1, static_cast<int>(cy + sigma5));
        // The sums run over the pixels [minI, maxI) x [minJ, maxJ): none for a scale that
        // has run away beyond the range of int.
        if (maxI <= minI || maxJ <= minJ) {
            grad[0] = grad[1] = 0.0;
            return 0.0;
        }
        const int cols = maxI - minI, rows = maxJ - minJ;
        const int bx = cols + 1, by = rows + 1;

        // The objective needs (Aspen (*) psf) only on the box, and the Aspen
        // is zero outside it, so the convolution is the exact linear one of
        // the box with the PSF, computed on a grid of at least two box
        // sizes - 1 (see PsfSpectra). CASA convolves on the whole image
        // with a circular FFT, which for an Aspen near an edge folds in the
        // PSF response from the opposite side.
        int lx = good_fft_size(2 * bx - 1), ly = good_fft_size(2 * by - 1);
        // For a wide Aspen the padded image grid of the residual update (no
        // wrap-around inside the image either) is the smaller transform.
        const bool padded = static_cast<double>(lx) * ly >= static_cast<double>(padNx) * padNy;
        // Grid index of image pixel (i, j): (i + ox, j + oy); box pixel k of
        // the profiles sits at k on the local grid and at minI + k (minJ + k)
        // on the padded one.
        int ox = -minI, oy = -minJ, px = 0, py = 0;
        if (padded) {
            lx = padNx;
            ly = padNy;
            ox = 0;
            oy = 0;
            px = minI;
            py = minJ;
        }
        const int nthreads = threads.get();
        if (lx != psfNx || ly != psfNy) {
            psfFT.reset();  // before the next one is made
            psfFT = psfSpectra.on_grid(lx, ly, nthreads);
            psfNx = lx;
            psfNy = ly;
        }
        const cd* psfSpec = psfFT->data();
        const int hx = lx / 2 + 1;

        // Separable factors on the truncation box: g(d) = exp(-d^2 / 2 s^2)
        // and h(d) = (d^2 / s^2) g(d), so that
        //   Asp  = norm * g(di) g(dj)
        //   dAsp = Asp * ((di^2 + dj^2) / s^2 - 1) / s
        //        = (norm / s) * [h(di) g(dj) + g(di) h(dj) - g(di) g(dj)].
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
        const std::vector<cd> Gx = astroviper::fft::rfft1d_half(gx, 1);
        const std::vector<cd> Hx = astroviper::fft::rfft1d_half(hxv, 1);
        const std::vector<cd> Gy = astroviper::fft::fft1d_forward(gy, 1);
        const std::vector<cd> Hy = astroviper::fft::fft1d_forward(hy, 1);

        const double norm = 1.0 / (kSqrtTwoPi * asc);
        const double dnorm = norm / asc;
        const std::size_t nSpec = static_cast<std::size_t>(hx) * rows;
        work.resize(nSpec + (static_cast<std::size_t>(cols) * rows + 1) / 2);
        double* aspConvPsf = reinterpret_cast<double*>(work.data() + nSpec);
        // The rows of the sums of the inverse transform of the spectrum
        // value(kx, ky), handed to use(j - minJ, row) one after the other.
        auto inverse = [&](auto value, auto use) {
            astroviper::fft::irfft_columns<double>(hx, ly, minJ + oy, rows, work.data(), nthreads, value);
            astroviper::fft::irfft_rows_in_order(work.data(), lx, rows,
                                                 1.0 / (static_cast<double>(lx) * static_cast<double>(ly)), nthreads, use);
        };
        inverse(
            [&](int kx, int ky) {
                return mul(mul(Gx[kx], Gy[ky]), psfSpec[static_cast<std::size_t>(ky) * hx + kx]) * norm;
            },
            [&](int j, const double* row) {
                std::copy_n(row + minI + ox, cols, aspConvPsf + static_cast<std::size_t>(j) * cols);
            });
        double func = 0.0, dA = 0.0, dS = 0.0;
        inverse(
            [&](int kx, int ky) {
                const cd gxk = Gx[kx], hxk = Hx[kx], gyk = Gy[ky], hyk = Hy[ky];
                return mul(mul(hxk, gyk) + mul(gxk, hyk) - mul(gxk, gyk), psfSpec[static_cast<std::size_t>(ky) * hx + kx]) *
                       dnorm;
            },
            [&](int j, const double* dAspConvPsf) {
                const T* drow = dirty + static_cast<std::size_t>(j + minJ) * nx + minI;
                const double* arow = aspConvPsf + static_cast<std::size_t>(j) * cols;
                for (int i = 0; i < cols; ++i) {
                    const double res = static_cast<double>(astroviper::scalar_load(drow, i)) * inv_rescale - amp * arow[i];
                    func += res * res;
                    dA += -2.0 * res * arow[i];
                    dS += -2.0 * amp * res * dAspConvPsf[minI + ox + i];
                }
            });
        grad[0] = dA;
        grad[1] = dS;
        return func;
    }
};

// ---------------------------------------------------------------------------
// The Asp cleaner. The residual, the model, the PSF and the mask are referenced
// through raw pointers into the caller's arrays (never copied). Its own arrays,
// in bytes per pixel of the image: 1 for the masks of the scales, and either
//  * for searches, fits and updates 16 to 20 for work_, 18 for the PSF on the padded
//    grid and up to 18 for its spectra on the grids of the fits (PsfSpectra), or
//  * for the residual-shaped components 80 per pixel of the mask's box (four
//    arrays, the transform of one and the spectrum of the PSF): the first ones are
//    given back before.
// ---------------------------------------------------------------------------
template <typename T>
class Cleaner {
public:
    Cleaner(T* residual, T* model, const T* psf, const CleanMask<T>& mask, int nx, int ny,
            PsfSpectra<T>& psf_spectra, double gain, double threshold, int max_iter_per_cycle_updated,
            double asp_fused_threshold, double asp_psf_width, int asp_largest_scale,
            int asp_stop_point_mode, int asp_scale_normalization_method,
            bool asp_stop_after_hogbom_run, bool verbose,
            const deconvolvers::DivergenceControl<double>& divergence, const FftThreads& fft_threads,
            const AspOptions& options = AspOptions{})
        : residual_(residual), model_(model), psf_(psf), mask_(mask),
          nx_(nx), ny_(ny), psfSpectra_(psf_spectra), gain_(gain), threshold_(threshold),
          maxNiter_(max_iter_per_cycle_updated), fusedThreshold_(asp_fused_threshold),
          userLargestScale_(static_cast<double>(asp_largest_scale)),
          stopPointMode_(asp_stop_point_mode),
          normMethod_(asp_scale_normalization_method),
          stopAfterHogbomRun_(asp_stop_after_hogbom_run), verbose_(verbose),
          psfWidthInput_(asp_psf_width), divergence_(divergence),
          fftThreads_(fft_threads), options_(options) {}

    AspResult run() {
        auto t0 = std::chrono::steady_clock::now();
        setup();
        // The first search and fit run inside setup(); they are counted there.
        timing_.t_setup = lap(t0) - timing_.t_search - timing_.t_fit;
        AspResult res = timing_;
        if (noClean_) {  // mask forbids cleaning everywhere
            res.psf_width = psfWidth_;
            res.peak_residual = 0.0;
            res.model_flux = modelSum();
            return res;
        }
        const int retval = aspclean();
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

private:
    // --- caller-owned buffers ---
    T* residual_;
    T* model_;
    const T* psf_;
    CleanMask<T> mask_;
    int nx_, ny_;
    PsfSpectra<T>& psfSpectra_;

    // --- control parameters ---
    double gain_, threshold_;
    int maxNiter_;
    double fusedThreshold_;
    double userLargestScale_;
    int stopPointMode_;
    int normMethod_;
    bool stopAfterHogbomRun_;  // CASA's end of the model update after a Hogbom run
    bool verbose_;
    double psfWidthInput_;
    deconvolvers::DivergenceControl<double> divergence_;
    FftThreads fftThreads_;  // threads of every 2-D transform
    AspOptions options_;               // see asp_clean.hpp
    std::vector<double> noiseScale_;   // noise of residual (*) scale s
    double maxSignificance_ = 0.0;     // of the last all-scale search
    bool lastSearchAllScales_ = false; // the last search covered every scale
    std::vector<double> scaleResponse_;  // setScaleResponses()
    double smoothedOptimum_ = 0.0;       // the residual (*) the scale of the last search, at its place
    int peakI_ = 0, peakJ_ = 0;          // the strongest pixel of the residual in the last search
    // The last search took its scale for the significance, with the peak below
    // the threshold.
    bool takenForSignificance_ = false;

    // --- derived / state ---
    double psfWidth_ = 0.0;
    int padNx_ = 0, padNy_ = 0;              // grid of the exact residual update
    Spectrum psfPadded_;                     // of the PSF on that grid, made at its first use
    std::vector<double> initScaleSizes_;     // itsInitScaleSizes
    int nInitScales_ = 5;
    // itsInitScaleXfrs, kept separable: the spectrum of initial scale s is
    // initScaleXfrX_[s](kx) * initScaleXfrY_[s](ky) (half spectrum along x).
    std::vector<std::vector<cd>> initScaleXfrX_, initScaleXfrY_;
    Buf<ScaleBits> scaleMasks_;              // itsInitScaleMasks, [ny][nx]
    std::vector<Box> initScaleMaskBoxes_;    // where each scale mask can be nonzero
    // The spectra of the searches, fits and updates. It stays between them: fresh
    // pages from the system cost about as much as a transform.
    Buf<cd> work_;
    double maskThreshold_ = kMaskThreshold;
    bool noClean_ = false;
    int blc0_ = 0, blc1_ = 0, trc0_ = 0, trc1_ = 0;  // blcDirty/trcDirty bbox

    // optimum found by getActiveSetAspen()
    double strengthOptimum_ = 0.0;
    int optimumScale_ = 0;
    double optimumScaleSize_ = 0.0;
    int posOptI_ = 0, posOptJ_ = 0;

    // running state
    double peakResidual_ = 1000.0, prevPeakResidual_ = 0.0;
    double peakSigned_ = 0.0;  // the signed value of the last masked peak
    double nMasked_ = 0.0;     // pixels of the scale-0 mask (record_iteration_history)
    bool switchedToHogbom_ = false;
    unsigned int numHogbomIter_ = 0, nthHogbom_ = 0;
    std::deque<int> numIterNoGoodAspen_;
    unsigned int numNoChange_ = 0;
    bool stopAtLargeScaleNegative_ = false;
    bool didStopPointMode_ = false;
    int iteration_ = 0, startingIter_ = 0;
    int stopCode_ = deconvolvers::STOP_NONE;  // AspResult::stop_code
    double maximumResidual_ = 0.0, totalFlux_ = 0.0;
    std::vector<double> goodAspActiveSet_, goodAspAmplitude_;
    deconvolvers::PlaneStopTest<double> stopTest_;
    double sumSquares_ = 0.0;  // of the masked residual, set with peakResidual_
    double bboxSumSquares_ = 0.0;  // of the residual over [blc, trc], set with peakResidual_
    AspResult timing_;         // section timings and counts
    std::vector<double> components_;  // (i, j, scale, flux) per component

    // ---- accessors into caller buffers ----
    double dirtyAt(int i, int j) const {
        return static_cast<double>(astroviper::scalar_load(residual_, static_cast<std::size_t>(j) * nx_ + i));
    }
    void dirtySet(int i, int j, double v) {
        astroviper::scalar_store(residual_, static_cast<std::size_t>(j) * nx_ + i, static_cast<T>(v));
    }
    double modelAt(int i, int j) const {
        return static_cast<double>(astroviper::scalar_load(model_, static_cast<std::size_t>(j) * nx_ + i));
    }
    void modelAdd(int i, int j, double v) {
        astroviper::scalar_add(model_, static_cast<std::size_t>(j) * nx_ + i, static_cast<T>(v));
    }
    double modelSum() const {
        double s = 0.0;
        for (std::size_t k = 0; k < static_cast<std::size_t>(nx_) * ny_; ++k)
            s += static_cast<double>(astroviper::scalar_load(model_, k));
        return s;
    }

    const ScaleBits* scaleMaskRow(int j) const { return scaleMasks_.data() + static_cast<std::size_t>(j) * nx_; }

    double computeThreshold() const { return std::max(0.0 * maximumResidual_, threshold_); }

    // -----------------------------------------------------------------------
    // One-time setup, equivalent to SDAlgorithmAAspClean::initializeDeconvolver.
    // -----------------------------------------------------------------------
    void setup() {
        // setPsf. The residual update subtracts the exact linear convolution
        // of a component with the image-sized PSF (the response the Hogbom
        // kernels subtract): on a grid of at least 1.5 times the image along
        // each axis the circular FFT convolution of the image-sized arrays has
        // no wrap-around inside the image. CASA convolves on the image grid,
        // where the response of an off-centre component wraps around to the
        // opposite edge, and cuts most of it off with a box around the
        // component.
        padNx_ = PsfSpectra<T>::padded(nx_);
        padNy_ = PsfSpectra<T>::padded(ny_);

        // getPsfGaussianWidth (or use the supplied width).
        if (psfWidthInput_ > 0.0) {
            psfWidth_ = psfWidthInput_;
        } else {
            psfWidth_ = psf_gaussian_width(psf_, nx_, ny_);
        }
        if (psfWidth_ < 1.0) psfWidth_ = 1.0;

        setInitScaleXfrs();
        setInitScaleMasks();

        if (noClean_) return;

        if (options_.asp_scale_significance) setScaleResponses();
        if (options_.asp_scale_significance || options_.asp_residual_components)
            estimateScaleNoise();

        // getActiveSetAspen() once to seed the first optimum, then defineAspScales.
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
                row += static_cast<double>(astroviper::scalar_load(drow, i)) * profile[static_cast<std::size_t>(std::abs(i - ci))];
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

    // Robust (1.4826 MAD) noise of the residual (scale 0) and of the
    // residual convolved with each initial scale, outside the clean mask and a
    // border of three scale sizes (the search convolutions are circular).
    void estimateScaleNoise() {
        const int ns = static_cast<int>(initScaleSizes_.size());
        noiseScale_.assign(ns, std::numeric_limits<double>::infinity());
        if (ns > 1) residualSpectrum();
        const std::size_t n_all = static_cast<std::size_t>(nx_) * ny_;
        const std::size_t stride = std::max<std::size_t>(1, n_all / 400000);
        for (int s = 0; s < ns; ++s) {
            // A scale can be wider than any int (a PSF much wider than the image): then no
            // pixel is inside the border.
            const double width = 3.0 * initScaleSizes_[s];
            const int border = width < nx_ + ny_ ? static_cast<int>(width) + 1 : nx_ + ny_;
            std::vector<double> vals;
            vals.reserve(n_all / stride + 1);
            // Every stride-th pixel of the image that lies in row j.
            auto sampleRow = [&](int j, const auto* row) {
                const std::size_t begin = static_cast<std::size_t>(j) * nx_;
                for (std::size_t k = (begin + stride - 1) / stride * stride; k < begin + nx_; k += stride) {
                    const int i = static_cast<int>(k - begin);
                    if (i < border || i >= nx_ - border) continue;
                    if (mask_.at(k) > 1e-6) continue;
                    vals.push_back(static_cast<double>(astroviper::scalar_load(row, i)));
                }
            };
            if (s > 0)
                convolveInitScale(s, border, ny_ - 1 - border, sampleRow);
            else
                for (int j = border; j < ny_ - border; ++j) sampleRow(j, residual_ + static_cast<std::size_t>(j) * nx_);
            if (vals.size() < 100) continue;
            auto mid = vals.begin() + static_cast<std::ptrdiff_t>(vals.size() / 2);
            std::nth_element(vals.begin(), mid, vals.end());
            const double med = *mid;
            for (double& v : vals) v = std::fabs(v - med);
            std::nth_element(vals.begin(), mid, vals.end());
            noiseScale_[s] = 1.4826 * (*mid);
        }
        limitScaleNoise();
    }

    // The column passes of a convolution with the PSF on an lx x ly grid, in place on
    // work_ ([kept][lx / 2 + 1]): it holds the row transforms of the grid rows
    // [first, first + rows), all others are rows of zeros, and gets those of rows
    // [0, kept) of the convolution.
    void convolveColumns(const cd* psfFT, int lx, int ly, int first, int rows, int kept) {
        const int hx = lx / 2 + 1;
        const std::vector<cd> zeroRow = astroviper::fft::rfft1d_half(std::vector<double>(static_cast<std::size_t>(lx), 0.0), 1);
        astroviper::fft::column_blocks<double>(hx, ly, fftThreads_.get(), [&](int k0, int count, cd* block) {
            for (int ky = 0; ky < ly; ++ky) {
                const bool zero = ky < first || ky >= first + rows;
                std::copy_n((zero ? zeroRow.data() : work_.data() + static_cast<std::size_t>(ky) * hx) + k0, count,
                            block + static_cast<std::size_t>(ky) * count);
            }
            astroviper::fft::fft_columns(block, ly, count, true);
            for (int ky = 0; ky < ly; ++ky) {
                cd* row = block + static_cast<std::size_t>(ky) * count;
                const cd* prow = psfFT + static_cast<std::size_t>(ky) * hx + k0;
                for (int k = 0; k < count; ++k) row[k] = mul(row[k], prow[k]);
            }
            astroviper::fft::fft_columns(block, ly, count, false);
            astroviper::fft::copy_rows<cd>(block, count, work_.data() + k0, hx, kept, count);
        });
    }

    // Rows of an inverse transform on an lx x ly grid from their transforms in work_.
    template <typename Use>
    void inverseRows(int lx, int ly, int rows, Use use) {
        astroviper::fft::irfft_rows_in_order(work_.data(), lx, rows,
                                             1.0 / (static_cast<double>(lx) * static_cast<double>(ly)),
                                             fftThreads_.get(), use);
    }

    // The residual-shaped component phase (AspOptions). Works on
    // the box of the clean mask with exact local convolutions, then subtracts
    // the components it found from the whole residual with the exact padded
    // convolution, so the residual stays exact. Returns STOP_NONE or
    // STOP_DIVERGED.
    int residualComponentPhase() {
        auto clock = std::chrono::steady_clock::now();
        const Box& box = initScaleMaskBoxes_[0];
        if (box.i1 < box.i0) return deconvolvers::STOP_NONE;
        const int bx = box.i1 - box.i0 + 1, by = box.j1 - box.j0 + 1;
        const int lx = good_fft_size(2 * bx - 1), ly = good_fft_size(2 * by - 1);
        const std::size_t nb = static_cast<std::size_t>(bx) * by;
        // The arrays of this phase are the largest of a model update whose mask is
        // wide, so what the searches keep is given back first.
        work_.release();
        psfPadded_.reset();
        psfSpectra_.release();
        Spectrum psfFT = psfSpectra_.on_grid(lx, ly, fftThreads_.get());
        Buf<double> R(nb), acc(nb), CP(nb), J1(nb);  // residual, components, C (*) psf, d(residual)/dfrac
        auto rowOf = [&](Buf<double>& a, int j) { return a.data() + static_cast<std::size_t>(j) * bx; };
        auto bitsOf = [&](int j) { return scaleMaskRow(box.j0 + j) + box.i0; };
        for (int j = 0; j < by; ++j) {
            std::fill_n(rowOf(acc, j), bx, 0.0);
            for (int i = 0; i < bx; ++i) rowOf(R, j)[i] = dirtyAt(box.i0 + i, box.j0 + j);
        }
        double floor = (!noiseScale_.empty() && std::isfinite(noiseScale_[0]))
                           ? options_.asp_residual_component_noise_floor * noiseScale_[0] : 0.0;
        // A component takes no pixel below the threshold of the model update.
        if (options_.asp_residual_component_floor_at_threshold) floor = std::max(floor, threshold_);
        const double flo = options_.asp_residual_component_min_fraction;
        const double fhi = options_.asp_residual_component_max_fraction;
        const double elo = options_.asp_residual_component_min_epsilon_fraction;
        const double ehi = options_.asp_residual_component_max_epsilon_fraction;
        // (frac, log eps_frac), clamped to their bounds; fitted by a bounded
        // Levenberg-Marquardt on the masked residual vector, warm started from
        // the last component's.
        const double llo = std::log(elo), lhi = std::log(ehi);
        double frac = std::min(std::max(0.7, flo), fhi);
        double logEps = std::min(std::max(std::log(1.0), llo), lhi);
        int status = deconvolvers::STOP_NONE;
        while (iteration_ < maxNiter_) {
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
            // Row j of the component C of (frac, eps_frac), or of its derivative by
            // the level T or by the width eps. It is made where it is used: C and
            // both derivatives go into a convolution row by row.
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
            // use(j, row) gets the rows of (component (*) psf) on the box: the box at the
            // origin of the lx x ly grid (see PsfSpectra).
            auto convolve = [&](double fr, double epsf, Part part, auto use) {
                work_.resize(static_cast<std::size_t>(lx / 2 + 1) * by);
                astroviper::fft::rfft_rows(lx, by, work_.data(), fftThreads_.get(), [&](int j, double* row) {
                    component(fr, epsf, part, j, row);
                    std::fill(row + bx, row + lx, 0.0);
                });
                convolveColumns(psfFT->data(), lx, ly, 0, by, by);
                inverseRows(lx, ly, by, use);
            };
            auto store = [&](Buf<double>& to) {
                return [&](int j, const double* row) { std::copy_n(row, bx, rowOf(to, j)); };
            };
            // misfit f = sum_mask r^2, r = R - C (*) psf on the mask, at (fr, le); with
            // jacobian also the normal equations of r and its derivatives
            // J1 = dr/dfrac and J2 = dr/dlog eps_frac.
            double a11 = 0, a12 = 0, a22 = 0, g1 = 0, g2 = 0;
            auto misfit = [&](double fr, double le, bool jacobian) {
                const double epsf = std::exp(le);
                double f = 0.0;
                convolve(fr, epsf, VALUE, [&](int j, const double* conv) {
                    if (jacobian) store(CP)(j, conv);
                    const double* Rrow = rowOf(R, j);
                    const ScaleBits* bits = bitsOf(j);
                    for (int i = 0; i < bx; ++i) {
                        const double r = weight(bits[i], 0) * (Rrow[i] - conv[i]);
                        f += r * r;
                    }
                });
                if (jacobian) {
                    // dC/dfrac = dC/dT * A (0 when the floor sets T);
                    // dC/dlog eps_frac = dC/deps * eps = dC/deps * epsf * A
                    const double c1 = floor > fr * A ? 0.0 : -A, c2 = -epsf * A;
                    convolve(fr, epsf, BY_LEVEL, [&](int j, const double* conv) {
                        const ScaleBits* bits = bitsOf(j);
                        for (int i = 0; i < bx; ++i) rowOf(J1, j)[i] = weight(bits[i], 0) * c1 * conv[i];
                    });
                    a11 = a12 = a22 = g1 = g2 = 0;
                    convolve(fr, epsf, BY_WIDTH, [&](int j, const double* conv) {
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
                return f;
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
                        if (rel < 1e-7) it = fitIterations;  // converged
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
            // No progress: the fit cannot lower the misfit any more (its best
            // component is no better than none), so the Asp iterations take over.
            convolve(frac, epsFrac, VALUE, store(CP));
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
            double flux = 0.0, sumSquaresAfter = 0.0;
            std::vector<double> C(static_cast<std::size_t>(bx));
            for (int j = 0; j < by; ++j) {
                component(frac, epsFrac, VALUE, j, C.data());  // of the residual before this row changes
                double *Rrow = rowOf(R, j), *arow = rowOf(acc, j);
                const double* Crow = rowOf(CP, j);
                const ScaleBits* bits = bitsOf(j);
                for (int i = 0; i < bx; ++i) {
                    arow[i] += gain_ * C[i];
                    flux += gain_ * C[i];
                    Rrow[i] -= gain_ * Crow[i];
                    sumSquaresAfter += weight(bits[i], 0) * Rrow[i] * Rrow[i];
                }
            }
            recordComponent(peak, nMasked_ > 0 ? std::sqrt(sumSquaresAfter / nMasked_) : 0.0,
                            box.i0 + static_cast<int>(kPeak % bx), box.j0 + static_cast<int>(kPeak / bx),
                            -1.0, flux);
            ++iteration_;
            ++timing_.n_residual_components;
        }
        R.release();
        CP.release();
        J1.release();
        psfFT.reset();
        psfSpectra_.release();
        astroviper::give_back_free_memory(static_cast<std::size_t>(nx_) * ny_ * sizeof(cd));  // of a small box
        // The components on the whole image: model, and the residual with the
        // exact convolution on the padded grid.
        if (std::any_of(acc.data(), acc.data() + nb, [](double v) { return v != 0.0; })) {
            const std::size_t hx = padNx_ / 2 + 1;
            work_.resize(hx * ny_);
            astroviper::fft::rfft_rows(padNx_, by, work_.data() + box.j0 * hx, fftThreads_.get(), [&](int j, double* row) {
                std::fill_n(row, padNx_, 0.0);
                std::copy_n(rowOf(acc, j), bx, row + box.i0);
            });
            for (int j = 0; j < by; ++j)
                for (int i = 0; i < bx; ++i) modelAdd(box.i0 + i, box.j0 + j, rowOf(acc, j)[i]);
            acc.release();
            convolveColumns(psfOnPaddedGrid(), padNx_, padNy_, box.j0, by, ny_);
            inverseRows(padNx_, padNy_, ny_, [&](int j, const double* row) {
                for (int i = 0; i < nx_; ++i) dirtySet(i, j, dirtyAt(i, j) - row[i]);
            });
        }
        timing_.t_residual_components += lap(clock);
        return status;
    }

    // The PSF's half spectrum on the grid of the residual update, held until the
    // next phase of residual-shaped components or the end.
    const cd* psfOnPaddedGrid() {
        if (!psfPadded_) psfPadded_ = psfSpectra_.on_grid(padNx_, padNy_, fftThreads_.get());
        return psfPadded_->data();
    }

    // A noise the test of significance can divide by: finite and positive.
    // estimateScaleNoise() leaves +inf where fewer than 100 pixels are sampled
    // outside the clean mask and the border (no mask, or a mask of ones), and
    // a MAD of 0 means the pixels there are mostly equal (zeros, say), not
    // noiseless.
    static bool measuredNoise(double noise) { return std::isfinite(noise) && noise > 0.0; }

    // The significance a smoothed residual must reach to be cleaned.
    double significanceLimit() const {
        if (options_.asp_significance > 0.0) return options_.asp_significance;
        return threshold_ / noiseScale_[0];
    }

    // Whether the most significant smoothed residual of the last search of
    // every scale reaches the significance limit. Without a measured noise of
    // the residual no smoothed residual is significant: with a noise of +inf
    // the limit (threshold / noise) and every significance would be 0, and
    // 0 >= 0 would go on cleaning below the threshold, noise included. This
    // holds for a limit set by the user as well. With +inf at scale 0 every
    // scale has +inf (a scale samples a subset of the pixels of scale 0); with
    // a noise of 0 the residual outside the mask is mostly exactly 0, so the
    // noises of the smoothed residuals there measure only how far the emission
    // inside the mask spreads when smoothed, not a noise.
    bool significanceReached() const {
        if (!measuredNoise(noiseScale_[0])) return false;
        return maxSignificance_ >= significanceLimit();
    }

    // setInitScales: choose 0, w, 2w, 4w, 8w (restricted by asp_largest_scale).
    void setInitScales() {
        if (userLargestScale_ < 0.0) {
            initScaleSizes_ = {0.0, psfWidth_, 2.0 * psfWidth_, 4.0 * psfWidth_,
                               8.0 * psfWidth_};
            return;
        }
        double uls = userLargestScale_;
        if (uls > std::min(nx_ / 10, ny_ / 10))
            uls = std::ceil(std::min(nx_ / 10, ny_ / 10));
        const int numscale = static_cast<int>(std::floor(uls / psfWidth_));
        if (numscale == 0) {
            // A largest scale below the PSF width keeps scale components, as
            // in LibRA (AspMatrixCleaner at fc54ee25): the initial scales are
            // 0, asp_largest_scale and the PSF width. CASA 6.7.5.18 keeps the
            // point scale only, which makes Asp a Hogbom clean and leaves the
            // significance per scale nothing to search. An asp_largest_scale of
            // 0 still asks for the point scale only (LibRA would repeat it).
            if (uls > 0.0)
                initScaleSizes_ = {0.0, uls, psfWidth_};
            else
                initScaleSizes_ = {0.0};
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

    // itsInitScaleXfrs. CASA's initial scale image is the Gaussian centred on
    // (nx/2, ny/2) over the whole image (a delta for size 0), convolved
    // circularly with the residual and recentred. Here the same Gaussian is
    // centred on the origin with wrapped distances, so the circular
    // convolution needs no recentring, and as it is separable its spectrum is
    // the outer product of two 1-D transforms. The delta (scale 0) is never
    // transformed: convolving with it is the identity.
    void setInitScaleXfrs() {
        nInitScales_ = 5;
        setInitScales();  // may reset nInitScales_
        initScaleXfrX_.assign(nInitScales_, {});
        initScaleXfrY_.assign(nInitScales_, {});
        auto wrapped_profile = [](int n, double sigma) {
            // distance of pixel q from the origin: q - n * (q >= n - n / 2)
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
            initScaleXfrX_[s] = astroviper::fft::rfft1d_half(wrapped_profile(nx_, size), 1);
            initScaleXfrY_[s] = astroviper::fft::fft1d_forward(wrapped_profile(ny_, size), 1);
            const double norm = 1.0 / (kSqrtTwoPi * size);
            for (cd& v : initScaleXfrY_[s]) v *= norm;
        }
    }

    // Half spectrum on the image grid of the image whose rows load(j, row) writes,
    // for convolveInitScale(): the first half of work_.
    template <typename Load>
    void imageSpectrum(Load load) {
        const int hx = nx_ / 2 + 1;
        work_.resize(2 * static_cast<std::size_t>(hx) * ny_);
        astroviper::fft::rfft_rows(nx_, ny_, work_.data(), fftThreads_.get(), load);
        astroviper::fft::rfft_columns(work_.data(), hx, ny_, fftThreads_.get());
    }
    void residualSpectrum() {
        imageSpectrum([&](int j, double* row) {
            for (int i = 0; i < nx_; ++i) row[i] = dirtyAt(i, j);
        });
    }

    // Rows [j0, j1] of the circular convolution of the image of the last
    // imageSpectrum() with initial scale s, handed to use(j, row) one after the other.
    template <typename Use>
    void convolveInitScale(int s, int j0, int j1, Use use) {
        const int hx = nx_ / 2 + 1, rows = j1 - j0 + 1;
        const cd* spec = work_.data();
        cd* prod = work_.data() + static_cast<std::size_t>(hx) * ny_;
        const cd *X = initScaleXfrX_[s].data(), *Y = initScaleXfrY_[s].data();
        astroviper::fft::irfft_columns(hx, ny_, j0, rows, prod, fftThreads_.get(), [&](int kx, int ky) {
            return mul(spec[static_cast<std::size_t>(ky) * hx + kx], mul(X[kx], Y[ky]));
        });
        astroviper::fft::irfft_rows_in_order(prod, nx_, rows,
                                             1.0 / (static_cast<double>(nx_) * static_cast<double>(ny_)),
                                             fftThreads_.get(), [&](int r, const double* row) { use(j0 + r, row); });
    }

    // Share of the flux of the Gaussian at (ci, cj) on the mask.
    double maskCoverage(int ci, int cj, double sigma) const {
        const std::vector<double> rx = gaussian_profile(nx_, ci, sigma, 0, nx_ - 1);
        const std::vector<double> ry = gaussian_profile(ny_, cj, sigma, 0, ny_ - 1);
        double onMask = 0.0;
        for (int j = blc1_; j <= trc1_; ++j) {
            double row = 0.0;
            for (int i = blc0_; i <= trc0_; ++i)
                row += mask_.at(static_cast<std::size_t>(j) * nx_ + i) * rx[static_cast<std::size_t>(i)];
            onMask += ry[static_cast<std::size_t>(j)] * row;
        }
        return onMask / (std::accumulate(rx.begin(), rx.end(), 0.0) *
                         std::accumulate(ry.begin(), ry.end(), 0.0));
    }

    // setInitScaleMasks: per-scale masks = the mask pixels where a Gaussian of
    // that scale keeps asp_min_mask_coverage of its flux on the mask ((mask (*)
    // scale) over the sum of the scale), with a scale-dependent border zeroed.
    // An absent mask is treated as all ones.
    void setInitScaleMasks() {
        const std::size_t n_all = static_cast<std::size_t>(nx_) * ny_;
        double maxMask = -1e30;
        for (std::size_t k = 0; k < n_all; ++k) maxMask = std::max(maxMask, mask_.at(k));
        noClean_ = (maxMask < maskThreshold_);
        if (noClean_) return;

        scaleMasks_.resize(n_all);
        std::fill_n(scaleMasks_.data(), n_all, ScaleBits(0));
        if (nInitScales_ > 1)
            imageSpectrum([&](int j, double* row) {
                for (int i = 0; i < nx_; ++i) row[i] = mask_.at(static_cast<std::size_t>(j) * nx_ + i);
            });
        for (int s = 0; s < nInitScales_; ++s) {
            const double scaleSum =
                s == 0 ? 1.0 : initScaleXfrX_[s][0].real() * initScaleXfrY_[s][0].real();
            const double least = s == 0 ? maskThreshold_ : options_.asp_min_mask_coverage;
            // Row j of (mask (*) scale); value(i) reads it.
            auto setRow = [&](int j, auto value) {
                const std::size_t begin = static_cast<std::size_t>(j) * nx_;
                for (int i = 0; i < nx_; ++i)
                    if (value(i) / scaleSum > least && mask_.at(begin + i) > maskThreshold_)
                        scaleMasks_[begin + i] |= static_cast<ScaleBits>(1 << s);
            };
            if (s == 0)  // mask (*) delta
                for (int j = 0; j < ny_; ++j) setRow(j, [&](int i) { return mask_.at(static_cast<std::size_t>(j) * nx_ + i); });
            else
                convolveInitScale(s, 0, ny_ - 1, [&](int j, const double* row) { setRow(j, [row](int i) { return row[i]; }); });
        }

        // Zero a border of width 1.5*scaleSize around each scale mask.
        for (int s = 0; s < nInitScales_; ++s) {
            const int border = static_cast<int>(initScaleSizes_[s] * 1.5);
            auto zeroBox = [&](int b0, int b1, int t0, int t1) {
                verify_box(b0, b1, t0, t1, nx_, ny_);
                for (int j = b1; j <= t1; ++j)
                    for (int i = b0; i <= t0; ++i)
                        scaleMasks_[static_cast<std::size_t>(j) * nx_ + i] &= static_cast<ScaleBits>(~(1 << s));
            };
            if (border > 0) {
                zeroBox(0, 0, nx_ - 1, border);                       // bottom
                zeroBox(0, ny_ - border - 1, nx_ - 1, ny_ - 1);       // top
                zeroBox(0, border, border, ny_ - border - 1);         // left
                zeroBox(nx_ - border - 1, border, nx_ - 1, ny_ - border - 1);  // right
            }
        }

        // blcDirty/trcDirty: bounding box of the (raw) mask.
        blc0_ = 0; blc1_ = 0; trc0_ = nx_ - 1; trc1_ = ny_ - 1;
        int xbeg = nx_ - 1, ybeg = ny_ - 1, xend = 0, yend = 0;
        bool any = false;
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i)
                if (mask_.at(static_cast<std::size_t>(j) * nx_ + i) > 0.000001) {
                    any = true;
                    xbeg = std::min(xbeg, i); ybeg = std::min(ybeg, j);
                    xend = std::max(xend, i); yend = std::max(yend, j);
                }
        if (any) { blc0_ = xbeg; blc1_ = ybeg; trc0_ = xend; trc1_ = yend; }

        // The peak search of scale s looks at the residual (*) scale s inside
        // [blc, trc] weighted by the scale mask, and zero elsewhere: only the
        // part of the box where the scale mask is nonzero can hold a nonzero
        // value.
        initScaleMaskBoxes_.assign(nInitScales_, Box{});
        for (int s = 0; s < nInitScales_; ++s) {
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

    // Sort the active scale set (CASA defineAspScales). itsUseZhang is false in
    // the gold path, so no scale rewriting is needed and the optimum used by the
    // next iteration is carried in the member variables set by getActiveSetAspen.
    void defineAspScales(std::vector<double>& scaleSizes) {
        std::sort(scaleSizes.begin(), scaleSizes.end());
    }

    void switchedToHogbom(bool runlong) {
        switchedToHogbom_ = true;
        if (fusedThreshold_ < 0) switchedToHogbom_ = false;  // user opted out
        nthHogbom_ += 1;
        numIterNoGoodAspen_.clear();
        numHogbomIter_ = 51;
        if (runlong) numHogbomIter_ = 510;
    }

    // maxDirtyConvInitScales: pick the strongest smoothed-residual peak across
    // the initial scales; renormalize for nonzero scale.
    void maxDirtyConvInitScales(double& strengthOptimum, int& optimumScale,
                                int& posI, int& posJ) {
        std::vector<double> maxima(nInitScales_, 0.0);
        std::vector<int> posMaxI(nInitScales_, 0), posMaxJ(nInitScales_, 0);

        // Scale 0 is a delta: dirty (*) scale_0 is the residual itself and needs
        // no transform (in Hogbom mode it is the only scale, so a Hogbom iteration
        // does no FFT at all). The others are convolved from the residual's
        // spectrum.
        if (nInitScales_ > 1) residualSpectrum();
        for (int s = 0; s < nInitScales_; ++s) {
            // CASA searches a copy of dirty (*) scale s that is zero outside
            // [blc, trc]; the scale mask box lies inside [blc, trc].
            const Box& box = initScaleMaskBoxes_[s];
            PeakSearch search(box, nx_, ny_, s);
            if (s == 0)
                for (int j = box.j0; j <= box.j1; ++j)
                    search.row(j, residual_ + static_cast<std::size_t>(j) * nx_, scaleMaskRow(j));
            else
                convolveInitScale(s, box.j0, box.j1, [&](int j, const double* row) { search.row(j, row, scaleMaskRow(j)); });
            search.result(maxima[s], posMaxI[s], posMaxJ[s]);
        }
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

        // With the peak below the threshold, the most significant
        // smoothed residual (|max| / noise of its scale) is cleaned next while
        // it reaches the significance limit.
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
                kTwoPi / (std::pow(1.0 / psfWidth_, 2) +
                          std::pow(1.0 / initScaleSizes_[optimumScale], 2)));
            if (normMethod_ == 2)
                strengthOptimum *= std::sqrt(kTwoPi * initScaleSizes_[optimumScale]);
            strengthOptimum /= normalization;
        }
    }

    // getActiveSetAspen: find the next Aspen and optimize its (amp, scale).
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
        if (optimumScale_ == 0) return {};  // 0 scale needs no optimization

        // CASA: itsRescale = |strengthOptimum / itsPsfWidth|; the optimizer
        // sees the rescaled amplitude x[0] = strength / rescale with variable
        // scales s = (|strength| / rescale, scaleSize) = (psfWidth, scaleSize).
        double rescale = std::fabs(strengthOptimum / psfWidth_);
        if (!(rescale > 0.0) || !std::isfinite(rescale)) rescale = 1.0;
        AspObjective<T> obj{residual_, psfSpectra_, padNx_, padNy_, nx_, ny_,
                            posI, posJ, 1.0 / rescale, fftThreads_, work_};
        std::vector<double> x = {strengthOptimum / rescale, initScaleSizes_[optimumScale]};
        std::vector<double> sc = {std::fabs(strengthOptimum) / rescale, initScaleSizes_[optimumScale]};
        asplbfgs::Options opt;  // m=1, maxits=5, eps*=1e-3 -> matches ALGLIB call
        const asplbfgs::Report fitReport = asplbfgs::minimize(
            x, sc, [&obj](const std::vector<double>& xx, std::vector<double>& gg) { return obj(xx, gg); },
            opt);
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
        // is cut back.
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

    // Peak |residual| over the scale-0 mask (itsInitScaleMasks[0]); the sum
    // of the squares of the same masked residual goes to sumSquares_. The
    // search starts from zero, so a pixel that is not a number is skipped.
    // The same pass also sums the squares of the residual over [blc, trc]
    // (bboxSumSquares_, for the RMS of the next iteration); the scale-0 mask
    // box lies inside [blc, trc].
    double peakResidualMasked() {
        double minVal = 0.0;
        double maxVal = 0.0;
        sumSquares_ = 0.0;
        bboxSumSquares_ = 0.0;
        // Outside its box the scale-0 mask is zero (and the residual finite).
        const Box& box = initScaleMaskBoxes_[0];
        for (int j = blc1_; j <= trc1_; ++j) {
            const bool inRows = (j >= box.j0 && j <= box.j1);
            const ScaleBits* bits = scaleMaskRow(j);
            for (int i = blc0_; i <= trc0_; ++i) {
                const double d = dirtyAt(i, j);
                bboxSumSquares_ += d * d;
                if (inRows && i >= box.i0 && i <= box.i1) {
                    const double v = d * weight(bits[i], 0);
                    sumSquares_ += v * v;
                    if (v > maxVal) maxVal = v;
                    if (v < minVal) minVal = v;
                }
            }
        }
        peakSigned_ = std::fabs(maxVal) >= std::fabs(minVal) ? maxVal : minVal;
        return std::max(std::fabs(maxVal), std::fabs(minVal));
    }

    // The record of a component (AspOptions::record_iteration_history).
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

    // -----------------------------------------------------------------------
    // The model update (AspMatrixCleaner::aspclean).
    // -----------------------------------------------------------------------
    int aspclean() {
        double totalFlux = 0.0;
        int converged = 0;
        int stopPointModeCounter = 0;
        double initRMSResidual = 1000.0;

        iteration_ = startingIter_;
        if (options_.record_iteration_history) {
            const Box& box = initScaleMaskBoxes_[0];
            for (int j = box.j0; j <= box.j1; ++j)
                for (int i = box.i0; i <= box.i1; ++i) nMasked_ += weight(scaleMaskRow(j)[i], 0) != 0.0;
        }
        if (options_.asp_residual_components) {
            // Residual-shaped components down to the threshold,
            // then the Asp iterations (from a new search of the residual).
            if (residualComponentPhase() == deconvolvers::STOP_DIVERGED) {
                stopCode_ = deconvolvers::STOP_DIVERGED;
                peakResidual_ = peakResidualMasked();
                return -3;
            }
            startingIter_ = iteration_;
            // The noise of the smoothed residuals, now that the sidelobes of
            // the emission cleaned are gone from outside the mask too.
            if (options_.asp_scale_significance) estimateScaleNoise();
            std::vector<double> scaleSizes = getActiveSetAspen();
            scaleSizes.push_back(0.0);
            defineAspScales(scaleSizes);
        }

        peakResidual_ = peakResidualMasked();

        const int num = std::max(1, (trc0_ - blc0_) * (trc1_ - blc1_));
        // The squares of the residual over [blc, trc] are summed by the last
        // peakResidualMasked(), on the residual the iteration starts from.
        auto rmsResidual = [&]() { return bboxSumSquares_ / num; };
        initRMSResidual = rmsResidual();

        auto clock = std::chrono::steady_clock::now();
        for (int ii = startingIter_; ii < maxNiter_; ++ii) {
            ++iteration_;
            lap(clock);
            const auto iterationStart = clock;
            const double rms = rmsResidual();

            // The scale of the component of this iteration (a delta while in
            // Hogbom mode). The same scale is used for the residual update
            // below, even if the Hogbom switch flips in between, so the model
            // and residual updates always describe the same component.
            double usedScale = switchedToHogbom_ ? 0.0 : optimumScaleSize_;
            timing_.t_bookkeeping += lap(clock);

            // hogbom-switch heuristics (norm method 1 only)
            if (normMethod_ == 1) {
                if (!switchedToHogbom_ &&
                    (std::abs(peakResidual_) < fusedThreshold_ ||
                     ((std::abs(strengthOptimum_) < (5e-4 * fusedThreshold_)) &&
                      (numNoChange_ >= 2)))) {
                    bool runlong = (initRMSResidual > rms && initRMSResidual / rms < 1.5);
                    switchedToHogbom(runlong);
                    timing_.n_switch_fused += switchedToHogbom_;
                    if (numNoChange_ >= 2) numNoChange_ = 0;
                }
                if (!switchedToHogbom_ && numNoChange_ >= 2) {
                    numNoChange_ = 0;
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

            // 0. below cycle threshold
            bool significantScale = false;
            if (options_.asp_scale_significance && std::abs(peakResidual_) < computeThreshold() &&
                !noiseScale_.empty()) {
                // Before stopping, search every scale of the current
                // residual; go on while a smoothed residual is significant.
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
            // Divergence test shared with the other deconvolvers, on the
            // masked residual of the threshold test. It replaces the
            // "5. Diverging" guard of AspMatrixCleaner in CASA 6.7.5.18 and
            // LibRA (main at fc54ee25, AspMatrixCleaner.cc L515-518). Its fixed
            // factor 1.5 stops healthy Asp model updates, and its running
            // minimum starts at 1000, so a plane with a peak above 1500
            // stopped at once. casa master has dropped the running minimum
            // and keeps the two factor 1.5 tests against the starting peak.
            if (stopTest_.check_divergence(std::abs(peakResidual_), sumSquares_,
                                           divergence_) != deconvolvers::STOP_NONE) {
                converged = -3;
                stopCode_ = deconvolvers::STOP_DIVERGED;
                switchedToHogbom_ = false;
                break;
            }
            // 1. optimum strength below threshold
            if (std::abs(strengthOptimum_) < (1e-6 * fusedThreshold_)) {
                converged = 1;
                stopCode_ = deconvolvers::STOP_ALGORITHM;
                switchedToHogbom_ = false;
                break;
            }
            // 2. negative on largest scale
            if ((nInitScales_ > 1) && stopAtLargeScaleNegative_ &&
                optimumScale_ == (nInitScales_ - 1) && strengthOptimum_ < 0.0) {
                converged = -2;
                stopCode_ = deconvolvers::STOP_ALGORITHM;
                break;
            }
            // 3. stop-point mode
            if (stopPointMode_ > 0) {
                stopPointModeCounter = (optimumScale_ == 0) ? stopPointModeCounter + 1 : 0;
                if (stopPointModeCounter >= stopPointMode_) {
                    didStopPointMode_ = true;
                    converged = -1;
                    stopCode_ = deconvolvers::STOP_ALGORITHM;
                    break;
                }
            }
            // --- update model and residual with the optimum scale ---
            // The residual loses the exact linear convolution of the component
            // with the image-sized PSF (see setup()), so residual == dirty -
            // model (*) psf holds on the whole image, as for the Hogbom kernels.
            const double iterationGain = (significantScale && options_.asp_significance_gain > 0.0)
                                             ? options_.asp_significance_gain : gain_;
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
            if (usedScale == 0.0) {
                // A point component: the shifted PSF, no transform needed.
                modelAdd(posOptI_, posOptJ_, scaleFactor);
                const int di = nx_ / 2 - posOptI_, dj = ny_ / 2 - posOptJ_;
                const int i0 = std::max(0, -di), i1 = std::min(nx_, nx_ - di);
                const int j0 = std::max(0, -dj), j1 = std::min(ny_, ny_ - dj);
                for (int j = j0; j < j1; ++j) {
                    const T* prow = psf_ + static_cast<std::size_t>(j + dj) * nx_;
                    for (int i = i0; i < i1; ++i)
                        dirtySet(i, j, dirtyAt(i, j) - scaleFactor * static_cast<double>(astroviper::scalar_load(prow, i + di)));
                }
                timing_.t_update_point += lap(clock);
                timing_.n_point_components += 1;
            } else {
                // The scale image (CASA makeScaleImage: the Gaussian centred on
                // the component over the whole image) is separable: its
                // spectrum on the padded grid is the outer product of two 1-D
                // transforms of its (image-sized) row and column profiles.
                const std::vector<double> rx = gaussian_profile(nx_, posOptI_, usedScale, 0, nx_ - 1);
                const std::vector<double> ry = gaussian_profile(ny_, posOptJ_, usedScale, 0, ny_ - 1);
                std::vector<double> gx(padNx_, 0.0), gy(padNy_, 0.0);
                std::copy(rx.begin(), rx.end(), gx.begin());
                std::copy(ry.begin(), ry.end(), gy.begin());
                const std::vector<cd> X = astroviper::fft::rfft1d_half(gx, 1);
                const std::vector<cd> Y = astroviper::fft::fft1d_forward(gy, 1);
                const double norm = 1.0 / (kSqrtTwoPi * usedScale);
                componentFlux = scaleFactor * norm * std::accumulate(rx.begin(), rx.end(), 0.0) *
                                std::accumulate(ry.begin(), ry.end(), 0.0);
                const int hx = padNx_ / 2 + 1;
                const cd* psfFT = psfOnPaddedGrid();
                work_.resize(static_cast<std::size_t>(hx) * ny_);
                astroviper::fft::irfft_columns(hx, padNy_, 0, ny_, work_.data(), fftThreads_.get(), [&](int kx, int ky) {
                    return mul(mul(norm * Y[ky], X[kx]), psfFT[static_cast<std::size_t>(ky) * hx + kx]);
                });
                inverseRows(padNx_, padNy_, ny_, [&](int j, const double* conv) {
                    const double gyj = norm * ry[static_cast<std::size_t>(j)];
                    for (int i = 0; i < nx_; ++i) {
                        modelAdd(i, j, scaleFactor * (gyj * rx[static_cast<std::size_t>(i)]));
                        dirtySet(i, j, dirtyAt(i, j) - scaleFactor * conv[i]);
                    }
                });
                timing_.t_update_scale += lap(clock);
                timing_.n_scale_components += 1;
            }

            // update peak residual
            prevPeakResidual_ = peakResidual_;
            peakResidual_ = peakResidualMasked();
            recordComponent(peakBefore, maskedRms(), posOptI_, posOptJ_, usedScale, componentFlux);
            timing_.t_bookkeeping += lap(clock);
            const double noChange = options_.asp_no_change_tolerance > 0.0
                                        ? options_.asp_no_change_tolerance * std::fabs(prevPeakResidual_)
                                        : 1e-4;
            if (!switchedToHogbom_ && std::fabs(peakResidual_ - prevPeakResidual_) < noChange)
                numNoChange_ += 1;

            // Hogbom bookkeeping: count down, then return to Asp.
            if (switchedToHogbom_) {
                if (numHogbomIter_ == 0) {
                    switchedToHogbom_ = false;
                    // CASA and LibRA end the model update here unless the
                    // RMS has fallen, by less than a factor 1.5, since its
                    // start: the residual their model update works on drifts
                    // from the true one. The residual here is the exact one
                    // (see setup()), so by default the model update goes on
                    // to its threshold, its iteration limit or the divergence
                    // test, which takes fewer imaging cycles.
                    if (stopAfterHogbomRun_ &&
                        !(initRMSResidual > rms && initRMSResidual / rms < 1.5)) {
                        converged = 1;
                        stopCode_ = deconvolvers::STOP_ALGORITHM;
                        break;
                    }
                } else {
                    numHogbomIter_ -= 1;
                }
            }

            // find the next Aspen
            std::vector<double> tempScaleSizes = getActiveSetAspen();
            tempScaleSizes.push_back(0.0);
            defineAspScales(tempScaleSizes);
            if (significantScale) {
                timing_.n_significance_components += 1;
                timing_.t_significance += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - iterationStart).count();
            }
        }

        // No stop test fired: the iteration limit is spent (or was 0).
        if (!converged && maxNiter_ > startingIter_) stopCode_ = deconvolvers::STOP_MAX_ITER;
        if (!converged && verbose_)
            std::fprintf(stderr, "[aspclean] failed to reach stopping threshold\n");
        return converged;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------

void convolve_centered(const double* a, const double* b, int nx, int ny,
                       double* out) {
    std::vector<cd> fa = astroviper::fft::rfft2_forward(a, nx, ny, 1);
    std::vector<cd> fb = astroviper::fft::rfft2_forward(b, nx, ny, 1);
    std::vector<double> res;
    conv_from_spectra(fa, fb, nx, ny, res);
    for (std::size_t i = 0; i < res.size(); ++i) astroviper::scalar_store(out, i, res[i]);
}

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
// Plane / cube drivers
// ---------------------------------------------------------------------------

namespace {

void check_controls(double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                    int asp_scale_normalization_method, double asp_min_mask_coverage) {
    if (asp_psf_width != -1.0 && !(std::isfinite(asp_psf_width) && asp_psf_width > 0.0))
        throw std::invalid_argument("asp_psf_width must be positive, or -1 to estimate it");
    if (asp_largest_scale < -1)
        throw std::invalid_argument(
            "asp_largest_scale must be at least 0, or -1 for the default scales");
    if (asp_stop_point_mode == 0 || asp_stop_point_mode < -1)
        throw std::invalid_argument("asp_stop_point_mode must be positive, or -1 to disable it");
    if (asp_scale_normalization_method != 1 && asp_scale_normalization_method != 2)
        throw std::invalid_argument("asp_scale_normalization_method must be 1 or 2");
    if (!(asp_min_mask_coverage >= 0.0 && asp_min_mask_coverage < 1.0))
        throw std::invalid_argument("asp_min_mask_coverage must be at least 0 and below 1");
}

// Cleans one plane. `shared`: the spectra of `psf` that other planes use too, or
// nullptr for a plane that makes its own.
template <typename T>
AspResult clean_plane(T* residual, T* model, const T* psf, const CleanMask<T>& mask,
                      PsfSpectra<T>* shared, int nx, int ny, double gain, double threshold_per_cycle,
                      int max_iter_per_cycle_updated, double asp_fused_threshold,
                      double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                      int asp_scale_normalization_method, bool asp_stop_after_hogbom_run,
                      bool verbose,
                      const deconvolvers::DivergenceControl<double>& divergence,
                      const FftThreads& fft_threads, const AspOptions& options) {
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    astroviper::give_back_free_memory(n * sizeof(cd));  // of the steps before, for the arrays of the plane
    const NonFiniteOutside<T> outside(residual, mask, n);
    const PlaneInputs<T> inputs(psf, mask, residual, model, n);
    if (inputs.psf() != psf) shared = nullptr;
    PsfSpectra<T> own(inputs.psf(), nx, ny);
    Cleaner<T> cleaner(residual, model, inputs.psf(), inputs.mask(), nx, ny, shared != nullptr ? *shared : own, gain,
                       threshold_per_cycle, max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                       asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                       asp_stop_after_hogbom_run, verbose, divergence, fft_threads, options);
    return cleaner.run();
}

}  // namespace

template <typename T>
AspResult aspclean_plane(T* residual, T* model, const T* psf, const CleanMask<T>& mask,
                         int nx, int ny, double gain, double threshold_per_cycle,
                         int max_iter_per_cycle_updated, double asp_fused_threshold,
                         double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                         int asp_scale_normalization_method, bool asp_stop_after_hogbom_run,
                         bool verbose,
                         const deconvolvers::DivergenceControl<double>& divergence,
                         int processing_function_threads, const AspOptions& options) {
    check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                   asp_scale_normalization_method, options.asp_min_mask_coverage);
    return clean_plane<T>(residual, model, psf, mask, nullptr, nx, ny, gain, threshold_per_cycle,
                          max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                          asp_largest_scale, asp_stop_point_mode, asp_scale_normalization_method,
                          asp_stop_after_hogbom_run, verbose, divergence,
                          FftThreads{std::max(1, processing_function_threads), nullptr}, options);
}

template <typename T>
void aspclean_cube(T* residual, T* model, const T* psf, const CleanMask<T>& mask, int nt,
                   int nf, int np_img, int np_psf, int nx, int ny, double gain,
                   const double* threshold_per_cycle,
                   const int* max_iter_per_cycle_updated, const bool* threshold_reached,
                   double asp_fused_threshold,
                   double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                   int asp_scale_normalization_method, bool asp_stop_after_hogbom_run,
                   int processing_function_threads, int n_planes_at_once,
                   const deconvolvers::DivergenceControl<double>& divergence,
                   AspResult* results, const AspOptions& options) {
    check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                   asp_scale_normalization_method, options.asp_min_mask_coverage);
    const int nplanes = nt * nf * np_img;
    if (nplanes <= 0) return;
    const std::size_t plane = static_cast<std::size_t>(ny) * nx;

    // At most n_planes_at_once planes run concurrently, one per worker
    // thread; the transforms of each plane share all processing_function_threads
    // with the planes still running, so threads beyond the workers, and those
    // of workers that have run out of planes, go to the planes left.
    const int nthreads = astroviper::thread_count(std::min(processing_function_threads, n_planes_at_once), nplanes);
    std::atomic<int> active(nthreads);
    const FftThreads fft_threads{std::max(1, processing_function_threads), &active};

    const std::size_t npsf = plane * nt * nf * np_psf, nimg = plane * nplanes;
    CubePsfSpectra<T> spectra(psf, nt, nf, np_img, np_psf, nx, ny,
                              overlap(psf, npsf, residual, nimg) || overlap(psf, npsf, model, nimg));

    std::atomic<int> next(0);
    auto worker = [&]() {
        int p;
        while ((p = next.fetch_add(1)) < nplanes) {
            const int tt = p / (nf * np_img);
            const int nn = (p / np_img) % nf;
            const int pp = p % np_img;
            const int pidx = (np_psf == 1) ? 0 : pp;
            const std::size_t img_off =
                ((static_cast<std::size_t>(tt) * nf + nn) * np_img + pp) * plane;
            const std::size_t psf_off =
                ((static_cast<std::size_t>(tt) * nf + nn) * np_psf + pidx) * plane;
            // Iteration control is independent per plane: each (t, f, p)
            // plane uses its own threshold and iteration limit.
            AspOptions of_plane = options;
            of_plane.threshold_reached = threshold_reached != nullptr && threshold_reached[p];
            results[p] = clean_plane<T>(residual + img_off, model + img_off,
                                           psf + psf_off, mask.plane(img_off), spectra.of(p), nx, ny, gain,
                                           astroviper::scalar_load(threshold_per_cycle, p), astroviper::scalar_load(max_iter_per_cycle_updated, p),
                                           asp_fused_threshold, asp_psf_width, asp_largest_scale,
                                           asp_stop_point_mode, asp_scale_normalization_method,
                                           asp_stop_after_hogbom_run, false, divergence,
                                           fft_threads, of_plane);
            spectra.done(p);
        }
        active.fetch_sub(1, std::memory_order_relaxed);
    };

    astroviper::run_threads(nthreads, [&](int) { worker(); });
}

// Explicit instantiations for float and double image buffers.
template double psf_gaussian_width<float>(const float*, int, int);
template double psf_gaussian_width<double>(const double*, int, int);
template AspResult aspclean_plane<float>(float*, float*, const float*, const CleanMask<float>&,
                                         int, int, double, double, int, double,
                                         double, int, int, int, bool, bool,
                                         const deconvolvers::DivergenceControl<double>&, int,
                                         const AspOptions&);
template AspResult aspclean_plane<double>(double*, double*, const double*, const CleanMask<double>&,
                                          int, int, double, double, int, double,
                                          double, int, int, int, bool, bool,
                                          const deconvolvers::DivergenceControl<double>&, int,
                                          const AspOptions&);
template void aspclean_cube<float>(float*, float*, const float*, const CleanMask<float>&, int,
                                   int, int, int, int, int, double, const double*,
                                   const int*, const bool*, double, double, int, int, int, bool, int, int,
                                   const deconvolvers::DivergenceControl<double>&,
                                   AspResult*, const AspOptions&);
template void aspclean_cube<double>(double*, double*, const double*, const CleanMask<double>&,
                                    int, int, int, int, int, int, double,
                                    const double*, const int*, const bool*, double, double, int,
                                    int, int, bool, int, int,
                                    const deconvolvers::DivergenceControl<double>&,
                                    AspResult*, const AspOptions&);

}  // namespace aspclean
