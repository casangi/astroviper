#pragma once

// Multi-Term Multi-Frequency Synthesis (MTMFS) CLEAN -- stateless kernel.
//
// The model update behind CASA tclean's `deconvolver='mtmfs'`
// (SDAlgorithmMSMFS driving MultiTermMatrixCleaner::mtclean), ported from
// CASA's casacore-free stdcleaner/StdMultiTermCleaner and exposed as free
// functions in the style of deconvolvers/hogbom (hclean::clean).
//
// There is no engine object. Each function takes every input it needs,
// allocates its own derived working memory for the duration of the call, and
// frees it on return. Only what prepare_psf() makes of a PSF is an object: its
// caller holds it for several calls. Concurrent calls on distinct buffers are
// safe.
//
// Memory contract (processing_functions/AGENTS.md): residual, model, PSF and
// mask are caller-owned. The kernel never copies them. Residual and model are
// updated in place; PSF and mask are read-only. No caller pointer is retained
// after return. For n Taylor terms, s scales and images of N pixels of b bytes
// it needs at most (n s + n + max(s, 2)) b N bytes, for one term at least
// 4.5 b N, and the PSF convolved with the scales: the arrays of a search have
// only the pixels at which its scale may be found, and the spectra are made
// where they are used and freed there. Without a mask_threshold it needs s b N
// bytes more for the weights. Each contiguous run of selected pixels in a row
// needs two integers and one offset (16 bytes on a 64-bit host), with one
// extra entry per search. A prepared PSF has 2 n - 1 + s spectra of b N bytes.
//
// Layout: row-major (ny, nx), pixel (ix, iy) at iy*nx + ix. Taylor stacks
// are (nterms, ny, nx); the PSF stack is (2*nterms-1, ny, nx). The spatial
// planes are contiguous. The distance of the terms may exceed ny*nx
// (TermStrides), so that the stacks of a polarization are slices of larger
// images.

#include <cstddef>
#include <memory>
#include <vector>

#include "../../include/clean_mask.hpp"
#include "../../include/plane_stop_test.hpp"

namespace mtmfs {

// The stop codes shared by the deconvolvers (plane_stop_test.hpp). Nothing
// left to clean in the search region counts as kStopThreshold.
enum StopCode : int {
    kStopNone = deconvolvers::STOP_NONE,
    kStopMaxIter = deconvolvers::STOP_MAX_ITER,
    kStopThreshold = deconvolvers::STOP_THRESHOLD,
    kStopDiverged = deconvolvers::STOP_DIVERGED,
};

constexpr int kSingularHessian = -2;
constexpr int kMaxTaylorTerms = 4;

// The distance of the Taylor terms of each stack in values, at least ny * nx;
// 0 stands for ny * nx.
struct TermStrides {
    std::ptrdiff_t residual = 0, model = 0, psf = 0;
};

template <typename T>
struct CleanResult {
    int iterations = 0;
    int stop_code = kStopNone;
    T peak_residual = 0;
    T model_flux = 0;
    int psf_support = 0;
    float small_scale_bias = 0.0f;
    std::vector<float> scales;
    std::vector<double> hessian;
    std::vector<double> inverse_hessian;
    std::vector<double> hessian_condition_number;
    // Components of scale 0 (points) and of a larger scale.
    int n_point_components = 0;
    int n_scale_components = 0;
    // The record of every component (record_iteration_history): the signed
    // peak of the Taylor-0 residual in the mask before it (as the threshold
    // test sees it), the RMS of that residual in the mask after it, its pixel
    // (row, column), its scale in pixels and its Taylor-0 flux. With all_terms
    // the peak, the RMS and peak_residual are those of the size.
    std::vector<double> history_peak, history_rms, history_l, history_m, history_scale,
        history_flux;
};

// Empty -> {0}; otherwise 0 must be present and is the smallest effective
// scale. Sorted ascending and unique; sizes larger than half the image are
// dropped (MultiTermMatrixCleaner::verifyScaleSizes).
std::vector<float> effective_scales(const std::vector<float>& scales, int nx, int ny);

// SDAlgorithmMSMFS::initializeDeconvolver: clamp to [-1, 1].
float clamp_small_scale_bias(float bias);

// Per-scale Taylor Hessians and inverses. `scales` is replaced by the
// effective list. hessian / inverse_hessian are (nscales, nterms, nterms)
// row-major. Returns 0 or kSingularHessian.
template <typename T>
int taylor_hessian(const T* psf, int nterms, int nx, int ny, std::vector<float>& scales,
                   float small_scale_bias, std::vector<double>& hessian,
                   std::vector<double>& inverse_hessian,
                   std::vector<double>& hessian_condition_number, int& psf_support,
                   std::ptrdiff_t psf_term_stride = 0);

// What a model update makes of a PSF and of the scales, for several of them with one PSF: the
// Hessians, and the PSF convolved with each pair of scales that they need, which is the largest part
// of their work and of their memory (mt_psf_responses.hpp). It holds no pointer to the PSF.
template <typename T>
class PsfResponses;

// With `earlier`, which is no longer needed and fits (the same type, terms, pixels and scales), its
// memory and scales are used again.
template <typename T>
std::shared_ptr<PsfResponses<T>> prepare_psf(const T* psf, int nterms, int nx, int ny, const std::vector<float>& scales,
                                             int processing_function_threads, std::ptrdiff_t psf_term_stride = 0,
                                             std::shared_ptr<PsfResponses<T>> earlier = nullptr);

// One MTMFS model update in place (MultiTermMatrixCleaner::mtclean).
//   residual : (nterms, ny, nx) in/out
//   model    : (nterms, ny, nx) in/out
//   psf      : (2*nterms-1, ny, nx) read-only; or none, with `prepared`, that of prepare_psf() for the
//              same images and scales: for one call at a time, and only without update_residual
//   mask     : (ny, nx) read-only, or none
//   gain <= 0 selects casacore adaptive gain
//   mask_threshold > 0 binarises the scale-convolved mask at 0.1 (CASA)
//   divergence: the divergence test shared with the other deconvolvers
//   (plane_stop_test.hpp); stops with kStopDiverged
//   processing_function_threads: the most threads of each FFT (fft.hpp), and of what follows a
//   component; a count below 1 runs one
//   all_terms: the threshold and divergence tests take the size sqrt(R^T H^-1 R) of the residual R
//   of all Taylor terms at a pixel, the root of its score for scale 0, and not the Taylor-0 residual
//   update_residual: the residual after the call is that after the components: minus their convolution
//   with the PSF, which is 0 beyond its end. Without it the residual, and peak_residual, stay those of
//   the start; this saves about half of the FFTs for a caller that subtracts the components itself
template <typename T>
CleanResult<T> clean(T* residual, T* model, const T* psf, const deconvolvers::CleanMask<T>& mask, int nterms,
                     int nx, int ny,
                     const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated, T gain,
                     T threshold_per_cycle, T mask_threshold,
                     const deconvolvers::DivergenceControl<T>& divergence, TermStrides strides = {},
                     bool record_iteration_history = false, int processing_function_threads = 1,
                     bool all_terms = false, bool update_residual = true, PsfResponses<T>* prepared = nullptr);

// residual[t1] = sum_t2 inverse_hessian[t1, t2] * residual[t2] in place
// (MultiTermMatrixCleaner::computeprincipalsolution). inverse_hessian is
// nterms x nterms row-major (the delta-function scale inverse).
template <typename T>
void principal_solution(T* residual, const double* inverse_hessian, int nterms, int nx, int ny);

extern template int taylor_hessian<float>(const float*, int, int, int, std::vector<float>&, float,
                                          std::vector<double>&, std::vector<double>&,
                                          std::vector<double>&, int&, std::ptrdiff_t);
extern template int taylor_hessian<double>(const double*, int, int, int, std::vector<float>&, float,
                                           std::vector<double>&, std::vector<double>&,
                                           std::vector<double>&, int&, std::ptrdiff_t);
extern template CleanResult<float> clean<float>(float*, float*, const float*,
                                                const deconvolvers::CleanMask<float>&, int, int, int,
                                                const std::vector<float>&, float, int, float, float, float,
                                                const deconvolvers::DivergenceControl<float>&, TermStrides, bool,
                                                int, bool, bool, PsfResponses<float>*);
extern template CleanResult<double> clean<double>(double*, double*, const double*,
                                                const deconvolvers::CleanMask<double>&, int, int, int,
                                                  const std::vector<float>&, float, int, double, double, double,
                                                  const deconvolvers::DivergenceControl<double>&, TermStrides, bool,
                                                  int, bool, bool, PsfResponses<double>*);
extern template std::shared_ptr<PsfResponses<float>> prepare_psf<float>(const float*, int, int, int,
                                                                        const std::vector<float>&, int, std::ptrdiff_t,
                                                                        std::shared_ptr<PsfResponses<float>>);
extern template std::shared_ptr<PsfResponses<double>> prepare_psf<double>(const double*, int, int, int,
                                                                          const std::vector<float>&, int, std::ptrdiff_t,
                                                                          std::shared_ptr<PsfResponses<double>>);
extern template void principal_solution<float>(float*, const double*, int, int, int);
extern template void principal_solution<double>(double*, const double*, int, int, int);

}  // namespace mtmfs
