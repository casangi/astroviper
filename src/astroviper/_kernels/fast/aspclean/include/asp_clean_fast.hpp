#pragma once

// The fast CPU Asp (Coral) model update (asp_clean_fast.cpp): the entry points
// of the reference's asp_clean.hpp (at e0c0d126, read from the reference's
// include directory), in namespace aspclean_fast, with the same arguments,
// results (aspclean::AspResult), options (aspclean::AspOptions) and
// exceptions, and outputs of the same bits.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>

#include "asp_clean.hpp"

namespace aspclean_fast {

using aspclean::AspOptions;
using aspclean::AspResult;

// A read-only array of T at any address (Dask can hand a worker an array at
// any byte offset of a frame it received, and reading a T through a
// misaligned T* is undefined): each item is read with std::memcpy, which
// compiles to a plain load. Null for an absent array (no mask).
template <typename T>
struct Unaligned {
    const unsigned char* bytes = nullptr;

    T operator[](std::size_t k) const {
        T v;
        std::memcpy(&v, bytes + k * sizeof(T), sizeof(T));
        return v;
    }
    // The array from item k on (null stays null).
    Unaligned at(std::size_t k) const { return {bytes ? bytes + k * sizeof(T) : nullptr}; }
    explicit operator bool() const { return bytes != nullptr; }
};

// The reference's checks of the controls (check_controls of asp_clean.cpp):
// std::invalid_argument, with its messages.
void check_controls(double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                    int asp_scale_normalization_method, double asp_min_mask_coverage);

// Whether a call must run the reference instead: its PSF or its model holds a
// value that is not finite or of magnitude 2^64 or more, or its residual holds
// one of magnitude 2^64 or more, or one that is not finite where the reference
// searches (where the mask is above 0.99, or anywhere without a mask; the
// reference sets such a value aside elsewhere). On a value that is not finite,
// pocketfft's SIMD lanes (this module's transforms) and its scalar path (the
// reference's, on the odd last line of each thread's share) can give a NaN
// another sign bit or payload, and so can two compilations of one sum: IEEE
// 754 leaves open which NaN an operation on two NaNs returns. Below 2^64 the
// transforms of the PSF and of the residual cannot overflow. A declined call
// has the reference's bits by construction, at its own thread count. `n` items
// in the residual, the model and the mask (when given), `npsf` in the PSF;
// `threads` share the scan.
template <typename T>
bool needs_reference(Unaligned<T> residual, Unaligned<T> model, Unaligned<T> psf, Unaligned<T> mask,
                     std::size_t n, std::size_t npsf, int threads);

// needs_reference of each plane of a cube (nt x nf x np_img planes of `plane`
// items, with nt x nf x np_psf PSF planes): declined[p] is 1 for a plane that
// needs the reference, else 0; returns their number. Each PSF plane is
// scanned once.
template <typename T>
int planes_needing_reference(Unaligned<T> residual, Unaligned<T> model, Unaligned<T> psf, Unaligned<T> mask, int nt,
                             int nf, int np_img, int np_psf, std::size_t plane, int threads, unsigned char* declined);

// The planes of a cube that the reference cleans. The cube's workers, as many
// as the reference's driver starts, take the planes in its order; a declined
// plane p goes to run(p, threads): the reference on that plane alone, its
// transforms on `threads` threads (the share the reference's driver gives a
// plane at that point), which returns the plane's result. The other planes
// keep their bits, which depend on no other plane and no thread count.
struct ReferencePlanes {
    const unsigned char* declined = nullptr;  // a flag per plane; null: none
    std::function<AspResult(int plane, int threads)> run;
};

template <typename T>
AspResult aspclean_plane(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nx, int ny, double gain,
                         double threshold_per_cycle, int max_iter_per_cycle_updated, double asp_fused_threshold,
                         double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                         int asp_scale_normalization_method, bool asp_stop_after_hogbom_run, bool verbose,
                         const deconvolvers::DivergenceControl<double>& divergence, int fft_threads = 1,
                         const AspOptions& options = AspOptions{});

template <typename T>
void aspclean_cube(T* residual, T* model, Unaligned<T> psf, Unaligned<T> mask, int nt, int nf, int np_img,
                   int np_psf, int nx, int ny, double gain, const double* threshold_per_cycle,
                   const int* max_iter_per_cycle_updated, double asp_fused_threshold, double asp_psf_width,
                   int asp_largest_scale, int asp_stop_point_mode, int asp_scale_normalization_method,
                   bool asp_stop_after_hogbom_run, int processing_function_threads,
                   const deconvolvers::DivergenceControl<double>& divergence, AspResult* results,
                   const AspOptions& options = AspOptions{}, const ReferencePlanes& reference = {});

// ---------------------------------------------------------------------------
// Lane U1, tests only. The box pass of a Hogbom-mode iteration hands the
// divergence test a sum of squares with a radius (asp_clean_fast.cpp); these
// let the tests force its fallbacks and count what a call did: bind's test
// option _force (fast/aspclean/__init__.py; impl("asp", entry, "fast",
// _force={...})) and the private entry _aspclean_fast_ext._with_force, which
// also returns the counts. No environment variable.
// ---------------------------------------------------------------------------
struct CertifiedForce {
    double radius_scale = 1.0;   // every box pass's radius times this (>= 1)
    std::int64_t replay_at = 0;  // the k-th decision on a box pass's sum replays the plane (0: never)
    bool snapshot_fails = false; // a plane's replay snapshot is not allocated (as when memory runs out)
    bool byte_mask = true;       // the box pass reads the scale-0 mask as bytes where they stand for it (false: doubles)
};

struct CertifiedStats {
    std::atomic<std::int64_t> planes{0};             // planes the fast cleaner ran
    std::atomic<std::int64_t> certified_planes{0};   // of them, with the box pass
    std::atomic<std::int64_t> byte_mask_planes{0};   // of them, whose box passes read the scale-0 mask as bytes
    std::atomic<std::int64_t> snapshots{0};          // replay snapshots taken
    std::atomic<std::size_t> live_snapshot_bytes{0};
    std::atomic<std::size_t> peak_snapshot_bytes{0};
    std::atomic<std::int64_t> box_passes{0};         // box passes made
    std::atomic<std::int64_t> cached_searches{0};    // scale-0 searches served by a box pass
    std::atomic<std::int64_t> restores{0};           // serial loops run again to make the sums exact (all)
    std::atomic<std::int64_t> inexact_decisions{0};  // divergence decisions on a box pass's sum
    std::atomic<std::int64_t> resolved{0};           // of them, sent to the serial sum, once it is made (some replay)
    std::atomic<std::int64_t> resolve_restores{0};   // of the restores, those made for them (one each)
    std::atomic<std::int64_t> replays{0};            // planes run again without the box pass
};

struct CertifiedCall {
    CertifiedForce force;
    CertifiedStats stats;
};

// The calling thread's call (null: none); a scope sets it for the calls the
// thread makes while it lives (the cube driver carries it to its workers).
CertifiedCall* certified_call();
class CertifiedCallScope {
public:
    explicit CertifiedCallScope(CertifiedCall* call);
    ~CertifiedCallScope();
    CertifiedCallScope(const CertifiedCallScope&) = delete;
    CertifiedCallScope& operator=(const CertifiedCallScope&) = delete;

private:
    CertifiedCall* previous_;
};

// The box pass on given values beside the reference's serial lines on them
// (_aspclean_fast_ext._pass_check, T5u). box and bbox are {i0, j0, i1, j1}; useBytes: the box pass
// reads the mask as bytes (U1.2).
struct PassCheck {
    double peak = 0.0, peak_signed = 0.0, search = 0.0;
    int search_i = 0, search_j = 0;
    double sum = 0.0, radius = 0.0, terms = 0.0;
    double serial_peak = 0.0, serial_peak_signed = 0.0, serial_sum = 0.0, serial_bbox_sum = 0.0, serial_search = 0.0;
    int serial_search_i = 0, serial_search_j = 0;
};

template <typename T>
PassCheck pass_check(const T* residual, const double* mask0, int nx, int ny, const int box[4], const int bbox[4],
                     int threads, bool useBytes = false);

}  // namespace aspclean_fast
