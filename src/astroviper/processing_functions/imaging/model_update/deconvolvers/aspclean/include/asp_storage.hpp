#pragma once

// What the Asp (Coral) cleaners hold beside the caller's arrays, each in its smallest
// form: the masks of the initial scales as bits, the spectra of the PSF shared by the
// planes that have the same one, and copies only where the model update would change what
// it reads. The fast cleaner (astroviper._kernels.fast.aspclean) uses this header too.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "asp_clean.hpp"
#include "fft_passes.hpp"
#include "scalar_buffer.hpp"
#include "work_buffer.hpp"

namespace aspclean {

using cd = std::complex<double>;
using astroviper::Buf;

// A pixel belongs to the search region where the mask is above this value.
constexpr double kMaskThreshold = 0.99;

// Inclusive pixel box [i0, i1] x [j0, j1]; empty when i1 < i0.
struct Box {
    int i0 = 0, j0 = 0, i1 = -1, j1 = -1;
};

// The masks of the initial scales at a pixel: bit s is set where the mask of scale s
// is 1.
using ScaleBits = unsigned char;
inline double weight(ScaleBits bits, int s) { return (bits >> s) & 1 ? 1.0 : 0.0; }

// Smallest FFT length >= n that pocketfft transforms fast (2, 3, 5, 7, 11).
inline int good_fft_size(int n) {
    return static_cast<int>(pocketfft::detail::util::good_size_cmplx(static_cast<std::size_t>(std::max(n, 1))));
}

// Threads of the 2-D transforms of a plane: `total` shared evenly by the
// planes still being cleaned (`active`; none for a plane cleaned alone), so
// the planes that run longest get the threads of those that have finished.
struct FftThreads {
    int total = 1;
    const std::atomic<int>* active = nullptr;

    int get() const {
        const int n = active ? std::max(1, active->load(std::memory_order_relaxed)) : 1;
        return std::max(1, total / n);
    }
};

// Whether the n values at a and the m values at b share memory (none for a null pointer).
template <typename A, typename B>
bool overlap(const A* a, std::size_t n, const B* b, std::size_t m) {
    const std::less<const void*> before;
    return a != nullptr && b != nullptr && before(a, b + m) && before(b, a + n);
}
template <typename T>
bool overlap(const CleanMask<T>& mask, std::size_t n, const T* b, std::size_t m) {
    return overlap(mask.values, n, b, m) || overlap(mask.flags, n, b, m);
}

// The half spectra of a PSF on the grids of the convolutions, each made once
// for all the planes that are cleaned with the PSF.
//
// The spectrum on an lx x ly grid is that of the PSF at offsets
// |d| <= (lx - 1) / 2 along x (and (ly - 1) / 2 along y) from its centre
// (nx/2, ny/2), zero beyond the PSF image, offset d at grid index d mod lx. A
// box of bx <= (lx + 1) / 2 pixels at grid indices [0, bx) then convolves with
// the PSF without wrap-around onto [0, bx): every product lands at an index in
// [-(lx - 1) / 2, bx - 1 + (lx - 1) / 2], which is never [0, bx) shifted by a
// multiple of lx. On the padded grid of the residual update, 1.5 times the
// image or more, it is the whole PSF. The spectrum depends on the grid only,
// so one serves every box size (and Aspen scale) that maps to the same FFT
// lengths.
//
// A spectrum lives as long as a plane holds it. Those that the fits of the Aspens
// use are kept for the next fit while they take at most half the memory of the padded
// one together. The oldest give way before a new one is made, so the spectra of the
// fits of a plane never need more than the padded one, with what malloc keeps of them.
using Spectrum = std::shared_ptr<const Buf<cd>>;

template <typename T>
class PsfSpectra {
public:
    PsfSpectra(const T* psf, int nx, int ny)
        : psf_(psf), nx_(nx), ny_(ny), keptLimit_((padded(nx) / 2 + 1) * static_cast<std::size_t>(padded(ny)) / 2) {}

    // Length of the padded grid of the residual update along an axis of n pixels.
    static int padded(int n) { return good_fft_size((3 * n + 1) / 2); }

    Spectrum on_grid(int lx, int ly, int threads) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(made_, [](const Entry& entry) { return entry.spectrum.expired(); });
        for (const Entry& entry : made_)
            if (entry.lx == lx && entry.ly == ly)
                if (Spectrum spectrum = entry.spectrum.lock()) return spectrum;
        const int hx = lx / 2 + 1;
        const std::size_t size = static_cast<std::size_t>(hx) * ly;
        const std::size_t together = keptSize_ + size;
        for (; !kept_.empty() && keptSize_ + size > keptLimit_; kept_.pop_front()) keptSize_ -= kept_.front()->size();
        if (together > 2 * keptLimit_) astroviper::give_back_free_memory(size * sizeof(cd));  // of the old ones
        auto spectrum = std::make_shared<Buf<cd>>(size);
        astroviper::fft::rfft_rows(lx, ly, spectrum->data(), threads, [&](int row, double* values) {
            std::fill_n(values, lx, 0.0);
            const int pj = source(row, ly, ny_);
            if (pj < 0) return;
            for (int k = 0; k < lx; ++k)
                if (const int pi = source(k, lx, nx_); pi >= 0)
                    values[k] = static_cast<double>(astroviper::scalar_load(psf_, static_cast<std::size_t>(pj) * nx_ + pi));
        });
        astroviper::fft::rfft_columns(spectrum->data(), hx, ly, threads);
        made_.push_back({lx, ly, spectrum});
        if (size <= keptLimit_) {
            kept_.push_back(spectrum);
            keptSize_ += size;
        }
        return spectrum;
    }

    // Keeps none of the spectra any more; those that a plane holds stay with it.
    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        kept_.clear();
        keptSize_ = 0;
    }

private:
    struct Entry {
        int lx, ly;
        std::weak_ptr<const Buf<cd>> spectrum;
    };

    // Pixel of the PSF image along an axis of n pixels at grid index k of l, or -1.
    static int source(int k, int l, int n) {
        const int offset = 2 * k < l ? k : k - l;
        const int pixel = n / 2 + offset;
        return 2 * k == l || pixel < 0 || pixel >= n ? -1 : pixel;
    }

    const T* psf_;
    int nx_, ny_;
    std::size_t keptLimit_;  // of the kept spectra together, in values
    std::mutex mutex_;       // a plane that needs a spectrum in the making waits for it
    std::vector<Entry> made_;
    std::deque<Spectrum> kept_;
    std::size_t keptSize_ = 0;
};

// The spectra of the PSFs of a cube: the polarizations of a (time, frequency) with the
// same PSF share theirs, which go with the last of these planes. The same PSF: one for all
// polarizations (np_psf == 1), or one whose values are those of the first.
template <typename T>
class CubePsfSpectra {
public:
    // psf: [nt * nf][np_psf][ny][nx]. A PSF in the memory of the residual or the model
    // (`changes`) differs from plane to plane, so its spectra are not shared.
    CubePsfSpectra(const T* psf, int nt, int nf, int np_img, int np_psf, int nx, int ny, bool changes)
        : psf_(psf), np_img_(np_img), np_psf_(np_psf), plane_(static_cast<std::size_t>(ny) * nx), changes_(changes),
          groups_(static_cast<std::size_t>(nt) * nf) {
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            groups_[g].spectra = std::make_unique<PsfSpectra<T>>(psf + g * np_psf * plane_, nx, ny);
            groups_[g].planes = np_img;
        }
    }

    // The spectra that plane p of the images shares, or nullptr for a PSF of its own.
    PsfSpectra<T>* of(int p) const {
        if (changes_) return nullptr;
        const std::size_t group = p / np_img_;
        const T* first = psf_ + group * np_psf_ * plane_;
        const int own = np_psf_ == 1 ? 0 : p % np_img_;
        const bool same = own == 0 || std::memcmp(first + own * plane_, first, plane_ * sizeof(T)) == 0;
        return same ? groups_[group].spectra.get() : nullptr;
    }
    void done(int p) {
        Group& group = groups_[p / np_img_];
        if (group.planes.fetch_sub(1) == 1) group.spectra.reset();
    }

private:
    struct Group {
        std::unique_ptr<PsfSpectra<T>> spectra;
        std::atomic<int> planes;  // still to be cleaned
    };
    const T* psf_;
    int np_img_, np_psf_;
    std::size_t plane_;
    bool changes_;
    std::vector<Group> groups_;
};

// The PSF and the mask of a plane of n pixels, as they are at the start of its model
// update until its end: where one shares memory with the residual or the model, a copy
// keeps its values.
template <typename T>
class PlaneInputs {
public:
    PlaneInputs(const T* psf, const CleanMask<T>& mask, const T* residual, const T* model, std::size_t n)
        : psf_(psf), mask_(mask) {
        if (overlap(psf, n, residual, n) || overlap(psf, n, model, n)) {
            psfCopy_.resize(n);
            std::memcpy(psfCopy_.data(), psf, n * sizeof(T));
            psf_ = psfCopy_.data();
        }
        if (overlap(mask, n, residual, n) || overlap(mask, n, model, n)) {
            maskCopy_.resize(n);
            for (std::size_t k = 0; k < n; ++k) maskCopy_[k] = static_cast<T>(mask.at(k));
            mask_ = CleanMask<T>{maskCopy_.data(), nullptr};
        }
    }
    PlaneInputs(const PlaneInputs&) = delete;
    PlaneInputs& operator=(const PlaneInputs&) = delete;

    const T* psf() const { return psf_; }
    const CleanMask<T>& mask() const { return mask_; }

private:
    const T* psf_;
    CleanMask<T> mask_;
    Buf<T> psfCopy_, maskCopy_;
};

// A pixel outside the search region that is not finite would spread over the plane
// through the scale convolutions and the fit: it is zero while this object lives and gets
// its value back at its end. Runs of pixels with the same bits (NaN where an image has no
// data) are kept as one.
template <typename T>
class NonFiniteOutside {
public:
    NonFiniteOutside(T* residual, const CleanMask<T>& mask, std::size_t n) : residual_(residual) {
        if (!mask.given()) return;
        for (std::size_t k = 0; k < n; ++k)
            if (const T value = astroviper::scalar_load(residual, k); !std::isfinite(value) && !(mask.at(k) > kMaskThreshold)) {
                if (!runs_.empty() && runs_.back().begin + runs_.back().count == k &&
                    std::memcmp(&runs_.back().value, &value, sizeof(T)) == 0)
                    ++runs_.back().count;
                else
                    runs_.push_back({k, 1, value});
                astroviper::scalar_store(residual, k, T(0));
            }
    }
    ~NonFiniteOutside() {
        for (const Run& run : runs_)
            for (std::size_t k = run.begin; k < run.begin + run.count; ++k) astroviper::scalar_store(residual_, k, run.value);
    }
    NonFiniteOutside(const NonFiniteOutside&) = delete;
    NonFiniteOutside& operator=(const NonFiniteOutside&) = delete;

private:
    struct Run {
        std::size_t begin, count;
        T value;
    };
    T* residual_;
    std::vector<Run> runs_;
};

}  // namespace aspclean
