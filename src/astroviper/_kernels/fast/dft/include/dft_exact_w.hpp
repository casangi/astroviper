#pragma once

// Path B of the fast dft_predict (src/dft_exact_w.cpp): the calls with w != 0, and the
// w = 0 calls whose path S would cost too much (D-B2), by engine R, the reference's own
// arithmetic vectorised across samples, so that every value it writes is the reference's.

#include <vector>

#include "dft_call.hpp"
#include "dft_fast.hpp"

namespace dft_fast {

// Engine R's sums of one model plane, the reference's sums per visibility polarization: one
// chain per distinct key (re component, re sign, im component, im sign) of the polarizations'
// correlations (PlaneLayout), so that polarizations of bitwise equal values share one (XX =
// YY of a Stokes I sky) and a negated one (YY = -XX) has its own (a sum of -x is not -(the
// sum of x) where it cancels to +0). A polarization that is zero everywhere has no chain (its
// reference sums stay +0).
struct Chains {
    // Per chain: the model polarization whose values it sums.
    std::vector<i64> pols;
    // Per visibility polarization: {re = its chain, re_sign = 1.0, im = -1}, or re = -1
    // without one, the combinations of the chains' sums that write_samples writes.
    std::vector<PlaneLayout::Correlation> correlations;
};

// The per-worker buffers of engine R (the worker's index in Team::run).
struct BScratch {
    Buffer u, v, w;               // an item's samples, in turns: kLanes each
    Buffer sum_re, sum_im;        // their sums: kLanes per chain
    Buffer cos_block, sin_block;  // their phasors at a block of pixels: kLanes per pixel
};

// Writes the visibilities of a call that takes path B: every sample of the planes (each with
// samples, analysed by analyse_plane), u, v and w scaled by scale (per visibility channel).
// Throws std::bad_alloc or std::system_error (no buffer or thread) only before its first
// write, as path S; and std::logic_error, also before any write, if a plane's counted pixels
// are not its layout's (a bug, which predict lets propagate).
template <typename ModelT, typename VisT>
void predict_exact_w(const Call& call, const Samples& samples, const std::vector<Plane>& planes,
                     const double* scale);

}  // namespace dft_fast
