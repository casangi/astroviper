// The fast DFT imager's front end and the drivers of engines IR and XA
// (dft_image_fast.hpp).
//
// A call runs in this order, so that everything that can fail comes before
// the first write and a failed call declines with both outputs untouched:
//
//   decide     pass 1 over the samples as the reference's collect_samples
//              walks them (cpp:266-279): the kept samples per plane, and the
//              checks of the domain (range; decide() alone also the values);
//              then the geometry (every pixel's n; where a kept sample has
//              w != 0, n - 1 and the reference's tiles' max |n - 1|; the axis
//              classes where the call is routed), and the path. Nothing is
//              written.
//   allocate   the samples, the units, the padded column grid (m, and n - 1
//              where a term reads it), the scratch of the workers, a copy of
//              the normalization, and the team (std::bad_alloc,
//              std::system_error: declined).
//   pass 2     the reference's collect_samples (cpp:282-318), serial: the
//              stored samples and the normalization's copy, with the checks
//              of the values (declined if one fails); then the copy is the
//              first write.
//   chains     per plane, which polarizations share a chain of sums and
//              which need none (FD 3.2.3, find_chains).
//   image      engine IR's units on the team (FD 3.2.2), each one (plane,
//              band of rows, range of pixel vectors), its plane's samples in
//              blocks (the routines' ir_block: the fused path-0 kernel for a
//              block whose samples all have w == 0, else stage P and stage
//              A), writing its own pixels after its last block, with the
//              reference's write (cpp:443-454); or engine XA's units (FD
//              3.3.7, run_xa), each one (plane, band of row classes, tile of
//              column classes), its plane's w == 0 samples in blocks of
//              kXaBlock (the routines' xa_z_block) into its C tile and its
//              w != 0 samples in blocks of kXaBlockN (xa_n_block) into its
//              C_N tile, then the combination of its slots S = C_Z + C_N
//              into its pixels, with the same write.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <system_error>
#include <utility>
#include <vector>

#include "../../dft/include/dft_fast.hpp"
#include "dft_image_fast.hpp"
#include "strict_fp.hpp"

namespace dft_image_fast {

namespace {

constexpr double kSpeedOfLight = 299792458.0;            // the reference's, cpp:15
constexpr double kTwoPi = 6.28318530717958647692528676655900577;  // cpp:16
constexpr double kSmallAngleTile = 0.0078125;  // the bound of the small-angle tiles, cpp:34
// (|u| + |v|) + |w| of every kept sample stays below it, so that every phase
// the reference reduces stays below 2^51 turns, where cos_sin_of_turns is exact.
constexpr double kRangeLimit = 0x1p50;
// sum (|re| + |im|) of every plane and polarization must not exceed it, so
// that no partial sum of an engine can overflow.
constexpr double kSumLimit = 0x1p1000;

// The reference's imaging tiles (cpp:337-342): kTileRows image rows by
// tile_columns columns, the columns shared out evenly between the tiles.
constexpr i64 kTileRows = 4;
constexpr i64 kTileColumns = 64;

struct Tiling {
    i64 row_tiles, column_tiles, tile_columns;
};

Tiling tiling(i64 n_l, i64 n_m) {
    const i64 column_tiles = (n_m + kTileColumns - 1) / kTileColumns;
    return {(n_l + kTileRows - 1) / kTileRows, column_tiles,
            (n_m + column_tiles - 1) / column_tiles};
}

i64 n_planes(const Call& call) {
    return call.m_time * call.m_chan;
}

// The weighted value of polarization `index` of a sample, as the reference's
// sample_value forms it (cpp:240-261): (re w, im w) of std::complex<double> *
// double, or the weight for the uv sampling; false for a sample-polarization
// that is skipped (a NaN value or a zero weight). Image: the entry is
// dft_image (a compile-time choice, as the reference's NComponents).
template <bool Image>
inline bool sample_value(const Call& call, i64 index, double* out) {
    const double weight = call.weight[index];
    if constexpr (Image) {
        const double re = call.vis[2 * index] * weight;
        const double im = call.vis[2 * index + 1] * weight;
        if (std::isnan(re) || std::isnan(im)) return false;
        if (weight == 0.0) return false;
        out[0] = re;
        out[1] = im;
    } else {
        if (std::isnan(weight) || weight == 0.0) return false;
        out[0] = weight;
        out[1] = 0.0;
    }
    return true;
}

inline bool finite_row(const double* uvw) {
    return std::isfinite(uvw[0]) && std::isfinite(uvw[1]) && std::isfinite(uvw[2]);
}

// The classes of an image axis (FD 3.3.1), engine XA's fold: entries i and
// i' form a pair when x[i'] is -x[i] bit for bit and x[i] != 0, matched in
// index order among the entries of equal magnitude (the k-th positive with
// the k-th negative), the positive one representing the pair; every other
// entry (+0, -0, an unmatched one) is a class of its own, mirror -1. The
// classes are in the order of their representatives (as
// tests/unit/kernels/dft_image_cases.py's axis_classes gives them). Mirror
// pixels share n and n - 1 bit for bit ((-x)^2 = x^2).
struct Classes {
    std::vector<i64> representative, mirror;
};

Classes axis_classes(const double* x, i64 n) {
    // the bit patterns of |x| with their index: a total order whose equal
    // patterns are equal magnitudes (the axis is finite), in index order
    std::vector<std::pair<std::uint64_t, i64>> order(static_cast<std::size_t>(n));
    for (i64 i = 0; i < n; ++i) {
        std::uint64_t word;
        std::memcpy(&word, x + i, sizeof word);
        order[static_cast<std::size_t>(i)] = {word & 0x7fffffffffffffffULL, i};
    }
    std::sort(order.begin(), order.end());
    std::vector<std::pair<i64, i64>> classes;  // (representative, mirror)
    classes.reserve(static_cast<std::size_t>(n));
    std::vector<i64> positive, negative;
    for (std::size_t begin = 0; begin < order.size();) {
        std::size_t end = begin + 1;
        while (end < order.size() && order[end].first == order[begin].first) ++end;
        positive.clear();
        negative.clear();
        for (std::size_t i = begin; i < end; ++i) {
            const i64 index = order[i].second;
            if (order[begin].first == 0) {
                classes.push_back({index, -1});  // +0 and -0: their own classes
            } else {
                (x[index] > 0.0 ? positive : negative).push_back(index);
            }
        }
        const std::size_t pairs = std::min(positive.size(), negative.size());
        for (std::size_t k = 0; k < positive.size(); ++k) {
            classes.push_back({positive[k], k < pairs ? negative[k] : -1});
        }
        for (std::size_t k = pairs; k < negative.size(); ++k) classes.push_back({negative[k], -1});
        begin = end;
    }
    std::sort(classes.begin(), classes.end());
    Classes c;
    c.representative.reserve(classes.size());
    c.mirror.reserve(classes.size());
    for (const auto& [representative, mirror] : classes) {
        c.representative.push_back(representative);
        c.mirror.push_back(mirror);
    }
    return c;
}

// Pass 1 (no write): the kept samples per plane and the checks of the domain.
// counts has n_planes + 1 entries (count of plane p at p + 1); min_two_pi_w,
// per plane, the least |fl(2 pi w)| over its kept samples with w != 0 (+inf
// for none). Values: whether pass 1 also checks the values (decide); engine
// IR checks them in pass 2 instead (fill_entry), where it forms them anyway.
template <bool Image, bool Values>
Reason scan_entry(const Call& call, i64* counts, double* min_two_pi_w) {
    const i64 planes = n_planes(call);
    std::fill(counts, counts + planes + 1, i64{0});
    std::fill(min_two_pi_w, min_two_pi_w + planes, std::numeric_limits<double>::infinity());
    std::vector<double> scale(static_cast<std::size_t>(call.n_vis_chan));
    for (i64 c = 0; c < call.n_vis_chan; ++c) scale[c] = call.frequency[c] / kSpeedOfLight;
    std::vector<double> sums(Values ? static_cast<std::size_t>(planes * call.n_pol) : 0, 0.0);
    bool values_failed = false;
    double value[2];
    for (i64 t = 0; t < call.n_time; ++t) {
        for (i64 b = 0; b < call.n_baseline; ++b) {
            const double* uvw = call.uvw + (t * call.n_baseline + b) * 3;
            if (!finite_row(uvw)) continue;
            for (i64 c = 0; c < call.n_vis_chan; ++c) {
                const i64 base = ((t * call.n_baseline + b) * call.n_vis_chan + c) * call.n_pol;
                bool any = false;
                for (i64 p = 0; p < call.n_pol && !any; ++p) {
                    any = sample_value<Image>(call, base + p, value);
                }
                if (!any) continue;
                const i64 plane = call.time_map[t] * call.m_chan + call.frequency_map[c];
                ++counts[plane + 1];
                const double u = uvw[0] * scale[c], v = uvw[1] * scale[c], w = uvw[2] * scale[c];
                if (!((std::abs(u) + std::abs(v)) + std::abs(w) < kRangeLimit)) return Reason::range;
                if (w != 0.0) {
                    min_two_pi_w[plane] = std::min(min_two_pi_w[plane], std::abs(kTwoPi * w));
                }
                if constexpr (Values) {
                    if (values_failed) continue;  // the range of the other samples still counts
                    double* sum = sums.data() + plane * call.n_pol;
                    for (i64 p = 0; p < call.n_pol; ++p) {
                        if (!sample_value<Image>(call, base + p, value)) continue;
                        if (!std::isfinite(value[0]) || !std::isfinite(value[1]) ||
                            !std::isfinite(call.weight[base + p])) {
                            values_failed = true;
                            break;
                        }
                        sum[p] += std::abs(value[0]) + std::abs(value[1]);
                    }
                }
            }
        }
    }
    if (values_failed) return Reason::values;
    for (const double sum : sums) {
        if (sum > kSumLimit) return Reason::values;
    }
    return Reason::none;
}

Reason scan(const Call& call, bool values, i64* counts, double* min_two_pi_w) {
    if (call.entry == Entry::image) {
        return values ? scan_entry<true, true>(call, counts, min_two_pi_w)
                      : scan_entry<true, false>(call, counts, min_two_pi_w);
    }
    return values ? scan_entry<false, true>(call, counts, min_two_pi_w)
                  : scan_entry<false, false>(call, counts, min_two_pi_w);
}

// The geometry of a call (setup, bit-neutral): max |n - 1| over each reference
// tile (exact and order-free: std::max) and, into n and n_minus_one when they
// are given (n_l n_m each, row-major), every pixel's n and n - 1, formed once
// as direction_n forms them (cpp:165-171; routines.direction_n, row by row).
// Without a kept sample with w != 0 (w_terms false) no term reads n - 1 or a
// tile maximum: only n is formed (when given), and the maxima are empty.
std::vector<double> tile_max(const Call& call, const Tiling& tiles, const Kernels& routines,
                             bool w_terms, double* n, double* n_minus_one) {
    std::vector<double> maxima;
    if (!w_terms) {
        if (n != nullptr) routines.direction_n(call.l, call.n_l, call.m, call.n_m, n, nullptr);
        return maxima;
    }
    maxima.assign(static_cast<std::size_t>(tiles.row_tiles * tiles.column_tiles), 0.0);
    std::vector<double> own_n, own_n_minus_one;  // one row, when the caller keeps none
    if (n == nullptr) {
        own_n.resize(static_cast<std::size_t>(call.n_m));
        own_n_minus_one.resize(static_cast<std::size_t>(call.n_m));
    }
    for (i64 i = 0; i < call.n_l; ++i) {
        double* n_row = n == nullptr ? own_n.data() : n + i * call.n_m;
        double* n_minus_one_row =
            n == nullptr ? own_n_minus_one.data() : n_minus_one + i * call.n_m;
        routines.direction_n(call.l + i, 1, call.m, call.n_m, n_row, n_minus_one_row);
        double* row_maxima = maxima.data() + (i / kTileRows) * tiles.column_tiles;
        for (i64 tile = 0; tile < tiles.column_tiles; ++tile) {
            const i64 j0 = tile * tiles.tile_columns;
            const i64 j1 = std::min(j0 + tiles.tile_columns, call.n_m);
            double maximum = row_maxima[tile];
            for (i64 j = j0; j < j1; ++j) maximum = std::max(maximum, std::abs(n_minus_one_row[j]));
            row_maxima[tile] = maximum;
        }
    }
    return maxima;
}

// What decide_call forms for run_call beside the decision: every pixel's n,
// and n - 1 with the tile maxima where a term reads them (w_terms); the axis
// classes where it routes (engine XA's).
struct Formed {
    dft_fast::Buffer n, n_minus_one;
    std::vector<double> maxima;
    bool w_terms = false;
    Classes rows, columns;
};

// The decision, and for the caller the plane starts and (formed given) the
// geometry. decide() reports everything (values, fold); engine IR checks the
// values in pass 2, so run_call does not ask for them, and the fold (the axis
// classes) is formed where the engine option routes (not "I") or decide()
// asks for it. Routing (FD 2.4 (3)): engine XA iff F >= kFoldMin and the
// call has at least its entry's floor (kXaMinSamplesImage, kXaMinSamplesUv)
// of kept samples per plane with a kept sample (or the option "X"), else
// engine IR; a call without a kept sample takes the engine of its grid (it
// writes nothing). Neither depends on the threads or the instruction set.
Decision decide_call(const Call& call, Engine engine, i64* plane_start, const Kernels& routines,
                     Formed* formed, bool values, bool fold) {
    Decision d{Path::declined, Reason::empty, 0, 0, 0, 0.0};
    if (call.n_l * call.n_m == 0) return d;  // n_m = 0: the reference's SIGFPE, kept
    const i64 planes = n_planes(call);
    std::vector<i64> counts(static_cast<std::size_t>(planes + 1));
    std::vector<double> min_two_pi_w(static_cast<std::size_t>(planes));
    d.reason = scan(call, values, counts.data(), min_two_pi_w.data());
    if (d.reason != Reason::none) return d;
    const Tiling tiles = tiling(call.n_l, call.n_m);
    // A kept sample with w != 0 (min |2 pi w| < +inf, as |w| < 2^50): else every
    // term is on the reference's path 0 and no tile is a small-angle one (+inf
    // times a maximum is never <= the bound).
    bool w_terms = false;
    for (i64 plane = 0; plane < planes; ++plane) {
        w_terms = w_terms || (counts[plane + 1] > 0 &&
                              min_two_pi_w[plane] < std::numeric_limits<double>::infinity());
    }
    double* n = nullptr;
    double* n_minus_one = nullptr;
    if (formed != nullptr) {
        n = formed->n.get(call.n_l * call.n_m);
        if (w_terms) n_minus_one = formed->n_minus_one.get(call.n_l * call.n_m);
    }
    std::vector<double> maxima = tile_max(call, tiles, routines, w_terms, n, n_minus_one);
    for (i64 plane = 0; plane < planes; ++plane) {
        if (counts[plane + 1] == 0) continue;
        ++d.planes_with_samples;
        for (const double maximum : maxima) {
            d.small_angle_tiles += min_two_pi_w[plane] * maximum <= kSmallAngleTile;
        }
    }
    for (i64 plane = 0; plane < planes; ++plane) counts[plane + 1] += counts[plane];
    d.n_samples = counts[planes];
    d.path = Path::ir;
    if (fold || engine != Engine::ir) {
        Classes rows = axis_classes(call.l, call.n_l);
        Classes columns = axis_classes(call.m, call.n_m);
        d.fold = static_cast<double>(call.n_l * call.n_m) /
                 static_cast<double>(static_cast<i64>(rows.representative.size()) *
                                     static_cast<i64>(columns.representative.size()));
        const i64 xa_floor =
            call.entry == Entry::image ? kXaMinSamplesImage : kXaMinSamplesUv;
        if (engine == Engine::xa ||
            (engine == Engine::automatic && d.fold >= kFoldMin &&
             d.n_samples >= xa_floor * d.planes_with_samples)) {
            d.path = Path::xa;
        }
        if (formed != nullptr) {
            formed->rows = std::move(rows);
            formed->columns = std::move(columns);
        }
    }
    if (plane_start != nullptr) std::copy(counts.begin(), counts.end(), plane_start);
    if (formed != nullptr) {
        formed->maxima = std::move(maxima);
        formed->w_terms = w_terms;
    }
    return d;
}

// Adds v to the double at p (any alignment).
inline void add_double(void* p, double v) {
    double x;
    std::memcpy(&x, p, sizeof x);
    x += v;
    std::memcpy(p, &x, sizeof x);
}

// Pass 2, the reference's collect_samples (cpp:282-318): the samples of each
// plane in (time, baseline, channel) order from plane_start, and the weights
// of the valid sample-polarizations added to normalization (the output, or
// engine IR's copy of it) in (t, b, c, p) order. Each kept sample's slot gets
// every polarization, +0 for one that is not valid: a sample is written into
// its plane's next slot while the plane has one, which the next kept sample
// of the plane overwrites whole. Check (engine IR): pass 1's checks of the
// values on the same values in the same order, sums planes x n_pol from +0;
// false at the first value that fails (the normalization copy is then
// discarded).
template <bool Image, bool Check>
bool fill_entry(const Call& call, const i64* plane_start, double* u, double* v, double* w,
                double* values, unsigned char* normalization, std::vector<double>& scale,
                std::vector<i64>& cursor, double* sums) {
    constexpr int components = Image ? 2 : 1;
    const i64 planes = n_planes(call);
    for (i64 c = 0; c < call.n_vis_chan; ++c) scale[c] = call.frequency[c] / kSpeedOfLight;
    std::copy(plane_start, plane_start + planes, cursor.begin());
    double value[2];
    for (i64 t = 0; t < call.n_time; ++t) {
        for (i64 b = 0; b < call.n_baseline; ++b) {
            const double* uvw = call.uvw + (t * call.n_baseline + b) * 3;
            if (!finite_row(uvw)) continue;
            for (i64 c = 0; c < call.n_vis_chan; ++c) {
                const i64 base = ((t * call.n_baseline + b) * call.n_vis_chan + c) * call.n_pol;
                const i64 plane = call.time_map[t] * call.m_chan + call.frequency_map[c];
                const i64 k = cursor[plane];
                // the plane's next slot, while it has one (a kept sample always has)
                double* const slot =
                    k < plane_start[plane + 1] ? values + k * call.n_pol * components : nullptr;
                bool any = false;
                for (i64 p = 0; p < call.n_pol; ++p) {
                    if (!sample_value<Image>(call, base + p, value)) {
                        if (slot != nullptr) {
                            for (int i = 0; i < components; ++i) slot[p * components + i] = 0.0;
                        }
                        continue;
                    }
                    any = true;
                    for (int i = 0; i < components; ++i) slot[p * components + i] = value[i];
                    if (normalization != nullptr) {
                        add_double(normalization +
                                       (plane * call.m_pol + call.pol_map[p]) * sizeof(double),
                                   call.weight[base + p]);
                    }
                    if constexpr (Check) {
                        if (!std::isfinite(value[0]) || !std::isfinite(value[1]) ||
                            !std::isfinite(call.weight[base + p])) {
                            return false;
                        }
                        sums[plane * call.n_pol + p] += std::abs(value[0]) + std::abs(value[1]);
                    }
                }
                if (!any) continue;
                u[k] = uvw[0] * scale[c];
                v[k] = uvw[1] * scale[c];
                w[k] = uvw[2] * scale[c];
                ++cursor[plane];
            }
        }
    }
    return true;
}

template <bool Check>
bool fill(const Call& call, const i64* plane_start, double* u, double* v, double* w,
          double* values, unsigned char* normalization, std::vector<double>& scale,
          std::vector<i64>& cursor, double* sums = nullptr) {
    if (call.entry == Entry::image) {
        return fill_entry<true, Check>(call, plane_start, u, v, w, values, normalization, scale,
                                       cursor, sums);
    }
    return fill_entry<false, Check>(call, plane_start, u, v, w, values, normalization, scale,
                                    cursor, sums);
}

// The chains of the planes (FD 3.2.3), after pass 2. Per plane: no chain for a
// polarization whose stored values are +-0 on every sample (its sums stay +0
// whatever the terms, a sum from +0 never being -0, L2); else the chain of
// the first earlier polarization whose stored (re, im) words are equal
// (memcmp) on every sample (bitwise equal values give bitwise equal terms,
// L3), or a new chain. Without sharing, every polarization has its own chain.
// count[plane] chains; chain_pol[plane n_pol + h] the polarization chain h
// sums; pol_chain[plane n_pol + p] the chain of polarization p, -1 for none.
struct Chains {
    std::vector<i64> count, chain_pol, pol_chain;
};

inline bool all_zero(const double* values, i64 n_samples, i64 sample_stride, int components) {
    for (i64 k = 0; k < n_samples; ++k) {
        for (int i = 0; i < components; ++i) {
            std::uint64_t word;
            std::memcpy(&word, values + k * sample_stride + i, sizeof word);
            if ((word & 0x7fffffffffffffffULL) != 0) return false;
        }
    }
    return true;
}

// Whether the stored words of two polarizations are equal on every sample (the
// words compared one by one: memcmp's equality, without a call per sample).
inline bool same_words(const double* a, const double* b, i64 n_samples, i64 sample_stride,
                       int components) {
    for (i64 k = 0; k < n_samples; ++k) {
        for (int i = 0; i < components; ++i) {
            std::uint64_t x, y;
            std::memcpy(&x, a + k * sample_stride + i, sizeof x);
            std::memcpy(&y, b + k * sample_stride + i, sizeof y);
            if (x != y) return false;
        }
    }
    return true;
}

// The relations of a plane's polarizations (n_pol <= 8) in one pass over its
// samples, each sample's words read once: bit p of nonzero is set when
// polarization p has a stored word that is not +-0 (all_zero is false), bit
// 8 p + q of differ (q < p) when p and q have a pair of unequal words
// (same_words is false). Per polarization the OR of its words without their
// sign bits, per pair the OR of the XOR of their words: either is non-zero
// exactly when such a word exists. The pass ends, at a multiple of 64
// samples, once every OR is non-zero.
template <int NPol, int Components>
void relations(const double* values, i64 n_samples, std::uint64_t& nonzero,
               std::uint64_t& differ) {
    constexpr int kWords = NPol * Components;
    constexpr int kPairs = NPol * (NPol - 1) / 2;
    std::uint64_t own[NPol] = {};
    std::uint64_t pair[kPairs > 0 ? kPairs : 1] = {};
    for (i64 k0 = 0; k0 < n_samples; k0 += 64) {
        const i64 k1 = std::min(n_samples, k0 + 64);
        for (i64 k = k0; k < k1; ++k) {
            std::uint64_t word[kWords];
            std::memcpy(word, values + k * kWords, sizeof word);
            int at = 0;
            for (int p = 0; p < NPol; ++p) {
                for (int i = 0; i < Components; ++i) {
                    own[p] |= word[p * Components + i] & 0x7fffffffffffffffULL;
                }
                for (int q = 0; q < p; ++q, ++at) {
                    for (int i = 0; i < Components; ++i) {
                        pair[at] |= word[p * Components + i] ^ word[q * Components + i];
                    }
                }
            }
        }
        bool known = true;
        for (int p = 0; p < NPol; ++p) known = known && own[p] != 0;
        for (int at = 0; at < kPairs; ++at) known = known && pair[at] != 0;
        if (known) break;
    }
    nonzero = 0;
    differ = 0;
    int at = 0;
    for (int p = 0; p < NPol; ++p) {
        nonzero |= std::uint64_t{own[p] != 0} << p;
        for (int q = 0; q < p; ++q, ++at) differ |= std::uint64_t{pair[at] != 0} << (8 * p + q);
    }
}

template <int Components>
void relations_of(i64 n_pol, const double* values, i64 n_samples, std::uint64_t& nonzero,
                  std::uint64_t& differ) {
    switch (n_pol) {
        case 1:
            return relations<1, Components>(values, n_samples, nonzero, differ);
        case 2:
            return relations<2, Components>(values, n_samples, nonzero, differ);
        case 3:
            return relations<3, Components>(values, n_samples, nonzero, differ);
        case 4:
            return relations<4, Components>(values, n_samples, nonzero, differ);
        case 5:
            return relations<5, Components>(values, n_samples, nonzero, differ);
        case 6:
            return relations<6, Components>(values, n_samples, nonzero, differ);
        case 7:
            return relations<7, Components>(values, n_samples, nonzero, differ);
        default:
            return relations<8, Components>(values, n_samples, nonzero, differ);
    }
}

void find_chains(const Call& call, const i64* plane_start, const double* values, int components,
                 bool share, Chains& chains) {
    const i64 n_pol = call.n_pol;
    const i64 sample_stride = n_pol * components;
    for (i64 plane = 0; plane < n_planes(call); ++plane) {
        const i64 k0 = plane_start[plane], n_samples = plane_start[plane + 1] - k0;
        const double* plane_values = values + k0 * sample_stride;
        i64* chain_pol = chains.chain_pol.data() + plane * n_pol;
        i64* pol_chain = chains.pol_chain.data() + plane * n_pol;
        i64 count = 0;
        if (share && n_pol <= 8) {
            // all_zero and same_words of every pair from one pass: the chain of
            // the first earlier polarization with equal words is the chain of
            // that class (the equality of words being an equivalence)
            std::uint64_t nonzero = 0, differ = 0;
            if (components == 2) {
                relations_of<2>(n_pol, plane_values, n_samples, nonzero, differ);
            } else {
                relations_of<1>(n_pol, plane_values, n_samples, nonzero, differ);
            }
            for (i64 p = 0; p < n_pol; ++p) {
                pol_chain[p] = -1;
                if ((nonzero >> p & 1) == 0) continue;
                for (i64 q = 0; q < p && pol_chain[p] < 0; ++q) {
                    if ((nonzero >> q & 1) != 0 && (differ >> (8 * p + q) & 1) == 0) {
                        pol_chain[p] = pol_chain[q];
                    }
                }
                if (pol_chain[p] < 0) {
                    chain_pol[count] = p;
                    pol_chain[p] = count++;
                }
            }
            chains.count[plane] = count;
            continue;
        }
        for (i64 p = 0; p < n_pol; ++p) {
            const double* own = plane_values + p * components;
            i64 chain = -1;
            if (share && all_zero(own, n_samples, sample_stride, components)) {
                pol_chain[p] = -1;
                continue;
            }
            for (i64 h = 0; share && h < count && chain < 0; ++h) {
                if (same_words(own, plane_values + chain_pol[h] * components, n_samples,
                               sample_stride, components)) {
                    chain = h;
                }
            }
            if (chain < 0) {
                chain = count++;
                chain_pol[chain] = p;
            }
            pol_chain[p] = chain;
        }
        chains.count[plane] = count;
    }
}

// The padded column grid of the whole call (FD 3.2.2): each reference column
// tile's columns as vectors of 4 consecutive columns, its last vector padded
// with the tile's last column (padded lanes are computed, never written), so
// that every lane of a vector lies in one reference tile. Vector g holds
// columns column[g] .. column[g] + lanes[g] - 1 of tile tile[g]; tile ct's
// vectors are first[ct] .. first[ct + 1] - 1.
struct Grid {
    i64 vectors = 0;
    std::vector<i64> first, column, lanes, tile;
};

Grid grid(const Tiling& tiles, i64 n_m) {
    Grid g;
    g.first.push_back(0);
    for (i64 ct = 0; ct < tiles.column_tiles; ++ct) {
        const i64 begin = ct * tiles.tile_columns;
        const i64 columns = std::min(tiles.tile_columns, n_m - begin);
        for (i64 j = 0; j < columns; j += 4) {
            g.column.push_back(begin + j);
            g.lanes.push_back(std::min<i64>(4, columns - j));
            g.tile.push_back(ct);
        }
        g.first.push_back(static_cast<i64>(g.column.size()));
    }
    g.vectors = static_cast<i64>(g.column.size());
    return g;
}

// A range of the grid's vectors: begin .. end - 1, in reference column tiles
// first_tile .. first_tile + tiles - 1.
struct Range {
    i64 begin, end, first_tile, tiles;
};

// The column ranges (FD 3.2.2): of whole reference column tiles holding at most
// min(256, 4096 / band_rows) padded columns (at least one tile) by default;
// else of at most column_vectors vectors, cut at every tile's boundary.
std::vector<Range> column_ranges(const Grid& g, i64 column_tiles, i64 band_rows,
                                 i64 column_vectors) {
    std::vector<Range> ranges;
    if (column_vectors > 0) {
        for (i64 ct = 0; ct < column_tiles; ++ct) {
            for (i64 q = g.first[ct]; q < g.first[ct + 1]; q += column_vectors) {
                ranges.push_back({q, std::min(q + column_vectors, g.first[ct + 1]), ct, 1});
            }
        }
        return ranges;
    }
    const i64 limit = std::min<i64>(256, 4096 / band_rows) / 4;  // vectors
    for (i64 ct = 0; ct < column_tiles;) {
        i64 end_tile = ct + 1;
        while (end_tile < column_tiles && g.first[end_tile + 1] - g.first[ct] <= limit) ++end_tile;
        ranges.push_back({g.first[ct], g.first[end_tile], ct, end_tile - ct});
        ct = end_tile;
    }
    return ranges;
}

// The rows of a band (FD 3.2.2, tuned on the S1.3 and review probes):
// knobs.band_rows, or the n_l rows of a plane in ceil(n_l /
// kProductionBandRows) equal bands, rounded up to a multiple of 4 rows (at
// most kProductionBandRows), whatever the threads: every unit forms the
// phasors of its rows and columns again for every sample block, so more
// work units come from narrower column ranges (column_vectors below), never
// from shorter bands (l9/r1/band_probe_1.json: 4-row bands took x1.3-x2.2
// the time of 32-row bands with half-tile ranges at 24 threads).
i64 band_rows(const Knobs& knobs, i64 n_l) {
    if (knobs.band_rows > 0) return knobs.band_rows;
    const i64 bands = (n_l + kProductionBandRows - 1) / kProductionBandRows;
    const i64 rows = ((n_l + bands - 1) / bands + 3) / 4 * 4;
    return std::clamp<i64>(rows, 4, kProductionBandRows);
}

// The vectors of a column range (FD 3.2.2): knobs.column_vectors, or 0
// (column_ranges' ranges of whole reference column tiles) when those give
// the planes with samples at least 2 units per worker (call_workers);
// else half the widest reference column
// tile's vectors (rounded up), so that every tile is cut into two ranges.
i64 column_vectors(const Knobs& knobs, i64 workers, i64 planes, i64 n_l, i64 band,
                   const Grid& g, i64 column_tiles) {
    if (knobs.column_vectors > 0) return knobs.column_vectors;
    const i64 bands = (n_l + band - 1) / band;
    const i64 whole_tiles = static_cast<i64>(column_ranges(g, column_tiles, band, 0).size());
    if (planes * bands * whole_tiles >= 2 * workers) return 0;
    i64 widest = 1;
    for (i64 ct = 0; ct < column_tiles; ++ct) widest = std::max(widest, g.first[ct + 1] - g.first[ct]);
    return (widest + 1) / 2;
}

// The terms (kept samples x pixels of the part) that justify one more worker:
// a team of 6 workers and their scratch took 66 us of B4's 1-row call
// (l9/r2/h_v0p_1.out), about 13 us a thread, some 2^14 terms at RATES'
// path-0 rate, so a small call runs on fewer threads than it asks for. No
// bit depends on the workers (C-I6).
constexpr double kTermsPerWorker = 131072.0;  // 2^17

// The workers of a call (FD 4.1): the threads it asks for (<= 0: the
// hardware concurrency), at most one per kTermsPerWorker terms (at least
// one); column_vectors and resolve_threads(., units) take them.
i64 call_workers(int threads, i64 n_samples, i64 part_pixels) {
    const i64 asked = dft_fast::resolve_threads(threads, std::numeric_limits<i64>::max());
    const double by_work = std::ceil(static_cast<double>(n_samples) *
                                     static_cast<double>(part_pixels) / kTermsPerWorker);
    return by_work >= static_cast<double>(asked) ? asked
                                                 : std::max<i64>(1, static_cast<i64>(by_work));
}

// One unit of engine IR (FD 3.2.2): a plane with samples, a band of rows
// (row_begin a multiple of 4, the bands of the whole image clipped by the
// part) and a column range.
struct Unit {
    i64 plane, row_begin, row_end;
    std::size_t range;
};

// Per worker: the scratch of a unit (IrUnit).
struct Scratch {
    dft_fast::Buffer row_turns, row_cos, row_sin, column_turns, column_cos, column_sin, stage,
        paths, phasors, acc_re, acc_im;
};

// The reference's write of a unit's sums (cpp:443-454), after its last block:
// for every visibility polarization p in order, every pixel of image
// polarization pol_map[p] of the unit gets n times the sums of p's chain
// added, narrowed to the image's parts; a polarization without a chain gets
// n times its sums +0 added (the reference's write of its +0 sums). Within a
// reference column tile the range's vectors hold consecutive columns, so the
// sums of column c of a run of them are at 4 (its first vector's place in the
// range) + c: each run is written as one contiguous loop, 4 columns at a
// time, each pixel by add_to_pixel of the reference (cpp:178-187) at any
// alignment: the values narrowed to the image's part type, then added part
// by part.
template <typename Scalar, int Parts>
inline void write_columns(unsigned char* out, const double* n, const double* sum_re,
                          const double* sum_im, i64 columns) {
    constexpr i64 kSize = Parts * sizeof(Scalar);
    typedef double Doubles __attribute__((vector_size(4 * sizeof(double))));
    typedef double Pair __attribute__((vector_size(2 * sizeof(double))));
    typedef Scalar Parts4 __attribute__((vector_size(4 * sizeof(Scalar))));
    i64 c = 0;
    // 4 columns at a time: the same products, narrowings and additions per
    // part, a complex pixel's parts interleaved as stored by unpacks (whole
    // registers: no element goes through memory)
    for (; sum_re != nullptr && c + 4 <= columns; c += 4) {
        if constexpr (Parts == 2 && sizeof(Scalar) == sizeof(double)) {
            for (i64 h = c; h < c + 4; h += 2) {
                Pair n2, re2, im2, first, second;
                std::memcpy(&n2, n + h, sizeof n2);
                std::memcpy(&re2, sum_re + h, sizeof re2);
                std::memcpy(&im2, sum_im + h, sizeof im2);
                const Pair re = n2 * re2, im = n2 * im2;
                std::memcpy(&first, out + h * kSize, sizeof first);
                std::memcpy(&second, out + (h + 1) * kSize, sizeof second);
                first += __builtin_shufflevector(re, im, 0, 2);
                second += __builtin_shufflevector(re, im, 1, 3);
                std::memcpy(out + h * kSize, &first, sizeof first);
                std::memcpy(out + (h + 1) * kSize, &second, sizeof second);
            }
            continue;
        }
        Doubles n4, re4;
        std::memcpy(&n4, n + c, sizeof n4);
        std::memcpy(&re4, sum_re + c, sizeof re4);
        const Parts4 re = __builtin_convertvector(n4 * re4, Parts4);
        if constexpr (Parts == 1) {
            Parts4 x;
            std::memcpy(&x, out + c * kSize, sizeof x);
            x += re;
            std::memcpy(out + c * kSize, &x, sizeof x);
        } else {
            Doubles im4;
            std::memcpy(&im4, sum_im + c, sizeof im4);
            const Parts4 im = __builtin_convertvector(n4 * im4, Parts4);
            Parts4 low, high;  // pixels c, c + 1 and c + 2, c + 3
            std::memcpy(&low, out + c * kSize, sizeof low);
            std::memcpy(&high, out + c * kSize + sizeof low, sizeof high);
            low += __builtin_shufflevector(re, im, 0, 4, 1, 5);
            high += __builtin_shufflevector(re, im, 2, 6, 3, 7);
            std::memcpy(out + c * kSize, &low, sizeof low);
            std::memcpy(out + c * kSize + sizeof low, &high, sizeof high);
        }
    }
    for (; c < columns; ++c) {
        Scalar x[Parts];
        std::memcpy(x, out + c * kSize, sizeof x);
        x[0] += static_cast<Scalar>(n[c] * (sum_re == nullptr ? 0.0 : sum_re[c]));
        if constexpr (Parts == 2) {
            x[1] += static_cast<Scalar>(n[c] * (sum_im == nullptr ? 0.0 : sum_im[c]));
        }
        std::memcpy(out + c * kSize, x, sizeof x);
    }
}

template <typename Scalar, int Parts>
void write_unit(const Call& call, const Grid& g, const Unit& unit, const Range& range,
                const i64* pol_chain, const double* acc_re, const double* acc_im,
                const double* n) {
    constexpr i64 kSize = Parts * sizeof(Scalar);
    const i64 n_pixels = call.n_l * call.n_m;
    const i64 rows = unit.row_end - unit.row_begin;
    const i64 stride = 4 * (range.end - range.begin);
    auto* image = static_cast<unsigned char*>(call.image);
    for (i64 p = 0; p < call.n_pol; ++p) {
        const i64 chain = pol_chain[p];
        unsigned char* out = image + (unit.plane * call.m_pol + call.pol_map[p]) * n_pixels * kSize;
        for (i64 r = 0; r < rows; ++r) {
            const i64 row = (unit.row_begin + r) * call.n_m;
            const double* sum_re = chain < 0 ? nullptr : acc_re + (chain * rows + r) * stride;
            const double* sum_im =
                Parts == 2 && chain >= 0 ? acc_im + (chain * rows + r) * stride : nullptr;
            for (i64 q = range.begin; q < range.end;) {
                const i64 q_end = std::min(range.end, g.first[g.tile[q] + 1]);
                const i64 column = g.column[q];
                const i64 columns = g.column[q_end - 1] + g.lanes[q_end - 1] - column;
                const i64 at = 4 * (q - range.begin);
                write_columns<Scalar, Parts>(out + (row + column) * kSize, n + row + column,
                                             sum_re == nullptr ? nullptr : sum_re + at,
                                             sum_im == nullptr ? nullptr : sum_im + at, columns);
                q = q_end;
            }
        }
    }
}

void write(const Call& call, const Grid& g, const Unit& unit, const Range& range,
           const i64* pol_chain, const double* acc_re, const double* acc_im, const double* n) {
    switch (call.image_type) {
        case Element::float32:
            write_unit<float, 1>(call, g, unit, range, pol_chain, acc_re, acc_im, n);
            break;
        case Element::float64:
            write_unit<double, 1>(call, g, unit, range, pol_chain, acc_re, acc_im, n);
            break;
        case Element::complex64:
            write_unit<float, 2>(call, g, unit, range, pol_chain, acc_re, acc_im, n);
            break;
        case Element::complex128:
            write_unit<double, 2>(call, g, unit, range, pol_chain, acc_re, acc_im, n);
            break;
    }
}

unsigned char* bytes(dft_fast::Buffer& buffer, i64 count) {
    return reinterpret_cast<unsigned char*>(buffer.get((count + 7) / 8));
}

// ------------------------------------------------------------- engine XA
// (FD 3.3): a call whose grid folds. Per plane with samples, units of
// (plane, band of row classes, tile of column classes) on the team, each
// running its plane's w == 0 samples in blocks of kXaBlock (the routines'
// xa_z_block) into its C tile and its w != 0 samples in blocks of kXaBlockN
// (xa_n_block) into its C_N tile, then combining the slots into its pixels
// and writing them with engine IR's write.

// One unit of engine XA (FD 3.3.7): a plane with samples, the row classes
// row_list[band_begin .. band_end - 1] (the classes with a member among the
// part's rows) and the column classes tile_begin .. tile_end - 1.
struct XaWork {
    i64 plane, band_begin, band_end, tile_begin, tile_end;
};

// Per worker: the scratch of a unit (XaUnit), its C and C_N tiles, the
// representatives' l and m of its classes and n - 1 at their pairs.
struct XaScratch {
    dft_fast::Buffer u_split, v_split, row_table, column_table, a_panel, c, l, m;
    dft_fast::Buffer c_n, nu, n_rows, n_columns, n_stage;
};

// The slots of the N part per (row class, chain): 8 for dft_image, 4 for
// the uv sampling (FD 3.3.4).
constexpr i64 xa_slots(bool image_entry) {
    return image_entry ? 8 : 4;
}

// The cuts of n classes into parts (FD 3.3.7): `size` classes each (the
// last part the rest) when size > 0 (the knob), else `parts` parts as even
// as integers allow.
std::vector<i64> xa_cuts(i64 n, i64 parts, i64 size) {
    std::vector<i64> cuts;
    if (size > 0) {
        for (i64 at = 0; at < n; at += size) cuts.push_back(at);
    } else {
        for (i64 part = 0; part < parts; ++part) cuts.push_back(part * n / parts);
    }
    cuts.push_back(n);
    return cuts;
}

// The production numbers of bands and tiles (FD 3.3.7): bands of at most
// max_band row classes and tiles of at most kXaMaxTile column classes, then
// narrowed until the planes with samples have at least `units` units (2 per
// worker; with shared tables, xa_units per worker): the larger of a band's
// and a tile's classes first (bands_first: the bands first, as with shared
// tables, where a narrower band costs no table and a narrower tile rebuilds
// every band's A panels once more), a band only while the largest band of
// the next split keeps at least 2 classes and a tile while the largest tile
// keeps at least 3 (one panel of 6 GEMM columns). xa_cuts then cuts as
// evenly as integers allow, so the narrowed bands hold at least 1 class
// each and the narrowed tiles at least 2.
std::pair<i64, i64> xa_split(i64 row_classes, i64 column_classes, i64 max_band, i64 planes,
                             i64 units, bool bands_first) {
    const auto ceiling = [](i64 a, i64 b) { return (a + b - 1) / b; };
    i64 bands = ceiling(row_classes, max_band), tiles = ceiling(column_classes, kXaMaxTile);
    while (planes * bands * tiles < units) {
        const bool band_narrows = ceiling(row_classes, bands + 1) >= 2;
        const bool tile_narrows = ceiling(column_classes, tiles + 1) >= 3;
        const bool band_wider =
            bands_first || ceiling(row_classes, bands) >= ceiling(column_classes, tiles);
        if (band_narrows && (band_wider || !tile_narrows)) {
            ++bands;
        } else if (tile_narrows) {
            ++tiles;
        } else {
            break;
        }
    }
    return {bands, tiles};
}

// IR's add of one pixel (add_to_pixel, cpp:178-187, at any alignment): the
// values n re (and n im) narrowed to the image's part type, then added part
// by part.
template <typename Scalar, int Parts>
inline void add_pixel(unsigned char* out, double n, double re, double im) {
    Scalar x[Parts];
    std::memcpy(x, out, sizeof x);
    x[0] += static_cast<Scalar>(n * re);
    if constexpr (Parts == 2) x[1] += static_cast<Scalar>(n * im);
    std::memcpy(out, x, sizeof x);
}

// A unit's two tiles after its last block: C_Z (c, by GEMM columns, ldc) when
// its plane has w == 0 samples, else null, and C_N (c_n, ldn = 4 quads) when
// it has w != 0 samples, else null (XaUnit's layouts).
struct XaTiles {
    const double* c;
    i64 ldc;
    const double* c_n;
    i64 ldn;
};

// The slots S = C_Z + C_N of row class i, chain h and column class j of a
// unit (FD 3.3.5), for the parts the plane has (C_Z alone, C_N alone, or
// their sum), in the N part's order: dft_image S1c, S2c, S3s, S4s, S3c, S4c,
// S1s, S2s, whose C_Z elements are the GEMM's (part, cos | sin) = (0, cos),
// (1, cos), (2, sin), (3, sin), (2, cos), (3, cos), (0, sin), (1, sin); the uv
// sampling U1 = (0, cos), U2 = (1, sin) and U3, U4 (C_N's alone, formed only
// when the plane has w != 0 samples).
template <bool Image>
inline void xa_slots_of(const XaTiles& tiles, i64 i, i64 h, i64 n_chains, i64 j, double* slot) {
    constexpr i64 kParts = Image ? 4 : 2;
    constexpr i64 kSlots = xa_slots(Image);
    // (part, sin) of the C_Z element of each slot (the uv sampling's: (s, s))
    constexpr i64 kPart[8] = {0, 1, 2, 3, 2, 3, 0, 1};
    constexpr i64 kSin[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    constexpr i64 kZSlots = Image ? 8 : 2;
    const double* z = tiles.c == nullptr ? nullptr : tiles.c + (i * n_chains + h) * kParts;
    const double* nn = tiles.c_n == nullptr ? nullptr
                                            : tiles.c_n + (i * n_chains + h) * kSlots * tiles.ldn + j;
    for (i64 s = 0; s < kSlots; ++s) {
        if (s < kZSlots && z != nullptr) {
            const i64 part = Image ? kPart[s] : s;
            const i64 sin = Image ? kSin[s] : s;
            slot[s] = z[(2 * j + sin) * tiles.ldc + part];
            if (nn != nullptr) slot[s] = slot[s] + nn[s * tiles.ldn];
        } else if (nn != nullptr) {
            slot[s] = nn[s * tiles.ldn];
        } else {
            slot[s] = 0.0;  // the uv sampling's U3, U4 without an N part: never read
        }
    }
}

// The combination and write of a unit (FD 3.3.5), after its last block: for
// every visibility polarization p in order, every pixel (sigma l_a, tau m_b)
// of the unit's class pairs among the part's rows (sigma, tau = +1 at the
// representative, -1 at the mirror; +1 alone for a class of one entry) gets
// n times the combination of its chain's slots (xa_slots_of), left to right,
//     dft_image: Re = (S1c + sigma S2c) + tau (S3s - sigma S4s),
//                Im = (S3c - sigma S4c) - tau (S1s + sigma S2s),
//     the uv sampling: Re = (U1 - (sigma tau) U2) + (sigma U3 + tau U4)
//                      with an N part, else U1 - (sigma tau) U2,
// added with IR's write; a polarization without a chain gets n (+0) added
// (the combination of +0 slots is +0 for every sign).
template <typename Scalar, int Parts, bool Image>
void xa_write_unit(const Call& call, const Formed& formed, const i64* row_list,
                   const XaWork& unit, const Part& part, const i64* pol_chain, i64 n_chains,
                   const XaTiles& tiles, const double* n) {
    constexpr i64 kSize = Parts * sizeof(Scalar);
    const i64 n_pixels = call.n_l * call.n_m;
    auto* image = static_cast<unsigned char*>(call.image);
    double s[8];
    for (i64 p = 0; p < call.n_pol; ++p) {
        const i64 chain = pol_chain[p];
        unsigned char* out = image + (unit.plane * call.m_pol + call.pol_map[p]) * n_pixels * kSize;
        for (i64 i = 0; i < unit.band_end - unit.band_begin; ++i) {
            const i64 a = row_list[unit.band_begin + i];
            for (int sg = 0; sg < 2; ++sg) {
                const i64 row = sg == 0 ? formed.rows.representative[a] : formed.rows.mirror[a];
                if (row < part.row_begin || row >= part.row_end) continue;  // mirror -1 too
                const double sigma = sg == 0 ? 1.0 : -1.0;
                for (i64 j = 0; j < unit.tile_end - unit.tile_begin; ++j) {
                    const i64 b = unit.tile_begin + j;
                    if (chain >= 0) xa_slots_of<Image>(tiles, i, chain, n_chains, j, s);
                    for (int tg = 0; tg < 2; ++tg) {
                        const i64 column =
                            tg == 0 ? formed.columns.representative[b] : formed.columns.mirror[b];
                        if (column < 0) continue;
                        const double tau = tg == 0 ? 1.0 : -1.0;
                        double re = 0.0, im = 0.0;
                        if (chain >= 0) {
                            if constexpr (Image) {
                                re = (s[0] + sigma * s[1]) + tau * (s[2] - sigma * s[3]);
                                im = (s[4] - sigma * s[5]) - tau * (s[6] + sigma * s[7]);
                            } else {
                                re = s[0] - (sigma * tau) * s[1];
                                if (tiles.c_n != nullptr) re = re + (sigma * s[2] + tau * s[3]);
                            }
                        }
                        const i64 pixel = row * call.n_m + column;
                        add_pixel<Scalar, Parts>(out + pixel * kSize, n[pixel], re, im);
                    }
                }
            }
        }
    }
}

template <bool Image>
void xa_write_typed(const Call& call, const Formed& formed, const i64* row_list,
                    const XaWork& unit, const Part& part, const i64* pol_chain, i64 n_chains,
                    const XaTiles& tiles, const double* n) {
    switch (call.image_type) {
        case Element::float32:
            return xa_write_unit<float, 1, Image>(call, formed, row_list, unit, part, pol_chain,
                                                  n_chains, tiles, n);
        case Element::float64:
            return xa_write_unit<double, 1, Image>(call, formed, row_list, unit, part, pol_chain,
                                                   n_chains, tiles, n);
        case Element::complex64:
            return xa_write_unit<float, 2, Image>(call, formed, row_list, unit, part, pol_chain,
                                                  n_chains, tiles, n);
        case Element::complex128:
            return xa_write_unit<double, 2, Image>(call, formed, row_list, unit, part, pol_chain,
                                                   n_chains, tiles, n);
    }
}

// How the units of a call get their Z part's tables (FD 3.3.7, bit-neutral:
// a table's values are those of its class and sample whoever computes them):
// each unit its own (xa_z_block, per block), or, where the units were
// narrowed for the workers (each would recompute its band's and tile's
// tables), once per (plane, block) for every class in a first Team.run
// (xa_z_table) that the units' GEMMs (xa_z_gemm) share in a second, in
// rounds of blocks, each unit's C tile kept between the rounds. Shared where
// the C tiles of a plane's units fit workers x kXaSharedBytes, and the
// rounds' tables the same; the knob forces either.
constexpr i64 kXaSharedBytes = i64{1} << 20;
// The classes of one item of the shared tables' Team.run.
constexpr i64 kXaTableChunk = 16;

// Engine XA's call (decide_call has formed n, n - 1 where a kept sample has
// w != 0, the classes and the plane starts). As engine IR's: everything that
// can fail before the first write (declined on a failure), then pass 2 into
// the samples and a copy of the normalization (declined if the values fail
// their checks), the Z and N lists, the shared tables' buffers (declined if
// they cannot be allocated), the copy written, the chains, and the units on
// the team: in one Team.run (each unit its own tables), or plane by plane in
// rounds (the shared tables, then the units' GEMMs) and a last Team.run (the
// units' N parts and writes).
Path run_xa(const Call& call, const Part& part, const Knobs& knobs, const Kernels& routines,
            const Decision& d, const std::vector<i64>& plane_start, Formed& formed) {
    const i64 planes = n_planes(call);
    const bool image_entry = call.entry == Entry::image;
    const int components = image_entry ? 2 : 1;
    const i64 parts = 2 * components;  // GEMM rows per (row class, chain)
    std::vector<i64> cursor, z_index, z_count, row_list;
    std::vector<double> scale, sums;
    std::vector<unsigned char> normalization_copy;
    dft_fast::Buffer u_buffer, v_buffer, w_buffer, values_buffer;
    double *u = nullptr, *v = nullptr, *w = nullptr, *values = nullptr;
    std::vector<XaWork> units;
    std::vector<XaScratch> scratch;
    Chains chains;
    std::unique_ptr<dft_fast::Team> team;
    i64 max_band = 0, max_tile = 0, row_classes = 0, column_classes = 0;
    i64 units_per_plane = 0, c_stride = 0;
    bool shared = false;
    try {
        u = u_buffer.get(d.n_samples);
        v = v_buffer.get(d.n_samples);
        w = w_buffer.get(d.n_samples);
        values = values_buffer.get(d.n_samples * call.n_pol * components);
        scale.resize(static_cast<std::size_t>(call.n_vis_chan));
        cursor.resize(static_cast<std::size_t>(planes));
        sums.assign(static_cast<std::size_t>(planes * call.n_pol), 0.0);
        if (part.write_normalization) {
            normalization_copy.resize(
                static_cast<std::size_t>(planes * call.m_pol) * sizeof(double));
        }
        chains.count.resize(static_cast<std::size_t>(planes));
        chains.chain_pol.resize(static_cast<std::size_t>(planes * call.n_pol));
        chains.pol_chain.resize(chains.chain_pol.size());
        z_index.resize(static_cast<std::size_t>(d.n_samples));
        z_count.assign(static_cast<std::size_t>(planes), 0);
        // the row classes with a member among the part's rows, in class order
        const Classes& rows = formed.rows;
        for (std::size_t a = 0; a < rows.representative.size(); ++a) {
            const auto in_part = [&](i64 row) {
                return row >= part.row_begin && row < part.row_end;
            };
            if (in_part(rows.representative[a]) || in_part(rows.mirror[a])) {
                row_list.push_back(static_cast<i64>(a));
            }
        }
        row_classes = static_cast<i64>(row_list.size());
        column_classes = static_cast<i64>(formed.columns.representative.size());
        const i64 workers =
            call_workers(call.threads, d.n_samples, (part.row_end - part.row_begin) * call.n_m);
        if (d.planes_with_samples > 0 && row_classes > 0) {
            // at most kXaMaxRows GEMM rows a unit, the chains bounded by n_pol
            const i64 band_limit =
                std::clamp<i64>(kXaMaxRows / (parts * call.n_pol), 1, kXaMaxTile);
            const auto ceiling = [](i64 a, i64 b) { return (a + b - 1) / b; };
            const bool narrowed = d.planes_with_samples * ceiling(row_classes, band_limit) *
                                      ceiling(column_classes, kXaMaxTile) <
                                  2 * workers;
            // shared tables: the plane's units on their own (planes in turn)
            shared = knobs.xa_tables == XaTables::shared ||
                     (knobs.xa_tables == XaTables::automatic && narrowed);
            // shared tables: finer units, so that the dynamic loop balances
            // workers of unequal speed (S2.6)
            const i64 per_worker = knobs.xa_units > 0 ? knobs.xa_units : kXaSharedUnitsPerWorker;
            for (int attempt = 0; attempt < 2; ++attempt) {
                const auto [bands, tiles] =
                    xa_split(row_classes, column_classes, band_limit,
                             shared ? 1 : d.planes_with_samples,
                             (shared ? per_worker : 2) * workers, shared);
                const std::vector<i64> band_cuts = xa_cuts(row_classes, bands, knobs.xa_tile);
                const std::vector<i64> tile_cuts = xa_cuts(column_classes, tiles, knobs.xa_tile);
                max_band = max_tile = 0;
                for (std::size_t b = 0; b + 1 < band_cuts.size(); ++b) {
                    max_band = std::max(max_band, band_cuts[b + 1] - band_cuts[b]);
                }
                for (std::size_t t = 0; t + 1 < tile_cuts.size(); ++t) {
                    max_tile = std::max(max_tile, tile_cuts[t + 1] - tile_cuts[t]);
                }
                units_per_plane = static_cast<i64>((band_cuts.size() - 1) * (tile_cuts.size() - 1));
                c_stride = (max_band * call.n_pol * parts + 7) / 8 * 8 * 6 * ((max_tile + 2) / 3);
                const i64 limit = workers * kXaSharedBytes / static_cast<i64>(sizeof(double));
                if (shared && knobs.xa_tables == XaTables::automatic &&
                    (units_per_plane * c_stride > limit ||
                     (row_classes + column_classes) * 2 * kXaBlock > limit)) {
                    shared = false;  // the C tiles or one block's tables do not fit: own tables
                    continue;
                }
                units.clear();
                for (i64 plane = 0; plane < planes; ++plane) {
                    if (plane_start[plane + 1] == plane_start[plane]) continue;
                    for (std::size_t b = 0; b + 1 < band_cuts.size(); ++b) {
                        for (std::size_t t = 0; t + 1 < tile_cuts.size(); ++t) {
                            units.push_back({plane, band_cuts[b], band_cuts[b + 1], tile_cuts[t],
                                             tile_cuts[t + 1]});
                        }
                    }
                }
                break;
            }
        }
        const int team_workers =
            dft_fast::resolve_threads(static_cast<int>(workers), static_cast<i64>(units.size()));
        scratch.resize(static_cast<std::size_t>(team_workers));
        const i64 ldc_max = (max_band * call.n_pol * parts + 7) / 8 * 8;
        const i64 b_panels_max = (max_tile + 2) / 3;
        const i64 quads_max = (max_tile + 3) / 4;
        for (XaScratch& s : scratch) {
            if (units.empty()) break;
            s.u_split.get(3 * kXaBlock);
            s.v_split.get(3 * kXaBlock);
            s.a_panel.get(kXaBlock * 8);
            s.l.get(max_band);
            s.m.get(max_tile);
            if (!shared) {  // the unit's own tables and C tile
                s.row_table.get(max_band * kXaBlock * 2);
                s.column_table.get(max_tile * kXaBlock * 2);
                s.c.get(ldc_max * 6 * b_panels_max);
            }
            if (formed.w_terms) {  // a plane has w != 0 samples: the N part's
                s.c_n.get(max_band * call.n_pol * xa_slots(image_entry) * 4 * quads_max);
                s.nu.get(max_band * quads_max * 4);
                s.n_rows.get(max_band * kXaBlockN * 2);
                s.n_columns.get(quads_max * kXaBlockN * 8);
                s.n_stage.get(kXaBlockN * 24);
            }
        }
        team = std::make_unique<dft_fast::Team>(team_workers);
    } catch (const std::bad_alloc&) {
        return Path::declined;
    } catch (const std::system_error&) {
        return Path::declined;
    }

    // Pass 2, as engine IR's (run_call): the copy of the normalization is the
    // first write, once the values passed their checks.
    unsigned char* normalization = nullptr;
    if (part.write_normalization) {
        std::memcpy(normalization_copy.data(), call.normalization, normalization_copy.size());
        normalization = normalization_copy.data();
    }
    if (!fill<true>(call, plane_start.data(), u, v, w, values, normalization, scale, cursor,
                    sums.data())) {
        return Path::declined;
    }
    for (const double sum : sums) {
        if (sum > kSumLimit) return Path::declined;
    }
    // The Z and N lists of each plane: its w == 0 samples (-0 included), then
    // its w != 0 samples, each in stored order, by their index among the
    // plane's samples (8 N_s bytes in all).
    i64 max_z = 0;
    for (i64 plane = 0; plane < planes; ++plane) {
        const i64 k0 = plane_start[plane], k1 = plane_start[plane + 1];
        i64* list = z_index.data() + k0;
        for (i64 k = k0; k < k1; ++k) {
            if (w[k] == 0.0) list[z_count[plane]++] = k - k0;
        }
        i64 next = z_count[plane];
        for (i64 k = k0; k < k1; ++k) {
            if (w[k] != 0.0) list[next++] = k - k0;
        }
        max_z = std::max(max_z, z_count[plane]);
    }
    // The shared tables' buffers, where a plane has a Z part: the C tiles of
    // a plane's units, and the tables of a round of blocks (all classes),
    // with the representatives' l and m in class order.
    dft_fast::Buffer unit_c, round_tables, row_l, column_m;
    i64 round_blocks = 0;
    const i64 table_doubles = (row_classes + column_classes) * 2 * kXaBlock;  // one block's
    if (shared && max_z > 0) {
        try {
            const i64 limit = static_cast<i64>(scratch.size()) * kXaSharedBytes /
                              static_cast<i64>(sizeof(double));
            // the knob "shared" (tests): a block a round, every round's boundary taken
            round_blocks = knobs.xa_tables == XaTables::shared
                               ? 1
                               : std::clamp<i64>(limit / table_doubles, 1,
                                                 (max_z + kXaBlock - 1) / kXaBlock);
            unit_c.get(units_per_plane * c_stride);
            round_tables.get(round_blocks * table_doubles);
            double* l = row_l.get(row_classes);
            double* m = column_m.get(column_classes);
            for (i64 i = 0; i < row_classes; ++i) {
                l[i] = call.l[formed.rows.representative[row_list[i]]];
            }
            for (i64 j = 0; j < column_classes; ++j) {
                m[j] = call.m[formed.columns.representative[j]];
            }
        } catch (const std::bad_alloc&) {
            return Path::declined;
        }
    }
    if (part.write_normalization) {
        std::memcpy(call.normalization, normalization_copy.data(), normalization_copy.size());
    }

    if (units.empty()) return Path::xa;
    find_chains(call, plane_start.data(), values, components, knobs.share_chains, chains);
    const double* n = formed.n.get(0);
    const double* n_minus_one = formed.w_terms ? formed.n_minus_one.get(0) : nullptr;
    const i64 slots = xa_slots(image_entry);

    // A unit's view (XaUnit): its plane's samples, chains and classes, the
    // worker's scratch; the Z part's tables and C tile are set by the caller.
    const auto unit_view = [&](const XaWork& unit, XaScratch& s) {
        const i64 k0 = plane_start[unit.plane];
        const i64 rows = unit.band_end - unit.band_begin;
        const i64 columns = unit.tile_end - unit.tile_begin;
        XaUnit view{};
        view.u = u + k0;
        view.v = v + k0;
        view.w = w + k0;
        view.values = values + k0 * call.n_pol * components;
        view.z_index = z_index.data() + k0;
        view.n_index = z_index.data() + k0 + z_count[unit.plane];
        view.n_pol = call.n_pol;
        view.chains = chains.count[unit.plane];
        view.chain_pol = chains.chain_pol.data() + unit.plane * call.n_pol;
        view.components = components;
        view.core = knobs.core;
        view.rows = rows;
        view.columns = columns;
        view.ldc = (rows * view.chains * parts + 7) / 8 * 8;  // <= the scratch's
        view.quads = (columns + 3) / 4;
        view.u_split = s.u_split.get(0);
        view.v_split = s.v_split.get(0);
        view.a_panel = s.a_panel.get(0);
        double* l = s.l.get(0);
        double* m = s.m.get(0);
        for (i64 i = 0; i < rows; ++i) {
            l[i] = call.l[formed.rows.representative[row_list[unit.band_begin + i]]];
        }
        for (i64 j = 0; j < columns; ++j) {
            m[j] = call.m[formed.columns.representative[unit.tile_begin + j]];
        }
        view.l = l;
        view.m = m;
        return view;
    };
    // A unit after its Z part (c: its C tile, null without one): its N part,
    // then the combination and write.
    const auto finish_unit = [&](const XaWork& unit, XaScratch& s, XaUnit& view,
                                 const double* c) {
        const i64 k0 = plane_start[unit.plane];
        const i64 n_part = plane_start[unit.plane + 1] - k0 - z_count[unit.plane];
        XaTiles tiles{c, view.ldc, nullptr, 4 * view.quads};
        if (view.chains > 0 && n_part > 0) {
            // n - 1 at the representatives of the band's row classes and
            // the tile's quads of column classes (+0 past the last)
            double* nu = s.nu.get(0);
            for (i64 i = 0; i < view.rows; ++i) {
                const i64 row = formed.rows.representative[row_list[unit.band_begin + i]];
                for (i64 j = 0; j < 4 * view.quads; ++j) {
                    nu[4 * i * view.quads + j] =
                        j < view.columns
                            ? n_minus_one[row * call.n_m +
                                          formed.columns.representative[unit.tile_begin + j]]
                            : 0.0;
                }
            }
            view.nu = nu;
            view.c_n = s.c_n.get(0);
            view.n_rows = s.n_rows.get(0);
            view.n_columns = s.n_columns.get(0);
            view.n_stage = s.n_stage.get(0);
            std::fill(view.c_n, view.c_n + view.rows * view.chains * slots * 4 * view.quads, 0.0);
            for (i64 first = 0; first < n_part; first += kXaBlockN) {
                routines.xa_n_block(view, first, std::min(kXaBlockN, n_part - first));
            }
            tiles.c_n = view.c_n;
        }
        const i64* pol_chain = chains.pol_chain.data() + unit.plane * call.n_pol;
        if (image_entry) {
            xa_write_typed<true>(call, formed, row_list.data(), unit, part, pol_chain,
                                 view.chains, tiles, n);
        } else {
            xa_write_typed<false>(call, formed, row_list.data(), unit, part, pol_chain,
                                  view.chains, tiles, n);
        }
    };

    if (!shared) {  // one Team.run: each unit its own tables, per block
        team->run(static_cast<i64>(units.size()), [&](int worker, i64 item) {
            const XaWork& unit = units[static_cast<std::size_t>(item)];
            XaScratch& s = scratch[static_cast<std::size_t>(worker)];
            XaUnit view = unit_view(unit, s);
            const i64 z = z_count[unit.plane];
            const double* c = nullptr;
            if (view.chains > 0 && z > 0) {
                view.c = s.c.get(0);
                view.row_table = s.row_table.get(0);
                view.row_stride = 2 * kXaBlock;
                view.column_table = s.column_table.get(0);
                view.column_stride = 2 * kXaBlock;
                std::fill(view.c, view.c + view.ldc * 6 * ((view.columns + 2) / 3), 0.0);
                for (i64 first = 0; first < z; first += kXaBlock) {
                    routines.xa_z_block(view, first, std::min(kXaBlock, z - first));
                }
                c = view.c;
            }
            finish_unit(unit, s, view, c);
        });
        return Path::xa;
    }
    // The shared tables, plane by plane (units are in plane order).
    const i64 chunks = (row_classes + kXaTableChunk - 1) / kXaTableChunk +
                       (column_classes + kXaTableChunk - 1) / kXaTableChunk;
    for (std::size_t begin = 0; begin < units.size(); begin += static_cast<std::size_t>(units_per_plane)) {
        const i64 plane = units[begin].plane;
        const i64 k0 = plane_start[plane];
        const i64 z = z_count[plane];
        const XaWork* plane_units = units.data() + begin;
        const bool z_part = chains.count[plane] > 0 && z > 0;
        if (z_part) {
            std::fill(unit_c.get(0), unit_c.get(0) + units_per_plane * c_stride, 0.0);
        }
        const i64 blocks = z_part ? (z + kXaBlock - 1) / kXaBlock : 0;
        for (i64 first_block = 0; first_block < blocks; first_block += round_blocks) {
            const i64 in_round = std::min(round_blocks, blocks - first_block);
            // the round's tables: per block, every row class's (u), then every column class's (v)
            team->run(in_round * chunks, [&](int worker, i64 item) {
                XaScratch& s = scratch[static_cast<std::size_t>(worker)];
                const i64 block = item / chunks, chunk = item % chunks;
                const i64 first = (first_block + block) * kXaBlock;
                const i64 count = std::min(kXaBlock, z - first);
                double* table = round_tables.get(0) + block * table_doubles;
                const i64* index = z_index.data() + k0 + first;
                const i64 row_chunks = (row_classes + kXaTableChunk - 1) / kXaTableChunk;
                if (chunk < row_chunks) {
                    const i64 a = chunk * kXaTableChunk;
                    routines.xa_z_table(u + k0, index, count, row_l.get(0) + a,
                                        std::min(kXaTableChunk, row_classes - a),
                                        table + a * 2 * kXaBlock, 2 * kXaBlock, s.u_split.get(0));
                } else {
                    const i64 b = (chunk - row_chunks) * kXaTableChunk;
                    routines.xa_z_table(v + k0, index, count, column_m.get(0) + b,
                                        std::min(kXaTableChunk, column_classes - b),
                                        table + (row_classes + b) * 2 * kXaBlock, 2 * kXaBlock,
                                        s.v_split.get(0));
                }
            });
            // the units' GEMMs of the round's blocks, into their kept C tiles
            team->run(units_per_plane, [&](int worker, i64 item) {
                const XaWork& unit = plane_units[item];
                XaScratch& s = scratch[static_cast<std::size_t>(worker)];
                XaUnit view = unit_view(unit, s);
                view.c = unit_c.get(0) + item * c_stride;
                view.row_stride = view.column_stride = 2 * kXaBlock;
                for (i64 block = 0; block < in_round; ++block) {
                    const i64 first = (first_block + block) * kXaBlock;
                    double* table = round_tables.get(0) + block * table_doubles;
                    view.row_table = table + unit.band_begin * 2 * kXaBlock;
                    view.column_table = table + (row_classes + unit.tile_begin) * 2 * kXaBlock;
                    routines.xa_z_gemm(view, first, std::min(kXaBlock, z - first));
                }
            });
        }
        // the units' N parts and writes
        team->run(units_per_plane, [&](int worker, i64 item) {
            const XaWork& unit = plane_units[item];
            XaScratch& s = scratch[static_cast<std::size_t>(worker)];
            XaUnit view = unit_view(unit, s);
            finish_unit(unit, s, view, z_part ? unit_c.get(0) + item * c_stride : nullptr);
        });
    }
    return Path::xa;
}

Path run_call(const Call& call, Engine engine, Isa isa, const Part& part, const Knobs& knobs) {
    const Kernels& routines = kernels(isa);
    const i64 planes = n_planes(call);
    const int components = call.entry == Entry::image ? 2 : 1;
    const bool complex_image =
        call.image_type == Element::complex64 || call.image_type == Element::complex128;
    const i64 block = knobs.block > 0 ? knobs.block : kMaxBlock;
    // Everything that can fail, before the first write.
    std::vector<i64> plane_start, cursor;
    std::vector<double> scale, sums;
    std::vector<unsigned char> normalization_copy;
    // the samples (fill sets every value of a kept sample) and the geometry
    // (formed once, by decide_call), not value-initialized
    dft_fast::Buffer u_buffer, v_buffer, w_buffer, values_buffer;
    Formed formed;
    double *u = nullptr, *v = nullptr, *w = nullptr, *values = nullptr;
    dft_fast::Buffer m_grid, nm1_grid;
    double* m_pad = nullptr;
    double* nm1_pad = nullptr;
    std::vector<unsigned char> vector_tile, vector_last_lane;
    Grid g;
    std::vector<Range> ranges;
    std::vector<Unit> units;
    std::vector<Scratch> scratch;
    Chains chains;
    std::unique_ptr<dft_fast::Team> team;
    Tiling tiles{};
    i64 band = 4, max_vectors = 0, max_tiles = 0;
    Decision d{Path::declined, Reason::empty, 0, 0, 0, 0.0};
    try {
        plane_start.resize(static_cast<std::size_t>(planes + 1));
        d = decide_call(call, engine, plane_start.data(), routines, &formed, false, false);
    } catch (const std::bad_alloc&) {
        return Path::declined;
    } catch (const std::system_error&) {
        return Path::declined;
    }
    if (d.path == Path::declined) return Path::declined;  // n_l n_m = 0 among them
    // Engine XA after the catch clauses, as engine IR's code from its first
    // write on: run_xa declines its own allocation failures before it writes,
    // and an exception after its first write propagates (the binding's error)
    // instead of declining a call already written, which the wrapper would
    // then run again by the reference.
    if (d.path == Path::xa) return run_xa(call, part, knobs, routines, d, plane_start, formed);
    try {
        tiles = tiling(call.n_l, call.n_m);
        u = u_buffer.get(d.n_samples);
        v = v_buffer.get(d.n_samples);
        w = w_buffer.get(d.n_samples);
        values = values_buffer.get(d.n_samples * call.n_pol * components);
        scale.resize(static_cast<std::size_t>(call.n_vis_chan));
        cursor.resize(static_cast<std::size_t>(planes));
        sums.assign(static_cast<std::size_t>(planes * call.n_pol), 0.0);
        if (part.write_normalization) {
            normalization_copy.resize(
                static_cast<std::size_t>(planes * call.m_pol) * sizeof(double));
        }
        chains.count.resize(static_cast<std::size_t>(planes));
        chains.chain_pol.resize(static_cast<std::size_t>(planes * call.n_pol));
        chains.pol_chain.resize(chains.chain_pol.size());
        const i64 workers =
            call_workers(call.threads, d.n_samples, (part.row_end - part.row_begin) * call.n_m);
        if (d.planes_with_samples > 0 && part.row_end > part.row_begin) {
            band = band_rows(knobs, call.n_l);
            g = grid(tiles, call.n_m);
            ranges = column_ranges(g, tiles.column_tiles, band,
                                   column_vectors(knobs, workers, d.planes_with_samples,
                                                  call.n_l, band, g, tiles.column_tiles));
            for (i64 plane = 0; plane < planes; ++plane) {
                if (plane_start[plane + 1] == plane_start[plane]) continue;
                for (i64 b = part.row_begin / band * band; b < part.row_end; b += band) {
                    const i64 row_begin = std::max(b, part.row_begin);
                    const i64 row_end = std::min(b + band, part.row_end);
                    for (std::size_t r = 0; r < ranges.size(); ++r) {
                        units.push_back({plane, row_begin, row_end, r});
                    }
                }
            }
        }
        if (!units.empty()) {
            // The geometry of the part's rows on the padded grid: m, and (where
            // a term reads it) n - 1 copied from decide_call's (n per pixel is
            // decide_call's too).
            const i64 grid_stride = 4 * g.vectors;
            m_pad = m_grid.get(grid_stride);
            vector_tile.resize(static_cast<std::size_t>(g.vectors));
            vector_last_lane.resize(static_cast<std::size_t>(g.vectors));
            for (const Range& range : ranges) {
                for (i64 q = range.begin; q < range.end; ++q) {
                    vector_tile[q] = static_cast<unsigned char>(g.tile[q] - range.first_tile);
                    vector_last_lane[q] = static_cast<unsigned char>(g.lanes[q] - 1);
                }
                max_vectors = std::max(max_vectors, range.end - range.begin);
                max_tiles = std::max(max_tiles, range.tiles);
            }
            for (i64 q = 0; q < g.vectors; ++q) {
                for (i64 lane = 0; lane < 4; ++lane) {
                    m_pad[4 * q + lane] = call.m[g.column[q] + std::min(lane, g.lanes[q] - 1)];
                }
            }
            if (formed.w_terms) {
                const double* nm1 = formed.n_minus_one.get(0);
                nm1_pad = nm1_grid.get(call.n_l * grid_stride);
                for (i64 i = part.row_begin; i < part.row_end; ++i) {
                    const double* nm1_pixels = nm1 + i * call.n_m;
                    double* nm1_row = nm1_pad + i * grid_stride;
                    for (i64 q = 0; q < g.vectors; ++q) {
                        for (i64 lane = 0; lane < 4; ++lane) {
                            nm1_row[4 * q + lane] =
                                nm1_pixels[g.column[q] + std::min(lane, g.lanes[q] - 1)];
                        }
                    }
                }
            }
        }
        const int team_workers =
            dft_fast::resolve_threads(static_cast<int>(workers), static_cast<i64>(units.size()));
        scratch.resize(static_cast<std::size_t>(team_workers));
        const i64 sum_count = call.n_pol * band * 4 * max_vectors;  // per worker
        for (Scratch& s : scratch) {
            if (units.empty()) break;
            s.row_turns.get(band * kMaxBlock);
            s.row_cos.get(band * kMaxBlock);
            s.row_sin.get(band * kMaxBlock);
            s.column_turns.get(max_vectors * kMaxBlock * 4);
            s.column_cos.get(max_vectors * kMaxBlock * 4);
            s.column_sin.get(max_vectors * kMaxBlock * 4);
            if (formed.w_terms) {  // stage P and stage A, for the blocks with w != 0
                s.stage.get(kMaxBlock * 8);
                bytes(s.paths, kMaxBlock * ((band + 3) / 4) * max_tiles);
            }
            bytes(s.phasors, kMaxBlock);
            s.acc_re.get(sum_count);
            if (complex_image) s.acc_im.get(sum_count);
        }
        team = std::make_unique<dft_fast::Team>(team_workers);
    } catch (const std::bad_alloc&) {
        return Path::declined;
    } catch (const std::system_error&) {
        return Path::declined;
    }

    // Pass 2 into the samples and, when the part writes it, a copy of the
    // normalization; the values checked as they are formed (pass 1's checks,
    // which decide() makes there). A call that fails them declines with both
    // outputs untouched; else the copy (the output's bytes plus the same
    // additions in the same order) is the first write.
    unsigned char* normalization = nullptr;
    if (part.write_normalization) {
        std::memcpy(normalization_copy.data(), call.normalization, normalization_copy.size());
        normalization = normalization_copy.data();
    }
    if (!fill<true>(call, plane_start.data(), u, v, w, values, normalization, scale, cursor,
                    sums.data())) {
        return Path::declined;
    }
    for (const double sum : sums) {
        if (sum > kSumLimit) return Path::declined;
    }
    if (part.write_normalization) {
        std::memcpy(call.normalization, normalization_copy.data(), normalization_copy.size());
    }

    if (units.empty()) return Path::ir;
    find_chains(call, plane_start.data(), values, components, knobs.share_chains, chains);
    const i64 grid_stride = 4 * g.vectors;
    const double* n = formed.n.get(0);
    const double* maxima = formed.w_terms ? formed.maxima.data() : nullptr;
    team->run(static_cast<i64>(units.size()), [&](int worker, i64 item) {
        const Unit& unit = units[static_cast<std::size_t>(item)];
        const Range& range = ranges[unit.range];
        Scratch& s = scratch[static_cast<std::size_t>(worker)];
        const i64 rows = unit.row_end - unit.row_begin;
        const i64 vectors = range.end - range.begin;
        const i64 k0 = plane_start[unit.plane], k1 = plane_start[unit.plane + 1];
        const i64 n_chains = chains.count[unit.plane];
        // without a w != 0 sample every block takes the fused kernel, which
        // reads neither n - 1, the tile maxima, the paths nor the stage
        const bool w_terms = formed.w_terms;
        const IrUnit view{u + k0,
                          v + k0,
                          w + k0,
                          values + k0 * call.n_pol * components,
                          call.n_pol,
                          n_chains,
                          chains.chain_pol.data() + unit.plane * call.n_pol,
                          components,
                          complex_image,
                          knobs.core,
                          call.l + unit.row_begin,
                          rows,
                          vectors,
                          m_pad + 4 * range.begin,
                          w_terms ? nm1_pad + unit.row_begin * grid_stride + 4 * range.begin
                                  : nullptr,
                          grid_stride,
                          w_terms ? maxima + (unit.row_begin / kTileRows) * tiles.column_tiles +
                                        range.first_tile
                                  : nullptr,
                          tiles.column_tiles,
                          range.tiles,
                          vector_tile.data() + range.begin,
                          vector_last_lane.data() + range.begin,
                          s.row_turns.get(band * kMaxBlock),
                          s.row_cos.get(band * kMaxBlock),
                          s.row_sin.get(band * kMaxBlock),
                          s.column_turns.get(max_vectors * kMaxBlock * 4),
                          s.column_cos.get(max_vectors * kMaxBlock * 4),
                          s.column_sin.get(max_vectors * kMaxBlock * 4),
                          w_terms ? s.stage.get(kMaxBlock * 8) : nullptr,
                          w_terms ? bytes(s.paths, kMaxBlock * ((band + 3) / 4) * max_tiles)
                                  : nullptr,
                          bytes(s.phasors, kMaxBlock),
                          s.acc_re.get(call.n_pol * band * 4 * max_vectors),
                          complex_image ? s.acc_im.get(call.n_pol * band * 4 * max_vectors)
                                        : nullptr};
        // the chains' sums: from +0 in the first block (FD 3.2.4), in memory
        // between blocks
        for (i64 k = 0; k < k1 - k0; k += block) {
            routines.ir_block(view, k, std::min(block, k1 - k0 - k));
        }
        write(call, g, unit, range, chains.pol_chain.data() + unit.plane * call.n_pol,
              view.acc_re, view.acc_im, n);  // after the last block
    });
    return Path::ir;
}

}  // namespace

Decision decide(const Call& call, Engine engine, i64* plane_start) {
    try {
        return decide_call(call, engine, plane_start, kernels(Isa::generic), nullptr, true, true);
    } catch (const std::bad_alloc&) {
        return {Path::declined, Reason::resources, 0, 0, 0, 0.0};
    }
}

Path run(const Call& call, Engine engine, Isa isa, const Part& part, const Knobs& knobs) {
    return run_call(call, engine, isa, part, knobs);
}

void pack(const Call& call, const i64* plane_start, double* u, double* v, double* w,
          double* values, bool write_normalization) {
    std::vector<double> scale(static_cast<std::size_t>(call.n_vis_chan));
    std::vector<i64> cursor(static_cast<std::size_t>(n_planes(call)));
    fill<false>(call, plane_start, u, v, w, values,
                write_normalization ? static_cast<unsigned char*>(call.normalization) : nullptr,
                scale, cursor);
}

const Kernels& kernels(Isa isa) {
#if defined(DFT_IMAGE_FAST_AVX2)
    if (isa == Isa::avx2) {
        static const Kernels avx2 = avx2_kernels();  // made by the first AVX2 call only
        return avx2;
    }
#endif
    static_cast<void>(isa);  // read in a build with the AVX2 routines only
    static const Kernels generic = generic_kernels();
    return generic;
}

// params: replaced by best_isa() of fast/common/isa.hpp at the merge
Isa best_isa() {
#if defined(DFT_IMAGE_FAST_AVX2)
    if (__builtin_cpu_supports("avx2")) return Isa::avx2;
#endif
    return Isa::generic;
}

}  // namespace dft_image_fast
