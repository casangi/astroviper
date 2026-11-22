// Path B of the fast dft_predict (dft_exact_w.hpp): its driver, and engine R, the reference's
// own arithmetic, vectorised across samples (engine O's planes are packed and summed by
// dft_orbits.cpp, where the call's _engine option forces engine O).
//
// The reference (processing_functions/imaging/gridders/direct_fourier_transform_cpp/src/
// direct_fourier_transform.cpp) predicts a sample by one sequential sum per visibility
// polarization, from +0, over the pixels where some model polarization is non-zero, in
// row-major order, of W (cos + i sin) of turns = (u l + v m) + w (n - 1), with n and n - 1
// formed by direction_n, W = M / n and cos and sin by cos_sin_of_turns. Engine R forms the
// same values and performs the same IEEE operations in the same order (dft_b_kernels.inc),
// kLanes samples at once, one per lane:
//
// * its pixels are those of the plane that are non-zero in a referenced component
//   (PlaneLayout::nonzero_pixels), in row-major order; the reference's other pixels add only
//   zero terms, and a sum that starts at +0 is never -0, so adding +0 or -0 to it changes
//   nothing;
// * its sums are the plane's chains (Chains): polarizations of bitwise equal values have the
//   same terms, so one sum serves them all;
// * an item of kItemSamples samples runs its sums over the kept rows and their blocks of up to
//   kPixelBlock pixels, carried in memory from block to block, then writes its samples as path
//   S does (write_samples, which narrows the sums as the reference does and keeps NaN values).
//
// So every value written is the reference's, bit for bit, and a sample's bits do not depend
// on the threads, the items or the ISA, nor on how the rows and channels are split between
// calls that take path B. Every buffer is allocated (engine O's after its counting pass), the
// team started and every plane's pixels counted (and checked against its layout) before the
// first write, so that a call that cannot have them declines with vis_data untouched, and after
// it nothing can fail (but a bug: engine O's packing checks itself against its count).

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

#include "dft_exact_w.hpp"
#include "strict_fp.hpp"

namespace dft_fast {

namespace {

// Samples per item (one lane group) and pixels per block of phasors, as tuned in the
// prototype (Cygnus A and HL Tau, Zen 3). Any values give the same bits.
constexpr i64 kItemSamples = kLanes;
constexpr i64 kPixelBlock = 64;

}  // namespace

Chains chains_of(const PlaneLayout& layout, const i64* pol_map, i64 n_pol) {
    Chains chains;
    chains.correlations.assign(static_cast<std::size_t>(n_pol), {});
    std::vector<i64> first;  // per chain: its first visibility polarization
    for (i64 p = 0; p < n_pol; ++p) {
        const PlaneLayout::Correlation& c = layout.correlations[p];
        if (c.re < 0 && c.im < 0) continue;  // zero everywhere: no chain, +0 + 0i
        std::size_t chain = 0;
        for (; chain < first.size(); ++chain) {
            const PlaneLayout::Correlation& d = layout.correlations[first[chain]];
            if (d.re == c.re && d.im == c.im && (c.re < 0 || d.re_sign == c.re_sign) &&
                (c.im < 0 || d.im_sign == c.im_sign))
                break;
        }
        if (chain == first.size()) {
            first.push_back(p);
            chains.pols.push_back(pol_map[p]);
        }
        chains.correlations[p].re = static_cast<int>(chain);  // re_sign 1.0, im -1
    }
    return chains;
}

template <typename ModelT, typename VisT>
void predict_exact_w(const Call& call, const Samples& samples, const std::vector<Plane>& planes,
                     const double* scale) {
    constexpr int kParts = kComplex<ModelT> ? 2 : 1;
    const Kernels& routines = kernels(call.isa);
    const auto* model = static_cast<const ModelT*>(call.model);
    const i64 n_pixels = call.n_l * call.n_m;
    const i64 plane_size = call.m_pol * n_pixels;
    auto n_items = [](const Plane& plane) {
        return round_up(plane.n_samples, kItemSamples) / kItemSamples;
    };
    auto values_of = [&](const Plane& plane) {
        return model + (plane.a_time * call.m_chan + plane.a_chan) * plane_size;
    };
    const std::size_t n_planes = planes.size();
    const std::vector<BEngine> engines(n_planes, path_b_engine(call));
    auto is_o = [&](std::size_t index) { return engines[index] == BEngine::O; };

    // Everything that can fail first (std::bad_alloc, std::system_error), before the first
    // write. The counting pass of every plane of engine O, on a team of its own (its loop runs
    // over the plane's row classes, at most its kept rows; the call's team below is sized from
    // the tile rows that it counts). Then the chains and the row starts of every plane of
    // engine R, the packed pixels of its largest plane (m, n - 1 and W per chain and part), the
    // room of engine O's layout for its largest plane, the buffers of every worker, and the
    // team: processing_function_threads resolved as the reference resolves it, against the most
    // work of a plane (its items, or for its packing its kept rows (R) or tile rows (O)), as
    // path S does. A call of fewer rows than threads can so have more workers than the
    // reference starts (one per row at most), but never more than processing_function_threads
    // (for <= 0, the hardware concurrency).
    std::vector<OCounts> counts(n_planes);  // engine O's planes: their counting pass
    i64 max_o_rows = -1;
    for (std::size_t index = 0; index < n_planes; ++index) {
        if (is_o(index))
            max_o_rows = std::max(max_o_rows, static_cast<i64>(planes[index].layout.rows.size()));
    }
    if (max_o_rows >= 0) {
        Team counting(resolve_threads(call.threads, max_o_rows));
        for (std::size_t index = 0; index < n_planes; ++index) {
            if (!is_o(index)) continue;
            const Plane& plane = planes[index];
            counts[index] = count_orbits(values_of(plane), call.n_l, call.n_m, plane.layout, call.l,
                                         call.m, call.pol_map, call.n_pol, counting);
        }
    }
    std::vector<Chains> chains(n_planes);               // engine R's planes: their chains
    std::vector<std::vector<i64>> row_start(n_planes);  // and their kept rows' first pixels
    OLayout packed;
    i64 max_pixels = 0, max_chains = 0, max_components = 0;
    int workers = 1;
    bool any_r = false;
    for (std::size_t index = 0; index < n_planes; ++index) {
        const Plane& plane = planes[index];
        if (is_o(index)) {
            const OCounts& plane_counts = counts[index];
            packed.reserve(plane_counts);
            max_components = std::max(max_components, plane_counts.n_components);
            workers = std::max(workers, resolve_threads(call.threads,
                                                        std::max(orbit_items(plane),
                                                                 plane_counts.n_tile_rows)));
            continue;
        }
        any_r = true;
        const auto n_rows = static_cast<i64>(plane.layout.rows.size());
        chains[index] = chains_of(plane.layout, call.pol_map, call.n_pol);
        row_start[index].assign(static_cast<std::size_t>(n_rows + 1), 0);
        max_pixels = std::max(max_pixels, plane.layout.nonzero_pixels);
        max_chains = std::max(max_chains, static_cast<i64>(chains[index].pols.size()));
        workers =
            std::max(workers, resolve_threads(call.threads, std::max(n_items(plane), n_rows)));
    }
    Buffer m_buffer, nm1_buffer, weight_buffer;
    double* const m_q = m_buffer.get(max_pixels);
    double* const nm1_q = nm1_buffer.get(max_pixels);
    double* const weight = weight_buffer.get(max_pixels * max_chains * kParts);
    std::vector<BScratch> scratch(any_r ? static_cast<std::size_t>(workers) : 0);
    for (BScratch& room : scratch) {
        room.u.get(kLanes);
        room.v.get(kLanes);
        room.w.get(kLanes);
        room.sum_re.get(max_chains * kLanes);
        room.sum_im.get(max_chains * kLanes);
        room.cos_block.get(kPixelBlock * kLanes);
        room.sin_block.get(kPixelBlock * kLanes);
    }
    std::vector<OScratch> o_scratch(max_o_rows >= 0 ? static_cast<std::size_t>(workers) : 0);
    for (OScratch& room : o_scratch) reserve(room, max_components);
    Team team(workers);

    // Pass 1 of the packing of every plane of engine R, before anything is written: the kept
    // pixels of each kept row (one item per row), then the rows' starts. Their number must be
    // the layout's, for which the packed buffers are sized.
    for (std::size_t index = 0; index < n_planes; ++index) {
        if (is_o(index)) continue;
        const Plane& plane = planes[index];
        const PlaneLayout& layout = plane.layout;
        const ModelT* values = model + (plane.a_time * call.m_chan + plane.a_chan) * plane_size;
        std::vector<i64>& start = row_start[index];
        const auto n_rows = static_cast<i64>(layout.rows.size());
        team.run(n_rows, [&](int, i64 kept_row) {
            const i64 first = layout.rows[kept_row] * call.n_m;
            i64 count = 0;
            for (i64 j = 0; j < call.n_m; ++j) count += kept(values, n_pixels, first + j, layout);
            start[kept_row + 1] = count;
        });
        for (i64 r = 0; r < n_rows; ++r) start[r + 1] += start[r];
        if (start[n_rows] != layout.nonzero_pixels)
            throw std::logic_error("dft_fast: path B counted other pixels than the layout's");
    }

    // Then one plane at a time: its packing (engine R's pass 2, or engine O's records, parallel
    // over its tile rows), then its items, each writing its samples of vis_data.
    for (std::size_t index = 0; index < planes.size(); ++index) {
        const Plane& plane = planes[index];
        if (is_o(index)) {
            pack_orbits(values_of(plane), call.n_l, call.n_m, plane.layout, call.l, call.m,
                        counts[index], team, packed);
            team.run(orbit_items(plane), [&](int worker, i64 item) {
                orbit_item<VisT>(call, samples, plane, scale, packed, routines,
                                 o_scratch[static_cast<std::size_t>(worker)], item);
            });
            continue;
        }
        const PlaneLayout& layout = plane.layout;
        const Chains& chain = chains[index];
        const ModelT* values = model + (plane.a_time * call.m_chan + plane.a_chan) * plane_size;
        const std::vector<i64>& start = row_start[index];
        const auto n_rows = static_cast<i64>(layout.rows.size());
        const auto n_chains = static_cast<i64>(chain.pols.size());
        const i64 n_kept = layout.nonzero_pixels;

        // The kept pixels in the reference's order (kept rows, then columns): m, n - 1 and W =
        // M / n of every chain and part, formed as the reference's direction_n and its model
        // over n form them.
        team.run(n_rows, [&](int, i64 kept_row) {
            const i64 i = layout.rows[kept_row];
            const double l = call.l[i];
            i64 q = start[kept_row];
            for (i64 j = 0; j < call.n_m; ++j) {
                const i64 pixel = i * call.n_m + j;
                if (!kept(values, n_pixels, pixel, layout)) continue;
                const double m = call.m[j];
                const double r2 = l * l + m * m;
                const double n = std::sqrt(1.0 - r2);
                m_q[q] = m;
                nm1_q[q] = -r2 / (1.0 + n);
                for (i64 k = 0; k < n_chains; ++k) {
                    const ModelT& value = values[chain.pols[k] * n_pixels + pixel];
                    for (int part = 0; part < kParts; ++part)
                        weight[(k * kParts + part) * n_kept + q] = part_of(value, part) / n;
                }
                ++q;
            }
        });

        const i64* rows = samples.rows.data() + samples.row_start[plane.a_time];
        const i64* channels = samples.channels.data() + samples.channel_start[plane.a_chan];
        const i64 n_channels = samples.n_channels(plane.a_chan);
        team.run(n_items(plane), [&](int worker, i64 item) {
            BScratch& room = scratch[static_cast<std::size_t>(worker)];
            const i64 first = item * kItemSamples;
            const i64 count = std::min(kItemSamples, plane.n_samples - first);
            const int vectors = static_cast<int>((count + 3) / 4);
            double* u = room.u.get(kLanes);
            double* v = room.v.get(kLanes);
            double* w = room.w.get(kLanes);
            for (i64 k = 0; k < 4 * vectors; ++k) {  // the lanes past count: 0 turns, unused
                if (k < count) {
                    const double* uvw = call.uvw + 3 * rows[(first + k) / n_channels];
                    const double factor = scale[channels[(first + k) % n_channels]];
                    u[k] = uvw[0] * factor;
                    v[k] = uvw[1] * factor;
                    w[k] = uvw[2] * factor;
                } else {
                    u[k] = v[k] = w[k] = 0.0;
                }
            }
            double* sum_re = room.sum_re.get(max_chains * kLanes);
            double* sum_im = room.sum_im.get(max_chains * kLanes);
            std::fill(sum_re, sum_re + n_chains * kLanes, 0.0);
            std::fill(sum_im, sum_im + n_chains * kLanes, 0.0);
            double* cos_block = room.cos_block.get(kPixelBlock * kLanes);
            double* sin_block = room.sin_block.get(kPixelBlock * kLanes);
            for (i64 r = 0; r < n_rows; ++r) {
                const double l = call.l[layout.rows[r]];
                for (i64 b = start[r]; b < start[r + 1]; b += kPixelBlock) {
                    const i64 pixels = std::min(kPixelBlock, start[r + 1] - b);
                    routines.b_phasors(u, v, w, vectors, l, m_q + b, nm1_q + b, pixels,
                                       cos_block, sin_block);
                    for (i64 k = 0; k < n_chains; ++k) {
                        double* re = sum_re + k * kLanes;
                        double* im = sum_im + k * kLanes;
                        if constexpr (kParts == 1) {
                            routines.b_accumulate_real(weight + k * n_kept + b, cos_block,
                                                       sin_block, vectors, pixels, re, im);
                        } else {
                            routines.b_accumulate_complex(
                                weight + 2 * k * n_kept + b, weight + (2 * k + 1) * n_kept + b,
                                cos_block, sin_block, vectors, pixels, re, im);
                        }
                    }
                }
            }
            write_samples<VisT>(call, samples, plane, chain.correlations.data(), sum_re, sum_im,
                                kLanes, first, count);
        });
    }
}

#define DFT_EXACT_W_INSTANTIATE(MODELT)                                                          \
    template void predict_exact_w<MODELT, std::complex<float>>(                                  \
        const Call&, const Samples&, const std::vector<Plane>&, const double*);                  \
    template void predict_exact_w<MODELT, std::complex<double>>(                                 \
        const Call&, const Samples&, const std::vector<Plane>&, const double*);

DFT_EXACT_W_INSTANTIATE(float)
DFT_EXACT_W_INSTANTIATE(double)
DFT_EXACT_W_INSTANTIATE(std::complex<float>)
DFT_EXACT_W_INSTANTIATE(std::complex<double>)
#undef DFT_EXACT_W_INSTANTIATE

}  // namespace dft_fast
