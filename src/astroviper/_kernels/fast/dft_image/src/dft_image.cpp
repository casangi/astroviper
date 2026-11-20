// The fast DFT imager's front end and engine IR's driver (dft_image_fast.hpp).
//
// A call runs in this order, so that everything that can fail comes before
// the first write and a failed call declines with both outputs untouched:
//
//   decide     pass 1 over the samples as the reference's collect_samples
//              walks them (cpp:266-279): the kept samples per plane, and the
//              checks of the domain (range, values); then the reference's
//              tiles and their max |n - 1|, and the path. Nothing is written.
//   allocate   the samples, the geometry (n, n - 1 per pixel), the scratch
//              of every worker, and the team of workers (std::bad_alloc,
//              std::system_error: declined).
//   pass 2     the reference's collect_samples (cpp:282-318), serial: the
//              stored samples and the normalization (the first write).
//   image      engine IR's units on the team, each one (plane, the part's
//              rows of one reference tile), writing its own pixels after its
//              last sample, with the reference's write (cpp:443-454).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <system_error>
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

// direction_n of the reference (cpp:165-171).
inline void direction_n(double l, double m, double& n, double& n_minus_one) {
    const double r2 = l * l + m * m;
    n = std::sqrt(1.0 - r2);
    n_minus_one = -r2 / (1.0 + n);
}

i64 n_planes(const Call& call) {
    return call.m_time * call.m_chan;
}

// The weighted value of polarization `index` of a sample, as the reference's
// sample_value forms it (cpp:240-261): (re w, im w) of std::complex<double> *
// double, or the weight for the uv sampling; false for a sample-polarization
// that is skipped (a NaN value or a zero weight).
inline bool sample_value(const Call& call, i64 index, double* out) {
    const double weight = call.weight[index];
    if (call.entry == Entry::image) {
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

// The number of classes of an axis: pairs of entries with bitwise opposite
// non-zero values (matched in index order among equal magnitudes) count once,
// every other entry once.
i64 axis_classes(const double* x, i64 n) {
    std::vector<i64> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), i64{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](i64 a, i64 b) { return std::abs(x[a]) < std::abs(x[b]); });
    i64 pairs = 0;
    for (i64 begin = 0; begin < n;) {
        i64 end = begin + 1;
        while (end < n && std::abs(x[order[end]]) == std::abs(x[order[begin]])) ++end;
        if (x[order[begin]] != 0.0) {
            i64 positive = 0;
            for (i64 i = begin; i < end; ++i) positive += x[order[i]] > 0.0;
            pairs += std::min(positive, end - begin - positive);
        }
        begin = end;
    }
    return n - pairs;
}

// Pass 1 (no write): the kept samples per plane and the checks of the domain.
// counts has n_planes + 1 entries (count of plane p at p + 1); min_two_pi_w,
// per plane, the least |fl(2 pi w)| over its kept samples with w != 0 (+inf
// for none).
Reason scan(const Call& call, i64* counts, double* min_two_pi_w) {
    const i64 planes = n_planes(call);
    std::fill(counts, counts + planes + 1, i64{0});
    std::fill(min_two_pi_w, min_two_pi_w + planes, std::numeric_limits<double>::infinity());
    std::vector<double> scale(static_cast<std::size_t>(call.n_vis_chan));
    for (i64 c = 0; c < call.n_vis_chan; ++c) scale[c] = call.frequency[c] / kSpeedOfLight;
    std::vector<double> sums(static_cast<std::size_t>(planes * call.n_pol), 0.0);
    bool values_failed = false;
    double value[2];
    for (i64 t = 0; t < call.n_time; ++t) {
        for (i64 b = 0; b < call.n_baseline; ++b) {
            const double* uvw = call.uvw + (t * call.n_baseline + b) * 3;
            if (!finite_row(uvw)) continue;
            for (i64 c = 0; c < call.n_vis_chan; ++c) {
                const i64 base = ((t * call.n_baseline + b) * call.n_vis_chan + c) * call.n_pol;
                bool any = false;
                for (i64 p = 0; p < call.n_pol && !any; ++p) any = sample_value(call, base + p, value);
                if (!any) continue;
                const i64 plane = call.time_map[t] * call.m_chan + call.frequency_map[c];
                ++counts[plane + 1];
                const double u = uvw[0] * scale[c], v = uvw[1] * scale[c], w = uvw[2] * scale[c];
                if (!((std::abs(u) + std::abs(v)) + std::abs(w) < kRangeLimit)) return Reason::range;
                if (w != 0.0) {
                    min_two_pi_w[plane] = std::min(min_two_pi_w[plane], std::abs(kTwoPi * w));
                }
                if (values_failed) continue;  // the range of the other samples still counts
                double* sum = sums.data() + plane * call.n_pol;
                for (i64 p = 0; p < call.n_pol; ++p) {
                    if (!sample_value(call, base + p, value)) continue;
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
    if (values_failed) return Reason::values;
    for (const double sum : sums) {
        if (sum > kSumLimit) return Reason::values;
    }
    return Reason::none;
}

// max |n - 1| over each reference tile (exact and order-free: std::max).
std::vector<double> tile_max(const Call& call, const Tiling& tiles) {
    std::vector<double> maxima(static_cast<std::size_t>(tiles.row_tiles * tiles.column_tiles),
                               0.0);
    for (i64 i = 0; i < call.n_l; ++i) {
        for (i64 j = 0; j < call.n_m; ++j) {
            double n, n_minus_one;
            direction_n(call.l[i], call.m[j], n, n_minus_one);
            double& maximum =
                maxima[(i / kTileRows) * tiles.column_tiles + j / tiles.tile_columns];
            maximum = std::max(maximum, std::abs(n_minus_one));
        }
    }
    return maxima;
}

// The decision, and for the caller the plane starts and the tile maxima.
Decision decide_call(const Call& call, Engine engine, i64* plane_start,
                     std::vector<double>* maxima_out) {
    static_cast<void>(engine);  // stage 1 has one engine, IR
    Decision d{Path::declined, Reason::empty, 0, 0, 0, 0.0};
    if (call.n_l * call.n_m == 0) return d;  // n_m = 0: the reference's SIGFPE, kept
    const i64 planes = n_planes(call);
    std::vector<i64> counts(static_cast<std::size_t>(planes + 1));
    std::vector<double> min_two_pi_w(static_cast<std::size_t>(planes));
    d.reason = scan(call, counts.data(), min_two_pi_w.data());
    if (d.reason != Reason::none) return d;
    const Tiling tiles = tiling(call.n_l, call.n_m);
    std::vector<double> maxima = tile_max(call, tiles);
    for (i64 plane = 0; plane < planes; ++plane) {
        if (counts[plane + 1] == 0) continue;
        ++d.planes_with_samples;
        for (const double maximum : maxima) {
            d.small_angle_tiles += min_two_pi_w[plane] * maximum <= kSmallAngleTile;
        }
    }
    for (i64 plane = 0; plane < planes; ++plane) counts[plane + 1] += counts[plane];
    d.n_samples = counts[planes];
    d.fold = static_cast<double>(call.n_l * call.n_m) /
             static_cast<double>(axis_classes(call.l, call.n_l) * axis_classes(call.m, call.n_m));
    d.path = Path::ir;
    if (plane_start != nullptr) std::copy(counts.begin(), counts.end(), plane_start);
    if (maxima_out != nullptr) *maxima_out = std::move(maxima);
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
// of the valid sample-polarizations added to the normalization in (t, b, c,
// p) order.
void fill(const Call& call, const i64* plane_start, double* u, double* v, double* w,
          double* values, bool write_normalization, std::vector<double>& scale,
          std::vector<i64>& cursor) {
    const int components = call.entry == Entry::image ? 2 : 1;
    const i64 planes = n_planes(call);
    for (i64 c = 0; c < call.n_vis_chan; ++c) scale[c] = call.frequency[c] / kSpeedOfLight;
    std::copy(plane_start, plane_start + planes, cursor.begin());
    std::fill(values, values + plane_start[planes] * call.n_pol * components, 0.0);
    auto* normalization = static_cast<unsigned char*>(call.normalization);
    double value[2];
    for (i64 t = 0; t < call.n_time; ++t) {
        for (i64 b = 0; b < call.n_baseline; ++b) {
            const double* uvw = call.uvw + (t * call.n_baseline + b) * 3;
            if (!finite_row(uvw)) continue;
            for (i64 c = 0; c < call.n_vis_chan; ++c) {
                const i64 base = ((t * call.n_baseline + b) * call.n_vis_chan + c) * call.n_pol;
                const i64 plane = call.time_map[t] * call.m_chan + call.frequency_map[c];
                const i64 k = cursor[plane];
                bool any = false;
                for (i64 p = 0; p < call.n_pol; ++p) {
                    if (!sample_value(call, base + p, value)) continue;
                    any = true;
                    double* stored = values + (k * call.n_pol + p) * components;
                    for (int i = 0; i < components; ++i) stored[i] = value[i];
                    if (write_normalization) {
                        add_double(normalization +
                                       (plane * call.m_pol + call.pol_map[p]) * sizeof(double),
                                   call.weight[base + p]);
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
}

// add_to_pixel of the reference (cpp:178-187) at any alignment: the values
// narrowed to the image's part type, then added part by part.
template <typename Scalar, int Parts>
inline void add_pixel(unsigned char* pixel, double re, double im) {
    Scalar x[Parts];
    std::memcpy(x, pixel, sizeof x);
    x[0] += static_cast<Scalar>(re);
    if constexpr (Parts == 2) x[1] += static_cast<Scalar>(im);
    std::memcpy(pixel, x, sizeof x);
}

// Per worker: the unit's padded m and n - 1, the column phasors and the sums.
struct Scratch {
    dft_fast::Buffer m, nm1, cos_v, sin_v, acc_re, acc_im;
};

// One unit of engine IR: a plane with samples and one reference tile.
struct Unit {
    i64 plane, row_tile, column_tile;
};

// The reference's write of a unit's sums (cpp:443-454): for every visibility
// polarization p in order, every pixel of image polarization pol_map[p] of
// the unit gets n times its sums added, narrowed to the image's parts.
template <typename Scalar, int Parts>
void write_unit(const Call& call, const IrTile& tile, i64 plane, i64 row_begin, i64 column_begin,
                i64 columns, const double* n) {
    constexpr std::size_t kSize = Parts * sizeof(Scalar);
    const i64 n_pixels = call.n_l * call.n_m;
    const i64 stride = 4 * tile.vectors;
    auto* image = static_cast<unsigned char*>(call.image);
    for (i64 p = 0; p < call.n_pol; ++p) {
        unsigned char* out =
            image + (plane * call.m_pol + call.pol_map[p]) * n_pixels * static_cast<i64>(kSize);
        for (i64 r = 0; r < tile.rows; ++r) {
            const i64 pixel = (row_begin + r) * call.n_m + column_begin;
            const double* acc_re = tile.acc_re + (p * tile.rows + r) * stride;
            const double* acc_im =
                Parts == 2 ? tile.acc_im + (p * tile.rows + r) * stride : nullptr;
            for (i64 j = 0; j < columns; ++j) {
                const double re = n[pixel + j] * acc_re[j];
                const double im = Parts == 2 ? n[pixel + j] * acc_im[j] : 0.0;
                add_pixel<Scalar, Parts>(out + (pixel + j) * static_cast<i64>(kSize), re, im);
            }
        }
    }
}

Path run_call(const Call& call, Engine engine, Isa isa, const Part& part) {
    const Kernels& routines = kernels(isa);
    const i64 planes = n_planes(call);
    const int components = call.entry == Entry::image ? 2 : 1;
    const bool complex_image =
        call.image_type == Element::complex64 || call.image_type == Element::complex128;
    // Everything that can fail, before the first write.
    std::vector<i64> plane_start, cursor;
    std::vector<double> maxima, u, v, w, values, n, nm1, scale;
    std::vector<Unit> units;
    std::vector<Scratch> scratch;
    std::unique_ptr<dft_fast::Team> team;
    Tiling tiles{};
    try {
        plane_start.resize(static_cast<std::size_t>(planes + 1));
        const Decision d = decide_call(call, engine, plane_start.data(), &maxima);
        if (d.path == Path::declined) return Path::declined;  // n_l n_m = 0 among them
        tiles = tiling(call.n_l, call.n_m);
        u.resize(static_cast<std::size_t>(d.n_samples));
        v.resize(u.size());
        w.resize(u.size());
        values.resize(static_cast<std::size_t>(d.n_samples * call.n_pol * components));
        scale.resize(static_cast<std::size_t>(call.n_vis_chan));
        cursor.resize(static_cast<std::size_t>(planes));
        const i64 first_tile = part.row_begin / kTileRows;
        const i64 end_tile = (part.row_end + kTileRows - 1) / kTileRows;
        for (i64 plane = 0; plane < planes; ++plane) {
            if (plane_start[plane + 1] == plane_start[plane]) continue;
            for (i64 rt = first_tile; rt < end_tile; ++rt) {
                for (i64 ct = 0; ct < tiles.column_tiles; ++ct) units.push_back({plane, rt, ct});
            }
        }
        if (!units.empty()) {
            n.resize(static_cast<std::size_t>(call.n_l * call.n_m));
            nm1.resize(n.size());
            for (i64 i = 0; i < call.n_l; ++i) {
                for (i64 j = 0; j < call.n_m; ++j) {
                    direction_n(call.l[i], call.m[j], n[i * call.n_m + j], nm1[i * call.n_m + j]);
                }
            }
        }
        const int workers =
            dft_fast::resolve_threads(call.threads, static_cast<i64>(units.size()));
        scratch.resize(static_cast<std::size_t>(workers));
        const i64 stride = 4 * ((tiles.tile_columns + 3) / 4);
        for (Scratch& s : scratch) {
            s.m.get(stride);
            s.nm1.get(kTileRows * stride);
            s.cos_v.get(stride);
            s.sin_v.get(stride);
            s.acc_re.get(call.n_pol * kTileRows * stride);
            if (complex_image) s.acc_im.get(call.n_pol * kTileRows * stride);
        }
        team = std::make_unique<dft_fast::Team>(workers);
    } catch (const std::bad_alloc&) {
        return Path::declined;
    } catch (const std::system_error&) {
        return Path::declined;
    }

    fill(call, plane_start.data(), u.data(), v.data(), w.data(), values.data(),
         part.write_normalization, scale, cursor);  // the first write

    if (units.empty()) return Path::ir;
    team->run(static_cast<i64>(units.size()), [&](int worker, i64 item) {
        const Unit& unit = units[static_cast<std::size_t>(item)];
        Scratch& s = scratch[static_cast<std::size_t>(worker)];
        const i64 row_begin = unit.row_tile * kTileRows;
        const i64 row_end = std::min({row_begin + kTileRows, part.row_end, call.n_l});
        const i64 rows = row_end - row_begin;
        const i64 column_begin = unit.column_tile * tiles.tile_columns;
        const i64 columns = std::min(tiles.tile_columns, call.n_m - column_begin);
        const i64 vectors = (columns + 3) / 4;
        const i64 stride = 4 * vectors;
        const i64 max_stride = 4 * ((tiles.tile_columns + 3) / 4);
        double* m_pad = s.m.get(max_stride);
        double* nm1_pad = s.nm1.get(kTileRows * max_stride);
        for (i64 j = 0; j < stride; ++j) m_pad[j] = call.m[column_begin + std::min(j, columns - 1)];
        for (i64 r = 0; r < rows; ++r) {
            const double* row = nm1.data() + (row_begin + r) * call.n_m + column_begin;
            for (i64 j = 0; j < stride; ++j) nm1_pad[r * stride + j] = row[std::min(j, columns - 1)];
        }
        const i64 k0 = plane_start[unit.plane], k1 = plane_start[unit.plane + 1];
        const IrTile tile{u.data() + k0,
                          v.data() + k0,
                          w.data() + k0,
                          values.data() + k0 * call.n_pol * components,
                          k1 - k0,
                          call.n_pol,
                          components,
                          complex_image,
                          maxima[unit.row_tile * tiles.column_tiles + unit.column_tile],
                          call.l + row_begin,
                          rows,
                          m_pad,
                          nm1_pad,
                          vectors,
                          s.cos_v.get(max_stride),
                          s.sin_v.get(max_stride),
                          s.acc_re.get(call.n_pol * kTileRows * max_stride),
                          complex_image ? s.acc_im.get(call.n_pol * kTileRows * max_stride)
                                        : nullptr};
        routines.ir_tile(tile);
        switch (call.image_type) {
            case Element::float32:
                write_unit<float, 1>(call, tile, unit.plane, row_begin, column_begin, columns,
                                     n.data());
                break;
            case Element::float64:
                write_unit<double, 1>(call, tile, unit.plane, row_begin, column_begin, columns,
                                      n.data());
                break;
            case Element::complex64:
                write_unit<float, 2>(call, tile, unit.plane, row_begin, column_begin, columns,
                                     n.data());
                break;
            case Element::complex128:
                write_unit<double, 2>(call, tile, unit.plane, row_begin, column_begin, columns,
                                      n.data());
                break;
        }
    });
    return Path::ir;
}

}  // namespace

Decision decide(const Call& call, Engine engine, i64* plane_start) {
    try {
        return decide_call(call, engine, plane_start, nullptr);
    } catch (const std::bad_alloc&) {
        return {Path::declined, Reason::resources, 0, 0, 0, 0.0};
    }
}

Path run(const Call& call, Engine engine, Isa isa, const Part& part) {
    return run_call(call, engine, isa, part);
}

void pack(const Call& call, const i64* plane_start, double* u, double* v, double* w,
          double* values, bool write_normalization) {
    std::vector<double> scale(static_cast<std::size_t>(call.n_vis_chan));
    std::vector<i64> cursor(static_cast<std::size_t>(n_planes(call)));
    fill(call, plane_start, u, v, w, values, write_normalization, scale, cursor);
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
