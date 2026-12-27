// Path B's engine O (stage 2, dft_exact_w.hpp): a model plane's orbits under the mirror
// symmetries of its axes, the counting pass that sizes their layout and chooses the engine,
// the packing, and the items (their sums: src/dft_o_kernels.inc). The decision (dft_separable.cpp,
// choose_engines) runs the counting pass of every plane of a call of path B with w != 0 and
// gives it engine O where the rule (engine_of) says so, or where the call's _engine option
// forces it; the test entry plane_engines counts and packs.
//
// The definitions (FW section 3.3.1-3.3.2 and 3.4, pinned where it leaves room):
//
// * Axis classes (axis_classes), over all n values x of an axis (l of the rows, m of the
//   columns). Index i pairs with i' when x[i'] is bitwise -x[i], x[i] is not +-0, and each of
//   the two bit patterns occurs exactly once on the axis; every other index is a singleton
//   (+-0 always). The representative is the member with x > 0, else the only member. A class
//   is kept when a member is a kept row (column) of the plane's layout (PlaneLayout: non-zero
//   in a component somewhere, as engine R's kept() tests), and the kept classes are ranked by
//   their representative's index, ascending.
// * Quads. A quad (A, B) of a kept row class A and a kept column class B has the slots W1 at
//   (+a, +b), W2 (+a, -b), W3 (-a, +b) and W4 (-a, -b), +a being A's representative and -a
//   its partner. It is non-empty when one of its pixels is non-zero (kept()). Per component,
//   W = part_of(value, part) / n where that part is non-zero, else +0 (a zero or absent slot),
//   with r2 = l * l + m * m at the representatives and n = sqrt(1.0 - r2) as direction_n forms
//   them: the slots' r2 are equal bitwise, as the squares of negated values are. nu = -r2 /
//   (1.0 + n) is the reference's own n - 1. The folded weights, each summed left to right:
//     P1 = ((W1 + W2) + W3) + W4,   P2 = ((-W1 + W2) + W3) - W4,
//     P3 = ((W1 + W2) - W3) - W4,   P4 = ((W1 - W2) + W3) - W4.
// * Octants (O8). B* is the row class whose representative's |l| is bitwise |m| of B's
//   representative, A* the column class whose |m| is bitwise |l| of A's (OCounts::row_star and
//   column_star), each defined only when exactly one kept row class and exactly one kept
//   column class have that magnitude, so that the partner of (B*, A*) is (A, B). The quads
//   (A, B) and (B*, A*) merge when both partners exist, |l| of A is not |m| of B (bitwise: not
//   on the diagonal, where (B*, A*) would be (A, B)) and both are non-empty: one O8 record, at
//   the one of the two with the smaller (row rank, column rank), whose second weights P' are
//   the partner quad's, relative to its own representatives (the slots of (B*, A*) have the
//   same r2, fl(a^2 + b^2) = fl(b^2 + a^2), so the same n and nu). Every other non-empty quad
//   is one O4 record, zero slots included (axis, diagonal and edge quads).
// * Tiles of kOTileCells x kOTileCells cells of (row rank, column rank) of the records'
//   quads, in row-major tile order, only the non-empty ones packed. In a tile, per row class
//   in ascending rank, its O8 records, then its O4 records, each in ascending column rank.
//   rows_t and cols_t count the row and column classes of tile t with a record (the tables
//   that the kernel computes).
//
// The counting pass (count_orbits) runs before any allocation of the packing, parallel over
// the row classes, each writing the bit masks of its records per tile column, which are then
// reduced with integer sums and ORs only: its result does not depend on the workers. The
// packing (pack_orbits) recomputes each record, parallel over the tile rows, at the offsets of
// the counting pass, and checks that every tile ends where the count says.

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "dft_exact_w.hpp"
#include "strict_fp.hpp"

namespace dft_fast {

namespace {

constexpr std::uint64_t kSignBit = std::uint64_t{1} << 63;

// The engine choice's coefficients (FW section 3.4: P's per-term operation counts, and the
// bytes of each engine's packed plane). They are frozen: they select bits (which engine
// computes a plane).
constexpr i64 kFlopsO4 = 34, kFlopsO4PerComponent = 16;   // per O4 record
constexpr i64 kFlopsO8 = 36, kFlopsO8PerComponent = 28;   // per O8 record
constexpr i64 kFlopsTable = 65;                           // per table entry of a tile
constexpr i64 kFlopsR = 53, kFlopsRPerChainPart = 4;      // per pixel of engine R
constexpr i64 kBytesRecord = 12;                          // int32 column + double nu
constexpr i64 kBytesO4PerComponent = 32, kBytesO8PerComponent = 64;
constexpr i64 kBytesTile = 32, kBytesRow = 4, kBytesAxis = 24;
constexpr i64 kBytesRPixel = 8, kBytesRRow = 8;  // engine R: m, nm1 and W per chain and part

std::uint64_t bits_of(double x) {
    return std::bit_cast<std::uint64_t>(x);
}

// |x| bitwise (|-0| is +0).
std::uint64_t magnitude(double x) {
    return bits_of(x) & ~kSignBit;
}

std::uint64_t cell_bit(i64 cell) {
    return std::uint64_t{1} << cell;
}

// What a quad is in the layout: none, an O4 record, an O8 record (the pair's canonical quad),
// or the partner of an O8 record held by the other quad.
enum class Kind : unsigned char { empty, o4, o8, merged };

// A plane with its layout and classes, as the counting pass and the packing read it.
template <typename ModelT>
struct Orbits {
    const ModelT* plane;
    i64 n_m, n_pixels;
    const PlaneLayout& layout;
    const OCounts& counts;

    bool nonzero(i64 i, i64 j) const { return kept(plane, n_pixels, i * n_m + j, layout); }

    // Whether quad (row class r, column class c) has a non-zero pixel.
    bool nonempty(i64 r, i64 c) const {
        const i64 a = counts.rows.representative[r], a2 = counts.rows.partner[r];
        const i64 b = counts.columns.representative[c], b2 = counts.columns.partner[c];
        if (nonzero(a, b) || (b2 >= 0 && nonzero(a, b2))) return true;
        return a2 >= 0 && (nonzero(a2, b) || (b2 >= 0 && nonzero(a2, b2)));
    }

    Kind kind(i64 r, i64 c) const {
        if (!nonempty(r, c)) return Kind::empty;
        const i64 r_star = counts.column_star[c], c_star = counts.row_star[r];
        if (r_star < 0 || c_star < 0 || r_star == r || !nonempty(r_star, c_star)) return Kind::o4;
        // (r, c) < (r_star, c_star) lexicographically, r != r_star off the diagonal.
        return r < r_star ? Kind::o8 : Kind::merged;
    }

    // A slot's weight for a component: its part over n, +0 for an absent slot or a zero part.
    double weight(i64 i, i64 j, const PlaneLayout::Component& component, double n) const {
        if (i < 0 || j < 0) return 0.0;
        const double value =
            part_of(plane[component.pol * n_pixels + i * n_m + j], component.part);
        return value != 0.0 ? value / n : 0.0;
    }

    // P1 .. P4 of quad (r, c) per component k at out[stride * k ..], n of the quad.
    void fold(i64 r, i64 c, double n, double* out, i64 stride) const {
        const i64 a = counts.rows.representative[r], a2 = counts.rows.partner[r];
        const i64 b = counts.columns.representative[c], b2 = counts.columns.partner[c];
        for (std::size_t k = 0; k < layout.components.size(); ++k) {
            const PlaneLayout::Component& component = layout.components[k];
            const double w1 = weight(a, b, component, n);
            const double w2 = weight(a, b2, component, n);
            const double w3 = weight(a2, b, component, n);
            const double w4 = weight(a2, b2, component, n);
            double* p = out + stride * static_cast<i64>(k);
            p[0] = ((w1 + w2) + w3) + w4;
            p[1] = ((-w1 + w2) + w3) - w4;
            p[2] = ((w1 + w2) - w3) - w4;
            p[3] = ((w1 - w2) + w3) - w4;
        }
    }
};

// The octant partners of the counts' classes (OCounts::row_star and column_star).
void octant_partners(const double* l, const double* m, OCounts& counts) {
    // Per magnitude: how many kept classes of the axis have it, and the last one's rank.
    using Occurrences = std::unordered_map<std::uint64_t, std::pair<i64, i64>>;
    const auto occurrences = [](const double* x, const AxisClasses& classes) {
        Occurrences found;
        for (std::size_t k = 0; k < classes.representative.size(); ++k) {
            auto& [count, rank] = found[magnitude(x[classes.representative[k]])];
            ++count;
            rank = static_cast<i64>(k);
        }
        return found;
    };
    const Occurrences rows = occurrences(l, counts.rows);
    const Occurrences columns = occurrences(m, counts.columns);
    // The rank of the class of `other` with magnitude `bits`, if both axes have one such class.
    const auto star = [](const Occurrences& own, const Occurrences& other, std::uint64_t bits) {
        const auto mine = own.find(bits);
        const auto theirs = other.find(bits);
        if (mine->second.first != 1 || theirs == other.end() || theirs->second.first != 1)
            return i64{-1};
        return theirs->second.second;
    };
    counts.row_star.resize(counts.rows.representative.size());
    for (std::size_t r = 0; r < counts.row_star.size(); ++r)
        counts.row_star[r] = star(rows, columns, magnitude(l[counts.rows.representative[r]]));
    counts.column_star.resize(counts.columns.representative.size());
    for (std::size_t c = 0; c < counts.column_star.size(); ++c) {
        counts.column_star[c] =
            star(columns, rows, magnitude(m[counts.columns.representative[c]]));
    }
}

[[noreturn]] void count_mismatch(const std::string& what) {
    throw std::logic_error("dft_fast: engine O's packed " + what +
                           " differ from its counting pass");
}

}  // namespace

AxisClasses axis_classes(const double* x, i64 n, const std::vector<unsigned char>& kept) {
    // Per bit pattern: how often it occurs, and its last index.
    std::unordered_map<std::uint64_t, std::pair<i64, i64>> occurs;
    occurs.reserve(static_cast<std::size_t>(n));
    for (i64 i = 0; i < n; ++i) {
        auto& [count, index] = occurs[bits_of(x[i])];
        ++count;
        index = i;
    }
    const auto once = [&](std::uint64_t bits) {  // the index of a pattern that occurs once
        const auto found = occurs.find(bits);
        return found != occurs.end() && found->second.first == 1 ? found->second.second
                                                                 : i64{-1};
    };
    AxisClasses classes;
    for (i64 i = 0; i < n; ++i) {
        i64 partner = -1;
        if (x[i] != 0.0 && once(bits_of(x[i])) >= 0) partner = once(bits_of(x[i]) ^ kSignBit);
        const i64 representative = partner < 0 || x[i] > 0.0 ? i : partner;
        if (representative != i) continue;  // the class is taken at its representative
        if (!kept[i] && !(partner >= 0 && kept[partner])) continue;
        classes.representative.push_back(i);
        classes.partner.push_back(partner);
    }
    return classes;
}

BEngine engine_of(const OCounts& counts) {
    return 2 * counts.f_o <= counts.f_r && counts.m_o <= counts.m_r ? BEngine::O : BEngine::R;
}

template <typename ModelT>
OCounts count_orbits(const ModelT* plane, i64 n_l, i64 n_m, const PlaneLayout& layout,
                     const double* l, const double* m, const i64* pol_map, i64 n_pol, Team& team) {
    OCounts counts;
    std::vector<unsigned char> kept_rows(static_cast<std::size_t>(n_l), 0);
    std::vector<unsigned char> kept_columns(static_cast<std::size_t>(n_m), 0);
    for (const i64 i : layout.rows) kept_rows[i] = 1;
    for (std::size_t f = 0; f < layout.column_a.size(); ++f) {
        kept_columns[layout.column_a[f]] = 1;
        if (layout.column_b[f] >= 0) kept_columns[layout.column_b[f]] = 1;
    }
    counts.rows = axis_classes(l, n_l, kept_rows);
    counts.columns = axis_classes(m, n_m, kept_columns);
    octant_partners(l, m, counts);
    counts.n_components = static_cast<i64>(layout.components.size());
    const auto n_rows = static_cast<i64>(counts.rows.representative.size());
    const auto n_columns = static_cast<i64>(counts.columns.representative.size());
    counts.n_tile_rows = round_up(n_rows, kOTileCells) / kOTileCells;
    counts.n_tile_columns = round_up(n_columns, kOTileCells) / kOTileCells;
    const i64 n_tile_columns = counts.n_tile_columns;

    // Per row class and tile column, the cells of its O8 and O4 records (bit c: column class
    // kOTileCells * tile column + c), one row class per item.
    std::vector<std::uint64_t> o8(static_cast<std::size_t>(n_rows * n_tile_columns));
    std::vector<std::uint64_t> o4(o8.size());
    const Orbits<ModelT> orbits{plane, n_m, n_l * n_m, layout, counts};
    team.run(n_rows, [&](int, i64 r) {
        for (i64 tile_column = 0; tile_column < n_tile_columns; ++tile_column) {
            const i64 first = tile_column * kOTileCells;
            const i64 last = std::min(first + kOTileCells, n_columns);
            std::uint64_t cells8 = 0, cells4 = 0;
            for (i64 c = first; c < last; ++c) {
                const Kind kind = orbits.kind(r, c);
                if (kind == Kind::o8) cells8 |= cell_bit(c - first);
                if (kind == Kind::o4) cells4 |= cell_bit(c - first);
            }
            o8[r * n_tile_columns + tile_column] = cells8;
            o4[r * n_tile_columns + tile_column] = cells4;
        }
    });

    // The non-empty tiles and where each is packed: integer sums and ORs of the masks.
    const i64 n_components = counts.n_components;
    counts.tile_row_begin.assign(static_cast<std::size_t>(counts.n_tile_rows + 1), 0);
    for (i64 tile_row = 0; tile_row < counts.n_tile_rows; ++tile_row) {
        counts.tile_row_begin[tile_row] = static_cast<i64>(counts.tiles.size());
        const i64 first = tile_row * kOTileCells;
        const i64 last = std::min(first + kOTileCells, n_rows);
        for (i64 tile_column = 0; tile_column < n_tile_columns; ++tile_column) {
            OCounts::Tile tile{tile_row, tile_column, 0, 0, 0, 0, false, 0, 0, 0};
            std::uint64_t columns = 0;
            for (i64 r = first; r < last; ++r) {
                const std::uint64_t cells8 = o8[r * n_tile_columns + tile_column];
                const std::uint64_t cells4 = o4[r * n_tile_columns + tile_column];
                tile.n8 += std::popcount(cells8);
                tile.n4 += std::popcount(cells4);
                tile.rows += (cells8 | cells4) != 0;
                columns |= cells8 | cells4;
            }
            if (tile.n4 + tile.n8 == 0) continue;
            tile.columns = std::popcount(columns);
            tile.has_o8 = tile.n8 > 0;
            tile.record_begin = counts.n4 + counts.n8;
            tile.weight_begin = counts.n_weights;
            tile.rows_begin = counts.n_row_entries;
            counts.tiles.push_back(tile);
            counts.n4 += tile.n4;
            counts.n8 += tile.n8;
            counts.n_row_entries += tile.rows;
            counts.n_weights += 4 * n_components * tile.n4 + 8 * n_components * tile.n8;
        }
    }
    counts.tile_row_begin[counts.n_tile_rows] = static_cast<i64>(counts.tiles.size());
    counts.n_tiles = static_cast<i64>(counts.tiles.size());

    // The engine choice: F_O and F_R in flops per sample, M_O and M_R in bytes (FW section
    // 3.4), with N_c components, N non-zero pixels, C chains of engine R and P parts.
    i64 tables = 0;
    for (const OCounts::Tile& tile : counts.tiles)
        tables += kFlopsTable * (1 + (tile.has_o8 ? 1 : 0)) * (tile.rows + tile.columns);
    counts.f_o = counts.n4 * (kFlopsO4 + kFlopsO4PerComponent * n_components) +
                 counts.n8 * (kFlopsO8 + kFlopsO8PerComponent * n_components) + tables;
    const auto chains = static_cast<i64>(chains_of(layout, pol_map, n_pol).pols.size());
    const i64 parts = kComplex<ModelT> ? 2 : 1;
    const i64 pixels = layout.nonzero_pixels;
    counts.f_r = pixels * (kFlopsR + kFlopsRPerChainPart * chains * parts);
    counts.m_r = kBytesRPixel * pixels * (2 + chains * parts) +
                 kBytesRRow * (static_cast<i64>(layout.rows.size()) + 1);
    counts.m_o = counts.n4 * (kBytesRecord + kBytesO4PerComponent * n_components) +
                 counts.n8 * (kBytesRecord + kBytesO8PerComponent * n_components) +
                 kBytesTile * counts.n_tiles + kBytesRow * counts.n_row_entries +
                 kBytesAxis * (n_l + n_m);
    counts.engine = engine_of(counts);
    return counts;
}

void OLayout::reserve(const OCounts& counts) {
    const auto grow = [](auto& values, i64 size) {
        if (static_cast<i64>(values.size()) < size) values.resize(static_cast<std::size_t>(size));
    };
    const auto n_rows = static_cast<i64>(counts.rows.representative.size());
    const auto n_columns = static_cast<i64>(counts.columns.representative.size());
    grow(row_l, n_rows);
    grow(row_star_m, n_rows);
    grow(column_m, n_columns);
    grow(column_star_l, n_columns);
    grow(tiles, counts.n_tiles);
    grow(rows, counts.n_row_entries);
    grow(column, counts.n4 + counts.n8);
    grow(nu, counts.n4 + counts.n8);
    grow(weights, counts.n_weights);
}

OTile OLayout::tile(i64 t) const {
    const Tile& packed = tiles[t];
    OTile view{};
    view.row_begin = i64{packed.tile_row} * kOTileCells;
    view.row_end = std::min(view.row_begin + kOTileCells, n_row_classes);
    view.column_begin = i64{packed.tile_column} * kOTileCells;
    view.column_end = std::min(view.column_begin + kOTileCells, n_column_classes);
    view.n_rows = packed.n_rows;
    view.rows = rows.data() + packed.rows_begin;
    view.column_mask = packed.column_mask;
    view.max_abs_nu = packed.max_abs_nu;
    view.has_o8 = packed.n8 > 0;
    view.n_records = packed.n_records;
    view.column = column.data() + packed.record_begin;
    view.nu = nu.data() + packed.record_begin;
    view.weights = weights.data() + packed.weight_begin;
    return view;
}

OClasses OLayout::classes() const {
    return {row_l.data(), row_star_m.data(), column_m.data(), column_star_l.data()};
}

void reserve(OScratch& scratch, i64 n_components) {
    scratch.u.get(kOBlockSamples);
    scratch.v.get(kOBlockSamples);
    scratch.w.get(kOBlockSamples);
    scratch.x_re.get(n_components * kOBlockSamples);
    scratch.x_im.get(n_components * kOBlockSamples);
    scratch.tables.get(kOTableDoubles);
}

template <typename VisT>
void orbit_item(const Call& call, const Samples& samples, const Plane& plane, const double* scale,
                const OLayout& packed, const Kernels& routines, OScratch& scratch,
                i64 item_samples, i64 item) {
    const i64* rows = samples.rows.data() + samples.row_start[plane.a_time];
    const i64* channels = samples.channels.data() + samples.channel_start[plane.a_chan];
    const i64 n_channels = samples.n_channels(plane.a_chan);
    const i64 first = item * item_samples;
    const i64 count = std::min<i64>(item_samples, plane.n_samples - first);
    const i64 groups = round_up(count, kOGroupLanes) / kOGroupLanes;
    double* u = scratch.u.get(kOBlockSamples);
    double* v = scratch.v.get(kOBlockSamples);
    double* w = scratch.w.get(kOBlockSamples);
    for (i64 k = 0; k < groups * kOGroupLanes; ++k) {  // the lanes past count: 0, unused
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
    // Per group, max |w| (exact), for the core's test: |fl(w nu)| <= fl(max |w| max |nu|) for
    // every lane and record of a tile, rounding being monotonic.
    double max_abs_w[kOBlockSamples / kOGroupLanes];
    for (i64 g = 0; g < groups; ++g) {
        max_abs_w[g] = 0.0;
        for (i64 k = g * kOGroupLanes; k < (g + 1) * kOGroupLanes; ++k)
            max_abs_w[g] = std::max(max_abs_w[g], std::abs(w[k]));
    }
    const i64 n_components = packed.n_components;
    double* x_re = scratch.x_re.get(n_components * kOBlockSamples);
    double* x_im = scratch.x_im.get(n_components * kOBlockSamples);
    std::fill(x_re, x_re + n_components * kOBlockSamples, 0.0);
    std::fill(x_im, x_im + n_components * kOBlockSamples, 0.0);
    double* tables = scratch.tables.get(kOTableDoubles);
    const OClasses classes = packed.classes();
    const bool core_allowed = call.core == Core::automatic;
    for (i64 t = 0; t < packed.n_tiles; ++t) {
        const OTile tile = packed.tile(t);
        for (i64 g = 0; g < groups; ++g) {
            const i64 lane = g * kOGroupLanes;
            routines.o_tables(tile, classes, u + lane, v + lane, tables);
            const bool core = core_allowed && max_abs_w[g] * tile.max_abs_nu <= 0.125;
            routines.o_tile(tile, tables, w + lane, n_components, core, x_re + lane, x_im + lane,
                            kOBlockSamples);
        }
    }
    write_samples<VisT>(call, samples, plane,
                        n_components > 0 ? plane.layout.correlations.data() : nullptr, x_re,
                        x_im, kOBlockSamples, first, count);
}

template <typename ModelT>
void pack_orbits(const ModelT* plane, i64 n_l, i64 n_m, const PlaneLayout& layout,
                 const double* l, const double* m, const OCounts& counts, Team& team,
                 OLayout& packed) {
    const AxisClasses& rows = counts.rows;
    const AxisClasses& columns = counts.columns;
    const auto n_rows = static_cast<i64>(rows.representative.size());
    const auto n_columns = static_cast<i64>(columns.representative.size());
    const i64 n_components = counts.n_components;
    const auto room = [](const auto& values, i64 size) {
        return static_cast<i64>(values.size()) >= size;
    };
    if (!room(packed.row_l, n_rows) || !room(packed.row_star_m, n_rows) ||
        !room(packed.column_m, n_columns) || !room(packed.column_star_l, n_columns) ||
        !room(packed.tiles, counts.n_tiles) || !room(packed.rows, counts.n_row_entries) ||
        !room(packed.column, counts.n4 + counts.n8) || !room(packed.nu, counts.n4 + counts.n8) ||
        !room(packed.weights, counts.n_weights))
        throw std::logic_error("dft_fast: engine O's layout has less room than its counts");
    packed.n_row_classes = n_rows;
    packed.n_column_classes = n_columns;
    packed.n_tiles = counts.n_tiles;
    packed.n_components = n_components;
    for (i64 r = 0; r < n_rows; ++r) {
        const i64 star = counts.row_star[r];
        packed.row_l[r] = l[rows.representative[r]];
        packed.row_star_m[r] = star >= 0 ? m[columns.representative[star]] : 0.0;
    }
    for (i64 c = 0; c < n_columns; ++c) {
        const i64 star = counts.column_star[c];
        packed.column_m[c] = m[columns.representative[c]];
        packed.column_star_l[c] = star >= 0 ? l[rows.representative[star]] : 0.0;
    }

    // One tile row per item: its tiles in order, each record at the counted offsets.
    const Orbits<ModelT> orbits{plane, n_m, n_l * n_m, layout, counts};
    team.run(counts.n_tile_rows, [&](int, i64 tile_row) {
        const i64 first_row = tile_row * kOTileCells;
        const i64 last_row = std::min(first_row + kOTileCells, n_rows);
        i64 t = counts.tile_row_begin[tile_row];
        const i64 t_end = counts.tile_row_begin[tile_row + 1];
        Kind kinds[kOTileCells];
        for (i64 tile_column = 0; tile_column < counts.n_tile_columns; ++tile_column) {
            const i64 first_column = tile_column * kOTileCells;
            const i64 last_column = std::min(first_column + kOTileCells, n_columns);
            if (t == t_end || counts.tiles[t].tile_column != tile_column) {
                // A tile that the counting pass found empty.
                for (i64 r = first_row; r < last_row; ++r) {
                    for (i64 c = first_column; c < last_column; ++c) {
                        const Kind kind = orbits.kind(r, c);
                        if (kind == Kind::o4 || kind == Kind::o8) count_mismatch("tiles");
                    }
                }
                continue;
            }
            const OCounts::Tile& counted = counts.tiles[t];
            if (counted.tile_row != tile_row) count_mismatch("tiles");
            const i64 record_begin = counted.record_begin;
            const i64 record_end = record_begin + counted.n4 + counted.n8;
            const i64 weight_end = counted.weight_begin + 4 * n_components * counted.n4 +
                                   8 * n_components * counted.n8;
            const i64 entry_end = counted.rows_begin + counted.rows;
            i64 record = record_begin, weight = counted.weight_begin, entry = counted.rows_begin;
            i64 n8 = 0;
            std::uint64_t column_mask = 0;
            double max_abs_nu = 0.0;
            const auto write = [&](i64 r, i64 c, Kind kind) {
                const i64 size = (kind == Kind::o8 ? 8 : 4) * n_components;
                if (record == record_end || weight + size > weight_end) count_mismatch("records");
                const double l_a = l[rows.representative[r]];
                const double m_b = m[columns.representative[c]];
                const double r2 = l_a * l_a + m_b * m_b;
                const double n = std::sqrt(1.0 - r2);
                const double nu = -r2 / (1.0 + n);
                packed.column[record] = static_cast<std::int32_t>(c - first_column);
                packed.nu[record] = nu;
                double* out = packed.weights.data() + weight;
                if (kind == Kind::o8) {
                    orbits.fold(r, c, n, out, 8);
                    orbits.fold(counts.column_star[c], counts.row_star[r], n, out + 4, 8);
                    ++n8;
                } else {
                    orbits.fold(r, c, n, out, 4);
                }
                column_mask |= cell_bit(c - first_column);
                max_abs_nu = std::max(max_abs_nu, std::abs(nu));
                ++record;
                weight += size;
            };
            for (i64 r = first_row; r < last_row; ++r) {
                for (i64 c = first_column; c < last_column; ++c)
                    kinds[c - first_column] = orbits.kind(r, c);
                const i64 o8_begin = record;
                for (i64 c = first_column; c < last_column; ++c)
                    if (kinds[c - first_column] == Kind::o8) write(r, c, Kind::o8);
                const i64 o4_begin = record;
                for (i64 c = first_column; c < last_column; ++c)
                    if (kinds[c - first_column] == Kind::o4) write(r, c, Kind::o4);
                if (record == o8_begin) continue;
                if (entry == entry_end) count_mismatch("rows");
                packed.rows[entry++] = {static_cast<std::uint16_t>(r - first_row),
                                        static_cast<std::uint16_t>(o8_begin - record_begin),
                                        static_cast<std::uint16_t>(o4_begin - record_begin),
                                        static_cast<std::uint16_t>(record - record_begin)};
            }
            if (record != record_end || weight != weight_end || entry != entry_end ||
                n8 != counted.n8 || (n8 > 0) != counted.has_o8 ||
                std::popcount(column_mask) != counted.columns)
                count_mismatch("tiles");
            packed.tiles[t] = {static_cast<std::int32_t>(tile_row),
                               static_cast<std::int32_t>(tile_column),
                               static_cast<std::int32_t>(counted.rows),
                               static_cast<std::int32_t>(record_end - record_begin),
                               static_cast<std::int32_t>(n8),
                               counted.rows_begin,
                               record_begin,
                               counted.weight_begin,
                               column_mask,
                               max_abs_nu};
            ++t;
        }
        if (t != t_end) count_mismatch("tiles");
    });
}

void check_layout(const OCounts& counts, const OLayout& packed) {
    if (packed.n_tiles != counts.n_tiles || packed.n_components != counts.n_components ||
        packed.n_row_classes != static_cast<i64>(counts.rows.representative.size()) ||
        packed.n_column_classes != static_cast<i64>(counts.columns.representative.size()))
        count_mismatch("sizes");
    const i64 n_components = counts.n_components;
    i64 records = 0, weights = 0, entries = 0, n4 = 0, n8 = 0;
    for (i64 t = 0; t < counts.n_tiles; ++t) {
        const OCounts::Tile& counted = counts.tiles[t];
        const OTile view = packed.tile(t);
        if (view.row_begin != counted.tile_row * kOTileCells ||
            view.column_begin != counted.tile_column * kOTileCells ||
            view.row_end <= view.row_begin || view.column_end <= view.column_begin ||
            view.n_rows != counted.rows || std::popcount(view.column_mask) != counted.columns ||
            view.has_o8 != counted.has_o8 || view.n_records != counted.n4 + counted.n8)
            count_mismatch("tiles");
        if (counted.record_begin != records || counted.weight_begin != weights ||
            counted.rows_begin != entries || view.rows != packed.rows.data() + entries ||
            view.column != packed.column.data() + records ||
            view.nu != packed.nu.data() + records ||
            view.weights != packed.weights.data() + weights)
            count_mismatch("offsets");
        // Its rows: ascending, each with a record, their records contiguous from 0, each kind
        // in ascending column; the columns, |nu| and weights as the tile says.
        i64 next = 0, previous_row = -1, tile_n8 = 0, tile_weights = 0;
        std::uint64_t column_mask = 0;
        double max_abs_nu = 0.0;
        for (i64 k = 0; k < view.n_rows; ++k) {
            const ORowRecords& row = view.rows[k];
            if (row.row <= previous_row || row.row >= view.row_end - view.row_begin ||
                row.o8_begin != next || row.o4_begin < row.o8_begin || row.end < row.o4_begin ||
                row.end == row.o8_begin)
                count_mismatch("rows");
            for (i64 record = row.o8_begin; record < row.end; ++record) {
                const std::int32_t c = view.column[record];
                const bool kind_start = record == row.o8_begin || record == row.o4_begin;
                if (c < 0 || c >= view.column_end - view.column_begin ||
                    (!kind_start && c <= view.column[record - 1]) || !(view.nu[record] <= 0.0))
                    count_mismatch("records");
                column_mask |= cell_bit(c);
                max_abs_nu = std::max(max_abs_nu, std::abs(view.nu[record]));
            }
            tile_n8 += row.o4_begin - row.o8_begin;
            tile_weights += 8 * n_components * (row.o4_begin - row.o8_begin) +
                            4 * n_components * (row.end - row.o4_begin);
            previous_row = row.row;
            next = row.end;
        }
        for (i64 w = 0; w < tile_weights; ++w) {
            if (!std::isfinite(view.weights[w])) count_mismatch("weights");
        }
        if (next != view.n_records || tile_n8 != counted.n8 || column_mask != view.column_mask ||
            max_abs_nu != view.max_abs_nu ||
            tile_weights != 4 * n_components * counted.n4 + 8 * n_components * counted.n8)
            count_mismatch("records");
        records += view.n_records;
        weights += tile_weights;
        entries += view.n_rows;
        n4 += counted.n4;
        n8 += counted.n8;
    }
    if (n4 != counts.n4 || n8 != counts.n8 || records != counts.n4 + counts.n8 ||
        weights != counts.n_weights || entries != counts.n_row_entries)
        count_mismatch("records");
}

#define DFT_ORBITS_INSTANTIATE(MODELT)                                                          \
    template OCounts count_orbits<MODELT>(const MODELT*, i64, i64, const PlaneLayout&,           \
                                          const double*, const double*, const i64*, i64, Team&); \
    template void pack_orbits<MODELT>(const MODELT*, i64, i64, const PlaneLayout&, const double*, \
                                      const double*, const OCounts&, Team&, OLayout&);

DFT_ORBITS_INSTANTIATE(float)
DFT_ORBITS_INSTANTIATE(double)
DFT_ORBITS_INSTANTIATE(std::complex<float>)
DFT_ORBITS_INSTANTIATE(std::complex<double>)
#undef DFT_ORBITS_INSTANTIATE

template void orbit_item<std::complex<float>>(const Call&, const Samples&, const Plane&,
                                              const double*, const OLayout&, const Kernels&,
                                              OScratch&, i64, i64);
template void orbit_item<std::complex<double>>(const Call&, const Samples&, const Plane&,
                                               const double*, const OLayout&, const Kernels&,
                                               OScratch&, i64, i64);

}  // namespace dft_fast
