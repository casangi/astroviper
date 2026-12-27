#pragma once

// Path B of the fast dft_predict (src/dft_exact_w.cpp): the calls with w != 0, and the
// w = 0 calls whose path S would cost too much (D-B2), plane by plane by one of two engines:
// engine R, the reference's own arithmetic vectorised across samples, so that every value it
// writes on its planes is the reference's; or engine O (src/dft_orbits.cpp), the exact sum over
// the orbits of the axes' mirror symmetries, within an oracle bound of the exact value as path
// S is, on the dense mirror-symmetric planes where the engine rule (engine_of) chooses it: the
// layout of a plane's orbits, its counting pass, the choice between the engines, its packing
// and its items. The rule is a function of the plane, l, m and pol_map alone; a D-B2 call takes
// engine R on every plane, and the call's _engine option can force either engine.

#include <algorithm>
#include <cstdint>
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

// The chains of a plane (Chains), in the order of their first visibility polarization.
Chains chains_of(const PlaneLayout& layout, const i64* pol_map, i64 n_pol);

// Whether a pixel of a plane is one of its layout's: non-zero in a referenced component.
template <typename ModelT>
bool kept(const ModelT* plane, i64 n_pixels, i64 pixel, const PlaneLayout& layout) {
    for (const PlaneLayout::Component& c : layout.components) {
        if (part_of(plane[c.pol * n_pixels + pixel], c.part) != 0.0) return true;
    }
    return false;
}

// The per-worker buffers of engine R (the worker's index in Team::run).
struct BScratch {
    Buffer u, v, w;               // an item's samples, in turns: kLanes each
    Buffer sum_re, sum_im;        // their sums: kLanes per chain
    Buffer cos_block, sin_block;  // their phasors at a block of pixels: kLanes per pixel
};

// ---------------------------------------------------------------- engine O's layout
//
// Engine O sums a plane over the orbits of its pixels under the mirror symmetries of its axes
// (src/dft_orbits.cpp has the definitions in full):
//
// * an axis's classes (axis_classes): index i pairs with i' when x[i'] is bitwise -x[i], x[i]
//   is not +-0 and each of the two bit patterns occurs exactly once on the axis; every other
//   index is a class of its own (+-0 always). The representative is the member with x > 0,
//   else the only member. A class is kept when a member is a kept row (or column) of the
//   plane's layout, and the kept classes are ranked by their representative's index;
// * a quad (A, B), A a kept row class and B a kept column class, is non-empty when one of its
//   up to 4 pixels is non-zero (kept). It is one O4 record of folded weights P1 .. P4 per
//   component, or merged with its octant partner (B*, A*) into one O8 record (P1 .. P4 and
//   P'1 .. P'4) held by the one of the two with the smaller (row rank, column rank);
// * records are packed by tiles of kOTileCells^2 cells of (row rank, column rank) (OTile).

// The kept classes of one image axis, in rank order (the ascending index of their
// representative).
struct AxisClasses {
    std::vector<i64> representative;  // per class: its representative's index on the axis
    std::vector<i64> partner;         // per class: its other member's index, or -1
};

// The kept classes of the axis x[0 .. n - 1], kept[i] != 0 for its kept indices.
AxisClasses axis_classes(const double* x, i64 n, const std::vector<unsigned char>& kept);

// The engine of path B that computes a plane (engine_of).
enum class BEngine { R, O };

// The counting pass of one plane (count_orbits): its classes and octant partners, its records
// per tile, where each is packed, the cost and memory measures of both engines and the choice.
struct OCounts {
    AxisClasses rows, columns;
    // The octant partners, by rank: per row class A, the column class A* whose
    // representative's |m| is bitwise |l| of A's representative, and per column class B, the
    // row class B* whose representative's |l| is bitwise |m| of B's; -1 unless exactly one
    // kept row class and exactly one kept column class have that magnitude (so that the
    // partner of (B*, A*) is (A, B)).
    std::vector<i64> row_star, column_star;
    i64 n_components = 0;  // N_c: the layout's components
    i64 n_tile_rows = 0, n_tile_columns = 0;

    // A non-empty tile (one with a record).
    struct Tile {
        i64 tile_row, tile_column;  // its cells: ranks from kOTileCells * tile_row and _column
        i64 n4, n8;                 // its O4 and O8 records
        i64 rows, columns;          // rows_t, cols_t: its row and column classes with a record
        bool has_o8;
        i64 record_begin, weight_begin, rows_begin;  // where its records, weights, rows start
    };
    std::vector<Tile> tiles;          // the non-empty tiles, in row-major tile order
    std::vector<i64> tile_row_begin;  // per tile row: its first tile (n_tile_rows + 1 values)

    i64 n4 = 0, n8 = 0, n_tiles = 0;
    i64 n_row_entries = 0;  // the sum of rows_t: the packed rows' records tables
    i64 n_weights = 0;      // 4 N_c n4 + 8 N_c n8

    // The measures of the engine choice (engine_of), i64: flops per sample of each engine and
    // the bytes of its packed plane (src/dft_orbits.cpp).
    i64 f_o = 0, f_r = 0, m_o = 0, m_r = 0;
    BEngine engine = BEngine::R;
};

// O if 2 F_O <= F_R and M_O <= M_R, else R (the call's D-B2 is the caller's).
BEngine engine_of(const OCounts& counts);

// The counting pass of a plane (m_pol x n_l x n_m values, as for analyse_plane) whose layout
// analyse_plane gave for pol_map (n_pol values) and m: its classes, records, tiles and the
// engine choice. Parallel over the row classes on team, with integer reductions only, so its
// result does not depend on the workers. Allocates (std::bad_alloc) only its own result and
// scratch: it runs before the packing's allocation.
template <typename ModelT>
OCounts count_orbits(const ModelT* plane, i64 n_l, i64 n_m, const PlaneLayout& layout,
                     const double* l, const double* m, const i64* pol_map, i64 n_pol, Team& team);

// A plane's packed records (pack_orbits), in buffers that reserve sizes from the counting pass
// and keeps for later planes up to that size.
struct OLayout {
    // Per tile: its cells, its rows' records tables, its records and weights (OTile).
    struct Tile {
        std::int32_t tile_row, tile_column, n_rows, n_records, n8;
        i64 rows_begin, record_begin, weight_begin;
        std::uint64_t column_mask;
        double max_abs_nu;
    };

    i64 n_row_classes = 0, n_column_classes = 0, n_tiles = 0, n_components = 0;
    // The class tables, by rank: the representative's l (rows) and m (columns), and the
    // octant partners' representatives: m of A* (rows) and l of B* (columns), 0 where none.
    std::vector<double> row_l, row_star_m, column_m, column_star_l;
    std::vector<Tile> tiles;
    std::vector<ORowRecords> rows;
    std::vector<std::int32_t> column;  // per record (OTile)
    std::vector<double> nu;            // per record
    std::vector<double> weights;       // 4 N_c per O4 record, 8 N_c per O8 record

    // Room for a plane of these counts (std::bad_alloc), before anything is packed.
    void reserve(const OCounts& counts);

    // The view of packed tile t.
    OTile tile(i64 t) const;

    // The view of the class tables.
    OClasses classes() const;
};

// The per-worker buffers of engine O (the worker's index in Team::run): an item's samples (u,
// v and w in turns, kOBlockSamples each), its sums (kOBlockSamples per component) and the
// tables of one tile for one lane group (kOTableDoubles).
struct OScratch {
    Buffer u, v, w;
    Buffer x_re, x_im;
    Buffer tables;
};

// Room in scratch for the items of planes of up to n_components components (orbit_item).
void reserve(OScratch& scratch, i64 n_components);

// The items per worker that engine O's item size aims at (orbit_item_samples). The item size
// only cuts a plane's samples into items, so it selects no bit (the lanes are independent, and
// the core and the full function give the same bits). Measured (M, lane l3b fix round 1, HL
// Tau at 6 and 2 threads, 16 to 4,096 rows): 1 is the fastest or within noise of it at every
// size, 2 is up to 4 % slower (more passes over the records), and every value gives the same
// bits; items of a fixed kOBlockSamples (before) made the time a step function of
// n_samples / (kOBlockSamples x workers), +81 % from 1,536 to 1,792 rows at 6 threads.
constexpr i64 kOItemsPerWorker = 1;

// The samples of each item of engine O of a plane of n_samples samples in a call of `threads`
// requested workers (processing_function_threads resolved, before the work caps it): the
// plane's samples cut into rounds x threads items of equal size, rounded up to a lane group,
// with rounds = max(kOItemsPerWorker, the rounds of kOBlockSamples-sample items), so that each
// worker gets at least kOItemsPerWorker items (where the plane has that many lane groups) and
// every round is full: no item is larger than kOBlockSamples (the scratch's room), and the time
// of a call grows with its samples per worker, without a step at each multiple of
// kOBlockSamples x threads.
inline i64 orbit_item_samples(i64 n_samples, int threads) {
    const i64 workers = std::max(threads, 1);
    const i64 full = (n_samples + kOBlockSamples * workers - 1) / (kOBlockSamples * workers);
    const i64 items = std::max(kOItemsPerWorker, full) * workers;
    const i64 size = round_up((n_samples + items - 1) / items, kOGroupLanes);
    return std::clamp<i64>(size, kOGroupLanes, kOBlockSamples);
}

// The items of engine O of a plane, of item_samples samples each (orbit_item_samples), the
// last one partial.
inline i64 orbit_items(const Plane& plane, i64 item_samples) {
    return round_up(plane.n_samples, item_samples) / item_samples;
}

// Item `item` of a plane packed into packed (its samples first = item x item_samples, ...;
// item_samples <= kOBlockSamples): u, v and w = uvw x scale[channel] (as engine R forms them),
// X = +0 per component and sample; for each tile in order and each lane group of kOGroupLanes
// samples (the lanes past the item's samples have u = v = w = 0 and go unused),
// routines.o_tables, then routines.o_tile, with the core where the call's _core is "auto" and
// fl(max |w| of the group x the tile's max |nu|) <= 1/8; then its samples of vis_data, X
// combined by the layout's correlations (write_samples, as path S writes them). Allocates
// nothing once scratch is reserved.
template <typename VisT>
void orbit_item(const Call& call, const Samples& samples, const Plane& plane, const double* scale,
                const OLayout& packed, const Kernels& routines, OScratch& scratch,
                i64 item_samples, i64 item);

// Packs a plane's records (the plane, layout, l and m of count_orbits, and its counts) into
// packed, reserved for counts: parallel over the tile rows on team, each record at the offset
// that the counting pass gave it, so the layout is a pure function of the plane, l, m and
// pol_map. Allocates nothing. Throws std::logic_error (a bug) if a tile's records, weights or
// rows differ from the counting pass's, or if packed has less room.
template <typename ModelT>
void pack_orbits(const ModelT* plane, i64 n_l, i64 n_m, const PlaneLayout& layout,
                 const double* l, const double* m, const OCounts& counts, Team& team,
                 OLayout& packed);

// The test entry's check of a packed layout against its counting pass, through the tiles'
// views: the tiles, their rows' records tables, records and offsets (std::logic_error).
void check_layout(const OCounts& counts, const OLayout& packed);

// ---------------------------------------------------------------- path B's driver

// Writes the visibilities of a call that takes path B: every sample of the planes (each with
// samples, analysed by analyse_plane), u, v and w scaled by scale (per visibility channel), plane
// p by engines[p] (the call's decision: the engine rule from the counting pass, D-B2's engine R,
// or the engine that the _engine option forces), engine O from its counting pass counts[p]
// (empty for the planes of engine R). Throws std::bad_alloc or std::system_error (no buffer or
// thread) only before its first write, as path S; and std::logic_error if engine R's counted
// pixels of a plane are not its layout's (before any write) or engine O's packing of a plane
// differs from its counting pass (before that plane's first write): bugs, which predict lets
// propagate.
template <typename ModelT, typename VisT>
void predict_exact_w(const Call& call, const Samples& samples, const std::vector<Plane>& planes,
                     const double* scale, const std::vector<BEngine>& engines,
                     const std::vector<OCounts>& counts);

}  // namespace dft_fast
