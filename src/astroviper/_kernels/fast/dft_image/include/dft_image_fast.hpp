#pragma once

// The fast DFT imager (dft_image and dft_image_uv_sampling): internal
// interfaces of the module _dft_image_fast_ext.
//
// It computes what the reference imager computes (direct_fourier_transform.cpp
// of direct_fourier_transform_cpp),
//
//     I[p] += n sum_k value_k[p] exp(-2 pi i (u_k l + v_k m + w_k (n - 1))),
//
// with the reference's arithmetic: engine IR ("I") evaluates every term as
// the reference does, vectorised across pixels, except that the reference's
// truncated series of the w term on its small-angle tiles is replaced by the
// function it truncates, cos_sin_of_turns of fl(w (n - 1)) (small-angle mode
// P, kSmallAngleMode). Every value it writes on a call without a w != 0 kept
// sample, and every full-phase term, is therefore the reference's, bit for
// bit. Engine XA ("X") folds the image grid into classes of mirror pixels
// (entries of l, or of m, with bitwise opposite values) and evaluates a
// plane's w == 0 samples as one real GEMM per unit of classes (its Z part)
// and its w != 0 samples by slots that share the w term fl(w (n - 1)) of the
// four mirror pixels of a class pair (its N part), with phases exact before
// one rounding (path S's reduced_turns) and its own frozen order of sums (FD
// 3.3.6); its bits are tests/unit/kernels/dft_image_twin.py's xa_twin, not
// the reference's. A call takes one path, decided from its inputs alone
// before anything is written (src/dft_image.cpp): engine XA where the grid
// folds (F = n_l n_m / (row classes x column classes) >= 3) and the call has
// at least its entry's floor of kept samples per plane with one (the
// routing rule),
// else engine IR, or declined (nothing written; the caller runs the
// reference binding with the same arguments).
//
// This header is included by the AVX2 unit and therefore declares only plain
// types and functions: an AVX2 unit must define no weak symbol (no inline or
// template code is instantiated in it), see cmake/AstroviperKernels.cmake.

#include <cstdint>

#include "sample_view.hpp"

// The instruction set of the fast modules (fast/common/isa.hpp), declared
// here without its values: the AVX2 unit includes this header and must not
// include isa.hpp, whose inline functions would be weak symbols there. The
// generic units that name its values or call best_isa() or parse_isa()
// include isa.hpp.
namespace astroviper::fast {
enum class Isa;
}  // namespace astroviper::fast

namespace dft_image_fast {

using i64 = std::int64_t;

// The small-angle mode of this build: "P", cos_sin_of_turns(fl(w (n - 1))) on
// the reference's small-angle tiles (the GPU imager builds the same mode).
constexpr const char* kSmallAngleMode = "P";

// The instruction set of the routines of a call (the entries' isa option).
using Isa = astroviper::fast::Isa;

enum class Entry { image, uv_sampling };
enum class Element { float32, float64, complex64, complex128 };
enum class Path { ir, xa, declined };
// The engine option of the private entries: "auto" (the routing rule), "I"
// (engine IR whatever the rule says, for the GPU imager's CPU routes) or,
// for the tests' private image entry only, "X" (engine XA whatever the grid's
// fold).
enum class Engine { automatic, ir, xa };
// The routing rule's least fold factor for engine XA (FD 2.4 (3)).
constexpr double kFoldMin = 3.0;
// The routing rule's sample floors for engine XA (FD 2.4 (3)), per entry: a
// call takes engine XA only with at least this many kept samples per plane
// with a kept sample (n_samples >= floor * planes_with_samples). XA's work
// per plane has a fixed part over its classes (its C tiles, their
// combination) that engine IR does not have, so below their crossover
// engine IR is the faster. Measured (M, L9b S2.5, two runs): the largest
// crossover on memo A2's and A3's grids at 1 and 6 threads with the AVX2
// routines was 96 samples per plane (complex64 image) and 256 (float32
// PSF); each floor is the least power of two from which engine XA is at
// least 5 % faster than engine IR in all of those. The floors depend on
// neither the threads nor the instruction set (the bits would).
constexpr i64 kXaMinSamplesImage = 128;
constexpr i64 kXaMinSamplesUv = 256;
// Why a call is declined (none when it is not), in the order the predicate
// tests them (tests/unit/kernels/dft_image_cases.py, decline_reason): the
// reference binding would convert an argument or raise; an output shares
// bytes with the other or with an input; no pixel; a kept sample with
// (|u| + |v|) + |w| >= 2^50 (NaN included); a kept weighted value that is
// not finite, or a plane and polarization whose sum of |re| + |im| exceeds
// 2^1000. Last, a buffer that cannot be allocated or a thread that cannot be
// started (the predicate cannot foresee it).
enum class Reason { none, args, overlap, empty, range, values, resources };

// One call, as the reference binding sees it after its checks
// (python/bindings.cpp): C-contiguous arrays with the reference's shapes,
// maps within their image axes and direction cosines in front of the
// horizon. The samples (vis and weight) are read through their views; the
// other inputs are aligned; image and normalization may be at any address (their values are read and written as bytes), and none of the
// arrays may change during the call.
struct Call {
    Entry entry;
    Element image_type;  // float32 or float64 for the uv sampling
    void* image;          // (m_time, m_chan, m_pol, n_l, n_m) of image_type
    void* normalization;  // (m_time, m_chan, m_pol) float64
    astroviper::ComplexSamples vis;  // (n_time, n_baseline, n_vis_chan, n_pol); empty for the uv sampling
    const double* uvw;    // (n_time, n_baseline, 3)
    const double* frequency;
    const i64* frequency_map;
    const i64* time_map;
    const i64* pol_map;
    astroviper::RealSamples weight;  // (n_time, n_baseline, n_vis_chan, n_pol)
    const double* l;
    const double* m;
    i64 m_time, m_chan, m_pol, n_l, n_m;
    i64 n_time, n_baseline, n_vis_chan, n_pol;
    int threads;  // processing_function_threads
};

// The decision on a call, which writes nothing: its path, why it declines,
// and what it found. fold is F = n_l n_m / (row classes x column classes),
// a class being a pair of entries of l (or m) with bitwise opposite non-zero
// values or a single entry (engine XA's fold; formed when the engine option
// is not "I" or when decide() asks for it, else 0).
struct Decision {
    Path path;
    Reason reason;
    i64 n_samples;            // kept samples
    i64 planes_with_samples;  // image planes (time, channel) with a kept sample
    i64 small_angle_tiles;    // (plane, reference tile) pairs a small-angle term reaches
    double fold;
};

// The decision that the entries take for a call (the same function), without
// writing anything. plane_start, if not null, receives the n_planes + 1
// starts of each plane's kept samples (n_planes = m_time m_chan) when the
// call is not declined. Called without the GIL. Raises nothing: a decision
// that cannot allocate declines (reason resources).
Decision decide(const Call& call, Engine engine, i64* plane_start);

// The rows of the image a call writes, and whether it writes the
// normalization: the whole call is {0, n_l, true}. row_begin is a multiple
// of 4 (a reference tile's first row) and row_end <= n_l. Engine XA computes
// the classes with a member among these rows and writes only these rows.
struct Part {
    i64 row_begin;
    i64 row_end;
    bool write_normalization;
};

// How the engines evaluate the w term where they may take the reduction-free
// core of cos_sin_of_turns, which is the full function bit for bit wherever
// |t| <= 1/8 turn: engine IR on the reference's small-angle tiles (there
// |fl(w (n - 1))| < 1/8), engine XA for a sample whose 4 lanes of a quad of
// column classes all have |t| <= 1/8 (FD 3.3.4); or always the full function.
// Neither choice changes a bit.
enum class Core { automatic, full };

// How engine XA's units get their Z part's tables (Knobs::xa_tables): by the
// production rule, each its own, or shared. Neither changes a bit.
enum class XaTables { automatic, unit, shared };

// How engine IR cuts a call into work, none of which changes a bit (each
// element's sums keep their start, terms and order; the tiling that selects
// the w evaluation is always the whole call's reference tiling). The
// defaults are the production rule.
struct Knobs {
    // Rows per band, a multiple of 4 from 4 to 64; 0: the production rule,
    // the n_l rows in ceil(n_l / kProductionBandRows) equal bands, rounded
    // up to a multiple of 4 rows (4 .. kProductionBandRows), whatever the
    // threads.
    i64 band_rows = 0;
    // Samples per block, 1 .. kMaxBlock; 0: kMaxBlock.
    i64 block = 0;
    // Whether the polarizations of a plane share chains of sums (FD 3.2.3):
    // none for a polarization stored as +-0 on every sample (its sums stay
    // +0, and it is still written), one chain for polarizations whose stored
    // values are bitwise equal on every sample. false: every polarization
    // has its own chain.
    bool share_chains = true;
    // Vectors of 4 columns per column range, 1 .. kMaxColumnVectors, the
    // ranges also cut at every reference column tile's boundary; 0: the
    // production rule, ranges of whole reference column tiles holding at
    // most min(256, 4096 / band rows) padded columns (at least one tile)
    // when they give the planes with samples at least 2 units per worker,
    // else every reference column tile in two ranges (half the widest
    // tile's vectors, rounded up).
    i64 column_vectors = 0;
    Core core = Core::automatic;
    // Engine XA's C tile: the row classes of a unit's band and the column
    // classes of its tile, at most xa_tile each (1 .. kXaMaxTile); 0: the
    // production rule (FD 3.3.7), bands of at most kXaMaxTile row classes
    // (fewer when a unit's GEMM rows would pass kXaMaxRows) and tiles of at
    // most kXaMaxTile column classes, narrowed, the larger of the two first,
    // until the planes with samples have at least 2 units per worker (with
    // shared tables: a plane, bands first, xa_units per worker); a band is
    // narrowed only while the largest band of the next split keeps at least
    // 2 row classes, a tile while the largest tile keeps at least 3 column
    // classes, and the classes are cut as evenly as integers allow, so a band
    // can hold a single class and a tile two.
    i64 xa_tile = 0;
    // Engine XA's Z part tables (FD 3.3.7): the production rule (automatic:
    // shared where the units were narrowed for the workers and the plane's C
    // tiles fit, in rounds of blocks that fit the same), each unit its own,
    // or shared (once per (plane, block) for every class, the planes in
    // turn, each with its own units; one block a round, for the tests).
    XaTables xa_tables = XaTables::automatic;
    // Engine XA's units per worker where its tables are shared: the bands
    // narrowed until a plane has at least xa_units units per worker (1 ..
    // kXaMaxUnitsPerWorker; a band only while the largest of the next split
    // keeps at least 2 classes, as for xa_tile); 0: the production rule,
    // kXaSharedUnitsPerWorker. Each unit's (class pair) sums are its own, so
    // this changes no bit.
    i64 xa_units = 0;
};

// The largest block (samples) and column range (vectors of 4 columns).
constexpr i64 kMaxBlock = 64;
constexpr i64 kMaxColumnVectors = 64;
constexpr i64 kMaxBandRows = 64;
// Engine XA's block of w == 0 samples (FD 2.3, 3.3.6: K_B, a constant that
// selects bits): each element of a unit's C tile is the sum of the blocks'
// sums in order, each block's a sequential sum from +0 in stored order.
constexpr i64 kXaBlock = 256;
// Engine XA's block of w != 0 samples (FD 2.3, 3.3.6: K_BN, a constant that
// selects bits): each slot of a unit's C_N tile is the sum of the blocks'
// sums in order, each block's a sequential sum from +0 in stored order.
constexpr i64 kXaBlockN = 128;
// The most classes of a unit's row band or column tile (FD 3.3.7), and the
// most GEMM rows of a production unit ((row class, chain, part) rows).
constexpr i64 kXaMaxTile = 64;
constexpr i64 kXaMaxRows = 1024;
// The units per worker of a plane whose tables are shared (Knobs::xa_units'
// production value), and the knob's largest value. With shared tables every
// round of blocks ends in a barrier, and the team hands out units to
// whichever worker is free; with 2 units per worker the round waited for the
// slowest worker, which on the 5900X is often a core of the second CCD
// (CPPC ranks 166-191 against 196-216) where the scheduler put a thread. M
// (L9b S2.6, A2 160^2 c64 w zeroed, fresh processes, medians): T = 6 0.711 s
// with 2, 0.680 with 4, 0.699 with 8, 0.687 with 16 (6 threads on one CCD:
// 0.687 whatever the units); T = 12 0.577 / 0.492 / 0.499 (2 / 4 / 16);
// T = 24 0.509 / 0.515 / 0.577.
constexpr i64 kXaSharedUnitsPerWorker = 4;
constexpr i64 kXaMaxUnitsPerWorker = 64;
// The most rows of a production band (the S1.3 probe: 32-row bands beat
// 56 and 64 at one thread; the review probe, l9/r1/band_probe_1.json: with
// half-tile column ranges they beat 4- to 16-row bands at 6, 12 and 24).
constexpr i64 kProductionBandRows = 32;

// Decides the path of a call and, unless it declines, writes the
// normalization (if part asks for it) and the image rows of part, each element
// with the bits it has in the whole call (engine IR keeps the reference's
// tiling of the whole image, engine XA the classes of the whole grid),
// whatever the knobs. Called without the GIL. Raises
// nothing for a resource failure: a call that cannot allocate or start its
// threads declines with both outputs untouched. The knobs must be in their
// ranges (the binding checks them).
Path run(const Call& call, Engine engine, Isa isa, const Part& part, const Knobs& knobs = {});

// The kept samples of a call that decide() takes, as the reference's
// collect_samples stores them (cpp:225-320): u, v, w (n_samples) and values
// (n_samples x n_pol x 2, (re w, im w), or x 1, the weight, for the uv
// sampling; +0 for a polarization that is not valid), plane by plane from the
// starts decide() gave; the normalization is added to (in the reference's
// order) if write_normalization. Called without the GIL. Allocates its two
// scratch vectors (n_vis_chan scales, a cursor per plane) before it writes
// anything; std::bad_alloc from them propagates (the binding's MemoryError,
// raised once the GIL is held again, both outputs untouched).
void pack(const Call& call, const i64* plane_start, double* u, double* v, double* w,
          double* values, bool write_normalization);

// ---------------------------------------------------------------- routines
// built once per instruction set (src/dft_image_ir.inc and
// src/dft_image_xa.inc, compiled by src/dft_image_generic.cpp and
// src/dft_image_avx2.cpp)

// One unit of engine IR, as the routines see it: one plane's samples in
// their stored order, a band of the image's rows (its first row a multiple
// of 4, so that rows 4 q .. 4 q + 3 of the band lie in its q-th reference row
// tile) and a range of pixel vectors (4 consecutive columns of one row inside
// one reference column tile; a tile's last vector is padded with its last
// column, whose padded lanes are computed and never written). The routines
// add one block of the plane's samples to the sums of each of the plane's
// chains (a chain sums the terms of one polarization's values, which other
// polarizations with the same values share), the sums staying in memory
// between blocks: the first block (its first sample 0) starts every sum
// from +0 without reading them, a later one adds to them. A block whose
// samples all have w == 0 takes the fused kernel of the separable product,
// the others stage P and stage A (which read nm1, tile_max and paths).
struct IrUnit {
    const double* u;       // the plane's samples (n_samples each), then v and w
    const double* v;
    const double* w;
    const double* values;  // n_samples x n_pol x components
    i64 n_pol;
    i64 chains;               // the plane's chains, 0 .. n_pol
    const i64* chain_pol;     // per chain, the polarization whose values it sums
    int components;        // 2 (dft_image) or 1 (the uv sampling)
    bool complex_image;    // whether the imaginary sums are needed
    Core core;
    const double* l;       // the band's rows values of l
    i64 rows;              // 1 .. kMaxBandRows
    i64 vectors;           // 1 .. kMaxColumnVectors
    const double* m;       // 4 vectors values of m, padded (32-byte aligned)
    const double* nm1;     // n - 1, padded: row r at nm1 + r nm1_stride (32-byte aligned)
    i64 nm1_stride;
    // max |n - 1| over the whole reference tile: the band's row tile q and the
    // c-th column tile of the range at tile_max[q tile_max_stride + c]
    const double* tile_max;
    i64 tile_max_stride;
    i64 column_tiles;          // reference column tiles the range reaches
    const unsigned char* vector_tile;  // per vector, its column tile in the range (0 based)
    const unsigned char* vector_last_lane;  // per vector, its last column's lane (< 3: padded)
    // scratch, sized for kMaxBlock samples and the unit (64-byte aligned)
    double* row_turns;     // rows x kMaxBlock: fl(u l), then its cos and sin
    double* row_cos;
    double* row_sin;
    double* column_turns;  // vectors x kMaxBlock x 4: fl(v m), then its cos and sin
    double* column_cos;
    double* column_sin;
    double* stage;         // kMaxBlock x 2 x 4: a pixel vector's (cos, sin) per sample
    unsigned char* paths;  // kMaxBlock x row tiles x column_tiles: the w evaluation
    unsigned char* phasors;  // kMaxBlock: whether a sample needs the separable phasors
    double* acc_re;        // the sums: chains x rows x 4 vectors each
    double* acc_im;        // (only for a complex image)
};

// One unit of engine XA (FD 3.3.3-3.3.4, 3.3.7), as the routines see it: one
// plane's samples, a band of row classes and a tile of column classes; the
// phasors (cos_a, sin_a) and (cos_b, sin_b) of a sample are those of
// reduced_turns(u, l_a) and reduced_turns(v, m_b) at the classes'
// representatives (path S's turns, exact before one rounding).
//
// The Z part, the plane's w == 0 samples in stored order (by their index
// among the plane's samples), is a GEMM with a row (a, h, part) = (a chains
// + h) parts + part per row class a of the band, chain h and part: for
// dft_image (parts 4) x cos_a, y sin_a, y cos_a, x sin_a (x + i y the chain's
// stored value), for the uv sampling (parts 2) w cos_a, w sin_a; a column
// (b, cos | sin) = 2 b + 0 | 1 per column class b of the tile: cos_b, sin_b.
// xa_z_block adds one block of the samples to the unit's C tile: each element
// gets the block's sum from +0 of one rounded product A B per sample, in
// stored order, added once (C = C + sum).
//
// The N part, the plane's w != 0 samples in stored order, has slots per row
// class a, chain h and column class b: per sample, t = fl(w (n - 1)) at the
// representatives (a, b), (cos_e, sin_e) = cos_sin_of_turns(t), P1 = cos_a
// cos_b, P2 = sin_a sin_b, P3 = sin_a cos_b, P4 = cos_a sin_b, zx = (x cos_e)
// + (y sin_e), zy = (y cos_e) - (x sin_e), and the 8 slots S1c += zx P1,
// S2c += zy P3, S3s += zy P4, S4s += zx P2, S3c += zy P1, S4c += zx P3,
// S1s += zx P4, S2s += zy P2 in this order (the uv sampling: zx = w cos_e,
// zy = -(w sin_e), 4 slots U1 += zx P1, U2 += zx P2, U3 += zy P3,
// U4 += zy P4). xa_n_block adds one block of the samples to the unit's C_N
// tile: each slot gets the block's sum from +0 of its terms in stored order,
// added once (C_N = C_N + sum).
struct XaUnit {
    const double* u;       // the plane's samples (its n_samples each), then v and w
    const double* v;
    const double* w;
    const double* values;  // n_samples x n_pol x components
    const i64* z_index;    // the plane's w == 0 samples, in stored order
    const i64* n_index;    // the plane's w != 0 samples, in stored order
    i64 n_pol;
    i64 chains;               // the plane's chains, 1 .. n_pol
    const i64* chain_pol;     // per chain, the polarization whose values it sums
    int components;        // 2 (dft_image) or 1 (the uv sampling)
    Core core;             // the N part's w term: the core where it may (automatic), or full
    const double* l;       // the band's row classes' representatives' l
    i64 rows;              // 1 .. kXaMaxTile row classes
    const double* m;       // the tile's column classes' representatives' m
    i64 columns;           // 1 .. kXaMaxTile column classes
    // the C tile, by GEMM columns: element (row, column) at c[column ldc +
    // row], ldc the GEMM rows rounded up to a multiple of 8, 6 ceil(columns /
    // 3) columns (64-byte aligned; the padding is computed, never read)
    double* c;
    i64 ldc;
    // The N part's quads of column classes (classes 4 q .. 4 q + 3 of the
    // tile in the lanes of a vector), ceil(columns / 4) of them; n - 1 at the
    // representatives of row class i and quad q's 4 classes at nu[4 (i quads
    // + q)] (+0 past the tile's last class); and the C_N tile: slot s of row
    // class i and chain h at c_n[((i chains + h) slots + s) 4 quads + 4 q +
    // lane], slots 8 (dft_image) or 4 (the uv sampling), in the order above
    // (lanes past the last class are computed, never read).
    i64 quads;
    const double* nu;
    double* c_n;
    // The Z part's tables of a block: (cos_a, sin_a) of row class i and
    // sample k at row_table[i row_stride + 2 k], (cos_b, sin_b) of column
    // class j at column_table[j column_stride + 2 k] (the unit's own, which
    // xa_z_block writes, or the shared ones of the block, which xa_z_gemm
    // reads; 64-byte aligned, strides of at least 2 kXaBlock)
    double* row_table;
    i64 row_stride;
    double* column_table;
    i64 column_stride;
    // scratch, sized for kXaBlock samples and the unit (64-byte aligned)
    double* u_split;       // 3 x kXaBlock: a block's u, its high and low parts
    double* v_split;       // 3 x kXaBlock: the same of v
    double* a_panel;       // kXaBlock x 8: 8 rows of A
    double* n_rows;        // rows x kXaBlockN x 2: the N part's (cos_a, sin_a) per sample
    double* n_columns;     // quads x kXaBlockN x 8: per quad and sample, cos_b of its lanes, then sin_b
    double* n_stage;       // kXaBlockN x 24: per sample, cos_e, sin_e, P1, P2, P3, P4 of a quad's lanes
};

struct Kernels {
    const char* isa;  // "generic" or "avx2"

    // cos(2 pi t) and sin(2 pi t) of count angles t in turns by the vector
    // cos_sin_of_turns of the routines (the reference's tree, node by node).
    void (*cos_sin_turns)(const double* turns, i64 count, double* cos_values,
                          double* sin_values);

    // The same by the reduction-free core of cos_sin_of_turns, the bits of the
    // full function wherever |t| < 1/8 (no reduction happens there).
    void (*core)(const double* turns, i64 count, double* cos_values, double* sin_values);

    // Adds samples first .. first + count - 1 (count <= kMaxBlock) of the
    // unit's plane to the sums of its chains, each term with the reference's
    // operations, in sample order; first == 0 sets the sums to its terms
    // added to +0 (the sums are not read).
    void (*ir_block)(const IrUnit& unit, i64 first, i64 count);

    // Every pixel's n = sqrt(1 - r2) and, unless n_minus_one is null, n - 1 =
    // -r2 / (1 + n), r2 = l l + m m, of rows x n_m pixels (row-major), as the
    // reference's direction_n forms them (cpp:165-171): each lane the
    // correctly rounded scalar operation.
    void (*direction_n)(const double* l, i64 rows, const double* m, i64 n_m, double* n,
                        double* n_minus_one);

    // Engine XA's Z part (src/dft_image_xa.inc): adds the unit's w == 0
    // samples z_index[first] .. z_index[first + count - 1] (count <=
    // kXaBlock, one block) to its C tile, as XaUnit says, from the tables it
    // writes into its row_table and column_table first.
    void (*xa_z_block)(const XaUnit& unit, i64 first, i64 count);

    // Engine XA's N part: adds the unit's w != 0 samples n_index[first] ..
    // n_index[first + count - 1] (count <= kXaBlockN, one block) to its C_N
    // tile, as XaUnit says.
    void (*xa_n_block)(const XaUnit& unit, i64 first, i64 count);

    // The Z part's GEMM of one block, as xa_z_block without its tables: from
    // the unit's row_table and column_table as they are (FD 3.3.7's shared
    // tables).
    void (*xa_z_gemm)(const XaUnit& unit, i64 first, i64 count);

    // One shared table of a block: the coordinate (u or v) of the samples
    // index[0 .. count - 1] (count <= kXaBlock), split into split (3 x
    // kXaBlock), and at table[i stride + 2 k] the (cos, sin) of
    // reduced_turns(coordinate of sample k, x[i]) for the n classes i (the
    // values xa_z_block computes for its own tables).
    void (*xa_z_table)(const double* coordinate, const i64* index, i64 count, const double* x,
                       i64 n, double* table, i64 stride, double* split);
};

// The AVX2 routines exist where the build adds the AVX2 unit (AV_HAVE_AVX2)
// and the target is x86-64, the condition of that unit's body.
#if defined(AV_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
#define DFT_IMAGE_FAST_AVX2 1
#endif

Kernels generic_kernels();
#if defined(DFT_IMAGE_FAST_AVX2)
Kernels avx2_kernels();
#endif

// The routines of an instruction set (the generic ones where the build has no
// AVX2 routines); fast/common/isa.hpp's best_isa() names the best one of this
// CPU, and its parse_isa() the one an isa option names.
const Kernels& kernels(Isa isa);

}  // namespace dft_image_fast
