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
// bit. A call takes one path, decided from its inputs alone before anything is
// written (src/dft_image.cpp): engine IR, or declined (nothing written; the
// caller runs the reference binding with the same arguments).
//
// This header is included by the AVX2 unit and therefore declares only plain
// types and functions: an AVX2 unit must define no weak symbol (no inline or
// template code is instantiated in it), see cmake/AstroviperKernels.cmake.

#include <cstdint>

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
enum class Path { ir, declined };
// The engine option of the private entries: "auto" (the routing rule) or
// "I" (engine IR whatever the rule says, for the GPU imager's CPU routes).
enum class Engine { automatic, ir };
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
// horizon. The inputs are aligned; image and normalization may be at any
// address (their values are read and written as bytes), and none of the
// arrays may change during the call.
struct Call {
    Entry entry;
    Element image_type;  // float32 or float64 for the uv sampling
    void* image;          // (m_time, m_chan, m_pol, n_l, n_m) of image_type
    void* normalization;  // (m_time, m_chan, m_pol) float64
    const double* vis;    // (n_time, n_baseline, n_vis_chan, n_pol) complex128 as (re, im); null for the uv sampling
    const double* uvw;    // (n_time, n_baseline, 3)
    const double* frequency;
    const i64* frequency_map;
    const i64* time_map;
    const i64* pol_map;
    const double* weight;  // (n_time, n_baseline, n_vis_chan, n_pol)
    const double* l;
    const double* m;
    i64 m_time, m_chan, m_pol, n_l, n_m;
    i64 n_time, n_baseline, n_vis_chan, n_pol;
    int threads;  // processing_function_threads
};

// The decision on a call, which writes nothing: its path, why it declines,
// and what it found. fold is F = n_l n_m / (row classes x column classes),
// a class being a pair of entries of l (or m) with bitwise opposite non-zero
// values or a single entry (the fold of the exact-algebra engine of stage 2).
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
// of 4 (a reference tile's first row) and row_end <= n_l.
struct Part {
    i64 row_begin;
    i64 row_end;
    bool write_normalization;
};

// How engine IR evaluates the w term on the reference's small-angle tiles:
// the reduction-free core of cos_sin_of_turns (there |w (n - 1)| < 1/8 turn,
// where the core is the full function bit for bit), or the full function.
enum class Core { automatic, full };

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
};

// The largest block (samples) and column range (vectors of 4 columns).
constexpr i64 kMaxBlock = 64;
constexpr i64 kMaxColumnVectors = 64;
constexpr i64 kMaxBandRows = 64;
// The most rows of a production band (the S1.3 probe: 32-row bands beat
// 56 and 64 at one thread; the review probe, l9/r1/band_probe_1.json: with
// half-tile column ranges they beat 4- to 16-row bands at 6, 12 and 24).
constexpr i64 kProductionBandRows = 32;

// Decides the path of a call and, unless it declines, writes the
// normalization (if part asks for it) and the image rows of part, each element
// with the bits it has in the whole call (the reference's tiling of the
// whole image is kept), whatever the knobs. Called without the GIL. Raises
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
// built once per instruction set (src/dft_image_ir.inc, compiled by
// src/dft_image_generic.cpp and src/dft_image_avx2.cpp)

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
