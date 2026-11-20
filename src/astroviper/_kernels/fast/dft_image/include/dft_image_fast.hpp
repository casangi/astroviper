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

namespace dft_image_fast {

using i64 = std::int64_t;

// The small-angle mode of this build: "P", cos_sin_of_turns(fl(w (n - 1))) on
// the reference's small-angle tiles (the GPU imager builds the same mode).
constexpr const char* kSmallAngleMode = "P";

// The instruction set of the routines of a call.
// params: astroviper::fast::Isa (fast/common/isa.hpp) at the merge
enum class Isa { generic, avx2 };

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

// Decides the path of a call and, unless it declines, writes the
// normalization (if part asks for it) and the image rows of part, each element
// with the bits it has in the whole call (the reference's tiling of the
// whole image is kept). Called without the GIL. Raises nothing for a resource
// failure: a call that cannot allocate or start its threads declines with
// both outputs untouched.
Path run(const Call& call, Engine engine, Isa isa, const Part& part);

// The kept samples of a call that decide() takes, as the reference's
// collect_samples stores them (cpp:225-320): u, v, w (n_samples) and values
// (n_samples x n_pol x 2, (re w, im w), or x 1, the weight, for the uv
// sampling; +0 for a polarization that is not valid), plane by plane from the
// starts decide() gave; the normalization is added to (in the reference's
// order) if write_normalization. Called without the GIL; allocates nothing.
void pack(const Call& call, const i64* plane_start, double* u, double* v, double* w,
          double* values, bool write_normalization);

// ---------------------------------------------------------------- routines
// built once per instruction set (src/dft_image_ir.inc, compiled by
// src/dft_image_generic.cpp and src/dft_image_avx2.cpp)

// One unit of engine IR: rows of one reference tile (at most 4) by its
// columns, for the samples of one plane in their stored order. The columns
// are padded to `vectors` vectors of 4 (the padded lanes repeat the last
// column and are never written).
struct IrTile {
    const double* u;  // n_samples, then v, w and values likewise
    const double* v;
    const double* w;
    const double* values;  // n_samples x n_pol x components
    i64 n_samples;
    i64 n_pol;
    int components;      // 2 (dft_image) or 1 (the uv sampling)
    bool complex_image;  // whether the imaginary sums are needed
    double tile_max;     // max |n - 1| over the whole reference tile
    const double* l;     // rows values of l
    i64 rows;            // 1 .. 4
    const double* m;     // 4 vectors values of m (64-byte aligned)
    const double* nm1;   // rows x 4 vectors values of n - 1 (64-byte aligned)
    i64 vectors;
    double* cos_v;   // scratch, 4 vectors values each (64-byte aligned)
    double* sin_v;
    double* acc_re;  // the sums, n_pol x rows x 4 vectors each (64-byte aligned)
    double* acc_im;  // (written only for a complex image)
};

struct Kernels {
    const char* isa;  // "generic" or "avx2"

    // cos(2 pi t) and sin(2 pi t) of count angles t in turns by the vector
    // cos_sin_of_turns of the routines (the reference's tree, node by node).
    void (*cos_sin_turns)(const double* turns, i64 count, double* cos_values,
                          double* sin_values);

    // The sums of one IR unit (acc_re, and acc_im for a complex image), each
    // from +0 in sample order, with the reference's operations per term.
    void (*ir_tile)(const IrTile& tile);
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
// AVX2 routines), and the best instruction set of this CPU.
const Kernels& kernels(Isa isa);
// params: replaced by best_isa() of fast/common/isa.hpp at the merge
Isa best_isa();

}  // namespace dft_image_fast
