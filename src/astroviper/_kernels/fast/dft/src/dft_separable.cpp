// The decision between the paths of the fast dft_predict, and path S.
//
// Path S (every used row has w = 0). The phase factor of a sample k then
// separates over the pixel (i, j): exp(2 pi i (u_k l_i + v_k m_j)) = A_ik B_jk,
// so for one real component plane of W = M / n (a part of a model polarization)
//
//     X_k = sum_i A_ik T_ik,   T_ik = sum_j W_ij B_jk,
//
// a GEMM T = W B per model plane, then one sum over the image rows per sample.
// dft_pack.cpp drops the rows and columns that are zero in every component,
// folds the columns with m_b = -m_a (B_b = conj B_a), so that T_re = P cos and
// T_im = Q sin with P = W_a + W_b and Q = W_a - W_b over about n_m / 2
// columns, and sums each distinct component once (XX = YY of a Stokes I sky).
// Visibility polarization p is then V_p = re_sign X[re] + i im_sign X[im].
//
// Every T element is one sequential sum over the folded columns in their fixed
// order (the micro-kernel's depth steps continue it through memory), and every
// X element one over the kept rows in order; a sample's values depend only on
// its u, v and model plane (one time and channel of the model, with all of its
// referenced polarizations), and a block of samples is computed by one thread.
// The bits therefore do not depend on the threads, the blocking or the order
// of the work, nor on how the rows and channels are split between calls that
// take path S, and the generic and AVX2 routines perform the same rounded
// operations (dft_s_kernels.hpp). The path itself is decided per call, from all
// of its planes, rows and w: a split can move some samples between path S and
// path B or the reference, whose results differ at rounding level. The planes
// are packed and computed one at a time, so the packed weights take 16 bytes x
// components x kept rows x folded columns of one plane at most.
//
// The phases u l and v m are exact before one rounding of the reduced angle
// (dft_s_kernels.inc), so path S's error does not grow with the phase, unlike
// the reference's (which rounds u l, v m and their sum).
//
// Path S writes the samples that the reference writes (the used rows' values
// that are not NaN), and nothing else, directly: every buffer is allocated and
// every thread started before the first write, so a call that cannot have
// them declines with vis_data untouched, and after it nothing can fail.
// vis_data may be misaligned. The inputs are read without the GIL, so they
// must not change during the call (as for the reference).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "dft_call.hpp"
#include "dft_exact_w.hpp"
#include "dft_fast.hpp"
#include "isa.hpp"
#include "strict_fp.hpp"

namespace dft_fast {

// A decision kept by decide (dft_fast.hpp): its path, path B's engines and engine O's counting
// passes, and the inputs that they depend on besides the model's values (the engine rule and
// the counts are functions of a plane's kept pixels, l, m and pol_map; the planes with samples,
// of the rows and maps), which predict compares with its own call's before it takes them.
struct KeptDecision {
    // A plane with samples: its model time and channel, and its layout's kept pixels, kept
    // rows and components.
    struct PlaneKey {
        i64 a_time, a_chan, nonzero_pixels, kept_rows, components;
        bool operator==(const PlaneKey&) const = default;
    };
    Path path = Path::declined;
    bool has_w = false;
    EngineChoice engine = EngineChoice::automatic;
    Element model_type = Element::float64;
    i64 m_time = 0, m_chan = 0, m_pol = 0, n_l = 0, n_m = 0, n_pol = 0;
    std::vector<double> l, m;
    std::vector<i64> pol_map;
    std::vector<PlaneKey> planes;
    std::vector<BEngine> engines;  // path B: per plane
    std::vector<OCounts> counts;   // path B: per plane, its counting pass if engine O's
};

namespace {

// Samples per block (one work item), packed rows per band of the GEMM and
// folded columns per step of its depth, as tuned in the prototype (HL Tau,
// Zen 3). Any values give the same bits.
constexpr i64 kBlockSamples = 256;
constexpr i64 kBandRows = 120;
constexpr i64 kDepth = 344;

// Path S is taken when its multiply-adds per sample (components x kept rows x
// folded columns) are at most kAlpha times the reference's terms per sample
// (the non-zero pixels): the prototype measured the crossover against the
// reference at about 70, with scattered sparse models at 2 and 6 threads.
constexpr double kAlpha = 64.0;

i64 greatest_common_divisor(i64 a, i64 b) {
    while (b != 0) {
        const i64 r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// The sizes of a block of count samples of a plane: the block in whole
// micro-panels (width), its components and folded columns, and the rows of a
// band of the GEMM (whole micro-panels and whole kept rows, all of their
// components).
struct BlockShape {
    i64 count, width, n_components, n_columns, band_rows;
};

BlockShape block_shape(const PlaneLayout& layout, i64 count) {
    const auto n_components = static_cast<i64>(layout.components.size());
    i64 band_rows = 0;
    if (n_components > 0) {
        const i64 step =
            kTileRows / greatest_common_divisor(kTileRows, n_components) * n_components;
        band_rows = std::max(step, kBandRows / step * step);
    }
    return {count, round_up(count, kTileSamples), n_components,
            static_cast<i64>(layout.column_a.size()), band_rows};
}

// Room in scratch for the blocks of up to count samples of a plane
// (compute_block) and for its packing (pack_plane: n of the folded columns),
// so that neither allocates.
void reserve(Scratch& scratch, const PlaneLayout& layout, i64 count) {
    const BlockShape shape = block_shape(layout, count);
    scratch.n_a.get(shape.n_columns);
    scratch.n_b.get(shape.n_columns);
    scratch.u.get(shape.count);
    scratch.v.get(shape.count);
    scratch.column_cos.get(shape.n_columns * shape.width);
    scratch.column_sin.get(shape.n_columns * shape.width);
    scratch.t_re.get(shape.band_rows * shape.width);
    scratch.t_im.get(shape.band_rows * shape.width);
    scratch.row_cos.get(shape.count);
    scratch.row_sin.get(shape.count);
    scratch.x_re.get(shape.n_components * shape.width);
    scratch.x_im.get(shape.n_components * shape.width);
}

// The packed weights of a plane (pack_plane), in doubles.
i64 packed_size(const PlaneLayout& layout) {
    const auto n_packed = static_cast<i64>(layout.rows.size() * layout.components.size());
    return round_up(n_packed, kTileRows) * static_cast<i64>(layout.column_a.size());
}

// One block of a plane's samples: its phasors, the GEMM bands with the sums
// over their rows, then its samples of vis_data.
template <typename VisT>
void compute_block(const Call& call, const Samples& samples, const Plane& plane,
                   const double* scale, const double* p, const double* q, i64 block,
                   const Kernels& routines, Scratch& scratch) {
    const PlaneLayout& layout = plane.layout;
    const i64* rows = samples.rows.data() + samples.row_start[plane.a_time];
    const i64* channels = samples.channels.data() + samples.channel_start[plane.a_chan];
    const i64 n_channels = samples.n_channels(plane.a_chan);
    const i64 first = block * kBlockSamples;
    const i64 count = std::min(kBlockSamples, plane.n_samples - first);
    const BlockShape shape = block_shape(layout, count);
    const i64 width = shape.width;
    const i64 n_components = shape.n_components;

    double* x_re = scratch.x_re.get(n_components * width);
    double* x_im = scratch.x_im.get(n_components * width);
    if (n_components > 0) {
        double* u = scratch.u.get(count);
        double* v = scratch.v.get(count);
        for (i64 k = 0; k < count; ++k) {
            const double* uvw = call.uvw + 3 * rows[(first + k) / n_channels];
            const double factor = scale[channels[(first + k) % n_channels]];
            u[k] = uvw[0] * factor;
            v[k] = uvw[1] * factor;
        }
        const i64 n_columns = shape.n_columns;
        const i64 n_packed = static_cast<i64>(layout.rows.size()) * n_components;
        const i64 padded_rows = round_up(n_packed, kTileRows);
        const i64 band_rows = shape.band_rows;
        double* column_cos = scratch.column_cos.get(n_columns * width);
        double* column_sin = scratch.column_sin.get(n_columns * width);
        double* t_re = scratch.t_re.get(band_rows * width);
        double* t_im = scratch.t_im.get(band_rows * width);
        double* row_cos = scratch.row_cos.get(count);
        double* row_sin = scratch.row_sin.get(count);
        std::fill(x_re, x_re + n_components * width, 0.0);
        std::fill(x_im, x_im + n_components * width, 0.0);

        routines.column_phasors(v, count, layout.m_a.data(), n_columns, column_cos, column_sin);
        const i64 panels = width / kTileSamples;
        for (i64 band = 0; band < padded_rows; band += band_rows) {
            const i64 band_panels = std::min(band_rows, padded_rows - band) / kTileRows;
            const i64 band_offset = band / kTileRows * n_columns * kTileRows;
            for (i64 f0 = 0; f0 < n_columns; f0 += kDepth) {
                const i64 depth = std::min(kDepth, n_columns - f0);
                for (int pass = 0; pass < 2; ++pass) {  // T_re = P cos, T_im = Q sin
                    const double* a = (pass == 0 ? p : q) + band_offset + f0 * kTileRows;
                    const double* b = (pass == 0 ? column_cos : column_sin) + f0 * kTileSamples;
                    double* t = pass == 0 ? t_re : t_im;
                    for (i64 jr = 0; jr < panels; ++jr) {
                        for (i64 ir = 0; ir < band_panels; ++ir) {
                            routines.multiply(depth, a + ir * n_columns * kTileRows,
                                              b + jr * n_columns * kTileSamples,
                                              t + ir * kTileRows * width + jr * kTileSamples,
                                              width, f0 > 0);
                        }
                    }
                }
            }
            // X_c += A_i T_ic over the band's kept rows, in row order.
            const i64 band_end = std::min(band + band_rows, n_packed);
            for (i64 r = band; r < band_end; r += n_components) {
                const double l = call.l[layout.rows[r / n_components]];
                routines.row_phasors(u, count, l, row_cos, row_sin);
                for (i64 c = 0; c < n_components; ++c) {
                    const i64 local = (r + c - band) * width;
                    routines.add_row(row_cos, row_sin, t_re + local, t_im + local, count,
                                     x_re + c * width, x_im + c * width);
                }
            }
        }
    }

    write_samples<VisT>(call, samples, plane,
                        n_components > 0 ? layout.correlations.data() : nullptr, x_re, x_im,
                        width, first, count);
}

// The path of a call, decided from its inputs alone and cheapest test first,
// before anything is written, and what the path computes from: the one
// decision of the module (predict_typed takes it, and decide returns it).
struct Decision {
    Path path = Path::declined;
    bool has_w = false;              // some used row has w != 0 (step 1)
    std::vector<double> scale;       // per visibility channel: frequency / c
    std::optional<Samples> samples;  // once u, v and w are in range
    std::vector<Plane> planes;       // the model planes with samples, analysed
    // Path B: per plane, its engine and, for engine O, its counting pass (choose_engines).
    std::vector<BEngine> engines;
    std::vector<OCounts> counts;
};

// The engine of every plane of a call that takes path B (FW section 2.1, step 4): engine R
// or engine O where the call's _engine option forces it; else, for a call with w != 0, E(p)
// of the plane's counting pass (engine_of: a function of the plane, l, m and pol_map alone,
// never of the samples, the threads or the ISA), and engine R for a D-B2 call (w = 0: the
// reference's bits, those of the decline it replaces). The counting pass runs before anything
// is allocated for the packing, on a team of its own (its loop runs over a plane's row
// classes, at most its kept rows); the counts of the planes of engine O are kept for their
// packing, those of engine R dropped.
template <typename ModelT>
void choose_engines(const Call& call, bool has_w, Decision& decision) {
    const std::vector<Plane>& planes = decision.planes;
    decision.engines.assign(planes.size(), BEngine::R);
    decision.counts.assign(planes.size(), OCounts{});
    const bool forced_o = call.engine == EngineChoice::O;
    if (!forced_o && !(call.engine == EngineChoice::automatic && has_w)) return;
    const auto* model = static_cast<const ModelT*>(call.model);
    const i64 plane_size = call.m_pol * call.n_l * call.n_m;
    i64 max_rows = 0;
    for (const Plane& plane : planes)
        max_rows = std::max(max_rows, static_cast<i64>(plane.layout.rows.size()));
    Team counting(resolve_threads(call.threads, max_rows));
    for (std::size_t index = 0; index < planes.size(); ++index) {
        const Plane& plane = planes[index];
        const ModelT* values = model + (plane.a_time * call.m_chan + plane.a_chan) * plane_size;
        OCounts counts = count_orbits(values, call.n_l, call.n_m, plane.layout, call.l, call.m,
                                      call.pol_map, call.n_pol, counting);
        decision.engines[index] = forced_o ? BEngine::O : counts.engine;
        if (decision.engines[index] == BEngine::O) decision.counts[index] = std::move(counts);
    }
}

// The path of a call, steps (1) to (6) of the decision (FW section 2.1), without the engines.
template <typename ModelT>
Decision decide_path(const Call& call) {
    Decision decision;
    const i64 n_rows = call.n_time * call.n_baseline;
    // (1) Whether some used row has w != 0 (-0.0 is 0, a single 5e-324 is
    // not): such a call is path B's.
    bool& has_w = decision.has_w;
    for (i64 row = 0; row < n_rows && !has_w; ++row) {
        const double* uvw = call.uvw + 3 * row;
        has_w = used(uvw) && uvw[2] != 0.0;
    }
    // (2) u, v and w in turns, as the reference scales them, finite and in
    // range, for both paths: path S's phases need |u|, |v| < kMaxTurns, and
    // path B, which performs the reference's operations at any finite turns,
    // keeps the same rule for w, so that a call has one range on every path.
    std::vector<double>& scale = decision.scale;
    scale.resize(static_cast<std::size_t>(call.n_vis_chan));
    for (i64 c = 0; c < call.n_vis_chan; ++c) scale[c] = call.frequency[c] / kSpeedOfLight;
    for (i64 row = 0; row < n_rows; ++row) {
        const double* uvw = call.uvw + 3 * row;
        if (!used(uvw)) continue;
        for (i64 c = 0; c < call.n_vis_chan; ++c) {
            const double u = uvw[0] * scale[c];
            const double v = uvw[1] * scale[c];
            const double w = uvw[2] * scale[c];
            if (!(std::abs(u) < kMaxTurns && std::abs(v) < kMaxTurns && std::abs(w) < kMaxTurns))
                return decision;
        }
    }
    // (3) Every referenced value of the planes with samples finite and bounded,
    // and path S's cost over the call's samples.
    const auto* model = static_cast<const ModelT*>(call.model);
    const i64 plane_size = call.m_pol * call.n_l * call.n_m;
    const Samples& samples = decision.samples.emplace(call);
    std::vector<Plane>& planes = decision.planes;
    double cost = 0.0, reference_cost = 0.0;
    for (i64 a_time = 0; a_time < call.m_time; ++a_time) {
        for (i64 a_chan = 0; a_chan < call.m_chan; ++a_chan) {
            const i64 n_samples = samples.n_rows(a_time) * samples.n_channels(a_chan);
            if (n_samples == 0) continue;
            Plane plane{a_time, a_chan, n_samples, {}};
            const ModelT* values = model + (a_time * call.m_chan + a_chan) * plane_size;
            if (!analyse_plane(values, call.n_l, call.n_m, call.pol_map, call.n_pol, call.m,
                               call.threads, plane.layout))
                return decision;
            const PlaneLayout& layout = plane.layout;
            const auto samples_of_plane = static_cast<double>(n_samples);
            cost += samples_of_plane * static_cast<double>(layout.components.size()) *
                    static_cast<double>(layout.rows.size() * layout.column_a.size());
            reference_cost += samples_of_plane * static_cast<double>(layout.nonzero_pixels);
            planes.push_back(std::move(plane));
        }
    }
    // (4) A call with w != 0 takes path B, each plane by its engine E(p); (5)
    // one at w = 0 takes path S where the cost rule holds, (6) and path B
    // otherwise (D-B2), whose engine R gives the reference's bits, those of the
    // decline it replaces.
    decision.path = has_w || !(cost <= kAlpha * reference_cost) ? Path::exact_w : Path::separable;
    return decision;
}

// The keys of a call's planes with samples (KeptDecision::PlaneKey).
std::vector<KeptDecision::PlaneKey> plane_keys(const std::vector<Plane>& planes) {
    std::vector<KeptDecision::PlaneKey> keys;
    keys.reserve(planes.size());
    for (const Plane& plane : planes) {
        keys.push_back({plane.a_time, plane.a_chan, plane.layout.nonzero_pixels,
                        static_cast<i64>(plane.layout.rows.size()),
                        static_cast<i64>(plane.layout.components.size())});
    }
    return keys;
}

// Throws std::invalid_argument, naming what differs, unless kept was decided for a call of
// these inputs: the path that decide_path gave this call, its w, its _engine option, model
// type and shape, l and m (bitwise), pol_map and planes with samples (their kept pixels, kept
// rows and components). The model's values are not compared: a change of a kept pixel that
// keeps all of these is either harmless (the counts still size the plane's records) or found
// by engine O's packing, which checks itself against the counts (std::logic_error).
void check_kept(const Call& call, const KeptDecision& kept, const Decision& decision) {
    const auto differ = [](const char* what) {
        throw std::invalid_argument(
            std::string("_decision: decide() kept it for other arguments (another ") + what +
            "); pass the decision of the same arguments, or none");
    };
    if (kept.path != decision.path) differ("path");
    if (kept.has_w != decision.has_w) differ("w: w = 0 in every used row, or not");
    if (kept.engine != call.engine) differ("_engine option");
    if (kept.model_type != call.model_type || kept.m_time != call.m_time ||
        kept.m_chan != call.m_chan || kept.m_pol != call.m_pol || kept.n_l != call.n_l ||
        kept.n_m != call.n_m)
        differ("model dtype or shape");
    if (kept.n_pol != call.n_pol || !std::equal(kept.pol_map.begin(), kept.pol_map.end(),
                                                call.pol_map))
        differ("pol_map");
    if (std::memcmp(kept.l.data(), call.l, sizeof(double) * kept.l.size()) != 0 ||
        std::memcmp(kept.m.data(), call.m, sizeof(double) * kept.m.size()) != 0)
        differ("l or m");
    if (kept.planes != plane_keys(decision.planes)) differ("planes, or kept pixels of a plane");
}

// The decision of a call: its path and, for path B, its engines and engine O's counting passes
// (choose_engines), or those of kept, decide's decision for the same arguments (check_kept).
// With kept, decision.engines and decision.counts stay empty: the caller reads kept's.
template <typename ModelT>
Decision decide_call(const Call& call, const KeptDecision* kept) {
    Decision decision = decide_path<ModelT>(call);
    if (kept != nullptr) {
        check_kept(call, *kept, decision);
    } else if (decision.path == Path::exact_w) {
        choose_engines<ModelT>(call, decision.has_w, decision);
    }
    return decision;
}

template <typename ModelT, typename VisT>
Path predict_typed(const Call& call, const KeptDecision* kept) {
    const Decision decision = decide_call<ModelT>(call, kept);
    const i64 n_values = call.n_time * call.n_baseline * call.n_vis_chan * call.n_pol;
    if (decision.path == Path::declined || n_values == 0) return decision.path;  // no write
    const Samples& samples = *decision.samples;
    const std::vector<Plane>& planes = decision.planes;
    const std::vector<double>& scale = decision.scale;
    if (decision.path == Path::exact_w) {
        predict_exact_w<ModelT, VisT>(call, samples, planes, scale.data(),
                                      kept != nullptr ? kept->engines : decision.engines,
                                      kept != nullptr ? kept->counts : decision.counts);
        return Path::exact_w;
    }
    const auto* model = static_cast<const ModelT*>(call.model);
    const i64 plane_size = call.m_pol * call.n_l * call.n_m;

    // Path S, one plane at a time: pack its weights (one item per kept row),
    // then compute its blocks of samples, each writing its samples of
    // vis_data. Every buffer is allocated and every thread started first, so
    // that what can fail (std::bad_alloc, std::system_error) fails before the
    // first write, and nothing after it allocates.
    const Kernels& routines = kernels(call.isa);
    auto n_blocks = [](const Plane& plane) {
        return round_up(plane.n_samples, kBlockSamples) / kBlockSamples;
    };
    int workers = 1;
    for (const Plane& plane : planes) {
        const auto n_kept_rows = static_cast<i64>(plane.layout.rows.size());
        workers = std::max({workers, resolve_threads(call.threads, n_blocks(plane)),
                            resolve_threads(call.threads, n_kept_rows)});
    }
    std::vector<Scratch> scratch(static_cast<std::size_t>(workers));
    Buffer p_buffer, q_buffer;
    for (const Plane& plane : planes) {  // the first block of a plane is its largest
        for (Scratch& room : scratch)
            reserve(room, plane.layout, std::min(kBlockSamples, plane.n_samples));
        p_buffer.get(packed_size(plane.layout));
        q_buffer.get(packed_size(plane.layout));
    }
    Team team(workers);
    for (const Plane& plane : planes) {
        const PlaneLayout& layout = plane.layout;
        const i64 size = packed_size(layout);
        double* p = p_buffer.get(size);
        double* q = q_buffer.get(size);
        if (size > 0) {
            pack_plane(model + (plane.a_time * call.m_chan + plane.a_chan) * plane_size, call.n_l,
                       call.n_m, layout, call.l, call.m, team, scratch, p, q);
        }
        team.run(n_blocks(plane), [&](int worker, i64 block) {
            compute_block<VisT>(call, samples, plane, scale.data(), p, q, block, routines,
                                scratch[worker]);
        });
    }
    return Path::separable;
}

template <typename ModelT>
Path predict_model(const Call& call, const KeptDecision* kept) {
    return call.vis_type == Element::complex128
               ? predict_typed<ModelT, std::complex<double>>(call, kept)
               : predict_typed<ModelT, std::complex<float>>(call, kept);
}

// The decision of predict_typed, with the engine of each plane with samples:
// all of path S's planes are S's, and path B's are those that predict_exact_w
// computes them with (the decision's engines: choose_engines). With kept, the
// decision of path S or B is moved there (engine O's counting passes with it).
template <typename ModelT>
Route decide_model(const Call& call, std::shared_ptr<const KeptDecision>* kept) {
    Decision decision = decide_call<ModelT>(call, nullptr);
    Route route{decision.path, {}};
    if (decision.path == Path::declined) return route;
    route.engines.assign(static_cast<std::size_t>(call.m_time * call.m_chan), Engine::none);
    for (std::size_t index = 0; index < decision.planes.size(); ++index) {
        const Plane& plane = decision.planes[index];
        Engine engine = Engine::S;
        if (decision.path == Path::exact_w)
            engine = decision.engines[index] == BEngine::O ? Engine::O : Engine::R;
        route.engines[static_cast<std::size_t>(plane.a_time * call.m_chan + plane.a_chan)] = engine;
    }
    if (kept != nullptr) {
        auto made = std::make_shared<KeptDecision>();
        made->path = decision.path;
        made->has_w = decision.has_w;
        made->engine = call.engine;
        made->model_type = call.model_type;
        made->m_time = call.m_time;
        made->m_chan = call.m_chan;
        made->m_pol = call.m_pol;
        made->n_l = call.n_l;
        made->n_m = call.n_m;
        made->n_pol = call.n_pol;
        made->l.assign(call.l, call.l + call.n_l);
        made->m.assign(call.m, call.m + call.n_m);
        made->pol_map.assign(call.pol_map, call.pol_map + call.n_pol);
        made->planes = plane_keys(decision.planes);
        made->engines = std::move(decision.engines);
        made->counts = std::move(decision.counts);
        *kept = std::move(made);
    }
    return route;
}

}  // namespace

Path predict(const Call& call, const KeptDecision* kept) {
    // A call that cannot allocate its buffers (std::bad_alloc) or start a
    // thread (std::system_error) declines: both can happen only before the
    // first write of path S or B, so vis_data is untouched, and the reference
    // then runs and succeeds or fails on its own terms. Nothing else is
    // expected to throw (every size comes from an existing array) but for a
    // kept decision of other arguments (std::invalid_argument, before any
    // write); anything else would be a bug, such as path B's std::logic_error:
    // thrown before any write by engine R's check of its counted pixels, but
    // by engine O's check of its packing before that plane's first write,
    // which can follow an earlier plane's writes. Both propagate (the
    // switch's trace records them) instead of being hidden by a decline.
    try {
        switch (call.model_type) {
            case Element::float32:
                return predict_model<float>(call, kept);
            case Element::float64:
                return predict_model<double>(call, kept);
            case Element::complex64:
                return predict_model<std::complex<float>>(call, kept);
            case Element::complex128:
                return predict_model<std::complex<double>>(call, kept);
        }
    } catch (const std::bad_alloc&) {
        return Path::declined;
    } catch (const std::system_error&) {
        return Path::declined;
    }
    return Path::declined;
}

Route decide(const Call& call, std::shared_ptr<const KeptDecision>* kept) {
    // As predict: a decision that cannot allocate (std::bad_alloc) or start
    // the threads of analyse_plane (std::system_error) declines (and keeps
    // nothing).
    if (kept != nullptr) kept->reset();
    try {
        switch (call.model_type) {
            case Element::float32:
                return decide_model<float>(call, kept);
            case Element::float64:
                return decide_model<double>(call, kept);
            case Element::complex64:
                return decide_model<std::complex<float>>(call, kept);
            case Element::complex128:
                return decide_model<std::complex<double>>(call, kept);
        }
    } catch (const std::bad_alloc&) {
        return Route{};
    } catch (const std::system_error&) {
        return Route{};
    }
    return Route{};
}

const Kernels& kernels() {
    static const Kernels selected = [] {
        const bool avx2 = astroviper::fast::select_isa() == astroviper::fast::Isa::avx2;
#if defined(AV_HAVE_AVX2)
        if (avx2) return avx2_kernels();
#endif
        static_cast<void>(avx2);  // no AVX2 routines in this build
        return generic_kernels();
    }();
    return selected;
}

const Kernels& kernels(astroviper::fast::Isa isa) {
#if defined(AV_HAVE_AVX2)
    if (isa == astroviper::fast::Isa::avx2) {
        static const Kernels avx2 = avx2_kernels();  // made by the first AVX2 call only
        return avx2;
    }
#endif
    static_cast<void>(isa);  // read in a build with the AVX2 routines only
    static const Kernels generic = generic_kernels();
    return generic;
}

// "best" is the instruction set of kernels(): generic too in a process where
// select_isa() chose the baseline routines (select_isa() alone reads that
// choice).
// params: astroviper::fast::parse_isa (fast/common/isa.hpp) at the merge
astroviper::fast::Isa parse_isa(std::string_view isa) {
    if (isa == "best") {
        return std::string_view(kernels().isa) == "avx2" ? astroviper::fast::Isa::avx2
                                                          : astroviper::fast::Isa::generic;
    }
    if (isa == "generic") return astroviper::fast::Isa::generic;
    throw std::invalid_argument("isa='" + std::string(isa) +
                                "': expected 'best' (the best instruction set of the CPU) or "
                                "'generic' (the baseline routines)");
}

Core parse_core(std::string_view core) {
    if (core == "auto") return Core::automatic;
    if (core == "full") return Core::full;
    throw std::invalid_argument("_core='" + std::string(core) +
                                "': expected 'auto' (the core where |w (n - 1)| <= 1/8 in a "
                                "tile) or 'full' (the full function everywhere)");
}

EngineChoice parse_engine(std::string_view engine) {
    if (engine == "auto") return EngineChoice::automatic;
    if (engine == "R") return EngineChoice::R;
    if (engine == "O") return EngineChoice::O;
    throw std::invalid_argument("_engine='" + std::string(engine) +
                                "': expected 'auto' (the engine rule), 'R' (engine R on every "
                                "plane of path B) or 'O' (engine O on every plane of path B)");
}

}  // namespace dft_fast
