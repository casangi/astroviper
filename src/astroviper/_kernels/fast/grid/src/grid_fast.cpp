// The fast gridder's driver (grid_fast.hpp): blocks of records, phase A,
// the normalization chain and phase B, the degrid driver, and the choice of
// the instruction set. A generic unit: it includes the reference's
// kernel_lookup.hpp (read only) for the kernel values, which are then the
// reference's own.
//
// The arithmetic below mirrors the reference line by line; the comments cite
// gridders/anti_alias_grid_cpp/src/anti_alias_grid.cpp (grid.cpp),
// src/anti_alias_degrid.cpp (degrid.cpp) and include/kernel_lookup.hpp.

#include "grid_fast.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

#include "isa.hpp"
#include "kernel_lookup.hpp"
#include "strict_fp.hpp"

namespace grid_fast {

namespace {

constexpr double kLightSpeed = 299792458.0;  // grid.cpp:64

// Element `index` of an array of T at `base`, read by memcpy (any alignment).
template <typename T>
T load(const unsigned char* base, i64 index) {
    T value;
    std::memcpy(&value, base + index * static_cast<i64>(sizeof(T)), sizeof(T));
    return value;
}

i64 now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

i64 min64(i64 a, i64 b) {
    return a < b ? a : b;
}

// The scratch of a gridder call, one allocation: the per-channel uv scales and
// the records of one block of R samples, as structures of arrays (record j is
// sample block_start + j). uc[j] = -1 marks a record that adds nothing (its
// stencil is off the grid, or no polarization is live).
struct Records {
    std::unique_ptr<unsigned char[]> memory;
    i64 bytes = 0;
    double* uv_scale_u = nullptr;  // n_chan
    double* uv_scale_v = nullptr;  // n_chan
    double* ku = nullptr;          // R x support: kernel values along u
    double* kv = nullptr;          // R x support: kernel values along v
    double* wr = nullptr;          // R x n_pol: vis.real * weight (uv: the weight)
    double* wi = nullptr;          // R x n_pol: vis.imag * weight (uv: the weight)
    double* term = nullptr;        // R x n_pol: weight, then weight * norm
    i64* tc = nullptr;             // R: the plane index without the polarization
    std::int32_t* uc = nullptr;    // R: the stencil centre along u, or -1
    std::int32_t* vc = nullptr;    // R: the stencil centre along v
    std::uint8_t* live = nullptr;  // R x n_pol: the reference's liveness
};

// Allocates the scratch (std::nothrow): false if it cannot.
bool allocate(Records& r, i64 R, int support, i64 n_pol, i64 n_chan) {
    r.bytes = 16 * n_chan + R * record_bytes(support, n_pol);
    r.memory.reset(new (std::nothrow) unsigned char[static_cast<std::size_t>(r.bytes)]);
    if (!r.memory) return false;
    unsigned char* at = r.memory.get();
    auto take = [&at](i64 bytes) {
        unsigned char* here = at;
        at += bytes;
        return here;
    };
    // the 8-byte fields first, then the 4-byte and the 1-byte ones
    r.uv_scale_u = reinterpret_cast<double*>(take(8 * n_chan));
    r.uv_scale_v = reinterpret_cast<double*>(take(8 * n_chan));
    r.ku = reinterpret_cast<double*>(take(8 * R * support));
    r.kv = reinterpret_cast<double*>(take(8 * R * support));
    r.wr = reinterpret_cast<double*>(take(8 * R * n_pol));
    r.wi = reinterpret_cast<double*>(take(8 * R * n_pol));
    r.term = reinterpret_cast<double*>(take(8 * R * n_pol));
    r.tc = reinterpret_cast<i64*>(take(8 * R));
    r.uc = reinterpret_cast<std::int32_t*>(take(4 * R));
    r.vc = reinterpret_cast<std::int32_t*>(take(4 * R));
    r.live = reinterpret_cast<std::uint8_t*>(take(R * n_pol));
    return true;
}

// What a gridder call adds: the visibilities times the weights (anti_alias_grid,
// complex128 or complex64 visibilities) or the weights (uv sampling).
enum class Source { vis128, vis64, weight };

// One anti_alias_grid or anti_alias_grid_uv_sampling call; kSingle: a
// complex64 grid.
template <bool kSingle, Source kSource>
class Gridder {
public:
    Gridder(const GridCall& call, const Kernels& kernels, Records& records)
        : c_(call), k_(kernels), r_(records) {}

    // Phase A of the block [b0, b0 + nb): the records, in key order.
    void phase_a(i64 b0, i64 nb) {
        const int S = c_.support;
        const int support_center = S / 2;  // grid.cpp:75-77
        const int m_u = static_cast<int>(c_.m_u), m_v = static_cast<int>(c_.m_v);
        const int uv_center_u = m_u / 2, uv_center_v = m_v / 2;
        const i64 n_pol = c_.n_pol;
        // the live records waiting for their stencil sums, at most 16
        i64 lanes[16];
        int waiting = 0;
        i64 tb = b0 / c_.n_chan;  // flat (time, baseline)
        i64 ch = b0 % c_.n_chan;
        for (i64 j = 0; j < nb; ++j) {
            r_.uc[j] = -1;
            const i64 s = b0 + j;
            const i64 i_tb = tb, i_chan = ch;
            if (++ch == c_.n_chan) {
                ch = 0;
                ++tb;
            }
            // grid.cpp:122-146: the position, its centre and the bounds tests in double
            const double u = load<double>(c_.uvw, i_tb * 3 + 0) * r_.uv_scale_u[i_chan];
            const double v = load<double>(c_.uvw, i_tb * 3 + 1) * r_.uv_scale_v[i_chan];
            if (std::isnan(u) || std::isnan(v)) continue;
            const double u_pos = u + uv_center_u;
            const double v_pos = v + uv_center_v;
            const double u_center = std::floor(u_pos + 0.5);
            const double v_center = std::floor(v_pos + 0.5);
            if (u_center + support_center >= m_u) continue;
            if (v_center + support_center >= m_v) continue;
            if (u_center - support_center < 0) continue;
            if (v_center - support_center < 0) continue;
            // each polarization's terms and liveness
            int live = 0;
            for (i64 p = 0; p < n_pol; ++p) {
                const i64 at = s * n_pol + p;
                const double weight = load<double>(c_.weight, at);
                double wr = weight, wi = weight;
                bool is_live;
                if constexpr (kSource == Source::weight) {
                    // grid.cpp:341-343: the weight, unless NaN or zero
                    is_live = !(std::isnan(weight) || weight == 0.0);
                } else {
                    // grid.cpp:158-165: vis * weight componentwise, unless a part is NaN or
                    // both are zero. A complex64 visibility (U3) is widened exactly, as
                    // NumPy's complex64 -> complex128 cast of the reference's copy.
                    if constexpr (kSource == Source::vis64) {
                        wr = static_cast<double>(load<float>(c_.vis, 2 * at)) * weight;
                        wi = static_cast<double>(load<float>(c_.vis, 2 * at + 1)) * weight;
                    } else {
                        wr = load<double>(c_.vis, 2 * at) * weight;
                        wi = load<double>(c_.vis, 2 * at + 1) * weight;
                    }
                    is_live = !(std::isnan(wr) || std::isnan(wi)) && !(wr == 0.0 && wi == 0.0);
                }
                r_.wr[j * n_pol + p] = wr;
                r_.wi[j * n_pol + p] = wi;
                r_.term[j * n_pol + p] = weight;
                r_.live[j * n_pol + p] = is_live ? 1 : 0;
                live += is_live ? 1 : 0;
            }
            if (live == 0) continue;
            // grid.cpp:148-154: the reference's kernel values
            const int u_center_indx = static_cast<int>(u_center);
            const int v_center_indx = static_cast<int>(v_center);
            anti_alias::stencil_kernel_values(c_.cgk_1D, S, c_.oversampling, c_.interpolation,
                                              u_center_indx - u_pos, r_.ku + j * S);
            anti_alias::stencil_kernel_values(c_.cgk_1D, S, c_.oversampling, c_.interpolation,
                                              v_center_indx - v_pos, r_.kv + j * S);
            r_.uc[j] = u_center_indx;
            r_.vc[j] = v_center_indx;
            const i64 a_time = load<i64>(c_.time_map, i_tb / c_.n_baseline);
            r_.tc[j] = (a_time * c_.m_chan + load<i64>(c_.frequency_map, i_chan)) * c_.m_pol;
            lanes[waiting++] = j;
            if (waiting == 16) {
                terms(lanes, waiting);
                waiting = 0;
            }
        }
        if (waiting > 0) terms(lanes, waiting);
    }

    // The block's normalization chain: grid.cpp:196, in key order.
    void normalization(i64 nb) const {
        const i64 n_pol = c_.n_pol;
        for (i64 j = 0; j < nb; ++j) {
            if (r_.uc[j] < 0) continue;
            for (i64 p = 0; p < n_pol; ++p) {
                if (!r_.live[j * n_pol + p]) continue;
                double* x = c_.normalization + r_.tc[j] + load<i64>(c_.pol_map, p);
                *x = *x + r_.term[j * n_pol + p];
            }
        }
    }

    // Phase B on the u rows [lo, hi) of every plane: grid.cpp:176-194 (uv
    // sampling: 354-378), the records in order, each live polarization in
    // order, the rows in order.
    void band(i64 nb, int lo, int hi) const {
        const int S = c_.support, support_center = S / 2;
        constexpr i64 cell = kSingle ? 8 : 16;
        void (*const kernel)(const RowVisit&) =
            kSource == Source::weight ? (kSingle ? k_.rows_uv_c64 : k_.rows_uv_c128)
                                      : (kSingle ? k_.rows_c64 : k_.rows_c128);
        unsigned char* const grid = static_cast<unsigned char*>(c_.grid);
        const i64 plane = c_.m_u * c_.m_v;
        RowVisit visit;
        visit.plane_bytes = plane * cell;
        visit.row_bytes = c_.m_v * cell;
        visit.pol_map = c_.pol_map;
        visit.n_pol = static_cast<int>(c_.n_pol);
        visit.support = S;
        for (i64 j = 0; j < nb; ++j) {
            const int uc = r_.uc[j];
            if (uc < 0) continue;
            const int r0 = uc - support_center;
            const int a = r0 > lo ? r0 : lo;
            const int b = r0 + S < hi ? r0 + S : hi;
            if (a >= b) continue;
            visit.first = grid + (r_.tc[j] * plane + static_cast<i64>(a) * c_.m_v +
                                  (r_.vc[j] - support_center)) *
                                     cell;
            visit.live = r_.live + j * c_.n_pol;
            visit.wr = r_.wr + j * c_.n_pol;
            visit.wi = r_.wi + j * c_.n_pol;
            visit.ku = r_.ku + j * S + (a - r0);
            visit.rows = b - a;
            visit.kv = r_.kv + j * S;
            kernel(visit);
        }
    }

private:
    // The normalization terms of the waiting live records: weight * norm
    // (grid.cpp:196, 380), norm their stencil sum (grid.cpp:176-193). Lanes past
    // `count` repeat the first record; their sums are not used.
    void terms(const i64* lanes, int count) {
        const int S = c_.support;
        const double* ku[16];
        const double* kv[16];
        for (int q = 0; q < 16; ++q) {
            const i64 j = lanes[q < count ? q : 0];
            ku[q] = r_.ku + j * S;
            kv[q] = r_.kv + j * S;
        }
        double sums[16];
        k_.stencil_sums16(ku, kv, S, sums);
        for (int q = 0; q < count; ++q) {
            double* term = r_.term + lanes[q] * c_.n_pol;
            for (i64 p = 0; p < c_.n_pol; ++p) term[p] = term[p] * sums[q];
        }
    }

    const GridCall& c_;
    const Kernels& k_;
    Records& r_;
};

// grid.cpp:69-73 (degrid.cpp:35-39): the per-channel uv scales.
void uv_scales(const unsigned char* frequency_coord, i64 n_chan, double delta_l, double delta_m,
               i64 m_u64, i64 m_v64, double* scale_u, double* scale_v) {
    const int m_u = static_cast<int>(m_u64), m_v = static_cast<int>(m_v64);
    for (i64 i = 0; i < n_chan; ++i) {
        const double f = load<double>(frequency_coord, i);
        scale_u[i] = -(f * delta_l * m_u) / kLightSpeed;
        scale_v[i] = -(f * delta_m * m_v) / kLightSpeed;
    }
}

template <bool kSingle, Source kSource>
void run_grid(const GridCall& c, const Kernels& kernels, Records& records, i64 R, Stats& stats) {
    const int m_u = static_cast<int>(c.m_u);
    uv_scales(c.frequency_coord, c.n_chan, c.delta_l, c.delta_m, c.m_u, c.m_v,
              records.uv_scale_u, records.uv_scale_v);
    Gridder<kSingle, kSource> gridder(c, kernels, records);
    const i64 n = c.n_time * c.n_baseline * c.n_chan;
    for (i64 b0 = 0; b0 < n; b0 += R) {
        const i64 nb = min64(R, n - b0);
        const i64 t0 = now_ns();
        gridder.phase_a(b0, nb);
        const i64 t1 = now_ns();
        gridder.normalization(nb);
        const i64 t2 = now_ns();
        gridder.band(nb, 0, m_u);  // one band at one thread
        const i64 t3 = now_ns();
        stats.phase_a_ns += t1 - t0;
        stats.norm_ns += t2 - t1;
        stats.phase_b_ns += t3 - t2;
        stats.blocks += 1;
    }
}

// A gridder call of either entry: its scratch, then the driver for its grid
// and source element types.
Path run_gridder(const GridCall& call, Source source, const Tuning& tuning, Stats* stats) noexcept {
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    st.threads = 1;
    const i64 n = call.n_time * call.n_baseline * call.n_chan;
    if (n <= 0 || call.n_pol <= 0) return Path::fast;  // grid.cpp:201-203: nothing to add
    const i64 R = tuning.block > 0 ? min64(n, tuning.block)
                                   : block_length(n, call.support, call.n_pol);
    Records records;
    if (!allocate(records, R, call.support, call.n_pol, call.n_chan)) return Path::declined;
    st.block = R;
    st.bands = 1;
    st.scratch_bytes = records.bytes;
    const Kernels& k = kernels();
    const bool single = call.grid_type == Element::complex64;
    switch (source) {
        case Source::vis128:
            single ? run_grid<true, Source::vis128>(call, k, records, R, st)
                   : run_grid<false, Source::vis128>(call, k, records, R, st);
            break;
        case Source::vis64:
            single ? run_grid<true, Source::vis64>(call, k, records, R, st)
                   : run_grid<false, Source::vis64>(call, k, records, R, st);
            break;
        case Source::weight:
            single ? run_grid<true, Source::weight>(call, k, records, R, st)
                   : run_grid<false, Source::weight>(call, k, records, R, st);
            break;
    }
    return Path::fast;
}

// The scratch of a degrid call, one allocation: the per-channel uv scales and
// one worker's group slots (DegridGroup), as structures of arrays.
struct Slots {
    std::unique_ptr<unsigned char[]> memory;
    i64 bytes = 0;
    double* uv_scale_u = nullptr;  // n_chan
    double* uv_scale_v = nullptr;  // n_chan
    double* ku = nullptr;          // kDegridGroup x support
    double* kv = nullptr;          // kDegridGroup x support
    i64* first = nullptr;          // kDegridGroup: the stencil's first cell in plane pol_map = 0
    i64* sample = nullptr;         // kDegridGroup: the flat sample index
    std::uint8_t* live = nullptr;  // kDegridGroup x n_pol: the reference's liveness
};

// Allocates the scratch of degrid_scratch_bytes (std::nothrow): false if it
// cannot.
bool allocate(Slots& s, int support, i64 n_pol, i64 n_chan) {
    s.bytes = degrid_scratch_bytes(support, n_pol, n_chan, 1);
    s.memory.reset(new (std::nothrow) unsigned char[static_cast<std::size_t>(s.bytes)]);
    if (!s.memory) return false;
    unsigned char* at = s.memory.get();
    auto take = [&at](i64 bytes) {
        unsigned char* here = at;
        at += bytes;
        return here;
    };
    constexpr i64 G = kDegridGroup;
    s.uv_scale_u = reinterpret_cast<double*>(take(8 * n_chan));
    s.uv_scale_v = reinterpret_cast<double*>(take(8 * n_chan));
    s.ku = reinterpret_cast<double*>(take(8 * G * support));
    s.kv = reinterpret_cast<double*>(take(8 * G * support));
    s.first = reinterpret_cast<i64*>(take(8 * G));
    s.sample = reinterpret_cast<i64*>(take(8 * G));
    s.live = reinterpret_cast<std::uint8_t*>(take(G * n_pol));
    return true;
}

// One degrid call (degrid.cpp:64-160); kVisSingle: complex64 visibilities.
// The chunks of kDegridChunk samples are claimed from one counter (one worker
// here); in each chunk the samples are taken in key order: the centre test,
// each polarization's liveness from its current visibility, and for a sample
// with a live polarization its kernel values and cells in the next group
// slot. A full group, and the chunk's last one, runs the ISA routine.
template <bool kVisSingle>
void run_degrid(const DegridCall& c, void (*kernel)(const DegridGroup&), Slots& slots,
                Stats& stats) {
    uv_scales(c.frequency_coord, c.n_chan, c.delta_l, c.delta_m, c.m_u, c.m_v, slots.uv_scale_u,
              slots.uv_scale_v);
    const int S = c.support;
    const int support_center = S / 2;  // degrid.cpp:41-43
    const int m_u = static_cast<int>(c.m_u), m_v = static_cast<int>(c.m_v);
    const int uv_center_u = m_u / 2, uv_center_v = m_v / 2;
    const i64 n_pol = c.n_pol;
    const i64 plane = c.m_u * c.m_v;
    const i64 n = c.n_time * c.n_baseline * c.n_chan;
    const i64 chunks = (n + kDegridChunk - 1) / kDegridChunk;
    stats.block = kDegridChunk;
    stats.blocks = chunks;
    DegridGroup group;
    group.grid = static_cast<const unsigned char*>(c.grid);
    group.plane_cells = plane;
    group.row_cells = c.m_v;
    group.pol_map = c.pol_map;
    group.vis = static_cast<unsigned char*>(c.vis);
    group.n_pol = static_cast<int>(n_pol);
    group.support = S;
    group.ku = slots.ku;
    group.kv = slots.kv;
    group.first = slots.first;
    group.sample = slots.sample;
    group.live = slots.live;
    const auto* vis = static_cast<const unsigned char*>(c.vis);
    std::atomic<i64> next{0};
    const i64 t0 = now_ns();
    for (;;) {
        const i64 chunk = next.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= chunks) break;
        const i64 s0 = chunk * kDegridChunk, s1 = min64(n, s0 + kDegridChunk);
        int count = 0;
        for (i64 s = s0; s < s1; ++s) {
            const i64 i_tb = s / c.n_chan, i_chan = s % c.n_chan;
            // degrid.cpp:78-102: the position, its centre and the bounds tests in double
            const double u = load<double>(c.uvw, i_tb * 3 + 0) * slots.uv_scale_u[i_chan];
            const double v = load<double>(c.uvw, i_tb * 3 + 1) * slots.uv_scale_v[i_chan];
            if (std::isnan(u) || std::isnan(v)) continue;
            const double u_pos = u + uv_center_u;
            const double v_pos = v + uv_center_v;
            const double u_center = std::floor(u_pos + 0.5);
            const double v_center = std::floor(v_pos + 0.5);
            if (u_center + support_center >= m_u) continue;
            if (v_center + support_center >= m_v) continue;
            if (u_center - support_center < 0) continue;
            if (v_center - support_center < 0) continue;
            // degrid.cpp:117-122: a polarization is live unless its current
            // visibility, widened to double, has a NaN part
            int live = 0;
            for (i64 p = 0; p < n_pol; ++p) {
                const i64 at = 2 * (s * n_pol + p);
                double re, im;
                if constexpr (kVisSingle) {
                    re = static_cast<double>(load<float>(vis, at));
                    im = static_cast<double>(load<float>(vis, at + 1));
                } else {
                    re = load<double>(vis, at);
                    im = load<double>(vis, at + 1);
                }
                const bool is_live = !(std::isnan(re) || std::isnan(im));
                slots.live[count * n_pol + p] = is_live ? 1 : 0;
                live += is_live ? 1 : 0;
            }
            if (live == 0) continue;
            // degrid.cpp:104-110: the reference's kernel values
            const int u_center_indx = static_cast<int>(u_center);
            const int v_center_indx = static_cast<int>(v_center);
            anti_alias::stencil_kernel_values(c.cgk_1D, S, c.oversampling, c.interpolation,
                                              u_center_indx - u_pos, slots.ku + count * S);
            anti_alias::stencil_kernel_values(c.cgk_1D, S, c.oversampling, c.interpolation,
                                              v_center_indx - v_pos, slots.kv + count * S);
            const i64 a_time = load<i64>(c.time_map, i_tb / c.n_baseline);
            const i64 tc = (a_time * c.m_chan + load<i64>(c.frequency_map, i_chan)) * c.m_pol;
            slots.first[count] = tc * plane +
                                 static_cast<i64>(u_center_indx - support_center) * c.m_v +
                                 (v_center_indx - support_center);
            slots.sample[count] = s;
            if (++count == kDegridGroup) {
                group.count = count;
                kernel(group);
                count = 0;
            }
        }
        if (count > 0) {
            group.count = count;
            kernel(group);
        }
    }
    stats.phase_b_ns += now_ns() - t0;
}

}  // namespace

i64 record_bytes(int support, i64 n_pol) {
    return 16 + 16 * static_cast<i64>(support) + 25 * n_pol;
}

i64 block_length(i64 n, int support, i64 n_pol) {
    const i64 fit = (i64{1} << 20) / record_bytes(support, n_pol);
    const i64 clamped = fit < 256 ? 256 : (fit > 65536 ? 65536 : fit);
    return min64(n, clamped);
}

Path grid_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    const Source source =
        call.vis_type == Element::complex64 ? Source::vis64 : Source::vis128;
    return run_gridder(call, source, tuning, stats);
}

Path uv_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    return run_gridder(call, Source::weight, tuning, stats);
}

i64 degrid_scratch_bytes(int support, i64 n_pol, i64 n_chan, int workers) {
    return 16 * n_chan +
           static_cast<i64>(workers) * kDegridGroup * (16 * static_cast<i64>(support) + n_pol + 64);
}

Path degrid_call(const DegridCall& call, const Tuning&, Stats* stats) noexcept {
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    st.threads = 1;
    const i64 n = call.n_time * call.n_baseline * call.n_chan;
    if (n <= 0 || call.n_pol <= 0) return Path::fast;  // degrid.cpp:164-166: nothing to write
    Slots slots;
    if (!allocate(slots, call.support, call.n_pol, call.n_chan)) return Path::declined;
    st.scratch_bytes = slots.bytes;
    const Kernels& k = kernels();
    const bool grid_single = call.grid_type == Element::complex64;
    if (call.vis_type == Element::complex64) {
        run_degrid<true>(call, grid_single ? k.degrid_c64_c64 : k.degrid_c128_c64, slots, st);
    } else {
        run_degrid<false>(call, grid_single ? k.degrid_c64_c128 : k.degrid_c128_c128, slots, st);
    }
    return Path::fast;
}

const Kernels& kernels() {
    static const Kernels selected = [] {
        const bool avx2 = astroviper::fast::select_isa() == astroviper::fast::Isa::avx2;
#if defined(GRID_FAST_AVX2)
        if (avx2) return avx2_kernels();
#endif
        static_cast<void>(avx2);  // read in a build with the AVX2 routines only
        // The baseline routines: a CPU without AVX2, the generic override, or
        // a build without the AVX2 routines.
        return generic_kernels();
    }();
    return selected;
}

}  // namespace grid_fast
