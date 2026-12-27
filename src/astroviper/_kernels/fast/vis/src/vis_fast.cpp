// The fast visibility kernel: the antennas of a time, the beams of a channel, the blocks of
// sources and the threads. The visibilities of a block are calculated in vis_kernels.inc.
//
// The equation and the angles are those of the reference (visibility_kernel.cpp), and the
// response of a beam is that of beam_model.cpp.

#include "vis_fast.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>

#include "parallel_for.hpp"
#include "scalar_buffer.hpp"
#include "strict_fp.hpp"

namespace vis_fast {

using astroviper::scalar_load;
using astroviper::scalar_store;
using beam_model::BeamModel;

// A beam model at one channel and elevation. `model` has one row of each, with those of an
// aperture model in the members here.
struct Beam {
    BeamModel model;
    double frequency;
    double radius, axis_ratio;
    std::vector<double>* work;  // scratch of sample_jones()
};

void sample_beam(const Beam& beam, double l, double m, double* jones) {
    beam_model::sample_jones(beam.model, l, m, 0.0, &beam.frequency, 1,
                             reinterpret_cast<std::complex<double>*>(jones), *beam.work);
}

namespace {

constexpr double kSpeedOfLight = 299792458.0;
constexpr double kPi = 3.14159265358979323846;

// The threads share the blocks of sources of a call that has more than this number of sources for
// each of its times and channels, else the times and channels.
constexpr i64 kManySources = 4 * kBlock;

// A thread calculates at most this number of channels of a time together: the directions of the
// sources and what a channel width leaves of their fringes are the same for all.
constexpr i64 kChannels = 8;

struct FreeAligned {
    void operator()(void* memory) const { ::operator delete(memory, std::align_val_t{64}); }
};
template <typename T>
using Aligned = std::unique_ptr<T, FreeAligned>;

// Memory for n numbers or plain structs, aligned to 64 bytes and not initialised.
template <typename T>
Aligned<T> allocate(i64 n) {
    return Aligned<T>(static_cast<T*>(
        ::operator new(static_cast<std::size_t>(n) * sizeof(T), std::align_val_t{64})));
}

// The frame of a direction as the array sees it at a time.
SkyFrame seen_frame(const Call& call, i64 time, double ra, double dec) {
    const SkyFrame frame = astroviper::sky_frame(ra, dec);
    if (call.array_velocity == nullptr) return frame;
    double velocity[3];
    std::memcpy(velocity, call.array_velocity + 3 * time, sizeof velocity);
    return astroviper::seen_by(frame, velocity);
}

double longest(const std::vector<double>& uvw) {
    double squares = 0.0;
    for (std::size_t i = 0; i < uvw.size(); i += 3)
        squares = std::max(squares, uvw[i] * uvw[i] + uvw[i + 1] * uvw[i + 1] + uvw[i + 2] * uvw[i + 2]);
    return std::sqrt(squares);
}

// What the threads of a call share: its arguments in the form that the blocks take.
struct Plan {
    // The polynomials of a beam model as AntennaGroup has them, empty for a model without a table.
    struct Polynomials {
        std::vector<std::int32_t> radial, angular;  // [n_coefficient]
    };

    Plan(const Call& call, astroviper::fast::Isa isa);

    const RadialTable& table = radial_table();
    void (*add_block)(const Block&, double*);
    std::vector<i64> antenna1, antenna2;   // [n_baseline]
    std::vector<FirstSum> first_sum;       // [n_first]
    std::vector<Correlation> correlation;  // [n_polarization]
    AntennaUvw antenna_uvw;  // the mean antennas have no baselines
    std::vector<Polynomials> polynomials;  // [n_beam_model]
    i64 max_coefficient = 0, max_radial_order = 0;
};

Plan::Plan(const Call& call, astroviper::fast::Isa isa)
    : antenna_uvw(call.antenna1, call.antenna2, call.n_baseline, call.n_antenna) {
    Kernels kernels = generic_kernels();
#if defined(AV_HAVE_AVX2)
    if (isa == astroviper::fast::Isa::avx2) kernels = avx2_kernels();
#else
    (void)isa;
#endif
    add_block = call.single ? kernels.add_block_single : kernels.add_block_double;

    for (i64 b = 0; b < call.n_baseline; ++b) {
        antenna1.push_back(scalar_load(call.antenna1, b));
        antenna2.push_back(scalar_load(call.antenna2, b));
    }

    // Element (o, f) = (2 p + q, 2 i + j) of the Mueller matrix takes the flux of the correlation
    // (i, j) to the correlation (p, q), as J1[p, i] conj(J2[q, j]). Equal sums are made once.
    bool selected[16] = {};
    for (i64 i = 0; i < call.n_mueller; ++i) selected[scalar_load(call.mueller_selection, i)] = true;
    for (i64 i = 0; i < call.n_polarization; ++i) {
        const i64 o = scalar_load(call.correlation_index, i);
        Correlation& output = correlation.emplace_back();
        output.q = o % 2;
        for (i64 j = 0; j < 2; ++j) {
            const FirstSum sum{o / 2, j, {selected[4 * o + j], selected[4 * o + 2 + j]}};
            i64 f = 0;
            while (f < std::ssize(first_sum) && first_sum[f] != sum) ++f;
            if (f == std::ssize(first_sum)) first_sum.push_back(sum);
            output.first[j] = f;
        }
    }

    for (const BeamModel& model : call.beam_models) {
        Polynomials& of_model = polynomials.emplace_back();
        if (model.kind != BeamModel::Kind::aperture) continue;
        max_coefficient = std::max(max_coefficient, model.n_coefficient);
        max_radial_order = std::max(max_radial_order, model.max_radial_order);
        if (model.max_radial_order >= RadialTable::kOrders) continue;
        for (i64 i = 0; i < model.n_coefficient; ++i) {
            const i64 n = scalar_load(model.radial_order, i), m = scalar_load(model.azimuthal_frequency, i);
            of_model.radial.push_back(static_cast<std::int32_t>(n));
            of_model.angular.push_back(static_cast<std::int32_t>(m >= 0 ? m : RadialTable::kOrders - m));
        }
    }
}

// The channels begin .. end - 1 of a time.
struct Channels {
    i64 time, begin, end;
    bool operator==(const Channels&) const = default;
};

// The scratch of a thread, with the antennas and the beams of the channels at which it works, at most
// n_channel. After the constructor nothing allocates memory or throws.
class Worker {
public:
    Worker(const Call& call, const Plan& plan, i64 n_channel);

    // The visibilities [n_channel, n_baseline, n_polarization, 2] of the sources begin .. end - 1.
    const std::vector<double>& visibilities(const Channels& channels, i64 begin, i64 end);

private:
    // What decides the Jones matrix of an antenna.
    struct Key {
        i64 beam_model, mean_antenna;
        double ra, dec, parallactic, elevation, receptor, corrected;
        bool operator==(const Key&) const = default;
    };

    void set_time(i64 time);
    void set_group(i64 g, const Key& key, i64 time);
    void set_beam(i64 g, i64 channel, i64 place);
    i64 set_sources(i64 time, i64 begin, i64 end);
    void set_flux(i64 time, i64 channel, i64 begin, i64 end);

    const Call& call_;
    const Plan& plan_;
    const bool are_means_ = call_.channel_width != 0.0 || call_.uvw_rotation != nullptr || call_.n_mean_antenna > 0;
    Channels channels_{-1, 0, 0};
    i64 n_group_ = 0;  // without the mean antennas, which have the groups after these
    std::vector<Key> key_;             // [n_antenna], the first n_group are set, as in the next one
    std::vector<AntennaGroup> group_;
    std::vector<AntennaGroup> group_of_channel_;  // [n_channel, n_antenna], with their beams, as the next
    std::vector<Beam> beam_;
    Aligned<double> coefficient_;      // [n_channel, n_antenna, max_coefficient, 8]
    std::vector<i64> group_of_antenna_, antennas_of_groups_;  // [n_antenna]
    std::vector<double> uvw_;          // [n_baseline, 3]
    std::vector<double> antenna_uvw_;  // [n_antenna, 3], for complex64
    double uvw_difference_ = 0.0;      // m, between these two, from AntennaUvw::solve()
    double longest_ = 0.0;             // m, the longest of both
    double rotation_ = 0.0;            // rad, by which they turn in an integration
    double farthest_ = 0.0;            // the largest offset of a source of the block from the phase centre
    SkyFrame phase_center_;            // for a call with the phase centres
    Aligned<Sources> sources_ = allocate<Sources>(1);
    Aligned<double> first_, second_;   // as in Block, and so are the next ones
    Aligned<float> turns_, channel_factor_;
    Aligned<double> mean_change_, of_all_baselines_, steps_;
    std::vector<double> mean_antenna_weight_;
    std::vector<i64> mean_antenna_map_;
    std::vector<double> work_;         // of sample_jones()
    std::vector<double> visibility_;
};

Worker::Worker(const Call& call, const Plan& plan, i64 n_channel)
    : call_(call),
      plan_(plan),
      key_(call.n_antenna),
      group_(call.n_antenna),
      group_of_channel_(n_channel * call.n_antenna),
      beam_(n_channel * call.n_antenna),
      coefficient_(allocate<double>(n_channel * call.n_antenna * plan.max_coefficient * 8)),
      group_of_antenna_(call.n_antenna),
      antennas_of_groups_(call.n_antenna),
      uvw_(call.n_baseline * 3),
      antenna_uvw_(call.n_antenna * 3),
      first_(allocate<double>(call.n_antenna * std::ssize(plan.first_sum) * 2 * kBlock)),
      second_(allocate<double>(call.n_antenna * 4 * 2 * kBlock)),
      turns_(allocate<float>(are_means_ && call.single ? call.n_antenna * 4 * kBlock : 0)),
      channel_factor_(allocate<float>(are_means_ && call.single ? call.n_baseline * kBlock : 0)),
      mean_change_(allocate<double>(call.n_mean_antenna * 4 * 2 * kBlock)),
      of_all_baselines_(
          allocate<double>(call.n_mean_antenna * call.n_mean_antenna * call.n_polarization * 2 * kBlock)),
      steps_(allocate<double>(call.n_mean_antenna * kMeanPlaces * kStepSize)),
      visibility_(n_channel * call.n_baseline * call.n_polarization * 2) {
    work_.reserve(3 * (plan.max_radial_order + 1));
    for (i64 i = 0; i < call.n_mean_antenna; ++i)
        mean_antenna_weight_.push_back(scalar_load(call.mean_antenna_weight, i));
    for (i64 a = 0; a < call.n_antenna - call.n_mean_antenna; ++a)
        mean_antenna_map_.push_back(call.n_mean_antenna > 0 ? scalar_load(call.mean_antenna_map, a) : 0);
}

void Worker::set_group(i64 g, const Key& key, i64 time) {
    // The response at another frequency is that at the directions times the ratio of the two.
    const double factor = call_.frequency_factor == nullptr ? 1.0 : scalar_load(call_.frequency_factor, time);
    AntennaGroup& group = group_[g];
    key_[g] = key;
    group.n_antenna = 0;
    group.mean_antenna = key.mean_antenna;
    group.pointing = seen_frame(call_, time, key.ra, key.dec);
    group.cos_parallactic = factor * std::cos(key.parallactic);
    group.sin_parallactic = factor * std::sin(key.parallactic);
    group.cos_receptor = std::cos(key.receptor);
    group.sin_receptor = std::sin(key.receptor);
    group.cos_corrected = std::cos(key.corrected);
    group.sin_corrected = std::sin(key.corrected);
}

void Worker::set_time(i64 time) {
    const i64 n_antenna = call_.n_antenna, n_observing = n_antenna - call_.n_mean_antenna;
    const i64 pointing_row = (call_.n_pointing_time == 1 ? 0 : time) * call_.n_pointing_antenna;
    const auto key_of = [&](i64 a) {
        const i64 pointing = 2 * (pointing_row + (call_.n_pointing_antenna == 1 ? 0 : a));
        const i64 row = time * n_antenna + a;
        return Key{scalar_load(call_.beam_model_map, a),
                   a < n_observing ? mean_antenna_map_[a] : 0,
                   scalar_load(call_.pointing_ra_dec, pointing),
                   scalar_load(call_.pointing_ra_dec, pointing + 1),
                   scalar_load(call_.parallactic_angle, row),
                   scalar_load(call_.elevation, row),
                   scalar_load(call_.receptor_position_angle, row),
                   scalar_load(call_.corrected_angle, row)};
    };
    n_group_ = 0;
    for (i64 a = 0; a < n_observing; ++a) {
        const Key key = key_of(a);
        const i64 g = std::find(key_.begin(), key_.begin() + n_group_, key) - key_.begin();
        if (g == n_group_) set_group(n_group_++, key, time);
        group_of_antenna_[a] = g;
        ++group_[g].n_antenna;
    }
    i64* next = antennas_of_groups_.data();
    for (i64 g = 0; g < n_group_; ++g) {
        group_[g].antenna = next;
        for (i64 a = 0; a < n_observing; ++a)
            if (group_of_antenna_[a] == g) *next++ = a;
    }
    for (i64 i = 0; i < call_.n_mean_antenna; ++i) set_group(n_group_ + i, key_of(n_observing + i), time);

    if (call_.phase_center_ra_dec != nullptr) {
        const i64 center = 2 * (call_.n_offset_time == 1 ? 0 : time);
        phase_center_ = seen_frame(call_, time, scalar_load(call_.phase_center_ra_dec, center),
                                   scalar_load(call_.phase_center_ra_dec, center + 1));
    }
    std::memcpy(uvw_.data(), call_.uvw + time * call_.n_baseline * 3, uvw_.size() * sizeof(double));
    if (call_.single) uvw_difference_ = plan_.antenna_uvw.solve(uvw_.data(), antenna_uvw_.data());
    if (!are_means_) return;
    longest_ = std::max(longest(uvw_), call_.single ? longest(antenna_uvw_) : 0.0);
    double rotation[3] = {};
    if (call_.uvw_rotation != nullptr) std::memcpy(rotation, call_.uvw_rotation + 3 * time, sizeof rotation);
    rotation_ = std::sqrt(astroviper::dot(rotation, rotation));
}

// The beam of a group at a channel, the one with the number `place` in this worker, with the values of
// its model at the elevation of the antennas as sample_jones() interpolates them.
void Worker::set_beam(i64 g, i64 channel, i64 place) {
    const Key& key = key_[g];
    const BeamModel& model = call_.beam_models[key.beam_model];
    const Plan::Polynomials& polynomials = plan_.polynomials[key.beam_model];
    const double frequency = scalar_load(call_.frequency, channel);
    AntennaGroup& group = group_of_channel_[place * call_.n_antenna + g];
    Beam& beam = beam_[place * call_.n_antenna + g];
    group = group_[g];
    beam = {model, frequency, 0.0, 0.0, &work_};
    group.beam = &beam;
    group.beam_radius = model.max_rad_1GHz / (frequency / 1e9);
    group.n_coefficient = 0;
    if (model.kind == BeamModel::Kind::polynomial)
        beam.model.poly_coefficients += channel * model.n_poly_coefficient;
    if (model.kind != BeamModel::Kind::aperture) return;

    // The rows of the elevations around that of the antennas, and the weight of the upper one.
    i64 lower = 0;
    while (lower + 1 < model.n_elevation && scalar_load(model.elevation, lower + 1) <= key.elevation) ++lower;
    const i64 upper = std::min(lower + 1, model.n_elevation - 1);
    double weight = 0.0;
    if (upper > lower) {
        const double low = scalar_load(model.elevation, lower);
        const double high = scalar_load(model.elevation, upper);
        weight = std::clamp((key.elevation - low) / (high - low), 0.0, 1.0);
    }
    // Element i of the values of this channel, in values[n_elevation, n_frequency, n_value].
    const auto at_elevation = [&](const double* values, i64 n_value, i64 i) {
        const double low = scalar_load(values, (lower * call_.n_frequency + channel) * n_value + i);
        const double high = scalar_load(values, (upper * call_.n_frequency + channel) * n_value + i);
        return (1.0 - weight) * low + weight * high;
    };
    beam.radius = at_elevation(model.radius, 1, 0);
    beam.axis_ratio = at_elevation(model.axis_ratio, 1, 0);

    // The groups of a model with one elevation share the coefficients of the first of them.
    i64 same = model.n_elevation == 1 ? 0 : g;
    while (key_[same].beam_model != key.beam_model) ++same;
    double* const coefficient =
        coefficient_.get() + (place * call_.n_antenna + same) * plan_.max_coefficient * 8;
    if (same == g) {
        const auto* const values = reinterpret_cast<const double*>(model.aperture_coefficients);
        const i64 n_value = model.n_coefficient * 8;
        for (i64 i = 0; i < n_value; ++i) coefficient[i] = at_elevation(values, n_value, i);
    }
    beam.model.n_elevation = 1;
    beam.model.radius = &beam.radius;
    beam.model.axis_ratio = &beam.axis_ratio;
    beam.model.aperture_coefficients = reinterpret_cast<const std::complex<double>*>(coefficient);

    group.n_coefficient = std::ssize(polynomials.radial);
    group.n_order = model.max_radial_order + 1;
    group.radial = polynomials.radial.data();
    group.angular = polynomials.angular.data();
    group.coefficient = coefficient;
    group.k_l = 2.0 * kPi * frequency / kSpeedOfLight * beam.radius;
    group.k_m = group.k_l * beam.axis_ratio;
}

// Puts the directions of the sources begin .. end - 1, at most kBlock, in sources_ and returns their
// number, raised to a multiple of 8 by the last one.
i64 Worker::set_sources(i64 time, i64 begin, i64 end) {
    Sources& sources = *sources_;
    const i64 n = end - begin, n_filled = (n + 7) / 8 * 8;
    const i64 position_row = (call_.n_source_time == 1 ? 0 : time) * call_.n_source;
    const i64 offset_row = (call_.n_offset_time == 1 ? 0 : time) * call_.n_source;
    double rotation[3] = {}, squares = 0.0;
    if (call_.uvw_rotation != nullptr) std::memcpy(rotation, call_.uvw_rotation + 3 * time, sizeof rotation);
    for (i64 i = 0; i < n_filled; ++i) {
        const i64 s = begin + std::min(i, n - 1);
        const i64 position = 2 * (position_row + s);
        const SkyFrame frame = seen_frame(call_, time, scalar_load(call_.source_ra_dec, position),
                                          scalar_load(call_.source_ra_dec, position + 1));
        double offset[3];
        if (call_.phase_center_ra_dec != nullptr)
            astroviper::direction_offset(phase_center_, frame.toward, offset);
        else
            for (i64 x = 0; x < 3; ++x) offset[x] = scalar_load(call_.direction_offset, 3 * (offset_row + s) + x);
        for (i64 x = 0; x < 3; ++x) {
            sources.toward[x][i] = frame.toward[x];
            sources.east[x][i] = frame.east[x];
            sources.north[x][i] = frame.north[x];
            sources.offset[x][i] = offset[x];
        }
        if (!are_means_) continue;
        // The uvw turn by `rotation`, so (rotation x uvw) . offset = uvw . (offset x rotation).
        for (i64 x = 0; x < 3; ++x)
            sources.offset_moves[x][i] =
                offset[(x + 1) % 3] * rotation[(x + 2) % 3] - offset[(x + 2) % 3] * rotation[(x + 1) % 3];
        squares = std::max(squares, astroviper::dot(offset, offset));
    }
    farthest_ = std::sqrt(squares);
    return n_filled;
}

// Their flux at a channel, zero for those that fill the multiple of 8, and their place in it and in the
// integration without a change of the beams.
void Worker::set_flux(i64 time, i64 channel, i64 begin, i64 end) {
    Sources& sources = *sources_;
    const i64 n = end - begin, n_filled = (n + 7) / 8 * 8;
    const i64 flux_time = call_.n_flux_time == 1 ? 0 : time;
    const i64 flux_channel = call_.n_flux_frequency == 1 ? 0 : channel;
    const auto* const all_flux = reinterpret_cast<const double*>(call_.flux);
    for (i64 i = 0; i < n_filled; ++i) {
        const i64 s = begin + std::min(i, n - 1);
        const i64 flux = 8 * ((s * call_.n_flux_time + flux_time) * call_.n_flux_frequency + flux_channel);
        for (i64 x = 0; x < 8; ++x) sources.flux[x][i] = i < n ? scalar_load(all_flux, flux + x) : 0.0;
        sources.place[0][i] = sources.place[1][i] = 0.0;
    }
}

const std::vector<double>& Worker::visibilities(const Channels& channels, i64 begin, i64 end) {
    const i64 time = channels.time, n_channel = channels.end - channels.begin;
    if (time != channels_.time) set_time(time);
    if (channels != channels_)
        for (i64 c = 0; c < n_channel; ++c)
            for (i64 g = 0; g < n_group_ + call_.n_mean_antenna; ++g) set_beam(g, channels.begin + c, c);
    channels_ = channels;
    Block block;
    block.table = &plan_.table;
    block.sources = sources_.get();
    block.circular_receptors = call_.circular_receptors;
    block.n_group = n_group_;
    block.group_of_antenna = group_of_antenna_.data();
    block.antenna1 = plan_.antenna1.data();
    block.antenna2 = plan_.antenna2.data();
    block.uvw = uvw_.data();
    block.n_baseline = call_.n_baseline;
    block.first_sum = plan_.first_sum.data();
    block.n_first = std::ssize(plan_.first_sum);
    block.correlation = plan_.correlation.data();
    block.n_polarization = call_.n_polarization;
    block.are_means = are_means_;
    block.hanning_smoothing = call_.hanning_smoothing;
    block.channel_scale = call_.channel_width / kSpeedOfLight;
    block.mean_antenna_weight = mean_antenna_weight_.data();
    block.mean_antenna_map = mean_antenna_map_.data();
    block.n_mean_antenna = call_.n_mean_antenna;
    for (i64 x = 0; x < 2; ++x)
        block.pointing_motion[x] =
            call_.pointing_motion == nullptr ? 0.0 : scalar_load(call_.pointing_motion, 2 * time + x);
    block.first = first_.get();
    block.second = second_.get();
    block.turns = turns_.get();
    block.channel_factor = channel_factor_.get();
    block.mean_change = mean_change_.get();
    block.of_all_baselines = of_all_baselines_.get();
    block.steps = steps_.get();
    std::fill(visibility_.begin(), visibility_.end(), 0.0);
    const i64 n_value = call_.n_baseline * call_.n_polarization * 2;
    for (i64 s = begin; s < end; s += kBlock) {
        const i64 s_end = std::min(end, s + kBlock);
        block.n_source = set_sources(time, s, s_end);
        const double largest_path = longest_ * farthest_;
        block.largest_over_channel = std::abs(block.channel_scale) * largest_path;
        block.first_channel = true;
        for (i64 c = 0; c < n_channel; ++c) {
            const i64 channel = channels.begin + c;
            const double frequency = scalar_load(call_.frequency, channel);
            set_flux(time, channel, s, s_end);
            block.scale = frequency / kSpeedOfLight;
            block.relative_width = call_.channel_width / frequency;
            block.group = group_of_channel_.data() + c * call_.n_antenna;
            block.mean_antenna = block.group + n_group_;
            block.largest_over_time = std::abs(block.scale) * rotation_ * largest_path;
            const bool of_antennas =
                call_.single && uvw_difference_ * std::abs(block.scale) <= kUvwTolerance &&
                std::max(block.largest_over_channel, block.largest_over_time) <= kMostTurns;
            block.antenna_uvw = of_antennas ? antenna_uvw_.data() : nullptr;
            plan_.add_block(block, visibility_.data() + c * n_value);
            block.first_channel = block.first_channel && !of_antennas;
        }
    }
    return visibility_;
}

// Adds the visibility[n_channel, n_baseline, n_polarization, 2] of some channels to the output.
template <typename Real>
void add_to_output(const Call& call, const Channels& channels, const std::vector<double>& visibility) {
    Real* const output = static_cast<Real*>(call.visibility);
    const i64 n_value = 2 * call.n_polarization;
    const double* in = visibility.data();
    for (i64 channel = channels.begin; channel < channels.end; ++channel)
        for (i64 b = 0; b < call.n_baseline; ++b, in += n_value) {
            const i64 row = ((channels.time * call.n_baseline + b) * call.n_frequency + channel) * n_value;
            for (i64 i = 0; i < n_value; ++i)
                scalar_store(output, row + i, scalar_load(output, row + i) + in[i]);
        }
}

Aligned<RadialTable> make_radial_table() {
    // In each interval the values at the zeros t of the Chebyshev polynomial T_N give the series in
    // T_0 .. T_(N - 1), and this the powers of t. The large coefficients of the T_j are exact and
    // come last, so that the rounding stays that of the values.
    constexpr i64 N = RadialTable::kPowers, kOrders = RadialTable::kOrders;
    double chebyshev[N][N] = {{1.0}, {0.0, 1.0}};  // the coefficients of T_j
    for (i64 j = 2; j < N; ++j)
        for (i64 power = 0; power < N; ++power)
            chebyshev[j][power] = (power > 0 ? 2.0 * chebyshev[j - 1][power - 1] : 0.0) - chebyshev[j - 2][power];
    double t[N], weight[N][N];  // weight[j][node] = (2 - (j == 0)) / N T_j(t of the node)
    for (i64 node = 0; node < N; ++node) {
        const double angle = kPi * (static_cast<double>(node) + 0.5) / N;
        t[node] = std::cos(angle);
        for (i64 j = 0; j < N; ++j)
            weight[j][node] = (j == 0 ? 1.0 : 2.0) / N * std::cos(static_cast<double>(j) * angle);
    }
    Aligned<RadialTable> table = allocate<RadialTable>(1);
    for (i64 interval = 0; interval < RadialTable::kIntervals; ++interval) {
        double value[kOrders], series[N][kOrders] = {};
        for (i64 node = 0; node < N; ++node) {
            const double k =
                (static_cast<double>(interval) + 0.5 * (1.0 + t[node])) / RadialTable::kIntervalsPerUnit;
            beam_model::bessel_j_over_x(k, kOrders - 1, value);
            for (i64 j = 0; j < N; ++j)
                for (i64 n = 0; n < kOrders; ++n) series[j][n] += weight[j][node] * value[n];
        }
        auto& coefficient = table->coefficient[interval];
        std::memset(coefficient, 0, sizeof coefficient);
        for (i64 j = 0; j < N; ++j)
            for (i64 power = 0; power <= j; ++power)
                for (i64 n = 0; n < kOrders; ++n) coefficient[power][n] += chebyshev[j][power] * series[j][n];
    }
    return table;
}

}  // namespace

void calculate_visibilities(const Call& call, astroviper::fast::Isa isa) {
    if (call.n_time * call.n_baseline * call.n_frequency * call.n_polarization * call.n_source == 0) return;
    const Plan plan(call, isa);
    const auto add = call.single ? add_to_output<float> : add_to_output<double>;
    // The threads share the times and channels, or the blocks of sources of some channels of a time
    // after the other. The blocks are added in their order in both cases, which gives the same bits.
    const i64 n_pair = call.n_time * call.n_frequency, n_block = (call.n_source + kBlock - 1) / kBlock;
    const bool share_sources = call.n_source > kManySources * n_pair;
    const int n_asked = astroviper::thread_count(call.processing_function_threads, share_sources ? n_block : n_pair);
    const i64 n_together =
        std::clamp(share_sources ? call.n_frequency : n_pair / n_asked, i64{1}, std::min(kChannels, call.n_frequency));
    std::vector<Channels> parts;
    for (i64 time = 0; time < call.n_time; ++time)
        for (i64 channel = 0; channel < call.n_frequency; channel += n_together)
            parts.push_back({time, channel, std::min(call.n_frequency, channel + n_together)});
    const i64 n_part = std::ssize(parts);
    const int n_threads = share_sources ? n_asked : static_cast<int>(std::min<i64>(n_asked, n_part));
    std::vector<std::unique_ptr<Worker>> workers;
    for (int i = 0; i < n_threads; ++i) workers.push_back(std::make_unique<Worker>(call, plan, n_together));

    if (!share_sources) {
        std::atomic<i64> next{0};
        astroviper::run_threads(n_threads, [&](int i) noexcept {
            for (i64 part; (part = next.fetch_add(1)) < n_part;)
                add(call, parts[part], workers[i]->visibilities(parts[part], 0, call.n_source));
        });
        return;
    }
    std::vector<double> sum(n_together * call.n_baseline * call.n_polarization * 2);
    for (const Channels& part : parts) {
        std::fill(sum.begin(), sum.end(), 0.0);
        std::atomic<i64> next{0}, n_added{0};
        astroviper::run_threads(n_threads, [&](int i) noexcept {
            for (i64 block; (block = next.fetch_add(1)) < n_block;) {
                const i64 begin = block * kBlock, end = std::min(call.n_source, begin + kBlock);
                const std::vector<double>& visibility = workers[i]->visibilities(part, begin, end);
                // After the blocks before it, which other threads may still calculate.
                for (i64 n; (n = n_added.load()) != block;) n_added.wait(n);
                for (std::size_t k = 0; k < sum.size(); ++k) sum[k] += visibility[k];
                n_added.store(block + 1);
                n_added.notify_all();
            }
        });
        add(call, part, sum);
    }
}

const RadialTable& radial_table() {
    static const Aligned<RadialTable> table = make_radial_table();
    return *table;
}

AntennaUvw::AntennaUvw(const i64* antenna1, const i64* antenna2, i64 n_baseline, i64 n_antenna)
    : n_antenna_(n_antenna) {
    std::vector<char> known(n_antenna, 1);  // an antenna without a baseline has no uvw
    for (i64 b = 0; b < n_baseline; ++b) {
        antenna1_.push_back(scalar_load(antenna1, b));
        antenna2_.push_back(scalar_load(antenna2, b));
        known[antenna1_[b]] = known[antenna2_[b]] = 0;
    }
    for (i64 first = 0; first < n_antenna; ++first) {
        if (known[first]) continue;
        // All antennas that baselines connect with this one, over one or several of them.
        std::vector<char> connected(n_antenna, 0);
        connected[first] = 1;
        for (bool found = true; found;) {
            found = false;
            for (i64 b = 0; b < n_baseline; ++b) {
                const i64 a1 = antenna1_[b], a2 = antenna2_[b];
                if (connected[a1] == connected[a2]) continue;
                steps_.push_back(connected[a1] ? Step{b, a1, a2, -1.0} : Step{b, a2, a1, 1.0});
                connected[a1] = connected[a2] = 1;
                found = true;
            }
        }
        for (i64 a = 0; a < n_antenna; ++a) known[a] |= connected[a];
    }
}

double AntennaUvw::solve(const double* uvw, double* antenna_uvw) const {
    std::fill(antenna_uvw, antenna_uvw + 3 * n_antenna_, 0.0);
    for (const Step& step : steps_)
        for (i64 x = 0; x < 3; ++x)
            antenna_uvw[3 * step.to + x] = antenna_uvw[3 * step.from + x] + step.sign * uvw[3 * step.baseline + x];
    double largest = 0.0;
    for (i64 b = 0; b < std::ssize(antenna1_); ++b)
        for (i64 x = 0; x < 3; ++x) {
            const double of_antennas = antenna_uvw[3 * antenna1_[b] + x] - antenna_uvw[3 * antenna2_[b] + x];
            const double difference = std::abs(of_antennas - uvw[3 * b + x]);
            if (std::isnan(difference)) return difference;
            largest = std::max(largest, difference);
        }
    return largest;
}

}  // namespace vis_fast
