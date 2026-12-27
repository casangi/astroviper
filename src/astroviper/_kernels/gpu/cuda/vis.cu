// vis=gpu: the visibilities of point sources with the beam, the pointing and the angles of each antenna, in single
// precision. CuPy raw kernels for astroviper._kernels.gpu.vis, which has the same names for the arrays and structs.
//
// The equation is that of the reference (visibility_kernel.cpp, beam_model.cpp). For a time and a channel (a pair)
//   V_pq(a1, a2) = sum over the sources and j of F_pj(a1) conj(E_qj(a2)),   F_pj = sum over i of E_pi S_ij,
// where S is the flux of a source and E = K exp(2 pi i (u l + v m + w (n - 1))) has the Jones matrix K and the uvw (in
// wavelengths) of an antenna. The sources come in blocks, and each block takes three launches:
//   fields     E and F of each pair, source and antenna;
//   sums       for each baseline the sums over the sources of a part (kPart);
//   add_parts  the parts are added to the visibilities in double precision, in the order of the sources.
// For visibilities that are means over a channel and an integration, changes() comes first: it has what the change of
// the beams does to E and to the visibilities, and the place at which the sources have their phase. sums() has the rest
// of the means.
//
// Precision. Directions, the position angle of the receptors at a source, the radius at which a beam ends and the
// phases in turns, less the nearest integer, are calculated in double precision, all that follows in single precision.
// sums() adds the products of kShort sources in single precision, and these sums in twice that precision: the error of
// many sources is that of their products. The compiler neither contracts nor reorders operations (_runtime.OPTIONS), so
// the fused ones are written out.

typedef long long i64;

constexpr int kPart = 256;         // the sources of a part (_PART of gpu/vis.py)
constexpr int kShort = 8;          // the sources of a sum in single precision
constexpr int kFieldThreads = 64;  // a block of fields() (_FIELD_THREADS)
constexpr int kSumThreads = 512;   // the largest block of sums() (_SUM_THREADS)

// An antenna at a time.
struct AntennaFrame {
    double toward[3];          // unit vectors: to the direction in which the antenna points,
    double x[3], y[3];         // towards increasing azimuth and towards increasing elevation (times the factor of the
                               // frequencies of the beams, frequency_factor),
    double east[3], north[3];  // and the east and the north, turned by the position angle of the receptors
    double motion[2];          // of a mean antenna: its way in an integration along x and y, rad
    double corrected[2];       // cosine and sine of corrected_angle
    double uvw[3];             // m
    double weight;             // of the second one of two elevations of the beam model
    i64 elevation[2];          // their positions in the model
    i64 model;
    i64 mean;                  // the number of the mean antenna that stands for this one
};

// A beam model. Its table has n_value numbers for each elevation and channel, from `first` on. They begin with the
// square of the radius (rad) from which on the response is zero, and the step (rad) to a multiple of which the radius
// is rounded down, or 0. Then follow for
//   kAperture    2 pi / wavelength times the radius of the aperture, the ratio of its axes, and for each radial order
//                n = 0, 1, ... n_order - 1 and each m = n % 2, ... n - 2, n the coefficients of cos(m phi) and those of
//                sin(m phi): the real and imaginary parts of the elements pp, pq, qp, qq;
//   kAnalytic    a, b, c, d of the response a R(c r) + b R(d r) at the radius r, with R(k) = J_1(k) / k;
//   kPolynomial  the square of the frequency (GHz), and the coefficients of the powers of (r frequency)^2.
struct Model {
    i64 kind, first, n_value, n_order;
};
enum : i64 { kAperture, kAnalytic, kPolynomial };

// What the threads of a launch share. The arrays of the sources have the size 1 along an axis where they do not change.
struct Launch {
    i64 n_antenna, n_baseline, n_source, n_channel;
    i64 first_channel, n_frequency;  // the first channel of the launch among those of the beam models
    i64 n_frame_time, n_offset_time, n_offset_channel, n_flux_time, n_flux_channel;
    i64 n_interval, n_order;    // of the table of the radial functions
    double intervals_per_unit;  // of their argument k
    i64 circular;             // the receptors
    i64 selection;            // the elements of the sums F, see fields()
    i64 n_mean;               // the mean antennas, see changes()
    double channel_width;     // divided by the speed of light, 1 / m
    i64 hanning_smoothing;    // whether the mean over a channel is the smoothing of channels of this width

    // The row of offsets[n_offset_time, n_offset_channel, n_source, 3] for a time and a channel.
    __device__ __forceinline__ i64 offset_row(i64 time, i64 channel) const {
        return (n_offset_time == 1 ? 0 : time) * n_offset_channel + (n_offset_channel == 1 ? 0 : channel);
    }
    // That of fluxes[n_source, n_flux_time, n_flux_channel, 2], (S_00, S_01) and (S_10, S_11).
    __device__ __forceinline__ i64 flux_row(i64 source, i64 time, i64 channel) const {
        return (source * n_flux_time + (n_flux_time == 1 ? 0 : time)) * n_flux_channel +
               (n_flux_channel == 1 ? 0 : channel);
    }
};

__device__ __forceinline__ double dot(const double* a, const double* b) {
    return fma(a[2], b[2], fma(a[1], b[1], a[0] * b[0]));
}

__device__ __forceinline__ float2 multiply(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ float2 conjugate(float2 a) {
    return make_float2(a.x, -a.y);
}

// Two complex numbers times one.
__device__ __forceinline__ float4 multiply(float4 a, float2 b) {
    return make_float4(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x),
                       fmaf(a.z, b.x, -a.w * b.y), fmaf(a.z, b.y, a.w * b.x));
}

// a x + b y
__device__ __forceinline__ float4 combine(float a, float4 x, float b, float4 y) {
    return make_float4(fmaf(a, x.x, b * y.x), fmaf(a, x.y, b * y.y), fmaf(a, x.z, b * y.z), fmaf(a, x.w, b * y.w));
}

// sum + a x
__device__ __forceinline__ float4 add(float4 sum, float a, float4 x) {
    return make_float4(fmaf(a, x.x, sum.x), fmaf(a, x.y, sum.y), fmaf(a, x.z, sum.z), fmaf(a, x.w, sum.w));
}

// sum + a x + b y
__device__ __forceinline__ float4 add(float4 sum, float a, float4 x, float b, float4 y) {
    return make_float4(fmaf(a, x.x, fmaf(b, y.x, sum.x)), fmaf(a, x.y, fmaf(b, y.y, sum.y)),
                       fmaf(a, x.z, fmaf(b, y.z, sum.z)), fmaf(a, x.w, fmaf(b, y.w, sum.w)));
}

// exp(2 pi i (u l + v m + w (n - 1))), for uvw in wavelengths and the offset (l, m, n - 1) of a source.
__device__ __forceinline__ float2 fringe(const double* uvw, const double* offset) {
    const double turns = dot(uvw, offset);
    float2 z;
    sincospif(2.0f * (float)(turns - rint(turns)), &z.y, &z.x);
    return z;
}

// R_n(k) = J_(n + 1)(k) / k at an argument k: in each interval of k a polynomial of t, which goes from -1 to 1 there.
// The table has [n_interval, n_order, 8] coefficients of the powers of t.
struct Radial {
    const float4* row;
    float t;

    __device__ __forceinline__ Radial(const float4* table, const Launch& launch, float k) {
        const float position = (float)launch.intervals_per_unit * k;
        const int interval = min((int)position, (int)launch.n_interval - 1);  // 0 for a NaN, and t is NaN
        row = table + 2 * launch.n_order * interval;
        t = 2.0f * (position - (float)interval) - 1.0f;
    }

    __device__ __forceinline__ float operator()(int n) const {
        const float4 low = row[2 * n], high = row[2 * n + 1];
        float r = fmaf(high.w, t, high.z);
        r = fmaf(r, t, high.y);
        r = fmaf(r, t, high.x);
        r = fmaf(r, t, low.w);
        r = fmaf(r, t, low.z);
        r = fmaf(r, t, low.y);
        return fmaf(r, t, low.x);
    }
};

// R_0(k) for any k. Beyond the table two terms of the asymptotic series of J_1 are exact to 4e-10.
__device__ __forceinline__ float first_radial(const float4* table, const Launch& launch, float k) {
    if (!((float)launch.intervals_per_unit * k >= (float)launch.n_interval)) return Radial(table, launch, k)(0);
    constexpr float kPi = 3.14159265f;
    float sine, cosine;
    sincosf(k - 0.75f * kPi, &sine, &cosine);
    return sqrtf(2.0f / (kPi * k)) / k * (cosine - 0.375f / k * sine);
}

// The response of a symmetric beam model (`row` of its table) at the square of a radius.
__device__ __forceinline__ float symmetric_response(const Model& model, const double* row, double square,
                                                    const float4* radial_table, const Launch& launch) {
    const double step = row[1];
    if (step > 0.0) {
        const double radius = trunc(sqrt(square) / step) * step;
        square = radius * radius;
    }
    if (model.kind == kPolynomial) {
        double power = 0.0;
        for (int i = (int)model.n_value - 1; i > 2; --i) power = fma(power, square * row[2], row[i]);
        return power < 0.0 ? 0.0f : sqrtf((float)power);
    }
    const float radius = sqrtf((float)square);
    const auto radial = [&](int i) { return first_radial(radial_table, launch, (float)row[i] * radius); };
    const float response = (float)row[2] * radial(4);
    return row[3] == 0.0 ? response : fmaf((float)row[3], radial(5), response);
}

// frame[n_time, n_source, 9]: the unit vector to each direction ra_dec[n_time | 1, n_source] and those to the east and
// to the north there. With velocity[n_time, 3] (in units of the speed of light) they are those that the array sees, see
// seen_by() of sky_frame.hpp.
__global__ void source_frames(const double2* __restrict__ ra_dec, i64 n_ra_dec_time,
                              const double* __restrict__ velocity, i64 n_time, i64 n_source,
                              double* __restrict__ frame) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n_time * n_source; i += gridDim.x * (i64)blockDim.x) {
        const i64 time = i / n_source, s = i % n_source;
        const double2 direction = ra_dec[(n_ra_dec_time == 1 ? 0 : time) * n_source + s];
        double sin_ra, cos_ra, sin_dec, cos_dec;
        sincos(direction.x, &sin_ra, &cos_ra);
        sincos(direction.y, &sin_dec, &cos_dec);
        double value[9] = {cos_ra * cos_dec, sin_ra * cos_dec,  sin_dec,           -sin_ra, cos_ra,
                           0.0,              -sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec};
        if (velocity != nullptr) {
            const double* const v = velocity + 3 * time;
            const double inverse_gamma = sqrt(1.0 - dot(v, v)), along = dot(value, v);
            const double of_velocity = 1.0 + along / (1.0 + inverse_gamma);
            double seen[3], both[3];
            for (int x = 0; x < 3; ++x) {
                seen[x] = (inverse_gamma * value[x] + of_velocity * v[x]) / (1.0 + along);
                both[x] = value[x] + seen[x];
            }
            const double between = 1.0 + dot(value, seen);
            for (int axis = 3; axis < 9; axis += 3) {
                const double part = dot(value + axis, seen) / between;
                for (int x = 0; x < 3; ++x) value[axis + x] -= part * both[x];
            }
            for (int x = 0; x < 3; ++x) value[x] = seen[x];
        }
        for (int j = 0; j < 9; ++j) frame[9 * i + j] = value[j];
    }
}

// offset[n_time, n_source, 3]: (l, m, n - 1) of each source from the phase centre of each time. The frames are those of
// source_frames(): [n_frame_time, n_source, 9] of the sources and [n_center_time, 9] of the phase centres.
__global__ void direction_offsets(const double* __restrict__ sources, i64 n_frame_time,
                                  const double* __restrict__ centers, i64 n_center_time, i64 n_time, i64 n_source,
                                  double* __restrict__ offset) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n_time * n_source; i += gridDim.x * (i64)blockDim.x) {
        const i64 time = i / n_source, s = i % n_source;
        const double* const toward = sources + 9 * ((n_frame_time == 1 ? 0 : time) * n_source + s);
        const double* const center = centers + 9 * (n_center_time == 1 ? 0 : time);
        const double l = fma(center[3], toward[0], fma(center[4], toward[1], center[5] * toward[2]));
        const double m = dot(center + 6, toward), n = dot(center, toward);
        offset[3 * i] = l;
        offset[3 * i + 1] = m;
        // Near the phase centre the difference of n and 1 would be rounded.
        offset[3 * i + 2] = n > 0.0 ? -fma(l, l, m * m) / (1.0 + n) : n - 1.0;
    }
}

// The beam of an antenna at a channel of the launch.
class Beam {
public:
    // All threads of a block make it together: they put the coefficients of an aperture model, at the elevation of the
    // antenna, into `coefficients` in their shared memory.
    __device__ __forceinline__ Beam(const AntennaFrame& antenna, const Model* models, const double* values, i64 channel,
                                    const float4* radial_table, const Launch& launch, float4* coefficients)
        : model_(models[antenna.model]), radial_table_(radial_table), launch_(launch), coefficients_(coefficients) {
        const auto table_at = [&](i64 elevation) {
            return values + model_.first +
                   (elevation * launch.n_frequency + launch.first_channel + channel) * model_.n_value;
        };
        low_ = table_at(antenna.elevation[0]);
        const double* const low = low_;
        const double* const high = table_at(antenna.elevation[1]);
        const double weight = antenna.weight;
        const auto at_elevation = [&](int i) {
            return weight == 0.0 ? low[i] : fma(weight, high[i], (1.0 - weight) * low[i]);
        };
        if (model_.kind != kAperture) return;
        const int n_term = this->n_term();
        k_x_ = at_elevation(2);
        k_y_ = k_x_ * at_elevation(3);
        for (int i = threadIdx.x; i < 4 * n_term; i += blockDim.x)
            coefficients[i] = make_float4((float)at_elevation(4 * i + 4), (float)at_elevation(4 * i + 5),
                                          (float)at_elevation(4 * i + 6), (float)at_elevation(4 * i + 7));
        __syncthreads();
    }

    // Its Jones matrix (J_pp, J_pq) and (J_qp, J_qq) at the place (x, y) from the pointing. A direction that is NaN is
    // not beyond the beam: its visibilities are NaN.
    __device__ __forceinline__ void operator()(double x, double y, float4& jones0, float4& jones1) const {
        jones0 = jones1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const double square = fma(x, x, y * y);
        if (square >= low_[0]) return;
        if (model_.kind != kAperture) {
            jones0.x = jones1.z = symmetric_response(model_, low_, square, radial_table_, launch_);
            return;
        }
        const float l = (float)(k_x_ * x), m = (float)(k_y_ * y), k = sqrtf(fmaf(l, l, m * m));
        const Radial radial(radial_table_, launch_, k);
        const float2 turn = k > 0.0f ? make_float2(l / k, m / k) : make_float2(1.0f, 0.0f);  // exp(i phi)
        const float2 turn2 = multiply(turn, turn);
        const float4* c = coefficients_ + 4 * n_term();
        // The largest terms are those of the lowest orders. They come last, so that they are not rounded often.
        for (int order = (int)model_.n_order - 1; order >= 0; --order) {
            c -= 4 * (order / 2 + 1);
            const float r = radial(order);
            float2 z = order % 2 ? make_float2(r * turn.x, r * turn.y) : make_float2(r, 0.0f);
            for (int i = 0; i <= order / 2; ++i) {  // z = r exp(i m phi)
                jones0 = add(jones0, z.x, c[4 * i], z.y, c[4 * i + 2]);
                jones1 = add(jones1, z.x, c[4 * i + 1], z.y, c[4 * i + 3]);
                z = multiply(z, turn2);
            }
        }
    }

private:
    __device__ __forceinline__ int n_term() const {  // pairs of n and m
        return ((int)model_.n_order + 1) * ((int)model_.n_order + 1) / 4;
    }

    Model model_;
    const double* low_;
    const float4* radial_table_;
    const Launch& launch_;
    const float4* coefficients_;
    double k_x_ = 0.0, k_y_ = 0.0;
};

// The cosine and the sine of the position angle of the receptors of an antenna at a source, which it sees at the
// direction cosine n: the north turns on the great circle from the pointing.
__device__ __forceinline__ float2 receptor_angle(const AntennaFrame& antenna, const double* frame, double n) {
    // In single precision `half` would have the same error for all sources near the pointing, which would add up.
    const double *const east = frame + 3, *const north = frame + 6;
    const double half = 1.0 / (1.0 + n);
    return make_float2(
        (float)(half * fma(antenna.east[0], east[0],
                           fma(antenna.east[1], east[1], fma(antenna.east[2], east[2], dot(antenna.north, north))))),
        (float)(half * fma(antenna.north[0], east[0],
                           fma(antenna.north[1], east[1], fma(antenna.north[2], east[2], -dot(antenna.east, north))))));
}

// The matrix K = correction J rotation of an antenna, from the rows `jones` of J, the response of its beam: the
// rotation goes from the polarization at the source to the receptors, at the `angle` of receptor_angle(), and the
// correction takes the parallactic angle at the phase centre out of the data.
__device__ __forceinline__ void to_sky(const AntennaFrame& antenna, i64 circular, float2 angle, const float4* jones,
                                       float4* k) {
    const float cosine = angle.x, sine = angle.y;
    const float cos_corrected = (float)antenna.corrected[0], sin_corrected = (float)antenna.corrected[1];
    if (circular) {
        // The rotation is diag(exp(-i angle), exp(i angle)), the correction the inverse of that at its angle.
        const float2 correction = make_float2(cos_corrected, sin_corrected);
        const float2 difference = multiply(correction, make_float2(cosine, -sine));
        const float2 sum = multiply(correction, make_float2(cosine, sine));
        const float2 pp = multiply(make_float2(jones[0].x, jones[0].y), difference);
        const float2 pq = multiply(make_float2(jones[0].z, jones[0].w), sum);
        const float2 qp = multiply(make_float2(jones[1].x, jones[1].y), conjugate(sum));
        const float2 qq = multiply(make_float2(jones[1].z, jones[1].w), conjugate(difference));
        k[0] = make_float4(pp.x, pp.y, pq.x, pq.y);
        k[1] = make_float4(qp.x, qp.y, qq.x, qq.y);
        return;
    }
    // The rotation is ((cosine, sine), (-sine, cosine)).
    const auto rotated = [&](float4 j) {
        return make_float4(fmaf(j.x, cosine, -j.z * sine), fmaf(j.y, cosine, -j.w * sine),
                           fmaf(j.x, sine, j.z * cosine), fmaf(j.y, sine, j.w * cosine));
    };
    const float4 k0 = rotated(jones[0]), k1 = rotated(jones[1]);
    k[0] = combine(cos_corrected, k0, -sin_corrected, k1);
    k[1] = combine(sin_corrected, k0, cos_corrected, k1);
}

// A sum F_pj with j = 0 and 1, from E and the `flux` S of the source (Launch::flux_row). `what` has the p (its first
// bit) and whether the sum has the elements (i, j) = (0, 0), (0, 1), (1, 0) and (1, 1) (the next four bits).
__device__ __forceinline__ float4 as_first(int what, const float4* e, const float4* flux) {
    const float4 k = e[what & 1];
    const float4 of0 = multiply(flux[0], make_float2(k.x, k.y)), of1 = multiply(flux[1], make_float2(k.z, k.w));
    float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (what & 2) f.x += of0.x, f.y += of0.y;
    if (what & 4) f.z += of0.z, f.w += of0.w;
    if (what & 8) f.x += of1.x, f.y += of1.y;
    if (what & 16) f.z += of1.z, f.w += of1.w;
    return f;
}

// The sum over j of F_pj conj(E_qj), from two rows with j = 0 and 1.
__device__ __forceinline__ float2 visibility(float4 f, float4 e) {
    return make_float2(fmaf(f.x, e.x, fmaf(f.y, e.y, fmaf(f.z, e.z, f.w * e.w))),
                       fmaf(f.y, e.x, fmaf(-f.x, e.y, fmaf(f.w, e.z, -f.z * e.w))));
}

// What the change of the beams within a channel and an integration does, from the mean antennas means[time, NMean], as
// ChangeOfBeams of visibility_kernel.cpp has it. For each pair and source:
//   mean_change[NMean, 2]       the rows of the mean Jones matrix of a beam less that at the middle;
//   of_all[NMean, NMean, Rows]  the visibilities that all baselines between the antennas of two mean ones have in
//                               common, for each F of the first antenna (see fields()) those with q = 0 and 1;
//   changed_offsets[3]          the offset at the mean place in the channel and in the integration, in which the uvw
//                               turn by rotation[time, 3].
// A block calculates a part of the sources for a pair.
template <int Rows, int NMean>
__global__ __launch_bounds__(kPart) void changes(
    const AntennaFrame* __restrict__ means, const double* __restrict__ weights, const Model* __restrict__ models,
    const double* __restrict__ values, const float4* __restrict__ radial_table, const double* __restrict__ scale,
    const double* __restrict__ frames, const double* __restrict__ rotation, const double* __restrict__ offsets,
    const float4* __restrict__ fluxes, Launch launch, float4* __restrict__ mean_change, float4* __restrict__ of_all,
    double* __restrict__ changed_offsets) {
    extern __shared__ float4 coefficients[];
    constexpr double kMeanPoint = 0.38729833462074168852;  // sqrt(0.6) / 2
    constexpr float kMeanWeight = 5.0f / 18.0f;
    // Of the two places in the channel and in the integration: how far they are from the middle, in units of the
    // width, and their weights in the mean.
    const bool smoothed = launch.hanning_smoothing != 0;
    const double points[2] = {smoothed ? 1.0 : kMeanPoint, kMeanPoint};
    const float place_weights[2] = {smoothed ? 0.25f : kMeanWeight, kMeanWeight};
    const i64 s = blockIdx.x * (i64)kPart + threadIdx.x, pair = blockIdx.y;
    const i64 time = pair / launch.n_channel, channel = pair % launch.n_channel;
    const bool is_source = s < launch.n_source;  // the other threads help with the coefficients
    const double* const frame = frames + 9 * ((launch.n_frame_time == 1 ? 0 : time) * launch.n_source + s);
    const double relative_width = launch.channel_width / scale[launch.first_channel + channel];
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Of each mean antenna the changes of K from the middle to two places in the channel and to two in the integration,
    // and before them their mean.
    float4 steps[NMean][5][2];
    // Of the channel and of the integration: the power, and the place times it.
    float power[2] = {}, moment[2] = {};
    for (int a = 0; a < NMean; ++a) {
        const AntennaFrame& antenna = means[time * NMean + a];
        __syncthreads();  // until no thread needs the coefficients of the antenna before
        const Beam beam(antenna, models, values, channel, radial_table, launch, coefficients);
        if (!is_source) continue;
        const double x = dot(frame, antenna.x), y = dot(frame, antenna.y), n = dot(frame, antenna.toward);
        for (auto& step : steps[a]) step[0] = step[1] = zero;
        float4 change[2] = {zero, zero};
        if (!(n <= 0.0)) {
            const auto power_of = [](const float4* jones) {
                return visibility(jones[0], jones[0]).x + visibility(jones[1], jones[1]).x;
            };
            const float2 angle = receptor_angle(antenna, frame, n);
            float4 middle[2];
            beam(x, y, middle[0], middle[1]);
            const float of_middle = power_of(middle);
            float its_power[2], its_moment[2] = {};
            for (int effect = 0; effect < 2; ++effect)
                its_power[effect] = (1.0f - 2.0f * place_weights[effect]) * of_middle;
            for (int place = 0; place < 4; ++place) {
                const int effect = place / 2;
                const double point = place % 2 == 0 ? -points[effect] : points[effect];
                const float weight = place_weights[effect];
                // Another frequency changes the beam as a scale of the directions.
                const double wider = effect == 0 ? 1.0 + point * relative_width : 1.0;
                const double moved = effect == 0 ? 0.0 : point;
                const double to_x = wider * x - moved * antenna.motion[0], to_y = wider * y - moved * antenna.motion[1];
                if (to_x == x && to_y == y) continue;  // without this effect
                float4 jones[2];
                beam(to_x, to_y, jones[0], jones[1]);
                const float there = weight * power_of(jones);
                its_power[effect] += there;
                its_moment[effect] += (float)point * there;
                float4* const step = steps[a][place + 1];
                for (int p = 0; p < 2; ++p) {
                    jones[p] = add(jones[p], -1.0f, middle[p]);
                    change[p] = add(change[p], weight, jones[p]);
                }
                to_sky(antenna, launch.circular, angle, jones, step);
                for (int p = 0; p < 2; ++p) steps[a][0][p] = add(steps[a][0][p], weight, step[p]);
            }
            // Without the direction of a mean antenna (NaN) nothing is known about its change.
            const float of_all_places = power_of(steps[a][0]) + of_middle;
            if (of_all_places == of_all_places) {
                for (int effect = 0; effect < 2; ++effect) {
                    power[effect] += (float)weights[a] * its_power[effect];
                    moment[effect] += (float)weights[a] * its_moment[effect];
                }
            } else {
                for (auto& step : steps[a]) step[0] = step[1] = zero;
                change[0] = change[1] = zero;
            }
        }
        for (int p = 0; p < 2; ++p) mean_change[((pair * launch.n_source + s) * NMean + a) * 2 + p] = change[p];
    }
    if (!is_source) return;
    const float4* const flux = fluxes + 2 * launch.flux_row(s, time, channel);
    of_all += (pair * launch.n_source + s) * (NMean * NMean * Rows);
    for (int a1 = 0; a1 < NMean; ++a1)
        for (int g = 0; g < Rows; ++g) {
            float4 first[5];
            for (int i = 0; i < 5; ++i) first[i] = as_first((int)(launch.selection >> (5 * g)), steps[a1][i], flux);
            for (int a2 = 0; a2 < NMean; ++a2) {
                float4 sum = zero;
                for (int i = 0; i < 5; ++i) {
                    const float2 q0 = visibility(first[i], steps[a2][i][0]), q1 = visibility(first[i], steps[a2][i][1]);
                    sum = add(sum, i == 0 ? -1.0f : place_weights[(i - 1) / 2], make_float4(q0.x, q0.y, q1.x, q1.y));
                }
                of_all[(a1 * NMean + a2) * Rows + g] = sum;
            }
        }
    const auto place = [&](int effect) { return power[effect] > 0.0f ? moment[effect] / power[effect] : 0.0f; };
    const double* const offset = offsets + 3 * ((launch.n_offset_time == 1 ? 0 : time) * launch.n_source + s);
    const double* const r = rotation + 3 * time;
    const double wider = 1.0 + place(0) * relative_width, in_time = place(1);
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double moves = rotation == nullptr ? 0.0 : fma(offset[j], r[k], -offset[k] * r[j]);
        changed_offsets[3 * (pair * launch.n_source + s) + i] = fma(wider, offset[i], in_time * moves);
    }
}

// second[pair, source, antenna, 2]: E_0j and E_1j, each with j = 0 and 1 in a float4.
// first[pair, source, antenna, Rows]: Rows sums F_pj, each with j = 0 and 1. The sum g is that of as_first() for the
// bits of launch.selection from 5 g on.
// With mean antennas the beams have their mean_change (see changes()), and phases[pair, source, antenna] are the
// exp(2 pi i ...) of E. A block calculates a part of the sources for an antenna and a pair.
template <int Rows>
__global__ __launch_bounds__(kFieldThreads) void fields(
    const AntennaFrame* __restrict__ antennas, const Model* __restrict__ models, const double* __restrict__ values,
    const float4* __restrict__ radial_table, const double* __restrict__ scale, const double* __restrict__ frames,
    const double* __restrict__ offsets, const float4* __restrict__ fluxes, const float4* __restrict__ mean_change,
    Launch launch, float4* __restrict__ first, float4* __restrict__ second, float2* __restrict__ phases) {
    extern __shared__ float4 coefficients[];
    const i64 a = blockIdx.y, pair = blockIdx.z, time = pair / launch.n_channel, channel = pair % launch.n_channel;
    const AntennaFrame& antenna = antennas[time * launch.n_antenna + a];
    const Beam beam(antenna, models, values, channel, radial_table, launch, coefficients);
    const double per_metre = scale[launch.first_channel + channel];
    const double uvw[3] = {antenna.uvw[0] * per_metre, antenna.uvw[1] * per_metre, antenna.uvw[2] * per_metre};
    offsets += 3 * launch.offset_row(time, channel) * launch.n_source;

    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const i64 begin = blockIdx.x * (i64)kPart, end = min(begin + kPart, launch.n_source);
    for (i64 s = begin + threadIdx.x; s < end; s += blockDim.x) {
        const double* const frame = frames + 9 * ((launch.n_frame_time == 1 ? 0 : time) * launch.n_source + s);
        const double x = dot(frame, antenna.x), y = dot(frame, antenna.y), n = dot(frame, antenna.toward);
        const bool behind = n <= 0.0;
        float4 jones[2] = {zero, zero}, e[2];
        if (!behind) beam(x, y, jones[0], jones[1]);
        if (mean_change != nullptr) {
            const i64 of_mean = (pair * launch.n_source + s) * launch.n_mean + antenna.mean;
            for (int p = 0; p < 2; ++p) jones[p] = add(jones[p], 1.0f, mean_change[2 * of_mean + p]);
        }
        to_sky(antenna, launch.circular, receptor_angle(antenna, frame, n), jones, e);
        if (behind) e[0] = e[1] = zero;  // also where an angle is not finite
        const float2 of_source = fringe(uvw, offsets + 3 * s);
        e[0] = multiply(e[0], of_source);
        e[1] = multiply(e[1], of_source);

        const i64 at = (pair * launch.n_source + s) * launch.n_antenna + a;
        second[2 * at] = e[0];
        second[2 * at + 1] = e[1];
        const float4* const flux = fluxes + 2 * launch.flux_row(s, time, channel);
        for (int g = 0; g < Rows; ++g)
            first[Rows * at + g] = as_first((int)(launch.selection >> (5 * g)), e, flux);
        if (phases != nullptr) phases[at] = of_source;
    }
}

// A sum of floats in twice their precision (Knuth's two-sum). Without `rest` a call would be 2 % faster, and the error
// of some hundred sources that add up twice as large.
struct Sum {
    float value = 0.0f, rest = 0.0f;

    __device__ __forceinline__ void add(float x) {
        const float sum = value + x, added = sum - value;
        rest += (value - (sum - added)) + (x - added);
        value = sum;
    }
    __device__ __forceinline__ double result() const { return (double)value + (double)rest; }
};

// sin(pi x) / (pi x), with an error below 1e-7.
__device__ __forceinline__ float sinc(float x) {
    const float z = x * x;
    if (z < 0.0036f) return fmaf(z, fmaf(z, 0.8117424253f, -1.6449340668f), 1.0f);
    if (!(z <= 0.25f)) return sinpif(x) / (3.14159265f * x);
    float series = fmaf(z, -0.0022474919f, 0.0261020660f);
    series = fmaf(z, series, -0.1907498837f);
    series = fmaf(z, series, 0.8117417097f);
    return fmaf(z, fmaf(z, series, -1.6449340582f), 1.0f);
}

// cos^2(pi x), but 0 from half a turn on, with an error below 2e-7.
__device__ __forceinline__ float smoothing(float x) {
    const float z = x * x;
    float cosine = fmaf(z, -0.0246404700f, 0.2350691575f);
    cosine = fmaf(z, cosine, -1.3352366262f);
    cosine = fmaf(z, cosine, 4.0587110137f);
    cosine = fmaf(z, fmaf(z, cosine, -4.9348021857f), 1.0f);
    return z >= 0.25f ? 0.0f : cosine * cosine;
}

// part_sums[part, pair, baseline, Rows, 2]: the sums over the sources of the part and j of F_pj conj(E_qj), for each F
// of the first antenna and for q = 0 and 1. uvw_of_baselines[time, baseline, 3] (m), if it is given, is what the uvw of
// the antennas do not have. A block calculates a part for a pair and up to blockDim.x baselines.
// With Means each source has a factor for each baseline: what the means over the channel and over the integration, in
// which the uvw turn by rotation[time, 3], leave of its fringe. They need directions[n_direction_time, n_source], the
// offsets of the sources at the middle of both. With mean antennas they also have the visibilities of_all (see
// changes()), which need the phases of the antennas.
template <int Rows, bool Means>
__global__ __launch_bounds__(kSumThreads) void sums(
    const float4* __restrict__ first, const float4* __restrict__ second, const int* __restrict__ antenna1,
    const int* __restrict__ antenna2, const double* __restrict__ uvw_of_baselines, const double* __restrict__ scale,
    const double* __restrict__ offsets, const AntennaFrame* __restrict__ antennas,
    const float4* __restrict__ directions, i64 n_direction_time, const double* __restrict__ rotation,
    const float4* __restrict__ of_all, const float2* __restrict__ phases, Launch launch,
    double2* __restrict__ part_sums) {
    const i64 b = blockIdx.x * (i64)blockDim.x + threadIdx.x, pair = blockIdx.y, part = blockIdx.z;
    if (b >= launch.n_baseline) return;
    const i64 time = pair / launch.n_channel, channel = pair % launch.n_channel;
    double uvw[3] = {0.0, 0.0, 0.0};
    if (uvw_of_baselines != nullptr)
        for (int i = 0; i < 3; ++i)
            uvw[i] = uvw_of_baselines[3 * (time * launch.n_baseline + b) + i] * scale[launch.first_channel + channel];
    const bool has_fringe = uvw[0] != 0.0 || uvw[1] != 0.0 || uvw[2] != 0.0;  // also for a NaN
    offsets += 3 * launch.offset_row(time, channel) * launch.n_source;
    const bool beams_change = Means && of_all != nullptr;
    // The turns of the phases over the channel and over the integration for an offset of 1 along each axis.
    float over_channel[3], over_time[3];
    const auto turns = [](const float* over, float4 direction) {
        return fmaf(over[0], direction.x, fmaf(over[1], direction.y, over[2] * direction.z));
    };
    const bool smoothed = launch.hanning_smoothing != 0;
    const i64 begin = part * kPart, end = min(begin + kPart, launch.n_source);
    if (Means) {
        const AntennaFrame& of_1 = antennas[time * launch.n_antenna + antenna1[b]];
        const AntennaFrame& of_2 = antennas[time * launch.n_antenna + antenna2[b]];
        if (beams_change) {
            const i64 of_first = (pair * launch.n_source + begin) * launch.n_mean + of_1.mean;
            of_all += (of_first * launch.n_mean + of_2.mean) * Rows;
        }
        double all[3];
        for (int i = 0; i < 3; ++i)
            all[i] = of_1.uvw[i] - of_2.uvw[i] +
                     (uvw_of_baselines == nullptr ? 0.0 : uvw_of_baselines[3 * (time * launch.n_baseline + b) + i]);
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3, k = (i + 2) % 3;
            const double* const r = rotation + 3 * time;
            const double change = rotation == nullptr ? 0.0 : fma(r[j], all[k], -r[k] * all[j]);
            over_channel[i] = (float)(launch.channel_width * all[i]);
            over_time[i] = (float)(scale[launch.first_channel + channel] * change);
        }
        directions += (n_direction_time == 1 ? 0 : time) * launch.n_source;
    }

    first += Rows * ((pair * launch.n_source + begin) * launch.n_antenna + antenna1[b]);
    second += 2 * ((pair * launch.n_source + begin) * launch.n_antenna + antenna2[b]);
    if (beams_change) phases += (pair * launch.n_source + begin) * launch.n_antenna;
    Sum re[2 * Rows], im[2 * Rows];
    for (i64 s = begin; s < end;) {
        float short_re[2 * Rows] = {}, short_im[2 * Rows] = {};
        for (const i64 stop = min(s + kShort, end); s < stop; ++s) {
            const float4 e[2] = {second[0], second[1]};
            const float2 of_source = has_fringe ? fringe(uvw, offsets + 3 * s) : make_float2(1.0f, 0.0f);
            float weaker = 1.0f;
            if (Means) {
                const float4 direction = directions[s];
                const float of_channel = turns(over_channel, direction);
                weaker = smoothed ? smoothing(of_channel) : sinc(of_channel);
                weaker *= sinc(turns(over_time, direction));
            }
            float2 of_baseline = make_float2(weaker, 0.0f);  // the fringe with this factor, for of_all
            if (beams_change) {
                of_baseline = multiply(multiply(of_baseline, phases[antenna1[b]]), conjugate(phases[antenna2[b]]));
                if (has_fringe) of_baseline = multiply(of_baseline, of_source);
            }
#pragma unroll
            for (int g = 0; g < Rows; ++g) {
                float4 f = first[g];
                if (has_fringe) f = multiply(f, of_source);
                if (Means) f = make_float4(weaker * f.x, weaker * f.y, weaker * f.z, weaker * f.w);
                float2 of_q[2] = {visibility(f, e[0]), visibility(f, e[1])};
                if (beams_change) {
                    const float4 more = multiply(of_all[g], of_baseline);
                    of_q[0] = make_float2(of_q[0].x + more.x, of_q[0].y + more.y);
                    of_q[1] = make_float2(of_q[1].x + more.z, of_q[1].y + more.w);
                }
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    short_re[2 * g + q] += of_q[q].x;
                    short_im[2 * g + q] += of_q[q].y;
                }
            }
            first += Rows * launch.n_antenna;
            second += 2 * launch.n_antenna;
            if (beams_change) {
                phases += launch.n_antenna;
                of_all += launch.n_mean * launch.n_mean * Rows;
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * Rows; ++i) {
            re[i].add(short_re[i]);
            im[i].add(short_im[i]);
        }
    }
    double2* const out = part_sums + ((part * gridDim.y + pair) * launch.n_baseline + b) * (2 * Rows);
    for (int i = 0; i < 2 * Rows; ++i) out[i] = make_double2(re[i].result(), im[i].result());
}

// total[n] += part_sums[n_part, n], one part after the other.
__global__ void add_parts(const double* __restrict__ part_sums, i64 n_part, i64 n, double* __restrict__ total) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += gridDim.x * (i64)blockDim.x) {
        double sum = total[i];
        for (i64 part = 0; part < n_part; ++part) sum += part_sums[part * n + i];
        total[i] = sum;
    }
}
