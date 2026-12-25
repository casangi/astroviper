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
    double x[3], y[3];         // towards increasing azimuth and towards increasing elevation,
    double east[3], north[3];  // and the east and the north, turned by the position angle of the receptors
    double corrected[2];       // cosine and sine of corrected_angle
    double uvw[3];             // m
    double weight;             // of the second one of two elevations of the beam model
    i64 elevation[2];          // their positions in the model
    i64 model;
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
    i64 n_frame_time, n_offset_time, n_flux_time, n_flux_channel;
    i64 n_interval, n_order;    // of the table of the radial functions
    double intervals_per_unit;  // of their argument k
    i64 circular;             // the receptors
    i64 selection;            // the elements of the sums F, see fields()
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

// frame[n, 8]: the unit vector to each (ra, dec), and those to the east (without its z, which is 0) and to the north
// there.
__global__ void source_frames(const double2* __restrict__ ra_dec, i64 n, double* __restrict__ frame) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += gridDim.x * (i64)blockDim.x) {
        double sin_ra, cos_ra, sin_dec, cos_dec;
        sincos(ra_dec[i].x, &sin_ra, &cos_ra);
        sincos(ra_dec[i].y, &sin_dec, &cos_dec);
        const double value[8] = {cos_ra * cos_dec,  sin_ra * cos_dec,  sin_dec, -sin_ra, cos_ra,
                                 -sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec};
        for (int j = 0; j < 8; ++j) frame[8 * i + j] = value[j];
    }
}

// offset[n_time, n_source, 3]: (l, m, n - 1) of each source from the phase centre of each time. The frames are those of
// source_frames(): [n_frame_time, n_source, 8] of the sources and [n_center_time, 8] of the phase centres.
__global__ void direction_offsets(const double* __restrict__ sources, i64 n_frame_time,
                                  const double* __restrict__ centers, i64 n_center_time, i64 n_time, i64 n_source,
                                  double* __restrict__ offset) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n_time * n_source; i += gridDim.x * (i64)blockDim.x) {
        const i64 time = i / n_source, s = i % n_source;
        const double* const toward = sources + 8 * ((n_frame_time == 1 ? 0 : time) * n_source + s);
        const double* const center = centers + 8 * (n_center_time == 1 ? 0 : time);
        const double l = fma(center[3], toward[0], center[4] * toward[1]);
        const double m = dot(center + 5, toward), n = dot(center, toward);
        offset[3 * i] = l;
        offset[3 * i + 1] = m;
        // Near the phase centre the difference of n and 1 would be rounded.
        offset[3 * i + 2] = n > 0.0 ? -fma(l, l, m * m) / (1.0 + n) : n - 1.0;
    }
}

// second[pair, source, antenna, 2]: E_0j and E_1j, each with j = 0 and 1 in a float4.
// first[pair, source, antenna, Rows]: Rows sums F_pj, each with j = 0 and 1. Of the sum g launch.selection has the p
// (bit 5 g) and whether it has the elements (i, j) = (0, 0), (0, 1), (1, 0) and (1, 1) (the next four bits).
// A block calculates a part of the sources for an antenna and a pair.
template <int Rows>
__global__ __launch_bounds__(kFieldThreads) void fields(
    const AntennaFrame* __restrict__ antennas, const Model* __restrict__ models, const double* __restrict__ values,
    const float4* __restrict__ radial_table, const double* __restrict__ scale, const double* __restrict__ frames,
    const double* __restrict__ offsets, const float4* __restrict__ fluxes, Launch launch, float4* __restrict__ first,
    float4* __restrict__ second) {
    extern __shared__ float4 coefficients[];  // of an aperture model at the elevation of the antenna
    const i64 a = blockIdx.y, pair = blockIdx.z, time = pair / launch.n_channel, channel = pair % launch.n_channel;
    const AntennaFrame& antenna = antennas[time * launch.n_antenna + a];
    const Model model = models[antenna.model];
    const auto table_at = [&](i64 elevation) {
        return values + model.first + (elevation * launch.n_frequency + launch.first_channel + channel) * model.n_value;
    };
    const double* const low = table_at(antenna.elevation[0]);
    const double* const high = table_at(antenna.elevation[1]);
    const double weight = antenna.weight, cut = low[0];
    const auto at_elevation = [&](int i) {
        return weight == 0.0 ? low[i] : fma(weight, high[i], (1.0 - weight) * low[i]);
    };
    const int n_order = (int)model.n_order;
    const int n_term = (n_order + 1) * (n_order + 1) / 4;  // pairs of n and m
    double k_x = 0.0, k_y = 0.0;
    if (model.kind == kAperture) {
        k_x = at_elevation(2);
        k_y = k_x * at_elevation(3);
        for (int i = threadIdx.x; i < 4 * n_term; i += blockDim.x)
            coefficients[i] = make_float4((float)at_elevation(4 * i + 4), (float)at_elevation(4 * i + 5),
                                          (float)at_elevation(4 * i + 6), (float)at_elevation(4 * i + 7));
        __syncthreads();
    }
    const double per_metre = scale[launch.first_channel + channel];
    const double uvw[3] = {antenna.uvw[0] * per_metre, antenna.uvw[1] * per_metre, antenna.uvw[2] * per_metre};
    const float cos_corrected = (float)antenna.corrected[0], sin_corrected = (float)antenna.corrected[1];

    const i64 begin = blockIdx.x * (i64)kPart, end = min(begin + kPart, launch.n_source);
    for (i64 s = begin + threadIdx.x; s < end; s += blockDim.x) {
        // The Jones matrix of the beam, (J_pp, J_pq) and (J_qp, J_qq). A direction that is NaN is neither behind the
        // antenna nor beyond the beam: its visibilities are NaN.
        const double* const frame = frames + 8 * ((launch.n_frame_time == 1 ? 0 : time) * launch.n_source + s);
        const double x = dot(frame, antenna.x), y = dot(frame, antenna.y), n = dot(frame, antenna.toward);
        const double square = fma(x, x, y * y);
        const bool behind = n <= 0.0;
        float4 jones0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), jones1 = jones0;
        if (!(behind || square >= cut)) {
            if (model.kind == kAperture) {
                const float l = (float)(k_x * x), m = (float)(k_y * y), k = sqrtf(fmaf(l, l, m * m));
                const Radial radial(radial_table, launch, k);
                const float2 turn = k > 0.0f ? make_float2(l / k, m / k) : make_float2(1.0f, 0.0f);  // exp(i phi)
                const float2 turn2 = multiply(turn, turn);
                const float4* c = coefficients + 4 * n_term;
                // The largest terms are those of the lowest orders. They come last, so that they are not rounded often.
                for (int order = n_order - 1; order >= 0; --order) {
                    c -= 4 * (order / 2 + 1);
                    const float r = radial(order);
                    float2 z = order % 2 ? make_float2(r * turn.x, r * turn.y) : make_float2(r, 0.0f);
                    for (int i = 0; i <= order / 2; ++i) {  // z = r exp(i m phi)
                        jones0 = add(jones0, z.x, c[4 * i], z.y, c[4 * i + 2]);
                        jones1 = add(jones1, z.x, c[4 * i + 1], z.y, c[4 * i + 3]);
                        z = multiply(z, turn2);
                    }
                }
            } else {
                jones0.x = jones1.z = symmetric_response(model, low, square, radial_table, launch);
            }
        }

        // The position angle of the receptors at the source: the north turns on the great circle from the pointing. In
        // single precision `half` would have the same error for all sources near the pointing, which would add up.
        const double *const east = frame + 3, *const north = frame + 5;
        const double half = 1.0 / (1.0 + n);
        const float cosine = (float)(half * fma(antenna.east[0], east[0],
                                                fma(antenna.east[1], east[1], dot(antenna.north, north))));
        const float sine = (float)(half * fma(antenna.north[0], east[0],
                                              fma(antenna.north[1], east[1], -dot(antenna.east, north))));
        float4 e0, e1;  // the matrix K = correction J rotation, then E
        if (launch.circular) {
            // The rotation is diag(exp(-i angle), exp(i angle)), the correction the inverse of that at its angle.
            const float2 correction = make_float2(cos_corrected, sin_corrected);
            const float2 difference = multiply(correction, make_float2(cosine, -sine));
            const float2 sum = multiply(correction, make_float2(cosine, sine));
            const float2 pp = multiply(make_float2(jones0.x, jones0.y), difference);
            const float2 pq = multiply(make_float2(jones0.z, jones0.w), sum);
            const float2 qp = multiply(make_float2(jones1.x, jones1.y), conjugate(sum));
            const float2 qq = multiply(make_float2(jones1.z, jones1.w), conjugate(difference));
            e0 = make_float4(pp.x, pp.y, pq.x, pq.y);
            e1 = make_float4(qp.x, qp.y, qq.x, qq.y);
        } else {
            // The rotation is ((cosine, sine), (-sine, cosine)).
            const auto rotated = [&](float4 j) {
                return make_float4(fmaf(j.x, cosine, -j.z * sine), fmaf(j.y, cosine, -j.w * sine),
                                   fmaf(j.x, sine, j.z * cosine), fmaf(j.y, sine, j.w * cosine));
            };
            const float4 k0 = rotated(jones0), k1 = rotated(jones1);
            e0 = combine(cos_corrected, k0, -sin_corrected, k1);
            e1 = combine(sin_corrected, k0, cos_corrected, k1);
        }
        if (behind) e0 = e1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);  // also where an angle is not finite
        const float2 of_source =
            fringe(uvw, offsets + 3 * ((launch.n_offset_time == 1 ? 0 : time) * launch.n_source + s));
        e0 = multiply(e0, of_source);
        e1 = multiply(e1, of_source);

        const i64 at = (pair * launch.n_source + s) * launch.n_antenna + a;
        second[2 * at] = e0;
        second[2 * at + 1] = e1;
        const i64 of_flux = (s * launch.n_flux_time + (launch.n_flux_time == 1 ? 0 : time)) * launch.n_flux_channel +
                            (launch.n_flux_channel == 1 ? 0 : channel);
        const float4 flux0 = fluxes[2 * of_flux], flux1 = fluxes[2 * of_flux + 1];  // S_0j and S_1j
        for (int g = 0; g < Rows; ++g) {
            const int what = (int)(launch.selection >> (5 * g));
            const float4 e = what & 1 ? e1 : e0;
            const float4 of0 = multiply(flux0, make_float2(e.x, e.y)), of1 = multiply(flux1, make_float2(e.z, e.w));
            float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (what & 2) f.x += of0.x, f.y += of0.y;
            if (what & 4) f.z += of0.z, f.w += of0.w;
            if (what & 8) f.x += of1.x, f.y += of1.y;
            if (what & 16) f.z += of1.z, f.w += of1.w;
            first[Rows * at + g] = f;
        }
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

// part_sums[part, pair, baseline, Rows, 2]: the sums over the sources of the part and j of F_pj conj(E_qj), for each F
// of the first antenna and for q = 0 and 1. uvw_of_baselines[time, baseline, 3] (m), if it is given, is what the uvw of
// the antennas do not have. A block calculates a part for a pair and up to blockDim.x baselines.
template <int Rows>
__global__ __launch_bounds__(kSumThreads) void sums(
    const float4* __restrict__ first, const float4* __restrict__ second, const int* __restrict__ antenna1,
    const int* __restrict__ antenna2, const double* __restrict__ uvw_of_baselines, const double* __restrict__ scale,
    const double* __restrict__ offsets, Launch launch, double2* __restrict__ part_sums) {
    const i64 b = blockIdx.x * (i64)blockDim.x + threadIdx.x, pair = blockIdx.y, part = blockIdx.z;
    if (b >= launch.n_baseline) return;
    const i64 time = pair / launch.n_channel, channel = pair % launch.n_channel;
    double uvw[3] = {0.0, 0.0, 0.0};
    if (uvw_of_baselines != nullptr)
        for (int i = 0; i < 3; ++i)
            uvw[i] = uvw_of_baselines[3 * (time * launch.n_baseline + b) + i] * scale[launch.first_channel + channel];
    const bool has_fringe = uvw[0] != 0.0 || uvw[1] != 0.0 || uvw[2] != 0.0;  // also for a NaN
    offsets += 3 * (launch.n_offset_time == 1 ? 0 : time) * launch.n_source;

    const i64 begin = part * kPart, end = min(begin + kPart, launch.n_source);
    first += Rows * ((pair * launch.n_source + begin) * launch.n_antenna + antenna1[b]);
    second += 2 * ((pair * launch.n_source + begin) * launch.n_antenna + antenna2[b]);
    Sum re[2 * Rows], im[2 * Rows];
    for (i64 s = begin; s < end;) {
        float short_re[2 * Rows] = {}, short_im[2 * Rows] = {};
        for (const i64 stop = min(s + kShort, end); s < stop; ++s) {
            const float4 e[2] = {second[0], second[1]};
            const float2 of_source = has_fringe ? fringe(uvw, offsets + 3 * s) : make_float2(1.0f, 0.0f);
#pragma unroll
            for (int g = 0; g < Rows; ++g) {
                float4 f = first[g];
                if (has_fringe) f = multiply(f, of_source);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4 k = e[q];
                    short_re[2 * g + q] += fmaf(f.x, k.x, fmaf(f.y, k.y, fmaf(f.z, k.z, f.w * k.w)));
                    short_im[2 * g + q] += fmaf(f.y, k.x, fmaf(-f.x, k.y, fmaf(f.w, k.z, -f.z * k.w)));
                }
            }
            first += Rows * launch.n_antenna;
            second += 2 * launch.n_antenna;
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
