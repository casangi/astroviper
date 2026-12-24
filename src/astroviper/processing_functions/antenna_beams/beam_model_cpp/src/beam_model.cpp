#include "../include/beam_model.hpp"
#include "scalar_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace beam_model {

using astroviper::scalar_load;

namespace {

constexpr double kSpeedOfLight = 299792458.0;
constexpr double kPi = 3.14159265358979323846;
constexpr double kCasaAiryTwiddle = (180.0 * 7.016 * kSpeedOfLight) / ((kPi * kPi) * 1e9 * 1.566 * 24.5);
constexpr int kCasaAiryNSample = 10000;

// --- Cephes j1 (the algorithm of scipy.special.j1) --------------------------
const double RP[4] = {-8.99971225705559398224E8, 4.52228297998194034323E11,
                      -7.27494245221818276015E13, 3.68295732863852883286E15};
const double RQ[8] = {6.20836478118054335476E2,  2.56987256757748830383E5,
                      8.35146791431949253037E7,  2.21511595479792499675E10,
                      4.74914122079991414898E12, 7.84369607876235854894E14,
                      8.95222336184627338078E16, 5.32278620332680085395E18};
const double PP[7] = {7.62125616208173112003E-4, 7.31397056940917570436E-2,
                      1.12719608129684925192E0,  5.11207951146807644818E0,
                      8.42404590141772420927E0,  5.21451598682361504063E0,
                      1.00000000000000000254E0};
const double PQ[7] = {5.71323128072548699714E-4, 6.88455908754495404082E-2,
                      1.10514232634061696926E0,  5.07386386128601488557E0,
                      8.39985554327604159757E0,  5.20982848682361821619E0,
                      9.99999999999999997461E-1};
const double QP[8] = {5.10862594750176621635E-2, 4.98213872951233449420E0,
                      7.58238284132545283818E1,  3.66779609360150777800E2,
                      7.10856304998926107277E2,  5.97489612400613639965E2,
                      2.11688757100572135698E2,  2.52070205858023719784E1};
const double QQ[7] = {7.42373277035675149943E1, 1.05644886038262816351E3,
                      4.98641058337653607651E3, 9.56231892404756170795E3,
                      7.99704160447350683650E3, 2.82619278517639096600E3,
                      3.36093607810698293419E2};
constexpr double Z1 = 1.46819706421238932572E1;
constexpr double Z2 = 4.92184563216946036703E1;
constexpr double THPIO4 = 2.35619449019234492885;
constexpr double SQ2OPI = 7.9788456080286535587989E-1;

inline double polevl(double x, const double* c, int n) {
    double a = c[0];
    for (int i = 1; i <= n; ++i) a = a * x + c[i];
    return a;
}
inline double p1evl(double x, const double* c, int n) {
    double a = x + c[0];
    for (int i = 1; i < n; ++i) a = a * x + c[i];
    return a;
}

// --- symmetric beams --------------------------------------------------------
inline double airy_pattern(double r, double dish, double blockage) {
    if (r == 0.0) return 1.0;
    if (blockage == 0.0) return 2.0 * bessel_j1(r) / r;
    const double e = blockage / dish;
    return (2.0 * bessel_j1(r) / r - 2.0 * e * bessel_j1(r * e) / r) / (1.0 - e * e);
}

inline double casa_airy_pattern(double r, double dish, double blockage) {
    if (r == 0.0) return 1.0;
    if (blockage == 0.0) return 2.0 * bessel_j1(r) / r;
    const double area_ratio = (dish / blockage) * (dish / blockage);
    const double length_ratio = dish / blockage;
    return (area_ratio * 2.0 * bessel_j1(r) / r -
            2.0 * bessel_j1(r * length_ratio) / (r * length_ratio)) /
           (area_ratio - 1.0);
}

inline double analytic_response(const BeamModel& model, double rho, double frequency) {
    if (model.function == BeamModel::Function::none) return 1.0;
    const double k = 2.0 * kPi * frequency / kSpeedOfLight;
    const double aperture = model.dish_diameter / 2.0;
    if (model.function == BeamModel::Function::casa_airy) {
        const double r_max = model.max_rad_1GHz / (frequency / 1e9);
        const double r_inc = r_max / (kCasaAiryNSample - 1);
        const double r = (std::trunc(rho / r_inc) * r_inc) * aperture * k * kCasaAiryTwiddle;
        return casa_airy_pattern(r, model.dish_diameter, model.blockage_diameter);
    }
    return airy_pattern(rho * k * aperture, model.dish_diameter, model.blockage_diameter);
}

inline double polynomial_response(const BeamModel& model, double rho, double frequency, std::int64_t i_chan) {
    const double* coefficients = model.poly_coefficients + i_chan * model.n_poly_coefficient;
    if (model.poly_n_sample > 0) {
        const double r_inc = (model.max_rad_1GHz / (frequency / 1e9)) / (model.poly_n_sample - 1);
        rho = std::trunc(rho / r_inc) * r_inc;
    }
    const double r = rho * (frequency / 1e9);
    double power = 0.0;
    for (std::int64_t i = 0; i < model.n_poly_coefficient; ++i)
        power += scalar_load(coefficients, i) * std::pow(r, 2.0 * i);
    return power < 0.0 ? 0.0 : std::sqrt(power);
}

// --- aperture models --------------------------------------------------------
// Rows of the elevations around a value, and the weight of the upper one: a
// value outside the range takes the row at the end.
struct Rows {
    std::int64_t lower;
    std::int64_t upper;
    double weight;
};

inline Rows elevation_rows(const BeamModel& model, double elevation) {
    std::int64_t lower = 0;
    while (lower + 1 < model.n_elevation && scalar_load(model.elevation, lower + 1) <= elevation) ++lower;
    const std::int64_t upper = std::min(lower + 1, model.n_elevation - 1);
    if (upper == lower) return {lower, lower, 0.0};
    const double low = scalar_load(model.elevation, lower);
    const double weight = (elevation - low) / (scalar_load(model.elevation, upper) - low);
    return {lower, upper, std::clamp(weight, 0.0, 1.0)};
}

// The sum over the polynomials of their coefficients times J_{n + 1}(k) / k and
// cos(m phi) or sin(|m| phi), with k and phi the length and the angle of (k_x, k_y).
inline void aperture_response(const BeamModel& model, const Rows& rows, double k_x, double k_y,
                              std::int64_t i_chan, std::int64_t n_frequency, std::complex<double>* jones,
                              std::vector<double>& work) {
    const std::int64_t n_order = model.max_radial_order + 1;
    work.resize(static_cast<std::size_t>(3 * n_order));
    double* radial = work.data();
    double* cosine = radial + n_order;
    double* sine = cosine + n_order;
    const double k = std::sqrt(k_x * k_x + k_y * k_y);
    bessel_j_over_x(k, model.max_radial_order, radial);
    const double cos_phi = k > 0.0 ? k_x / k : 1.0;
    const double sin_phi = k > 0.0 ? k_y / k : 0.0;
    cosine[0] = 1.0;
    sine[0] = 0.0;
    for (std::int64_t i = 1; i < n_order; ++i) {
        cosine[i] = cosine[i - 1] * cos_phi - sine[i - 1] * sin_phi;
        sine[i] = sine[i - 1] * cos_phi + cosine[i - 1] * sin_phi;
    }

    const auto coefficients = [&](std::int64_t row) {
        return reinterpret_cast<const double*>(model.aperture_coefficients +
                                               (row * n_frequency + i_chan) * model.n_coefficient * 4);
    };
    const double* lower = coefficients(rows.lower);
    const double* upper = coefficients(rows.upper);
    double sum[8] = {};  // real and imaginary parts of the four elements
    for (std::int64_t i = 0; i < model.n_coefficient; ++i) {
        const std::int64_t m = scalar_load(model.azimuthal_frequency, i);
        const double pattern = radial[scalar_load(model.radial_order, i)] * (m >= 0 ? cosine[m] : sine[-m]);
        if (rows.weight == 0.0) {
            for (int j = 0; j < 8; ++j) sum[j] += pattern * scalar_load(lower, 8 * i + j);
        } else {
            for (int j = 0; j < 8; ++j)
                sum[j] += pattern * ((1.0 - rows.weight) * scalar_load(lower, 8 * i + j) +
                                     rows.weight * scalar_load(upper, 8 * i + j));
        }
    }
    for (int j = 0; j < 4; ++j) jones[j] = {sum[2 * j], sum[2 * j + 1]};
}

}  // namespace

double bessel_j1(double x) {
    if (x < 0.0) return -bessel_j1(-x);
    if (x <= 5.0) {
        const double z = x * x;
        double w = polevl(z, RP, 3) / p1evl(z, RQ, 8);
        w = w * x * (z - Z1) * (z - Z2);
        return w;
    }
    const double w = 5.0 / x;
    const double z = w * w;
    double p = polevl(z, PP, 6) / polevl(z, PQ, 6);
    const double q = polevl(z, QP, 7) / p1evl(z, QQ, 7);
    const double xn = x - THPIO4;
    p = p * std::cos(xn) - w * q * std::sin(xn);
    return p * SQ2OPI / std::sqrt(x);
}

// Miller's algorithm: J_{i - 1} = (2 i / x) J_i - J_{i + 1} from an order at
// which J is negligible down to order 0, then J_0 + 2 (J_2 + J_4 + ...) = 1
// gives the scale. The recurrence is stable in this direction for every x.
void bessel_j_over_x(double x, std::int64_t n_max, double* values) {
    if (!std::isfinite(x)) {
        std::fill(values, values + n_max + 1, std::numeric_limits<double>::quiet_NaN());
        return;
    }
    std::fill(values, values + n_max + 1, 0.0);
    if (x <= 1e-100) {  // the limit, also before 2 / x overflows
        values[0] = 0.5;
        return;
    }
    constexpr double kLarge = 1e150;
    const double top = std::max(static_cast<double>(n_max + 1), x);
    const double two_over_x = 2.0 / x;
    double above = 0.0, value = 1.0, even = 0.0;
    for (std::int64_t order = static_cast<std::int64_t>(top + 9.0 * std::cbrt(top) + 10.0); order > 0; --order) {
        if (order <= n_max + 1) values[order - 1] = value;
        if (order % 2 == 0) even += value;
        const double below = static_cast<double>(order) * two_over_x * value - above;
        above = value;
        value = below;
        if (std::abs(value) > kLarge) {
            above /= kLarge;
            value /= kLarge;
            even /= kLarge;
            for (std::int64_t i = 0; i <= n_max; ++i) values[i] /= kLarge;
        }
    }
    const double scale = 1.0 / ((value + 2.0 * even) * x);
    for (std::int64_t i = 0; i <= n_max; ++i) values[i] *= scale;
}

void sample_jones(const BeamModel& model, double l, double m, double elevation, const double* frequency,
                  std::int64_t n_frequency, std::complex<double>* jones, std::vector<double>& work) {
    const double rho = std::sqrt(l * l + m * m);
    Rows rows{0, 0, 0.0};
    if (model.kind == BeamModel::Kind::aperture) rows = elevation_rows(model, elevation);
    for (std::int64_t c = 0; c < n_frequency; ++c) {
        const double f = scalar_load(frequency, c);
        std::complex<double>* out = jones + 4 * c;
        std::fill(out, out + 4, 0.0);
        if (rho >= model.max_rad_1GHz / (f / 1e9)) continue;
        if (model.kind == BeamModel::Kind::aperture) {
            const auto at_elevation = [&](const double* values) {
                return (1.0 - rows.weight) * scalar_load(values, rows.lower * n_frequency + c) +
                       rows.weight * scalar_load(values, rows.upper * n_frequency + c);
            };
            const double k_l = 2.0 * kPi * f / kSpeedOfLight * at_elevation(model.radius);
            aperture_response(model, rows, k_l * l, k_l * at_elevation(model.axis_ratio) * m, c, n_frequency, out,
                              work);
        } else {
            const double response = model.kind == BeamModel::Kind::analytic
                                        ? analytic_response(model, rho, f)
                                        : polynomial_response(model, rho, f, c);
            out[0] = response;
            out[3] = response;
        }
    }
}

}  // namespace beam_model
