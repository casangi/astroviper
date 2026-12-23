#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace beam_model {

/**
 * One antenna beam model at the channels of the data: an element of the list
 * that the Python function pack_beam_models() returns.
 *
 * All pointers refer to Python-owned, C-contiguous, read-only buffers, which
 * need not be aligned.
 */
struct BeamModel {
    enum class Kind { analytic, polynomial, aperture };
    enum class Function { none, casa_airy, airy };

    Kind kind = Kind::analytic;
    double max_rad_1GHz = 0.0;

    // analytic
    Function function = Function::none;
    double dish_diameter = 0.0;
    double blockage_diameter = 0.0;

    // polynomial: poly_coefficients[n_frequency, n_poly_coefficient] of the
    // power beam. The radius is quantised to a CASA lookup of poly_n_sample
    // radii out to max_rad_1GHz, or exact if poly_n_sample is 0.
    const double* poly_coefficients = nullptr;
    std::int64_t n_poly_coefficient = 0;
    std::int64_t poly_n_sample = 0;

    // aperture: Zernike polynomials on a disc
    const std::int64_t* radial_order = nullptr;                 // [n_coefficient], 0..max_radial_order
    const std::int64_t* azimuthal_frequency = nullptr;          // [n_coefficient], |m| <= n
    const std::complex<double>* aperture_coefficients = nullptr;  // [n_elevation, n_frequency, n_coefficient, 4]
    const double* radius = nullptr;                             // [n_elevation, n_frequency], m, along azimuth
    const double* axis_ratio = nullptr;                         // [n_elevation, n_frequency]
    const double* elevation = nullptr;                          // [n_elevation], rad, increasing
    std::int64_t n_coefficient = 0;
    std::int64_t n_elevation = 0;
    std::int64_t max_radial_order = 0;
};

/**
 * Jones matrix [J_pp, J_pq, J_qp, J_qq] of a beam model in the basis of the
 * receptors, at every channel: jones[n_frequency, 4].
 *
 * l and m are the direction cosines from the direction in which the antenna
 * points, towards increasing azimuth and increasing elevation. The result is
 * zero at and beyond max_rad_1GHz / (frequency / 1 GHz). `work` is scratch
 * space of the calling thread.
 */
void sample_jones(const BeamModel& model, double l, double m, double elevation, const double* frequency,
                  std::int64_t n_frequency, std::complex<double>* jones, std::vector<double>& work);

/** Bessel function of the first kind of order one (the Cephes algorithm, which SciPy uses). */
double bessel_j1(double x);

/**
 * J_{n + 1}(x) / x for n = 0 .. n_max, x >= 0. The error is a few units of
 * rounding of the largest J_n(x) / x for x < 100, where the beams are, and grows
 * with x: about 1e-13 of it at x = 1000.
 */
void bessel_j_over_x(double x, std::int64_t n_max, double* values);

}  // namespace beam_model
