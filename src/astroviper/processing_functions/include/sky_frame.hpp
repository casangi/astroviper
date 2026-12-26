#pragma once

// Directions on the sky as unit vectors, for an observer at rest and for one that moves, as
// sky_frames() of the Python module coordinate_transforms gives them.

#include <cmath>

namespace astroviper {

// A direction on the sky, and the directions of the east and the north there. x points to right
// ascension 0 and declination 0, z to the pole.
struct SkyFrame {
    double toward[3], east[3], north[3];
};

inline double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline SkyFrame sky_frame(double ra, double dec) {
    const double cos_ra = std::cos(ra), sin_ra = std::sin(ra);
    const double cos_dec = std::cos(dec), sin_dec = std::sin(dec);
    return {{cos_ra * cos_dec, sin_ra * cos_dec, sin_dec},
            {-sin_ra, cos_ra, 0.0},
            {-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec}};
}

// The frame that an observer with this velocity sees (in units of the speed of light, along the
// same axes): the direction is displaced by the aberration of light, and the axes are carried with it
// on the great circle.
inline SkyFrame seen_by(const SkyFrame& frame, const double* velocity) {
    const double inverse_gamma = std::sqrt(1.0 - dot(velocity, velocity));
    const double along = dot(frame.toward, velocity);
    const double of_velocity = 1.0 + along / (1.0 + inverse_gamma);
    SkyFrame seen;
    double both[3];
    for (int x = 0; x < 3; ++x) {
        seen.toward[x] = (inverse_gamma * frame.toward[x] + of_velocity * velocity[x]) / (1.0 + along);
        both[x] = frame.toward[x] + seen.toward[x];
    }
    const double between = 1.0 + dot(frame.toward, seen.toward);
    const double east = dot(frame.east, seen.toward) / between;
    const double north = dot(frame.north, seen.toward) / between;
    for (int x = 0; x < 3; ++x) {
        seen.east[x] = frame.east[x] - east * both[x];
        seen.north[x] = frame.north[x] - north * both[x];
    }
    return seen;
}

// offset[3] = (l, m, n - 1) of the direction with the unit vector `toward` from that of `center`. Near
// the center n - 1 comes from l and m, because the difference of n and 1 would be rounded there.
inline void direction_offset(const SkyFrame& center, const double* toward, double* offset) {
    const double l = dot(center.east, toward), m = dot(center.north, toward), n = dot(center.toward, toward);
    offset[0] = l;
    offset[1] = m;
    offset[2] = n > 0.0 ? -(l * l + m * m) / (1.0 + n) : n - 1.0;
}

}  // namespace astroviper
