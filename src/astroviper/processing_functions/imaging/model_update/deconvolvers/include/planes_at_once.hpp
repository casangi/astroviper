#pragma once

// The argument n_planes_at_once of the clean_cube entries of the deconvolvers.

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace deconvolvers {

// The most planes that a call cleans at the same time: n_planes_at_once, or
// one for each thread where it is not given (None in Python). A number below 1
// throws std::invalid_argument.
inline int planes_at_once(const std::optional<int>& n_planes_at_once, int processing_function_threads) {
    if (!n_planes_at_once) return std::max(1, processing_function_threads);
    if (*n_planes_at_once < 1)
        throw std::invalid_argument("n_planes_at_once must be at least 1 or None, not " +
                                    std::to_string(*n_planes_at_once));
    return *n_planes_at_once;
}

}  // namespace deconvolvers
