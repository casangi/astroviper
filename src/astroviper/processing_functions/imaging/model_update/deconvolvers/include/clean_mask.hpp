#pragma once

// The clean mask as the deconvolver kernels take it (Asp, MTMFS).

#include <cstddef>

#include "scalar_buffer.hpp"

namespace deconvolvers {

// The clean mask of planes [ny][nx]: values of the type of the image, or bytes (any
// but 0 is 1), or neither for "clean everywhere" (all 1).
template <typename T>
struct CleanMask {
    const T* values = nullptr;
    const bool* flags = nullptr;

    bool given() const { return values != nullptr || flags != nullptr; }
    double at(std::size_t k) const {
        if (values != nullptr) return static_cast<double>(astroviper::scalar_load(values, k));
        return flags == nullptr || astroviper::scalar_load(flags, k) ? 1.0 : 0.0;
    }
    // The mask of the plane that begins at pixel `offset`.
    CleanMask plane(std::size_t offset) const {
        return {values != nullptr ? values + offset : nullptr, flags != nullptr ? flags + offset : nullptr};
    }
};

}  // namespace deconvolvers
