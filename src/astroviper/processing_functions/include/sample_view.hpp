#pragma once

#include <array>
#include <complex>
#include <cstddef>

#include "scalar_buffer.hpp"

namespace astroviper {
// Read-only view of an array of visibility samples, of shape (time, baseline,
// channel, polarization), in the storage of the caller: of single or double
// precision, with any strides (one channel of a chunk is a strided view) and
// any alignment. Every sample is read in double precision, so a kernel needs
// no converted or contiguous copy of its input.
template <typename Single, typename Double> class SampleView {
    const unsigned char* data_ = nullptr;
    std::array<std::ptrdiff_t, 4> strides_{};  // in bytes
    bool single_ = false;

public:
    SampleView() = default;  // no samples, for a kernel that does not read them

    SampleView(const void* data, const std::array<std::ptrdiff_t, 4>& strides, bool single)
        : data_(static_cast<const unsigned char*>(data)), strides_(strides), single_(single) {}

    Double operator()(std::ptrdiff_t time, std::ptrdiff_t baseline, std::ptrdiff_t channel,
                      std::ptrdiff_t polarization) const {
        const unsigned char* sample = data_ + time * strides_[0] + baseline * strides_[1] +
                                      channel * strides_[2] + polarization * strides_[3];
        if (single_) return static_cast<Double>(scalar_load(reinterpret_cast<const Single*>(sample), 0));
        return scalar_load(reinterpret_cast<const Double*>(sample), 0);
    }

    // Asks for the first sample of a later (time, baseline). In a view of one
    // channel of a large chunk every row is on another cache line.
    void prefetch(std::ptrdiff_t time, std::ptrdiff_t baseline) const {
        __builtin_prefetch(data_ + time * strides_[0] + baseline * strides_[1]);
    }

    // The view of one (time, baseline), of shape (1, 1, channel, polarization).
    SampleView row(std::ptrdiff_t time, std::ptrdiff_t baseline) const {
        return {data_ + time * strides_[0] + baseline * strides_[1], strides_, single_};
    }
};

using RealSamples = SampleView<float, double>;
using ComplexSamples = SampleView<std::complex<float>, std::complex<double>>;
}  // namespace astroviper
