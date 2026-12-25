#pragma once

// The copy of a plane's residual and model from before its first write, from which the
// plane can be run again: lane U1 of the fast module, and asp=gpu's planes on a slot.

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <new>

#include "thread_pool.hpp"
#include "work_buffer.hpp"

namespace aspclean_fast {

template <typename T>
class Snapshot {
public:
    Snapshot(T* residual, T* model, std::size_t n) : residual_(residual), model_(model), n_(n) {}
    Snapshot(const Snapshot&) = delete;
    Snapshot& operator=(const Snapshot&) = delete;

    bool taken() const { return taken_; }
    // Takes the copy (2 n values), with `threads` threads; false when there is no memory for it.
    bool take(int threads) {
        try {
            copy_.resize(2 * n_);
        } catch (const std::bad_alloc&) {
            return false;
        }
        constexpr std::size_t kChunk = std::size_t(1) << 20;
        const std::size_t chunks = (n_ + kChunk - 1) / kChunk;
        astroviper::pool::parallel_for(astroviper::pool::threads_for(threads, double(2 * n_), 8 * 32768.0), chunks,
                                       [&](std::size_t b, std::size_t e) {
                                           for (std::size_t c = b; c < e; ++c) {
                                               const std::size_t k = c * kChunk, m = std::min(kChunk, n_ - k);
                                               std::memcpy(copy_.data() + k, residual_ + k, m * sizeof(T));
                                               std::memcpy(copy_.data() + n_ + k, model_ + k, m * sizeof(T));
                                           }
                                       });
        taken_ = true;
        return true;
    }
    // The residual and the model as they were when the copy was taken; it goes back to the system.
    void restore() {
        if (!taken_) return;
        std::memcpy(residual_, copy_.data(), n_ * sizeof(T));
        std::memcpy(model_, copy_.data() + n_, n_ * sizeof(T));
        copy_.release();
        taken_ = false;
    }

private:
    T* residual_;
    T* model_;
    std::size_t n_;
    bool taken_ = false;
    astroviper::Buf<T> copy_;
};

}  // namespace aspclean_fast
