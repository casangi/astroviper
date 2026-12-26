#pragma once

// The copy of a plane's residual and model from before its first write, from which the
// plane can be run again: lane U1 of the fast module, and asp=gpu's planes on a slot.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <new>

#include "thread_pool.hpp"
#include "work_buffer.hpp"

namespace aspclean_fast {

template <typename T>
class Snapshot {
public:
    // `live` and `peak` (null: nothing is counted) count the bytes of the copies of all planes that share them:
    // those that are there now, and the most at a time.
    Snapshot(T* residual, T* model, std::size_t n, std::atomic<std::size_t>* live = nullptr,
             std::atomic<std::size_t>* peak = nullptr)
        : residual_(residual), model_(model), n_(n), live_(live), peak_(peak) {}
    ~Snapshot() { release(); }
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
        if (live_ != nullptr) {
            const std::size_t live = live_->fetch_add(bytes(), std::memory_order_relaxed) + bytes();
            std::size_t most = peak_->load(std::memory_order_relaxed);
            while (most < live && !peak_->compare_exchange_weak(most, live, std::memory_order_relaxed)) {
                // another plane has changed the peak: `most` is its value now
            }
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
        release();
    }

private:
    std::size_t bytes() const { return copy_.size() * sizeof(T); }
    void release() noexcept {
        if (live_ != nullptr) live_->fetch_sub(bytes(), std::memory_order_relaxed);
        copy_.release();
        taken_ = false;
    }

    T* residual_;
    T* model_;
    std::size_t n_;
    std::atomic<std::size_t>* live_;
    std::atomic<std::size_t>* peak_;
    bool taken_ = false;
    astroviper::Buf<T> copy_;
};

}  // namespace aspclean_fast
