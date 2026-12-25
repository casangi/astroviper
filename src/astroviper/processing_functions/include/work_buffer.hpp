#pragma once

// The work arrays of the C++ kernels: uninitialised, and returned to the system as
// soon as they are freed.

#include <sys/mman.h>  // POSIX: the kernels build on Linux and macOS

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#if defined(__GLIBC__)
#include <malloc.h>  // malloc_trim
#endif

namespace astroviper {

// A block of 4 MB or more is mapped from the system and unmapped when it is freed:
// glibc's malloc serves such a block from the arena of the thread that asks once its
// mmap threshold has risen (up to 32 MB), and keeps it after it is freed. A smaller one
// comes from malloc, 64-byte aligned, and stays in its arenas. Under AddressSanitizer
// every block comes from malloc, which its redzones cover.
#if defined(__SANITIZE_ADDRESS__)
#define ASTROVIPER_WORK_BUFFER_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)  // Clang's test (older releases define no __SANITIZE_ADDRESS__)
#define ASTROVIPER_WORK_BUFFER_ASAN 1
#endif
#endif
#ifdef ASTROVIPER_WORK_BUFFER_ASAN
constexpr std::size_t kMappedBytes = SIZE_MAX;
#undef ASTROVIPER_WORK_BUFFER_ASAN
#else
constexpr std::size_t kMappedBytes = std::size_t(4) << 20;
#endif

inline void* alloc_bytes(std::size_t bytes) {
    if (bytes >= kMappedBytes) {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return p;
    }
    void* p = std::aligned_alloc(64, (std::max<std::size_t>(bytes, 1) + 63) / 64 * 64);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}

// Frees what alloc_bytes(bytes) returned (bytes: the same size).
inline void free_bytes(void* p, std::size_t bytes) noexcept {
    if (p == nullptr) return;
    if (bytes >= kMappedBytes)
        munmap(p, bytes);
    else
        std::free(p);
}

// Gives the memory that malloc keeps back to the system, for a kernel whose blocks of the
// given size are about to be mapped. In a process that has freed a large array glibc keeps
// freed arrays of less than 32 MB, up to 64 MB of them and more below a block that is in
// use, and a mapped block cannot take their place. Smaller blocks can.
inline void give_back_free_memory(std::size_t bytes) {
#if defined(__GLIBC__)
    if (bytes >= kMappedBytes) malloc_trim(0);
#else
    static_cast<void>(bytes);
#endif
}

// n values of a trivial type T. resize() neither keeps nor initialises the contents, and
// keeps the block where it is large enough; release() gives it back.
template <typename T>
class Buf {
public:
    Buf() = default;
    explicit Buf(std::size_t n) { resize(n); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_), cap_(o.cap_) { o.p_ = nullptr; o.n_ = o.cap_ = 0; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            release();
            p_ = o.p_; n_ = o.n_; cap_ = o.cap_;
            o.p_ = nullptr; o.n_ = o.cap_ = 0;
        }
        return *this;
    }
    ~Buf() { release(); }
    void resize(std::size_t n) {
        if (n > cap_) {
            release();  // empty if the allocation throws
            p_ = static_cast<T*>(alloc_bytes(n * sizeof(T)));
            cap_ = n;
        }
        n_ = n;
    }
    void release() noexcept {
        free_bytes(p_, cap_ * sizeof(T));
        p_ = nullptr;
        n_ = cap_ = 0;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    std::size_t size() const { return n_; }
    T& operator[](std::size_t k) { return p_[k]; }
    const T& operator[](std::size_t k) const { return p_[k]; }

private:
    T* p_ = nullptr;
    std::size_t n_ = 0, cap_ = 0;
};

}  // namespace astroviper
