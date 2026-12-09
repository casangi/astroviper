#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace astroviper {
template <typename T> inline bool naturally_aligned(const void* pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % alignof(T) == 0;
}

// Non-owning access to external contiguous storage. Unaligned loads/stores
// use a single scalar memcpy, never an array temporary. The aligned template
// specialization retains typed loads/stores and is selected once per call.
template <typename T, bool Aligned> class ScalarBuffer {
    using Value = std::remove_const_t<T>;
    using Byte = std::conditional_t<std::is_const_v<T>, const unsigned char, unsigned char>;
    Byte* data_;
public:
    using Pointer = std::conditional_t<std::is_const_v<T>, const void*, void*>;
    explicit ScalarBuffer(Pointer data) : data_(static_cast<Byte*>(data)) {}
    Value load(std::ptrdiff_t index) const {
        if constexpr (Aligned) return reinterpret_cast<const Value*>(data_)[index];
        Value value;
        std::memcpy(&value, data_ + index * sizeof(Value), sizeof(Value));
        return value;
    }
    void store(std::ptrdiff_t index, Value value) const {
        static_assert(!std::is_const_v<T>);
        if constexpr (Aligned) reinterpret_cast<Value*>(data_)[index] = value;
        else std::memcpy(data_ + index * sizeof(Value), &value, sizeof(Value));
    }
    class Reference {
        const ScalarBuffer& buffer_;
        std::ptrdiff_t index_;
    public:
        Reference(const ScalarBuffer& buffer, std::ptrdiff_t index) : buffer_(buffer), index_(index) {}
        operator Value() const { return buffer_.load(index_); }
        Reference& operator=(Value value) { buffer_.store(index_, value); return *this; }
        // Match built-in +=: promote for addition, then narrow on assignment.
        template <typename Rhs>
        Reference& operator+=(Rhs value) { return *this = buffer_.load(index_) + value; }
    };
    auto operator[](std::ptrdiff_t index) const {
        if constexpr (std::is_const_v<T>) return load(index);
        else return Reference(*this, index);
    }
};
// Scalar access at external NumPy storage boundaries. Fixed-size memcpy is
// optimized to scalar loads/stores without assuming the address is aligned.
// No array allocation, conversion, or realignment is performed.
template <class T> inline std::remove_const_t<T> scalar_load(const T* data, std::ptrdiff_t index) {
    std::remove_const_t<T> value;
    std::memcpy(&value, reinterpret_cast<const unsigned char*>(data) + index * sizeof(T), sizeof(T));
    return value;
}
// A NumPy bool is one byte, and a byte other than 0 and 1 (other bytes viewed as
// bool) is no valid bool value: reading it as bool is undefined behaviour, which
// x86-64 builds resolved by testing the whole byte (and adding its value where
// the bool is counted) and AArch64 builds by testing bit 0. Read the byte: any
// byte other than 0 is true.
inline bool scalar_load(const bool* data, std::ptrdiff_t index) {
    return reinterpret_cast<const unsigned char*>(data)[index] != 0;
}
template <class C> requires (!std::is_pointer_v<std::remove_reference_t<C>>)
inline auto scalar_load(const C& data, std::ptrdiff_t index) { return data[index]; }
template <class T, class V> inline T scalar_store(T* data, std::ptrdiff_t index, V value) {
    const T converted = static_cast<T>(value);
    std::memcpy(reinterpret_cast<unsigned char*>(data) + index * sizeof(T), &converted, sizeof(T));
    return converted;
}
template <class C, class V> requires (!std::is_pointer_v<std::remove_reference_t<C>>)
inline auto scalar_store(C& data, std::ptrdiff_t index, V value) { return data[index] = value; }
template <class C, class V> inline auto scalar_add(C&& data, std::ptrdiff_t index, V value) {
    return scalar_store(data, index, scalar_load(data, index) + value);
}
template <class C, class V> inline auto scalar_sub(C&& data, std::ptrdiff_t index, V value) {
    return scalar_store(data, index, scalar_load(data, index) - value);
}
}  // namespace astroviper
