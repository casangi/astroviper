// Eight numbers in the registers of the instruction set, for aw_kernels.inc, which includes this
// file inside an anonymous namespace.
//
// An operation does the same with each of the eight numbers, and is written with vectors of the
// size of a register: GCC unrolls a loop over eight numbers before it could make vectors of it, and
// copies one number to all lanes of a vector that is longer than a register through the memory.

#if defined(__AVX__)
constexpr i64 kRegister = 32;
#else
constexpr i64 kRegister = 16;
#endif

// A number of an array of Python, at any address.
template <typename T>
struct Anywhere {
    typedef T Number __attribute__((may_alias, aligned(1)));
};

template <typename T>
struct Eight {
    typedef T Vec __attribute__((vector_size(kRegister), may_alias));
    typedef T Unaligned __attribute__((vector_size(kRegister), may_alias, aligned(1)));
    static constexpr i64 kLanes = kRegister / static_cast<i64>(sizeof(T)), kParts = kCells / kLanes;
    Vec part[kParts];

    // From and to any address.
    [[gnu::always_inline]] static Eight load(const void* numbers) {
        Eight result;
#pragma GCC unroll 4
        for (i64 i = 0; i < kParts; ++i) result.part[i] = static_cast<const Unaligned*>(numbers)[i];
        return result;
    }
    [[gnu::always_inline]] void store(void* numbers) const {
#pragma GCC unroll 4
        for (i64 i = 0; i < kParts; ++i) static_cast<Unaligned*>(numbers)[i] = part[i];
    }
};

// function(part) for each register of the arguments.
template <typename T, typename Function, typename... Eights>
[[gnu::always_inline]] inline Eight<T> for_each_part(Function function, const Eights&... x) {
    Eight<T> result;
#pragma GCC unroll 4
    for (i64 i = 0; i < Eight<T>::kParts; ++i) result.part[i] = function(x.part[i]...);
    return result;
}

#define AW_OPERATOR(OP)                                                                        \
    template <typename T>                                                                      \
    [[gnu::always_inline]] inline Eight<T> operator OP(const Eight<T>& a, const Eight<T>& b) { \
        return for_each_part<T>([](auto x, auto y) { return x OP y; }, a, b);                  \
    }                                                                                          \
    template <typename T>                                                                      \
    [[gnu::always_inline]] inline Eight<T> operator OP(const Eight<T>& a, T b) {               \
        return for_each_part<T>([b](auto x) { return x OP b; }, a);                            \
    }
AW_OPERATOR(+)
AW_OPERATOR(-)
AW_OPERATOR(*)
#undef AW_OPERATOR

template <typename T>
[[gnu::always_inline]] inline Eight<T> smaller(const Eight<T>& a, T b) {
    return for_each_part<T>([b](auto x) { return x < b ? x : b; }, a);
}
template <typename T>
[[gnu::always_inline]] inline Eight<T> larger(const Eight<T>& a, T b) {
    return for_each_part<T>([b](auto x) { return x > b ? x : b; }, a);
}
// 1 where a > b, else 0.
[[gnu::always_inline]] inline Eight<double> is_larger(const Eight<double>& a, double b) {
    using Vec = Eight<double>::Vec;
    return for_each_part<double>([b](Vec x) { return x > b ? Vec{} + 1.0 : Vec{}; }, a);
}
// The nearest integers.
[[gnu::always_inline]] inline Eight<double> rounded(const Eight<double>& a) {
    return a + astroviper::kRoundMagic - astroviper::kRoundMagic;
}
[[gnu::always_inline]] inline Eight<double> square_root(const Eight<double>& a) {
    return for_each_part<double>(
        [](Eight<double>::Vec x) -> Eight<double>::Vec {
    // std::sqrt also sets errno, which keeps GCC from making a vector of it.
#if __has_builtin(__builtin_elementwise_sqrt)
            return __builtin_elementwise_sqrt(x);  // Clang
#elif defined(__AVX__)
            return __builtin_ia32_sqrtpd256(x);
#elif defined(__SSE2__)
            return __builtin_ia32_sqrtpd(x);
#else
            for (i64 lane = 0; lane < Eight<double>::kLanes; ++lane) x[lane] = std::sqrt(x[lane]);
            return x;
#endif
        },
        a);
}

// The same numbers in another type: rounded to a float, truncated to an integer.
template <typename To, typename From>
[[gnu::always_inline]] inline Eight<To> converted(const Eight<From>& a) {
    if constexpr (__is_same(To, From)) {
        return a;
    } else {
        // Two registers of doubles for one of floats or integers.
        constexpr bool kToDouble = sizeof(To) > sizeof(From);
        typedef To ToHalf __attribute__((vector_size(kToDouble ? kRegister : kRegister / 2)));
        typedef From FromHalf __attribute__((vector_size(kToDouble ? kRegister / 2 : kRegister)));
        constexpr i64 kHalf = kRegister / 8;  // numbers
        Eight<To> result;
#pragma GCC unroll 2
        for (i64 i = 0; i < kCells / (2 * kHalf); ++i) {
            if constexpr (kToDouble) {
                const auto both = a.part[i];
                FromHalf low, high;
                if constexpr (kHalf == 4) {
                    low = __builtin_shufflevector(both, both, 0, 1, 2, 3);
                    high = __builtin_shufflevector(both, both, 4, 5, 6, 7);
                } else {
                    low = __builtin_shufflevector(both, both, 0, 1);
                    high = __builtin_shufflevector(both, both, 2, 3);
                }
                result.part[2 * i] = __builtin_convertvector(low, ToHalf);
                result.part[2 * i + 1] = __builtin_convertvector(high, ToHalf);
            } else {
                const ToHalf low = __builtin_convertvector((FromHalf)a.part[2 * i], ToHalf);
                const ToHalf high = __builtin_convertvector((FromHalf)a.part[2 * i + 1], ToHalf);
                if constexpr (kHalf == 4)
                    result.part[i] = __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7);
                else
                    result.part[i] = __builtin_shufflevector(low, high, 0, 1, 2, 3);
            }
        }
        return result;
    }
}

// low and high together: a[0], b[0], a[1], b[1], ... a[7], b[7]
template <typename T>
[[gnu::always_inline]] inline void interleave(const Eight<T>& a, const Eight<T>& b, Eight<T>& low, Eight<T>& high) {
    constexpr i64 kParts = Eight<T>::kParts;
    typename Eight<T>::Vec out[2 * kParts];
#pragma GCC unroll 4
    for (i64 i = 0; i < kParts; ++i) {
        const auto x = a.part[i], y = b.part[i];
        if constexpr (Eight<T>::kLanes == 8) {
            out[2 * i] = __builtin_shufflevector(x, y, 0, 8, 1, 9, 2, 10, 3, 11);
            out[2 * i + 1] = __builtin_shufflevector(x, y, 4, 12, 5, 13, 6, 14, 7, 15);
        } else if constexpr (Eight<T>::kLanes == 4) {
            out[2 * i] = __builtin_shufflevector(x, y, 0, 4, 1, 5);
            out[2 * i + 1] = __builtin_shufflevector(x, y, 2, 6, 3, 7);
        } else {
            out[2 * i] = __builtin_shufflevector(x, y, 0, 2);
            out[2 * i + 1] = __builtin_shufflevector(x, y, 1, 3);
        }
    }
#pragma GCC unroll 4
    for (i64 i = 0; i < kParts; ++i) {
        low.part[i] = out[i];
        high.part[i] = out[kParts + i];
    }
}

// numbers[k][i] = table[place[i] + k]
[[gnu::always_inline]] inline void load_four(const float* table, const int* place, Eight<float> (&numbers)[4]) {
    typedef float Four __attribute__((vector_size(16), may_alias));
    typedef float Unaligned __attribute__((vector_size(16), may_alias, aligned(1)));
    const auto at = [&](int i) -> Four { return *reinterpret_cast<const Unaligned*>(table + place[i]); };
#if defined(__AVX__)
    using Vec = Eight<float>::Vec;
    Vec row[4];
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) row[i] = __builtin_shufflevector(at(i), at(i + 4), 0, 1, 2, 3, 4, 5, 6, 7);
    const Vec low01 = __builtin_shufflevector(row[0], row[1], 0, 8, 1, 9, 4, 12, 5, 13);
    const Vec high01 = __builtin_shufflevector(row[0], row[1], 2, 10, 3, 11, 6, 14, 7, 15);
    const Vec low23 = __builtin_shufflevector(row[2], row[3], 0, 8, 1, 9, 4, 12, 5, 13);
    const Vec high23 = __builtin_shufflevector(row[2], row[3], 2, 10, 3, 11, 6, 14, 7, 15);
    numbers[0].part[0] = __builtin_shufflevector(low01, low23, 0, 1, 8, 9, 4, 5, 12, 13);
    numbers[1].part[0] = __builtin_shufflevector(low01, low23, 2, 3, 10, 11, 6, 7, 14, 15);
    numbers[2].part[0] = __builtin_shufflevector(high01, high23, 0, 1, 8, 9, 4, 5, 12, 13);
    numbers[3].part[0] = __builtin_shufflevector(high01, high23, 2, 3, 10, 11, 6, 7, 14, 15);
#else
#pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
        const Four row0 = at(4 * half), row1 = at(4 * half + 1), row2 = at(4 * half + 2), row3 = at(4 * half + 3);
        const Four low01 = __builtin_shufflevector(row0, row1, 0, 4, 1, 5);
        const Four high01 = __builtin_shufflevector(row0, row1, 2, 6, 3, 7);
        const Four low23 = __builtin_shufflevector(row2, row3, 0, 4, 1, 5);
        const Four high23 = __builtin_shufflevector(row2, row3, 2, 6, 3, 7);
        numbers[0].part[half] = __builtin_shufflevector(low01, low23, 0, 1, 4, 5);
        numbers[1].part[half] = __builtin_shufflevector(low01, low23, 2, 3, 6, 7);
        numbers[2].part[half] = __builtin_shufflevector(high01, high23, 0, 1, 4, 5);
        numbers[3].part[half] = __builtin_shufflevector(high01, high23, 2, 3, 6, 7);
    }
#endif
}

// --- Four complex numbers, or a complex 2x2 matrix row by row.

// The real and the imaginary parts exchanged.
template <typename T>
[[gnu::always_inline]] inline Eight<T> exchanged_parts(const Eight<T>& a) {
    return for_each_part<T>(
        [](auto x) {
            if constexpr (Eight<T>::kLanes == 8)
                return __builtin_shufflevector(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
            else if constexpr (Eight<T>::kLanes == 4)
                return __builtin_shufflevector(x, x, 1, 0, 3, 2);
            else
                return __builtin_shufflevector(x, x, 1, 0);
        },
        a);
}

// The rows of the matrix exchanged, and its columns.
template <typename T>
[[gnu::always_inline]] inline Eight<T> exchanged_rows(const Eight<T>& a) {
    constexpr i64 kParts = Eight<T>::kParts;
    Eight<T> result;
    if constexpr (kParts == 1)
        result.part[0] = __builtin_shufflevector(a.part[0], a.part[0], 4, 5, 6, 7, 0, 1, 2, 3);
    else
#pragma GCC unroll 4
        for (i64 i = 0; i < kParts; ++i) result.part[i] = a.part[(i + kParts / 2) % kParts];
    return result;
}
template <typename T>
[[gnu::always_inline]] inline Eight<T> exchanged_columns(const Eight<T>& a) {
    Eight<T> result;
#pragma GCC unroll 4
    for (i64 i = 0; i < Eight<T>::kParts; ++i) {
        if constexpr (Eight<T>::kLanes == 8)
            result.part[i] = __builtin_shufflevector(a.part[i], a.part[i], 2, 3, 0, 1, 6, 7, 4, 5);
        else if constexpr (Eight<T>::kLanes == 4)
            result.part[i] = __builtin_shufflevector(a.part[i], a.part[i], 2, 3, 0, 1);
        else
            result.part[i] = a.part[i ^ 1];
    }
    return result;
}

// out[i][j] = in[j][i] for 4 x 4 complex numbers.
template <typename T>
[[gnu::always_inline]] inline void transpose(const Eight<T> (&in)[4], Eight<T> (&out)[4]) {
    if constexpr (Eight<T>::kLanes == 8) {
        const auto even01 = __builtin_shufflevector(in[0].part[0], in[1].part[0], 0, 1, 8, 9, 4, 5, 12, 13);
        const auto odd01 = __builtin_shufflevector(in[0].part[0], in[1].part[0], 2, 3, 10, 11, 6, 7, 14, 15);
        const auto even23 = __builtin_shufflevector(in[2].part[0], in[3].part[0], 0, 1, 8, 9, 4, 5, 12, 13);
        const auto odd23 = __builtin_shufflevector(in[2].part[0], in[3].part[0], 2, 3, 10, 11, 6, 7, 14, 15);
        out[0].part[0] = __builtin_shufflevector(even01, even23, 0, 1, 2, 3, 8, 9, 10, 11);
        out[1].part[0] = __builtin_shufflevector(odd01, odd23, 0, 1, 2, 3, 8, 9, 10, 11);
        out[2].part[0] = __builtin_shufflevector(even01, even23, 4, 5, 6, 7, 12, 13, 14, 15);
        out[3].part[0] = __builtin_shufflevector(odd01, odd23, 4, 5, 6, 7, 12, 13, 14, 15);
    } else if constexpr (Eight<T>::kLanes == 4) {
#pragma GCC unroll 2
        for (int i = 0; i < 2; ++i)
#pragma GCC unroll 2
            for (int j = 0; j < 2; ++j) {
                const auto x = in[2 * j].part[i], y = in[2 * j + 1].part[i];
                out[2 * i].part[j] = __builtin_shufflevector(x, y, 0, 1, 4, 5);
                out[2 * i + 1].part[j] = __builtin_shufflevector(x, y, 2, 3, 6, 7);
            }
    } else {
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i)
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) out[i].part[j] = in[j].part[i];
    }
}
