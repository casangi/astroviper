// The code of path B's engine R shared by every ISA build (dft_s_kernels.hpp). Included inside
// an anonymous namespace by dft_s_generic.cpp and dft_s_avx2.cpp, after dft_s_kernels.inc,
// whose verbatim copy of the reference's constants and cos_sin_of_turns it restates; plain
// functions and internal always_inline templates only (the AVX2 unit defines no weak symbol).
//
// Engine R gives the reference's bits (processing_functions/imaging/gridders/
// direct_fourier_transform_cpp/src/direct_fourier_transform.cpp). Lane s of a lane group is one
// sample, and every lane performs, for every pixel in the reference's order, the reference's
// IEEE operations in the reference's order:
//
//     turns = (u l + v m) + w (n - 1)                                 block_cos_sin, :96
//     cos_sin_of_turns(turns), node by node                          :66-81
//     re = re + (W_re c - W_im s), im = im + (W_re s + W_im c)       sum_pixels, :155-156
//
// with -ffp-contract=off, no FMA and no reassociation (strict_fp.hpp). Only the interleaving of
// independent lanes and pixels changes, which no IEEE result depends on. The values are GCC
// vector extensions of 4 doubles: one ymm register in the AVX2 unit, two xmm registers in the
// generic one, and each lane of a vector operation is the correctly rounded scalar operation.
// A lane group is 1 to 4 such vectors (kLanes = 16 samples at most): a group with fewer
// samples computes only the vectors it needs, and the lanes of its last vector past its
// samples compute values that the caller does not use.

using dft_fast::kLanes;

typedef double BVector __attribute__((vector_size(32)));
// The same vector at any address of doubles (as immintrin.h's __m256d_u).
typedef double BVectorU __attribute__((vector_size(32), aligned(8), may_alias));
typedef long long BBits __attribute__((vector_size(32)));

constexpr int kGroupVectors = kLanes / 4;  // the vectors of a full lane group
constexpr int kStagedPixels = 4;           // PX: the pixels that b_phasors stages together

// The 4 doubles at p as a vector, by reference: no vector is passed or returned by value, whose
// ABI differs between the two units (-Wpsabi).
[[gnu::always_inline]] inline const BVectorU& b_at(const double* p) {
    return *reinterpret_cast<const BVectorU*>(p);
}
[[gnu::always_inline]] inline BVectorU& b_at(double* p) {
    return *reinterpret_cast<BVectorU*>(p);
}

// cos_sin_of_turns (dft_s_kernels.inc, the reference's) of NC independent vectors of turns,
// one node of its expression tree at a time for all of them, so that consecutive operations
// are independent and the latency of the chain is hidden. Each line is the node of the
// reference's expression named in its comment, with the same operands in the same order.
template <int NC>
[[gnu::always_inline]] inline void b_cos_sin_staged(const BVector (&t)[NC], BVector (&c)[NC],
                                                    BVector (&s)[NC]) {
    BVector reduced[NC], quarter[NC], x[NC], z[NC], sp[NC], cp[NC], a[NC], b[NC];
#define DFT_B_EACH _Pragma("GCC unroll 16") for (int i = 0; i < NC; ++i)
    // reduced = turns - round_to_integer(turns), with round_to_integer(x) =
    // (x + kRoundMagic) - kRoundMagic
    DFT_B_EACH a[i] = t[i] + kRoundMagic;
    DFT_B_EACH a[i] = a[i] - kRoundMagic;
    DFT_B_EACH reduced[i] = t[i] - a[i];
    // quarter = round_to_integer(4.0 * reduced)
    DFT_B_EACH a[i] = 4.0 * reduced[i];
    DFT_B_EACH a[i] = a[i] + kRoundMagic;
    DFT_B_EACH quarter[i] = a[i] - kRoundMagic;
    // x = kTwoPi * (reduced - 0.25 * quarter); z = x * x
    DFT_B_EACH a[i] = 0.25 * quarter[i];
    DFT_B_EACH a[i] = reduced[i] - a[i];
    DFT_B_EACH x[i] = kTwoPi * a[i];
    DFT_B_EACH z[i] = x[i] * x[i];
    // P = ((((kSin0 * z + kSin1) * z + kSin2) * z + kSin3) * z + kSin4) * z + kSin5, and Q of
    // the kCos coefficients likewise
    DFT_B_EACH {
        sp[i] = kSin0 * z[i];
        cp[i] = kCos0 * z[i];
    }
    DFT_B_EACH {
        sp[i] = sp[i] + kSin1;
        cp[i] = cp[i] + kCos1;
    }
    DFT_B_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_B_EACH {
        sp[i] = sp[i] + kSin2;
        cp[i] = cp[i] + kCos2;
    }
    DFT_B_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_B_EACH {
        sp[i] = sp[i] + kSin3;
        cp[i] = cp[i] + kCos3;
    }
    DFT_B_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_B_EACH {
        sp[i] = sp[i] + kSin4;
        cp[i] = cp[i] + kCos4;
    }
    DFT_B_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_B_EACH {
        sp[i] = sp[i] + kSin5;
        cp[i] = cp[i] + kCos5;
    }
    // sin_x = x + x * z * P = x + ((x * z) * P); cos_x = 1.0 - 0.5 * z + z * z * Q =
    // (1.0 - (0.5 * z)) + ((z * z) * Q)
    DFT_B_EACH {
        a[i] = x[i] * z[i];
        b[i] = 0.5 * z[i];
    }
    DFT_B_EACH {
        a[i] = a[i] * sp[i];
        b[i] = 1.0 - b[i];
    }
    DFT_B_EACH {
        sp[i] = x[i] + a[i];  // sin_x
        a[i] = z[i] * z[i];
    }
    DFT_B_EACH a[i] = a[i] * cp[i];
    DFT_B_EACH cp[i] = b[i] + a[i];  // cos_x
    // abs_quarter = std::abs(quarter) (the sign bit cleared); cos_quarter = 1.0 - abs_quarter;
    // sin_quarter = quarter * (2.0 - abs_quarter)
    DFT_B_EACH a[i] = (BVector)((BBits)quarter[i] & 0x7fffffffffffffffLL);
    DFT_B_EACH {
        b[i] = 2.0 - a[i];
        a[i] = 1.0 - a[i];  // cos_quarter
    }
    DFT_B_EACH b[i] = quarter[i] * b[i];  // sin_quarter
    // cos_value = cos_quarter * cos_x - sin_quarter * sin_x
    DFT_B_EACH {
        c[i] = a[i] * cp[i];
        x[i] = b[i] * sp[i];
    }
    DFT_B_EACH c[i] = c[i] - x[i];
    // sin_value = sin_quarter * cos_x + cos_quarter * sin_x
    DFT_B_EACH {
        s[i] = b[i] * cp[i];
        x[i] = a[i] * sp[i];
    }
    DFT_B_EACH s[i] = s[i] + x[i];
#undef DFT_B_EACH
}

// The phasors of PX pixels of one image row for a lane group of V vectors (u l of the row
// given, ul[k] = u[4 k ..] * l): chain i is pixel i / V and vector i % V.
template <int PX, int V>
[[gnu::always_inline]] inline void b_phasors_pixels(const BVector (&ul)[V], const double* v,
                                                    const double* w, const double* m,
                                                    const double* nm1, double* cos_out,
                                                    double* sin_out) {
    constexpr int NC = PX * V;
    BVector t[NC], c[NC], s[NC];
#pragma GCC unroll 16
    for (int i = 0; i < NC; ++i) {
        const int pixel = i / V, k = i % V;
        // u * l + v * m + w * (n - 1), as the reference groups it
        t[i] = (ul[k] + b_at(v + 4 * k) * m[pixel]) + b_at(w + 4 * k) * nm1[pixel];
    }
    b_cos_sin_staged<NC>(t, c, s);
#pragma GCC unroll 16
    for (int i = 0; i < NC; ++i) {
        const int pixel = i / V, k = i % V;
        b_at(cos_out + pixel * kLanes + 4 * k) = c[i];
        b_at(sin_out + pixel * kLanes + 4 * k) = s[i];
    }
}

template <int V>
[[gnu::always_inline]] inline void b_phasors_of(
    const double* __restrict u, const double* __restrict v, const double* __restrict w, double l,
    const double* __restrict m, const double* __restrict nm1, i64 count,
    double* __restrict cos_out, double* __restrict sin_out) {
    BVector ul[V];  // u * l, the same product at every pixel of the row
#pragma GCC unroll 4
    for (int k = 0; k < V; ++k) ul[k] = b_at(u + 4 * k) * l;
    i64 q = 0;
    for (; q + kStagedPixels <= count; q += kStagedPixels)
        b_phasors_pixels<kStagedPixels, V>(ul, v, w, m + q, nm1 + q, cos_out + q * kLanes,
                                           sin_out + q * kLanes);
    for (; q < count; ++q)
        b_phasors_pixels<1, V>(ul, v, w, m + q, nm1 + q, cos_out + q * kLanes,
                               sin_out + q * kLanes);
}

void b_phasors(const double* u, const double* v, const double* w, int vectors, double l,
               const double* m, const double* nm1, i64 count, double* cos_out,
               double* sin_out) {
    switch (vectors) {
        case 1: return b_phasors_of<1>(u, v, w, l, m, nm1, count, cos_out, sin_out);
        case 2: return b_phasors_of<2>(u, v, w, l, m, nm1, count, cos_out, sin_out);
        case 3: return b_phasors_of<3>(u, v, w, l, m, nm1, count, cos_out, sin_out);
        default:
            return b_phasors_of<kGroupVectors>(u, v, w, l, m, nm1, count, cos_out, sin_out);
    }
}

// A real model (W_im = +0): re = re + W c and im = im + W s, pixel by pixel in order. The
// reference adds W c - (+0) s and W s + (+0) c, which differ from W c and W s at most in the
// sign of a zero; its sums start at +0 and so are never -0, and adding +0 or -0 to them gives
// the same value, so every partial sum is the reference's bit for bit.
template <int V>
[[gnu::always_inline]] inline void b_accumulate_real_of(
    const double* __restrict weight, const double* __restrict cos_in,
    const double* __restrict sin_in, i64 count, double* __restrict re, double* __restrict im) {
    BVector r[V], i_[V];
#pragma GCC unroll 4
    for (int k = 0; k < V; ++k) {
        r[k] = b_at(re + 4 * k);
        i_[k] = b_at(im + 4 * k);
    }
    for (i64 q = 0; q < count; ++q) {
        const double w_q = weight[q];
#pragma GCC unroll 4
        for (int k = 0; k < V; ++k) {
            r[k] = r[k] + w_q * b_at(cos_in + q * kLanes + 4 * k);
            i_[k] = i_[k] + w_q * b_at(sin_in + q * kLanes + 4 * k);
        }
    }
#pragma GCC unroll 4
    for (int k = 0; k < V; ++k) {
        b_at(re + 4 * k) = r[k];
        b_at(im + 4 * k) = i_[k];
    }
}

void b_accumulate_real(const double* weight, const double* cos_in, const double* sin_in,
                       int vectors, i64 count, double* re, double* im) {
    switch (vectors) {
        case 1: return b_accumulate_real_of<1>(weight, cos_in, sin_in, count, re, im);
        case 2: return b_accumulate_real_of<2>(weight, cos_in, sin_in, count, re, im);
        case 3: return b_accumulate_real_of<3>(weight, cos_in, sin_in, count, re, im);
        default:
            return b_accumulate_real_of<kGroupVectors>(weight, cos_in, sin_in, count, re, im);
    }
}

// A complex model: the reference's expressions as written.
template <int V>
[[gnu::always_inline]] inline void b_accumulate_complex_of(
    const double* __restrict weight_re, const double* __restrict weight_im,
    const double* __restrict cos_in, const double* __restrict sin_in, i64 count,
    double* __restrict re, double* __restrict im) {
    BVector r[V], i_[V];
#pragma GCC unroll 4
    for (int k = 0; k < V; ++k) {
        r[k] = b_at(re + 4 * k);
        i_[k] = b_at(im + 4 * k);
    }
    for (i64 q = 0; q < count; ++q) {
        const double wr = weight_re[q];
        const double wi = weight_im[q];
#pragma GCC unroll 4
        for (int k = 0; k < V; ++k) {
            const BVector c = b_at(cos_in + q * kLanes + 4 * k);
            const BVector s = b_at(sin_in + q * kLanes + 4 * k);
            r[k] = r[k] + (wr * c - wi * s);
            i_[k] = i_[k] + (wr * s + wi * c);
        }
    }
#pragma GCC unroll 4
    for (int k = 0; k < V; ++k) {
        b_at(re + 4 * k) = r[k];
        b_at(im + 4 * k) = i_[k];
    }
}

void b_accumulate_complex(const double* weight_re, const double* weight_im, const double* cos_in,
                          const double* sin_in, int vectors, i64 count, double* re, double* im) {
    const double* const wr = weight_re;
    const double* const wi = weight_im;
    switch (vectors) {
        case 1: return b_accumulate_complex_of<1>(wr, wi, cos_in, sin_in, count, re, im);
        case 2: return b_accumulate_complex_of<2>(wr, wi, cos_in, sin_in, count, re, im);
        case 3: return b_accumulate_complex_of<3>(wr, wi, cos_in, sin_in, count, re, im);
        default:
            return b_accumulate_complex_of<kGroupVectors>(wr, wi, cos_in, sin_in, count, re, im);
    }
}

// count <= 4 NC turns by b_cos_sin_staged<NC>; the lanes past count compute 0 turns, unused.
template <int NC>
[[gnu::always_inline]] inline void b_staged_turns(const double* turns, i64 count,
                                                  double* cos_values, double* sin_values) {
    double in[4 * NC], cos_out[4 * NC], sin_out[4 * NC];
    for (int k = 0; k < 4 * NC; ++k) in[k] = k < count ? turns[k] : 0.0;
    BVector t[NC], c[NC], s[NC];
#pragma GCC unroll 16
    for (int i = 0; i < NC; ++i) t[i] = b_at(in + 4 * i);
    b_cos_sin_staged<NC>(t, c, s);
#pragma GCC unroll 16
    for (int i = 0; i < NC; ++i) {
        b_at(cos_out + 4 * i) = c[i];
        b_at(sin_out + 4 * i) = s[i];
    }
    for (i64 k = 0; k < count; ++k) {
        cos_values[k] = cos_out[k];
        sin_values[k] = sin_out[k];
    }
}

// Through each chain count that b_phasors stages: PX x V for its groups of PX pixels (V = 4,
// then 3, 2 or 1 vectors for the rest), and V for its last pixels.
void cos_sin_turns_staged(const double* turns, i64 count, double* cos_values,
                          double* sin_values) {
    constexpr i64 kGroup = 4 * kStagedPixels;  // the turns of PX pixels of one vector
    i64 k = 0;
    for (; count - k >= kGroupVectors * kGroup; k += kGroupVectors * kGroup)
        b_staged_turns<kStagedPixels * kGroupVectors>(turns + k, kGroupVectors * kGroup,
                                                      cos_values + k, sin_values + k);
    if (count - k >= 3 * kGroup) {
        b_staged_turns<kStagedPixels * 3>(turns + k, 3 * kGroup, cos_values + k, sin_values + k);
        k += 3 * kGroup;
    } else if (count - k >= 2 * kGroup) {
        b_staged_turns<kStagedPixels * 2>(turns + k, 2 * kGroup, cos_values + k, sin_values + k);
        k += 2 * kGroup;
    } else if (count - k >= kGroup) {
        b_staged_turns<kStagedPixels>(turns + k, kGroup, cos_values + k, sin_values + k);
        k += kGroup;
    }
    const i64 rest = count - k;  // < kGroup = 16 turns: 1 to 4 vectors, the last one padded
    switch ((rest + 3) / 4) {
        case 0: return;
        case 1: return b_staged_turns<1>(turns + k, rest, cos_values + k, sin_values + k);
        case 2: return b_staged_turns<2>(turns + k, rest, cos_values + k, sin_values + k);
        case 3: return b_staged_turns<3>(turns + k, rest, cos_values + k, sin_values + k);
        default: return b_staged_turns<4>(turns + k, rest, cos_values + k, sin_values + k);
    }
}
