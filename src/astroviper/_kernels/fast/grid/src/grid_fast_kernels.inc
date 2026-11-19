// The code of the fast gridder's routines shared by every ISA build
// (grid_fast_kernels.hpp). Included inside an anonymous namespace by
// grid_fast_generic.cpp and grid_fast_avx2.cpp, after grid_fast_kernels.hpp:
// plain functions and internal templates only, no std:: calls and no
// library headers of their own (the AVX2 unit must define no weak symbol), so
// the loads and stores are __builtin_memcpy and min/max are written out.
//
// The lanes are GCC/Clang vector extensions: 4 doubles (v4d), 2 doubles
// (v2d), 4 floats (v4f) and 2 floats (v2f). Their arithmetic is lane-wise
// IEEE arithmetic in the order written (-ffp-contract=off; strict_fp.hpp), so
// the generic build (which splits a v4d into two SSE2 halves) and the AVX2
// build (one ymm register) give the same bits.

typedef double v4d __attribute__((vector_size(32)));
typedef double v2d __attribute__((vector_size(16)));
typedef float v4f __attribute__((vector_size(16)));
typedef float v2f __attribute__((vector_size(8)));

using grid_fast::kMaxSupport;
using grid_fast::RowVisit;

// Loads and stores by memcpy (any alignment); a vector is passed by reference,
// so that no function returns a vector by value (whose ABI depends on the ISA).
template <typename T>
void load(T& value, const void* from) {
    __builtin_memcpy(&value, from, sizeof(value));
}

template <typename T>
void store(void* to, const T& value) {
    __builtin_memcpy(to, &value, sizeof(value));
}

// The reference's normalization chains of 16 samples, a chain per lane: lane
// l of the vector q is sample 4 q + l. The kernel values are first gathered
// into one vector per stencil point and group of 4 (exact copies).
void stencil_sums16(const double* const* ku, const double* const* kv, int support,
                    double* sums) {
    v4d u[kMaxSupport * 4], v[kMaxSupport * 4];
    for (int i = 0; i < support; ++i) {
        for (int q = 0; q < 4; ++q) {
            u[i * 4 + q] = v4d{ku[4 * q][i], ku[4 * q + 1][i], ku[4 * q + 2][i], ku[4 * q + 3][i]};
            v[i * 4 + q] = v4d{kv[4 * q][i], kv[4 * q + 1][i], kv[4 * q + 2][i], kv[4 * q + 3][i]};
        }
    }
    v4d a0 = {0.0, 0.0, 0.0, 0.0}, a1 = a0, a2 = a0, a3 = a0;
    for (int iu = 0; iu < support; ++iu) {
        const v4d u0 = u[iu * 4], u1 = u[iu * 4 + 1], u2 = u[iu * 4 + 2], u3 = u[iu * 4 + 3];
        for (int iv = 0; iv < support; ++iv) {
            a0 = a0 + u0 * v[iv * 4];
            a1 = a1 + u1 * v[iv * 4 + 1];
            a2 = a2 + u2 * v[iv * 4 + 2];
            a3 = a3 + u3 * v[iv * 4 + 3];
        }
    }
    store(sums, a0);
    store(sums + 4, a1);
    store(sums + 8, a2);
    store(sums + 12, a3);
}

// The row kernel: the kernel values along v duplicated once per visit,
// kvx[q] = (kv[2q], kv[2q], kv[2q+1], kv[2q+1]), so that one vector holds the
// terms of two cells (re, im, re, im); per row the kernel value along u is
// broadcast, and the term of cell c is (ku * kv[c]) * (wr, wi), the
// reference's (kernel_u * conv_v[c]) * wd componentwise. An odd last cell
// takes the same operations on a half vector. kSingle: a complex64 grid, whose
// terms are narrowed to float (one rounding each) before the float add.
template <bool kSingle>
void rows(const RowVisit& r) {
    const int support = r.support, pairs = support / 2;
    const bool odd = (support & 1) != 0;
    v4d kvx[kMaxSupport / 2];
    for (int q = 0; q < pairs; ++q) {
        const double k0 = r.kv[2 * q], k1 = r.kv[2 * q + 1];
        kvx[q] = v4d{k0, k0, k1, k1};
    }
    const double k_last = odd ? r.kv[support - 1] : 0.0;
    const v2d kv_last = {k_last, k_last};
    constexpr long long cell = kSingle ? 8 : 16;  // bytes of one complex cell
    for (int p = 0; p < r.n_pol; ++p) {
        if (!r.live[p]) continue;
        const double wr = r.wr[p], wi = r.wi[p];
        const v4d w4 = {wr, wi, wr, wi};
        const v2d w2 = {wr, wi};
        long long pol;
        load(pol, r.pol_map + 8 * p);
        unsigned char* plane = r.first + pol * r.plane_bytes;
        for (int i = 0; i < r.rows; ++i) {
            const double ku = r.ku[i];
            const v4d ku4 = {ku, ku, ku, ku};
            unsigned char* x = plane + i * r.row_bytes;
            for (int q = 0; q < pairs; ++q) {
                const v4d t = (ku4 * kvx[q]) * w4;
                unsigned char* at = x + 2 * cell * q;
                if constexpr (kSingle) {
                    v4f cells;
                    load(cells, at);
                    store(at, cells + __builtin_convertvector(t, v4f));
                } else {
                    v4d cells;
                    load(cells, at);
                    store(at, cells + t);
                }
            }
            if (odd) {
                const v2d t = (v2d{ku, ku} * kv_last) * w2;
                unsigned char* at = x + 2 * cell * pairs;
                if constexpr (kSingle) {
                    v2f cells;
                    load(cells, at);
                    store(at, cells + __builtin_convertvector(t, v2f));
                } else {
                    v2d cells;
                    load(cells, at);
                    store(at, cells + t);
                }
            }
        }
    }
}

void rows_c128(const RowVisit& visit) {
    rows<false>(visit);
}

void rows_c64(const RowVisit& visit) {
    rows<true>(visit);
}
