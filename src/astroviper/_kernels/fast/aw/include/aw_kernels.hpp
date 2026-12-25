#pragma once

// The part of the fast gridder with beams that is built once for each instruction set: the cells
// of the samples. src/aw_kernels.inc is compiled by src/aw_generic.cpp (baseline) and by
// src/aw_avx2.cpp (AVX2, x86-64 only). Both perform the same rounded operations in the same order,
// without FMA, so both give the same bits.
//
// The AVX2 unit includes this header and must define no weak symbol
// (cmake/AstroviperKernels.cmake): plain types and functions only.

#include <cstdint>

namespace aw_fast {

using i64 = std::int64_t;

// The cells of a row are calculated in blocks of this number.
constexpr i64 kCells = 8;
// Elements of the Mueller matrix, 4 (element of the data) + (element of the sky).
constexpr i64 kElements = 16;

// One sample. The places of its cells and the numbers that depend on them are those of the
// reference (place_sample() in aw_projection_grid.cpp): a number changes linearly with the offset
// (u, v) of a cell from the place of the sample, in wavelengths.
//
// The table for w' < 0 is that of the exchanged models at -nu, conjugate and transposed. Such a
// sample is calculated as its adjoint: `data`, `receptors` and `turns` are those of the adjoint
// matrix, and `adjoint` tells that the matrix of a cell of the grid is the adjoint one, too. A
// round beam is a number, so there only `turns` and the kernel are conjugate.
struct Sample {
    i64 first[2], size[2];   // its cells along u and v. They go on beyond the edges of the grid
    double middle[2];        // its place, in cells
    double nu_x[2], nu_y[2]; // wavelengths in the table for each wavelength along u, and along v
    double x[2], y[2];       // the same in nodes
    double support_squared;  // wavelengths^2 in the table
    double w[3];             // between the two nodes of w': at the place, for u, for v
    double turns[3];         // the same
    const float* table;      // at the lower node of w', at any address
    i64 next_w;              // from there to the upper one, in numbers
    i64 plane;               // the first plane of the grid
    i64 group;               // with a table of Jones matrices, a group is calculated together
    bool adjoint;

    // Real and imaginary parts of a 2x2 matrix, row by row. For the gridder: what the kernel is
    // multiplied with. The degridder adds its sums here.
    double data[8];
    // The change from the sky to the receptors at the pointing, for a table of Jones matrices:
    // factors of the four elements (circular receptors), or the real matrices from the left and
    // from the right (linear receptors).
    double receptors[8];
};

// The samples and the grid that a function calculates.
struct Work {
    Sample* const* sample;      // in the order of the calculation
    i64 n_u, n_v, n_polarization;
    double cell[2];             // steps of the grid along u and v, wavelengths
    i64 plane_correlation[4];   // element of the 2x2 matrix, for each plane
    i64 row_begin, row_end;     // only the cells in these rows (along u) of the grid
    i64 n_x, n_y;               // nodes of the table
    i64 n_element;              // 0 for a round beam
    const i64* element;         // [n_element], 4 (element of the data) + (element of the sky)
    bool circular_receptors;
    i64 n_group;                // the most samples of a group
    i64 n_column;               // a multiple of kCells, and at least kCells - 1 more than any size
    void* scratch;              // memory of the thread, from a multiple of 64 bytes on
};

// The size of the scratch memory in bytes: kScratch, and for each sample of a group, for each
// column, and for each column of each sample.
constexpr i64 kScratch = 1024, kScratchPerSample = 1024, kScratchPerColumn = 128, kScratchPerSampleColumn = 48;

struct Kernels {
    // Add the samples begin..end-1 to the grid, [plane, n_u, n_v] complex numbers at any address.
    void (*grid_single)(const Work& work, i64 begin, i64 end, void* grid);
    void (*grid_double)(const Work& work, i64 begin, i64 end, void* grid);
    // Add the sums over the cells of the samples begin..end-1 to their `data`.
    void (*degrid_single)(const Work& work, i64 begin, i64 end, const void* grid);
    void (*degrid_double)(const Work& work, i64 begin, i64 end, const void* grid);
};

Kernels generic_kernels();
#if defined(AV_HAVE_AVX2)
Kernels avx2_kernels();
#endif

}  // namespace aw_fast
