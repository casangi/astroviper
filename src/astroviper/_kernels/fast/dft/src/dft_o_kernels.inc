// The code of path B's engine O shared by every ISA build (dft_s_kernels.hpp). Included inside
// an anonymous namespace by dft_s_generic.cpp and dft_s_avx2.cpp, after dft_b_kernels.inc,
// whose vectors (BVector, b_at) and staged cos_sin_of_turns (b_cos_sin_staged) it uses, and
// after dft_s_kernels.inc, whose split and reduced_turns it restates on vectors; plain
// functions and internal always_inline templates only (the AVX2 unit defines no weak symbol).
//
// Engine O (src/dft_orbits.cpp) sums a plane over records of up to 8 pixels, the orbits of the
// mirror symmetries of its axes. For a sample of u, v and w (turns), a quad record of row
// class A (representative l_A, its partner -l_A) and column class B (m_B, -m_B), with the
// folded weights P1 .. P4 of a component (dft_orbits.cpp: W1 at (+l, +m), W2 (+l, -m), W3
// (-l, +m), W4 (-l, -m)), sums its pixels' terms W e(u l + v m + w nu) as
//
//     e(w nu) (q_r + i q_i),   q_r = P1 (cR cG) + P2 (sR sG),   q_i = P3 (sR cG) + P4 (cR sG),
//
// with (cR, sR) = R_A = e(rho(u, l_A)), (cG, sG) = G_B = e(gamma(v, m_B)) and e(t) = cos 2 pi t
// + i sin 2 pi t: e(-x) = cR - i sR, so the four slots' e(u l + v m) add up to these exactly.
// An O8 record adds its octant partner, the quad (B*, A*) with its own P'1 .. P'4, R' = R'_B
// = e(rho(u, l_B*)), G' = G'_A = e(gamma(v, m_A*)) and the same nu (its r2 is the same sum of
// the same squares):
//
//     q_r = (P1 (cR cG) + P2 (sR sG)) + (P'1 (cR' cG') + P'2 (sR' sG'))
//     q_i = (P3 (sR cG) + P4 (cR sG)) + (P'3 (sR' cG') + P'4 (cR' sG'))
//     row_re = row_re + (c q_r - s q_i),   row_im = row_im + (c q_i + s q_r)
//
// with (c, s) = e(t), t = w nu. This is exact algebra: only the roundings differ from the
// reference's, and rho and gamma reduce u l and v m exactly before one rounding (path S's
// reduced_turns), so the error does not grow with the phase. The operations go in exactly this
// order, which is the summation tree (o_tile): per row class of a tile in order, row sums from
// +0 over its O8 records and then its O4 records (each in column order); the row's sums added
// to the tile's (from +0); the tile's added to the item's X at the end of the tile. Neither the
// ISA, nor the lanes, nor the staging of independent chains change that order, so the bits do
// not depend on them.
//
// The tables' e(t) is the full function, b_cos_sin_staged (the reference's cos_sin_of_turns,
// node by node). For e(w nu) it is the core of that function (o_core_staged: x = 2 pi t without
// the reductions, then the reference's sin_x and cos_x) when |w nu| <= 1/8 holds for the whole
// tile, which gives the full function's bits there (FW section 3.3.4): round_to_integer(t) and
// the quarter are +0, so the reduced angle is t itself, and the quarter rotation multiplies by
// 1 and adds +0 (cos_x > 0.7, and sin_x is never -0).

using dft_fast::kOChunkComponents;
using dft_fast::kOGroupLanes;
using dft_fast::kOTileCells;
using dft_fast::OClasses;
using dft_fast::ORowRecords;
using dft_fast::OTile;

constexpr int kOVectors = kOGroupLanes / 4;  // the vectors of a lane group (2)
constexpr int kOStagedRecords = 2;           // records whose e(w nu) are staged together
constexpr int kOTableBatch = 4;              // table entries staged together (8 chains)

// x = hi + lo on each lane: split (dft_s_kernels.inc), node for node.
[[gnu::always_inline]] inline void o_split(const BVector& x, BVector& hi, BVector& lo) {
    const BVector t = kSplitter * x;
    hi = t - (t - x);
    lo = x - hi;
}

// reduced_turns(a, a_hi, a_lo, b, b_hi, b_lo) (dft_s_kernels.inc) on each lane of a, node for
// node, b the same on every lane: lane s is path S's reduced turns of a[s] b.
[[gnu::always_inline]] inline void o_reduced_turns(const BVector& a, const BVector& a_hi,
                                                   const BVector& a_lo, double b, double b_hi,
                                                   double b_lo, BVector& turns) {
    const BVector p = a * b;
    const BVector e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    // (p - round_to_integer(p)) + e, round_to_integer(x) = (x + kRoundMagic) - kRoundMagic
    turns = (p - ((p + kRoundMagic) - kRoundMagic)) + e;
}

// The core of cos_sin_of_turns (dft_s_kernels.inc, the reference's) of NC independent vectors
// of turns, |t| <= 1/8: its x and z of the unreduced angle, then its sin_x and cos_x, one node
// of the expression tree at a time for all of them, as b_cos_sin_staged stages them; cos is
// cos_x and sin is sin_x. Each line is the node named in its comment, with the reference's
// operands in the reference's order (test_dft_fast_o.py compares the nodes with the
// reference's text).
template <int NC>
[[gnu::always_inline]] inline void o_core_staged(const BVector (&t)[NC], BVector (&c)[NC],
                                                 BVector (&s)[NC]) {
    BVector x[NC], z[NC], sp[NC], cp[NC], a[NC], b[NC];
#define DFT_O_EACH _Pragma("GCC unroll 16") for (int i = 0; i < NC; ++i)
    // x = kTwoPi * t (the reduced angle is t); z = x * x
    DFT_O_EACH x[i] = kTwoPi * t[i];
    DFT_O_EACH z[i] = x[i] * x[i];
    // P = ((((kSin0 * z + kSin1) * z + kSin2) * z + kSin3) * z + kSin4) * z + kSin5, and Q of
    // the kCos coefficients likewise
    DFT_O_EACH {
        sp[i] = kSin0 * z[i];
        cp[i] = kCos0 * z[i];
    }
    DFT_O_EACH {
        sp[i] = sp[i] + kSin1;
        cp[i] = cp[i] + kCos1;
    }
    DFT_O_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_O_EACH {
        sp[i] = sp[i] + kSin2;
        cp[i] = cp[i] + kCos2;
    }
    DFT_O_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_O_EACH {
        sp[i] = sp[i] + kSin3;
        cp[i] = cp[i] + kCos3;
    }
    DFT_O_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_O_EACH {
        sp[i] = sp[i] + kSin4;
        cp[i] = cp[i] + kCos4;
    }
    DFT_O_EACH {
        sp[i] = sp[i] * z[i];
        cp[i] = cp[i] * z[i];
    }
    DFT_O_EACH {
        sp[i] = sp[i] + kSin5;
        cp[i] = cp[i] + kCos5;
    }
    // sin_x = x + x * z * P = x + ((x * z) * P); cos_x = 1.0 - 0.5 * z + z * z * Q =
    // (1.0 - (0.5 * z)) + ((z * z) * Q)
    DFT_O_EACH {
        a[i] = x[i] * z[i];
        b[i] = 0.5 * z[i];
    }
    DFT_O_EACH {
        a[i] = a[i] * sp[i];
        b[i] = 1.0 - b[i];
    }
    DFT_O_EACH {
        s[i] = x[i] + a[i];  // sin_x
        a[i] = z[i] * z[i];
    }
    DFT_O_EACH a[i] = a[i] * cp[i];
    DFT_O_EACH c[i] = b[i] + a[i];  // cos_x
#undef DFT_O_EACH
}

// ---------------------------------------------------------------- the tables

// Entry i of kind `kind` of a tile's tables (dft_s_kernels.hpp): the group's cosines, then its
// sines.
[[gnu::always_inline]] inline double* o_table(double* tables, int kind, i64 i) {
    return tables + 2 * (kind * kOTileCells + i) * kOGroupLanes;
}
[[gnu::always_inline]] inline const double* o_table(const double* tables, int kind, i64 i) {
    return tables + 2 * (kind * kOTileCells + i) * kOGroupLanes;
}

// One entry of the tables: e(reduced_turns(lane, x)) of the group's lanes of u (x an l) or v
// (x an m), written at out.
struct OTableEntry {
    const BVector* lanes;  // the group's values, their hi and their lo parts: 3 kOVectors
    double x;
    double* out;
};

// J entries, their 2 J chains of e(t) staged together.
template <int J>
[[gnu::always_inline]] inline void o_table_entries(const OTableEntry* entries) {
    constexpr int NC = J * kOVectors;
    BVector t[NC], c[NC], s[NC];
#pragma GCC unroll 4
    for (int j = 0; j < J; ++j) {
        double x_hi, x_lo;
        split(entries[j].x, x_hi, x_lo);
        const BVector* lanes = entries[j].lanes;
#pragma GCC unroll 2
        for (int k = 0; k < kOVectors; ++k) {
            o_reduced_turns(lanes[k], lanes[kOVectors + k], lanes[2 * kOVectors + k], entries[j].x,
                            x_hi, x_lo, t[j * kOVectors + k]);
        }
    }
    b_cos_sin_staged<NC>(t, c, s);
#pragma GCC unroll 4
    for (int j = 0; j < J; ++j) {
#pragma GCC unroll 2
        for (int k = 0; k < kOVectors; ++k) {
            b_at(entries[j].out + 4 * k) = c[j * kOVectors + k];
            b_at(entries[j].out + kOGroupLanes + 4 * k) = s[j * kOVectors + k];
        }
    }
}

// Queues an entry, computing the batch once it is full.
[[gnu::always_inline]] inline void o_queue(OTableEntry (&batch)[kOTableBatch], int& queued,
                                           const BVector* lanes, double x, double* out) {
    batch[queued] = {lanes, x, out};
    if (++queued == kOTableBatch) {
        o_table_entries<kOTableBatch>(batch);
        queued = 0;
    }
}

void o_tables(const OTile& tile, const OClasses& classes, const double* u, const double* v,
              double* tables) {
    BVector u_lanes[3 * kOVectors], v_lanes[3 * kOVectors];  // values, hi parts, lo parts
#pragma GCC unroll 2
    for (int k = 0; k < kOVectors; ++k) {
        u_lanes[k] = b_at(u + 4 * k);
        v_lanes[k] = b_at(v + 4 * k);
        o_split(u_lanes[k], u_lanes[kOVectors + k], u_lanes[2 * kOVectors + k]);
        o_split(v_lanes[k], v_lanes[kOVectors + k], v_lanes[2 * kOVectors + k]);
    }
    OTableEntry batch[kOTableBatch];
    int queued = 0;
    for (i64 k = 0; k < tile.n_rows; ++k) {
        const i64 row = tile.rows[k].row;
        const i64 rank = tile.row_begin + row;
        o_queue(batch, queued, u_lanes, classes.row_l[rank],
                o_table(tables, dft_fast::kORowR, row));
        if (tile.has_o8) {
            o_queue(batch, queued, v_lanes, classes.row_star_m[rank],
                    o_table(tables, dft_fast::kORowGStar, row));
        }
    }
    for (std::uint64_t mask = tile.column_mask; mask != 0; mask &= mask - 1) {
        const i64 column = __builtin_ctzll(mask);
        const i64 rank = tile.column_begin + column;
        o_queue(batch, queued, v_lanes, classes.column_m[rank],
                o_table(tables, dft_fast::kOColumnG, column));
        if (tile.has_o8) {
            o_queue(batch, queued, u_lanes, classes.column_star_l[rank],
                    o_table(tables, dft_fast::kOColumnRStar, column));
        }
    }
    switch (queued) {
        case 1: return o_table_entries<1>(batch);
        case 2: return o_table_entries<2>(batch);
        case 3: return o_table_entries<3>(batch);
        default: return;
    }
}

// ---------------------------------------------------------------- the sums of a tile

// e(t) of NC chains: the core (Core) or the full function.
template <bool Core, int NC>
[[gnu::always_inline]] inline void o_phase(const BVector (&t)[NC], BVector (&c)[NC],
                                           BVector (&s)[NC]) {
    if constexpr (Core) {
        o_core_staged<NC>(t, c, s);
    } else {
        b_cos_sin_staged<NC>(t, c, s);
    }
}

// A row class's tables, read once per row: R_A, and G'_A where the tile has O8 records.
struct ORowTables {
    BVector c_r[kOVectors], s_r[kOVectors], c_g[kOVectors], s_g[kOVectors];
};

// RECS consecutive records of a row from record j, all O8 or all O4 (weight: record j's
// weights, those of the next record following at (O8 ? 8 : 4) n_components): their terms of
// components c0 .. c0 + NC - 1 added to the row's sums re and im, record after record. Their
// e(w nu) are staged together (RECS x kOVectors chains).
template <bool Core, bool O8, int NC, int RECS>
[[gnu::always_inline]] inline void o_records(const OTile& tile, i64 j, const double* weight,
                                             i64 n_components, i64 c0, const double* tables,
                                             const BVector (&w)[kOVectors],
                                             const ORowTables& row,
                                             BVector (&re)[NC][kOVectors],
                                             BVector (&im)[NC][kOVectors]) {
    constexpr int kChains = RECS * kOVectors;
    constexpr i64 kSlots = O8 ? 8 : 4;  // weights per component of a record
    BVector t[kChains], c[kChains], s[kChains];
#pragma GCC unroll 2
    for (int r = 0; r < RECS; ++r) {
        const double nu = tile.nu[j + r];
#pragma GCC unroll 2
        for (int k = 0; k < kOVectors; ++k) t[r * kOVectors + k] = w[k] * nu;  // t = w nu
    }
    o_phase<Core, kChains>(t, c, s);
#pragma GCC unroll 2
    for (int r = 0; r < RECS; ++r) {
        const i64 column = tile.column[j + r];
        const double* g = o_table(tables, dft_fast::kOColumnG, column);
        const double* r_star = o_table(tables, dft_fast::kOColumnRStar, column);
        const double* p = weight + r * kSlots * n_components + kSlots * c0;
#pragma GCC unroll 2
        for (int k = 0; k < kOVectors; ++k) {
            // The quad products: cR cG, sR sG, sR cG, cR sG, and the partner quad's.
            const BVector c_g = b_at(g + 4 * k), s_g = b_at(g + kOGroupLanes + 4 * k);
            const BVector cc = row.c_r[k] * c_g, ss = row.s_r[k] * s_g;
            const BVector sc = row.s_r[k] * c_g, cs = row.c_r[k] * s_g;
            BVector cc2{}, ss2{}, sc2{}, cs2{};
            if constexpr (O8) {
                const BVector c_r2 = b_at(r_star + 4 * k);
                const BVector s_r2 = b_at(r_star + kOGroupLanes + 4 * k);
                cc2 = c_r2 * row.c_g[k];
                ss2 = s_r2 * row.s_g[k];
                sc2 = s_r2 * row.c_g[k];
                cs2 = c_r2 * row.s_g[k];
            }
            const BVector c_w = c[r * kOVectors + k], s_w = s[r * kOVectors + k];
#pragma GCC unroll 4
            for (int q = 0; q < NC; ++q) {
                const double* pq = p + kSlots * q;  // P1 .. P4 (and P'1 .. P'4) of component q
                BVector q_r = pq[0] * cc + pq[1] * ss;
                BVector q_i = pq[2] * sc + pq[3] * cs;
                if constexpr (O8) {
                    q_r = q_r + (pq[4] * cc2 + pq[5] * ss2);
                    q_i = q_i + (pq[6] * sc2 + pq[7] * cs2);
                }
                re[q][k] = re[q][k] + (c_w * q_r - s_w * q_i);
                im[q][k] = im[q][k] + (c_w * q_i + s_w * q_r);
            }
        }
    }
}

// The records of one row of a tile from j to end, all O8 or all O4, kOStagedRecords at a time
// and then the last one; weight runs over their weights.
template <bool Core, bool O8, int NC>
[[gnu::always_inline]] inline void o_row_records(const OTile& tile, i64 j, i64 end,
                                                 const double*& weight, i64 n_components,
                                                 i64 c0, const double* tables,
                                                 const BVector (&w)[kOVectors],
                                                 const ORowTables& row,
                                                 BVector (&re)[NC][kOVectors],
                                                 BVector (&im)[NC][kOVectors]) {
    const i64 size = (O8 ? 8 : 4) * n_components;  // weights per record
    for (; j + kOStagedRecords <= end; j += kOStagedRecords, weight += kOStagedRecords * size) {
        o_records<Core, O8, NC, kOStagedRecords>(tile, j, weight, n_components, c0, tables, w,
                                                 row, re, im);
    }
    if (j < end) {
        o_records<Core, O8, NC, 1>(tile, j, weight, n_components, c0, tables, w, row, re, im);
        weight += size;
    }
}

// The sums of a tile for components c0 .. c0 + NC - 1, added to x_re and x_im (component q at
// q x_stride).
template <bool Core, int NC>
[[gnu::always_inline]] inline void o_tile_of(const OTile& tile, const double* tables,
                                             const double* w_lanes, i64 n_components, i64 c0,
                                             double* x_re, double* x_im, i64 x_stride) {
    BVector w[kOVectors];
#pragma GCC unroll 2
    for (int k = 0; k < kOVectors; ++k) w[k] = b_at(w_lanes + 4 * k);
    BVector tile_re[NC][kOVectors] = {}, tile_im[NC][kOVectors] = {};  // +0
    const double* weight = tile.weights;
    for (i64 k = 0; k < tile.n_rows; ++k) {
        const ORowRecords& records = tile.rows[k];
        ORowTables row{};
        const double* r = o_table(tables, dft_fast::kORowR, records.row);
        const double* g_star = o_table(tables, dft_fast::kORowGStar, records.row);
#pragma GCC unroll 2
        for (int v = 0; v < kOVectors; ++v) {
            row.c_r[v] = b_at(r + 4 * v);
            row.s_r[v] = b_at(r + kOGroupLanes + 4 * v);
            if (tile.has_o8) {
                row.c_g[v] = b_at(g_star + 4 * v);
                row.s_g[v] = b_at(g_star + kOGroupLanes + 4 * v);
            }
        }
        BVector re[NC][kOVectors] = {}, im[NC][kOVectors] = {};  // the row's sums, from +0
        o_row_records<Core, true, NC>(tile, records.o8_begin, records.o4_begin, weight,
                                      n_components, c0, tables, w, row, re, im);
        o_row_records<Core, false, NC>(tile, records.o4_begin, records.end, weight,
                                       n_components, c0, tables, w, row, re, im);
#pragma GCC unroll 4
        for (int q = 0; q < NC; ++q) {
#pragma GCC unroll 2
            for (int v = 0; v < kOVectors; ++v) {
                tile_re[q][v] = tile_re[q][v] + re[q][v];
                tile_im[q][v] = tile_im[q][v] + im[q][v];
            }
        }
    }
#pragma GCC unroll 4
    for (int q = 0; q < NC; ++q) {
#pragma GCC unroll 2
        for (int v = 0; v < kOVectors; ++v) {
            b_at(x_re + q * x_stride + 4 * v) = b_at(x_re + q * x_stride + 4 * v) + tile_re[q][v];
            b_at(x_im + q * x_stride + 4 * v) = b_at(x_im + q * x_stride + 4 * v) + tile_im[q][v];
        }
    }
}

template <int NC>
[[gnu::always_inline]] inline void o_tile_chunk(const OTile& tile, const double* tables,
                                                const double* w, i64 n_components, bool core,
                                                i64 c0, double* x_re, double* x_im,
                                                i64 x_stride) {
    if (core) {
        o_tile_of<true, NC>(tile, tables, w, n_components, c0, x_re, x_im, x_stride);
    } else {
        o_tile_of<false, NC>(tile, tables, w, n_components, c0, x_re, x_im, x_stride);
    }
}

// More than kOChunkComponents components: in chunks of it, each recomputing e(w nu) and the
// quad products (which do not depend on the component), so the bits do not change.
void o_tile(const OTile& tile, const double* tables, const double* w, i64 n_components,
            bool core, double* x_re, double* x_im, i64 x_stride) {
    for (i64 c0 = 0; c0 < n_components; c0 += kOChunkComponents) {
        const i64 rest = n_components - c0;
        double* re = x_re + c0 * x_stride;
        double* im = x_im + c0 * x_stride;
        switch (rest < kOChunkComponents ? rest : kOChunkComponents) {
            case 1:
                o_tile_chunk<1>(tile, tables, w, n_components, core, c0, re, im, x_stride);
                break;
            case 2:
                o_tile_chunk<2>(tile, tables, w, n_components, core, c0, re, im, x_stride);
                break;
            case 3:
                o_tile_chunk<3>(tile, tables, w, n_components, core, c0, re, im, x_stride);
                break;
            default:
                o_tile_chunk<4>(tile, tables, w, n_components, core, c0, re, im, x_stride);
                break;
        }
    }
}

// ---------------------------------------------------------------- the core's test entry

// count <= 4 NC turns by o_core_staged<NC>; the lanes past count compute 0 turns, unused.
template <int NC>
[[gnu::always_inline]] inline void o_core_turns(const double* turns, i64 count,
                                                double* cos_values, double* sin_values) {
    double in[4 * NC], cos_out[4 * NC], sin_out[4 * NC];
    for (int k = 0; k < 4 * NC; ++k) in[k] = k < count ? turns[k] : 0.0;
    BVector t[NC], c[NC], s[NC];
#pragma GCC unroll 4
    for (int i = 0; i < NC; ++i) t[i] = b_at(in + 4 * i);
    o_core_staged<NC>(t, c, s);
#pragma GCC unroll 4
    for (int i = 0; i < NC; ++i) {
        b_at(cos_out + 4 * i) = c[i];
        b_at(sin_out + 4 * i) = s[i];
    }
    for (i64 k = 0; k < count; ++k) {
        cos_values[k] = cos_out[k];
        sin_values[k] = sin_out[k];
    }
}

// Through o_tile's chain counts: kOStagedRecords x kOVectors (two records), then kOVectors
// (one record) for each last group of 1 to kOGroupLanes turns.
void cos_sin_turns_core(const double* turns, i64 count, double* cos_values, double* sin_values) {
    constexpr i64 kStaged = kOStagedRecords * kOGroupLanes;
    i64 k = 0;
    for (; count - k >= kStaged; k += kStaged) {
        o_core_turns<kOStagedRecords * kOVectors>(turns + k, kStaged, cos_values + k,
                                                  sin_values + k);
    }
    for (; k < count; k += kOGroupLanes) {
        const i64 lanes = count - k < kOGroupLanes ? count - k : kOGroupLanes;
        o_core_turns<kOVectors>(turns + k, lanes, cos_values + k, sin_values + k);
    }
}
