// asp=gpu stage 2: the executor of the exact pocketfft port and the setup passes (include/asp_gpu_exec.hpp),
// compiled only into _aspclean_dev_ext. The plans and schedules are pocketfft_plans.hpp's (the ones the test driver,
// tests/unit/kernels/pocketfft_exact_driver.py, runs through CuPy); here they run through the CUDA driver on a slot's
// stream with the table's CUfunction handles, on buffers of the slot: the tables, zero-row spectra and work areas in
// its arena (a bump layout, made again for each pass from its head, which holds the pass's grid tables), the results
// in its named buffers. No device memory is allocated here. Kept between the passes of a slot (its ExecCache, R4, R7):
// the host's plans by length, the arena head's grid tables and zero-row spectrum while the next pass plans the same
// grid, the residual spectrum of a pass on the scales for the next one on the same residual (stamped), and a plane's
// noise sample indices in the noise_idx buffer (stamped); also kept, by their callers: the PSF's spectrum on the box
// grid in the arena for the residual phase's convolutions (box_psf_upload) and the objective's cutout spectra in the
// cutouts buffer. An image goes to a slot and back a few rows at a time (Staging), so the host holds none for a pass.

#include "asp_device.hpp"  // the replay reasons, then asp_gpu_exec.hpp

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pocketfft_plans.hpp"
#include "strict_fp.hpp"  // every unit of the fast modules (test_strict_fp)
#include "work_buffer.hpp"

namespace aspdev {

// ---------------------------------------------------------------------------
// A slot's executor cache (asp_gpu_exec.hpp; R4, R7): the host's plans by (length, real), the grid whose tables and
// zero-row spectrum the arena's head holds (every pass's layout takes its grid's tables first, so a pass that plans
// the grid the last pass on the slot planned finds them there), the zero row's host bytes, and the stamp of the
// noise sample indices in the slot's noise_idx buffer.
// ---------------------------------------------------------------------------
struct ExecCache {
    struct Head {
        std::size_t nx = 0, ny = 0;
        bool forward = false, backward = false;
        bool operator==(const Head& o) const {
            return nx == o.nx && ny == o.ny && forward == o.forward && backward == o.backward;
        }
    };
    std::map<std::pair<std::size_t, bool>, std::shared_ptr<const pocketfft_plans::Plan>> plans;
    bool headValid = false;
    Head head;
    std::vector<double> zeros;     // a zero row: the zero-row spectrum's input (kept: its copy needs no wait)
    std::uint64_t indexStamp = 0;  // the noise sample indices noise_idx holds (0: none)
    // the residual's spectrum F that a pass on the scales left in the arena (R7): valid until another pass uses the
    // arena (FftEngine::upload clears it), with the residual generation it is of and its offset and size
    bool spectrumValid = false;
    std::uint64_t spectrumStamp = 0;
    std::size_t spectrumAt = 0, spectrumBytes = 0;
    astroviper::Buf<double> staging;  // the rows of a transfer (Staging), kept for the next
};

std::shared_ptr<ExecCache> make_exec_cache() { return std::make_shared<ExecCache>(); }

namespace {

namespace pp = pocketfft_plans;
using cudadrv::CUdeviceptr;
using cudadrv::CUfunction;

// ---------------------------------------------------------------------------
// The arena layout: the offsets of the buffers a pass takes, each rounded up to kAlign bytes.
// ---------------------------------------------------------------------------
constexpr std::size_t kAlign = 256;

struct Layout {
    std::size_t bytes = 0;
    std::size_t take(std::size_t n) {
        const std::size_t at = bytes;
        bytes += (std::max<std::size_t>(n, 1) + kAlign - 1) / kAlign * kAlign;
        return at;
    }
};

const std::string kR2cGlobal = pp::row_kernel(true, pp::kRowGlobal);
const std::string kC2rGlobal = pp::row_kernel(false, pp::kRowGlobal);

// The pass kernels of cuda/asp_exact.cu, by name expression (templates instantiated at their values' type).
constexpr const char* kPadPsf = "asp_pad_psf<double>";
constexpr const char* kScaleProduct = "asp_scale_product<double>";
constexpr const char* kScaleThreshold = "asp_scale_threshold<double>";
constexpr const char* kScaleBoxes = "asp_scale_boxes<unsigned char>";
constexpr const char* kWidenFloat = "asp_widen<float>";
constexpr const char* kRowExtrema = "asp_row_extrema<double>";
constexpr const char* kGather = "asp_gather<double>";
constexpr const char* kUpdateProduct = "asp_update_product<double>";
constexpr const char* kApplyFloat = "asp_scale_apply<float>";
constexpr const char* kApplyDouble = "asp_scale_apply<double>";
constexpr const char* kSpectrumMul = "asp_spectrum_mul<double>";
constexpr const char* kBoxCrop = "asp_box_crop<double>";
constexpr const char* kBoxPlace = "asp_box_place<double>";
constexpr const char* kResidualSubFloat = "asp_residual_sub<float>";
constexpr const char* kResidualSubDouble = "asp_residual_sub<double>";
constexpr const char* kObjectiveSpectra = "asp_objective_spectra<double>";

const char* apply_kernel(int elemBytes) { return elemBytes == 4 ? kApplyFloat : kApplyDouble; }
const char* residual_sub_kernel(int elemBytes) { return elemBytes == 4 ? kResidualSubFloat : kResidualSubDouble; }

// The schedule's code `scale` of a launch with the factor fct: whether it multiplies (the header's fct != 1.).
int scale_flag(int scale, double fct) {
    if (scale == pp::kScaleAlways) return 1;
    return (scale == pp::kScaleUnlessOne && fct != 1.0) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// A 2-D transform (aspfft::rfft2_half, irfft2_half) of a [ny][nx] grid: the plans, the schedules of the directions
// asked for (the launches path only), the device tables and their offsets in the layout. Both directions share the
// plans, and so the twiddle tables.
// ---------------------------------------------------------------------------
struct Grid {
    std::size_t nx = 0, ny = 0, hx = 0;
    bool supported = false;
    std::string reason;
    std::shared_ptr<const pp::Plan> rowPlan, columnPlan;  // the slot cache's (R4), or made for this grid
    pp::GridSchedule forward, backward;
    bool hasForward = false, hasBackward = false;
    std::vector<std::int32_t> r2cSteps, c2rSteps;
    std::size_t rowTw = 0, columnTw = 0, r2cStepsAt = 0, c2rStepsAt = 0;
    std::size_t zeroIn = 0, zeroOut = 0;  // forward: a zero row and its spectrum, the row engine's (fct 1)
    std::size_t rowWork = 0, rowWorkBytes = 0;
    std::int64_t residentR2c = 0, residentC2r = 0;
};

// The blocks of a row launch of `lines` lines: one per line in the shared layout, min(lines, resident) in the global
// one (each block loops over its lines; the bits do not depend on the grid).
std::int64_t row_launch_blocks(const pp::RowSchedule& s, std::size_t lines, std::int64_t resident) {
    if (s.layout == pp::kRowShared) return static_cast<std::int64_t>(lines);
    return std::min<std::int64_t>(static_cast<std::int64_t>(lines), resident);
}

// The plan of a length (pocketfft_plans::make_plan), the slot cache's when it has one (R4: the twiddles are made once
// per slot and length; at most kCachedPlans are kept).
constexpr std::size_t kCachedPlans = 512;
std::shared_ptr<const pp::Plan> cached_plan(ExecCache* cache, std::size_t n, bool real) {
    if (cache != nullptr) {
        const auto it = cache->plans.find({n, real});
        if (it != cache->plans.end()) return it->second;
    }
    auto plan = std::make_shared<const pp::Plan>(pp::make_plan(n, real));
    if (cache != nullptr) {
        if (cache->plans.size() >= kCachedPlans) cache->plans.clear();
        cache->plans.emplace(std::make_pair(n, real), plan);
    }
    return plan;
}

// r2cLines and c2rLines: the most lines of a row launch in each direction (the work of the global layout); cache:
// the slot's (its plans), or null.
Grid plan_grid(std::size_t nx, std::size_t ny, bool forward, bool backward, std::size_t r2cLines,
               std::size_t c2rLines, const RowLimits& limits, Layout& layout, ExecCache* cache = nullptr) {
    Grid g;
    g.nx = nx;
    g.ny = ny;
    g.hx = nx / 2 + 1;
    g.hasForward = forward;
    g.hasBackward = backward;
    if (nx < 1 || ny < 1 || nx > static_cast<std::size_t>(INT_MAX / 2) || ny > static_cast<std::size_t>(INT_MAX)) {
        g.reason = "a grid of " + std::to_string(ny) + " x " + std::to_string(nx) + " is off the engine";
        return g;
    }
    try {
        g.rowPlan = cached_plan(cache, nx, true);
        g.columnPlan = cached_plan(cache, ny, false);
        if (forward) g.forward = pp::grid_schedule(*g.rowPlan, *g.columnPlan, true, limits.sharedBytes, false, false);
        if (backward)
            g.backward = pp::grid_schedule(*g.rowPlan, *g.columnPlan, false, limits.sharedBytes, false, false);
    } catch (const std::invalid_argument& e) {
        g.reason = e.what();
        return g;
    }
    const pp::GridSchedule& any = forward ? g.forward : g.backward;
    if (any.path != pp::kGridLaunches) {
        g.reason = any.path == pp::kGridHost ? any.host_reason : "not the launches path";
        return g;
    }
    g.residentR2c = limits.residentR2c;
    g.residentC2r = limits.residentC2r;
    std::size_t workBlocks = 0;
    if (forward) {
        g.r2cSteps = pp::row_step_table(g.forward.rows);
        if (g.forward.rows.layout == pp::kRowGlobal) {
            if (g.residentR2c < 1) {
                g.reason = "the global r2c rows' resident blocks are unknown";
                return g;
            }
            workBlocks = std::max<std::size_t>(
                workBlocks, static_cast<std::size_t>(row_launch_blocks(g.forward.rows, std::max<std::size_t>(r2cLines, 1),
                                                                       g.residentR2c)));
        }
    }
    if (backward) {
        g.c2rSteps = pp::row_step_table(g.backward.rows);
        if (g.backward.rows.layout == pp::kRowGlobal) {
            if (g.residentC2r < 1) {
                g.reason = "the global c2r rows' resident blocks are unknown";
                return g;
            }
            workBlocks = std::max<std::size_t>(
                workBlocks, static_cast<std::size_t>(row_launch_blocks(g.backward.rows, std::max<std::size_t>(c2rLines, 1),
                                                                       g.residentC2r)));
        }
    }
    g.rowTw = layout.take(sizeof(double) * g.rowPlan->table.size());
    g.columnTw = layout.take(sizeof(double) * g.columnPlan->table.size());
    if (forward) {
        g.r2cStepsAt = layout.take(sizeof(std::int32_t) * g.r2cSteps.size());
        g.zeroIn = layout.take(sizeof(double) * nx);
        g.zeroOut = layout.take(16 * g.hx);
    }
    if (backward) g.c2rStepsAt = layout.take(sizeof(std::int32_t) * g.c2rSteps.size());
    if (workBlocks > 0) {
        g.rowWorkBytes = 16 * nx * workBlocks;  // 2 n doubles per block (pocketfft_plans: kRowGlobal)
        g.rowWork = layout.take(g.rowWorkBytes);
    }
    g.supported = true;
    return g;
}

bool uses_work(const Grid& g) {
    return (g.hasForward && g.forward.uses_work) || (g.hasBackward && g.backward.uses_work);
}

// Whether the table has every kernel the grid's launches name, and `more`.
bool kernels_present(const Grid& g, const PassKernels& k, std::initializer_list<const char*> more = {}) {
    for (const char* name : more)
        if (k.get(name) == nullptr) return false;
    auto schedule = [&](const pp::GridSchedule& s) {
        if (k.get(s.rows.kernel) == nullptr) return false;
        for (const pp::ColumnLaunch& l : s.columns.launches)
            if (k.get(l.kernel) == nullptr) return false;
        return true;
    };
    if (g.hasForward && !schedule(g.forward)) return false;
    if (g.hasBackward && !schedule(g.backward)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// aspdev::FftEngine: the 2-D transforms and the line primitives on one slot (its stream, the table's kernels, its arena).
// ---------------------------------------------------------------------------
class FftEngine {
public:
    explicit FftEngine(const ExecSlot& slot) : s_(slot), d_(*slot.driver) {}

    CUdeviceptr at(std::size_t offset) const { return s_.buffers.arena + offset; }

    void check(cudadrv::CUresult result, const std::string& what) const {
        if (result != cudadrv::kSuccess)
            throw DeviceFailure("asp device: " + what + " failed: " + d_.error_name(result));
    }
    void up(CUdeviceptr dst, const void* src, std::size_t bytes, const char* what) const {
        if (bytes == 0) return;
        check(d_.memcpy_htod_async(dst, src, bytes, s_.stream), std::string("cuMemcpyHtoDAsync (") + what + ")");
        if (s_.transfers != nullptr) s_.transfers->upload += static_cast<std::int64_t>(bytes);
    }
    void down(void* dst, CUdeviceptr src, std::size_t bytes, const char* what) const {
        if (bytes == 0) return;
        check(d_.memcpy_dtoh_async(dst, src, bytes, s_.stream), std::string("cuMemcpyDtoHAsync (") + what + ")");
        if (s_.transfers != nullptr) s_.transfers->download += static_cast<std::int64_t>(bytes);
    }
    void sync(const char* what) const {
        check(d_.stream_synchronize(s_.stream), std::string("cuStreamSynchronize (") + what + ")");
    }
    void launch(const std::string& name, std::size_t gridX, std::size_t gridY, unsigned int block, std::size_t shared,
                void** params) const {
        if (gridX == 0 || gridY == 0) return;
        const CUfunction f = s_.kernels->get(name);
        if (f == nullptr) throw DeviceFailure("asp device: the table has no kernel " + name);
        if (gridX > 0x7fffffffu || gridY > 65535u) throw DeviceFailure("asp device: a launch of " + name + " is too large");
        check(d_.launch_kernel(f, static_cast<unsigned int>(gridX), static_cast<unsigned int>(gridY), 1, block, 1, 1,
                               static_cast<unsigned int>(shared), s_.stream, params, nullptr),
              "cuLaunchKernel (" + name + ")");
    }

    // The grid's tables into the arena's head; forward: the zero-row spectrum, the row engine's r2c of one zero row
    // with the rows' fct 1 (D-L6 step 5 (e)). With the slot's cache (R4) nothing is done when the head holds this
    // grid's already (the last pass on the slot planned the same grid; every layout takes them first, at the same
    // offsets), and nothing waits: the stream orders the copies before the launches that read them, and the zero
    // row's host bytes are the cache's (grown after a wait only). Without a cache the zero row is a local, so the
    // pass waits for its copy here. A pass that uses the arena ends a residual spectrum's validity there (R7), but
    // for a pass on the scales that takes it (keepSpectrum).
    void upload(const Grid& g, bool keepSpectrum = false) const {
        ExecCache* c = s_.cache;
        if (c != nullptr && !keepSpectrum) c->spectrumValid = false;
        const ExecCache::Head head{g.nx, g.ny, g.hasForward, g.hasBackward};
        if (c != nullptr && c->headValid && c->head == head) return;
        if (c != nullptr) c->headValid = false;  // until this grid's tables are enqueued
        up(at(g.rowTw), g.rowPlan->table.data(), sizeof(double) * g.rowPlan->table.size(), "the row twiddles");
        up(at(g.columnTw), g.columnPlan->table.data(), sizeof(double) * g.columnPlan->table.size(),
           "the column twiddles");
        if (g.hasBackward)
            up(at(g.c2rStepsAt), g.c2rSteps.data(), sizeof(std::int32_t) * g.c2rSteps.size(), "the c2r steps");
        if (g.hasForward) {
            up(at(g.r2cStepsAt), g.r2cSteps.data(), sizeof(std::int32_t) * g.r2cSteps.size(), "the r2c steps");
            std::vector<double> local;
            std::vector<double>& zeros = c != nullptr ? c->zeros : local;
            if (zeros.size() < g.nx) {
                if (!zeros.empty()) sync("the zero row's growth");  // an earlier copy may still read its bytes
                zeros.assign(g.nx, 0.0);
            }
            up(at(g.zeroIn), zeros.data(), sizeof(double) * g.nx, "a zero row");
            r2c_rows(g, at(g.zeroIn), at(g.zeroOut), 1, 1.0, 0, 0);
            if (c == nullptr) sync("the zero-row spectrum");  // `zeros` is read before it goes
        }
        if (c != nullptr) {
            c->head = head;
            c->headValid = true;
        }
    }

    // pocketfft::r2c of `lines` rows of g.nx (in: [lines][nx] float64, out: [lines][hx] complex128) with fct; skip
    // (lines flags, 0: none) marks the rows of +0, which get the zero-row spectrum `zero` instead of a transform.
    std::int64_t r2c_rows(const Grid& g, CUdeviceptr in, CUdeviceptr out, std::size_t lines, double fct,
                          CUdeviceptr skip, CUdeviceptr zero) const {
        const pp::RowSchedule& s = g.forward.rows;
        const std::int64_t blocks = row_launch_blocks(s, lines, g.residentR2c);
        if (lines == 0) return 0;
        CUdeviceptr work = 0;
        if (s.layout == pp::kRowGlobal) {
            if (16 * g.nx * static_cast<std::size_t>(blocks) > g.rowWorkBytes)
                throw DeviceFailure("asp device: the rows' work area is too small");
            work = at(g.rowWork);
        }
        CUdeviceptr tw = at(g.rowTw), steps = at(g.r2cStepsAt);
        int nsteps = static_cast<int>(s.steps.size()), n = static_cast<int>(g.nx), L = static_cast<int>(lines);
        int result = s.result, flag = scale_flag(s.scale, fct);
        double f = fct;
        void* params[] = {&in, &out, &tw, &steps, &nsteps, &n, &L, &result, &f, &flag, &work, &skip, &zero};
        launch(s.kernel, static_cast<std::size_t>(blocks), 1, static_cast<unsigned int>(s.threads), s.shared_bytes,
               params);
        return blocks;
    }

    // pocketfft::c2r of `lines` half spectra (in: [lines][hx] complex128) to rows of g.nx (out: [lines][nx]).
    std::int64_t c2r_rows(const Grid& g, CUdeviceptr in, CUdeviceptr out, std::size_t lines, double fct) const {
        const pp::RowSchedule& s = g.backward.rows;
        const std::int64_t blocks = row_launch_blocks(s, lines, g.residentC2r);
        if (lines == 0) return 0;
        CUdeviceptr work = 0;
        if (s.layout == pp::kRowGlobal) {
            if (16 * g.nx * static_cast<std::size_t>(blocks) > g.rowWorkBytes)
                throw DeviceFailure("asp device: the rows' work area is too small");
            work = at(g.rowWork);
        }
        CUdeviceptr tw = at(g.rowTw), steps = at(g.c2rStepsAt);
        int nsteps = static_cast<int>(s.steps.size()), n = static_cast<int>(g.nx), L = static_cast<int>(lines);
        int result = s.result, flag = scale_flag(s.scale, fct);
        double f = fct;
        void* params[] = {&in, &out, &tw, &steps, &nsteps, &n, &L, &result, &f, &flag, &work};
        launch(s.kernel, static_cast<std::size_t>(blocks), 1, static_cast<unsigned int>(s.threads), s.shared_bytes,
               params);
        return blocks;
    }

    // cfftp::pass_all along the m columns of [n][m] complex128 arrays (a column schedule: in place or out of place,
    // forward or backward), each launch on the buffers buffers[src[j]] -> buffers[dst[j]].
    void columns(const Grid& g, const pp::ColumnSchedule& c, const CUdeviceptr* buffers, const std::vector<int>& src,
                 const std::vector<int>& dst, std::size_t m, double fct) const {
        if (m == 0) return;
        for (std::size_t j = 0; j < c.launches.size(); ++j) {
            const pp::ColumnLaunch& l = c.launches[j];
            CUdeviceptr a = buffers[src[j]], b = buffers[dst[j]];
            int flag = scale_flag(l.scale, fct);
            double f = fct;
            const std::size_t total = m * l.items;
            const std::size_t grid = (total + kExecThreads - 1) / kExecThreads;
            if (l.factor >= g.columnPlan->factors.size()) {  // the final step
                long long count = static_cast<long long>(total);
                void* params[] = {&a, &b, &count, &f, &flag};
                launch(l.kernel, grid, 1, kExecThreads, 0, params);
            } else {
                CUdeviceptr wa = at(g.columnTw) + 16 * l.tw;
                int ido = static_cast<int>(l.ido), l1 = static_cast<int>(l.l1), mm = static_cast<int>(m);
                void* params[] = {&a, &b, &wa, &ido, &l1, &mm, &f, &flag};
                launch(l.kernel, grid, 1, kExecThreads, 0, params);
            }
        }
    }

    // aspfft::rfft2_half of image ([ny][nx] float64, read only) into spectrum ([ny][hx]); work: a second half
    // spectrum (g.forward.uses_work); skip: ny flags of rows of +0 (0: none). Returns the row launch's blocks.
    std::int64_t rfft2_half(const Grid& g, CUdeviceptr image, CUdeviceptr spectrum, CUdeviceptr work,
                            CUdeviceptr skip) const {
        const pp::GridSchedule& f = g.forward;
        const CUdeviceptr buffers[3] = {image, spectrum, work};
        const std::int64_t blocks =
            r2c_rows(g, image, buffers[f.rows_dst], g.ny, 1.0, skip, skip != 0 ? at(g.zeroOut) : 0);
        columns(g, f.columns, buffers, f.column_src, f.column_dst, g.hx, 1.0);
        return blocks;
    }

    // aspfft::irfft2_half of spectrum ([ny][hx], clobbered: the caller does not read it after) into out, the rows
    // [r0, r1) ([r1 - r0][nx] float64); work as rfft2_half's. Returns the row launch's blocks.
    std::int64_t irfft2_half(const Grid& g, CUdeviceptr spectrum, CUdeviceptr out, CUdeviceptr work, std::size_t r0,
                             std::size_t r1) const {
        const pp::GridSchedule& b = g.backward;
        const CUdeviceptr buffers[3] = {out, spectrum, work};
        columns(g, b.columns, buffers, b.column_src, b.column_dst, g.hx, 1.0);
        return c2r_rows(g, buffers[b.rows_src] + 16 * g.hx * r0, out, r1 - r0, b.row_fct);
    }

private:
    const ExecSlot& s_;
    const cudadrv::Driver& d_;
};

// ---------------------------------------------------------------------------
// The passes' layouts.
// ---------------------------------------------------------------------------
struct PsfLayout {
    Layout layout;
    Grid grid;
    std::size_t psfd = 0, image = 0, work = 0, skip = 0;
    std::size_t xfrBytes = 0;  // the psf_xfr buffer: 16 hp py
};

PsfLayout plan_psf(int nx, int ny, int padNx, int padNy, const RowLimits& limits, ExecCache* cache = nullptr) {
    PsfLayout p;
    p.grid = plan_grid(static_cast<std::size_t>(padNx), static_cast<std::size_t>(padNy), true, false,
                       static_cast<std::size_t>(padNy), 0, limits, p.layout, cache);
    if (!p.grid.supported) return p;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t padded = static_cast<std::size_t>(padNx) * static_cast<std::size_t>(padNy);
    p.xfrBytes = 16 * p.grid.hx * p.grid.ny;
    p.psfd = p.layout.take(sizeof(double) * n);
    p.image = p.layout.take(sizeof(double) * padded);
    if (uses_work(p.grid)) p.work = p.layout.take(p.xfrBytes);
    p.skip = p.layout.take(static_cast<std::size_t>(padNy));
    return p;
}

struct MasksLayout {
    Layout layout;
    Grid grid;
    std::size_t real = 0, F = 0, P = 0, work = 0, mask0 = 0, skip = 0, X = 0, Y = 0, rects = 0, boxes = 0;
    std::size_t masksBytes = 0;  // the scale_masks buffer: (scales - 1) N
};

constexpr int kRects = 4;  // zeroBox's boxes per scale

MasksLayout plan_masks(int nx, int ny, int scales, int rows, const RowLimits& limits, ExecCache* cache = nullptr) {
    MasksLayout m;
    m.grid = plan_grid(static_cast<std::size_t>(nx), static_cast<std::size_t>(ny), true, true,
                       static_cast<std::size_t>(ny), static_cast<std::size_t>(std::max(rows, 1)), limits, m.layout,
                       cache);
    if (!m.grid.supported) return m;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t spectrum = 16 * m.grid.hx * m.grid.ny;
    const std::size_t s1 = static_cast<std::size_t>(std::max(scales - 1, 0));
    m.masksBytes = s1 * n;
    m.real = m.layout.take(sizeof(double) * n);  // the mask's rows in, then the inverse's rows out
    m.F = m.layout.take(spectrum);
    m.P = m.layout.take(spectrum);
    if (uses_work(m.grid)) m.work = m.layout.take(spectrum);
    m.mask0 = m.layout.take(n);
    m.skip = m.layout.take(static_cast<std::size_t>(ny));
    m.X = m.layout.take(16 * m.grid.hx * s1);
    m.Y = m.layout.take(16 * m.grid.ny * s1);
    m.rects = m.layout.take(sizeof(std::int32_t) * 4 * kRects * s1);
    m.boxes = m.layout.take(sizeof(std::int32_t) * 4 * s1);
    return m;
}

// The passes on the residual's convolutions with the scales ("search", "noise"): the image grid's forward and
// backward plans, double(residual) (the slot's residual for float64; widened into `real` for float32), the search
// spectrum F, the product P, the work spectrum, the inverse's rows (`out`, maxRows rows), the scales' 1-D spectra, and
// the consumer's buffers: the search's row extrema (resultRows of 48 bytes) or the noise's sample values (their indices
// are in the slot's noise_idx buffer).
struct ScalesLayout {
    Layout layout;
    Grid grid;
    std::size_t real = 0, F = 0, P = 0, work = 0, out = 0, X = 0, Y = 0, results = 0, vals = 0;
};

ScalesLayout plan_scales(int nx, int ny, int scales, int maxRows, int elemBytes, std::size_t resultRows,
                         std::size_t samples, const RowLimits& limits, ExecCache* cache = nullptr) {
    ScalesLayout m;
    const std::size_t rows = static_cast<std::size_t>(std::max(maxRows, 1));
    // the rows' work for ny inverse lines whatever maxRows is (as the fits size it): the same layout up to `out` for
    // every pass on the scales of a plane, so that the spectrum F one leaves is where the next looks for it (R7)
    m.grid = plan_grid(static_cast<std::size_t>(nx), static_cast<std::size_t>(ny), true, true,
                       static_cast<std::size_t>(ny), static_cast<std::size_t>(ny), limits, m.layout, cache);
    if (!m.grid.supported) return m;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t spectrum = 16 * m.grid.hx * m.grid.ny;
    const std::size_t s1 = static_cast<std::size_t>(std::max(scales - 1, 0));
    if (elemBytes != 8) m.real = m.layout.take(sizeof(double) * n);
    m.F = m.layout.take(spectrum);
    m.P = m.layout.take(spectrum);
    if (uses_work(m.grid)) m.work = m.layout.take(spectrum);
    m.out = m.layout.take(sizeof(double) * static_cast<std::size_t>(nx) * rows);
    m.X = m.layout.take(16 * m.grid.hx * s1);
    m.Y = m.layout.take(16 * m.grid.ny * s1);
    if (resultRows > 0) m.results = m.layout.take(sizeof(RowExtremaWords) * resultRows);
    if (samples > 0) m.vals = m.layout.take(sizeof(double) * samples);  // the indices: the slot's noise_idx (R4)
    return m;
}

// The scale update's: the padded grid's backward plan (the rows j < ny), the product P, the work spectrum, the
// inverse's rows (ny rows of padNx), and the 1-D inputs X (padNx/2 + 1), ay (padNy), gy (ny) and rx (nx).
struct UpdateLayout {
    Layout layout;
    Grid grid;
    std::size_t P = 0, work = 0, out = 0, X = 0, ay = 0, gy = 0, rx = 0;
    std::size_t xfrBytes = 0;  // the psf_xfr buffer it reads: 16 hp py
};

UpdateLayout plan_update(int nx, int ny, int padNx, int padNy, const RowLimits& limits, ExecCache* cache = nullptr) {
    UpdateLayout u;
    u.grid = plan_grid(static_cast<std::size_t>(padNx), static_cast<std::size_t>(padNy), false, true, 0,
                       static_cast<std::size_t>(std::max(ny, 1)), limits, u.layout, cache);
    if (!u.grid.supported) return u;
    const std::size_t spectrum = 16 * u.grid.hx * u.grid.ny;
    u.xfrBytes = spectrum;
    u.P = u.layout.take(spectrum);
    if (uses_work(u.grid)) u.work = u.layout.take(spectrum);
    u.out = u.layout.take(sizeof(double) * static_cast<std::size_t>(padNx) * static_cast<std::size_t>(ny));
    u.X = u.layout.take(16 * u.grid.hx);
    u.ay = u.layout.take(16 * u.grid.ny);
    u.gy = u.layout.take(sizeof(double) * static_cast<std::size_t>(ny));
    u.rx = u.layout.take(sizeof(double) * static_cast<std::size_t>(nx));
    return u;
}

// The residual phase's box convolution: the box grid's plans (r2c ly lines, c2r by lines), the cutout spectrum Pp,
// the grid image (its by rows: the r2c reads no flagged row), the spectrum F (the product in place), the work
// spectrum, the inverse's rows (by of lx), the flags, the input and output vectors (bx by each). The layout depends
// only on (bx, by, lx, ly), so Pp's offset is the same for every call of a phase.
struct BoxLayout {
    Layout layout;
    Grid grid;
    std::size_t psf = 0, image = 0, F = 0, work = 0, out = 0, skip = 0, vin = 0, vout = 0;
    std::size_t psfBytes = 0;
};

BoxLayout plan_box(int bx, int by, int lx, int ly, const RowLimits& limits, ExecCache* cache = nullptr) {
    BoxLayout b;
    if (bx < 1 || by < 1 || lx < bx || ly < by) {
        b.grid.reason = "not a box grid";
        return b;
    }
    b.grid = plan_grid(static_cast<std::size_t>(lx), static_cast<std::size_t>(ly), true, true,
                       static_cast<std::size_t>(ly), static_cast<std::size_t>(by), limits, b.layout, cache);
    if (!b.grid.supported) return b;
    const std::size_t spectrum = 16 * b.grid.hx * b.grid.ny;
    const std::size_t nb = static_cast<std::size_t>(bx) * static_cast<std::size_t>(by);
    b.psfBytes = spectrum;
    b.psf = b.layout.take(spectrum);
    b.image = b.layout.take(sizeof(double) * static_cast<std::size_t>(lx) * static_cast<std::size_t>(by));
    b.F = b.layout.take(spectrum);
    if (uses_work(b.grid)) b.work = b.layout.take(spectrum);
    b.out = b.layout.take(sizeof(double) * static_cast<std::size_t>(lx) * static_cast<std::size_t>(by));
    b.skip = b.layout.take(static_cast<std::size_t>(ly));
    b.vin = b.layout.take(sizeof(double) * nb);
    b.vout = b.layout.take(sizeof(double) * nb);
    return b;
}


// The write-back's padded convolution: the padded grid's plans (r2c padNy lines, c2r ny lines), the grid image (rows
// < ny of padNx: the r2c reads rows [j0, j0 + by) only), F, the work spectrum, the inverse's rows (ny of padNx), the
// flags, acc.
struct PaddedLayout {
    Layout layout;
    Grid grid;
    std::size_t image = 0, F = 0, work = 0, out = 0, skip = 0, acc = 0;
    std::size_t xfrBytes = 0;
};

PaddedLayout plan_padded(int nx, int ny, int padNx, int padNy, std::size_t nb, const RowLimits& limits,
                         ExecCache* cache = nullptr) {
    PaddedLayout p;
    p.grid = plan_grid(static_cast<std::size_t>(padNx), static_cast<std::size_t>(padNy), true, true,
                       static_cast<std::size_t>(padNy), static_cast<std::size_t>(std::max(ny, 1)), limits, p.layout,
                       cache);
    if (!p.grid.supported) return p;
    const std::size_t spectrum = 16 * p.grid.hx * p.grid.ny;
    const std::size_t rows = sizeof(double) * static_cast<std::size_t>(padNx) * static_cast<std::size_t>(ny);
    p.xfrBytes = spectrum;
    p.image = p.layout.take(rows);
    p.F = p.layout.take(spectrum);
    if (uses_work(p.grid)) p.work = p.layout.take(spectrum);
    p.out = p.layout.take(rows);
    p.skip = p.layout.take(static_cast<std::size_t>(padNy));
    p.acc = p.layout.take(sizeof(double) * std::max<std::size_t>(nb, 1));
    return p;
}


// An objective evaluation's transforms: the grid's backward plans (c2r nr lines), SA and SD, the work spectrum, the
// inverse's rows (nr of lx, one spectrum at a time), the 1-D spectra Gx, Hx (lx/2 + 1) and Gy, Hy (ly), CA and CD.
struct ObjectiveLayout {
    Layout layout;
    Grid grid;
    std::size_t SA = 0, SD = 0, work = 0, out = 0, Gx = 0, Hx = 0, Gy = 0, Hy = 0, CA = 0, CD = 0;
};

ObjectiveLayout plan_objective(int lx, int ly, int nr, int nc, const RowLimits& limits, ExecCache* cache = nullptr) {
    ObjectiveLayout o;
    if (lx < 1 || ly < 1 || nr < 1 || nc < 1 || nr > ly || nc > lx) {
        o.grid.reason = "not an objective grid";
        return o;
    }
    o.grid = plan_grid(static_cast<std::size_t>(lx), static_cast<std::size_t>(ly), false, true, 0,
                       static_cast<std::size_t>(nr), limits, o.layout, cache);
    if (!o.grid.supported) return o;
    const std::size_t spectrum = 16 * o.grid.hx * o.grid.ny;
    o.SA = o.layout.take(spectrum);
    o.SD = o.layout.take(spectrum);
    if (uses_work(o.grid)) o.work = o.layout.take(spectrum);
    o.out = o.layout.take(sizeof(double) * static_cast<std::size_t>(lx) * static_cast<std::size_t>(nr));
    o.Gx = o.layout.take(16 * o.grid.hx);
    o.Hx = o.layout.take(16 * o.grid.hx);
    o.Gy = o.layout.take(16 * o.grid.ny);
    o.Hy = o.layout.take(16 * o.grid.ny);
    const std::size_t box = sizeof(double) * static_cast<std::size_t>(nr) * static_cast<std::size_t>(nc);
    o.CA = o.layout.take(box);
    o.CD = o.layout.take(box);
    return o;
}


// verify_box of asp_clean_fast.cpp on (b0, b1, t0, t1): the box clamped to the plane.
std::array<std::int32_t, 4> verified_box(int b0, int b1, int t0, int t1, int nx, int ny) {
    b0 = std::max(0, std::min(b0, nx - 1));
    b1 = std::max(0, std::min(b1, ny - 1));
    t0 = std::max(b0, std::min(t0, nx - 1));
    t1 = std::max(b1, std::min(t1, ny - 1));
    return {b0, b1, t0, t1};
}

}  // namespace

// ---------------------------------------------------------------------------
// Public helpers.
// ---------------------------------------------------------------------------
std::vector<std::string> pass_kernel_names() {
    return {kPadPsf,      kScaleProduct, kScaleThreshold,   kScaleBoxes,       kWidenFloat,
            kRowExtrema,  kGather,       kUpdateProduct,    kApplyFloat,       kApplyDouble,
            kSpectrumMul, kBoxCrop,      kBoxPlace,         kResidualSubFloat, kResidualSubDouble,
            kObjectiveSpectra};
}

std::size_t noise_samples_bound(std::size_t n) {
    const std::size_t stride = std::max<std::size_t>(1, n / 400000);
    return (n + stride - 1) / stride;
}

RowLimits row_limits(const PassKernels& kernels) {
    return RowLimits{kernels.rowSharedBytes, kernels.resident(kR2cGlobal), kernels.resident(kC2rGlobal)};
}

int good_fft_size(int n) {
    return static_cast<int>(pocketfft::detail::util::good_size_cmplx(static_cast<std::size_t>(std::max(n, 1))));
}

int padded_size(int n) { return good_fft_size((3 * n + 1) / 2); }

int box_grid_size(int n) { return good_fft_size(2 * n - 1); }

bool pass_grid_supported(Pass pass, int nx, int ny, std::string* reason) {
    const RowLimits any{pp::kRowSharedBytes, 1, 1};
    Layout layout;
    // the padded grid's plans (psf forward, scale_update backward) and the image's (both directions) are each one
    // pair of 1-D plans: a direction is supported where the other is
    const int gx = pass == Pass::kResidualPhase ? box_grid_size(nx) : nx;
    const int gy = pass == Pass::kResidualPhase ? box_grid_size(ny) : ny;
    const Grid g = padded_pass(pass)
                       ? plan_grid(static_cast<std::size_t>(padded_size(nx)), static_cast<std::size_t>(padded_size(ny)),
                                   true, false, 1, 0, any, layout)
                       : plan_grid(static_cast<std::size_t>(gx), static_cast<std::size_t>(gy), true, true, 1, 1, any,
                                   layout);
    if (reason != nullptr) *reason = g.reason;
    return g.supported;
}

Stage2Sizes stage2_sizes(int nx, int ny, const std::vector<Pass>& passes, const RowLimits& limits, int elemBytes,
                         int boxRows, int boxCols) {
    Stage2Sizes z;
    const int bh = boxRows > 0 ? std::min(boxRows, ny) : ny, bw = boxCols > 0 ? std::min(boxCols, nx) : nx;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t s1 = static_cast<std::size_t>(kMaxScales - 1);
    for (const Pass p : passes) {
        if (p == Pass::kPsf) {
            const PsfLayout l = plan_psf(nx, ny, padded_size(nx), padded_size(ny), limits);
            if (!l.grid.supported) continue;
            z.psfXfr = l.xfrBytes;
            z.arena = std::max(z.arena, l.layout.bytes);
        } else if (p == Pass::kMasks) {
            const MasksLayout l = plan_masks(nx, ny, kMaxScales, ny, limits);
            if (!l.grid.supported) continue;
            z.scaleMasks = l.masksBytes;
            z.arena = std::max(z.arena, l.layout.bytes);
        } else if (p == Pass::kSearch || p == Pass::kNoise) {
            const bool search = p == Pass::kSearch;
            const ScalesLayout l = plan_scales(nx, ny, kMaxScales, ny, elemBytes, search ? s1 * ny : 0,
                                               search ? 0 : s1 * noise_samples_bound(n), limits);
            if (!l.grid.supported) continue;
            if (search) z.scaleMasks = s1 * n;  // the scale masks it reads (the host's, uploaded, when masks is not placed)
            else z.noiseIdx = sizeof(std::int64_t) * s1 * noise_samples_bound(n);  // the sample indices (R4)
            z.arena = std::max(z.arena, l.layout.bytes);
        } else if (p == Pass::kScaleUpdate) {
            const UpdateLayout l = plan_update(nx, ny, padded_size(nx), padded_size(ny), limits);
            if (!l.grid.supported) continue;
            z.model = static_cast<std::size_t>(elemBytes) * n;
            z.psfXfr = l.xfrBytes;  // the padded PSF spectrum it reads (the host's, uploaded, when psf is not placed)
            z.arena = std::max(z.arena, l.layout.bytes);
        } else if (p == Pass::kResidualPhase) {
            const BoxLayout l = plan_box(bw, bh, box_grid_size(bw), box_grid_size(bh), limits);
            if (!l.grid.supported) continue;
            z.arena = std::max(z.arena, l.layout.bytes);
        } else if (p == Pass::kPaddedConvolve) {
            const std::size_t nb = static_cast<std::size_t>(bw) * static_cast<std::size_t>(bh);
            const PaddedLayout l = plan_padded(nx, ny, padded_size(nx), padded_size(ny), nb, limits);
            if (!l.grid.supported) continue;
            z.psfXfr = l.xfrBytes;  // the padded PSF spectrum it reads (the host's, uploaded, when psf is not placed)
            z.arena = std::max(z.arena, l.layout.bytes);
        } else if (p == Pass::kObjective) {
            // the largest grid of an evaluation: the padded branch's (the rows and columns it reads lie on the image)
            const int px = padded_size(nx), py = padded_size(ny);
            const ObjectiveLayout l = plan_objective(px, py, ny, nx, limits);
            if (!l.grid.supported) continue;
            z.psfXfr = 16 * l.grid.hx * l.grid.ny;  // the padded branch's spectrum
            z.cutouts = 16 * l.grid.hx * l.grid.ny;  // the cutout spectra's cache (DESIGN §10: capped at 16 hp py)
            z.arena = std::max(z.arena, l.layout.bytes);
        }
    }
    return z;
}

namespace {

// The rows of a transfer on the host: the slot cache's buffer, which stays for the next transfer, or its own.
class Staging {
public:
    explicit Staging(const ExecSlot& slot) : buffer_(slot.cache != nullptr ? slot.cache->staging : own_) {}
    // f(), a pass's callback, its seconds counted (Transfers::host_s).
    template <typename F>
    static void on_host(const ExecSlot& slot, F f) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        if (slot.transfers != nullptr)
            slot.transfers->host_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    // move(j0, j1, values) for the rows [0, rows) of rowBytes each in their order, as many at a time as kStagingBytes
    // hold, one at least.
    template <typename V, typename Move>
    void each(int rows, std::size_t rowBytes, Move move) {
        const int block = static_cast<int>(std::clamp<std::size_t>(kStagingBytes / std::max<std::size_t>(rowBytes, 1), 1,
                                                                   static_cast<std::size_t>(std::max(rows, 1))));
        buffer_.resize((rowBytes * static_cast<std::size_t>(block) + sizeof(double) - 1) / sizeof(double));
        for (int j0 = 0; j0 < rows; j0 += block)
            move(j0, std::min(rows, j0 + block), reinterpret_cast<V*>(buffer_.data()));
    }

private:
    astroviper::Buf<double> own_;
    astroviper::Buf<double>& buffer_;
};

}  // namespace

void upload_rows(const ExecSlot& slot, CUdeviceptr dst, int rows, int cols, const LoadRows& load, const char* what) {
    const FftEngine e(slot);
    const std::size_t row = sizeof(double) * static_cast<std::size_t>(cols);
    Staging(slot).each<double>(rows, row, [&](int j0, int j1, double* values) {
        Staging::on_host(slot, [&] { load(j0, j1, values); });
        e.up(dst + row * static_cast<std::size_t>(j0), values, row * static_cast<std::size_t>(j1 - j0), what);
        e.sync(what);  // the copy has read the rows
    });
}

void upload_mask(const ExecSlot& slot, CUdeviceptr dst, int rows, int cols, int s, const LoadMaskRows& load,
                 const char* what) {
    const FftEngine e(slot);
    const std::size_t row = static_cast<std::size_t>(cols);
    Staging(slot).each<unsigned char>(rows, row, [&](int j0, int j1, unsigned char* bytes) {
        Staging::on_host(slot, [&] { load(s, j0, j1, bytes); });
        e.up(dst + row * static_cast<std::size_t>(j0), bytes, row * static_cast<std::size_t>(j1 - j0), what);
        e.sync(what);
    });
}

// ---------------------------------------------------------------------------
// "psf"
// ---------------------------------------------------------------------------
bool psf_pass(const ExecSlot& slot, const LoadRows& psf, int nx, int ny, int padNx, int padNy) {
    const PsfLayout p = plan_psf(nx, ny, padNx, padNy, row_limits(*slot.kernels), slot.cache);
    if (!p.grid.supported || !kernels_present(p.grid, *slot.kernels, {kPadPsf})) return false;
    const Stage2Buffers& b = slot.buffers;
    if (b.psfXfr == 0 || b.psfXfrBytes < p.xfrBytes || b.arena == 0 || b.arenaBytes < p.layout.bytes) return false;
    const FftEngine e(slot);
    e.upload(p.grid);
    upload_rows(slot, e.at(p.psfd), ny, nx, psf, "the PSF");
    // grid row pj = (j - ny/2) mod padNy holds PSF row j; the others are +0 (skipped)
    std::vector<unsigned char> skip(static_cast<std::size_t>(padNy), 1);
    for (int j = 0; j < ny; ++j) skip[static_cast<std::size_t>(((j - ny / 2) % padNy + padNy) % padNy)] = 0;
    e.up(e.at(p.skip), skip.data(), skip.size(), "the PSF's zero rows");
    CUdeviceptr src = e.at(p.psfd), image = e.at(p.image);
    int inx = nx, iny = ny, ipx = padNx, ipy = padNy;
    void* params[] = {&src, &inx, &iny, &image, &ipx, &ipy};
    const std::size_t rows = static_cast<std::size_t>(padNx) * static_cast<std::size_t>(ny);
    e.launch(kPadPsf, (rows + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    e.rfft2_half(p.grid, image, b.psfXfr, uses_work(p.grid) ? e.at(p.work) : 0, e.at(p.skip));
    e.sync("the psf pass");
    return true;
}

void psf_download(const ExecSlot& slot, int padNx, int padNy, void* out) {
    const FftEngine e(slot);
    const std::size_t bytes = 16 * (static_cast<std::size_t>(padNx) / 2 + 1) * static_cast<std::size_t>(padNy);
    if (slot.buffers.psfXfr == 0 || slot.buffers.psfXfrBytes < bytes)
        throw DeviceFailure("asp device: the slot holds no padded PSF spectrum");
    e.down(out, slot.buffers.psfXfr, bytes, "the padded PSF spectrum");
    e.sync("the padded PSF spectrum's download");
}

// ---------------------------------------------------------------------------
// "masks"
// ---------------------------------------------------------------------------
namespace {

// The masks pass's layout on the slot, or null when it does not run there.
bool masks_layout(const ExecSlot& slot, int nx, int ny, int scales, int rows, MasksLayout& m) {
    if (scales < 2 || scales > kMaxScales || nx < 1 || ny < 1 || rows < 1 || rows > ny) return false;
    m = plan_masks(nx, ny, scales, rows, row_limits(*slot.kernels), slot.cache);
    if (!m.grid.supported ||
        !kernels_present(m.grid, *slot.kernels, {kScaleProduct, kScaleThreshold, kScaleBoxes}))
        return false;
    const Stage2Buffers& b = slot.buffers;
    return b.scaleMasks != 0 && b.scaleMasksBytes >= m.masksBytes && b.arena != 0 && b.arenaBytes >= m.layout.bytes;
}

}  // namespace

bool masks_fit(const ExecSlot& slot, int nx, int ny, int scales, int rows) {
    MasksLayout m;
    return masks_layout(slot, nx, ny, scales, rows, m);
}

bool masks_pass(const ExecSlot& slot, const MaskInputs& in, std::vector<std::array<int, 4>>& boxes) {
    const int rows = in.trc1 - in.blc1 + 1;
    if (in.blc1 < 0 || in.trc1 >= in.ny || in.blc0 < 0 || in.trc0 >= in.nx || in.trc0 < in.blc0) return false;
    MasksLayout m;
    if (!masks_layout(slot, in.nx, in.ny, in.scales, rows, m)) return false;
    const Stage2Buffers& b = slot.buffers;
    const std::size_t nx = static_cast<std::size_t>(in.nx), ny = static_cast<std::size_t>(in.ny), n = nx * ny;
    const std::size_t hx = m.grid.hx;
    const int S = in.scales;
    for (int s = 1; s < S; ++s)
        if (in.X[s].size() != hx || in.Y[s].size() != ny) return false;  // not the 1-D spectra of this grid
    const FftEngine e(slot);
    e.upload(m.grid);
    // with the rows of the mask that are all +0 (their bits), whose spectrum is the zero row's
    std::vector<unsigned char> skip(ny, 1);
    upload_rows(slot, e.at(m.real), in.ny, in.nx, [&](int j0, int j1, double* rows) {
        in.mask(j0, j1, rows);
        for (int j = j0; j < j1; ++j) {
            const double* row = rows + static_cast<std::size_t>(j - j0) * nx;
            skip[static_cast<std::size_t>(j)] = std::all_of(row, row + nx, [](double v) { return v == 0.0 && !std::signbit(v); });
        }
    }, "the mask");
    e.up(e.at(m.skip), skip.data(), ny, "the mask's zero rows");
    e.up(e.at(m.mask0), in.mask0, n, "the scale-0 mask");
    std::vector<std::complex<double>> X(hx * static_cast<std::size_t>(S - 1)), Y(ny * static_cast<std::size_t>(S - 1));
    std::vector<std::int32_t> rects(4 * kRects * static_cast<std::size_t>(S - 1), 0), init(4 * static_cast<std::size_t>(S - 1));
    std::vector<int> nrects(static_cast<std::size_t>(S), 0);
    for (int s = 1; s < S; ++s) {
        const std::size_t q = static_cast<std::size_t>(s - 1);
        std::copy(in.X[s].begin(), in.X[s].end(), X.begin() + static_cast<std::ptrdiff_t>(q * hx));
        std::copy(in.Y[s].begin(), in.Y[s].end(), Y.begin() + static_cast<std::ptrdiff_t>(q * ny));
        const int border = in.border[s];
        if (border > 0) {  // setInitScaleMasks' zeroBox calls, in its order
            const std::array<std::int32_t, 4> r[kRects] = {
                verified_box(0, 0, in.nx - 1, border, in.nx, in.ny),
                verified_box(0, in.ny - border - 1, in.nx - 1, in.ny - 1, in.nx, in.ny),
                verified_box(0, border, border, in.ny - border - 1, in.nx, in.ny),
                verified_box(in.nx - border - 1, border, in.nx - 1, in.ny - border - 1, in.nx, in.ny)};
            for (int k = 0; k < kRects; ++k)
                std::copy(r[k].begin(), r[k].end(), rects.begin() + static_cast<std::ptrdiff_t>((q * kRects + k) * 4));
            nrects[static_cast<std::size_t>(s)] = kRects;
        }
        init[4 * q] = in.nx;  // the fast's Box{nx, ny, -1, -1}
        init[4 * q + 1] = in.ny;
        init[4 * q + 2] = -1;
        init[4 * q + 3] = -1;
    }
    e.up(e.at(m.X), X.data(), sizeof(std::complex<double>) * X.size(), "the scales' x spectra");
    e.up(e.at(m.Y), Y.data(), sizeof(std::complex<double>) * Y.size(), "the scales' y spectra");
    e.up(e.at(m.rects), rects.data(), sizeof(std::int32_t) * rects.size(), "the borders");
    e.up(e.at(m.boxes), init.data(), sizeof(std::int32_t) * init.size(), "the boxes");
    const CUdeviceptr F = e.at(m.F), P = e.at(m.P), real = e.at(m.real);
    const CUdeviceptr work = uses_work(m.grid) ? e.at(m.work) : 0;
    e.rfft2_half(m.grid, real, F, work, e.at(m.skip));
    for (int s = 1; s < S; ++s) {
        const std::size_t q = static_cast<std::size_t>(s - 1);
        {  // P = mul(F[ky][kx], mul(X_s[kx], Y_s[ky]))
            CUdeviceptr f = F, x = e.at(m.X) + 16 * hx * q, y = e.at(m.Y) + 16 * ny * q, p = P;
            int ihx = static_cast<int>(hx), iny = in.ny;
            void* params[] = {&f, &x, &y, &p, &ihx, &iny};
            e.launch(kScaleProduct, (hx * ny + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
        }
        e.irfft2_half(m.grid, P, real, work, static_cast<std::size_t>(in.blc1), static_cast<std::size_t>(in.trc1) + 1);
        {  // the threshold, the borders
            CUdeviceptr r = real, m0 = e.at(m.mask0), rc = e.at(m.rects) + sizeof(std::int32_t) * 4 * kRects * q;
            CUdeviceptr out = b.scaleMasks + n * q;
            int inx = in.nx, iny = in.ny, r0 = in.blc1, r1 = in.trc1 + 1, nr = nrects[static_cast<std::size_t>(s)];
            double sum = in.scaleSum[s], least = in.least;
            void* params[] = {&r, &inx, &iny, &r0, &r1, &sum, &least, &m0, &rc, &nr, &out};
            e.launch(kScaleThreshold, (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
        }
        {  // the box
            CUdeviceptr masks = b.scaleMasks + n * q, box = e.at(m.boxes) + sizeof(std::int32_t) * 4 * q;
            int inx = in.nx, i0 = in.blc0, j0 = in.blc1, i1 = in.trc0, j1 = in.trc1;
            void* params[] = {&masks, &inx, &i0, &j0, &i1, &j1, &box};
            e.launch(kScaleBoxes, static_cast<std::size_t>(rows), 1, kExecThreads, 0, params);
        }
    }
    e.down(init.data(), e.at(m.boxes), sizeof(std::int32_t) * init.size(), "the boxes");
    e.sync("the masks pass");
    boxes.assign(static_cast<std::size_t>(S - 1), std::array<int, 4>{});
    for (std::size_t q = 0; q + 1 < static_cast<std::size_t>(S); ++q)
        boxes[q] = {init[4 * q], init[4 * q + 1], init[4 * q + 2], init[4 * q + 3]};
    return true;
}

void masks_download(const ExecSlot& slot, int rows, int cols, int scales, const UseMaskRows& use) {
    const std::size_t nx = static_cast<std::size_t>(cols), n = nx * static_cast<std::size_t>(rows);
    if (slot.buffers.scaleMasks == 0 || slot.buffers.scaleMasksBytes < n * static_cast<std::size_t>(std::max(scales - 1, 0)))
        throw DeviceFailure("asp device: the slot holds no scale masks");
    const FftEngine e(slot);
    for (int s = 1; s < scales; ++s) {
        const CUdeviceptr mask = slot.buffers.scaleMasks + n * static_cast<std::size_t>(s - 1);
        Staging(slot).each<unsigned char>(rows, nx, [&](int j0, int j1, unsigned char* bytes) {
            e.down(bytes, mask + nx * static_cast<std::size_t>(j0), nx * static_cast<std::size_t>(j1 - j0), "the scale masks");
            e.sync("the scale masks' download");
            Staging::on_host(slot, [&] { use(s, j0, j1, bytes); });
        });
    }
}

bool masks_upload(const ExecSlot& slot, int rows, int cols, int scales, const LoadMaskRows& load) {
    const std::size_t nx = static_cast<std::size_t>(cols), n = nx * static_cast<std::size_t>(rows);
    if (slot.buffers.scaleMasks == 0 || slot.buffers.scaleMasksBytes < n * static_cast<std::size_t>(std::max(scales - 1, 0)))
        return false;
    for (int s = 1; s < scales; ++s)
        upload_mask(slot, slot.buffers.scaleMasks + n * static_cast<std::size_t>(s - 1), rows, cols, s, load,
                    "the host's scale masks");
    return true;
}

bool psf_upload(const ExecSlot& slot, int padNx, int padNy, const void* host) {
    const std::size_t bytes = 16 * (static_cast<std::size_t>(padNx) / 2 + 1) * static_cast<std::size_t>(padNy);
    if (slot.buffers.psfXfr == 0 || slot.buffers.psfXfrBytes < bytes) return false;
    const FftEngine e(slot);
    e.up(slot.buffers.psfXfr, host, bytes, "the host's padded PSF spectrum");
    e.sync("the padded PSF spectrum's upload");
    return true;
}

// ---------------------------------------------------------------------------
// "search" and "noise": the residual's convolutions with the scales
// ---------------------------------------------------------------------------
namespace {

bool residual_fits(const ExecSlot& slot, int nx, int ny, int elemBytes) {
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    return (elemBytes == 4 || elemBytes == 8) && slot.residual != 0 &&
           slot.residualBytes >= static_cast<std::size_t>(elemBytes) * n;
}

// The layout of a scales pass on the slot (maxRows, resultRows, samples: plan_scales'), or false when it does not run
// there: the sizes, the grid, the kernels (the engine's, the product's, the widening's for float32 and `consumer`)
// and the buffers.
bool scales_layout(const ExecSlot& slot, int nx, int ny, int scales, int maxRows, int elemBytes, std::size_t resultRows,
                   std::size_t samples, const char* consumer, ScalesLayout& m) {
    if (scales < 2 || scales > kMaxScales || nx < 1 || ny < 1 || maxRows < 0 || maxRows > ny) return false;
    if (!residual_fits(slot, nx, ny, elemBytes)) return false;
    m = plan_scales(nx, ny, scales, maxRows, elemBytes, resultRows, samples, row_limits(*slot.kernels), slot.cache);
    if (!m.grid.supported || !kernels_present(m.grid, *slot.kernels, {kScaleProduct, consumer}) ||
        (elemBytes != 8 && slot.kernels->get(kWidenFloat) == nullptr))
        return false;
    return slot.buffers.arena != 0 && slot.buffers.arenaBytes >= m.layout.bytes;
}

// The rows of each scale's inverse at most (re[s] - rb[s]), and over the scales.
void scale_rows(const ScaleRows& in, int& maxRows, std::size_t& totalRows) {
    maxRows = 0;
    totalRows = 0;
    for (int s = 1; s < in.scales; ++s) {
        const int rows = std::max(0, in.re[s] - in.rb[s]);
        maxRows = std::max(maxRows, rows);
        totalRows += static_cast<std::size_t>(rows);
    }
}

// The scales' convolutions (ScaleRows) on the slot's residual, consume(s, out) after each scale's inverse (its rows in
// `out`, re[s] - rb[s] of nx doubles). `keep`: the host buffers the uploads read (alive until the caller's sync).
template <typename Consume>
bool run_scales(const ExecSlot& slot, const ScalesLayout& m, const ScaleRows& in,
                std::vector<std::vector<std::complex<double>>>& keep,
                Consume&& consume) {
    const std::size_t nx = static_cast<std::size_t>(in.nx), ny = static_cast<std::size_t>(in.ny), n = nx * ny;
    const std::size_t hx = m.grid.hx;
    const int S = in.scales;
    for (int s = 1; s < S; ++s)
        if (in.re[s] > in.rb[s] && (in.X[s].size() != hx || in.Y[s].size() != ny || in.rb[s] < 0 || in.re[s] > in.ny))
            return false;  // not the 1-D spectra of this grid, or rows off it
    // the residual's spectrum F: the one the last pass on the scales left in the arena when it is of this residual
    // generation and no other pass used the arena since (R7; the slot's cache), else made here
    ExecCache* c = slot.cache;
    const std::size_t spectrumBytes = 16 * hx * ny;
    const bool reuse = c != nullptr && in.residualStamp != 0 && c->spectrumValid &&
                       c->spectrumStamp == in.residualStamp && c->spectrumAt == m.F &&
                       c->spectrumBytes == spectrumBytes;
    const FftEngine e(slot);
    e.upload(m.grid, true);
    if (c != nullptr && !reuse) c->spectrumValid = false;  // until this residual's is enqueued
    keep.assign(2, {});
    keep[0].assign(hx * static_cast<std::size_t>(S - 1), {});
    keep[1].assign(ny * static_cast<std::size_t>(S - 1), {});
    for (int s = 1; s < S; ++s) {
        if (in.re[s] <= in.rb[s]) continue;
        const std::size_t q = static_cast<std::size_t>(s - 1);
        std::copy(in.X[s].begin(), in.X[s].end(), keep[0].begin() + static_cast<std::ptrdiff_t>(q * hx));
        std::copy(in.Y[s].begin(), in.Y[s].end(), keep[1].begin() + static_cast<std::ptrdiff_t>(q * ny));
    }
    e.up(e.at(m.X), keep[0].data(), sizeof(std::complex<double>) * keep[0].size(), "the scales' x spectra");
    e.up(e.at(m.Y), keep[1].data(), sizeof(std::complex<double>) * keep[1].size(), "the scales' y spectra");
    const CUdeviceptr F = e.at(m.F), P = e.at(m.P), out = e.at(m.out);
    const CUdeviceptr work = uses_work(m.grid) ? e.at(m.work) : 0;
    if (reuse) {
        if (slot.transfers != nullptr) ++slot.transfers->spectraReused;
    } else {
        CUdeviceptr image = slot.residual;
        if (in.elemBytes != 8) {  // double(residual), exactly (cvt.f64.f32)
            CUdeviceptr src = slot.residual, dst = e.at(m.real);
            long long count = static_cast<long long>(n);
            void* params[] = {&src, &count, &dst};
            e.launch(kWidenFloat, (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
            image = dst;
        }
        e.rfft2_half(m.grid, image, F, work, 0);  // every row (the fast's search and noise load them all)
        if (c != nullptr && in.residualStamp != 0) {
            c->spectrumValid = true;
            c->spectrumStamp = in.residualStamp;
            c->spectrumAt = m.F;
            c->spectrumBytes = spectrumBytes;
        }
    }
    for (int s = 1; s < S; ++s) {
        if (in.re[s] <= in.rb[s]) continue;
        const std::size_t q = static_cast<std::size_t>(s - 1);
        {  // P = mul(F[ky][kx], mul(X_s[kx], Y_s[ky])) (convolveInitScales' product)
            CUdeviceptr f = F, x = e.at(m.X) + 16 * hx * q, y = e.at(m.Y) + 16 * ny * q, p = P;
            int ihx = static_cast<int>(hx), iny = in.ny;
            void* params[] = {&f, &x, &y, &p, &ihx, &iny};
            e.launch(kScaleProduct, (hx * ny + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
        }
        e.irfft2_half(m.grid, P, out, work, static_cast<std::size_t>(in.rb[s]), static_cast<std::size_t>(in.re[s]));
        consume(s, e, out);
    }
    return true;
}

}  // namespace

bool search_fit(const ExecSlot& slot, int nx, int ny, int scales, int elemBytes) {
    ScalesLayout m;
    const std::size_t s1 = static_cast<std::size_t>(std::max(scales - 1, 0));
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    return scales_layout(slot, nx, ny, scales, ny, elemBytes, s1 * static_cast<std::size_t>(ny), 0, kRowExtrema, m) &&
           slot.buffers.scaleMasks != 0 && slot.buffers.scaleMasksBytes >= s1 * n;
}

bool search_pass(const ExecSlot& slot, const ScaleRows& in, const int* i0, const int* i1,
                 std::vector<std::vector<RowExtremaWords>>& out) {
    int maxRows = 0;
    std::size_t totalRows = 0;
    scale_rows(in, maxRows, totalRows);
    const std::size_t n = static_cast<std::size_t>(in.nx) * static_cast<std::size_t>(in.ny);
    const std::size_t s1 = static_cast<std::size_t>(std::max(in.scales - 1, 0));
    if (slot.buffers.scaleMasks == 0 || slot.buffers.scaleMasksBytes < s1 * n) return false;
    if (totalRows == 0) {  // no scale has a box: nothing to transform
        out.assign(static_cast<std::size_t>(std::max(in.scales, 0)), {});
        return true;
    }
    ScalesLayout m;
    if (!scales_layout(slot, in.nx, in.ny, in.scales, maxRows, in.elemBytes, std::max<std::size_t>(totalRows, 1), 0,
                       kRowExtrema, m))
        return false;
    for (int s = 1; s < in.scales; ++s)
        if (in.re[s] > in.rb[s] && (i0[s] < 0 || i1[s] >= in.nx || i1[s] < i0[s])) return false;
    std::vector<std::size_t> at(static_cast<std::size_t>(in.scales), 0);  // each scale's first result row
    for (int s = 1, r = 0; s < in.scales; ++s) {
        at[static_cast<std::size_t>(s)] = static_cast<std::size_t>(r);
        r += std::max(0, in.re[s] - in.rb[s]);
    }
    std::vector<std::vector<std::complex<double>>> keep;
    const bool ran = run_scales(slot, m, in, keep, [&](int s, const FftEngine& e, CUdeviceptr rows) {
        CUdeviceptr r = rows, masks = slot.buffers.scaleMasks + n * static_cast<std::size_t>(s - 1);
        CUdeviceptr results = e.at(m.results) + sizeof(RowExtremaWords) * at[static_cast<std::size_t>(s)];
        int inx = in.nx, a = i0[s], b = i1[s], r0 = in.rb[s];
        void* params[] = {&r, &inx, &a, &b, &masks, &r0, &results};
        e.launch(kRowExtrema, static_cast<std::size_t>(in.re[s] - in.rb[s]), 1, kExecThreads, 0, params);
    });
    if (!ran) return false;
    const FftEngine e(slot);
    out.assign(static_cast<std::size_t>(in.scales), {});
    for (int s = 1; s < in.scales; ++s) {
        const int rows = in.re[s] - in.rb[s];
        if (rows <= 0) continue;
        std::vector<RowExtremaWords>& o = out[static_cast<std::size_t>(s)];
        o.resize(static_cast<std::size_t>(rows));
        e.down(o.data(), e.at(m.results) + sizeof(RowExtremaWords) * at[static_cast<std::size_t>(s)],
               sizeof(RowExtremaWords) * o.size(), "the search's row extrema");
    }
    e.sync("the search pass");
    return true;
}

namespace {
// Whether the slot's noise_idx buffer holds `samples` indices (int64).
bool indices_fit(const ExecSlot& slot, std::size_t samples) {
    return slot.buffers.noiseIdx != 0 &&
           slot.buffers.noiseIdxBytes >= sizeof(std::int64_t) * std::max<std::size_t>(samples, 1);
}
}  // namespace

bool noise_fit(const ExecSlot& slot, int nx, int ny, int scales, std::size_t samples, int elemBytes) {
    ScalesLayout m;
    return scales_layout(slot, nx, ny, scales, ny, elemBytes, 0, std::max<std::size_t>(samples, 1), kGather, m) &&
           indices_fit(slot, samples);
}

bool noise_pass(const ExecSlot& slot, const ScaleRows& in, const NoisePixels& pixels,
                std::vector<std::vector<double>>& vals, std::uint64_t indexStamp) {
    int maxRows = 0;
    std::size_t totalRows = 0;
    scale_rows(in, maxRows, totalRows);
    if (vals.size() < static_cast<std::size_t>(in.scales)) return false;
    const std::size_t nx = static_cast<std::size_t>(in.nx);
    std::vector<std::size_t> at(static_cast<std::size_t>(in.scales), 0);  // each scale's first sample
    std::size_t samples = 0;
    for (int s = 1; s < in.scales; ++s) {
        if (in.re[s] <= in.rb[s]) continue;
        if (vals[static_cast<std::size_t>(s)].empty()) return false;
        at[static_cast<std::size_t>(s)] = samples;
        samples += vals[static_cast<std::size_t>(s)].size();
    }
    if (totalRows == 0) return true;  // no scale has samples: nothing to transform
    ScalesLayout m;
    if (!scales_layout(slot, in.nx, in.ny, in.scales, maxRows, in.elemBytes, 0, std::max<std::size_t>(samples, 1),
                       kGather, m) ||
        !indices_fit(slot, samples))
        return false;
    // the indices go up once per stamp (the plane's: they depend on its mask only, R4)
    ExecCache* c = slot.cache;
    const bool held = c != nullptr && indexStamp != 0 && c->indexStamp == indexStamp;
    if (c != nullptr && !held) c->indexStamp = 0;  // until this plane's are enqueued
    std::vector<std::vector<std::complex<double>>> keep;
    const bool ran = run_scales(slot, m, in, keep, [&](int s, const FftEngine& e, CUdeviceptr rows) {
        const std::size_t samplesOf = vals[static_cast<std::size_t>(s)].size(), first = at[static_cast<std::size_t>(s)];
        CUdeviceptr ix = slot.buffers.noiseIdx + sizeof(std::int64_t) * first;
        CUdeviceptr v = e.at(m.vals) + sizeof(double) * first;
        if (!held) {
            std::vector<std::int64_t> k(samplesOf);
            Staging::on_host(slot, [&] { pixels(s, k.data()); });
            e.up(ix, k.data(), sizeof(std::int64_t) * samplesOf, "the noise samples' pixels");
            e.sync("the noise samples' pixels");  // k is read before it goes
        }
        CUdeviceptr r = rows;
        long long base = static_cast<long long>(static_cast<std::size_t>(in.rb[s]) * nx);
        long long count = static_cast<long long>(samplesOf);
        void* params[] = {&r, &base, &ix, &count, &v};
        e.launch(kGather, (samplesOf + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    });
    if (!ran) return false;
    if (!held) {
        if (c != nullptr) c->indexStamp = indexStamp;
        if (slot.transfers != nullptr) ++slot.transfers->indexUploads;
    }
    const FftEngine e(slot);
    for (int s = 1; s < in.scales; ++s) {
        if (in.re[s] <= in.rb[s]) continue;
        std::vector<double>& v = vals[static_cast<std::size_t>(s)];
        e.down(v.data(), e.at(m.vals) + sizeof(double) * at[static_cast<std::size_t>(s)], sizeof(double) * v.size(),
               "the noise samples");
    }
    e.sync("the noise pass");
    return true;
}

// ---------------------------------------------------------------------------
// "scale_update"
// ---------------------------------------------------------------------------
namespace {

bool update_layout(const ExecSlot& slot, int nx, int ny, int padNx, int padNy, int elemBytes, UpdateLayout& u) {
    if (nx < 1 || ny < 1 || padNx < nx || padNy < ny || !residual_fits(slot, nx, ny, elemBytes) || slot.result == 0)
        return false;
    u = plan_update(nx, ny, padNx, padNy, row_limits(*slot.kernels), slot.cache);
    if (!u.grid.supported || !kernels_present(u.grid, *slot.kernels, {kUpdateProduct, apply_kernel(elemBytes)}))
        return false;
    const Stage2Buffers& b = slot.buffers;
    const std::size_t modelBytes =
        static_cast<std::size_t>(elemBytes) * static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    return b.psfXfr != 0 && b.psfXfrBytes >= u.xfrBytes && b.model != 0 && b.modelBytes >= modelBytes &&
           b.arena != 0 && b.arenaBytes >= u.layout.bytes;
}

}  // namespace

bool scale_update_fit(const ExecSlot& slot, int nx, int ny, int padNx, int padNy, int elemBytes) {
    UpdateLayout u;
    return update_layout(slot, nx, ny, padNx, padNy, elemBytes, u);
}

bool scale_update_pass(const ExecSlot& slot, const UpdateInputs& in) {
    UpdateLayout u;
    if (!update_layout(slot, in.nx, in.ny, in.padNx, in.padNy, in.elemBytes, u)) return false;
    const std::size_t hp = u.grid.hx, py = u.grid.ny;
    if (in.X->size() != hp || in.ay->size() != py || in.gy->size() != static_cast<std::size_t>(in.ny) ||
        in.rx->size() != static_cast<std::size_t>(in.nx))
        return false;
    const FftEngine e(slot);
    e.upload(u.grid);
    e.up(e.at(u.X), in.X->data(), 16 * hp, "the component's x spectrum");
    e.up(e.at(u.ay), in.ay->data(), 16 * py, "the component's y spectrum");
    e.up(e.at(u.gy), in.gy->data(), sizeof(double) * in.gy->size(), "the component's y profile");
    e.up(e.at(u.rx), in.rx->data(), sizeof(double) * in.rx->size(), "the component's x profile");
    const CUdeviceptr P = e.at(u.P), out = e.at(u.out), work = uses_work(u.grid) ? e.at(u.work) : 0;
    {  // P = mul(mul(ay[ky], X[kx]), psf[ky][kx]) (scaleUpdate's product)
        CUdeviceptr psf = slot.buffers.psfXfr, x = e.at(u.X), ay = e.at(u.ay), p = P;
        int ihp = static_cast<int>(hp), ipy = static_cast<int>(py);
        void* params[] = {&psf, &x, &ay, &p, &ihp, &ipy};
        e.launch(kUpdateProduct, (hp * py + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    e.irfft2_half(u.grid, P, out, work, 0, static_cast<std::size_t>(in.ny));
    {  // the model and the residual on the image (scaleUpdate's row consumer)
        CUdeviceptr rows = out, gy = e.at(u.gy), rx = e.at(u.rx), r = slot.residual, model = slot.buffers.model;
        CUdeviceptr flag = slot.result + kStepFlagWordOffset;
        int ipx = in.padNx, inx = in.nx, iny = in.ny;
        double sf = in.scaleFactor;
        void* params[] = {&rows, &ipx, &inx, &iny, &sf, &gy, &rx, &r, &model, &flag};
        const std::size_t n = static_cast<std::size_t>(in.nx) * static_cast<std::size_t>(in.ny);
        e.launch(apply_kernel(in.elemBytes), (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    e.sync("the scale update pass");
    return true;
}

// ---------------------------------------------------------------------------
// "residual_phase"
// ---------------------------------------------------------------------------
namespace {

bool box_layout(const ExecSlot& slot, int bx, int by, int lx, int ly, BoxLayout& b) {
    b = plan_box(bx, by, lx, ly, row_limits(*slot.kernels), slot.cache);
    if (!b.grid.supported || !kernels_present(b.grid, *slot.kernels, {kBoxPlace, kSpectrumMul, kBoxCrop})) return false;
    return slot.buffers.arena != 0 && slot.buffers.arenaBytes >= b.layout.bytes;
}

}  // namespace

bool box_fit(const ExecSlot& slot, int bx, int by, int lx, int ly) {
    BoxLayout b;
    return box_layout(slot, bx, by, lx, ly, b);
}

bool box_psf_upload(const ExecSlot& slot, int bx, int by, int lx, int ly, const void* psfFT) {
    BoxLayout b;
    if (!box_layout(slot, bx, by, lx, ly, b)) return false;
    const FftEngine e(slot);
    e.upload(b.grid);
    e.up(e.at(b.psf), psfFT, b.psfBytes, "the PSF's spectrum on the box grid");
    e.sync("the PSF's spectrum on the box grid");
    return true;
}

bool box_convolve_pass(const ExecSlot& slot, int bx, int by, int lx, int ly, const LoadRows& load, const UseRows& use) {
    BoxLayout b;
    if (!box_layout(slot, bx, by, lx, ly, b)) return false;
    const FftEngine e(slot);
    e.upload(b.grid);
    std::vector<unsigned char> skip(static_cast<std::size_t>(ly), 0);
    std::fill(skip.begin() + by, skip.end(), 1);  // the rows j >= by take the zero row's spectrum
    e.up(e.at(b.skip), skip.data(), skip.size(), "the box grid's zero rows");
    const std::size_t nb = static_cast<std::size_t>(bx) * static_cast<std::size_t>(by);
    const std::size_t spectrum = b.grid.hx * b.grid.ny;
    const CUdeviceptr work = uses_work(b.grid) ? e.at(b.work) : 0;
    upload_rows(slot, e.at(b.vin), by, bx, load, "a box image");
    {  // the grid rows j < by: the image's row, then +0 (asp_box_place at (0, 0) on the box grid)
        CUdeviceptr src = e.at(b.vin), dst = e.at(b.image);
        int ibx = bx, iby = by, ii0 = 0, ij0 = 0, ilx = lx;
        void* params[] = {&src, &ibx, &iby, &ii0, &ij0, &ilx, &dst};
        const std::size_t n = static_cast<std::size_t>(lx) * static_cast<std::size_t>(by);
        e.launch(kBoxPlace, (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    e.rfft2_half(b.grid, e.at(b.image), e.at(b.F), work, e.at(b.skip));
    {  // F = vmul(F, Pp)
        CUdeviceptr f = e.at(b.F), p = e.at(b.psf);
        long long n = static_cast<long long>(spectrum);
        void* params[] = {&f, &p, &n};
        e.launch(kSpectrumMul, (spectrum + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    e.irfft2_half(b.grid, e.at(b.F), e.at(b.out), work, 0, static_cast<std::size_t>(by));
    {  // the columns i < bx of the rows j < by
        CUdeviceptr src = e.at(b.out), dst = e.at(b.vout);
        int ibx = bx, iby = by, ilx = lx;
        void* params[] = {&src, &ibx, &iby, &ilx, &dst};
        e.launch(kBoxCrop, (nb + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    const std::size_t row = sizeof(double) * static_cast<std::size_t>(bx);
    Staging(slot).each<double>(by, row, [&](int j0, int j1, double* rows) {
        e.down(rows, e.at(b.vout) + row * static_cast<std::size_t>(j0), row * static_cast<std::size_t>(j1 - j0),
               "a box convolution");
        e.sync("the residual phase's box convolution");
        Staging::on_host(slot, [&] { use(j0, j1, rows); });
    });
    return true;
}

// ---------------------------------------------------------------------------
// "padded_convolve"
// ---------------------------------------------------------------------------
namespace {
bool padded_layout(const ExecSlot& slot, const PaddedInputs& in, PaddedLayout& p) {
    const std::size_t nb = static_cast<std::size_t>(in.bx) * static_cast<std::size_t>(in.by);
    if (in.nx < 1 || in.ny < 1 || in.padNx < in.nx || in.padNy < in.ny || in.bx < 1 || in.by < 1 || in.i0 < 0 ||
        in.j0 < 0 || in.i0 + in.bx > in.nx || in.j0 + in.by > in.ny || !residual_fits(slot, in.nx, in.ny, in.elemBytes) ||
        slot.result == 0)
        return false;
    p = plan_padded(in.nx, in.ny, in.padNx, in.padNy, nb, row_limits(*slot.kernels), slot.cache);
    if (!p.grid.supported ||
        !kernels_present(p.grid, *slot.kernels, {kBoxPlace, kSpectrumMul, residual_sub_kernel(in.elemBytes)}))
        return false;
    const Stage2Buffers& b = slot.buffers;
    return b.psfXfr != 0 && b.psfXfrBytes >= p.xfrBytes && b.arena != 0 && b.arenaBytes >= p.layout.bytes;
}

}  // namespace

bool padded_fit(const ExecSlot& slot, const PaddedInputs& in) {
    PaddedLayout p;
    return padded_layout(slot, in, p);
}

bool padded_convolve_pass(const ExecSlot& slot, const PaddedInputs& in) {
    PaddedLayout p;
    if (!padded_layout(slot, in, p)) return false;
    const FftEngine e(slot);
    e.upload(p.grid);
    const std::size_t nb = static_cast<std::size_t>(in.bx) * static_cast<std::size_t>(in.by);
    e.up(e.at(p.acc), in.acc, sizeof(double) * nb, "the residual phase's accumulated components");
    std::vector<unsigned char> skip(static_cast<std::size_t>(in.padNy), 1);  // the rows outside [j0, j0 + by)
    std::fill(skip.begin() + in.j0, skip.begin() + in.j0 + in.by, 0);
    e.up(e.at(p.skip), skip.data(), skip.size(), "the padded grid's zero rows");
    {  // the rows [j0, j0 + by) of padNx: +0, then acc's row at the columns [i0, i0 + bx)
        CUdeviceptr src = e.at(p.acc), dst = e.at(p.image);
        int ibx = in.bx, iby = in.by, ii0 = in.i0, ij0 = in.j0, ipx = in.padNx;
        void* params[] = {&src, &ibx, &iby, &ii0, &ij0, &ipx, &dst};
        const std::size_t n = static_cast<std::size_t>(in.padNx) * static_cast<std::size_t>(in.by);
        e.launch(kBoxPlace, (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    const CUdeviceptr work = uses_work(p.grid) ? e.at(p.work) : 0;
    e.rfft2_half(p.grid, e.at(p.image), e.at(p.F), work, e.at(p.skip));
    {  // F = vmul(F, psf_xfr)
        CUdeviceptr f = e.at(p.F), psf = slot.buffers.psfXfr;
        long long n = static_cast<long long>(p.grid.hx * p.grid.ny);
        void* params[] = {&f, &psf, &n};
        e.launch(kSpectrumMul, (static_cast<std::size_t>(n) + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0,
                 params);
    }
    e.irfft2_half(p.grid, e.at(p.F), e.at(p.out), work, 0, static_cast<std::size_t>(in.ny));
    {  // residual(i, j) = T(double(residual(i, j)) - row_j[i]), i < nx, j < ny
        CUdeviceptr rows = e.at(p.out), r = slot.residual, flag = slot.result + kStepFlagWordOffset;
        int ipx = in.padNx, inx = in.nx, iny = in.ny;
        void* params[] = {&rows, &ipx, &inx, &iny, &r, &flag};
        const std::size_t n = static_cast<std::size_t>(in.nx) * static_cast<std::size_t>(in.ny);
        e.launch(residual_sub_kernel(in.elemBytes), (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    e.sync("the padded convolution");
    return true;
}

// ---------------------------------------------------------------------------
// "objective"
// ---------------------------------------------------------------------------
namespace {
bool objective_layout(const ExecSlot& slot, int lx, int ly, int nr, int nc, ObjectiveLayout& o) {
    o = plan_objective(lx, ly, nr, nc, row_limits(*slot.kernels), slot.cache);
    if (!o.grid.supported || !kernels_present(o.grid, *slot.kernels, {kObjectiveSpectra, kBoxCrop})) return false;
    return slot.buffers.arena != 0 && slot.buffers.arenaBytes >= o.layout.bytes;
}

}  // namespace

bool objective_fit(const ExecSlot& slot, int lx, int ly, int nr, int nc) {
    ObjectiveLayout o;
    return objective_layout(slot, lx, ly, nr, nc, o);
}

bool objective_pass(const ExecSlot& slot, const ObjectiveGrid& in, CUdeviceptr psf, const UseRowPairs& use) {
    ObjectiveLayout o;
    if (psf == 0 || in.r0 < 0 || in.c0 < 0 || in.r0 + in.nr > in.ly || in.c0 + in.nc > in.lx ||
        !objective_layout(slot, in.lx, in.ly, in.nr, in.nc, o))
        return false;
    const std::size_t hx = o.grid.hx, ly = o.grid.ny;
    if (in.Gx->size() != hx || in.Hx->size() != hx || in.Gy->size() != ly || in.Hy->size() != ly) return false;
    const FftEngine e(slot);
    e.upload(o.grid);
    e.up(e.at(o.Gx), in.Gx->data(), 16 * hx, "the objective's Gx");
    e.up(e.at(o.Hx), in.Hx->data(), 16 * hx, "the objective's Hx");
    e.up(e.at(o.Gy), in.Gy->data(), 16 * ly, "the objective's Gy");
    e.up(e.at(o.Hy), in.Hy->data(), 16 * ly, "the objective's Hy");
    {  // SA, SD: FastObjective's products
        CUdeviceptr gx = e.at(o.Gx), hxv = e.at(o.Hx), gy = e.at(o.Gy), hy = e.at(o.Hy);
        CUdeviceptr sa = e.at(o.SA), sd = e.at(o.SD);
        double norm = in.norm, dnorm = in.dnorm;
        int ihx = static_cast<int>(hx), ily = static_cast<int>(ly);
        void* params[] = {&psf, &gx, &hxv, &gy, &hy, &norm, &dnorm, &sa, &sd, &ihx, &ily};
        e.launch(kObjectiveSpectra, (hx * ly + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    const CUdeviceptr work = uses_work(o.grid) ? e.at(o.work) : 0;
    const CUdeviceptr spectra[2] = {e.at(o.SA), e.at(o.SD)}, boxes[2] = {e.at(o.CA), e.at(o.CD)};
    for (int k = 0; k < 2; ++k) {
        e.irfft2_half(o.grid, spectra[k], e.at(o.out), work, static_cast<std::size_t>(in.r0),
                      static_cast<std::size_t>(in.r0 + in.nr));
        CUdeviceptr src = e.at(o.out) + sizeof(double) * static_cast<std::size_t>(in.c0), dst = boxes[k];
        int ibx = in.nc, iby = in.nr, ilx = in.lx;
        void* params[] = {&src, &ibx, &iby, &ilx, &dst};
        const std::size_t n = static_cast<std::size_t>(in.nr) * static_cast<std::size_t>(in.nc);
        e.launch(kBoxCrop, (n + kExecThreads - 1) / kExecThreads, 1, kExecThreads, 0, params);
    }
    const std::size_t row = sizeof(double) * static_cast<std::size_t>(in.nc);
    Staging(slot).each<double>(in.nr, 2 * row, [&](int j0, int j1, double* rows) {
        const std::size_t at = row * static_cast<std::size_t>(j0), bytes = row * static_cast<std::size_t>(j1 - j0);
        double* derivative = rows + static_cast<std::size_t>(j1 - j0) * static_cast<std::size_t>(in.nc);
        e.down(rows, e.at(o.CA) + at, bytes, "the objective's convolution");
        e.down(derivative, e.at(o.CD) + at, bytes, "the objective's derivative");
        e.sync("the objective's transforms");
        Staging::on_host(slot, [&] { use(j0, j1, rows, derivative); });
    });
    return true;
}

void spectrum_upload(const ExecSlot& slot, CUdeviceptr dst, const void* host, std::size_t bytes) {
    const FftEngine e(slot);
    e.up(dst, host, bytes, "a PSF spectrum");
    e.sync("a PSF spectrum's upload");
}

// ---------------------------------------------------------------------------
// _exec_check
// ---------------------------------------------------------------------------
namespace {

struct CheckLayout {
    Layout layout;
    Grid grid;
    std::size_t image = 0, spectrum = 0, work = 0, skip = 0;
};

CheckLayout plan_check(int nx, int ny, bool forward, std::size_t lines, const RowLimits& limits,
                       ExecCache* cache = nullptr) {
    CheckLayout c;
    c.grid = plan_grid(static_cast<std::size_t>(nx), static_cast<std::size_t>(ny), forward, !forward, lines, lines,
                       limits, c.layout, cache);
    if (!c.grid.supported) return c;
    const std::size_t spectrum = 16 * c.grid.hx * c.grid.ny;
    c.image = c.layout.take(sizeof(double) * c.grid.nx * c.grid.ny);
    c.spectrum = c.layout.take(spectrum);
    if (uses_work(c.grid)) c.work = c.layout.take(spectrum);
    c.skip = c.layout.take(c.grid.ny);
    return c;
}

ExecInfo check_info(const CheckLayout& c, const ExecSlot& slot, bool forward) {
    ExecInfo info;
    info.reason = c.grid.reason;
    if (!c.grid.supported) return info;
    if (!kernels_present(c.grid, *slot.kernels)) {
        info.reason = "the table lacks a kernel of the grid";
        return info;
    }
    if (slot.buffers.arena == 0 || slot.buffers.arenaBytes < c.layout.bytes) {
        info.reason = "the slot's arena holds " + std::to_string(slot.buffers.arenaBytes) + " bytes, the check needs " +
                      std::to_string(c.layout.bytes);
        return info;
    }
    const pp::RowSchedule& rows = forward ? c.grid.forward.rows : c.grid.backward.rows;
    info.device = true;
    info.rowLayout = rows.layout == pp::kRowShared ? "shared" : "global";
    info.resident = rows.layout == pp::kRowShared ? 0 : (forward ? c.grid.residentR2c : c.grid.residentC2r);
    info.rowWorkBytes = c.grid.rowWorkBytes;
    info.arenaBytes = c.layout.bytes;
    info.usesWork = uses_work(c.grid);
    return info;
}

}  // namespace

ExecInfo exec_rfft2_half(const ExecSlot& slot, const double* x, int nx, int ny, const unsigned char* skip,
                         std::complex<double>* out) {
    const CheckLayout c = plan_check(nx, ny, true, static_cast<std::size_t>(ny), row_limits(*slot.kernels), slot.cache);
    ExecInfo info = check_info(c, slot, true);
    if (!info.device) return info;
    const FftEngine e(slot);
    e.upload(c.grid);
    const std::size_t n = c.grid.nx * c.grid.ny;
    e.up(e.at(c.image), x, sizeof(double) * n, "the image");
    if (skip != nullptr) e.up(e.at(c.skip), skip, c.grid.ny, "the zero rows");
    info.rowBlocks = e.rfft2_half(c.grid, e.at(c.image), e.at(c.spectrum), info.usesWork ? e.at(c.work) : 0,
                                  skip != nullptr ? e.at(c.skip) : 0);
    e.down(out, e.at(c.spectrum), 16 * c.grid.hx * c.grid.ny, "the spectrum");
    e.sync("the rfft2_half check");
    return info;
}

ExecInfo exec_irfft2_half(const ExecSlot& slot, const std::complex<double>* spec, int nx, int ny, int r0, int r1,
                          double* out) {
    const CheckLayout c = plan_check(nx, ny, false, static_cast<std::size_t>(std::max(r1 - r0, 1)),
                                     row_limits(*slot.kernels), slot.cache);
    ExecInfo info = check_info(c, slot, false);
    if (!info.device) return info;
    const FftEngine e(slot);
    e.upload(c.grid);
    e.up(e.at(c.spectrum), spec, 16 * c.grid.hx * c.grid.ny, "the spectrum");
    info.rowBlocks = e.irfft2_half(c.grid, e.at(c.spectrum), e.at(c.image), info.usesWork ? e.at(c.work) : 0,
                                   static_cast<std::size_t>(r0), static_cast<std::size_t>(r1));
    e.down(out, e.at(c.image), sizeof(double) * c.grid.nx * static_cast<std::size_t>(r1 - r0), "the rows");
    e.sync("the irfft2_half check");
    return info;
}

}  // namespace aspdev
