#pragma once

// asp=gpu stage 2 (DESIGN §6): the C++ executor of the exact pocketfft port and the device passes of the fast
// cleaner, compiled only into _aspclean_dev_ext (src/asp_gpu_exec.cpp). asp_device.hpp includes this header after
// its replay reasons (the executor throws DeviceFailure); nothing else includes it.
//  * Pass and Placement: the passes that may run on the device (the setup passes "psf" and "masks"; "noise", "search"
//    and "scale_update"; "residual_phase"; "padded_convolve" and "objective") and, per pass, the least grid
//    pixel count from which a call places it on the device, or the host;
//  * PassKernels: the stage-2 kernels' CUfunction handles by name expression (gpu/cuda/pocketfft_exact.cu's row and
//    column engines and its zero-row test, gpu/cuda/asp_exact.cu's pass kernels), the global row kernels' resident
//    blocks and the device's opt-in shared memory per block, from gpu/aspclean.py's table;
//  * Stage2Buffers: a slot's stage-2 buffers (from CuPy's pool, as every buffer of a slot: nothing here allocates
//    device memory) with their sizes; Transfers: the bytes moved;
//  * the executor (asp_gpu_exec.cpp): pocketfft_plans' make_plan, row_schedule, column_schedule and grid_schedule
//    (never the one-block path, D-L6-11) run through cudadrv on a slot's stream, the launch configuration of
//    tests/unit/kernels/pocketfft_exact_driver.py (256 threads per column and elementwise launch, the row schedule's
//    threads per row block), the plan, twiddle and step tables and zero-row spectra in the slot's arena (its head:
//    kept while the next pass on the slot plans the same grid, with the host's plans, in the slot's ExecCache, R4);
//  * the setup passes (DESIGN §6.2): "psf", the padded grid's rfft2_half of the PSF (psfOnPaddedGrid()'s spectrum),
//    and "masks", the scale masks s >= 1 of setInitScaleMasks with their borders and boxes;
//  * the passes on the residual (DESIGN §6.2), which read the slot's residual (the plane's DeviceLink keeps it
//    there): "noise", estimateScaleNoise's samples of the residual's convolutions with the scales s >= 1 (the host
//    takes their medians); "search", searchScales' row extrema of those convolutions on the scales' boxes and masks
//    (the host merges them); "scale_update", scaleUpdate's padded-grid convolution of a scale component with the PSF
//    and its residual and model updates on the slot's residual and model.
// Every device value is the fast's value bit for bit (the engine is pocketfft's, T14-T15; the elementwise kernels
// are the fast's expressions with correctly rounded operations, T16). A pass whose grid the engine does not support
// (Bluestein, a factor above 11), whose kernels the table lacks or whose buffers are missing or too small stays on the
// host, where the fast's lines run: never an error, the same bits.

#ifndef ASPDEV_REPLAY_REASONS
#error "asp_gpu_exec.hpp is included by asp_device.hpp, after the replay reasons"
#endif

#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda_driver.hpp"

namespace aspdev {

// ---------------------------------------------------------------------------
// The passes and their placement.
// ---------------------------------------------------------------------------
enum class Pass : int {
    kPsf = 0,
    kMasks = 1,
    kNoise = 2,
    kSearch = 3,
    kScaleUpdate = 4,
    kResidualPhase = 5,
    kPaddedConvolve = 6,
    kObjective = 7
};
inline constexpr std::size_t kPassCount = 8;
inline constexpr std::array<const char*, kPassCount> kPassNames{"psf",    "masks",        "noise",
                                                                "search", "scale_update", "residual_phase",
                                                                "padded_convolve", "objective"};
inline std::size_t pass_slot_index(Pass p) { return static_cast<std::size_t>(p); }
// Whether a pass runs on the padded grid (padNx x padNy: "psf", "scale_update", "padded_convolve"; "objective" at
// most: its cutout grids are smaller); the others run on the image's (residual_phase: the box's).
inline bool padded_pass(Pass p) {
    return p == Pass::kPsf || p == Pass::kScaleUpdate || p == Pass::kPaddedConvolve || p == Pass::kObjective;
}

// The pass of a name, or -1.
inline int pass_index(const std::string& name) {
    for (std::size_t p = 0; p < kPassCount; ++p)
        if (name == kPassNames[p]) return static_cast<int>(p);
    return -1;
}

// Per pass, the least grid pixel count from which the pass runs on the device (a grid of fewer pixels runs it on the
// host), or kHost: the host at any size. The grid of "psf", "scale_update" and "padded_convolve" is the padded one
// (padNx x padNy), that of "residual_phase" the scale-0 box's grid (good_fft_size(2 bw - 1) x good_fft_size(2 bh -
// 1)), that of "objective" each evaluation's (its cutout grid, or the padded one in its padded branch), that of the
// others the image (nx x ny).
struct Placement {
    static constexpr std::int64_t kHost = -1;
    std::array<std::int64_t, kPassCount> least{kHost, kHost, kHost, kHost, kHost, kHost, kHost, kHost};

    bool device(Pass p, double pixels) const {
        const std::int64_t l = least[pass_slot_index(p)];
        return l >= 0 && pixels >= static_cast<double>(l);
    }
    bool any() const {
        for (const std::int64_t l : least)
            if (l >= 0) return true;
        return false;
    }
};

// ---------------------------------------------------------------------------
// The stage-2 kernels of a table.
// ---------------------------------------------------------------------------
// Threads per block of the column launches and of the elementwise pass kernels (the test driver's THREADS).
inline constexpr unsigned int kExecThreads = 256;

struct PassKernels {
    std::unordered_map<std::string, cudadrv::CUfunction> functions;  // by name expression
    // The global-layout row kernels' blocks the device holds at once at kExecThreads threads and no dynamic shared
    // memory (Device.max_blocks), by name expression: a launch takes min(lines, these).
    std::unordered_map<std::string, std::int64_t> rowBlocks;
    // The device's opt-in shared memory per block (sharedMemPerBlockOptin): the row schedules' limit of the shared
    // layout, which the table has set as the shared row kernels' max_dynamic_shared_size_bytes.
    std::size_t rowSharedBytes = 0;

    cudadrv::CUfunction get(const std::string& name) const {
        const auto it = functions.find(name);
        return it == functions.end() ? nullptr : it->second;
    }
    std::int64_t resident(const std::string& name) const {
        const auto it = rowBlocks.find(name);
        return it == rowBlocks.end() ? 0 : it->second;
    }
};

// The pass kernels of gpu/cuda/asp_exact.cu (the dev module's _pass_kernels).
std::vector<std::string> pass_kernel_names();

// ---------------------------------------------------------------------------
// A slot's stage-2 buffers, the bytes moved, and what a pass runs on.
// ---------------------------------------------------------------------------
struct Stage2Buffers {
    cudadrv::CUdeviceptr model = 0, psfXfr = 0, scaleMasks = 0, arena = 0, cutouts = 0, noiseIdx = 0;  // 0: absent
    std::size_t modelBytes = 0, psfXfrBytes = 0, scaleMasksBytes = 0, arenaBytes = 0, cutoutsBytes = 0,
                noiseIdxBytes = 0;
};

struct Transfers {
    std::int64_t upload = 0, download = 0;  // bytes
    double host_s = 0.0;                    // the seconds in LoadRows, UseRows and their like, the host's work on rows
    // the executor's caches (R4, R7): the residual spectra a search took from the noise pass's arena, and the
    // uploads of a plane's noise sample indices into the slot
    std::int64_t spectraReused = 0, indexUploads = 0;
};

// A unique stamp (never 0) of a residual's device copy or of a plane's noise sample indices (the executor's caches).
inline std::uint64_t next_stamp() {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1);
}

// A slot's executor cache (R4, R7; one per slot of a table, used by the one thread that holds the slot): the host's
// FFT plans by length, which grid's tables and zero-row spectrum the arena's head holds, which residual's spectrum a
// pass on the scales left in the arena, and whose noise sample indices the slot's noise_idx buffer holds.
struct ExecCache;
std::shared_ptr<ExecCache> make_exec_cache();

struct ExecSlot {
    const cudadrv::Driver* driver = nullptr;
    cudadrv::CUstream stream = nullptr;
    const PassKernels* kernels = nullptr;
    Stage2Buffers buffers;
    Transfers* transfers = nullptr;  // counted when not null
    ExecCache* cache = nullptr;      // the slot's (null: nothing is kept between passes)
    // The slot's stage-1 buffers the passes on the residual use: the residual (the plane's values, b N bytes) and the
    // step result, whose flag word (StepOut's acc) a pass sets when it makes a value that is not finite (the next
    // device step or measure reports it).
    cudadrv::CUdeviceptr residual = 0, result = 0;
    std::size_t residualBytes = 0;
};
// The byte offset of the flag word in the step result (asp_exact.cu's StepOut::acc; asp_device.hpp checks it).
inline constexpr std::size_t kStepFlagWordOffset = 52;

// The row engine's limits a layout depends on: the shared layout's limit and the global row kernels' resident blocks.
struct RowLimits {
    std::size_t sharedBytes = 0;
    std::int64_t residentR2c = 0, residentC2r = 0;
};
RowLimits row_limits(const PassKernels& kernels);

// ---------------------------------------------------------------------------
// Rows between the host and a slot. What a pass takes from the host, load(j0, j1, rows) writes: the rows [j0, j1) of
// an image, one after the other; what it gives back, use(j0, j1, rows) reads. A pass asks for the rows in their order,
// at most kStagingBytes of them at a time (one row at least), so the host never holds the image as doubles for it.
// ---------------------------------------------------------------------------
using LoadRows = std::function<void(int j0, int j1, double* rows)>;
using UseRows = std::function<void(int j0, int j1, const double* rows)>;
using UseRowPairs = std::function<void(int j0, int j1, const double* a, const double* d)>;  // of two images
// The same for the masks of the scales s in [1, scales), one byte a pixel (0 or 1), scale after scale.
using LoadMaskRows = std::function<void(int s, int j0, int j1, unsigned char* rows)>;
using UseMaskRows = std::function<void(int s, int j0, int j1, const unsigned char* rows)>;
inline constexpr std::size_t kStagingBytes = std::size_t{8} << 20;
// The image of `rows` x `cols` doubles from `load` to the device address dst, where it is when this returns; and the
// mask of the scale s of `rows` x `cols` bytes.
void upload_rows(const ExecSlot& slot, cudadrv::CUdeviceptr dst, int rows, int cols, const LoadRows& load,
                 const char* what);
void upload_mask(const ExecSlot& slot, cudadrv::CUdeviceptr dst, int rows, int cols, int s, const LoadMaskRows& load,
                 const char* what);

// ---------------------------------------------------------------------------
// Sizes (DESIGN §10, D2 terms of the placed passes; gpu/aspclean.py's slot_sizes through _stage2_sizes).
// ---------------------------------------------------------------------------
inline constexpr int kMaxScales = 5;  // the initial scales of setInitScales: at most 5, scale 0 among them

// The fast's good_fft_size and the padded grid of setup(): good_size_cmplx((3 n + 1) / 2).
int good_fft_size(int n);
int padded_size(int n);

// The stage-2 buffers of one slot for planes of nx x ny pixels of elemBytes (4 or 8) a value with the passes
// `passes` placed (a pass whose grid the engine does not support takes none): model (scale_update: b N, the model's
// device copy), psf_xfr (psf, scale_update: 16 hp py, the padded half spectrum), scale_masks (masks, search: the bytes
// of kMaxScales - 1 scale masks, N each), noise_idx (noise: its sample indices, 8 bytes each, R4), cutouts (objective:
// 16 hp py, its cutout spectra) and the arena, the largest scratch of a placed pass (the image and spectrum buffers,
// the tables, the zero-row spectra, the passes' inputs and outputs and the global rows' work 16 n B with
// B = min(lines, resident)).
struct Stage2Sizes {
    std::size_t model = 0, psfXfr = 0, scaleMasks = 0, arena = 0, cutouts = 0;  // cutouts: objective's PSF cache
    std::size_t noiseIdx = 0;  // noise: the sample indices (8 bytes each, kept per plane, R4)
};
// boxRows x boxCols: the largest scale-0 box of the planes (residual_phase's grid; 0: the plane).
Stage2Sizes stage2_sizes(int nx, int ny, const std::vector<Pass>& passes, const RowLimits& limits, int elemBytes = 8,
                         int boxRows = 0, int boxCols = 0);
// The box grid of a box of bh x bw pixels: good_fft_size(2 bw - 1) x good_fft_size(2 bh - 1) (residualComponentPhase).
int box_grid_size(int n);

// The noise samples of a plane at most, per scale: estimateScaleNoise's stride max(1, N / 400000) over N pixels.
std::size_t noise_samples_bound(std::size_t n);

// Whether the engine supports the grid of `pass` for planes of nx x ny pixels (its row and column plans are FFTPACK
// with factors of at most 11), with the reason when it does not.
// (residual_phase: the grid of a box of the whole plane)
bool pass_grid_supported(Pass pass, int nx, int ny, std::string* reason = nullptr);

// ---------------------------------------------------------------------------
// The setup passes (DESIGN §6.2). Each returns false, having done nothing, when it stays on the host (the grid, a
// kernel or a buffer); a CUDA call that fails throws DeviceFailure (the plane replays on the host).
// ---------------------------------------------------------------------------
// "psf": psfOnPaddedGrid()'s spectrum: rfft2_half of the padded grid (padNx x padNy) that holds the PSF (nx x ny) with
// its centre (nx/2, ny/2) at the origin, its rows without a PSF row skipped (exact: they are +0, and get the zero-row
// spectrum), into the slot's psf_xfr buffer.
bool psf_pass(const ExecSlot& slot, const LoadRows& psf, int nx, int ny, int padNx, int padNy);
// The host copy of the slot's psf_xfr ([padNy][padNx/2 + 1] complex128, 16 (padNx/2 + 1) padNy bytes at out).
void psf_download(const ExecSlot& slot, int padNx, int padNy, void* out);

// "masks": setInitScaleMasks' scale masks s in [1, scales): the convolution of the mask with scale s on the rows
// [blc1, trc1] (r2c of the mask's rows that are not all +0, the forward columns, per scale the product
// mul(F[ky], mul(X_s[kx], Y_s[ky])), the backward columns and the c2r of those rows with fct 1/(nx ny)), the
// threshold v / scaleSum > least && mask > 0.99 (the scale-0 byte) as bytes, the borders (zeroBox), and the boxes by
// integer min and max over [blc0, trc0] x [blc1, trc1].
struct MaskInputs {
    int nx = 0, ny = 0, scales = 0;  // scales: the initial scales, scale 0 among them (2 to kMaxScales here)
    int blc0 = 0, blc1 = 0, trc0 = 0, trc1 = 0;
    LoadRows mask;                         // nx x ny
    const unsigned char* mask0 = nullptr;  // the mask of scale 0 (nx ny, 0 or 1)
    double least = 0.0;                    // the least share of a scale on the mask
    // per scale s (index s; 0 unused): the sum, the border (compiled_int(1.5 size)), the 1-D spectra X_s (nx/2 + 1) and
    // Y_s (ny, with the norm)
    const double* scaleSum = nullptr;
    const int* border = nullptr;
    const std::vector<std::complex<double>>* X = nullptr;
    const std::vector<std::complex<double>>* Y = nullptr;
};
// Whether masks_pass runs on the slot for planes of nx x ny pixels with `scales` initial scales and the mask's rows
// [blc1, trc1] (rows of them): the grid, the kernels and the buffers.
bool masks_fit(const ExecSlot& slot, int nx, int ny, int scales, int rows);
// boxes[s - 1] = (i0, j0, i1, j1) of scale s (the fast's Box: (nx, ny, -1, -1) when the mask is empty).
bool masks_pass(const ExecSlot& slot, const MaskInputs& in, std::vector<std::array<int, 4>>& boxes);
// The scale masks s in [1, scales) of the slot (planes of rows x cols pixels) to `use`.
void masks_download(const ExecSlot& slot, int rows, int cols, int scales, const UseMaskRows& use);
// The host's scale masks s in [1, scales) into the slot's scale_masks buffer, for a device search; false (nothing
// done) when the buffer is missing or too small.
bool masks_upload(const ExecSlot& slot, int rows, int cols, int scales, const LoadMaskRows& load);
// The host's padded PSF spectrum ([padNy][padNx/2 + 1] complex128) into the slot's psf_xfr buffer, for a device scale
// update whose PSF spectrum the host made; false (nothing done) when the buffer is missing or too small.
bool psf_upload(const ExecSlot& slot, int padNx, int padNy, const void* host);

// ---------------------------------------------------------------------------
// The passes on the residual (DESIGN §6.2). The residual is the slot's (ExecSlot::residual, nx * ny values of
// elemBytes, made valid there by the caller). Each returns false, having done nothing, when it stays on the host;
// a CUDA call that fails throws DeviceFailure.
// ---------------------------------------------------------------------------
// The residual's convolutions with the scales: rfft2_half of every row of double(residual), and
// per scale s in [1, scales) with rows (re[s] > rb[s]) the product mul(F[ky], mul(X_s[kx], Y_s[ky])), the backward
// columns and the c2r of the rows [rb[s], re[s]) with fct 1 / (nx ny).
struct ScaleRows {
    int nx = 0, ny = 0, scales = 0;  // scales: the initial scales, scale 0 among them (2 to kMaxScales)
    int elemBytes = 8;               // the residual's values: 4 (float32) or 8 (float64)
    const std::vector<std::complex<double>>* X = nullptr;  // per scale s (index s; 0 unused): nx/2 + 1
    const std::vector<std::complex<double>>* Y = nullptr;  // per scale s: ny, with the norm
    const int* rb = nullptr;  // per scale s: the first row and one past the last row (rb[s] = re[s]: none)
    const int* re = nullptr;
    // the residual's generation (its device copy's stamp, R7): a pass on the scales of the same generation takes
    // the residual's spectrum that the last one left in the slot's arena when no other pass used the arena since;
    // 0: unknown (made again)
    std::uint64_t residualStamp = 0;
};

// "search": per scale s with rows, row_extrema of each convolution row j in [rb[s], re[s]) on the columns
// [i0[s], i1[s]] of its scale mask (the slot's scale_masks bytes, scale s at (s - 1) N, as 0.0 or 1.0): the first
// strict largest and smallest v = row[i] * mask and their columns (-1: none), and v at i0[s] (the search's start
// when the box is the whole image and j = 0).
struct RowExtremaWords {
    double mx, mn, v0;
    std::int64_t mxI, mnI;
    std::int64_t pad;
};
static_assert(sizeof(RowExtremaWords) == 48, "RowExtremaWords is asp_exact.cu's RowExtremaOut");
bool search_fit(const ExecSlot& slot, int nx, int ny, int scales, int elemBytes);
// i0, i1: per scale s, the box's columns; out[s] gets re[s] - rb[s] rows (s >= 1 with rows; the others are cleared).
bool search_pass(const ExecSlot& slot, const ScaleRows& in, const int* i0, const int* i1,
                 std::vector<std::vector<RowExtremaWords>>& out);

// "noise": per scale s with rows, the convolution's values at the sampled pixels into vals[s], whose size is their
// number: pixels(s, k) writes their linear indices, in increasing order and every one on the rows [rb[s], re[s]). They
// go up into the slot's noise_idx buffer once per indexStamp (the plane's: they depend on its mask only, R4; 0: every
// call), and are asked for only then.
using NoisePixels = std::function<void(int s, std::int64_t* k)>;
bool noise_fit(const ExecSlot& slot, int nx, int ny, int scales, std::size_t samples, int elemBytes);
bool noise_pass(const ExecSlot& slot, const ScaleRows& in, const NoisePixels& pixels,
                std::vector<std::vector<double>>& vals, std::uint64_t indexStamp = 0);

// "scale_update": scaleUpdate of a scale component on the slot's residual and model (nx * ny values of elemBytes
// each): the product mul(mul(ay[ky], X[kx]), psf[ky][kx]) on the padded half spectrum (the slot's psf_xfr), the
// backward columns and the c2r of the rows j < ny with fct 1 / (padNx padNy), then for i < nx, j < ny
//   model(i, j) += T(sf * (gy[j] * rx[i])),  residual(i, j) = T(double(residual(i, j)) - sf * row_j[i]),
// with the flag word set when a value made is not finite.
struct UpdateInputs {
    int nx = 0, ny = 0, padNx = 0, padNy = 0;
    int elemBytes = 8;
    double scaleFactor = 0.0;
    const std::vector<std::complex<double>>* X = nullptr;   // padNx/2 + 1: rfft1d_half of the padded x profile
    const std::vector<std::complex<double>>* ay = nullptr;  // padNy: norm * Y[ky]
    const std::vector<double>* gy = nullptr;                // ny: norm * ry[j]
    const std::vector<double>* rx = nullptr;                // nx
};
bool scale_update_fit(const ExecSlot& slot, int nx, int ny, int padNx, int padNy, int elemBytes);
bool scale_update_pass(const ExecSlot& slot, const UpdateInputs& in);

// "residual_phase": residualComponentPhase's convolution of a box image (bx x by) with the PSF's spectrum on the box
// grid lx x ly ([ly][lx/2 + 1]), evaluated on the box: the grid rows j < by (the image's row, then +0), rfft2_half with
// the rows j >= by taking the zero-row spectrum, the product vmul(F, Pp), irfft2_half of the rows j < by, the columns
// i < bx. box_psf_upload puts the spectrum into the slot's arena, where it is until another pass uses the arena.
bool box_fit(const ExecSlot& slot, int bx, int by, int lx, int ly);
bool box_psf_upload(const ExecSlot& slot, int bx, int by, int lx, int ly, const void* psfFT);
bool box_convolve_pass(const ExecSlot& slot, int bx, int by, int lx, int ly, const LoadRows& load, const UseRows& use);

// "padded_convolve": the residual phase's write-back on the slot's residual: the convolution of acc (bx x by doubles,
// placed at the columns [i0, i0 + bx) of the padded grid's rows [j0, j0 + by); the other rows take the zero-row
// spectrum) with the slot's padded PSF spectrum (psf_xfr), the rows j < ny, then residual(i, j) = T(double(residual(i,
// j)) - row_j[i]) for i < nx, with the flag word set when a value made is not finite.
struct PaddedInputs {
    int nx = 0, ny = 0, padNx = 0, padNy = 0;
    int elemBytes = 8;
    int i0 = 0, j0 = 0, bx = 0, by = 0;
    const double* acc = nullptr;
};
bool padded_fit(const ExecSlot& slot, const PaddedInputs& in);
bool padded_convolve_pass(const ExecSlot& slot, const PaddedInputs& in);

// "objective": FastObjective's transforms of one evaluation on its grid lx x ly with the grid's PSF spectrum psf (a
// device address: the slot's psf_xfr in the padded branch, a cutout spectrum of the slot's cutouts cache otherwise):
// SA and SD from Gx, Hx (lx/2 + 1), Gy, Hy (ly), norm and dnorm, the backward columns and the c2r of the rows [r0, r0
// + nr), whose columns [c0, c0 + nc) `use` gets (the convolution's and the derivative's).
struct ObjectiveGrid {
    int lx, ly;
    bool padded;  // the padded branch
    const std::vector<std::complex<double>>* Gx;
    const std::vector<std::complex<double>>* Hx;
    const std::vector<std::complex<double>>* Gy;
    const std::vector<std::complex<double>>* Hy;
    double norm, dnorm;
    int r0, nr, c0, nc;
};
bool objective_fit(const ExecSlot& slot, int lx, int ly, int nr, int nc);
bool objective_pass(const ExecSlot& slot, const ObjectiveGrid& in, cudadrv::CUdeviceptr psf, const UseRowPairs& use);
// A host spectrum (bytes) into the device address dst on the slot's stream (the objective's cutout cache).
void spectrum_upload(const ExecSlot& slot, cudadrv::CUdeviceptr dst, const void* host, std::size_t bytes);

// ---------------------------------------------------------------------------
// The executor's own check (the dev module's _exec_check): aspfft::rfft2_half and irfft2_half of a grid on a slot,
// its arena holding the image, the spectrum, the work spectrum, the flags and the tables.
// ---------------------------------------------------------------------------
struct ExecInfo {
    bool device = false;  // false: the grid stays on the host (reason), nothing was done
    std::string reason;
    std::string rowLayout;                // "shared" or "global"
    std::int64_t rowBlocks = 0;           // the blocks of the main row launch
    std::int64_t resident = 0;            // the row kernel's resident blocks (global layout)
    std::size_t rowWorkBytes = 0;         // the global rows' work array
    std::size_t arenaBytes = 0;           // the arena the check took
    bool usesWork = false;
};
// x: [ny][nx] float64; skip: ny flags (1: the row is all +0) or null; out: [ny][nx/2 + 1] complex128.
ExecInfo exec_rfft2_half(const ExecSlot& slot, const double* x, int nx, int ny, const unsigned char* skip,
                         std::complex<double>* out);
// spec: [ny][nx/2 + 1] complex128 (not written); out: [r1 - r0][nx] float64, the rows [r0, r1).
ExecInfo exec_irfft2_half(const ExecSlot& slot, const std::complex<double>* spec, int nx, int ny, int r0, int r1,
                          double* out);

}  // namespace aspdev
