#include "array_dtype.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "../include/mtmfs_clean.hpp"

namespace py = pybind11;

namespace {

// Compare dtype values: pickle/Dask may reconstruct an equivalent NumPy dtype
// with a different descriptor object, while the underlying buffer is unchanged.

template <typename T>
py::buffer_info check_array(py::array& arr, const char* name, const std::vector<py::ssize_t>& shape, bool writable) {
    astroviper::require_dtype<T>(arr, name);
    if (!(arr.flags() & py::array::c_style))
        throw std::runtime_error(std::string(name) + " must be C-contiguous (no copy is made)");
    if (writable && !arr.writeable())
        throw std::runtime_error(std::string(name) + " must be writeable (modified in place)");
    py::buffer_info info = arr.request(writable);
    const int ndim = static_cast<int>(shape.size());
    if (info.ndim != ndim)
        throw std::runtime_error(std::string(name) + " must be a " + std::to_string(ndim) + "-D array");
    for (int d = 0; d < ndim; ++d)
        if (info.shape[d] != shape[d]) {
            std::string want = "(";
            for (int e = 0; e < ndim; ++e) want += std::to_string(shape[e]) + (e + 1 < ndim ? ", " : ")");
            throw std::runtime_error(std::string(name) + " has wrong shape; expected " + want);
        }
    return info;
}

// A Taylor stack, whose terms may lie farther apart than a plane.
template <typename T>
py::buffer_info check_taylor_stack(py::array& arr, const char* name, const std::vector<py::ssize_t>& shape,
                                   bool writable) {
    astroviper::require_dtype<T>(arr, name);
    if (writable && !arr.writeable())
        throw std::runtime_error(std::string(name) + " must be writeable (modified in place)");
    py::buffer_info info = arr.request(writable);
    if (info.ndim != 3) throw std::runtime_error(std::string(name) + " must be a 3-D array");
    for (int d = 0; d < 3; ++d)
        if (info.shape[d] != shape[d])
            throw std::runtime_error(std::string(name) + " has wrong shape; expected (" + std::to_string(shape[0]) +
                                     ", " + std::to_string(shape[1]) + ", " + std::to_string(shape[2]) + ")");

    const py::ssize_t itemsize = static_cast<py::ssize_t>(sizeof(T));
    const py::ssize_t plane_bytes = shape[1] * shape[2] * itemsize;
    if (info.strides[2] != itemsize || info.strides[1] != shape[2] * itemsize ||
        (shape[0] > 1 && (info.strides[0] < plane_bytes || info.strides[0] % itemsize != 0)))
        throw std::runtime_error(std::string(name) + " spatial planes must be C-contiguous with a positive "
                                 "Taylor-term stride (no copy is made)");
    return info;
}

// Its distance of the terms in values, or 0 (one plane) for a stack of one term.
template <typename T>
std::ptrdiff_t term_stride(const py::buffer_info& stack) {
    return stack.shape[0] > 1 ? stack.strides[0] / static_cast<py::ssize_t>(sizeof(T)) : 0;
}

struct MemoryInterval {
    std::uintptr_t begin;
    std::uintptr_t end;
};

MemoryInterval memory_interval(const py::buffer_info& info) {
    std::uintptr_t extent = static_cast<std::uintptr_t>(info.itemsize);
    for (py::ssize_t d = 0; d < info.ndim; ++d) {
        if (info.strides[d] < 0) throw std::runtime_error("negative array strides are not supported");
        if (info.shape[d] > 0)
            extent += static_cast<std::uintptr_t>((info.shape[d] - 1) * info.strides[d]);
    }
    const auto begin = reinterpret_cast<std::uintptr_t>(info.ptr);
    return {begin, begin + extent};
}

void stack_dims(const py::array& stack, const char* name, int& n, int& ny, int& nx, bool psf_stack = false) {
    if (stack.ndim() != 3) throw std::runtime_error(std::string(name) + " must be a 3-D array (nterms, ny, nx)");
    const py::ssize_t nplanes = stack.shape(0);
    if (nplanes < 1) throw std::runtime_error(std::string(name) + " must have at least one plane");
    if (psf_stack && nplanes % 2 == 0)
        throw std::runtime_error("psf must have an odd number of planes (2*nterms-1)");
    // Limit fitted Taylor terms, not the PSF's 2*nterms-1 planes.
    const py::ssize_t nterms = psf_stack ? nplanes / 2 + 1 : nplanes;
    if (nterms > mtmfs::kMaxTaylorTerms)
        throw std::runtime_error(std::string(name) + " has too many Taylor terms (max " +
                                 std::to_string(mtmfs::kMaxTaylorTerms) + ")");
    n = static_cast<int>(stack.shape(0));
    ny = static_cast<int>(stack.shape(1));
    nx = static_cast<int>(stack.shape(2));
    if (ny < 2 || nx < 2) throw std::runtime_error(std::string(name) + " image dimensions must be >= 2 pixels");
}

py::array_t<double> hessian_array(const std::vector<double>& m, int nscales, int nterms) {
    py::array_t<double> out({nscales, nterms, nterms});
    std::memcpy(out.mutable_data(), m.data(), sizeof(double) * m.size());
    return out;
}

py::array_t<double> vector_array(const std::vector<double>& values) {
    py::array_t<double> out(values.size());
    std::memcpy(out.mutable_data(), values.data(), sizeof(double) * values.size());
    return out;
}

// What prepare_psf() returns, for clean() in the place of the array. It works for one call at a time.
struct PreparedPsf {
    template <typename T>
    using Responses = std::shared_ptr<mtmfs::PsfResponses<T>>;
    std::variant<Responses<float>, Responses<double>> responses;
    std::mutex in_use;
};

template <typename T>
std::unique_ptr<PreparedPsf> prepare_impl(py::array psf, const std::vector<float>& scales, int processing_function_threads,
                                          PreparedPsf* earlier) {
    int npsf, ny, nx;
    stack_dims(psf, "psf", npsf, ny, nx, true);
    py::buffer_info pi = check_taylor_stack<T>(psf, "psf", {npsf, ny, nx}, false);
    auto prepared = std::make_unique<PreparedPsf>();
    py::gil_scoped_release release;
    PreparedPsf::Responses<T> memory;
    if (earlier != nullptr) {
        const std::lock_guard<std::mutex> lock(earlier->in_use);
        if (auto* responses = std::get_if<PreparedPsf::Responses<T>>(&earlier->responses)) memory = std::move(*responses);
        earlier->responses = PreparedPsf::Responses<T>();  // empty, and freed if it has another type
    }
    prepared->responses = mtmfs::prepare_psf<T>(static_cast<const T*>(pi.ptr), npsf / 2 + 1, nx, ny, scales,
                                                processing_function_threads, term_stride<T>(pi), std::move(memory));
    return prepared;
}

std::unique_ptr<PreparedPsf> prepare_dispatch(py::array psf, const std::vector<float>& scales,
                                              int processing_function_threads, PreparedPsf* earlier) {
    if (psf.dtype().equal(py::dtype::of<float>()))
        return prepare_impl<float>(psf, scales, processing_function_threads, earlier);
    if (psf.dtype().equal(py::dtype::of<double>()))
        return prepare_impl<double>(psf, scales, processing_function_threads, earlier);
    throw std::runtime_error(astroviper::dtype_error(psf, "psf", "float32 or float64"));
}

template <typename T>
py::dict clean_impl(py::array residual, py::object psf_obj, py::array model, py::object mask_obj,
                    const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated, double gain,
                    double threshold_per_cycle, double mask_threshold, int max_iter_divergence,
                    double divergence_rms_factor, double divergence_peak_factor,
                    bool record_iteration_history, int processing_function_threads, bool all_terms,
                    bool update_residual) {
    int nterms, ny, nx;
    stack_dims(residual, "residual", nterms, ny, nx);
    const std::vector<py::ssize_t> stack = {nterms, ny, nx};
    const std::vector<py::ssize_t> psf_shape = {2 * nterms - 1, ny, nx};

    py::buffer_info ri = check_taylor_stack<T>(residual, "residual", stack, true);
    py::buffer_info mi = check_taylor_stack<T>(model, "model", stack, true);
    PreparedPsf* const prepared = py::isinstance<PreparedPsf>(psf_obj) ? psf_obj.cast<PreparedPsf*>() : nullptr;
    py::array psf;
    py::buffer_info pi;
    if (prepared == nullptr) {
        // No py::cast, as for the mask.
        if (!py::isinstance<py::array>(psf_obj)) throw py::type_error("psf must be a numpy.ndarray or a PreparedPsf");
        psf = py::reinterpret_borrow<py::array>(psf_obj);
        pi = check_taylor_stack<T>(psf, "psf", psf_shape, false);
    }
    auto overlaps = [](const py::buffer_info& a, const py::buffer_info& b) {
        const MemoryInterval ai = memory_interval(a);
        const MemoryInterval bi = memory_interval(b);
        return ai.begin < bi.end && bi.begin < ai.end;
    };
    if (overlaps(ri, mi))
        throw std::runtime_error("residual and model must be distinct, non-overlapping arrays");
    if (prepared == nullptr && (overlaps(ri, pi) || overlaps(mi, pi)))
        throw std::runtime_error("writable residual and model arrays must not overlap psf");

    deconvolvers::CleanMask<T> mask;
    py::array mask_arr;
    py::buffer_info ki;
    if (!mask_obj.is_none()) {
        // No py::cast: it would silently copy a list or other array-like into a new array.
        if (!py::isinstance<py::array>(mask_obj)) throw py::type_error("mask must be a numpy.ndarray or None");
        mask_arr = py::reinterpret_borrow<py::array>(mask_obj);
        if (mask_arr.size() > 0) {
            if (mask_arr.dtype().equal(py::dtype::of<bool>())) {
                ki = check_array<bool>(mask_arr, "mask", {ny, nx}, false);
                mask.flags = static_cast<const bool*>(ki.ptr);
            } else {
                ki = check_array<T>(mask_arr, "mask", {ny, nx}, false);
                mask.values = static_cast<const T*>(ki.ptr);
            }
        }
    }
    if (mask.given() && (overlaps(ri, ki) || overlaps(mi, ki)))
        throw std::runtime_error("writable residual and model arrays must not overlap mask");

    T* res = static_cast<T*>(ri.ptr);
    T* mod = static_cast<T*>(mi.ptr);
    const T* psf_ptr = static_cast<const T*>(pi.ptr);
    const std::ptrdiff_t psf_stride = prepared == nullptr ? term_stride<T>(pi) : 0;

    deconvolvers::DivergenceControl<T> divergence;
    divergence.max_iter_divergence = max_iter_divergence;
    divergence.rms_factor = divergence_rms_factor;
    divergence.peak_factor = static_cast<T>(divergence_peak_factor);
    mtmfs::CleanResult<T> result;
    {
        py::gil_scoped_release release;
        std::unique_lock<std::mutex> lock;
        mtmfs::PsfResponses<T>* responses = nullptr;
        if (prepared != nullptr) {
            lock = std::unique_lock<std::mutex>(prepared->in_use);
            const auto* const of_type = std::get_if<PreparedPsf::Responses<T>>(&prepared->responses);
            responses = of_type == nullptr ? nullptr : of_type->get();
            if (responses == nullptr)
                throw std::invalid_argument("the psf was prepared for another dtype, or given to prepare_psf as earlier");
        }
        result = mtmfs::clean<T>(res, mod, psf_ptr, mask, nterms, nx, ny, scales, small_scale_bias,
                                 max_iter_per_cycle_updated, static_cast<T>(gain), static_cast<T>(threshold_per_cycle),
                                 static_cast<T>(mask_threshold), divergence,
                                 {term_stride<T>(ri), term_stride<T>(mi), psf_stride},
                                 record_iteration_history, processing_function_threads, all_terms,
                                 update_residual, responses);
    }

    const int nscales = static_cast<int>(result.scales.size());
    py::dict out;
    out["iterations_performed"] = result.iterations;
    out["peak_residual"] = result.peak_residual;
    out["model_flux"] = result.model_flux;
    out["converged"] = (result.stop_code == mtmfs::kStopThreshold);
    out["diverged"] = (result.stop_code == mtmfs::kStopDiverged);
    out["stop_code"] = result.stop_code;
    out["scales"] = result.scales;
    out["small_scale_bias"] = result.small_scale_bias;
    out["psf_support"] = result.psf_support;
    out["hessian"] = hessian_array(result.hessian, nscales, nterms);
    out["inverse_hessian"] = hessian_array(result.inverse_hessian, nscales, nterms);
    out["hessian_condition_number"] = vector_array(result.hessian_condition_number);
    out["n_point_components"] = result.n_point_components;
    out["n_scale_components"] = result.n_scale_components;
    if (record_iteration_history) {
        out["iteration_peak_residual"] = vector_array(result.history_peak);
        out["iteration_residual_rms"] = vector_array(result.history_rms);
        out["iteration_component_l"] = vector_array(result.history_l);
        out["iteration_component_m"] = vector_array(result.history_m);
        out["iteration_component_scale"] = vector_array(result.history_scale);
        out["iteration_component_flux"] = vector_array(result.history_flux);
    }
    return out;
}

static py::dict clean_dispatch(py::array residual, py::object psf, py::array model, py::object mask,
                               const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated,
                               double gain, double threshold_per_cycle, double mask_threshold,
                               int max_iter_divergence, double divergence_rms_factor,
                               double divergence_peak_factor, bool record_iteration_history,
                               int processing_function_threads, bool all_terms, bool update_residual) {
    if (residual.dtype().equal(py::dtype::of<float>()))
        return clean_impl<float>(residual, psf, model, mask, scales, small_scale_bias, max_iter_per_cycle_updated, gain,
                                 threshold_per_cycle, mask_threshold, max_iter_divergence,
                                 divergence_rms_factor, divergence_peak_factor, record_iteration_history,
                                 processing_function_threads, all_terms, update_residual);
    if (residual.dtype().equal(py::dtype::of<double>()))
        return clean_impl<double>(residual, psf, model, mask, scales, small_scale_bias, max_iter_per_cycle_updated, gain,
                                  threshold_per_cycle, mask_threshold, max_iter_divergence,
                                  divergence_rms_factor, divergence_peak_factor, record_iteration_history,
                                  processing_function_threads, all_terms, update_residual);
    throw std::runtime_error(astroviper::dtype_error(residual, "residual", "float32 or float64"));
}

template <typename T>
py::dict hessian_impl(py::array psf, const std::vector<float>& scales, float small_scale_bias) {
    int npsf, ny, nx;
    stack_dims(psf, "psf", npsf, ny, nx, true);
    const int nterms = npsf / 2 + 1;
    py::buffer_info pi = check_taylor_stack<T>(psf, "psf", {npsf, ny, nx}, false);

    std::vector<float> eff = scales;
    std::vector<double> H, invH, condition_number;
    int support = 0;
    int rc;
    {
        py::gil_scoped_release release;
        rc = mtmfs::taylor_hessian<T>(static_cast<const T*>(pi.ptr), nterms, nx, ny, eff, small_scale_bias, H, invH,
                                      condition_number, support, term_stride<T>(pi));
    }
    if (rc == mtmfs::kSingularHessian)
        throw std::runtime_error(
            "MT-Cleaner error : Non-invertible Hessian. Please check if the multi-frequency data "
            "selection is appropriate for a polynomial fit of the desired order.");

    py::dict out;
    out["hessian"] = hessian_array(H, static_cast<int>(eff.size()), nterms);
    out["inverse_hessian"] = hessian_array(invH, static_cast<int>(eff.size()), nterms);
    out["hessian_condition_number"] = vector_array(condition_number);
    out["scales"] = eff;
    out["small_scale_bias"] = mtmfs::clamp_small_scale_bias(small_scale_bias);
    out["psf_support"] = support;
    out["nterms"] = nterms;
    return out;
}

static py::dict hessian_dispatch(py::array psf, const std::vector<float>& scales, float small_scale_bias) {
    if (psf.dtype().equal(py::dtype::of<float>())) return hessian_impl<float>(psf, scales, small_scale_bias);
    if (psf.dtype().equal(py::dtype::of<double>())) return hessian_impl<double>(psf, scales, small_scale_bias);
    throw std::runtime_error(astroviper::dtype_error(psf, "psf", "float32 or float64"));
}

template <typename T>
void principal_impl(py::array residual, py::array inverse_hessian) {
    int nterms, ny, nx;
    stack_dims(residual, "residual", nterms, ny, nx);
    py::buffer_info ri = check_array<T>(residual, "residual", {nterms, ny, nx}, true);
    py::buffer_info hi = check_array<double>(inverse_hessian, "inverse_hessian", {nterms, nterms}, false);
    py::gil_scoped_release release;
    mtmfs::principal_solution<T>(static_cast<T*>(ri.ptr), static_cast<const double*>(hi.ptr), nterms, nx, ny);
}

static void principal_dispatch(py::array residual, py::array inverse_hessian) {
    if (residual.dtype().equal(py::dtype::of<float>()))
        principal_impl<float>(residual, inverse_hessian);
    else if (residual.dtype().equal(py::dtype::of<double>()))
        principal_impl<double>(residual, inverse_hessian);
    else
        throw std::runtime_error(astroviper::dtype_error(residual, "residual", "float32 or float64"));
}

}  // namespace

PYBIND11_MODULE(_mtmfs_ext, m) {
    m.doc() =
        "Multi-Term Multi-Frequency Synthesis (MTMFS) CLEAN -- casacore-free port of "
        "CASA SDAlgorithmMSMFS / MultiTermMatrixCleaner as stateless free functions. "
        "Python owns the arrays; residual and model are updated in place with no copies.";

    py::class_<PreparedPsf>(m, "PreparedPsf",
                            "What prepare_psf() makes of a point spread function and of the scales, for clean() in the "
                            "place of the array. A call of clean waits until another one with it has ended.");

    m.def("prepare_psf", &prepare_dispatch,
          "What clean() makes of a (2*nterms-1, ny, nx) PSF stack and of the scales, for several calls with the same "
          "ones: this is the largest part of the work of a call with few components. Such a call gives the same bits as "
          "one with the array. scales and the layout of psf are those of clean, and psf is not needed after the call. "
          "earlier is a PreparedPsf that is no longer needed, or None: its memory is used again where the dtype, the "
          "shape and the scales are the same, and freed first where they are not.",
          py::arg("psf"), py::arg("scales") = std::vector<float>{}, py::arg("processing_function_threads") = 1,
          py::arg("earlier") = py::none());

    m.def("clean", &clean_dispatch,
          "One MTMFS model update in place, with 1 <= nterms <= 4. residual and model are (nterms, ny, nx) "
          "writeable arrays of the same dtype (float32 or float64), and psf is (2*nterms-1, ny, nx), read-only, or a "
          "PreparedPsf for these pixels and scales, which needs update_residual=False. "
          "Each spatial plane must be C-contiguous; the Taylor-term axis may be strided, so that views into larger "
          "images are used without a copy. mask is an optional (ny, nx) array of the same "
          "dtype or bool, or None. scales are pixel sizes (empty -> [0]; otherwise 0 is required; sorted and de-duplicated; "
          "sizes larger than half the image are dropped). small_scale_bias is clamped to "
          "[-1, 1]. gain <= 0 selects casacore adaptive gain. max_iter_per_cycle_updated [CASA cycleniter] caps "
          "the components added in this call. The call stops when max |residual[0] convolved with the smallest "
          "scale| over that scale's mask, divided by hessian[0, 0, 0] (the PSF peak when the smallest scale "
          "is 0), falls below threshold_per_cycle; that estimate is updated only inside the psf_support "
          "patch, so the returned residual can still exceed threshold_per_cycle. "
          "mask_threshold > 0 binarises each scale-convolved mask at 0.1 (its value is otherwise unused). The "
          "call also stops as diverged (stop_code 4) on the divergence test shared with the other "
          "deconvolvers, applied to that estimate and to the sum of the squares of the same masked image: "
          "its RMS above divergence_rms_factor times its lowest value for max_iter_divergence consecutive "
          "components, its peak above divergence_peak_factor times its starting value, or a peak that is "
          "not finite (max_iter_divergence < 0 disables the first two tests). The "
          "residual is updated at the end of the call: minus the convolution of the new components with the "
          "PSF, which is 0 beyond its end, so that a component near one edge does not change the opposite edge. "
          "With update_residual=False this is left out, and residual and peak_residual stay those of the start: "
          "for a caller that subtracts the components itself. "
          "processing_function_threads is the most threads each of its FFTs uses, and the update of the searches "
          "after a component (fewer on small images and masks); a count below 1 runs one, and the results do not "
          "depend on the count. "
          "With all_terms the estimate that stops the call is the size of the residual of all Taylor terms at "
          "a pixel, sqrt(R^T H^-1 R) with the hessian H of scale 0, in place of |residual[0]| / hessian[0, 0, 0]: "
          "for the threshold, for the divergence test, and in peak_residual, iteration_peak_residual and "
          "iteration_residual_rms. It is where a component can take most away, and for an emission with a "
          "spectrum through zero residual[0] does not show it. "
          "Returns a dict with "
          "iterations_performed, peak_residual (max |residual[0]*mask|, not divided by the PSF peak), model_flux "
          "(sum of model[0]), converged (engine stop on threshold_per_cycle or empty search), diverged, "
          "stop_code (0 did not run, 1 spent max_iter_per_cycle_updated, 2 reached threshold_per_cycle or "
          "nothing left to clean, 4 diverged), scales, small_scale_bias, psf_support, hessian, inverse_hessian, the per-scale "
          "infinity-norm hessian_condition_number, and the components of scale 0 and of larger scales "
          "(n_point_components, n_scale_components). With record_iteration_history also, per component, "
          "iteration_peak_residual (the signed peak of the estimate the threshold test uses before it), "
          "iteration_residual_rms (the RMS of that estimate over the same mask after it, in the same units), "
          "iteration_component_l and iteration_component_m (its pixel), iteration_component_scale (its scale "
          "in pixels) and iteration_component_flux (its Taylor-0 flux).",
          py::arg("residual"), py::arg("psf"), py::arg("model"), py::arg("mask") = py::none(),
          py::arg("scales") = std::vector<float>{}, py::arg("small_scale_bias") = 0.0f,
          py::arg("max_iter_per_cycle_updated") = 100, py::arg("gain") = 0.1, py::arg("threshold_per_cycle") = 0.0,
          py::arg("mask_threshold") = 0.9,
          py::arg("max_iter_divergence") = -1, py::arg("divergence_rms_factor") = 1.0,
          py::arg("divergence_peak_factor") = 1.0, py::arg("record_iteration_history") = false,
          py::arg("processing_function_threads") = 1, py::arg("all_terms") = false,
          py::arg("update_residual") = true);

    m.def("hessian", &hessian_dispatch,
          "Taylor Hessians and inverses for a (2*nterms-1, ny, nx) PSF stack, with 1 <= nterms <= 4, whose "
          "Taylor-term axis may be strided. Returns a dict "
          "with hessian and inverse_hessian of shape (nscales, nterms, nterms) float64, the per-scale "
          "infinity-norm hessian_condition_number, plus scales, small_scale_bias, psf_support and nterms.",
          py::arg("psf"), py::arg("scales") = std::vector<float>{}, py::arg("small_scale_bias") = 0.0f);

    m.def("principal_solution", &principal_dispatch,
          "For 1 <= nterms <= 4, replace residual in place by the principal solution "
          "residual[t1] = sum_t2 inverse_hessian[t1, t2] * residual[t2]. "
          "inverse_hessian is (nterms, nterms) float64 (the delta-function scale inverse).",
          py::arg("residual"), py::arg("inverse_hessian"));
}
