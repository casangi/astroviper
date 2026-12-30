#include "array_dtype.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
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

template <typename T>
py::buffer_info check_strided_residual(py::array& arr, const std::vector<py::ssize_t>& shape) {
    astroviper::require_dtype<T>(arr, "residual");
    if (!arr.writeable()) throw std::runtime_error("residual must be writeable (modified in place)");
    py::buffer_info info = arr.request(true);
    if (info.ndim != 3) throw std::runtime_error("residual must be a 3-D array");
    for (int d = 0; d < 3; ++d)
        if (info.shape[d] != shape[d])
            throw std::runtime_error("residual has wrong shape; expected (" + std::to_string(shape[0]) + ", " +
                                     std::to_string(shape[1]) + ", " + std::to_string(shape[2]) + ")");

    const py::ssize_t itemsize = static_cast<py::ssize_t>(sizeof(T));
    const py::ssize_t plane_bytes = shape[1] * shape[2] * itemsize;
    if (info.strides[2] != itemsize || info.strides[1] != shape[2] * itemsize ||
        info.strides[0] < plane_bytes || info.strides[0] % itemsize != 0)
        throw std::runtime_error(
            "residual spatial planes must be C-contiguous with a positive Taylor-term stride (no copy is made)");
    return info;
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

template <typename T>
py::dict clean_impl(py::array residual, py::array psf, py::array model, py::object mask_obj,
                    const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated, double gain,
                    double threshold_per_cycle, double mask_threshold, int max_iter_divergence,
                    double divergence_rms_factor, double divergence_peak_factor,
                    bool record_iteration_history, int processing_function_threads, py::object cached, std::size_t patch_budget) {
    int nterms, ny, nx;
    stack_dims(residual, "residual", nterms, ny, nx);
    const std::vector<py::ssize_t> stack = {nterms, ny, nx};
    const std::vector<py::ssize_t> psf_shape = {2 * nterms - 1, ny, nx};

    py::buffer_info ri = check_strided_residual<T>(residual, stack);
    py::buffer_info mi = check_array<T>(model, "model", stack, true);
    py::buffer_info pi = check_array<T>(psf, "psf", psf_shape, false);
    auto overlaps = [](const py::buffer_info& a, const py::buffer_info& b) {
        const MemoryInterval ai = memory_interval(a);
        const MemoryInterval bi = memory_interval(b);
        return ai.begin < bi.end && bi.begin < ai.end;
    };
    if (overlaps(ri, mi))
        throw std::runtime_error("residual and model must be distinct, non-overlapping arrays");
    if (overlaps(ri, pi) || overlaps(mi, pi))
        throw std::runtime_error("writable residual and model arrays must not overlap psf");

    const T* mask_ptr = nullptr;
    py::array mask_arr;
    py::buffer_info ki;
    if (!mask_obj.is_none()) {
        // No py::cast: it would silently copy a list or other array-like into a new array.
        if (!py::isinstance<py::array>(mask_obj)) throw py::type_error("mask must be a numpy.ndarray or None");
        mask_arr = py::reinterpret_borrow<py::array>(mask_obj);
        if (mask_arr.size() > 0) {
            ki = check_array<T>(mask_arr, "mask", {ny, nx}, false);
            mask_ptr = static_cast<const T*>(ki.ptr);
        }
    }
    if (mask_ptr != nullptr && (overlaps(ri, ki) || overlaps(mi, ki)))
        throw std::runtime_error("writable residual and model arrays must not overlap mask");

    T* res = static_cast<T*>(ri.ptr);
    T* mod = static_cast<T*>(mi.ptr);
    const T* psf_ptr = static_cast<const T*>(pi.ptr);

    deconvolvers::DivergenceControl<T> divergence;
    divergence.max_iter_divergence = max_iter_divergence;
    divergence.rms_factor = divergence_rms_factor;
    divergence.peak_factor = static_cast<T>(divergence_peak_factor);
    mtmfs::StaticSetup<T> setup;
    setup.budget = patch_budget;
    if (!cached.is_none()) {
        auto arrays = cached.cast<py::tuple>();
        if (arrays.size() != 4) throw py::value_error("incomplete MT-MFS setup");
        const auto ns = static_cast<py::ssize_t>(mtmfs::effective_scales(scales, nx, ny).size());
        auto borrow = [&](int i, auto sample, const std::vector<py::ssize_t>& shape) {
            using V = decltype(sample);
            if (!py::isinstance<py::array>(arrays[i])) throw py::type_error("expected an MT-MFS setup array");
            auto a = py::reinterpret_borrow<py::array>(arrays[i]);
            auto info = check_array<V>(a, "MT-MFS setup", shape, false);
            if (reinterpret_cast<std::uintptr_t>(info.ptr) % alignof(V) || overlaps(ri, info) || overlaps(mi, info))
                throw py::value_error("unaligned or overlapping MT-MFS setup");
            return static_cast<const V*>(info.ptr);
        };
        setup.hessian = borrow(0, double{}, {ns, nterms, nterms});
        setup.inverse = borrow(1, double{}, {ns, nterms, nterms});
        setup.condition = borrow(2, double{}, {ns});
        if (!arrays[3].is_none()) {
            auto patches = py::cast<py::array>(arrays[3]);
            if (patches.ndim() != 2) throw py::value_error("expected 2-D MT-MFS patch bank");
            setup.patches = borrow(3, T{}, {patches.shape(0), patches.shape(1)});
            setup.patch_count = patches.shape(0);
            setup.patch_area = patches.shape(1);
        }
    }
    mtmfs::CleanResult<T> result;
    {
        py::gil_scoped_release release;
        result = mtmfs::clean<T>(res, mod, psf_ptr, mask_ptr, nterms, nx, ny, scales, small_scale_bias,
                                 max_iter_per_cycle_updated, static_cast<T>(gain), static_cast<T>(threshold_per_cycle),
                                 static_cast<T>(mask_threshold), divergence,
                                 ri.strides[0] / static_cast<py::ssize_t>(sizeof(T)), record_iteration_history,
                                 processing_function_threads, setup);
    }

    const int nscales = static_cast<int>(result.scales.size());
    py::dict out;
    if (!result.response_patches.empty()) {
        const auto n = static_cast<py::ssize_t>(result.response_patches.size());
        const auto area = static_cast<py::ssize_t>(result.response_patches.front().size());
        py::array_t<T> patches({n, area});
        for (py::ssize_t i = 0; i < n; ++i)
            std::copy_n(result.response_patches[i].data(), area, patches.mutable_data(i, 0));
        out["_response_patches"] = patches;
    }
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

static py::dict clean_dispatch(py::array residual, py::array psf, py::array model, py::object mask,
                               const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated,
                               double gain, double threshold_per_cycle, double mask_threshold,
                               int max_iter_divergence, double divergence_rms_factor,
                               double divergence_peak_factor, bool record_iteration_history,
                               int processing_function_threads, py::object cached, std::size_t patch_budget) {
    if (residual.dtype().equal(py::dtype::of<float>()))
        return clean_impl<float>(residual, psf, model, mask, scales, small_scale_bias, max_iter_per_cycle_updated, gain,
                                 threshold_per_cycle, mask_threshold, max_iter_divergence,
                                 divergence_rms_factor, divergence_peak_factor, record_iteration_history,
                                 processing_function_threads, cached, patch_budget);
    if (residual.dtype().equal(py::dtype::of<double>()))
        return clean_impl<double>(residual, psf, model, mask, scales, small_scale_bias, max_iter_per_cycle_updated, gain,
                                  threshold_per_cycle, mask_threshold, max_iter_divergence,
                                  divergence_rms_factor, divergence_peak_factor, record_iteration_history,
                                  processing_function_threads, cached, patch_budget);
    throw std::runtime_error(astroviper::dtype_error(residual, "residual", "float32 or float64"));
}

template <typename T>
py::dict hessian_impl(py::array psf, const std::vector<float>& scales, float small_scale_bias) {
    int npsf, ny, nx;
    stack_dims(psf, "psf", npsf, ny, nx, true);
    const int nterms = npsf / 2 + 1;
    py::buffer_info pi = check_array<T>(psf, "psf", {npsf, ny, nx}, false);

    std::vector<float> eff = scales;
    std::vector<double> H, invH, condition_number;
    int support = 0;
    int rc;
    {
        py::gil_scoped_release release;
        rc = mtmfs::taylor_hessian<T>(static_cast<const T*>(pi.ptr), nterms, nx, ny, eff, small_scale_bias, H, invH,
                                      condition_number, support);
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

    m.def("clean", &clean_dispatch,
          "One MTMFS model update in place, with 1 <= nterms <= 4. residual and model are (nterms, ny, nx) "
          "writeable arrays of the same dtype (float32 or float64). Each residual spatial plane must be "
          "C-contiguous; the Taylor-term axis may be strided so views into a larger image are updated without "
          "a copy. model must be fully C-contiguous. psf is "
          "(2*nterms-1, ny, nx), read-only. mask is an optional (ny, nx) array of the same "
          "dtype, or None. scales are pixel sizes (empty -> [0]; otherwise 0 is required; sorted and de-duplicated; "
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
          "residual is updated at the end of the call by a circular FFT convolution of the new components "
          "with the PSF. processing_function_threads is the most threads each of its FFTs uses (fewer on small "
          "images); a count below 1 runs one, and the results do not depend on the count. "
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
          py::arg("processing_function_threads") = 1, py::arg("_static_setup") = py::none(),
          py::arg("_patch_budget") = 0);

    m.def("hessian", &hessian_dispatch,
          "Taylor Hessians and inverses for a (2*nterms-1, ny, nx) PSF stack, with 1 <= nterms <= 4. Returns a dict "
          "with hessian and inverse_hessian of shape (nscales, nterms, nterms) float64, the per-scale "
          "infinity-norm hessian_condition_number, plus scales, small_scale_bias, psf_support and nterms.",
          py::arg("psf"), py::arg("scales") = std::vector<float>{}, py::arg("small_scale_bias") = 0.0f);

    m.def("principal_solution", &principal_dispatch,
          "For 1 <= nterms <= 4, replace residual in place by the principal solution "
          "residual[t1] = sum_t2 inverse_hessian[t1, t2] * residual[t2]. "
          "inverse_hessian is (nterms, nterms) float64 (the delta-function scale inverse).",
          py::arg("residual"), py::arg("inverse_hessian"));
}
