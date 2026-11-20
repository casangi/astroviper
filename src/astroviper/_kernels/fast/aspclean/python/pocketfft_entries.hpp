#pragma once

// Private test entries of the exact pocketfft port on the GPU (asp=gpu stage
// 2a): the plans the port runs (pocketfft_plans.hpp) and the oracles it is
// tested against, the public transforms of the header the reference uses
// (pocketfft_hdronly.h through the reference's asp_fft.hpp). Not part of
// asp=fast: its clean and clean_cube do not reach them. They are added to this
// module by bindings.cpp until the second module of asp=gpu (_aspclean_dev_ext)
// exists; there they move inside its #if ASP_DEVICE block.
//  * _pocketfft_plan(n, real): pocketfft's plan of a line of length n, as a
//    dict: "kind" (cfftp, rfftp or bluestein), "bluestein_n2", "supported",
//    per factor ("factors" = ip, "l1", "ido", "tw_offset", "tw_count",
//    "tws_offset", "tws_count", in items of "twiddles"), "twsize",
//    "twiddles" (complex128 for cfftp, float64 for rfftp: the header's
//    table index for index), and "forward"/"backward": the passes in the
//    order they run ("factor", "in", "out": 0 the line, 1 its scratch) and
//    the "result" buffer.
//  * _pocketfft_constants(): the pass constants by name.
//  * _pocketfft_column_schedule(n, forward, in_place=False): the launches of
//    the device's complex column engine for lines of length n
//    (pocketfft_plans::column_schedule), as a dict: "n", "forward",
//    "in_place", "uses_scratch", per launch "kernel" (a list of name
//    expressions), "factor", "ip", "l1", "ido", "tw", "src", "dst" (0 the
//    input, 1 the output, 2 the scratch), "scale" (0 never, 1 unless fct is
//    1, 2 always) and "items" (threads per column), and the plan's complex
//    "twiddles". ValueError for a length that stays on the host.
//  * _pocketfft_column_kernels(): the name expressions of the column engine's
//    kernels.
//  * _pocketfft_row_schedule(n, forward, shared_bytes=101376,
//    force_global=False): the launch of the device's real row engine for
//    lines of length n (pocketfft_plans::row_schedule; forward r2c, else c2r),
//    as a dict: "n", "forward", "layout" ("shared" or "global"), "kernel" (a
//    name expression), "shared_bytes" (per block), "work_doubles" (per line),
//    "threads", "result" (0 the line, 1 its scratch), "scale" (1 unless fct
//    is 1, 2 always), per step "factor", "ip", "l1", "ido", "tw", "tws"
//    (the offset of radfg/radbg's tws), "src" and "dst" (the buffers it
//    reads and writes: 0 the line, 1 its scratch), "out" (the buffer its
//    result is in: src for radfg, else dst) and "items", "steps" (the
//    device's int32 table, one row of 8 per step: ip, l1, ido, tw, tws,
//    src, dst, items), and the plan's real "twiddles". ValueError for a
//    length off the engine.
//  * _pocketfft_row_kernels(): the name expressions of the row engine's
//    kernels.
//  * _pocketfft_lines(kind, x, fct, n=0): pocketfft::r2c, c2r or c2c (kind
//    "r2c", "c2r", "c2c_forward", "c2c_backward") along the rows of the 2-D
//    array x with the factor fct, at one thread: r2c takes float64 [L][n] to
//    complex128 [L][n/2+1] (forward), c2r complex128 [L][n/2+1] to float64
//    [L][n] (backward; n, the length of the output lines, is required), c2c
//    complex128 [L][n] to complex128 [L][n]. A new array is returned.
//  * _pocketfft_rfft2_half(x, nthreads=1), _pocketfft_irfft2_half(spec, nx,
//    ny, nthreads=1): aspfft::rfft2_half and aspfft::irfft2_half of the
//    reference on a float64 [ny][nx] image and a complex128 [ny][nx/2+1] half
//    spectrum (copied first: the reference overwrites it). A new array is
//    returned.
// Arrays must be C-contiguous 2-D arrays of exactly the dtype named (TypeError
// for another dtype, ValueError for another shape or layout).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <climits>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "asp_fft.hpp"
#include "pocketfft_plans.hpp"

namespace pocketfft_entries {

namespace py = pybind11;
using cd = std::complex<double>;

// x's dtype is T, and x is a C-contiguous 2-D array.
template <typename T>
inline void require_lines(const py::array& x, const char* name) {
    if (!x.dtype().equal(py::dtype::of<T>()))
        throw py::type_error(std::string(name) + " must have dtype " +
                             py::cast<std::string>(py::dtype::of<T>().attr("name")));
    if (x.ndim() != 2) throw py::value_error(std::string(name) + " must be a 2-D array");
    if (!(x.flags() & py::array::c_style))
        throw py::value_error(std::string(name) + " must be C-contiguous");
}

template <typename T>
inline py::array_t<std::int64_t> int_array(const std::vector<T>& items,
                                           std::size_t (*field)(const T&)) {
    py::array_t<std::int64_t> a(static_cast<py::ssize_t>(items.size()));
    std::int64_t* p = a.mutable_data();
    for (std::size_t k = 0; k < items.size(); ++k) p[k] = static_cast<std::int64_t>(field(items[k]));
    return a;
}

inline py::dict execution_dict(const pocketfft_plans::Execution& e) {
    using pocketfft_plans::Step;
    py::dict d;
    d["factor"] = int_array<Step>(e.steps, [](const Step& s) { return s.factor; });
    d["in"] = int_array<Step>(e.steps, [](const Step& s) { return std::size_t(s.in); });
    d["out"] = int_array<Step>(e.steps, [](const Step& s) { return std::size_t(s.out); });
    d["result"] = e.result;
    return d;
}

inline py::dict plan(std::size_t n, bool real) {
    using pocketfft_plans::Factor;
    const pocketfft_plans::Plan p = pocketfft_plans::make_plan(n, real);
    py::dict d;
    d["n"] = p.n;
    d["real"] = p.real;
    d["kind"] = p.bluestein ? "bluestein" : (p.real ? "rfftp" : "cfftp");
    d["bluestein_n2"] = p.bluestein_n2;
    d["supported"] = p.supported;
    d["factors"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.ip; });
    d["l1"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.l1; });
    d["ido"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.ido; });
    d["tw_offset"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.tw; });
    d["tw_count"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.tw_count; });
    d["tws_offset"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.tws; });
    d["tws_count"] = int_array<Factor>(p.factors, [](const Factor& f) { return f.tws_count; });
    d["twsize"] = p.twsize;
    if (p.real) {
        py::array_t<double> table(static_cast<py::ssize_t>(p.twsize));
        if (p.twsize) std::memcpy(table.mutable_data(), p.table.data(), p.twsize * sizeof(double));
        d["twiddles"] = table;
    } else {
        py::array_t<cd> table(static_cast<py::ssize_t>(p.twsize));
        if (p.twsize) std::memcpy(table.mutable_data(), p.table.data(), p.twsize * sizeof(cd));
        d["twiddles"] = table;
    }
    d["forward"] = execution_dict(p.forward);
    d["backward"] = execution_dict(p.backward);
    return d;
}

inline py::dict constants() {
    py::dict d;
    for (const pocketfft_plans::PassConstant& c : pocketfft_plans::kPassConstants) d[c.name] = c.value;
    return d;
}

inline py::dict column_schedule(std::size_t n, bool forward, bool in_place) {
    using pocketfft_plans::ColumnLaunch;
    const pocketfft_plans::Plan p = pocketfft_plans::make_plan(n, false);
    const pocketfft_plans::ColumnSchedule s = pocketfft_plans::column_schedule(p, forward, in_place);
    py::dict d;
    d["n"] = s.n;
    d["forward"] = s.forward;
    d["in_place"] = s.in_place;
    d["uses_scratch"] = s.uses_scratch;
    py::list kernels;
    for (const ColumnLaunch& l : s.launches) kernels.append(l.kernel);
    d["kernel"] = kernels;
    const auto& ls = s.launches;
    d["factor"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return l.factor; });
    d["ip"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return l.ip; });
    d["l1"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return l.l1; });
    d["ido"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return l.ido; });
    d["tw"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return l.tw; });
    d["src"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return std::size_t(l.src); });
    d["dst"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return std::size_t(l.dst); });
    d["scale"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return std::size_t(l.scale); });
    d["items"] = int_array<ColumnLaunch>(ls, [](const ColumnLaunch& l) { return l.items; });
    py::array_t<cd> table(static_cast<py::ssize_t>(p.twsize));
    if (p.twsize) std::memcpy(table.mutable_data(), p.table.data(), p.twsize * sizeof(cd));
    d["twiddles"] = table;
    return d;
}

inline py::list column_kernels() {
    py::list names;
    for (const std::string& name : pocketfft_plans::column_kernels()) names.append(name);
    return names;
}

inline py::dict row_schedule(std::size_t n, bool forward, std::size_t shared_bytes, bool force_global) {
    using pocketfft_plans::RowStep;
    const pocketfft_plans::Plan p = pocketfft_plans::make_plan(n, true);
    const pocketfft_plans::RowSchedule s = pocketfft_plans::row_schedule(p, forward, shared_bytes, force_global);
    py::dict d;
    d["n"] = s.n;
    d["forward"] = s.forward;
    d["layout"] = s.layout == pocketfft_plans::kRowShared ? "shared" : "global";
    d["kernel"] = s.kernel;
    d["shared_bytes"] = s.shared_bytes;
    d["work_doubles"] = s.work_doubles;
    d["threads"] = s.threads;
    d["result"] = s.result;
    d["scale"] = s.scale;
    const auto& st = s.steps;
    d["factor"] = int_array<RowStep>(st, [](const RowStep& r) { return r.factor; });
    d["ip"] = int_array<RowStep>(st, [](const RowStep& r) { return r.ip; });
    d["l1"] = int_array<RowStep>(st, [](const RowStep& r) { return r.l1; });
    d["ido"] = int_array<RowStep>(st, [](const RowStep& r) { return r.ido; });
    d["tw"] = int_array<RowStep>(st, [](const RowStep& r) { return r.tw; });
    d["tws"] = int_array<RowStep>(st, [](const RowStep& r) { return r.tws; });
    d["src"] = int_array<RowStep>(st, [](const RowStep& r) { return std::size_t(r.src); });
    d["dst"] = int_array<RowStep>(st, [](const RowStep& r) { return std::size_t(r.dst); });
    d["out"] = int_array<RowStep>(st, [](const RowStep& r) { return std::size_t(r.out); });
    d["items"] = int_array<RowStep>(st, [](const RowStep& r) { return r.items; });
    const std::vector<std::int32_t> table = pocketfft_plans::row_step_table(s);
    py::array_t<std::int32_t> steps({static_cast<py::ssize_t>(st.size()),
                                     static_cast<py::ssize_t>(pocketfft_plans::kRowFields)});
    if (!table.empty()) std::memcpy(steps.mutable_data(), table.data(), table.size() * sizeof(std::int32_t));
    d["steps"] = steps;
    py::array_t<double> twiddles(static_cast<py::ssize_t>(p.twsize));
    if (p.twsize) std::memcpy(twiddles.mutable_data(), p.table.data(), p.twsize * sizeof(double));
    d["twiddles"] = twiddles;
    return d;
}

inline py::list row_kernels() {
    py::list names;
    for (const std::string& name : pocketfft_plans::row_kernels()) names.append(name);
    return names;
}

inline py::array lines(const std::string& kind, const py::array& x, double fct, std::size_t n) {
    const bool c2c = kind == "c2c_forward" || kind == "c2c_backward";
    if (kind != "r2c" && kind != "c2r" && !c2c)
        throw py::value_error("kind must be r2c, c2r, c2c_forward or c2c_backward");
    if (kind == "r2c")
        require_lines<double>(x, "x");
    else
        require_lines<cd>(x, "x");
    const std::size_t count = static_cast<std::size_t>(x.shape(0));
    const std::size_t width = static_cast<std::size_t>(x.shape(1));
    if (kind == "c2r") {
        if (n == 0 || n / 2 + 1 != width)
            throw py::value_error("c2r needs n, the length of the output lines, with x.shape[1] = n/2 + 1");
    } else if (n != 0 && n != width) {
        throw py::value_error("n must be 0 or x.shape[1]");
    }
    const std::size_t len = kind == "c2r" ? n : width;
    const std::size_t half = len / 2 + 1;
    const pocketfft::shape_t shape{count, len};
    const auto bytes = [](std::size_t items, std::size_t size) {
        return pocketfft::stride_t{static_cast<std::ptrdiff_t>(items * size),
                                   static_cast<std::ptrdiff_t>(size)};
    };
    const std::size_t one_thread = 1;
    const py::ssize_t rows = static_cast<py::ssize_t>(count);
    if (kind == "r2c") {
        py::array_t<cd> out({rows, static_cast<py::ssize_t>(half)});
        const double* in = static_cast<const double*>(x.data());
        cd* o = out.mutable_data();
        {
            py::gil_scoped_release release;
            pocketfft::r2c(shape, bytes(len, sizeof(double)), bytes(half, sizeof(cd)), std::size_t{1},
                           pocketfft::FORWARD, in, o, fct, one_thread);
        }
        return out;
    }
    if (kind == "c2r") {
        py::array_t<double> out({rows, static_cast<py::ssize_t>(len)});
        const cd* in = static_cast<const cd*>(x.data());
        double* o = out.mutable_data();
        {
            py::gil_scoped_release release;
            pocketfft::c2r(shape, bytes(half, sizeof(cd)), bytes(len, sizeof(double)), std::size_t{1},
                           pocketfft::BACKWARD, in, o, fct, one_thread);
        }
        return out;
    }
    py::array_t<cd> out({rows, static_cast<py::ssize_t>(len)});
    const cd* in = static_cast<const cd*>(x.data());
    cd* o = out.mutable_data();
    const bool forward = kind == "c2c_forward";
    {
        py::gil_scoped_release release;
        pocketfft::c2c(shape, bytes(len, sizeof(cd)), bytes(len, sizeof(cd)), pocketfft::shape_t{1},
                       forward, in, o, fct, one_thread);
    }
    return out;
}

inline int image_size(py::ssize_t n, const char* name) {
    if (n < 0 || n > INT_MAX) throw py::value_error(std::string(name) + " must be in [0, INT_MAX]");
    return static_cast<int>(n);
}

inline py::array rfft2_half(const py::array& x, std::size_t nthreads) {
    require_lines<double>(x, "x");
    const int ny = image_size(x.shape(0), "x.shape[0]");
    const int nx = image_size(x.shape(1), "x.shape[1]");
    const int hx = nx / 2 + 1;
    py::array_t<cd> out({static_cast<py::ssize_t>(ny), static_cast<py::ssize_t>(hx)});
    const double* in = static_cast<const double*>(x.data());
    cd* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<cd> spec;
        aspfft::rfft2_half(in, nx, ny, spec, nthreads);
        if (!spec.empty()) std::memcpy(o, spec.data(), spec.size() * sizeof(cd));
    }
    return out;
}

inline py::array irfft2_half(const py::array& spec, py::ssize_t nx_, py::ssize_t ny_, std::size_t nthreads) {
    require_lines<cd>(spec, "spec");
    const int nx = image_size(nx_, "nx");
    const int ny = image_size(ny_, "ny");
    const int hx = nx / 2 + 1;
    if (spec.shape(0) != ny || spec.shape(1) != hx)
        throw py::value_error("spec must have the shape (ny, nx/2 + 1)");
    py::array_t<double> out({static_cast<py::ssize_t>(ny), static_cast<py::ssize_t>(nx)});
    const cd* in = static_cast<const cd*>(spec.data());
    double* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<cd> work(in, in + static_cast<std::size_t>(ny) * static_cast<std::size_t>(hx));
        aspfft::irfft2_half(work.data(), nx, ny, o, nthreads);
    }
    return out;
}

}  // namespace pocketfft_entries

// Adds the entries to module m (bindings.cpp).
inline void add_pocketfft_entries(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("_pocketfft_plan", &pocketfft_entries::plan,
          "pocketfft's plan of a line of length n (real: rfftp, else cfftp, or "
          "Bluestein), as the exact GPU port runs it (test entry of asp=gpu).",
          py::arg("n"), py::arg("real"));
    m.def("_pocketfft_constants", &pocketfft_entries::constants,
          "The pass constants of pocketfft by name (test entry of asp=gpu).");
    m.def("_pocketfft_column_schedule", &pocketfft_entries::column_schedule,
          "The launches of the exact GPU port's complex column engine for lines of "
          "length n (test entry of asp=gpu).",
          py::arg("n"), py::arg("forward"), py::arg("in_place") = false);
    m.def("_pocketfft_column_kernels", &pocketfft_entries::column_kernels,
          "The name expressions of the column engine's kernels (test entry of asp=gpu).");
    m.def("_pocketfft_row_schedule", &pocketfft_entries::row_schedule,
          "The launch of the exact GPU port's real row engine for lines of length n "
          "(test entry of asp=gpu).",
          py::arg("n"), py::arg("forward"), py::arg("shared_bytes") = pocketfft_plans::kRowSharedBytes,
          py::arg("force_global") = false);
    m.def("_pocketfft_row_kernels", &pocketfft_entries::row_kernels,
          "The name expressions of the row engine's kernels (test entry of asp=gpu).");
    m.def("_pocketfft_lines", &pocketfft_entries::lines,
          "pocketfft::r2c, c2r or c2c of the reference's header along the rows "
          "of x, at one thread (test oracle of asp=gpu).",
          py::arg("kind"), py::arg("x"), py::arg("fct"), py::arg("n") = 0);
    m.def("_pocketfft_rfft2_half", &pocketfft_entries::rfft2_half,
          "aspfft::rfft2_half of the reference (test oracle of asp=gpu).", py::arg("x"),
          py::arg("nthreads") = 1);
    m.def("_pocketfft_irfft2_half", &pocketfft_entries::irfft2_half,
          "aspfft::irfft2_half of the reference on a copy of spec (test oracle of "
          "asp=gpu).",
          py::arg("spec"), py::arg("nx"), py::arg("ny"), py::arg("nthreads") = 1);
}
