// The Python module of the fast gridder with beams. Its functions have the arguments of the
// reference (aw_projection_grid_cpp) after the instruction set. The checks of the reference's
// binding, which this file includes (read only), judge a call. For a call that they refuse, and for
// one that the fast kernel cannot take, the functions raise Declined with nothing written, and
// __init__.py calls the reference.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// The reference's module is not made here.
#pragma push_macro("PYBIND11_MODULE")
#undef PYBIND11_MODULE
#define PYBIND11_MODULE(name, module) [[maybe_unused]] static void define##name(pybind11::module_& module)
#include "../../../../processing_functions/imaging/gridders/aw_projection/aw_projection_grid_cpp/python/bindings.cpp"
#pragma pop_macro("PYBIND11_MODULE")

#include "aw_fast.hpp"
#include "pyaccept.hpp"
#include "strict_fp.hpp"

namespace {

struct Declined : std::exception {
    const char* what() const noexcept override { return "declined"; }
};

// The arguments of a call, checked as those of the reference.
Inputs inputs_of(const SharedArguments& arguments, const py::array& grid, const py::array& visibility) {
    const Inputs in = checked_inputs(arguments, grid, visibility);
    // The place of a node in the table is an int.
    if (static_cast<double>(in.n_x) * static_cast<double>(in.n_y) * static_cast<double>(2 * in.n_element) >
        static_cast<double>(std::numeric_limits<int>::max()))
        throw Declined();
    return in;
}

// An output that shares memory with an input would change it during the call.
template <typename... Arrays>
void require_own_memory(const py::array& output, const SharedArguments& a, const Arrays&... others) {
    for (const py::array& input :
         {a.uvw, a.frequency, a.time_map, a.frequency_map, a.correlation_index, a.plane_correlation_index, a.antenna1,
          a.antenna2, a.phase_center_lm, a.pointing_lm, a.antenna_axes, a.receptor_angle, a.corrected_angle,
          a.beam_model_map, a.table, a.table_index, a.table_frequency, a.table_support, a.table_step, a.mueller_element,
          a.image_center_lm, a.cell_uv, others...})
        if (astroviper::fast::pyaccept::overlaps(output, input)) throw Declined();
}

// Runs function(begin), which checks the call, calls begin() and runs the kernel. The reference
// raises the error of a call that it refuses. An error of the kernel itself, such as too little
// memory, goes to the caller: the outputs can have changed.
template <typename Function>
void judged(Function function) {
    bool has_begun = false;
    try {
        function([&] { has_begun = true; });
    } catch (const std::exception&) {
        if (has_begun) throw;
        throw Declined();
    }
}

void fast_grid(const SharedArguments& arguments, int processing_function_threads, std::string isa, py::array grid,
               py::array normalization, py::array visibility, py::array weight) {
    const astroviper::fast::Isa routines = astroviper::fast::parse_isa(isa);
    judged([&](auto begin) {
        const Inputs in = inputs_of(arguments, grid, visibility);
        const std::array<py::ssize_t, 4> shape = {in.n_time, in.n_baseline, in.n_frequency, in.n_correlation};
        const auto visibility_samples = astroviper::complex_samples(visibility, shape, "visibility");
        const auto weight_samples = astroviper::real_samples(weight, shape, "weight");
        const auto normalization_info = checked_buffer<double>(normalization, "normalization", 3, true);
        require(std::equal(normalization_info.shape.begin(), normalization_info.shape.end(), grid.shape()),
                "normalization must have the shape of the first three axes of grid");
        require_own_memory(grid, arguments, visibility, weight, normalization);
        require_own_memory(normalization, arguments, visibility, weight);
        with_precision_of(grid, "grid", [&](auto precision) {
            using Value = std::complex<decltype(precision)>;
            const auto grid_info = checked_buffer<Value>(grid, "grid", 5, true);
            begin();
            const py::gil_scoped_release release;
            aw_fast::aw_projection_grid(static_cast<Value*>(grid_info.ptr),
                                        static_cast<double*>(normalization_info.ptr), visibility_samples,
                                        weight_samples, in, processing_function_threads, routines);
        });
    });
}

void fast_degrid(const SharedArguments& arguments, int processing_function_threads, std::string isa,
                 py::array visibility, py::array grid) {
    const astroviper::fast::Isa routines = astroviper::fast::parse_isa(isa);
    judged([&](auto begin) {
        const Inputs in = inputs_of(arguments, grid, visibility);
        require_own_memory(visibility, arguments, grid);
        with_precision_of(grid, "grid", [&](auto grid_precision) {
            with_precision_of(visibility, "visibility", [&](auto precision) {
                using GridValue = std::complex<decltype(grid_precision)>;
                using Value = std::complex<decltype(precision)>;
                const auto grid_info = checked_buffer<GridValue>(grid, "grid", 5, false);
                const auto visibility_info = checked_buffer<Value>(visibility, "visibility", 4, true);
                begin();
                const py::gil_scoped_release release;
                aw_fast::aw_projection_degrid(static_cast<Value*>(visibility_info.ptr),
                                              static_cast<const GridValue*>(grid_info.ptr), in,
                                              processing_function_threads, routines);
            });
        });
    });
}

}  // namespace

PYBIND11_MODULE(_aw_fast_ext, m) {
    m.doc() = "Fast gridder and degridder with the beams of the antennas and the w term";
    m.attr("ISA") = astroviper::fast::best_isa() == astroviper::fast::Isa::avx2 ? "avx2" : "generic";
    py::register_exception<Declined>(m, "Declined");
    define(m, "aw_projection_grid", &fast_grid,
           "The aw_projection_grid of the reference with the routines of an instruction set: 'best' or 'generic'.",
           "isa", "grid", "normalization", "visibility", "weight");
    define(m, "aw_projection_degrid", &fast_degrid,
           "The aw_projection_degrid of the reference with the routines of an instruction set: 'best' or 'generic'.",
           "isa", "visibility", "grid");
}
