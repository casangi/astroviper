#include "../include/anti_alias_grid.hpp"
#include "scalar_buffer.hpp"
#include "parallel_for.hpp"
#include "stencil_placement.hpp"

#include <atomic>
#include <array>
#include <mutex>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace anti_alias {

namespace {

// How many baselines ahead the gridders prefetch their samples.
constexpr int kPrefetchBaselines = 8;

// Lock-free atomic add on a non-atomic floating-point value. numpy allocates
// float/double with natural alignment, which satisfies the lock-free
// requirement on all supported platforms. std::atomic_ref is always available:
// AstroVIPER requires C++23 (see cmake/AstroviperPybind.cmake), so no
// feature-test fallback is needed.
template <typename T>
inline void atomic_add_real(T* target, T value) {
    if (reinterpret_cast<std::uintptr_t>(target) % std::atomic_ref<T>::required_alignment) {
        static std::array<std::mutex, 256> locks;
        std::lock_guard<std::mutex> lock(locks[(reinterpret_cast<std::uintptr_t>(target) >> 3) % locks.size()]);
        astroviper::scalar_add(target, 0, value);
        return;
    }
    std::atomic_ref<T> ref(*target);
    T current = ref.load(std::memory_order_relaxed);
    while (!ref.compare_exchange_weak(
        current, current + value, std::memory_order_relaxed)) {}
}

inline void atomic_add_double(double* target, double value) {
    atomic_add_real<double>(target, value);
}

// std::complex<GridT> is guaranteed to be layout-compatible with GridT[2], so
// the real and imaginary parts are added independently. The convolved
// visibility is computed in double precision and narrowed to GridT here.
template <typename GridT>
inline void atomic_add_complex(std::complex<GridT>* target,
                               std::complex<double> value) {
    GridT* parts = reinterpret_cast<GridT*>(target);
    atomic_add_real<GridT>(parts + 0, static_cast<GridT>(value.real()));
    atomic_add_real<GridT>(parts + 1, static_cast<GridT>(value.imag()));
}

} // namespace

template <typename GridT>
void anti_alias_grid(
    std::complex<GridT>* grid,
    double* normalization,
    const astroviper::ComplexSamples& vis_data,
    const double* uvw,
    const double* frequency_coord,
    const int64_t* frequency_map,
    const int64_t* time_map,
    const int64_t* pol_map,
    const astroviper::RealSamples& weight,
    const double* cgk_1D,
    int m_time_g, int m_chan_g, int m_pol_g, int m_u, int m_v,
    int n_time, int n_baseline, int n_vis_chan, int n_pol,
    double delta_l, double delta_m,
    int support, int oversampling, int interpolation,
    int processing_function_threads
) {
    std::vector<double> uv_scale_u(n_vis_chan), uv_scale_v(n_vis_chan);
    uv_scales(frequency_coord, n_vis_chan, delta_l, delta_m, m_u, m_v,
              uv_scale_u.data(), uv_scale_v.data());

    const int support_center = support / 2;
    const int start_support  = -support_center;
    const int end_support    = support - support_center;

    // Grid strides for shape (m_time_g, m_chan_g, m_pol_g, m_u, m_v):
    //   grid[a_time, a_chan, a_pol, u_idx, v_idx] =
    //     grid[((a_time*m_chan_g + a_chan)*m_pol_g + a_pol)*m_u*m_v + u_idx*m_v + v_idx]
    const int64_t grid_pol_stride  = static_cast<int64_t>(m_u) * m_v;
    const int64_t grid_chan_stride  = m_pol_g * grid_pol_stride;
    const int64_t grid_time_stride  = m_chan_g * grid_chan_stride;

    // Normalization strides for shape (m_time_g, m_chan_g, m_pol_g):
    //   norm[a_time, a_chan, a_pol] = norm[(a_time*m_chan_g + a_chan)*m_pol_g + a_pol]
    const int64_t norm_chan_stride = m_pol_g;
    const int64_t norm_time_stride = m_chan_g * norm_chan_stride;

    // UVW strides for shape (n_time, n_baseline, 3):
    const int64_t uvw_bl_stride   = 3;
    const int64_t uvw_time_stride = n_baseline * uvw_bl_stride;

    // Per-(time, baseline) kernel. Multiple workers may collide on the same
    // grid cell (baselines can sample overlapping UV coordinates), so every
    // write into grid / normalization goes through an atomic add.
    auto process_time_baseline = [&](int i_time, int i_baseline) {
        const int a_time    = astroviper::scalar_load(time_map, i_time);
        const int64_t uvw_t_off = i_time * uvw_time_stride;

        const int64_t uvw_b_off = uvw_t_off + i_baseline * uvw_bl_stride;

        vis_data.prefetch(i_time, i_baseline + kPrefetchBaselines);
        weight.prefetch(i_time, i_baseline + kPrefetchBaselines);

        // kernel values of the stencil along u and v, per visibility
        std::vector<double> conv_u(support), conv_v(support);

        for (int i_chan = 0; i_chan < n_vis_chan; ++i_chan) {
            const int a_chan = astroviper::scalar_load(frequency_map, i_chan);

            int u_center_indx, v_center_indx;
            if (!stencil_placement(uvw + uvw_b_off, uv_scale_u[i_chan], uv_scale_v[i_chan],
                                   m_u, m_v, cgk_1D, support, oversampling, interpolation,
                                   u_center_indx, v_center_indx, conv_u.data(),
                                   conv_v.data()))
                continue;

            for (int i_pol = 0; i_pol < n_pol; ++i_pol) {
                const double sel_weight = weight(i_time, i_baseline, i_chan, i_pol);
                const std::complex<double> wd =
                    vis_data(i_time, i_baseline, i_chan, i_pol) * sel_weight;

                if (std::isnan(wd.real()) || std::isnan(wd.imag())) continue;
                if (sel_weight == 0.0) continue;

                const int a_pol = astroviper::scalar_load(pol_map, i_pol);

                const int64_t grid_base = a_time * grid_time_stride
                                    + a_chan  * grid_chan_stride
                                    + a_pol   * grid_pol_stride;
                const int64_t norm_idx  = a_time * norm_time_stride
                                    + a_chan  * norm_chan_stride
                                    + a_pol;

                double norm = 0.0;

                // Iterate with i_v innermost so the contiguous last axis of
                // `grid` (v, stride 1) is accessed with unit stride.
                for (int i_u = start_support; i_u < end_support; ++i_u) {
                    const int64_t u_indx = u_center_indx + i_u;
                    const double kernel_u = conv_u[i_u - start_support];

                    std::complex<GridT>* grid_row =
                        grid + grid_base + u_indx * m_v;

                    for (int i_v = start_support; i_v < end_support; ++i_v) {
                        const int v_indx = v_center_indx + i_v;
                        const double conv = kernel_u * conv_v[i_v - start_support];

                        // An exact zero counts in the denominator but leaves grid bits untouched.
                        if (wd != std::complex<double>(0.0, 0.0))
                            atomic_add_complex<GridT>(grid_row + v_indx, conv * wd);
                        norm += conv;
                    }
                }

                atomic_add_double(normalization + norm_idx, sel_weight * norm);
            }
        }
    };

    const int64_t total_work =
        static_cast<int64_t>(n_time) * static_cast<int64_t>(n_baseline);

    auto worker = [&](int64_t begin, int64_t end) {
        for (int64_t flat = begin; flat < end; ++flat) {
            const int i_time     = static_cast<int>(flat / n_baseline);
            const int i_baseline = static_cast<int>(flat % n_baseline);
            process_time_baseline(i_time, i_baseline);
        }
    };

    astroviper::parallel_for(processing_function_threads, total_work, worker);
}


template <typename GridT>
void anti_alias_grid_uv_sampling(
    std::complex<GridT>* grid,
    double* normalization,
    const double* uvw,
    const double* frequency_coord,
    const int64_t* frequency_map,
    const int64_t* time_map,
    const int64_t* pol_map,
    const astroviper::RealSamples& weight,
    const double* cgk_1D,
    int m_time_g, int m_chan_g, int m_pol_g, int m_u, int m_v,
    int n_time, int n_baseline, int n_vis_chan, int n_pol,
    double delta_l, double delta_m,
    int support, int oversampling, int interpolation,
    int processing_function_threads
) {
    std::vector<double> uv_scale_u(n_vis_chan), uv_scale_v(n_vis_chan);
    uv_scales(frequency_coord, n_vis_chan, delta_l, delta_m, m_u, m_v,
              uv_scale_u.data(), uv_scale_v.data());

    const int support_center = support / 2;
    const int start_support  = -support_center;
    const int end_support    = support - support_center;

    const int64_t grid_pol_stride  = static_cast<int64_t>(m_u) * m_v;
    const int64_t grid_chan_stride  = m_pol_g * grid_pol_stride;
    const int64_t grid_time_stride  = m_chan_g * grid_chan_stride;

    const int64_t norm_chan_stride = m_pol_g;
    const int64_t norm_time_stride = m_chan_g * norm_chan_stride;


    const int64_t uvw_bl_stride   = 3;
    const int64_t uvw_time_stride = n_baseline * uvw_bl_stride;

    // Per-(time, baseline) kernel; same threading/atomic strategy as
    // anti_alias_grid.
    auto process_time_baseline = [&](int i_time, int i_baseline) {
        const int a_time    = astroviper::scalar_load(time_map, i_time);
        const int64_t uvw_t_off = i_time * uvw_time_stride;

        const int64_t uvw_b_off = uvw_t_off + i_baseline * uvw_bl_stride;

        weight.prefetch(i_time, i_baseline + kPrefetchBaselines);

        // kernel values of the stencil along u and v, per visibility
        std::vector<double> conv_u(support), conv_v(support);

        for (int i_chan = 0; i_chan < n_vis_chan; ++i_chan) {
            const int a_chan = astroviper::scalar_load(frequency_map, i_chan);

            int u_center_indx, v_center_indx;
            if (!stencil_placement(uvw + uvw_b_off, uv_scale_u[i_chan], uv_scale_v[i_chan],
                                   m_u, m_v, cgk_1D, support, oversampling, interpolation,
                                   u_center_indx, v_center_indx, conv_u.data(),
                                   conv_v.data()))
                continue;


            for (int i_pol = 0; i_pol < n_pol; ++i_pol) {
                const double weight_data = weight(i_time, i_baseline, i_chan, i_pol);

                if (std::isnan(weight_data) || weight_data == 0.0) continue;

                const int a_pol = astroviper::scalar_load(pol_map, i_pol);

                const int64_t grid_base = a_time * grid_time_stride
                                    + a_chan  * grid_chan_stride
                                    + a_pol   * grid_pol_stride;
                const int64_t norm_idx  = a_time * norm_time_stride
                                    + a_chan  * norm_chan_stride
                                    + a_pol;

                double norm = 0.0;

                // Iterate with i_v innermost so the contiguous last axis of
                // `grid` (v, stride 1) is accessed with unit stride.
                for (int i_u = start_support; i_u < end_support; ++i_u) {
                    const int64_t u_indx = u_center_indx + i_u;
                    const double kernel_u = conv_u[i_u - start_support];

                    std::complex<GridT>* grid_row =
                        grid + grid_base + u_indx * m_v;

                    for (int i_v = start_support; i_v < end_support; ++i_v) {
                        const int v_indx = v_center_indx + i_v;
                        const double conv = kernel_u * conv_v[i_v - start_support];

                        // The grid is real-valued here (we add a real weight),
                        // so only the real part of the complex cell needs an
                        // atomic add. The imag part is never touched.
                        GridT* parts = reinterpret_cast<GridT*>(
                            grid_row + v_indx);
                        atomic_add_real<GridT>(
                            parts + 0, static_cast<GridT>(conv * weight_data));
                        norm += conv;
                    }
                }

                atomic_add_double(normalization + norm_idx, weight_data * norm);
            }
        }
    };

    const int64_t total_work =
        static_cast<int64_t>(n_time) * static_cast<int64_t>(n_baseline);

    auto worker = [&](int64_t begin, int64_t end) {
        for (int64_t flat = begin; flat < end; ++flat) {
            const int i_time     = static_cast<int>(flat / n_baseline);
            const int i_baseline = static_cast<int>(flat % n_baseline);
            process_time_baseline(i_time, i_baseline);
        }
    };

    astroviper::parallel_for(processing_function_threads, total_work, worker);
}

// Explicit instantiations for the supported grid precisions.
template void anti_alias_grid<double>(
    std::complex<double>*, double*, const astroviper::ComplexSamples&, const double*,
    const double*, const int64_t*, const int64_t*, const int64_t*,
    const astroviper::RealSamples&, const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

template void anti_alias_grid<float>(
    std::complex<float>*, double*, const astroviper::ComplexSamples&, const double*,
    const double*, const int64_t*, const int64_t*, const int64_t*,
    const astroviper::RealSamples&, const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

template void anti_alias_grid_uv_sampling<double>(
    std::complex<double>*, double*, const double*, const double*,
    const int64_t*, const int64_t*, const int64_t*, const astroviper::RealSamples&,
    const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

template void anti_alias_grid_uv_sampling<float>(
    std::complex<float>*, double*, const double*, const double*,
    const int64_t*, const int64_t*, const int64_t*, const astroviper::RealSamples&,
    const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

} // namespace anti_alias
