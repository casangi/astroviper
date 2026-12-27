"""The gridding kernel's gcf_xds, its parameters and the table layout the
gridders read."""

import hashlib
import pathlib
import tracemalloc

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    CASA_GRIDDING_KERNEL_PARAMS,
    CORRECTION_FLOOR,
    DEFAULT_GRIDDING_KERNEL_PARAMS,
    KERNEL_TYPES,
    _gcf_xds_from_table,
    anti_alias_kernel_arguments,
    as_gridding_kernel,
    correction,
    correction_1D,
    kept_half_width,
    make_gridding_kernel,
    map_error,
    resolve_gridding_kernel_params,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_prolate_spheroidal import (
    coordinates,
    create_prolate_spheroidal_correcting_image_1D,
    create_prolate_spheroidal_kernel_1D,
    prolate_spheroidal_function,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_lookup import (
    kernel_values,
    stencil_lookup,
    stencil_values,
    table_transform,
)


def _shipped_default_table():
    """The table file of the default kernel, checked against its sha256."""
    from astroviper.processing_functions.imaging.gridding_convolution_functions import (
        gcf_least_misfit,
    )

    ((name, sha256),) = gcf_least_misfit.SHIPPED_TABLES.values()
    path = pathlib.Path(gcf_least_misfit.__file__).with_name(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256
    return np.load(path)


def _params(gcf_xds):
    """The gridding_kernel_params of a kernel's gcf_xds."""
    attrs = gcf_xds["ANTI_ALIAS"].attrs
    return {
        "type": attrs["kernel_type"],
        "support": attrs["support"],
        "oversampling": attrs["oversampling"],
        "interpolation": attrs["interpolation"],
    }


class TestParams:
    def test_defaults_and_overrides(self):
        assert resolve_gridding_kernel_params() == DEFAULT_GRIDDING_KERNEL_PARAMS
        assert resolve_gridding_kernel_params(None) == DEFAULT_GRIDDING_KERNEL_PARAMS
        params = resolve_gridding_kernel_params({"oversampling": 1000})
        assert params == {**DEFAULT_GRIDDING_KERNEL_PARAMS, "oversampling": 1000}
        # a new dict every time, the defaults untouched
        params["oversampling"] = 5
        assert DEFAULT_GRIDDING_KERNEL_PARAMS["oversampling"] == 300

    @pytest.mark.parametrize(
        "bad, match",
        [
            ({"oversamplng": 10}, "Unknown gridding_kernel_params"),
            ({"type": "boxcar"}, "must be one of"),
            ({"support": 6}, "support must be odd"),
            ({"support": 1, "type": "exponential_semicircle"}, "support must be >= 3"),
            ({"type": "prolate_spheroidal_casa", "support": 9}, "support=7"),
            ({"type": "prolate_spheroidal_casa", "support": 5}, "support=7"),
            (
                {"type": "prolate_spheroidal_casa", "oversampling": 0},
                "oversampling must be >= 1",
            ),
            (
                {"type": "prolate_spheroidal_casa", "interpolation": "cubic"},
                "interpolation must be",
            ),
            ({"oversampling": 0}, "oversampling must be >= 1"),
            ({"oversampling": 2.5}, "oversampling must be an integer"),
        ],
    )
    def test_refusals(self, bad, match):
        with pytest.raises(ValueError, match=match):
            resolve_gridding_kernel_params(bad)

    def test_casa_type_takes_casas_values_for_the_keys_left_out(self):
        """The type prolate_spheroidal_casa alone is CASA's kernel and sampling,
        and a partial dict of that type takes CASA's values, not the
        default's, for the keys it leaves out; other types still take the
        default's."""
        casa = {"type": "prolate_spheroidal_casa"}
        assert resolve_gridding_kernel_params(casa) == CASA_GRIDDING_KERNEL_PARAMS
        assert (
            resolve_gridding_kernel_params({**casa, "support": 7})
            == CASA_GRIDDING_KERNEL_PARAMS
        )
        for given in ({"oversampling": 1000}, {"interpolation": "linear"}):
            assert resolve_gridding_kernel_params({**casa, **given}) == {
                **CASA_GRIDDING_KERNEL_PARAMS,
                **given,
            }
        # the kernel of the full dict, Schwab's analytic correction included
        kernel = make_gridding_kernel(casa)
        xr.testing.assert_identical(
            kernel, make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        )
        assert _params(kernel) == CASA_GRIDDING_KERNEL_PARAMS
        assert resolve_gridding_kernel_params({"type": "prolate_spheroidal"}) == {
            **DEFAULT_GRIDDING_KERNEL_PARAMS,
            "type": "prolate_spheroidal",
        }
        # a new dict every time, CASA's values untouched
        resolve_gridding_kernel_params(casa)["oversampling"] = 5
        assert CASA_GRIDDING_KERNEL_PARAMS["oversampling"] == 100

    def test_the_type_dft_is_refused(self):
        """The direct Fourier transform is the gridder "direct_fourier_transform",
        not a kernel type."""
        type_refused = r"gridding_kernel_params\['type'\] must be one of"
        for extra in (
            {},
            {"support": 7},
            {"oversampling": 100},
            {"interpolation": "nearest"},
        ):
            with pytest.raises(ValueError, match=type_refused):
                resolve_gridding_kernel_params({"type": "dft", **extra})
        with pytest.raises(ValueError, match=type_refused):
            make_gridding_kernel({"type": "dft"})
        with pytest.raises(ValueError, match="must be one of"):
            resolve_gridding_kernel_params({"type": "boxcar"})


class TestKernel:
    def test_casa_kernel_is_the_prolate_spheroidal_table(self):
        kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        attrs = kernel["ANTI_ALIAS"].attrs
        table = kernel["ANTI_ALIAS"].values
        assert attrs["support"] == 7 and attrs["oversampling"] == 100
        np.testing.assert_array_equal(
            table, create_prolate_spheroidal_kernel_1D(100, 7)
        )
        assert table.size == 100 * 4
        assert _params(kernel) == CASA_GRIDDING_KERNEL_PARAMS
        assert attrs["kernel_type"] == "prolate_spheroidal_casa"

    def test_gcf_xds_layout(self):
        """One variable, ANTI_ALIAS on anti_alias_sample (k / oversampling),
        holding the builder's read-only float64 table, with the attributes of
        the kernel."""
        kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        term = kernel["ANTI_ALIAS"]
        assert list(kernel.data_vars) == ["ANTI_ALIAS"]
        assert term.dims == ("anti_alias_sample",)
        np.testing.assert_array_equal(kernel["anti_alias_sample"], np.arange(400) / 100)
        assert term.dtype == np.float64 and term.values.flags.c_contiguous
        assert not term.values.flags.writeable
        assert term.attrs == {
            "kernel_type": "prolate_spheroidal_casa",
            "support": 7,
            "oversampling": 100,
            "interpolation": "nearest",
            "correction": "analytic",
            "shape": {},
        }
        finer = make_gridding_kernel(
            {**CASA_GRIDDING_KERNEL_PARAMS, "oversampling": 200}
        )
        assert finer["ANTI_ALIAS"].attrs["correction"] == "table_transform"

    def test_default_kernel_is_the_shipped_least_misfit_table(self):
        """Least misfit 9/300/linear; designed for the padding, so it needs one."""
        assert DEFAULT_GRIDDING_KERNEL_PARAMS == {
            "type": "least_misfit",
            "support": 9,
            "oversampling": 300,
            "interpolation": "linear",
        }
        kernel = make_gridding_kernel(None, 1.2)
        shape = kernel["ANTI_ALIAS"].attrs["shape"]
        assert _params(kernel) == DEFAULT_GRIDDING_KERNEL_PARAMS
        np.testing.assert_array_equal(
            kernel["ANTI_ALIAS"].values, _shipped_default_table()
        )
        assert shape["fft_padding"] == 1.2
        # read from the package, not solved (a solve here gives the same table)
        assert shape["shipped_table"] == "gcf_least_misfit_9_300_linear_p1.2.npy"
        solved = make_gridding_kernel({"oversampling": 100}, 1.2)
        assert "shipped_table" not in solved["ANTI_ALIAS"].attrs["shape"]
        with pytest.raises(ValueError, match="fft_padding >= 1.05"):
            make_gridding_kernel()

    def test_table_layout(self):
        """Entry k is the kernel k / oversampling cells from the centre and the
        last cell of the table is zero."""
        kernel = make_gridding_kernel(
            {**CASA_GRIDDING_KERNEL_PARAMS, "oversampling": 50}
        )
        table = kernel["ANTI_ALIAS"].values
        assert table.size == 50 * 4
        distance = np.arange(50 * 3) / 50  # cells
        _, expected = prolate_spheroidal_function(distance / 3)
        np.testing.assert_allclose(table[: 50 * 3], expected, rtol=1e-12)
        assert np.all(table[50 * 3 :] == 0.0)
        assert table[0] == table.max()

    def test_correction_is_the_spheroidal_transform(self):
        kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        n = 64
        expected_l, expected_m = create_prolate_spheroidal_correcting_image_1D([n, 48])
        np.testing.assert_array_equal(correction_1D(kernel, n), expected_l)
        np.testing.assert_array_equal(correction_1D(kernel, 48), expected_m)
        np.testing.assert_array_equal(
            correction_1D(kernel, n),
            prolate_spheroidal_function(np.abs(2.0 * coordinates(n)))[0],
        )

    def test_bare_table_is_wrapped(self):
        table = create_prolate_spheroidal_kernel_1D(25, 7)
        kernel = as_gridding_kernel(table)
        assert isinstance(kernel, xr.Dataset)
        attrs = kernel["ANTI_ALIAS"].attrs
        assert (attrs["support"], attrs["oversampling"]) == (7, 25)
        assert attrs["kernel_type"] == "prolate_spheroidal_casa"
        # nearest lookup and the analytic correction, whatever the oversampling
        assert (attrs["interpolation"], attrs["correction"], attrs["shape"]) == (
            "nearest",
            "analytic",
            {},
        )
        assert np.shares_memory(kernel["ANTI_ALIAS"].values, table)
        with pytest.raises(ValueError, match="bare kernel table"):
            as_gridding_kernel(np.zeros(10))

    def test_table_size_is_checked(self):
        with pytest.raises(ValueError, match="entries"):
            _gcf_xds_from_table(np.zeros(399), 7, 100)
        # a gcf_xds made by hand is checked before its table reaches C++
        attrs = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)["ANTI_ALIAS"].attrs
        short = xr.Dataset(
            {"ANTI_ALIAS": (("anti_alias_sample",), np.zeros(399), attrs)}
        )
        with pytest.raises(ValueError, match="entries"):
            anti_alias_kernel_arguments(short)

    def test_cpp_kernel_arguments(self):
        """The table itself, the support, the oversampling and the lookup code."""
        kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        table, support, oversampling, interpolation = anti_alias_kernel_arguments(
            kernel
        )
        assert table is kernel["ANTI_ALIAS"].values
        assert (support, oversampling, interpolation) == (7, 100, 0)


class TestInterpolation:
    def test_casa_is_nearest_and_linear_is_selectable(self):
        casa = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        assert casa["ANTI_ALIAS"].attrs["interpolation"] == "nearest"
        assert anti_alias_kernel_arguments(casa)[3] == 0
        assert DEFAULT_GRIDDING_KERNEL_PARAMS["interpolation"] == "linear"
        kernel = make_gridding_kernel(
            {**CASA_GRIDDING_KERNEL_PARAMS, "interpolation": "linear"}
        )
        assert anti_alias_kernel_arguments(kernel)[3] == 1
        assert _params(kernel)["interpolation"] == "linear"
        assert kernel["ANTI_ALIAS"].attrs["interpolation"] == "linear"

    def test_unknown_interpolation_is_refused(self):
        with pytest.raises(ValueError, match="interpolation"):
            resolve_gridding_kernel_params({"interpolation": "cubic"})
        with pytest.raises(ValueError, match="interpolation"):
            _gcf_xds_from_table(np.zeros(400), 7, 100, interpolation="cubic")


def test_prolate_spheroidal_table_exists_for_support_7_only():
    with pytest.raises(ValueError, match="support=7"):
        create_prolate_spheroidal_kernel_1D(100, 9)
    assert create_prolate_spheroidal_kernel_1D(100, 7).size == 400


class TestLookup:
    """The Python twin of kernel_lookup.hpp."""

    def test_matches_the_reference_gridder_lookup(self):
        import importlib.util
        import pathlib

        reference = (
            pathlib.Path(__file__).parents[1] / "gridders" / "reference_gridders.py"
        )
        spec = importlib.util.spec_from_file_location("reference_gridders", reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rng = np.random.default_rng(3)
        for support, oversampling in ((7, 100), (9, 16), (3, 7)):
            table = rng.uniform(0.1, 1.0, oversampling * (support // 2 + 1))
            offsets = rng.uniform(-0.5, 0.5, 40)
            offsets[0], offsets[1] = 0.5, -0.5 + 1e-12
            for interpolation, code in (("nearest", 0), ("linear", 1)):
                values = stencil_values(
                    table, support, oversampling, interpolation, offsets
                )
                for offset, row in zip(offsets, values, strict=True):
                    np.testing.assert_array_equal(
                        row,
                        module.kernel_values(
                            table, support, oversampling, code, offset
                        ),
                    )

    @pytest.mark.parametrize("interpolation", ["nearest", "linear"])
    def test_kernel_values_are_the_stencil_values_at_any_distance(self, interpolation):
        rng = np.random.default_rng(4)
        support, oversampling = 7, 100
        table = rng.uniform(0.1, 1.0, oversampling * (support // 2 + 1))
        offsets = np.append(rng.uniform(-0.5, 0.5, 40), [0.0, 0.5])
        distances = np.arange(support) - support // 2 + offsets[:, None]
        np.testing.assert_allclose(
            kernel_values(table, oversampling, interpolation, distances),
            stencil_values(table, support, oversampling, interpolation, offsets),
            rtol=1e-12,
        )

    def test_kernel_values_refuse_an_unknown_interpolation(self):
        with pytest.raises(ValueError, match="unknown kernel interpolation 'cubic'"):
            kernel_values(np.ones(400), 100, "cubic", 0.0)

    def test_weights_sum_to_one(self):
        _, weights = stencil_lookup(7, 50, "linear", np.linspace(-0.5, 0.5, 11))
        np.testing.assert_allclose(weights.sum(axis=-2), 1.0)
        _, weights = stencil_lookup(7, 50, "nearest", np.linspace(-0.5, 0.5, 11))
        np.testing.assert_array_equal(weights.sum(axis=-2), 1.0)

    def test_table_transform_is_the_transform_of_the_kernel_applied(self):
        """Brute force: the piecewise constant (nearest) and piecewise linear
        (linear) kernels built from the table, transformed numerically."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_exponential_semicircle import (
            create_exponential_semicircle_kernel_1D,
        )

        oversampling, support = 8, 5
        table = create_exponential_semicircle_kernel_1D(oversampling, support, 2.0, 0.5)
        distance = np.linspace(-3.0, 3.0, 240001)
        step = distance[1] - distance[0]
        index = np.minimum(
            np.rint(np.abs(distance) * oversampling).astype(int), table.size - 1
        )
        nearest = table[index]
        linear = np.interp(
            np.abs(distance) * oversampling, np.arange(table.size), table
        )
        for x in (0.0, 0.17, 0.5, 1.3):
            phase = np.cos(2.0 * np.pi * distance * x)
            np.testing.assert_allclose(
                table_transform(table, oversampling, "nearest", x),
                np.sum(nearest * phase) * step,
                rtol=1e-6,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                table_transform(table, oversampling, "linear", x),
                np.sum(linear * phase) * step,
                rtol=1e-6,
                atol=1e-8,
            )

    def test_table_transform_takes_the_points_in_blocks(self):
        """The bits of a sum over the table for all points at once, without its three arrays
        of the points times the entries (100 MB)."""
        table, oversampling = np.exp(-np.linspace(0.0, 9.0, 1500)), 300
        x = np.random.default_rng(5).uniform(-0.5, 0.5, 2789)
        tracemalloc.start()
        transform = table_transform(table, oversampling, "nearest", x)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 5e6
        phase = 2.0 * np.pi * np.multiply.outer(x, np.arange(1, 1500) / oversampling)
        series = table[0] + 2.0 * np.sum(table[1:] * np.cos(phase), axis=-1)
        expected = np.sinc(x / oversampling) * series / oversampling
        np.testing.assert_array_equal(transform, expected)
        np.testing.assert_array_equal(
            table_transform(table, oversampling, "nearest", x[:12].reshape(3, 4)),
            expected[:12].reshape(3, 4),
        )


class TestExponentialSemicircle:
    def test_params_accept_any_odd_support(self):
        params = resolve_gridding_kernel_params(
            {"type": "exponential_semicircle", "support": 9}
        )
        assert params["support"] == 9
        assert "exponential_semicircle" in KERNEL_TYPES

    def test_padding_is_required(self):
        with pytest.raises(ValueError, match="fft_padding"):
            make_gridding_kernel({"type": "exponential_semicircle"})
        with pytest.raises(ValueError, match="fft_padding"):
            make_gridding_kernel({"type": "least_misfit"}, fft_padding=0.9)
        assert kept_half_width(2.0) == 0.25
        assert kept_half_width(1.25) == 0.4

    def test_table_layout(self):
        kernel = make_gridding_kernel(
            {
                "type": "exponential_semicircle",
                "support": 9,
                "oversampling": 20,
                "interpolation": "nearest",
            },
            fft_padding=2.0,
        )
        table = kernel["ANTI_ALIAS"].values
        shape = kernel["ANTI_ALIAS"].attrs["shape"]
        assert table.size == 20 * 5
        assert table[0] == 1.0 == table.max()
        distance = np.arange(table.size) / 20
        # zero beyond the half width of 4.5 cells, positive and falling within
        assert np.all(table[distance > 4.5] == 0.0)
        inside = table[distance <= 4.5]
        assert np.all(inside > 0.0) and np.all(np.diff(inside) < 0.0)
        assert shape["fft_padding"] == 2.0
        assert 0.4 < shape["mu"] < 0.7 and 1.0 < shape["beta"] < 3.0

    def test_shape_table_matches_the_published_optimum(self):
        """Arras et al. (2021, appendix A) give beta 2.1278, mu 0.5186 and an
        error 7.7e-7 for support 7 at a padding of 2; our error measure
        reproduces that and our optimum is at least as good."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_exponential_semicircle import (
            SHAPE_TABLE,
            exponential_semicircle_parameters,
            exponential_semicircle_transform,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_shape import (
            aliasing_error,
        )

        x = np.linspace(0.0, 0.25, 129)
        published = np.max(
            aliasing_error(
                lambda p: exponential_semicircle_transform(p, 7, 2.1278, 0.5186), x
            )
        )
        assert published == pytest.approx(7.7e-7, rel=0.05)
        beta, mu, error = exponential_semicircle_parameters(7, 0.25)
        assert (beta, mu) == SHAPE_TABLE[(7, 2.0)]
        assert error <= published * 1.02
        # the error falls steeply with the support and rises as the padding shrinks
        assert exponential_semicircle_parameters(9, 0.25)[2] < error / 20
        assert exponential_semicircle_parameters(7, 0.4)[2] > error * 100

    def test_unlisted_padding_runs_the_optimiser(self):
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_exponential_semicircle import (
            exponential_semicircle_parameters,
        )

        beta, mu, error = exponential_semicircle_parameters(5, 0.5 / 1.7)
        assert round(beta, 4) == beta and round(mu, 4) == mu
        between = (
            exponential_semicircle_parameters(5, 0.5 / 1.5)[2],
            exponential_semicircle_parameters(5, 0.5 / 2.0)[2],
        )
        assert between[1] < error < between[0]


class TestLeastMisfit:
    def test_beats_the_exponential_semicircle_when_the_lookup_allows(self):
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_least_misfit import (
            misfit,
        )

        for interpolation, oversampling in (("linear", 200), ("nearest", 20)):
            params = {
                "support": 7,
                "oversampling": oversampling,
                "interpolation": interpolation,
            }
            least = make_gridding_kernel(
                {"type": "least_misfit", **params}, fft_padding=1.5
            )
            semicircle = make_gridding_kernel(
                {"type": "exponential_semicircle", **params}, fft_padding=1.5
            )
            x0 = kept_half_width(1.5)
            table = least["ANTI_ALIAS"].values
            own = misfit(table, 7, oversampling, interpolation, x0)
            other = misfit(
                semicircle["ANTI_ALIAS"].values, 7, oversampling, interpolation, x0
            )
            assert own <= other * 1.001
            assert least["ANTI_ALIAS"].attrs["shape"]["misfit"] == pytest.approx(
                own, rel=1e-6
            )
            assert np.all(table[np.arange(table.size) / oversampling > 3.5] == 0.0)
        # with linear lookup the design is aliasing limited and clearly better
        assert own < 0.7 * other or interpolation == "nearest"

    def test_linear_design_is_clearly_better(self):
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_least_misfit import (
            misfit,
        )

        params = {"support": 7, "oversampling": 300, "interpolation": "linear"}
        least = make_gridding_kernel(
            {"type": "least_misfit", **params}, fft_padding=2.0
        )
        semicircle = make_gridding_kernel(
            {"type": "exponential_semicircle", **params}, fft_padding=2.0
        )
        assert least["ANTI_ALIAS"].attrs["shape"]["misfit"] < 0.7 * misfit(
            semicircle["ANTI_ALIAS"].values, 7, 300, "linear", 0.25
        )

    def test_fine_tables_are_resampled(self):
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_least_misfit import (
            MAX_SOLVED_TABLE,
            create_least_misfit_kernel_1D,
        )

        oversampling = MAX_SOLVED_TABLE // 2 + 50  # support 3: two cells
        table, info = create_least_misfit_kernel_1D(oversampling, 3, "linear", 0.25)
        assert table.size == 2 * oversampling
        assert info["solved_oversampling"] < oversampling
        coarse, coarse_info = create_least_misfit_kernel_1D(
            info["solved_oversampling"], 3, "linear", 0.25
        )
        assert info["misfit"] == pytest.approx(coarse_info["misfit"], rel=0.05)
        np.testing.assert_allclose(
            table_transform(table, oversampling, "linear", 0.0), 1.0
        )

    def test_only_the_default_configuration_reads_its_shipped_table(self):
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_least_misfit import (
            SHIPPED_TABLES,
            create_least_misfit_kernel_1D,
        )

        x0 = kept_half_width(1.2)
        assert list(SHIPPED_TABLES) == [(300, 9, "linear", x0, 4, 96, 30, 1e-5)]
        table, info = create_least_misfit_kernel_1D(300, 9, "linear", x0)
        assert info["shipped_table"] == "gcf_least_misfit_9_300_linear_p1.2.npy"
        np.testing.assert_array_equal(table, _shipped_default_table())
        # any other configuration is solved at run time
        _, info = create_least_misfit_kernel_1D(100, 9, "linear", x0)
        assert "shipped_table" not in info and info["iterations"] > 0

    def test_shipped_table_is_the_solve_of_its_configuration(self):
        """A fresh solve agrees with the shipped table to the rounding of the
        BLAS: on the Linux x86-64 machine that made it bit for bit, and within
        7e-12 with one BLAS thread."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_least_misfit import (
            SHIPPED_TABLES,
            _solve_least_misfit_kernel_1D,
            misfit,
        )

        (key,) = SHIPPED_TABLES
        oversampling, support, interpolation, x0 = key[:4]
        shipped = _shipped_default_table()
        table, info = _solve_least_misfit_kernel_1D(*key)
        np.testing.assert_allclose(table, shipped, rtol=0, atol=1e-9)
        assert misfit(
            shipped, support, oversampling, interpolation, x0
        ) == pytest.approx(info["misfit"], rel=1e-9)

    def test_a_damaged_shipped_table_is_refused(self):
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_least_misfit import (
            SHIPPED_TABLES,
            _load_shipped_table,
        )

        ((name, sha256),) = SHIPPED_TABLES.values()
        with pytest.raises(RuntimeError, match="installation is damaged"):
            _load_shipped_table(name, "0" * 64)
        # a missing file too
        with pytest.raises(
            RuntimeError, match="absent.npy of the astroviper package cannot be read"
        ):
            _load_shipped_table("absent.npy", sha256)


class TestCorrection:
    @pytest.mark.parametrize(
        "kernel_type", ["prolate_spheroidal", "exponential_semicircle", "least_misfit"]
    )
    def test_numerical_corrections_are_the_table_transform(self, kernel_type):
        kernel = make_gridding_kernel(
            {
                "type": kernel_type,
                "support": 7,
                "oversampling": 50,
                "interpolation": "linear",
            },
            fft_padding=2.0,
        )
        n = 96
        x = coordinates(n)
        table = kernel["ANTI_ALIAS"].values
        expected = table_transform(table, 50, "linear", x)
        expected /= table_transform(table, 50, "linear", 0.0)
        np.testing.assert_allclose(correction_1D(kernel, n), expected)
        assert correction_1D(kernel, n)[n // 2] == 1.0
        # positive everywhere, far above the floor over the image kept
        assert np.all(correction_1D(kernel, n) > CORRECTION_FLOOR)
        assert np.all(correction(kernel, x[np.abs(x) <= 0.25]) > 0.1)

    def test_correction_1D_is_kept_per_table_and_axis(self):
        """Computed once per table, correction and axis length, read only, and
        equal to the correction at the pixel positions; a table with the same
        attributes gets its own."""
        table = np.linspace(1.0, 0.0, 200)
        first = _gcf_xds_from_table(table, 7, 50, correction="table_transform")
        values = correction_1D(first, 48)
        assert not values.flags.writeable
        assert correction_1D(first, 48) is values
        np.testing.assert_array_equal(values, correction(first, coordinates(48)))
        other = _gcf_xds_from_table(table**2, 7, 50, correction="table_transform")
        np.testing.assert_array_equal(
            correction_1D(other, 48), correction(other, coordinates(48))
        )
        assert not np.array_equal(correction_1D(other, 48), values)

    def test_unknown_correction_is_refused(self):
        gcf_xds = _gcf_xds_from_table(np.ones(200), 7, 50, correction="tabulated")
        with pytest.raises(ValueError, match="unknown kernel correction 'tabulated'"):
            correction(gcf_xds, 0.0)

    def test_map_error_of_the_prolate_kernel_is_its_lookup_error(self):
        """Nearest lookup at 100 samples per cell: the rms position error of a
        visibility is 1 / (100 sqrt(12)) cells, a phase error 2 pi x of that
        at image position x."""
        kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        x = np.array([0.05, 0.1, 0.2])
        np.testing.assert_allclose(
            map_error(kernel, x), 2.0 * np.pi * x / (100 * np.sqrt(12.0)), rtol=0.05
        )

    def test_map_error_falls_with_oversampling_and_interpolation(self):
        x = np.array([0.1, 0.25])
        semicircle = {**CASA_GRIDDING_KERNEL_PARAMS, "type": "exponential_semicircle"}
        nearest = map_error(make_gridding_kernel(semicircle, 2.0), x)
        finer = map_error(
            make_gridding_kernel({**semicircle, "oversampling": 1000}, 2.0), x
        )
        linear = map_error(
            make_gridding_kernel({**semicircle, "interpolation": "linear"}, 2.0), x
        )
        np.testing.assert_allclose(nearest / finer, 10.0, rtol=0.05)
        assert np.all(linear < nearest / 200)
        # the prolate spheroidal kernel does not profit from the padding: its
        # aliasing shows once the lookup error is gone
        prolate = make_gridding_kernel(
            {
                **CASA_GRIDDING_KERNEL_PARAMS,
                "interpolation": "linear",
                "oversampling": 1000,
            }
        )
        assert np.all(map_error(prolate, x) > 10 * linear)


class TestCasaAndTableCorrections:
    def test_only_casa_sampling_keeps_the_analytic_correction(self):
        """CASA's sampling is bit for bit the analytic correction; any other
        sampling or lookup of the prolate kernel is corrected by its table
        transform."""
        n = 3750
        casa = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        np.testing.assert_array_equal(
            correction_1D(casa, n),
            create_prolate_spheroidal_correcting_image_1D([n, n])[0],
        )
        for params in ({"oversampling": 1000}, {"interpolation": "linear"}):
            kernel = make_gridding_kernel({**CASA_GRIDDING_KERNEL_PARAMS, **params})
            x = coordinates(n)
            term = kernel["ANTI_ALIAS"]
            arguments = (
                term.values,
                term.attrs["oversampling"],
                term.attrs["interpolation"],
            )
            expected = table_transform(*arguments, x) / table_transform(*arguments, 0.0)
            np.testing.assert_allclose(
                correction_1D(kernel, n), np.maximum(expected, CORRECTION_FLOOR)
            )

    def test_analytic_correction_of_the_sampled_table_is_biased(self):
        """Sampled at 100 per cell with the nearest lookup, the table's transform is
        the analytic correction times sinc(x / 100): a flux bias of
        -(pi x / M)^2 / 6 for the analytic correction, 2.9e-5 at x = 0.42."""
        kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        x = np.linspace(0.0, 0.42, 43)
        table = kernel["ANTI_ALIAS"].values
        ratio = table_transform(table, 100, "nearest", x) / table_transform(
            table, 100, "nearest", 0.0
        )
        ratio /= correction(kernel, x)
        np.testing.assert_allclose(ratio, np.sinc(x / 100), rtol=0, atol=1e-6)
        assert 1.0 - ratio[-1] == pytest.approx((np.pi * 0.42 / 100) ** 2 / 6, rel=0.05)

    @pytest.mark.parametrize(
        "kernel_type", ["prolate_spheroidal", "exponential_semicircle", "least_misfit"]
    )
    def test_designed_kernels_refuse_a_small_padding(self, kernel_type):
        with pytest.raises(ValueError, match="fft_padding >= 1.05"):
            make_gridding_kernel({"type": kernel_type}, 1.02)

    @pytest.mark.parametrize(
        "kernel_type", ["prolate_spheroidal", "exponential_semicircle", "least_misfit"]
    )
    def test_designed_kernels_refuse_a_correction_below_the_floor(self, kernel_type):
        """Support 17 at a padding of 1.05: the correction at the edge of the
        image kept is about 1e-7, so the floor would clamp the outer image."""
        with pytest.raises(
            ValueError,
            match=f"the {kernel_type} gridding kernel of support 17 designed for "
            "fft_padding 1.05 has a correction of .* below the floor of 1e-06",
        ):
            make_gridding_kernel(
                {
                    "type": kernel_type,
                    "support": 17,
                    "oversampling": 100,
                    "interpolation": "nearest",
                },
                1.05,
            )

    @pytest.mark.parametrize(
        "kernel_type", ["prolate_spheroidal", "exponential_semicircle"]
    )
    def test_every_listed_shape_builds(self, kernel_type):
        """Every support and padding of the shape tables is well above the
        floor at the edge of the image kept (about 1e-4 at the least, support
        17 at 1.2)."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions import (
            gcf_exponential_semicircle,
            gcf_generalized_prolate_spheroidal,
        )

        shapes = {
            "prolate_spheroidal": gcf_generalized_prolate_spheroidal.SHAPE_TABLE,
            "exponential_semicircle": gcf_exponential_semicircle.SHAPE_TABLE,
        }[kernel_type]
        for support, fft_padding in shapes:
            kernel = make_gridding_kernel(
                {
                    "type": kernel_type,
                    "support": support,
                    "oversampling": 100,
                    "interpolation": "nearest",
                },
                fft_padding,
            )
            x0 = kept_half_width(fft_padding)
            term = kernel["ANTI_ALIAS"]
            arguments = (
                term.values,
                term.attrs["oversampling"],
                term.attrs["interpolation"],
            )
            edge = table_transform(*arguments, x0) / table_transform(*arguments, 0.0)
            assert edge > 10 * CORRECTION_FLOOR, (support, fft_padding)

    def test_casa_kernel_is_not_checked(self):
        """The prolate_spheroidal_casa kernel does not depend on the padding: at
        one that refuses the designed kernels of support 17 it is the same
        kernel, with its analytic correction bit for bit."""
        n = 3750
        casa = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
        padded = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS, 1.05)
        xr.testing.assert_identical(padded, casa)
        assert np.shares_memory(padded["ANTI_ALIAS"].values, casa["ANTI_ALIAS"].values)
        np.testing.assert_array_equal(
            casa["ANTI_ALIAS"].values, create_prolate_spheroidal_kernel_1D(100, 7)
        )
        np.testing.assert_array_equal(
            correction_1D(casa, n),
            create_prolate_spheroidal_correcting_image_1D([n, n])[0],
        )


@pytest.mark.parametrize(
    "params", [DEFAULT_GRIDDING_KERNEL_PARAMS, CASA_GRIDDING_KERNEL_PARAMS]
)
def test_every_call_returns_its_own_metadata_over_one_read_only_table(params):
    """What a caller writes to its dataset does not reach a later call."""
    first = make_gridding_kernel(params, 1.2)
    expected = first.copy(deep=True)
    table = first["ANTI_ALIAS"].values
    with pytest.raises(ValueError, match="read-only"):
        table[0] = 0.0
    first.attrs["note"] = "changed"
    first["anti_alias_sample"].attrs["note"] = "changed"
    first["ANTI_ALIAS"].attrs["shape"]["fft_padding"] = 9.0
    first["ANTI_ALIAS"].attrs.update(support=3, interpolation="other")
    first["OTHER"] = ("anti_alias_sample", np.zeros(table.size))
    second = make_gridding_kernel(params, 1.2)
    xr.testing.assert_identical(second, expected)
    assert np.shares_memory(second["ANTI_ALIAS"].values, table)


def test_least_misfit_table_is_the_same_in_another_process():
    """The least misfit solve gives the same table on every process."""
    import subprocess
    import sys

    code = (
        "from astroviper.processing_functions.imaging.gridding_convolution_functions."
        "anti_alias_term import make_gridding_kernel; import hashlib; "
        "k = make_gridding_kernel({'type': 'least_misfit', 'support': 7, "
        "'oversampling': 100, 'interpolation': 'linear'}, 1.2); "
        "print(hashlib.sha256(k['ANTI_ALIAS'].values.tobytes()).hexdigest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }
    assert len(digests) == 1
