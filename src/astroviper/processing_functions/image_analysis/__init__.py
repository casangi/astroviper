"""Image-analysis processing functions."""

from astroviper.processing_functions.image_analysis.common_beam import (
    common_beam,
    correcting_beam,
)
from astroviper.processing_functions.image_analysis.known_sky_comparison import (
    check_known_sky_grid,
    compare_with_image,
    compare_with_known_sky,
    known_point_sources,
    known_sky_error_statistics,
    known_sky_on_image,
)
from astroviper.processing_functions.image_analysis.make_auto_mask import (
    make_auto_mask,
)
from astroviper.processing_functions.image_analysis.make_mask import make_mask
from astroviper.processing_functions.image_analysis.moments import moments
from astroviper.processing_functions.image_analysis.plane_statistics import (
    calculate_plane_statistics,
    concatenate_plane_statistics,
    plane_statistics_from_dataframe,
    plane_statistics_to_dataframe,
)
from astroviper.processing_functions.image_analysis.primary_beam_annulus_statistics import (
    calculate_primary_beam_annulus_statistics,
    primary_beam_annulus_limits,
    summarize_primary_beam_annulus_rms,
)
from astroviper.processing_functions.image_analysis.statistics import (
    DEFAULT_STATISTICS,
    STATISTIC_FUNCTIONS,
    chauvenet_sample,
    create_statistics_state,
    finalize_statistics_state,
    merge_statistics_states,
    statistics_mad_sigma,
    statistics_max,
    statistics_maxpos,
    statistics_mean,
    statistics_median,
    statistics_min,
    statistics_minpos,
    statistics_n_pixels,
    statistics_peak,
    statistics_rms,
    statistics_std,
    statistics_sum,
    statistics_sumsq,
)

__all__ = [
    "DEFAULT_STATISTICS",
    "STATISTIC_FUNCTIONS",
    "chauvenet_sample",
    "create_statistics_state",
    "finalize_statistics_state",
    "merge_statistics_states",
    "statistics_max",
    "statistics_maxpos",
    "statistics_mean",
    "statistics_mad_sigma",
    "statistics_median",
    "statistics_min",
    "statistics_minpos",
    "statistics_n_pixels",
    "statistics_peak",
    "statistics_rms",
    "statistics_std",
    "statistics_sum",
    "statistics_sumsq",
    "common_beam",
    "correcting_beam",
    "check_known_sky_grid",
    "compare_with_image",
    "compare_with_known_sky",
    "known_point_sources",
    "known_sky_error_statistics",
    "known_sky_on_image",
    "make_auto_mask",
    "make_mask",
    "moments",
    "calculate_plane_statistics",
    "concatenate_plane_statistics",
    "plane_statistics_to_dataframe",
    "plane_statistics_from_dataframe",
    "primary_beam_annulus_limits",
    "calculate_primary_beam_annulus_statistics",
    "summarize_primary_beam_annulus_rms",
]
