"""Shared input data and options for the continuum and kernel test suites."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from toolviper.utils.data import download

TW_HYDRA_STORE_NAME = "twhya_selfcal_lsrk_5chans.ps.zarr"


def pytest_addoption(parser):
    """Register suite options here so they also work with ``pytest tests/``."""
    group = parser.getgroup(
        "kernels-suite", "AstroVIPER kernel suite (tests/unit/kernels)"
    )
    group.addoption(
        "--kernels-isa",
        choices=("best", "generic"),
        default="best",
        help="isa option of the fast entries that the suite compares (their "
        "bind(entry, isa=...)): best (default) or generic, the baseline routines",
    )
    group.addoption(
        "--kernels-build-dir",
        metavar="DIR",
        default=None,
        help="build tree whose object files test_binary_isa.py reads (default: "
        "build/* of the repository)",
    )
    group.addoption(
        "--kernels-expect-fast",
        action="store_true",
        default=False,
        help="fail, instead of skip, the tests of test_binary_isa.py on a fast "
        "module that is not installed (as the Linux x86-64 and aarch64 CI jobs should)",
    )
    parser.getgroup("first-principles", "Continuum first-principles imaging").addoption(
        "--first-principles-channels",
        type=int,
        choices=(5, 21),
        default=5,
        help="number of simulated channels across 80–120 GHz (default: 5)",
    )


@pytest.fixture(scope="session")
def requires_xradio_staged_weight_io():
    """Run persistence integration cases when XRADIO supplies all operations."""
    from astroviper.utils.imaging_weight_persistence import require_staged_weight_io

    try:
        require_staged_weight_io()
    except NotImplementedError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="session")
def tw_hydra_source_store(tmp_path_factory):
    """Download the five-channel processing set through ToolVIPER's manifest."""
    with TemporaryDirectory(
        prefix="tw_hydra_download_", dir=tmp_path_factory.getbasetemp()
    ) as directory:
        download(file=TW_HYDRA_STORE_NAME, folder=directory)
        store = Path(directory) / TW_HYDRA_STORE_NAME
        if not store.is_dir():
            raise RuntimeError("Could not download the shared TW Hydra reference data")
        yield store
