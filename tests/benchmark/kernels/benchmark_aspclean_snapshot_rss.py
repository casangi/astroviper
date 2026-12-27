"""Measure peak RSS with and without ASP Clean replay snapshots on Linux/glibc.

Run in a fresh process with the fast extension installed:
    python tests/benchmark/kernels/benchmark_aspclean_snapshot_rss.py

Pass ``--one-worker`` to run only the single-thread comparison used in CI.

The difference of the minimum peaks from two runs per setting is checked against
the original 10% RSS tolerance. Thread scheduling and allocator variation can
move the whole-process peak even when the snapshot allocations are identical.
"""

import argparse
import ctypes
from pathlib import Path

N = 1024


def status_kib(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    raise KeyError(key)


def reset_peak():
    ctypes.CDLL(None).malloc_trim(0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return status_kib("VmRSS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-worker", action="store_true")
    args = parser.parse_args()
    if not Path("/proc/self/clear_refs").is_file() or not hasattr(
        ctypes.CDLL(None), "mallopt"
    ):
        raise SystemExit("This benchmark requires Linux /proc and glibc.")
    # Fix the mmap threshold before importing NumPy or allocating the cube.
    if ctypes.CDLL(None).mallopt(-3, 128 * 1024) != 1:
        raise RuntimeError("glibc refused M_MMAP_THRESHOLD")

    import numpy as np

    from astroviper._kernels.fast.aspclean import _aspclean_fast_ext as ext

    y, x = np.mgrid[0:N, 0:N] - N // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 4.0)
    kernel = np.fft.rfft2(np.fft.ifftshift(psf))
    planes = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        sky = np.zeros((N, N))
        ys, xs = rng.integers(N // 5, N - N // 5, (2, 24))
        np.add.at(sky, (ys, xs), rng.uniform(2e-3, 1e-2, 24))
        noise = np.fft.irfft2(
            np.fft.rfft2(rng.standard_normal((N, N))) * kernel, (N, N)
        )
        planes.append(
            np.fft.irfft2(np.fft.rfft2(sky) * kernel, (N, N))
            + 2e-5 * noise / noise.std()
        )
    mask = (np.hypot(x, y) < 0.4 * N).astype(np.float64)
    fused = 2.0 * max(float(np.abs(p[mask > 0.99]).max()) for p in planes)
    cube = dict(
        residual=np.stack(planes).reshape(1, 1, 3, N, N),
        psf=psf.reshape(1, 1, 1, N, N),
        model=np.zeros((1, 1, 3, N, N)),
        mask=np.stack([mask] * 3).reshape(1, 1, 3, N, N),
        threshold_per_cycle=np.full((1, 1, 3), 1e-7),
        max_iter_per_cycle_updated=np.full((1, 1, 3), 30, np.intc),
    )

    def call(threads, divergence):
        arguments = dict(
            cube, residual=cube["residual"].copy(), model=cube["model"].copy()
        )
        rss = reset_peak()
        _, stats = ext._with_force(
            {},
            "clean_cube",
            **arguments,
            processing_function_threads=threads,
            gain=0.3,
            asp_fused_threshold=fused,
            max_iter_divergence=divergence,
            divergence_rms_factor=1.3,
            divergence_peak_factor=float("inf"),
        )
        return (status_kib("VmHWM") - rss) * 1024, stats

    for threads in (1,) if args.one_worker else (1, 6):
        call(threads, 1)
        call(threads, -1)

    snapshot_bytes = 2 * cube["residual"][0, 0, 0].nbytes
    failures = []
    settings = (
        ((1, 1),) if args.one_worker else ((1, 1), (3, 3), (6, 3), (0, 1), (-1, 1))
    )
    for threads, workers in settings:
        rows = [call(threads, divergence) for divergence in (1, -1, 1, -1)]
        on = [peak for peak, stats in rows[::2]]
        off = [peak for peak, stats in rows[1::2]]
        assert all(
            stats["certified_planes"] == 3 and stats["snapshots"] == 3
            for _, stats in rows[::2]
        )
        assert all(stats["snapshots"] == 0 for _, stats in rows[1::2])
        extra = min(on) - min(off)
        print(
            f"{threads=} {on=} {off=} extra={extra} bytes "
            f"({extra / 2**20:.2f} MiB; one snapshot = {snapshot_bytes / 2**20:g} MiB)"
        )
        if not 0.9 * snapshot_bytes <= extra <= 1.1 * workers * snapshot_bytes:
            failures.append(threads)
    if failures:
        raise SystemExit(
            f"RSS outside the 10% tolerance for thread settings {failures}"
        )


if __name__ == "__main__":
    main()
