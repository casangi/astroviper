"""Tests for astroviper.utils.data_partitioning."""

import itertools
import math
import socket
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import dask
import numpy as np
import pytest
import xarray as xr
from graphviper.graph_tools.coordinate_utils import make_parallel_coord

from astroviper.utils import data_partitioning
from astroviper.utils.data_partitioning import (
    COMPUTE_RESOURCES_HOST_KEYS,
    COMPUTE_RESOURCES_KEYS,
    calculate_data_chunking,
    calculate_frequency_chunking,
    check_compute_resources,
    get_compute_resources,
    get_thread_info,
    processing_function_threads_resolved,
    resolve_processing_function_threads,
    share_memory_of_workers,
)

# The simulated observation of tests/component/test_point_source_flux_recovery.py
FLUX_RECOVERY_DIMS_SIZES = {"time": 48, "frequency": 5}


def graph_chunking(chunking_dims_sizes, n_threads, tasks_per_thread=2):
    """Chunking with enough memory that the target is n_threads * tasks_per_thread,
    capped at the number of samples."""
    return calculate_data_chunking(
        1e-9,
        chunking_dims_sizes,
        {"n_threads": n_threads, "memory_per_thread": 1.0},
        tasks_per_thread=tasks_per_thread,
    )


def check_chunking(chunking_dims_sizes, n_chunks_dict, n_chunks_target):
    """Every axis gets 1 to its size chunks, at least n_chunks_target in all, and the
    parallel coordinates made from them assign every sample exactly once."""
    assert n_chunks_dict.keys() == chunking_dims_sizes.keys()
    assert math.prod(n_chunks_dict.values()) >= n_chunks_target
    for dim, size in chunking_dims_sizes.items():
        assert 1 <= n_chunks_dict[dim] <= size
        coord = xr.DataArray(np.arange(size, dtype=float), dims=dim)
        parallel_coord = make_parallel_coord(coord=coord, n_chunks=n_chunks_dict[dim])
        np.testing.assert_array_equal(
            np.concatenate(list(parallel_coord["data_chunks"].values())), coord.values
        )


@pytest.mark.parametrize("n_threads", [1, 2, 4, 8, 12, 16, 24, 32, 48])
def test_time_and_frequency_chunking(n_threads):
    """24 threads x 2 tasks per thread ask for 48 chunks, more than there are channels."""
    n_chunks_dict = graph_chunking(FLUX_RECOVERY_DIMS_SIZES, n_threads)
    check_chunking(FLUX_RECOVERY_DIMS_SIZES, n_chunks_dict, 2 * n_threads)
    assert math.prod(n_chunks_dict.values()) == 2 * n_threads


@pytest.mark.parametrize(
    "chunking_dims_sizes, n_threads",
    [
        ({"time": 48, "frequency": 1}, 24),  # raised IndexError
        ({"time": 1, "frequency": 1}, 1),  # gave 2 chunks per axis
        ({"time": 2, "frequency": 2}, 24),
        ({"time": 3, "frequency": 3}, 4),  # 8 chunks: looped forever
        ({"time": 4, "frequency": 3}, 24),  # 12 chunks: looped forever
    ],
)
def test_short_axes(chunking_dims_sizes, n_threads):
    n_chunks_dict = graph_chunking(chunking_dims_sizes, n_threads)
    n_chunks_target = min(2 * n_threads, math.prod(chunking_dims_sizes.values()))
    check_chunking(chunking_dims_sizes, n_chunks_dict, n_chunks_target)


def test_memory_sets_the_chunk_count():
    """A memory driven target of 37 chunks, a prime larger than either axis, is met."""
    chunking_dims_sizes = {"l": 30, "m": 30}
    n_chunks_dict = calculate_data_chunking(
        1.0,
        chunking_dims_sizes,
        {"n_threads": 2, "memory_per_thread": 900 / 36.5},
        tasks_per_thread=1,
    )
    check_chunking(chunking_dims_sizes, n_chunks_dict, 37)


def test_every_target_on_small_axes():
    for sizes in itertools.chain(
        itertools.product(range(1, 9), repeat=2),
        itertools.product(range(1, 5), repeat=3),
    ):
        chunking_dims_sizes = {f"dim_{i}": size for i, size in enumerate(sizes)}
        for n_chunks_target in range(1, math.prod(sizes) + 1):
            n_chunks_dict = graph_chunking(chunking_dims_sizes, n_chunks_target, 1)
            check_chunking(chunking_dims_sizes, n_chunks_dict, n_chunks_target)


def test_calculate_frequency_chunking_accounts_for_constant_memory(monkeypatch):
    """The shared frequency helper forwards fixed and per-channel allocations."""
    call = {}

    def chunking(memory_per_frequency, sizes, thread_info, **kwargs):
        call.update(
            memory_per_frequency=memory_per_frequency,
            sizes=sizes,
            thread_info=thread_info,
            **kwargs,
        )
        return {"frequency": 3}

    monkeypatch.setattr(
        "astroviper.utils.data_partitioning.calculate_data_chunking", chunking
    )
    assert (
        calculate_frequency_chunking(
            12,
            0.25,
            1.5,
            None,
            {"n_threads": 2, "memory_per_thread": 4.0},
        )
        == 3
    )
    assert call == {
        "memory_per_frequency": 0.25,
        "sizes": {"frequency": 12},
        "thread_info": {"n_threads": 2, "memory_per_thread": 4.0},
        "constant_memory": 1.5,
        "tasks_per_thread": 4,
    }


def test_calculate_frequency_chunking_keeps_explicit_override(monkeypatch):
    """An explicit task count does not query cluster state or memory."""
    monkeypatch.setattr(
        "astroviper.utils.data_partitioning.get_thread_info",
        lambda: pytest.fail("explicit chunking must not inspect the cluster"),
    )
    assert calculate_frequency_chunking(12, 0.25, 1.5, 7) == 7


@pytest.mark.parametrize(
    "workers, n_tasks, memory_of_task",
    [
        ([(24, 30.0)], 1, 30.0),
        ([(24, 30.0)], 7, 30.0 / 7),
        # The tasks get no memory of another worker. Of nine tasks one worker has three.
        ([(6, 30.0)] * 4, 1, 30.0),
        ([(6, 30.0)] * 4, 9, 10.0),
        # As many tasks as threads, or more: the memory of a thread.
        ([(24, 30.0)], 24, 1.25),
        ([(6, 30.0)] * 4, 1000, 5.0),
        # The worker with the least memory for a task counts.
        ([(2, 8.0), (8, 16.0)], 6, 4.0),
        ([(2, 8.0), (8, 16.0)], 60, 2.0),
    ],
)
def test_the_tasks_of_a_worker_share_its_memory(workers, n_tasks, memory_of_task):
    records = {
        str(i): {"nthreads": n_threads, "memory_limit": size * 1024**3}
        for i, (n_threads, size) in enumerate(workers)
    }
    client = types.SimpleNamespace(
        cluster=None, scheduler_info=lambda: {"workers": records}
    )
    thread_info = get_thread_info(client)
    shared = share_memory_of_workers(thread_info, n_tasks)
    assert shared["n_threads"] == sum(n_threads for n_threads, _ in workers)
    assert shared["memory_per_thread"] == pytest.approx(memory_of_task)
    # A user can give the two numbers alone.
    del thread_info["workers"]
    assert share_memory_of_workers(thread_info, n_tasks) == thread_info


def test_compute_resources_of_the_threaded_scheduler():
    """Without a client the graphs run on the local thread pool: num_workers
    threads, else dask's CPU_COUNT, on this host."""
    from dask.system import CPU_COUNT

    with dask.config.set(scheduler="threads", num_workers=3):
        resources = get_compute_resources("dask", 2)
    assert tuple(resources) == COMPUTE_RESOURCES_KEYS
    assert resources["scheduler"] == "threads"
    assert resources["processing_function_threads"] == 2
    assert (resources["n_hosts"], resources["n_workers"]) == (1, 1)
    assert resources["n_worker_slots"] == 3
    assert resources["worker_memory_limit_bytes"] is None
    (hostname,) = resources["hosts"]
    assert hostname == socket.gethostname()
    assert tuple(resources["hosts"][hostname]) == COMPUTE_RESOURCES_HOST_KEYS
    assert resources["n_logical_cpus"] > 0 and resources["memory_total_bytes"] > 0
    with dask.config.set(scheduler="threads"):
        assert get_compute_resources("dask", 1)["n_worker_slots"] == CPU_COUNT
    check_compute_resources(resources)


def test_compute_resources_of_the_local_schedulers():
    with dask.config.set(scheduler="sync"):
        resources = get_compute_resources("dask", 1)
    assert resources["scheduler"] == "synchronous"
    assert (resources["n_workers"], resources["n_worker_slots"]) == (1, 1)
    with dask.config.set(scheduler="processes", num_workers=3):
        resources = get_compute_resources("dask", 1)
    assert resources["scheduler"] == "processes"
    assert (resources["n_workers"], resources["n_worker_slots"]) == (3, 3)


def test_compute_resources_unknown_pool_size():
    """A custom pool, or the threaded scheduler from another thread without
    num_workers, has a size the helper cannot know."""
    with ThreadPoolExecutor(2) as pool, dask.config.set(scheduler="threads", pool=pool):
        assert get_compute_resources("dask", 1)["n_worker_slots"] is None
    with dask.config.set(scheduler="processes", pool=object()):
        resources = get_compute_resources("dask", 1)
    assert resources["n_workers"] is None and resources["n_worker_slots"] is None
    found = []
    with dask.config.set(scheduler="threads"):
        thread = threading.Thread(
            target=lambda: found.append(get_compute_resources("dask", 1))
        )
        thread.start()
        thread.join()
    assert found[0]["n_worker_slots"] is None
    assert found[0]["n_hosts"] == 1


def test_compute_resources_of_an_unrecognised_scheduler():
    def scheduler(*args, **kwargs):
        raise AssertionError("not called")

    with dask.config.set(scheduler=scheduler):
        resources = get_compute_resources("dask", 1)
    assert resources["scheduler"] is None and resources["hosts"] is None
    assert resources["n_hosts"] is None and resources["n_worker_slots"] is None


def test_compute_resources_of_a_distributed_cluster():
    from distributed import Client, LocalCluster

    with (
        LocalCluster(
            n_workers=2,
            threads_per_worker=2,
            memory_limit="1GiB",
            processes=False,
            dashboard_address=None,
        ) as cluster,
        Client(cluster),
    ):
        resources = get_compute_resources("dask", 4)
    assert resources["scheduler"] == "distributed"
    assert resources["n_hosts"] == 1
    assert (resources["n_workers"], resources["n_worker_slots"]) == (2, 4)
    assert resources["worker_memory_limit_bytes"] == 2 * 2**30
    host = resources["hosts"][socket.gethostname()]
    for key in COMPUTE_RESOURCES_HOST_KEYS:
        assert host[key] == resources[key], key
    check_compute_resources(resources)


def test_compute_resources_without_worker_memory_limits():
    from distributed import Client, LocalCluster

    with (
        LocalCluster(
            n_workers=1,
            threads_per_worker=3,
            memory_limit=0,
            processes=False,
            dashboard_address=None,
        ) as cluster,
        Client(cluster),
    ):
        resources = get_compute_resources("dask", 1)
    assert resources["n_worker_slots"] == 3
    assert resources["worker_memory_limit_bytes"] is None


@pytest.mark.parametrize("world_size, n_workers", [(5, 4), (1, None)])
def test_compute_resources_of_mpi(monkeypatch, world_size, n_workers):
    """The static mpi4py.futures pool is every rank but the manager."""
    mpi = types.SimpleNamespace(
        COMM_WORLD=types.SimpleNamespace(Get_size=lambda: world_size)
    )
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=mpi))
    monkeypatch.setitem(sys.modules, "mpi4py.MPI", mpi)
    resources = get_compute_resources("mpi", 4)
    assert resources["scheduler"] == "mpi4py.futures"
    assert resources["mpi_world_size"] == world_size
    assert resources["n_workers"] == resources["n_worker_slots"] == n_workers
    assert resources["hosts"] is None and resources["n_hosts"] is None
    check_compute_resources(resources)


def test_compute_resources_refuse_unknown_values():
    with pytest.raises(ValueError, match="Unknown compute_backend 'spark'"):
        get_compute_resources("spark", 1)
    check_compute_resources({"n_worker_slots": 112})  # absent keys are unknown
    with pytest.raises(ValueError, match="unknown keys \\['parallelism'\\]"):
        check_compute_resources({"parallelism": 4})
    with pytest.raises(ValueError, match="compute_backend"):
        check_compute_resources({"compute_backend": "spark"})
    with pytest.raises(ValueError, match="scheduler"):
        check_compute_resources({"scheduler": "slurm"})
    with pytest.raises(ValueError, match="hosts'\\]\\['node'\\] has unknown keys"):
        check_compute_resources({"hosts": {"node": {"cores": 8}}})


def _log_messages(monkeypatch):
    """The (level, message) of every info and warning of the toolviper logger."""
    messages = []
    for level in ("info", "warning"):
        monkeypatch.setattr(
            f"toolviper.utils.logger.{level}",
            lambda message, *args, level=level, **kwargs: messages.append(
                (level, message)
            ),
        )
    return messages


def test_resolve_threads_on_the_local_host(monkeypatch):
    """0 gives the CPUs per thread of the local scheduler, at least 1, with a
    warning when the scheduler alone has more threads than the host CPUs. The
    CPUs are dask.system.CPU_COUNT, not os.cpu_count()."""
    monkeypatch.setattr("dask.system.CPU_COUNT", 12)
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.process_cpu_count", lambda: 64, raising=False)
    messages = _log_messages(monkeypatch)
    with dask.config.set(scheduler="threads", num_workers=4):
        assert resolve_processing_function_threads(0, "dask") == 3
    with dask.config.set(scheduler="sync"):
        assert resolve_processing_function_threads(0, "dask") == 12
    with dask.config.set(scheduler="processes", num_workers=5):
        assert resolve_processing_function_threads(0, "dask") == 2
    assert messages == [
        (
            "info",
            f"processing_function_threads=0 resolved to {count}, the CPUs per "
            "Dask worker thread of the host with the fewest.",
        )
        for count in (3, 12, 2)
    ]
    messages.clear()
    with dask.config.set(scheduler="threads", num_workers=16):
        assert resolve_processing_function_threads(0, "dask") == 1
    assert [level for level, _ in messages] == ["info", "warning"]
    assert messages[1][1] == (
        "processing_function_threads=1 times the Dask worker threads exceeds the "
        f"CPUs of 1 host: {socket.gethostname()} (16 worker threads, 12 CPUs)."
    )


def test_resolve_threads_keeps_other_counts(monkeypatch):
    """Counts other than 0 are returned unchanged, with the warning only for an
    oversubscribed host; values that are not integers are not looked at."""
    monkeypatch.setattr("dask.system.CPU_COUNT", 12)
    messages = _log_messages(monkeypatch)
    with dask.config.set(scheduler="threads", num_workers=4):
        assert resolve_processing_function_threads(3, "dask") == 3
        assert resolve_processing_function_threads(np.int64(2), "dask") == 2
        assert resolve_processing_function_threads(-1, "dask") == -1
        assert messages == []
        assert resolve_processing_function_threads(4, "dask") == 4
    assert messages == [
        (
            "warning",
            "processing_function_threads=4 times the Dask worker threads exceeds the "
            f"CPUs of 1 host: {socket.gethostname()} (4 worker threads, 12 CPUs).",
        )
    ]
    monkeypatch.setattr(
        "astroviper.utils.data_partitioning._dask_hosts",
        lambda: pytest.fail("a value that is not an integer needs no query"),
    )
    for value in (None, 1.5, True, False):
        assert resolve_processing_function_threads(value, "dask") is value


def test_resolve_threads_inside_the_block_of_a_resolved_count(monkeypatch):
    """Inside processing_function_threads_resolved the block's count comes back
    without a query or a warning; 0, other counts and the count after the block
    are resolved as usual, and an inner block's count holds until it ends."""
    monkeypatch.setattr("dask.system.CPU_COUNT", 12)
    messages = _log_messages(monkeypatch)
    queries = []
    real_dask_hosts = data_partitioning._dask_hosts

    def dask_hosts():
        queries.append(1)
        return real_dask_hosts()

    monkeypatch.setattr(data_partitioning, "_dask_hosts", dask_hosts)
    with dask.config.set(scheduler="threads", num_workers=4):
        with processing_function_threads_resolved(4):
            assert resolve_processing_function_threads(4, "dask") == 4
            assert resolve_processing_function_threads(np.int64(4), "dask") == 4
            assert (queries, messages) == ([], [])
            with processing_function_threads_resolved(3):
                assert resolve_processing_function_threads(4, "dask") == 4
                assert resolve_processing_function_threads(3, "dask") == 3
            assert resolve_processing_function_threads(0, "dask") == 3
            assert resolve_processing_function_threads(4, "dask") == 4
        assert resolve_processing_function_threads(4, "dask") == 4
        with processing_function_threads_resolved(0):
            assert resolve_processing_function_threads(0, "dask") == 3
    assert len(queries) == 4
    assert [level for level, _ in messages] == ["warning", "info", "warning", "info"]


def test_resolve_threads_when_the_cpus_per_thread_are_not_known(monkeypatch):
    """MPI (not queried), an unrecognised scheduler and a pool of unknown size
    give 1, without a warning."""
    messages = _log_messages(monkeypatch)
    with ThreadPoolExecutor(2) as pool, dask.config.set(scheduler="threads", pool=pool):
        assert resolve_processing_function_threads(0, "dask") == 1
        assert resolve_processing_function_threads(64, "dask") == 64

    def scheduler(*args, **kwargs):
        raise AssertionError("not called")

    with dask.config.set(scheduler=scheduler):
        assert resolve_processing_function_threads(0, "dask") == 1
    monkeypatch.setattr(
        "astroviper.utils.data_partitioning._dask_hosts",
        lambda: pytest.fail("MPI gives no CPU counts to query"),
    )
    assert resolve_processing_function_threads(0, "mpi") == 1
    assert resolve_processing_function_threads(64, "mpi") == 64
    assert (
        messages
        == [
            (
                "info",
                "processing_function_threads=0 resolved to 1: the CPUs per Dask worker "
                "thread are not known.",
            )
        ]
        * 3
    )


def test_resolve_threads_over_the_hosts_of_a_distributed_client(monkeypatch):
    """The smallest ratio over the hosts, each host's CPUs the smallest count of
    its workers; one warning lists every oversubscribed host. Every count takes
    one query of the workers."""
    n_cpus = {
        "tcp://a:1": ("node-a", 16),
        "tcp://b:1": ("node-b", 24),
        "tcp://b:2": ("node-b", 16),
    }
    queries = []

    class Client:
        def get(self, *args, **kwargs):
            raise AssertionError("not called")

        def scheduler_info(self, n_workers):
            return {"workers": dict.fromkeys(n_cpus, {"nthreads": 4})}

        def run(self, function, workers):
            queries.append(workers)
            return {
                address: {
                    "hostname": n_cpus[address][0],
                    "n_logical_cpus": 64,
                    "memory_total_bytes": 2**30,
                    "n_available_cpus": n_cpus[address][1],
                }
                for address in workers
            }

    monkeypatch.setattr("distributed.Client", Client)
    messages = _log_messages(monkeypatch)
    with dask.config.set(scheduler=Client().get):
        assert resolve_processing_function_threads(0, "dask") == 2
        assert resolve_processing_function_threads(3, "dask") == 3
        assert resolve_processing_function_threads(5, "dask") == 5
    assert queries == [list(n_cpus)] * 3
    assert [level for level, _ in messages] == ["info", "warning", "warning"]
    assert messages[1][1].endswith(
        "CPUs of 1 host: node-b (8 worker threads, 16 CPUs)."
    )
    assert messages[2][1].endswith(
        "CPUs of 2 hosts: node-a (4 worker threads, 16 CPUs), "
        "node-b (8 worker threads, 16 CPUs)."
    )


def test_resolve_threads_of_a_local_cluster(monkeypatch):
    """The workers of a distributed client report dask.system.cpu_count(), not
    os.cpu_count(), in the one call that every integer count makes."""
    from distributed import Client, LocalCluster

    calls = []
    run = Client.run

    def counted_run(client, function, *args, **kwargs):
        calls.append(function)
        return run(client, function, *args, **kwargs)

    monkeypatch.setattr(Client, "run", counted_run)
    monkeypatch.setattr("dask.system.cpu_count", lambda: 7)
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.process_cpu_count", lambda: 64, raising=False)
    with (
        LocalCluster(
            n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None
        ) as cluster,
        Client(cluster),
    ):
        assert resolve_processing_function_threads(0, "dask") == 3
        assert len(calls) == 1
        assert resolve_processing_function_threads(4, "dask") == 4
        assert len(calls) == 2
        assert resolve_processing_function_threads(None, "dask") is None
        assert resolve_processing_function_threads(0, "mpi") == 1
        assert len(calls) == 2
