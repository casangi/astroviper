import itertools

import xarray as xr


def get_composite_field_name_array(ps):
    """Assemble a composite field_name vs time array for the entire processing set.

    For now we take the optimistic view that we can do this for each
    spectral window and that the longest one will have everything.

    """
    d = {}
    for x in ps.values():
        spw = x.frequency.attrs["spectral_window_name"]
        fields = x.field_name
        d.setdefault(spw, []).append(fields)
    all_fields = {k: xr.concat(v, dim="time", join="outer") for (k, v) in d.items()}
    # Then we heuristically hope that the longest time axis is good enough:
    composite_fields = sorted(all_fields.items(), key=lambda item: len(item[1].time))[
        0
    ][1].compute()
    return composite_fields


def split_by_solint(ps, solint):
    """Given a processing set, split it in time by tiles of a given
    solution interval in such a way that solution intervals do not
    cross field boundaries."""
    composite_fields = get_composite_field_name_array(ps)
    all_field_names = set(composite_fields.values)

    global_times = composite_fields.time
    # I sprinkle invocations to .compute() whenever
    # things break and the interpret suggests it
    idx = global_times.indexes["time"]
    solint_intervals_by_field = {}
    for f in all_field_names:
        # We split by fields first and then do solints because field
        # boundaries come for free that way, mostly
        t_f = global_times[composite_fields.field_name.compute() == f]
        # Now we try to solint it
        l_ind_groups = []  # Collect indices for some reason
        t0 = float(t_f[0].values)
        while True:
            # This is O(log(n)) on ordered arrays, which counts for a lot.
            # Also: I increasingly rely on LLMs for the xarray API and yes,
            # that does worry me.
            i0, i1 = idx.slice_locs(t0, t0 + solint)
            i1 = int(i1)  # Because we get an np.int64, because everything is stupid
            l_ind_groups.append((i0, i1))
            if i1 >= len(global_times):
                break
            t0 = float(global_times[i1].values)
        solint_intervals_by_field[f] = l_ind_groups
    # Now we transform this into the format used by
    # graphviper.graph_tools.coordinate_utils.make_parallel_coord
    big_list_of_slices = sorted(itertools.chain(*solint_intervals_by_field.values()))
    slices = {}
    edges = []
    chunks = {}
    for i, s0 in enumerate(big_list_of_slices):
        s = slice(*s0)
        slices[i] = s
        edges += [global_times[s.start].values, global_times[s.stop - 1].values]
        chunks[i] = global_times.isel(time=s).values
    solint_windows = {
        "data": global_times.values,
        "data_chunks": chunks,
        "data_chunks_edges": edges,
        "data_chunk_slices": slices,
        "attrs": global_times.attrs,
        "dims": ("time",),
    }
    return solint_windows


def split_by_scan(ps):
    composite_fields = get_composite_field_name_array(ps)
    global_times = composite_fields.time
    scans = sorted(set(global_times.scan_name.values))
    idx = global_times.indexes["time"]
    l_ind_groups = []  # Collect indices for some reason
    for s in scans:
        t_s = global_times[composite_fields.scan_name.compute() == s]
        # Now we try to solint it
        t0 = float(t_s[0].values)
        t1 = float(t_s[-1].values)
        i0, i1 = idx.slice_locs(t0, t1)
        i1 = int(i1)  # Because we get an np.int64, because everything is stupid
        l_ind_groups.append((i0, i1))
    # Now we transform this into the format used by
    # graphviper.graph_tools.coordinate_utils.make_parallel_coord
    # breakpoint()
    slices = {}
    edges = []
    chunks = {}
    for j, (i0, i1) in enumerate(l_ind_groups):
        s = slice(i0, i1)
        slices[j] = s
        edges += [global_times[i0].values, global_times[i1 - 1].values]
        chunks[j] = global_times[i0:i1].values
    solint_windows = {
        "data": global_times.values,
        "data_chunks": chunks,
        "data_chunks_edges": edges,
        "data_chunk_slices": slices,
        "attrs": global_times.attrs,
        "dims": ("time",),
    }
    return solint_windows
