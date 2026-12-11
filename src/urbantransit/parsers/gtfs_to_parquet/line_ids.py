"""Line ids: group trips with the same stop pattern into lines, and
split lines whose schedules overlap."""

import listandstruct as ls
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from urbantransit.utils.ids import hash_to_id


def _list_rows(series: pd.Series):
    """Read rows of an int ListArray series as 2D numpy arrays.

    The lists are converted to numpy once; the returned function takes
    row positions whose lists have the same length (a line_gid group)
    and returns an int64 array of shape (len(positions), list_length).
    Much faster than selecting the rows in pandas for each group.
    """

    pa_arr = series.array._pa_array
    if isinstance(pa_arr, pa.ChunkedArray):
        pa_arr = pa_arr.combine_chunks()
    values = pc.list_flatten(pa_arr).to_numpy(zero_copy_only=False)
    values = values.astype("int64")
    lengths = pc.fill_null(pc.list_value_length(pa_arr), 0)
    offsets = np.concatenate(([0], np.cumsum(lengths.to_numpy(zero_copy_only=False))))

    def rows(positions: np.ndarray) -> np.ndarray:
        positions = np.asarray(positions)
        if len(positions) == 0:
            return np.empty((0, 0), dtype="int64")
        width = offsets[positions[0] + 1] - offsets[positions[0]]
        return values[offsets[positions][:, None] + np.arange(width)]

    return rows


def _content_order(lines: pd.DataFrame) -> np.ndarray:
    """Rank of each trip within its line_gid group, from its content only.

    Trips are ordered by their departure times (first stop first), then
    arrival times, then service days (``_days`` hash column, if present),
    so that splitting does not depend on the order of trips in the file.
    Trips of a line_gid group share a stop pattern: their lists have the
    same length.
    """

    order = np.zeros(len(lines), dtype=np.int64)
    days = (
        lines["_days"].to_numpy(dtype="uint64")
        if "_days" in lines.columns
        else np.zeros(len(lines), dtype="uint64")
    )
    departure_rows = _list_rows(lines["departure"])
    arrival_rows = _list_rows(lines["arrival"])
    groups = lines.groupby("line_gid", sort=False).indices
    for positions in groups.values():
        departures = departure_rows(positions)
        arrivals = arrival_rows(positions)
        # np.lexsort sorts by the last key first
        keys = [days[positions]]
        keys += [arrivals[:, j] for j in reversed(range(arrivals.shape[1]))]
        keys += [departures[:, j] for j in reversed(range(departures.shape[1]))]
        order[positions] = np.argsort(np.lexsort(keys), kind="stable")
    return order


def _sort_by_content(lines: pd.DataFrame) -> pd.DataFrame:
    """Sort trips by line_gid, then by content (see _content_order)."""
    if "_order" not in lines.columns:
        lines = lines.assign(_order=_content_order(lines))
    return lines.sort_values(["line_gid", "_order"], kind="stable")


def _split_conflicting_lines_min_groups(lines: pd.DataFrame) -> pd.DataFrame:
    """Split line_gid groups with overlapping schedules, in as few groups
    as possible.

    This is the "minimum number of resources/vehicles" interval
    partitioning problem, but using the *exact* per-stop compatibility
    test (a candidate trip can extend a sub-line only if its departure
    is at or after that sub-line's last-assigned-trip arrival at every
    shared stop), not a coarser whole-trip first-departure/last-arrival reduction
    (which is stricter than necessary and can over-split schedules with
    varying dwell/travel times between stops).

    Within each original line_gid group, trips are processed in content
    order (see _content_order), which does not depend on the order of trips
    in the file. For each trip, every currently open sub-line is
    checked in one vectorized numpy comparison against the trip's
    departure array; among the compatible ones, the trip joins the
    sub-line whose last arrival is the "tightest fit" (largest maximum
    value), keeping sub-lines with more slack open for later trips -
    otherwise a new sub-line is opened. Because compatibility here is
    transitive along a chain (each trip's own arrival dominates its own
    departure at every stop, since dwell/travel times are >= 0), it is
    only ever necessary to compare a candidate trip against the *last*
    trip assigned to a sub-line, not the whole history.

    Important for shortest-path search: fewer line_gid groups means
    fewer distinct lines/edges to traverse, without sacrificing
    correctness (no two trips sharing a line_gid overlap at any stop).
    """

    lines = lines.copy()
    lines["line_gid"] = lines["line_gid"].astype("uint64[pyarrow]")
    lines = _sort_by_content(lines)
    lines = lines.reset_index(drop=True)

    sub_line = np.empty(len(lines), dtype=np.int64)

    departure_rows = _list_rows(lines["departure"])
    arrival_rows = _list_rows(lines["arrival"])
    # positions of each group in table order (lines has a RangeIndex)
    for positions in lines.groupby("line_gid", sort=False).indices.values():
        departures = departure_rows(positions)
        arrivals = arrival_rows(positions)

        n_rows = len(positions)
        assignment = np.empty(n_rows, dtype=np.int64)

        # last-assigned-trip arrival array for each currently open
        # sub-line, pre-allocated once (at most n_rows chains can ever
        # be open) and updated in place - avoids rebuilding a fresh
        # matrix (np.vstack) on every row
        chain_arrival = np.empty((n_rows, arrivals.shape[1]), dtype=np.int64)
        # cached max of each open chain's last arrival, so picking the
        # "tightest fit" doesn't recompute .max(axis=1) over the full
        # chain matrix on every row
        chain_tightness = np.empty(n_rows, dtype=np.int64)
        n_chains = 0

        for row in range(n_rows):
            chosen = -1
            if n_chains:
                open_chains = chain_arrival[:n_chains]
                compatible = np.flatnonzero(
                    np.all(departures[row] >= open_chains, axis=1)
                )
                if compatible.size == 1:
                    chosen = int(compatible[0])
                elif compatible.size > 1:
                    # tightest fit: prefer the sub-line closest to being
                    # "full", keeping looser sub-lines open for later
                    # trips
                    tightness = chain_tightness[compatible]
                    chosen = int(compatible[np.argmax(tightness)])

            if chosen == -1:
                chosen = n_chains
                n_chains += 1

            chain_arrival[chosen] = arrivals[row]
            chain_tightness[chosen] = arrivals[row].max()
            assignment[row] = chosen

        sub_line[positions] = assignment

    combo = pd.DataFrame({"line_gid": lines["line_gid"].to_numpy(), "_sub": sub_line})
    # assign via .to_numpy(): hash_pandas_object returns a default
    # RangeIndex, while `lines` keeps its sort_values-reordered index, so
    # a direct Series assignment would silently misalign by label
    lines["line_gid"] = hash_to_id(pd.util.hash_pandas_object(combo, index=False))
    lines["line_gid"] = lines["line_gid"].astype("uint64[pyarrow]")

    return lines


def _finalize_line_gid(lines: pd.DataFrame) -> pd.Series:
    """Resolve overlapping schedules and
    return the final seq_id -> line_gid mapping.

    ``lines`` must have one row per seq_id with seq_id, line_gid,
    arrival, departure and _first_dep columns.
    """

    lines = _split_conflicting_lines_min_groups(lines)
    return lines.set_index("seq_id")["line_gid"]


def line_id(
    sequence: pd.DataFrame,
    split_by: bool | str = False,
) -> pd.Series:
    """Map each seq_id to a line_gid.
    A line_gid groups trips with the same stop pattern and non-overlapping times.

    Parameters
    ----------
    sequence : pd.DataFrame
        must contain seq_id, stop_gid, stop_sequence, departure, arrival columns,
        plus split_by column and direction_id .
    split_by : bool | str, default False
        if True, trips sharing an identical stop pattern but with a different
        route_gid are assigned different line_gid values.
        if a string, it specifies the column name to split by.

    Trips of a stop pattern whose schedules overlap are split into several
    line_gid, as few as possible (see _split_conflicting_lines_min_groups).
    """

    cols = ["seq_id", "stop_gid", "stop_sequence", "departure", "arrival"]
    if isinstance(split_by, str):
        if split_by not in sequence.columns:
            raise ValueError(f"Column {split_by!r} not found in the DataFrame")

        cols = [*cols, split_by]

    if "time" in sequence.columns:  # service days of each trip
        cols = [*cols, "time"]
    df = sequence[cols].copy()

    # Build the ordered stop-pattern ListArray and hash it: a unique value per
    # distinct sequence of stops, taking stop order into account.
    stop_pattern = ls.list_array(df["stop_gid"], df["seq_id"], ignore_index=True)
    departure = ls.list_array(df["departure"], offsets=stop_pattern, ignore_index=True)
    arrival = ls.list_array(df["arrival"], offsets=stop_pattern, ignore_index=True)

    lines = df[["seq_id"]].drop_duplicates(ignore_index=True)
    lines["line_gid"] = ls.hash_list_array(stop_pattern)

    if isinstance(split_by, str):
        split_by_col = df.drop_duplicates("seq_id", ignore_index=True)[split_by]
        combo = pd.DataFrame(
            {
                "line_gid": lines["line_gid"].to_numpy(),
                split_by: split_by_col.to_numpy(),
            }
        )
        lines["line_gid"] = pd.util.hash_pandas_object(combo, index=False).astype(
            "uint64[pyarrow]"
        )

    lines["arrival"] = arrival
    lines["departure"] = departure
    lines["_first_dep"] = lines["departure"].listarray.get(0)
    if "time" in df.columns:
        days = df.drop_duplicates("seq_id", ignore_index=True)["time"]
        lines["_days"] = ls.hash_list_array(days).to_numpy()

    return _finalize_line_gid(lines)
