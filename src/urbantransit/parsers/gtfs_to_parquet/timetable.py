"""Timetable: stop_times parsing, times in seconds, service days."""

import listandstruct as ls
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from ...constants import LAST_STOP
from ..parser import GTFSParser


def time_for_day(day: pd.Series) -> pd.Series:
    return 24 * 3600 * day.dt.day_of_week


def normalize_sequence(sequence: pd.DataFrame) -> pd.DataFrame:
    """Update stop_sequences to normalized form: starts at 0, increment by 1,
    last stop is 65535."""
    df = sequence.to_frame("seqid").copy()
    df["seq"] = 1
    df["seq"] = df.groupby("seqid")["seq"].cumsum() - 1
    df["max"] = df.groupby("seqid")["seq"].transform("max")
    df.loc[df["max"] == df.seq, "seq"] = LAST_STOP

    return df["seq"].astype(pd.ArrowDtype(pa.uint16()))


def to_seconds(df):
    """Return seconds from midnight for a time string in the format HH:MM:SS
    or H:MM:SS. Handle times higher than 24:00:00."""
    array = pa.array(df, from_pandas=True, type=pa.string())

    # first 0 is optional per spec, force to 8 caracters
    array = pc.ascii_lpad(array, 8, "0")
    array = pc.binary_replace_slice(array, start=2, stop=3, replacement=b"")
    array = pc.binary_replace_slice(array, start=4, stop=5, replacement=b"")

    array = pc.cast(array, pa.int64(), safe=False)

    hours = pc.floor(pc.divide(array, 10000))
    minutes = pc.floor(pc.divide(pc.subtract(array, pc.multiply(hours, 10000)), 100))
    sec = pc.subtract(
        array, pc.add(pc.multiply(hours, 10000), pc.multiply(minutes, 100))
    )

    result = pc.add(sec, pc.add(pc.multiply(hours, 3600), pc.multiply(minutes, 60)))

    # signed dtype: downstream arrival/departure subtractions rely on
    # negative differences to detect schedule conflicts, which an
    # unsigned type would silently wrap around instead of representing
    return pd.Series(result, df.index, dtype="int32[pyarrow]")


def is_invalid_dist(distance: pd.Series, sequence: pd.DataFrame) -> pd.Series:
    """test if shape_dist_travelled is always increasing or na"""

    mask_next = distance > distance.shift(-1).fillna(0)
    mask_prev = distance < distance.shift(1).fillna(0)

    # case 1 : distance is na, set to invalid
    m1 = distance.isna()

    # case 2 : sequence is neither 0 or last point, compare to previous and
    # next distance
    m2 = (sequence.between(0, LAST_STOP, "neither")) & ((mask_next) | (mask_prev))

    # case 3 : first point and next distance lower
    m3 = (sequence == 0) & (mask_next)

    # case 3 : last point and previous distance higher
    m4 = (sequence == LAST_STOP) & (mask_prev)

    return m1 | ((distance.notna()) & ((m2) | (m3) | (m4)))


def interpolate_times(stops: pd.DataFrame) -> pd.DataFrame:
    """Fill missing arrival and departure seconds.

    A stop with only one of the two times gets the same value for both.
    A stop with no time is linearly interpolated by stop position between
    the surrounding timed stops. ``stops`` must be sorted by trip and stop
    sequence, with times at the first and last stop of each trip (as
    checked by GTFSStopTimesParser.validate), so the interpolation never
    crosses two trips.
    """

    arrival = stops["arrival"].fillna(stops["departure"])
    departure = stops["departure"].fillna(stops["arrival"])
    missing = departure.isna()
    if missing.any():
        positions = np.arange(len(stops), dtype="float64")
        known = ~missing.to_numpy()
        filled = np.interp(
            positions,
            positions[known],
            departure.to_numpy(dtype="float64", na_value=np.nan)[known],
        )
        filled = pd.Series(np.round(filled), index=stops.index)
        departure = departure.fillna(filled)
        arrival = arrival.fillna(filled)

    stops["arrival"] = arrival.astype("int32[pyarrow]")
    stops["departure"] = departure.astype("int32[pyarrow]")
    return stops


def parse_stoptimes(parser: GTFSParser, trip_ids: pd.Series) -> pd.DataFrame:
    """Parse Stop Times whose trips_ids are in trip_ids, add seq_id, normalize
    headsign, stop_sequence and shape_dist"""

    stops = parser.get_stoptimes()

    # fix invalid stop_times
    stops.filter_trips(trip_ids)

    stops.set_sequence_id("trip_id", "seq_id")
    stops.drop_duplicate_stops()
    stops.drop_single_sequence()
    stops.drop_invalid_shapedist()

    stops = stops.data
    stops = stops.rename(columns={"shape_dist_traveled": "shape_dist"})

    # convert arrival_time and departure_time to seconds
    stops["arrival"] = to_seconds(stops["arrival_time"])
    stops["departure"] = to_seconds(stops["departure_time"])
    stops = stops.drop(columns=["departure_time", "arrival_time"])
    stops = interpolate_times(stops)

    stops.loc[:, "stop_sequence"] = normalize_sequence(stops["seq_id"])

    return stops


def run_rank(stops: pd.DataFrame) -> np.ndarray:
    """Rank of the trip of each row within its line_gid, in content order.

    ``stops`` has one row per trip (``seq_id``) and stop, with line_gid,
    stop_sequence, departure and arrival columns. Trips of a line_gid are
    ranked by their departures (first stop first), then arrivals, then
    seq_id: the order in which line_ids chains them, so that a trip never
    leaves a stop before the arrival of the trip ranked before it. Trips of
    a line_gid share a stop pattern: they have the same number of rows.
    """
    order = stops.sort_values(["line_gid", "seq_id", "stop_sequence"], kind="stable")
    departure = order["departure"].to_numpy(dtype="int64")
    arrival = order["arrival"].to_numpy(dtype="int64")
    seq_id = order["seq_id"].to_numpy()

    rank = np.empty(len(order), dtype="int64")
    for positions in order.groupby("line_gid", sort=False).indices.values():
        trips = np.unique(seq_id[positions])
        n_stops, rest = divmod(len(positions), len(trips))
        if rest:
            raise ValueError("trips of a line_gid must have the same stops")
        dep = departure[positions].reshape(len(trips), n_stops)
        arr = arrival[positions].reshape(len(trips), n_stops)
        # np.lexsort sorts by the last key first
        keys = [np.arange(len(trips))]
        keys += [arr[:, j] for j in reversed(range(n_stops))]
        keys += [dep[:, j] for j in reversed(range(n_stops))]
        trip_rank = np.empty(len(trips), dtype="int64")
        trip_rank[np.lexsort(keys)] = np.arange(len(trips))
        rank[positions] = np.repeat(trip_rank, n_stops)

    result = np.empty(len(stops), dtype="int64")
    result[stops.index.get_indexer(order.index)] = rank
    return result


def expand_days_and_compress(lines):
    """Compress lines by line_gid, results are sorted by line_gid and stop_sequence.

    ``lines`` has one row per trip and stop, with ``_run_start`` (first
    departure of the trip) and ``_run_rank`` columns. Departure and arrival
    lists are sorted
    by run start time, day included: lists are chronological and the k-th
    value of every stop of a line_gid belongs to the same run.

    Runs starting at the same time (two trips leaving the first stop
    together, one of them faster) are ordered by ``_run_rank`` (see
    run_rank), the same at every stop: sorting each stop on its own times
    could give each stop a different order of runs.
    """

    df = lines.sort_values(["line_gid", "stop_sequence"], ignore_index=True)

    merged = df.drop(
        columns=["departure", "arrival", "time", "_run_start", "_run_rank"]
    )
    merged = merged.drop_duplicates(["line_gid", "stop_sequence"], keep="first")
    merged = merged.reset_index(drop=True)

    cols = [
        "line_gid",
        "stop_sequence",
        "departure",
        "arrival",
        "_run_start",
        "_run_rank",
        "time",
    ]
    exploded = df[cols].explode("time")
    exploded["departure"] += exploded["time"]
    exploded["arrival"] += exploded["time"]
    exploded["_run_start"] += exploded["time"]
    del exploded["time"]
    exploded = exploded.sort_values(
        ["line_gid", "stop_sequence", "_run_start", "_run_rank"], kind="stable"
    )
    del exploded["_run_rank"]

    cols = ["line_gid", "stop_sequence"]
    merged.loc[:, "departure"] = ls.list_array(
        exploded["departure"], exploded[cols], ignore_index=True
    )
    merged.loc[:, "arrival"] = ls.list_array(
        exploded["arrival"], exploded[cols], ignore_index=True
    )

    return merged
