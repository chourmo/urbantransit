"""Timetable: stop_times parsing, times in seconds, service days."""

import listandstruct as ls
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from ...constants import LAST_STOP
from ..parser import GTFSParser


def time_for_day(day: pd.Series) -> pd.Series:
    return 24 * 3600 * day.dt.weekday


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


def expand_days_and_compress(lines):
    """Compress lines by line_gid, results are sorted by line_gid and stop_sequence.

    ``lines`` has one row per trip and stop, with a ``_run_start`` column
    (first departure of the trip). Departure and arrival lists are sorted
    by run start time, day included: lists are chronological and the k-th
    value of every stop of a line_gid belongs to the same run.
    """

    df = lines.sort_values(["line_gid", "stop_sequence"], ignore_index=True)

    merged = df.drop(columns=["departure", "arrival", "time", "_run_start"])
    merged = merged.drop_duplicates(["line_gid", "stop_sequence"], keep="first")
    merged = merged.reset_index(drop=True)

    cols = [
        "line_gid",
        "stop_sequence",
        "departure",
        "arrival",
        "_run_start",
        "time",
    ]
    exploded = df[cols].explode("time")
    exploded["departure"] += exploded["time"]
    exploded["arrival"] += exploded["time"]
    exploded["_run_start"] += exploded["time"]
    del exploded["time"]
    exploded = exploded.sort_values(
        ["line_gid", "stop_sequence", "_run_start"], kind="stable"
    )

    cols = ["line_gid", "stop_sequence"]
    merged.loc[:, "departure"] = ls.list_array(
        exploded["departure"], exploded[cols], ignore_index=True
    )
    merged.loc[:, "arrival"] = ls.list_array(
        exploded["arrival"], exploded[cols], ignore_index=True
    )

    return merged
