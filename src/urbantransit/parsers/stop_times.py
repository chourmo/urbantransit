import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from urbantransit.utils.logging import transitlog

from .base import _ConfiguredGTFSFileParser
from .stop_times_schema import (
    STOP_TIMES_BOOLEAN_COLS,
    STOP_TIMES_DEFAULTS,
    STOP_TIMES_SPEC,
)


class GTFSStopTimesParser(_ConfiguredGTFSFileParser):
    """Class to parse GTFS StopTimes.txt file"""

    filename: str = "stop_times.txt"
    is_required: bool = True
    unique_id: str | None = None
    file_type = "csv"
    spec = STOP_TIMES_SPEC
    defaults = STOP_TIMES_DEFAULTS
    boolean_cols = STOP_TIMES_BOOLEAN_COLS
    required_fields = ("trip_id", "stop_id", "stop_sequence")
    enum_fields = {"pickup_type": range(4), "drop_off_type": range(4)}
    range_fields = {"stop_sequence": (0, None), "shape_dist_traveled": (0, None)}
    # "raise" or "warn" when times go backwards along a trip (see validate)
    time_order: str = "raise"

    def set_sequence_id(self, id: str = "trip_id", name: str = "seq_id") -> None:
        """Sort stop_times by trip and stop_sequence, and number each trip.

        Rows may be in any order in the file: rows of a trip are grouped and
        sorted by stop_sequence (stable sort, rows with the same stop_sequence
        keep the file order). Trips keep the order of their first row in the
        file, so a file already sorted is unchanged. Each trip gets one
        sequence id, starting at 0.
        """
        df = self.data
        position = pd.Series(range(len(df)), index=df.index)
        first_row = position.groupby(df[id]).transform("min")
        order = pd.DataFrame(
            {"_first": first_row.to_numpy(), "_seq": df["stop_sequence"].to_numpy()}
        )
        order = order.sort_values(["_first", "_seq"], kind="stable").index
        if not (order == range(len(df))).all():
            transitlog.info(
                f"{self.base_name} : Sort stop_times by trip and stop_sequence"
            )
            df = df.iloc[order]

        new_trip = (df[id] != df[id].shift(1)).fillna(False)
        df[name] = new_trip.astype("uint32[pyarrow]").cumsum()
        self.data = df
        return None

    def filter_trips(self, trip_ids: pd.Series) -> None:
        """Filter stop_times to keep only specified trip_ids"""
        df = self.data
        unique_trip_ids = trip_ids.unique()
        df = df.loc[df["trip_id"].isin(unique_trip_ids)]

        if len(df) == 0:
            raise ValueError(
                f"{self.base_name} /No stop_times found for specified trip_ids"
            )

        self.data = df

    def fill_missing_times(self) -> None:
        """Fill missing departure or arrival times - NOT IMPLEMENTED"""
        raise NotImplementedError("fill_missing_times method is not implemented")

    def drop_single_sequence(self, sequence_id: str = "seq_id") -> None:
        """Drop sequences with only one stop_sequence"""

        if sequence_id not in self.data.columns:
            raise ValueError(
                f"{self.base_name} : {sequence_id} column not found in stop_times"
            )

        df = self.data
        # verify that sequences have at least 2 stop_times
        sequence = df.groupby(sequence_id).size()

        sequence = sequence.loc[sequence == 1]
        errors = len(sequence)
        if errors == 0:
            return None
        transitlog.info(f"{self.base_name} : {errors} sequences with 1 stop removed")
        self.data = df.loc[~df[sequence_id].isin(sequence.index)]
        return None

    def drop_invalid_shapedist(self) -> None:
        """Replace shape_dist_traveled by na if non increasing values"""

        if "shape_dist_traveled" not in self.data:
            return None

        df = self.data

        same_seq = df["stop_sequence"] < df["stop_sequence"].shift(-1)

        errors = (
            (
                (df.shape_dist_traveled.notna())
                & (same_seq)
                & (df.shape_dist_traveled >= df.shape_dist_traveled.shift(-1))
            )
            .fillna(False)
            .astype(bool)
        )

        err = int(errors.sum())
        if err == 0:
            return None
        transitlog.info(
            f"{self.base_name} : {err} stop_times shape_dist are not increasing"
        )
        df.loc[errors, "shape_dist_traveled"] = pd.NA

        self.data = df
        return None

    def drop_duplicate_stops(self) -> None:
        """Drop duplicated consecutive stops in a sequence"""
        df = self.data

        ref_length = len(df)
        # the last row has no next row: comparisons give NA, which must not
        # drop it
        same_stop = (df["stop_id"] == df["stop_id"].shift(-1)).fillna(False)
        same_seq = (df["stop_sequence"] < df["stop_sequence"].shift(-1)).fillna(False)
        df = df.loc[~(same_stop & same_seq).astype(bool)].copy()
        if len(df) != ref_length:
            transitlog.info(
                f"{self.base_name} : {ref_length - len(df)} identical "
                "consecutive stop_id dropped"
            )

        self.data = df

    def validate_custom(self) -> None:
        # times are required for the first and last stop of a trip and for
        # timepoints; intermediate stops may leave both empty (interpolated)
        df = self.data
        no_time = df[["arrival_time", "departure_time"]].isna().all(axis=1)
        if no_time.any():
            sequence = df["stop_sequence"].groupby(df["trip_id"])
            first_or_last = (df["stop_sequence"] == sequence.transform("min")) | (
                df["stop_sequence"] == sequence.transform("max")
            )
            timepoint = df["timepoint"].fillna(False).astype(bool)
            if (no_time & (first_or_last | timepoint)).any():
                raise ValueError(
                    "arrival_time or departure_time is required for the first "
                    "and last stop of each trip and for timepoints in "
                    "stop_times.txt"
                )

        time_pattern = r"^(?:[0-9]+):[0-5][0-9]:[0-5][0-9]$"
        for field in ("arrival_time", "departure_time"):
            values = self.data[field].dropna().astype("string")
            if not values.str.fullmatch(time_pattern).all():
                raise ValueError(f"invalid {field} values in stop_times.txt")

        self._validate_time_order()

    @staticmethod
    def _seconds(times: pd.Series) -> pd.Series:
        """Seconds from H:MM:SS or HH:MM:SS strings (any number of hour
        digits), NA for missing times. Computed with pyarrow: splitting with
        pandas string methods is very slow on large stop_times files."""
        array = pa.array(times, from_pandas=True, type=pa.string())
        parts = pc.split_pattern(array, ":")
        seconds = None
        for position, factor in ((0, 3600), (1, 60), (2, 1)):
            value = pc.cast(pc.list_element(parts, position), pa.int64())
            value = pc.multiply(value, factor)
            seconds = value if seconds is None else pc.add(seconds, value)
        return pd.Series(seconds, index=times.index, dtype=pd.ArrowDtype(pa.int64()))

    def _validate_time_order(self) -> None:
        """Times must never decrease along a trip: each arrival at or after
        the previous departure, each departure at or after its arrival."""
        data = self.data
        # sort on integer trip codes (stable: equal stop_sequence keep the
        # file order), much faster than sorting trip_id strings
        trip_codes, trip_ids = pd.factorize(data["trip_id"])
        # signed: differences of unsigned values would wrap around
        sequence = data["stop_sequence"].to_numpy().astype(np.int64)
        # most files are already grouped by trip and sorted by stop_sequence
        # (trip codes are numbered by first appearance): skip the sort then
        next_trip = np.diff(trip_codes)
        if np.all((next_trip == 1) | ((next_trip == 0) & (np.diff(sequence) > 0))):
            order = np.arange(len(data))
        else:
            order = np.lexsort((sequence, trip_codes))

        def seconds(field: str) -> np.ndarray:
            values = self._seconds(data[field]).to_numpy(
                dtype="float64", na_value=np.nan
            )
            return values[order]

        # known times in trip order, arrival then departure of each stop
        times = np.column_stack(
            (seconds("arrival_time"), seconds("departure_time"))
        ).ravel()
        trips = np.repeat(trip_codes[order], 2)
        known = ~np.isnan(times)
        times, trips = times[known], trips[known]

        backwards = (trips[1:] == trips[:-1]) & (times[1:] < times[:-1])
        if backwards.any():
            trips = sorted(str(t) for t in trip_ids[np.unique(trips[1:][backwards])])
            examples = ", ".join(trips[:5])
            message = (
                f"times go backwards in {len(trips)} trips of stop_times.txt "
                f"(e.g. {examples})"
            )
            if self.time_order == "warn":
                transitlog.warning(f"{self.base_name} : {message}")
            else:
                raise ValueError(message)
