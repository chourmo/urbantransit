from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from geometryhelpers import first_point, last_point

from ..columns import LINES
from ..constants import LAST_STOP
from ..utils.ids import filter_ids
from ..utils.logging import transitlog
from ..utils.parquet import (
    add_metadata,
    dataset_provenance,
    read_metadata,
    read_provenance,
    write_parquet,
)
from ..utils.time import DayTime

# columns of lines describing the from stop of an arc
STOP_ATTRIBUTES = ("stop_name", "pickup_type", "drop_off_type", "timepoint")


def last_arc(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the last arc of each line."""
    seq = df["stop_sequence"]
    return seq == seq.groupby(df["line_gid"]).transform("max")


def to_stop_sequence(df: pd.DataFrame) -> pd.Series:
    """stop_sequence of the arrival stop of each arc: the next arc's from stop,
    LAST_STOP for the last arc of a line."""
    seq = df["stop_sequence"]
    res = (seq + 1).where(~last_arc(df), LAST_STOP)
    return res.astype(seq.dtype)


def upgrade_sequence(df: pd.DataFrame) -> pd.DataFrame:
    """Renumber arcs of files written by urbantransit 0.6.0 and earlier,
    where the last arc of a line had stop_sequence LAST_STOP instead of the
    sequence of its from stop."""
    seq = df["stop_sequence"]
    last = (seq == LAST_STOP).fillna(False).astype(bool)
    if not last.any():
        return df
    df = df.copy()
    previous = (
        seq.where(~last).astype("float64").groupby(df["line_gid"]).transform("max")
    )
    new = previous[last].fillna(-1) + 1
    df.loc[last, "stop_sequence"] = new.astype("int64").to_numpy()
    df["stop_sequence"] = df["stop_sequence"].astype(seq.dtype)
    return df


class Lines:
    """Class representing transit lines based on Arrow GTFS specification"""

    DATASET = "Lines"
    FILE = "lines.parquet"
    # provenance block of the files read (see provenancehelpers)
    provenance: dict | None = None
    GID = "line_gid"

    def __init__(self, data, year, week):
        self.data = data
        self.year = year
        self.week = week

    @classmethod
    def from_dataset(cls, path: str | Path, year: int, week: int) -> "Lines":
        """Create Lines from a dataset for year and week."""

        file_path = Path(path) / cls.DATASET

        try:
            dataset = ds.dataset(file_path, format="parquet", partitioning="hive")
            table = dataset.to_table(
                filter=((ds.field("year") == year) & (ds.field("week") == week))
            )
            table = gpd.GeoDataFrame.from_arrow(
                table,
                geometry="geometry",
                to_pandas_kwargs={"types_mapper": pd.ArrowDtype},
            )

            result = cls(upgrade_sequence(table), year, week)
            result.provenance = dataset_provenance(dataset, year, week)
            return result

        except Exception as e:
            raise RuntimeError(
                f"Failed to read Lines dataset '{file_path}': {e}"
            ) from e

    @classmethod
    def from_parquet(
        cls, path: str | Path, year: int | None = None, week: int | None = None
    ) -> "Lines":
        """Create Lines from a directory."""

        file_path = Path(path) / cls.FILE

        try:
            schema = pq.read_schema(file_path)
            year, week = read_metadata(schema, year, week)
            table = gpd.read_parquet(
                file_path,
                to_pandas_kwargs={"types_mapper": pd.ArrowDtype},
            )
            result = cls(upgrade_sequence(table), year, week)
            result.provenance = read_provenance(schema)
            return result

        except Exception as e:
            raise RuntimeError(
                f"Failed to read Lines parquet file '{file_path}': {e}"
            ) from e

    def to_parquet(self, path: str | Path, provenance: dict | None = None):
        """Save to a Parquet file, with the provenance (that of the file read
        if None) and the documentation of the columns."""

        path = Path(path)

        # save index if it has a name
        if self.data.index.name is not None:
            data = self.data.reset_index()
        else:
            data = self.data

        file_path = path / self.FILE
        data = add_metadata(data, self.year, self.week)
        write_parquet(
            data,
            file_path,
            False,
            provenance if provenance is not None else self.provenance,
            LINES,
        )

    def drop_on_demand(self) -> "Lines":
        data = self.data
        data = data.loc[~data.on_demand]
        return Lines(data, self.year, self.week)

    def filter_gids(self, gids) -> "Lines":
        """Return lines only with gids"""
        results = filter_ids(self.data, gids)
        return Lines(results, self.year, self.week)

    def filter_routes(self, gids) -> "Lines":
        """Return lines only with subset of route_gids"""
        results = self.data.loc[self.data["route_gid"].isin(gids)]
        return Lines(results, self.year, self.week)

    def line_stops(
        self, geometry: bool = False, stop_names: pd.Series | None = None
    ) -> gpd.GeoDataFrame:
        """Return all stop points in lines.

        Arcs are numbered by their from stop: the stop of arc k has
        stop_sequence k and its time is the arc departure. The last stop of a
        line has no arc starting from it: it is added with stop_sequence
        LAST_STOP, the arrival of the last arc as time, and no stop attributes
        (stop_name, pickup_type, drop_off_type, timepoint). Pass stop_names,
        a Series of stop names indexed by stop_gid, to fill its stop_name.
        """

        df = self.data.copy()

        points = df.drop(columns=["to_stop", "travel"])
        points = points.rename(columns={"from_stop": "stop_gid", "departure": "time"})

        if geometry:
            points["geometry"] = first_point(points["geometry"])
        else:
            del points["geometry"]

        last_pts = df.loc[last_arc(df)].drop(columns=["from_stop"])
        last_pts["time"] = last_pts["departure"].listarray.add(last_pts["travel"])
        last_pts = last_pts.rename(columns={"to_stop": "stop_gid"})
        last_pts = last_pts.drop(columns=["departure", "travel"])
        last_pts["stop_sequence"] = pd.Series(
            LAST_STOP, index=last_pts.index, dtype=df["stop_sequence"].dtype
        )

        # attributes of the from stop do not apply to the last stop
        for col in STOP_ATTRIBUTES:
            if col in last_pts.columns:
                last_pts[col] = pd.Series(
                    pd.NA, index=last_pts.index, dtype=last_pts[col].dtype
                )
        if stop_names is not None and "stop_name" in last_pts.columns:
            last_pts["stop_name"] = (
                last_pts["stop_gid"].map(stop_names).astype(last_pts["stop_name"].dtype)
            )

        if geometry:
            last_pts["geometry"] = last_point(last_pts["geometry"])
        else:
            del last_pts["geometry"]

        points = pd.concat([points, last_pts], ignore_index=True)

        if geometry:
            points = points.set_geometry("geometry", crs=self.data.crs)

        return points.sort_values(["line_gid", "stop_sequence"]).reset_index(drop=True)

    # ----------------------------------------------------------------------
    # filtering functions

    def filter_time_range(
        self, start: DayTime, end: DayTime, inclusive: str | None
    ) -> "Lines":
        """
        Return a new Lines object filtered between start and end times

        Arguments :
            start: int
                seconds from 00:00 on monday
            end : int
                seconds from 00:00 on monday
            inclusive : str
                include start, end, both or None
        """
        df = self.data.copy()
        if df.empty:
            return Lines(df, self.year, self.week)

        # filter either departures and arrivals in range
        mask = df["departure"].listarray.is_between(
            start.to_seconds(), end.to_seconds(), inclusive
        )
        arrival = df["departure"].listarray.add(df["travel"])
        arr_mask = arrival.listarray.is_between(
            start.to_seconds(), end.to_seconds(), inclusive
        )
        mask = mask.listarray.or_(arr_mask)

        indices = df["departure"].listarray.inner_indices(as_list=True)
        _pos = indices.listarray.filter(mask.values)

        df["_start"] = _pos.listarray.aggregate("min")
        df["_end"] = _pos.listarray.aggregate("max")

        # drop line_gid with all arcs out of time range
        full_length = len(df)
        in_range = df.loc[
            (df._start.notna()) | (df._end.notna()), "line_gid"
        ].drop_duplicates()

        df = df.loc[df.line_gid.isin(in_range.values)].copy()
        transitlog.info(
            f"{full_length - len(df)} / {full_length} rows fully out of range"
        )
        if df.empty:
            return Lines(self.data.iloc[0:0].copy(), self.year, self.week)

        # fill _start and _end with dummy value to find min and max with na
        dummy = df["_start"].max() + 1
        df = df.fillna({"_start": dummy, "_end": -1})

        # find maximum time range for each line_gid
        line_range = df.groupby("line_gid").agg(
            _start=("_start", "min"),
            _end=("_end", "max"),
        )
        df = df.loc[df.line_gid.isin(line_range.index)]
        df = pd.merge(
            df.drop(columns=["_start", "_end"]),
            line_range,
            left_on="line_gid",
            right_index=True,
            how="inner",
        )

        df["departure"] = df["departure"].listarray.slice(
            df["_start"], df["_end"], inclusive
        )
        df["travel"] = df["travel"].listarray.slice(df["_start"], df["_end"], inclusive)

        return Lines(df.drop(columns=["_start", "_end"]), self.year, self.week)
