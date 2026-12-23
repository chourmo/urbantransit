import json
from pathlib import Path

import listandstruct as ls
import numpy as np
import pandas as pd
import provenancehelpers as ph
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from geometryhelpers import first_point, last_point, pairs
from pyproj import CRS

from ..columns import TRANSFERS
from ..constants import WALK_SPEED
from ..utils.logging import transitlog
from .lines import to_stop_sequence

DISTANCE_TYPE = float | pd.Series | dict[str, float]

# Parquet schema metadata key holding the parameters used to build transfers
METADATA_KEY = b"urbantransit_transfers"
# version of the transfers format: 2 since sources are keyed by arrival stop,
# 3 since transfers have a walking time (to_walk)
FORMAT_VERSION = 3


def _flat_lists(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Values (int64) and offsets of a list Series: the values of row i are
    values[offsets[i]:offsets[i + 1]]. Null lists have no values."""
    arr = pa.array(series, from_pandas=True)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    lengths = pc.fill_null(pc.list_value_length(arr), 0)
    lengths = lengths.to_numpy(zero_copy_only=False).astype("int64")
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype("int64")
    values = arr.flatten().to_numpy(zero_copy_only=False).astype("int64")
    return values, offsets


def _add_to_lists(series: pd.Series, values: np.ndarray) -> pd.Series:
    """Add values[i] to every value of the list of row i (int64 lists)"""
    flat, offsets = _flat_lists(series)
    flat = flat + np.repeat(values, np.diff(offsets))
    listarray = pa.ListArray.from_arrays(
        pa.array(offsets, type=pa.int32()), pa.array(flat, type=pa.int64())
    )
    return pd.Series(listarray, dtype=pd.ArrowDtype(listarray.type), index=series.index)


def _row_keys(values: np.ndarray, offsets: np.ndarray, low: int, step: int):
    """Search keys of flat lists: each value shifted by its row times step,
    a step larger than any value - low, then sorted. Rows stay in their own
    range of keys, so offsets still apply, and each list is sorted."""
    rows = np.repeat(np.arange(len(offsets) - 1, dtype="int64"), np.diff(offsets))
    return np.sort(values - low + rows * step)


def _any_within(
    values: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    keys: np.ndarray,
    key_offsets: np.ndarray,
    key_rows: np.ndarray,
    shift: np.ndarray,
    low: int,
    step: int,
    max_wait: int,
    forward: bool,
    chunk_size: int,
) -> np.ndarray:
    """For each pair i, True if a value v of list rows[i] has a value w of the
    key list key_rows[i] with 0 <= w - (v + shift[i]) <= max_wait (forward)
    or 0 <= (v - shift[i]) - w <= max_wait (backward).

    All values are searched in the keys (see _row_keys) at once, by chunks of
    pairs holding about chunk_size values, to bound memory. Pairs are ordered
    by key row, so that the searches move forward in memory."""

    order = np.argsort(key_rows, kind="stable")
    rows, key_rows, shift = rows[order], key_rows[order], shift[order]
    sign = 1 if forward else -1
    lengths = offsets[rows + 1] - offsets[rows]
    found_any = np.zeros(len(rows), dtype=bool)

    bounds = np.searchsorted(
        np.cumsum(lengths), np.arange(chunk_size, lengths.sum(), chunk_size)
    )
    for start, end in zip(np.r_[0, bounds], np.r_[bounds, len(rows)], strict=True):
        n = lengths[start:end]
        pair = np.repeat(np.arange(start, end, dtype="int64"), n)
        within = np.arange(n.sum(), dtype="int64") - np.repeat(np.cumsum(n) - n, n)
        key_row = key_rows[pair]
        value = values[offsets[rows[pair]] + within] + sign * shift[pair]
        query = value - low + key_row * step

        if forward:  # first key at or after the value
            found = np.searchsorted(keys, query, side="left")
            valid = found < key_offsets[key_row + 1]
            wait = keys[np.minimum(found, len(keys) - 1)] - query
        else:  # last key at or before the value
            found = np.searchsorted(keys, query, side="right") - 1
            valid = found >= key_offsets[key_row]
            wait = query - keys[np.maximum(found, 0)]
        found_any[pair[valid & (wait <= max_wait)]] = True

    result = np.zeros(len(rows), dtype=bool)
    result[order] = found_any
    return result


def _lexicographic_key(df: pd.DataFrame, cols: list) -> tuple | None:
    """One int64 per row, in the lexicographic order of the values of cols:
    the sorted codes of each column combined, equal for equal values. Also
    returns the number of codes of each column. None if a column has
    missing values, or if the codes do not fit in an int64."""
    if df[cols].isna().any(axis=None):
        return None
    key = np.zeros(len(df), dtype="int64")
    sizes = []
    for c in cols:
        codes, uniques = pd.factorize(df[c], sort=True)
        size = max(len(uniques), 1)
        if np.prod(sizes + [size], dtype=float) >= 2**62:
            return None
        sizes.append(size)
        key = key * size + codes
    return key, sizes


class Transfers:
    """Class to store transfer dataframe and metadata used to create it"""

    FILE = "transfers.parquet"

    def __init__(
        self,
        data: pd.DataFrame,
        min_transfer: int,
        max_transfer: int,
        dists: DISTANCE_TYPE,
        crs: str,
        speed: float = WALK_SPEED,
        pruned: bool = False,
    ):
        """data has one row per source node (line_gid, stop_sequence), and the
        lists of its target nodes (to_line_gid, to_stop_sequence) and walking
        times in seconds (to_walk). A transfer takes max(walking time,
        min_transfer) seconds; the wait for the next departure is at most
        max_transfer for at least one trip of the source line."""
        self.data = data
        self.min_transfer = min_transfer
        self.max_transfer = max_transfer
        self.dists = dists
        self.crs = crs
        self.speed = speed
        # dominated transfers dropped (see TransitGraph.dominated_edges)
        self.pruned = pruned

    @classmethod
    def from_lines(
        cls,
        lines: pd.DataFrame,
        min_transfer: int,
        max_transfer: int,
        dists: DISTANCE_TYPE,
        crs: str,
        speed: float = WALK_SPEED,
    ) -> "Transfers":
        """init transfers from Lines and transfer parameters. speed is the
        walking speed in CRS units (metres) per second: a transfer takes
        max(distance / speed, min_transfer) seconds."""

        if not speed > 0:
            raise ValueError("speed must be positive")

        line_crs = lines.geometry.crs

        cols = [
            "line_gid",
            "route_type",
            "geometry",
            "stop_sequence",
            "departure",
            "travel",
            "direction_id",
            "route_gid",
        ]

        df = lines[cols].copy()
        df["_arrival"] = df["departure"].listarray.add(df["travel"])
        df["_min_arr"] = df["_arrival"].listarray.aggregate("min")
        df["_max_arr"] = df["_arrival"].listarray.aggregate("max")
        df["_min_dep"] = df["departure"].listarray.aggregate("min")
        df["_max_dep"] = df["departure"].listarray.aggregate("max")

        # add distance column
        df["max_dist"] = cls.map_distance(df, dists)

        # timetable lists stay out of the pairs: copying them for each pair is
        # the slowest part. Pairs keep the row of their source and target arcs
        # instead, to look up the lists in _drop_by_time.
        arrivals, departures = df["_arrival"], df["departure"]
        df = df.drop(columns=["_arrival", "departure", "travel"])
        df["_row"] = np.arange(len(df), dtype="int64")

        # transfer sources are the arrival stops of arcs, numbered as graph
        # nodes: the next arc's from stop, LAST_STOP for the last stop
        sources = df.drop(columns=["_min_dep", "_max_dep"])
        sources["stop_sequence"] = to_stop_sequence(df)
        sources["geometry"] = last_point(sources.geometry)
        sources = sources.set_geometry("geometry", crs=line_crs).to_crs(crs)

        # transfer targets are the from stops of arcs (no departure from the
        # last stop of a line)
        targets = df.drop(columns=["_min_arr", "_max_arr"])
        targets["geometry"] = first_point(targets.geometry)
        targets = targets.set_geometry("geometry", crs=line_crs).to_crs(crs)
        targets = targets.rename(columns={"max_dist": "to_max_dist"})

        df = pairs(
            sources,
            "max_dist",
            targets,
            "to_max_dist",
            filter_distance="highest",
            drop_same="line_gid",
        )
        # only the columns used below: the filters copy every column they keep
        df = df[
            [
                "line_gid",
                "stop_sequence",
                "_min_arr",
                "_max_arr",
                "_row",
                "to_line_gid",
                "to_stop_sequence",
                "to__min_dep",
                "to__max_dep",
                "to__row",
                "distance",
            ]
        ]
        transitlog.info(f"{len(df)} base transfers")
        _l = max(len(df), 1)  # avoid dividing by zero in the logs below

        # walking time, and time to transfer: at least min_transfer
        df["to_walk"] = np.ceil(df["distance"].to_numpy(float) / speed).astype("int32")
        df["_transfer"] = np.maximum(df["to_walk"].to_numpy("int64"), min_transfer)
        cols = [
            "line_gid",
            "stop_sequence",
            "to_line_gid",
            "to_stop_sequence",
            "to_walk",
        ]

        def _empty():
            transitlog.warning("No transfer found")
            return cls(
                df[cols].iloc[0:0], min_transfer, max_transfer, dists, crs, speed
            )

        # drop not intersecting time ranges
        df = cls._drop_time_range(df, max_transfer)
        transitlog.info(f"{(_l - len(df)) / _l:.1%} as incompatible time ranges")

        # filter transfers
        df = cls._drop_duplicated_lines(df)
        transitlog.info(f"{(_l - len(df)) / _l:.1%} as duplicated to same lines")
        if df.empty:
            return _empty()

        df = cls._drop_by_time(df, arrivals, departures, max_transfer)
        transitlog.info(f"{(_l - len(df)) / _l:.1%} as out of time range")
        if df.empty:
            return _empty()

        # compact transfers by line_gid / stop_sequence source and target
        grpcols = ["line_gid", "stop_sequence"]
        to_line = ls.list_array(df["to_line_gid"], df[grpcols], ignore_index=True)
        to_seq = ls.list_array(
            df["to_stop_sequence"], offsets=to_line, ignore_index=True
        )
        to_walk = ls.list_array(df["to_walk"], offsets=to_line, ignore_index=True)
        df = df[cols].drop_duplicates(subset=grpcols, ignore_index=True)
        df["to_line_gid"] = to_line
        df["to_stop_sequence"] = to_seq
        df["to_walk"] = to_walk

        return cls(
            df.reset_index(drop=True), min_transfer, max_transfer, dists, crs, speed
        )

    @staticmethod
    def _drop_duplicated_lines(pairs: pd.DataFrame) -> pd.DataFrame:
        """Drop duplicates from_line_gid / to_line_gid, keep closest by distance"""

        cols = ["line_gid", "stop_sequence", "to_line_gid"]
        sort_cols = cols + ["distance", "to_stop_sequence"]
        # equal distances (a stop served twice by the target line): keep the
        # earliest target stop, independently of row order
        ranked = _lexicographic_key(pairs, sort_cols)
        if ranked is None:
            df = pairs.sort_values(sort_cols, ascending=True, kind="stable")
            return df.drop_duplicates(subset=cols, keep="first")
        # as sort_values then drop_duplicates, faster: one stable sort of
        # integers
        key, sizes = ranked
        order = np.argsort(key, kind="stable")
        group = key[order] // int(np.prod(sizes[len(cols) :]))
        first = np.ones(len(order), dtype=bool)
        first[1:] = group[1:] != group[:-1]
        return pairs.iloc[order[first]]

    @staticmethod
    def _drop_by_time(
        pairs: pd.DataFrame,
        arrivals: pd.Series,
        departures: pd.Series,
        max_transfer: int,
        chunk_size: int = 4_000_000,
    ) -> pd.DataFrame:
        """Drop transfer pairs if no departure of the target follows an arrival
        of the source plus the transfer time (_transfer) by at most
        max_transfer.

        Pairs give their source and target arcs as rows (_row, to__row) of
        arrivals and departures. For each pair, the values of the shorter of
        its two lists are searched in the other one (see _any_within)."""

        arr_vals, arr_off = _flat_lists(arrivals)
        dep_vals, dep_off = _flat_lists(departures)
        if len(pairs) == 0 or len(arr_vals) == 0 or len(dep_vals) == 0:
            return pairs.iloc[0:0]

        # shifted values stay inside the range of keys of their row
        shift = pairs["_transfer"].to_numpy(dtype="int64")
        low = min(arr_vals.min(), dep_vals.min()) - shift.max()
        step = max(arr_vals.max(), dep_vals.max()) + shift.max() - low + 1
        arr_keys = _row_keys(arr_vals, arr_off, low, step)
        dep_keys = _row_keys(dep_vals, dep_off, low, step)

        src = pairs["_row"].to_numpy(dtype="int64")
        dst = pairs["to__row"].to_numpy(dtype="int64")
        forward = (arr_off[src + 1] - arr_off[src]) <= (dep_off[dst + 1] - dep_off[dst])

        keep = np.zeros(len(pairs), dtype=bool)
        # fewer arrivals: first departure at or after each arrival
        keep[forward] = _any_within(
            arr_vals, arr_off, src[forward], dep_keys, dep_off, dst[forward],
            shift[forward], low, step, max_transfer, True, chunk_size,
        )  # fmt: skip
        # fewer departures: last arrival at or before each departure
        keep[~forward] = _any_within(
            dep_vals, dep_off, dst[~forward], arr_keys, arr_off, src[~forward],
            shift[~forward], low, step, max_transfer, False, chunk_size,
        )  # fmt: skip
        return pairs.loc[keep]

    @staticmethod
    def _drop_time_range(pairs: pd.DataFrame, max_transfer: int) -> pd.DataFrame:
        """Drop pairs whose time ranges can not match: every arrival plus the
        transfer time is after the last departure, or every departure is
        more than max_transfer after the last arrival plus the transfer
        time."""
        transfer = pairs["_transfer"]
        mask = (pairs._min_arr + transfer > pairs.to__max_dep) | (
            pairs._max_arr + transfer + max_transfer < pairs.to__min_dep
        )
        df = pairs.loc[~(mask)].copy()
        df = df.drop(
            columns=[
                "_min_arr",
                "_max_arr",
                "to__min_dep",
                "to__max_dep",
            ]
        )

        return df

    @staticmethod
    def map_distance(df: pd.DataFrame, distance: DISTANCE_TYPE) -> pd.Series:
        """Return a distance column from distance argument, use maximum distance
        for missing route_types

        Arguments :
            distance:
                dictionary of distances by route_type or integer distance, in
                projected crs units

            Returns:
                a Series of distances"""

        if isinstance(distance, dict):
            if "route_type" not in df.columns:
                raise TypeError(
                    "If distance is a dict, route_type column must be present in lines"
                )
            dist = df["route_type"].map(distance)

            # replace missing route_types by maximum distance value
            dist.loc[dist.isna()] = max(distance.values())
            return dist
        elif isinstance(distance, (int, float)):
            return pd.Series(float(distance), index=df.index)
        else:
            raise TypeError("distance must be either a dict or a numeric value")

    @classmethod
    def from_parquet(cls, path: str | Path) -> "Transfers":
        """Read transfers and the parameters used to build them from path."""
        filepath = Path(path) / cls.FILE
        try:
            table = pq.read_table(filepath)
            value = (table.schema.metadata or {}).get(METADATA_KEY)
            if value is None:
                raise ValueError("missing transfer parameters in Parquet metadata")
            params = json.loads(value)
            if params.get("format") != FORMAT_VERSION:
                raise ValueError(
                    "transfers written by an older urbantransit version, "
                    "rebuild them with add_transfers"
                )
        except Exception as e:
            raise RuntimeError(f"Failed to read parquet file '{filepath}': {e}") from e

        dists = params["dists"]
        if isinstance(dists, list):  # route_type -> distance pairs
            dists = {route_type: dist for route_type, dist in dists}

        df = table.to_pandas(types_mapper=pd.ArrowDtype)
        return cls(
            df,
            params["min_transfer"],
            params["max_transfer"],
            dists,
            params["crs"],
            params["speed"],
            params.get("pruned", False),
        )

    def to_parquet(self, path: str | Path, provenance: dict | None = None):
        """Save transfers to path, with their parameters in the Parquet metadata,
        the provenance if given and the documentation of the columns."""

        if isinstance(self.dists, dict):
            # JSON object keys are strings: store pairs to keep route_type ints
            dists = [[key, float(value)] for key, value in self.dists.items()]
        elif isinstance(self.dists, (int, float)):
            dists = float(self.dists)
        else:
            raise TypeError("only numeric or dict distances can be saved")

        params = {
            "format": FORMAT_VERSION,
            "min_transfer": int(self.min_transfer),
            "max_transfer": int(self.max_transfer),
            "dists": dists,
            "crs": CRS.from_user_input(self.crs).to_wkt(),
            "speed": float(self.speed),
            "pruned": bool(self.pruned),
        }

        table = pa.Table.from_pandas(self.data, preserve_index=False)
        metadata = dict(table.schema.metadata or {})
        metadata[METADATA_KEY] = json.dumps(params).encode()
        table = table.replace_schema_metadata(metadata)
        if provenance is not None:
            table = ph.attach(table, provenance)
        table = ph.attach_columns(table, TRANSFERS)
        pq.write_table(table, Path(path) / self.FILE)

    def without(self, drop: np.ndarray) -> "Transfers":
        """Transfers without some targets: drop is a boolean array in the
        order of the values of the target lists (to_line_gid,
        to_stop_sequence, to_walk), row after row. Rows without any target
        left are dropped."""
        cols = ["to_line_gid", "to_stop_sequence", "to_walk"]
        lists = {}
        for c in cols:
            arr = pa.array(self.data[c], from_pandas=True)
            if isinstance(arr, pa.ChunkedArray):
                arr = arr.combine_chunks()
            lists[c] = arr
        lengths = pc.fill_null(pc.list_value_length(lists[cols[0]]), 0)
        lengths = lengths.to_numpy(zero_copy_only=False).astype("int64")
        drop = np.asarray(drop, dtype=bool)
        if len(drop) != lengths.sum():
            raise ValueError("drop must have one value per transfer target")

        row = np.repeat(np.arange(len(lengths)), lengths)
        kept = np.bincount(row[~drop], minlength=len(lengths))
        rows = kept > 0
        offsets = pa.array(np.r_[0, np.cumsum(kept[rows])], type=pa.int32())
        data = self.data.loc[rows].reset_index(drop=True)
        for c, arr in lists.items():
            values = arr.flatten().filter(pa.array(~drop))
            new = pa.ListArray.from_arrays(offsets, values, type=arr.type)
            data[c] = pd.Series(new, dtype=pd.ArrowDtype(new.type))
        return Transfers(
            data,
            self.min_transfer,
            self.max_transfer,
            self.dists,
            self.crs,
            self.speed,
            self.pruned,
        )

    # --------------------------------------------------------------------------------

    def expand_transfers(self, lines: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame of all transfer pairs with timetable information"""

        if self.data is None:
            raise ValueError("No transfers available, run add_transfers first")

        transf = self.data.explode(["to_line_gid", "to_stop_sequence", "to_walk"])

        # add timetable to upstream and downstream transfers; inner joins and
        # the length filters drop transfers from or to lines without timetable
        # in the filtered time range. This must happen before any listarray
        # operation, which misaligns rows when some lists are missing.
        timetable = lines[["line_gid", "stop_sequence", "departure", "travel"]].copy()
        # sources are keyed by their arrival stop: the next arc's from stop
        timetable["_to_sequence"] = to_stop_sequence(lines).to_numpy()
        timetable = timetable.loc[(timetable["departure"].list.len() > 0).fillna(False)]
        timetable = timetable.reset_index(drop=True)

        arrivals = timetable[["line_gid", "_to_sequence"]].rename(
            columns={"_to_sequence": "stop_sequence"}
        )
        arrivals["arrival"] = timetable["departure"].listarray.add(timetable["travel"])

        transf = pd.merge(
            transf,
            arrivals[["line_gid", "stop_sequence", "arrival"]],
            left_on=["line_gid", "stop_sequence"],
            right_on=["line_gid", "stop_sequence"],
            how="inner",
        ).reset_index(drop=True)

        transf = pd.merge(
            transf,
            timetable[["line_gid", "stop_sequence", "departure"]],
            left_on=["to_line_gid", "to_stop_sequence"],
            right_on=["line_gid", "stop_sequence"],
            how="inner",
            suffixes=("", "_to"),
        )

        transf = transf.rename(columns={"departure": "to_departure"})
        transf = transf.drop(columns=["line_gid_to", "stop_sequence_to"])
        transf = transf.reset_index(drop=True)

        # a transfer is possible if the target line still departs after the
        # first arrival plus the transfer time
        transfer = np.maximum(
            transf["to_walk"].to_numpy(dtype="int64"), self.min_transfer
        )
        transf["_threshold"] = _add_to_lists(transf["arrival"], transfer)
        mask = transf["_threshold"].listarray.aggregate("min") <= transf[
            "to_departure"
        ].listarray.aggregate("max")
        transf = transf.loc[mask.fillna(False).astype(bool)].copy()

        transf = transf.reset_index(drop=True)
        arrival, to_timepoint, keep = self._next_departure_positions(
            transf["arrival"], transf["_threshold"], transf["to_departure"]
        )
        del transf["_threshold"]
        transf["arrival"] = arrival
        transf["to_timepoint"] = to_timepoint

        return transf.loc[keep].reset_index(drop=True)

    @staticmethod
    def _next_departure_positions(
        arrival: pd.Series, threshold: pd.Series, departure: pd.Series
    ) -> tuple[pd.Series, pd.Series, np.ndarray]:
        """Position in each departure list of the first departure at or after
        each threshold (arrival + min_transfer).

        Lists must be sorted and without nulls. Thresholds after the last
        departure have no position: as lists are sorted, they are always at
        the end of a list and are removed, together with their arrival, so
        that the k-th value still belongs to the k-th trip of the source line.

        Returns the arrival and position ListArray Series, and a boolean mask
        of the rows that keep at least one possible transfer.
        """

        def _single(series):
            arr = pa.array(series, from_pandas=True)
            return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr

        thr, dep, arr = _single(threshold), _single(departure), _single(arrival)
        n = len(thr)
        thr_len = pc.list_value_length(thr).to_numpy(zero_copy_only=False)
        dep_len = pc.list_value_length(dep).to_numpy(zero_copy_only=False)
        thr_vals = thr.flatten().to_numpy(zero_copy_only=False).astype("int64")
        dep_vals = dep.flatten().to_numpy(zero_copy_only=False).astype("int64")
        arr_vals = arr.flatten().to_numpy(zero_copy_only=False)

        # one global search: shift each row by row * step so that the
        # concatenated departure lists are sorted as a whole
        step = int(max(thr_vals.max(initial=0), dep_vals.max(initial=0))) + 1
        thr_rows = np.repeat(np.arange(n, dtype="int64"), thr_len)
        dep_rows = np.repeat(np.arange(n, dtype="int64"), dep_len)
        found = np.searchsorted(
            dep_vals + dep_rows * step, thr_vals + thr_rows * step, side="left"
        )
        dep_start = np.concatenate([[0], np.cumsum(dep_len)[:-1]]).astype("int64")
        positions = found - dep_start[thr_rows]
        valid = positions < dep_len[thr_rows]

        counts = np.bincount(thr_rows[valid], minlength=n)
        offsets = pa.array(np.concatenate([[0], np.cumsum(counts)]), type=pa.int32())

        def _lists(values, type_):
            listarray = pa.ListArray.from_arrays(offsets, pa.array(values, type=type_))
            return pd.Series(listarray, dtype=pd.ArrowDtype(listarray.type))

        new_arrival = _lists(arr_vals[valid], arr.type.value_type)
        new_positions = _lists(positions[valid], pa.uint32())
        return new_arrival, new_positions, counts > 0
