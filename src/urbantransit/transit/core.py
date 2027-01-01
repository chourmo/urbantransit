import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely
from pyproj import CRS

from ..constants import WALK_SPEED
from ..utils.crs import check_crs_bounds, working_crs
from ..utils.parquet import add_step
from ..utils.time import WEEKDAYS, DayTime, seconds_to_text
from .agencies import Agencies
from .lines import Lines
from .stops import Stops
from .transfers import DISTANCE_TYPE, Transfers

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..graph import TransitGraph


class Transit:
    """High-level transit dataset built from parquet-backed GTFS tables.

    A Transit object groups the core transit structures needed for spatial and
    temporal analysis: agencies, stops, lines, and optionally transfers.

    Geometries are kept in the CRS of the data (EPSG:4326 for converted
    feeds); distances (transfers, graph searches, clusters, lengths) are
    computed in the projected ``crs`` attribute.

    Parameters
    ----------
    lines : Lines
        Parsed line data and metadata.
    stops : Stops
        Stop data and metadata.
    agencies : Agencies
        Agency and route metadata.
    transfers : Transfers | None, default=None
        Optional transfer metadata derived from networks or from parquet files.
    crs : str | int | pyproj.CRS | None, default=None
        Projected CRS of calculations, in metres (as EPSG:2154). None: the CRS
        of the transfers, else the CRS of the data if projected, else a UTM
        CRS estimated from the stops, with a warning. A warning is also
        raised if some stops are outside the area of use of the CRS.

    Notes
    -----
    This object is the main entry point for filtering, exporting, and building
    graph-based network structures once a GTFS feed has been converted to parquet.
    """

    def __init__(
        self,
        lines: Lines,
        stops: Stops,
        agencies: Agencies,
        transfers: Transfers | None = None,
        crs=None,
        provenance: dict | None = None,
    ):
        self.lines = lines
        # provenance of the files written (see provenancehelpers): that of the
        # lines read if None, with a step for each change of the network
        self.provenance = provenance if provenance is not None else lines.provenance
        self.stops = stops
        self.agencies = agencies
        self.transfers = transfers

        self.year = self.lines.year
        self.week = self.lines.week

        # data CRS: lines and stops must match
        line_crs = self.lines.data.crs
        stop_crs = self.stops.data.crs
        if line_crs != stop_crs:
            raise ValueError(
                f"CRS mismatch: lines CRS is '{line_crs}' but stops CRS is '{stop_crs}'"
            )

        # CRS of calculations: transfers were computed in theirs
        if transfers is not None:
            transfer_crs = CRS.from_user_input(self.transfers.crs)
            if crs is None:
                crs = transfer_crs
            elif CRS.from_user_input(crs) != transfer_crs:
                raise ValueError(
                    f"CRS mismatch: crs is '{crs}' but transfers CRS is "
                    f"'{self.transfers.crs}'"
                )
        stops = self.stops.data.geometry
        self.crs = working_crs(crs, line_crs, stops)
        check_crs_bounds(stops, self.crs, stacklevel=3)

        self._sync_agencies_to_lines()
        self._sync_stops_to_lines()

    @classmethod
    def from_dataset(
        cls,
        path: str | Path,
        year: int | None = None,
        week: int | None = None,
        crs=None,
    ) -> "Transit":
        """Load a Transit; ``crs`` is the projected CRS of calculations (see
        Transit)."""
        lines = Lines.from_dataset(path, year=year, week=week)
        stops = Stops.from_dataset(path, year=year, week=week)
        agencies = Agencies.from_dataset(path, year=year, week=week)
        return cls(lines, stops, agencies, crs=crs)

    @classmethod
    def from_directory(
        cls,
        path: str | Path,
        year: int | None = None,
        week: int | None = None,
        crs=None,
    ) -> "Transit":
        """Load a Transit; ``crs`` is the projected CRS of calculations (see
        Transit)."""
        lines = Lines.from_parquet(path, year=year, week=week)
        stops = Stops.from_parquet(path, year=year, week=week)
        agencies = Agencies.from_parquet(path, year=year, week=week)

        if "transfers.parquet" in [f.name for f in Path(path).glob("*.parquet")]:
            transfers = Transfers.from_parquet(path)
        else:
            transfers = None
        return cls(lines, stops, agencies, transfers, crs=crs)

    def to_parquet(self, save_path: str | Path):
        """Save to Parquet, with the provenance of the network"""
        self.lines.to_parquet(save_path, self.provenance)
        self.stops.to_parquet(save_path, self.provenance)
        self.agencies.to_parquet(save_path, self.provenance)
        if self.transfers is not None:
            self.transfers.to_parquet(save_path, self.provenance)

    # ----------------------------------------------------------------------
    # synchronize ids between dataframe functions

    def _sync_agencies_to_lines(self):
        """Synchronize agencies and routes to the ones in lines dataframe"""
        # synchronize agencies to only the ones in lines
        ids = self.lines.data["agency_gid"]
        self.agencies = self.agencies.filter_gids(ids)

        # synchronize routes in agencies to only the ones in lines
        ids = self.lines.data["route_gid"]
        self.agencies = self.agencies.filter_routes(ids)

    def _sync_lines_to_agencies(self):
        """Synchronize lines to route_gid"""

        route_gids = self.agencies.routes().index.drop_duplicates()
        self.lines = self.lines.filter_routes(route_gids)

    def _sync_stops_to_lines(self):
        """Synchronize stops to the ones in lines dataframe"""
        ids = self.lines.line_stops()["stop_gid"].drop_duplicates()
        self.stops = self.stops.filter_gids(ids.values)

    # ----------------------------------------------------------------------
    # filtering functions

    def filter_time(self, start: DayTime, end: DayTime, inclusive="both"):
        """Restrict the network to trips active within a time window.

        Parameters
        ----------
        start : DayTime
            Inclusive lower bound for the time range.
        end : DayTime
            Inclusive upper bound for the time range.
        inclusive : str, default="both"
            Time-range inclusion mode passed to the underlying line filter.

        Notes
        -----
        Applying this filter invalidates previously computed transfer data and
        re-syncs the agency and stop tables to the reduced line set.
        """

        self.lines = self.lines.filter_time_range(start, end, inclusive)
        self.provenance = add_step(
            self.provenance,
            "filter_time",
            {"start": _json(start), "end": _json(end), "inclusive": inclusive},
        )

        # invalidate transfers
        self.transfers = None
        self._sync_agencies_to_lines()
        self._sync_stops_to_lines()

    def filter_box(self, bounding_box: tuple[float, float, float, float]):
        """Keep only routes whose bounding boxes intersect a geographic window.

        Parameters
        ----------
        bounding_box : tuple[float, float, float, float]
            Bounding box in the form ``(xmin, xmax, ymin, ymax)``, in degrees
            (EPSG:4326), as the bounding boxes of the routes.

        Notes
        -----
        The route-level agency bounding boxes are used to select relevant routes,
        after which the lines and stops are synchronized against the remaining
        route set.
        """

        _bbox = self.agencies.routes()["bbox"]
        xmin, xmax, ymin, ymax = bounding_box

        # rectangles intersect when they overlap on both axes, which also
        # keeps routes whose bounding box contains the whole window
        x_mask = (_bbox.struct.field("xmin") <= xmax) & (
            _bbox.struct.field("xmax") >= xmin
        )
        y_mask = (_bbox.struct.field("ymin") <= ymax) & (
            _bbox.struct.field("ymax") >= ymin
        )

        route_gids = _bbox.loc[x_mask & y_mask].index.copy()

        # filter routes
        self.agencies = self.agencies.filter_routes(route_gids)
        self.provenance = add_step(
            self.provenance, "filter_box", {"bounding_box": list(bounding_box)}
        )

        # synchronise lines and stops
        self._sync_lines_to_agencies()
        self._sync_stops_to_lines()

    # ----------------------------------------------------------------------
    # transfers functions
    def add_transfers(
        self,
        min_transfer: int,
        max_transfer: int,
        dist: DISTANCE_TYPE,
        speed: float = WALK_SPEED,
        prune: bool = True,
    ):
        """Build transfer metadata for the current network.

        Parameters
        ----------
        min_transfer : int
            Minimum transfer time in seconds. A transfer takes the walking
            time between the two stops, or min_transfer if it is longer.
        max_transfer : int
            Maximum waiting time in seconds, after the transfer time, for at
            least one trip: pairs of lines that never connect within it are
            not kept.
        dist : DISTANCE_TYPE
            Transfer distance threshold, expressed either as a number or as a
            route-type mapping.
        speed : float, default=1.1
            Walking speed in metres (CRS units) per second, about 4 km/h.
        prune : bool, default=True
            Drop the transfers that no search needs: for every trip, a
            transfer from a later stop of the same line boards an earlier or
            equal trip at an earlier or equal stop of the same target line
            (see TransitGraph.dominated_edges). Search results are the same.

        Notes
        -----
        This creates or updates the transfer layer used for route connectivity
        and graph traversal computations.
        """
        transfers = Transfers.from_lines(
            self.lines.data, min_transfer, max_transfer, dist, self.crs, speed
        )
        if prune and not transfers.data.empty:
            from ..graph import TransitGraph

            graph = TransitGraph(self.lines, transfers, self.crs, prune_transfers=False)
            graph.prepare()
            n_targets = int(transfers.data["to_line_gid"].list.len().fillna(0).sum())
            drop = np.zeros(n_targets, dtype=bool)
            drop[graph._edge_flat[graph.dominated_edges()]] = True
            transfers = transfers.without(drop)
            logger.info(f"{drop.sum()} dominated transfers dropped")
        transfers.pruned = prune
        self.transfers = transfers
        self.provenance = add_step(
            self.provenance,
            "add_transfers",
            {
                "min_transfer": min_transfer,
                "max_transfer": max_transfer,
                "dist": _json(dist),
                "speed": speed,
                "prune": prune,
            },
        )

    # ----------------------------------------------------------------------
    # Graph creation

    def graph(self, prune_transfers: bool = True) -> "TransitGraph":
        """Return a graph view of the transport network.

        Parameters
        ----------
        prune_transfers : bool, default=True
            Drop the transfers that no search needs when the graph is
            prepared (see TransitGraph.dominated_edges), unless they were
            dropped by add_transfers.

        Returns
        -------
        TransitGraph
            Graph object built from the current line and transfer data.
        """
        from ..graph import TransitGraph

        stop_names = None
        if self.stops is not None and "stop_name" in self.stops.data.columns:
            stop_names = self.stops.data["stop_name"]
        return TransitGraph(
            self.lines, self.transfers, self.crs, stop_names, prune_transfers
        )

    # ----------------------------------------------------------------------
    # Statistics
    def stop_statistics(self, cutoff_hour: int | None = None) -> pd.DataFrame:
        """Return the passages of each route and direction at each stop, per day.

        A day is a service day: it starts at ``cutoff_hour`` and lasts 24 hours,
        so with ``cutoff_hour=4`` a passage at 01:00 on Tuesday belongs to
        Monday. ``None`` or 0 gives calendar days. Times are wrapped on the
        week: a passage after midnight on Sunday belongs to Monday, and with a
        cutoff a passage on Monday before it belongs to Sunday.

        Passages at the last stop of a line (arrivals) are counted.

        Returns a GeoDataFrame indexed by stop_gid, one row per stop, route,
        direction and day, with columns route_gid, direction_id, day, min and
        max (first and last passage, "HH:MM" text), nb (number of passages),
        amplitude (minutes from first to last passage), name, agency_name,
        route_type, geometry and stop_name.
        """

        cutoff = _cutoff_seconds(cutoff_hour)

        df = self.lines.line_stops()[["stop_gid", "route_gid", "direction_id", "time"]]
        df = df.explode("time", ignore_index=True)
        df["day"], df["time"] = _service_day(df["time"].to_numpy("int64"), cutoff)

        grp = ["stop_gid", "route_gid", "direction_id", "day"]
        stats = df.groupby(grp, sort=True, dropna=False)["time"].agg(
            ["min", "max", "size"]
        )
        stats = stats.rename(columns={"size": "nb"})
        stats["nb"] = stats["nb"].astype("int32[pyarrow]")

        amplitude = ((stats["max"] - stats["min"]) / 60).round()
        stats["amplitude"] = amplitude.astype("int32[pyarrow]")

        stats["min"] = seconds_to_text(
            stats["min"] + cutoff, year=self.year, week=self.week
        )
        stats["max"] = seconds_to_text(
            stats["max"] + cutoff, year=self.year, week=self.week
        )
        stats = stats[["min", "max", "nb", "amplitude"]]

        # add route data
        routes = self.agencies.routes(agency_data=True)[
            ["name", "agency_name", "route_type"]
        ]
        stats = pd.merge(stats.reset_index(), routes, on="route_gid", how="left")

        # add stop geometry and name
        stats = stats.set_index("stop_gid", drop=True)
        stops = self.stops.data[["geometry", "stop_name"]]
        stats = pd.merge(stats, stops, left_index=True, right_index=True, how="left")

        stats = stats.set_geometry("geometry", crs=self.stops.data.crs)
        return stats

    def route_statistics(
        self,
        cutoff_hour: int | None = None,
        merge_directions: bool = False,
        pairs: pd.DataFrame | None = None,
    ) -> gpd.GeoDataFrame:
        """Return the trips of each line pattern (line_gid), per day.

        A trip belongs to the service day of its departure from the first
        stop; days are defined by ``cutoff_hour`` as in stop_statistics.

        Returns a GeoDataFrame indexed by line_gid, one row per line pattern
        and day with at least one trip, with columns:

        - route_gid, direction_id, day
        - min and max: first and last departure from the first stop, "HH:MM"
        - nb: number of trips; amplitude: minutes from min to max
        - headway_mean, headway_median, headway_max: minutes between
          consecutive departures of the day, NA with a single trip
        - duration_mean, duration_min, duration_max: minutes from the
          departure at the first stop to the arrival at the last stop
        - nb_stops: number of stops of the pattern
        - length: length of the pattern in metres, in the crs of the Transit
        - name, agency_name, route_type, geometry: the pattern as a line
        - reverse_line_gid: the line_gid of the reverse pattern of the pair
          (in either direction), NA for a pattern without a pair. Only with
          pairs: ``pairs`` if given, else the reverse_line_gid column of
          lines stored by add_reverse_lines; without either, the column is
          left out (reverse_lines is not called).

        With ``merge_directions``, the two patterns of each pair of reverse
        patterns (``pairs``; by default the reverse_line_gid column of lines
        stored by add_reverse_lines, else ``reverse_lines()``) give one row per
        day, indexed by the line_gid of direction 0, with reverse_line_gid
        the line_gid of direction 1 and direction_id NA. min and max are the
        first and last departures of both, nb and amplitude cover both,
        headways are the mean of the two directions (the frequency in one
        direction), duration_mean is weighted by trips, nb_stops is the
        highest and length the mean of the two patterns, and geometry is the
        pattern of direction 0. Patterns without a pair keep their own rows,
        with a NA reverse_line_gid.
        """

        cutoff = _cutoff_seconds(cutoff_hour)

        arcs = self.lines.data.sort_values(["line_gid", "stop_sequence"])
        first = arcs.drop_duplicates("line_gid", keep="first")
        last = arcs.drop_duplicates("line_gid", keep="last")

        # one row per trip: the k-th value of every arc is the same run
        start = first[["line_gid", "departure"]].explode("departure")
        departure = last["departure"].explode().to_numpy("int64")
        travel = last["travel"].explode().to_numpy("int64")
        trips = pd.DataFrame({"line_gid": start["line_gid"].to_numpy()})
        start = start["departure"].to_numpy("int64")
        trips["day"], trips["time"] = _service_day(start, cutoff)
        trips["duration"] = (departure + travel - start) / 60

        trips = trips.sort_values(["line_gid", "day", "time"], kind="stable")
        grouped = trips.groupby(["line_gid", "day"], sort=True)
        trips["headway"] = grouped["time"].diff() / 60
        stats = grouped.agg(
            min=("time", "min"),
            max=("time", "max"),
            nb=("time", "size"),
            headway_mean=("headway", "mean"),
            headway_median=("headway", "median"),
            headway_max=("headway", "max"),
            duration_mean=("duration", "mean"),
            duration_min=("duration", "min"),
            duration_max=("duration", "max"),
        )

        # pattern: stops, length and geometry
        codes, uniques = pd.factorize(arcs["line_gid"])
        pattern = pd.DataFrame(index=pd.Index(uniques, name="line_gid"))
        pattern["nb_stops"] = arcs.groupby("line_gid").size().reindex(uniques) + 1
        metric = arcs.geometry.to_crs(self.crs)
        pattern["length"] = metric.length.groupby(arcs["line_gid"]).sum()
        pattern["geometry"] = shapely.line_merge(
            shapely.multilinestrings(arcs.geometry.to_numpy(), indices=codes)
        )
        attributes = first.set_index("line_gid")[
            ["route_gid", "direction_id", "name", "agency_name", "route_type"]
        ]
        stats = stats.reset_index("day").join(pattern, how="left")

        if merge_directions:
            if pairs is None:
                pairs = self._stored_reverse_lines()
            if pairs is None:
                pairs = self.reverse_lines()
            stats = _merge_directions(stats, pairs)
        else:
            if pairs is None:
                pairs = self._stored_reverse_lines()
            if pairs is not None:
                stats["reverse_line_gid"] = _reverse_gids(stats.index, pairs)

        amplitude = ((stats["max"] - stats["min"]) / 60).round()
        stats.insert(stats.columns.get_loc("nb") + 1, "amplitude", amplitude)
        stats["amplitude"] = stats["amplitude"].astype("int32[pyarrow]")
        stats["nb"] = stats["nb"].astype("int32[pyarrow]")
        stats["nb_stops"] = stats["nb_stops"].astype("int32[pyarrow]")
        for col in stats.columns[stats.columns.str.startswith(("headway", "dur"))]:
            stats[col] = stats[col].round(1).astype("float64[pyarrow]")
        stats["length"] = stats["length"].round(1).astype("float64[pyarrow]")
        for col in ("min", "max"):
            stats[col] = seconds_to_text(
                stats[col] + cutoff, year=self.year, week=self.week
            )

        stats = stats.join(attributes, how="left")
        if merge_directions:
            paired = stats["reverse_line_gid"].notna().to_numpy()
            stats.loc[paired, "direction_id"] = pd.NA
        columns = ["route_gid", "direction_id"]
        if "reverse_line_gid" in stats.columns:
            columns.append("reverse_line_gid")
        columns += [c for c in stats.columns if c not in columns]
        stats = stats[columns]
        return gpd.GeoDataFrame(stats, geometry="geometry", crs=arcs.crs)

    def add_reverse_lines(
        self,
        max_distance: float = 100.0,
        max_stop_difference: int = 2,
        min_trips_ratio: float = 0.5,
    ) -> pd.DataFrame:
        """Store the reverse pattern of each line pattern in lines data.

        Pairs are found by reverse_lines (see it for the parameters). Every
        arc of a pattern gets a reverse_line_gid column: the line_gid of its
        pair in the other direction, NA for a pattern without a pair. The
        column is saved by to_parquet and read back by from_directory; it is
        replaced if it exists. Filtering lines afterwards can remove the
        reverse of a pattern: route_statistics only uses pairs whose two
        patterns are still in the lines.

        Returns the pairs, as reverse_lines.
        """

        data = self.lines.data
        if "reverse_line_gid" in data.columns:
            data = data.drop(columns="reverse_line_gid")
            self.lines.data = data
        pairs = self.reverse_lines(max_distance, max_stop_difference, min_trips_ratio)

        self.lines.data = data.assign(
            reverse_line_gid=pd.Series(
                _reverse_gids(data["line_gid"], pairs), index=data.index
            )
        )
        self.provenance = add_step(
            self.provenance,
            "add_reverse_lines",
            {
                "max_distance": max_distance,
                "max_stop_difference": max_stop_difference,
                "min_trips_ratio": min_trips_ratio,
            },
        )
        return pairs

    def _stored_reverse_lines(self) -> pd.DataFrame | None:
        """Pairs from the reverse_line_gid column of lines, None without it.

        Only pairs whose two patterns are in the lines are kept."""

        data = self.lines.data
        if "reverse_line_gid" not in data.columns:
            return None
        cols = ["line_gid", "reverse_line_gid", "direction_id"]
        patterns = data[cols].drop_duplicates("line_gid")
        pairs = patterns.loc[
            (patterns["direction_id"] == 0).fillna(False).astype(bool)
            & patterns["reverse_line_gid"].isin(patterns["line_gid"]).fillna(False)
        ]
        return pairs[["line_gid", "reverse_line_gid"]].reset_index(drop=True)

    def reverse_lines(
        self,
        max_distance: float = 100.0,
        max_stop_difference: int = 2,
        min_trips_ratio: float = 0.5,
    ) -> pd.DataFrame:
        """Return pairs of line patterns (line_gid) running in reverse directions.

        Two patterns can be paired if they belong to the same route, one in
        direction 0 and the other in direction 1, if their numbers of stops
        differ by at most ``max_stop_difference``, if the ratio of their
        numbers of trips in the week (lowest / highest) is at least
        ``min_trips_ratio`` and if their distance is at most ``max_distance``
        metres. The distance is the mean distance from each stop of a pattern
        to the nearest stop of the other, averaged over both patterns: it
        does not depend on the order of stops.

        Each pattern is in at most one pair. In a route, the pairs minimise
        the sum of their costs (an optimal assignment), with a cost of
        distance / max_distance + 1 - trips ratio + 2 x difference in number
        of stops. Distance and trips ratio add at most 2, less than one stop
        of difference: for a pattern, a partner with the same number of stops
        is chosen before one with a different number, then close patterns
        with similar numbers of trips. Patterns with a missing direction_id
        are never paired.

        Returns a DataFrame with one row per pair: line_gid (direction 0),
        reverse_line_gid (direction 1), route_gid, distance (metres),
        nb_stops, reverse_nb_stops, trips, reverse_trips (trips in the week).
        """

        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist

        if max_distance <= 0:
            raise ValueError("max_distance must be positive")
        if max_stop_difference < 0:
            raise ValueError("max_stop_difference must be positive or zero")
        if not 0 <= min_trips_ratio <= 1:
            raise ValueError("min_trips_ratio must be between 0 and 1")

        columns = ["line_gid", "stop_sequence", "stop_gid"]
        points = self.lines.line_stops()[columns]
        points = points.sort_values(["line_gid", "stop_sequence"])
        stops = self.stops.data.geometry.to_crs(self.crs)
        xy = stops.get_coordinates().reindex(points["stop_gid"].to_numpy())
        xy = xy.to_numpy()
        rows = points.groupby("line_gid", sort=False).indices

        first = self.lines.data.sort_values(["line_gid", "stop_sequence"])
        first = first.drop_duplicates("line_gid").set_index("line_gid")
        info = first[["route_gid", "direction_id"]].copy()
        info["trips"] = first["departure"].map(len)
        info["nb_stops"] = points.groupby("line_gid").size()
        direction = info["direction_id"].astype("float64")

        cand = pd.merge(
            info.loc[direction == 0].reset_index(),
            info.loc[direction == 1].reset_index(),
            on="route_gid",
            suffixes=("", "_reverse"),
        )
        cand = cand.rename(
            columns={
                "line_gid_reverse": "reverse_line_gid",
                "trips_reverse": "reverse_trips",
                "nb_stops_reverse": "reverse_nb_stops",
            }
        )
        ratio = np.minimum(cand["trips"], cand["reverse_trips"]) / np.maximum(
            cand["trips"], cand["reverse_trips"]
        )
        cand["ratio"] = ratio.astype("float64")
        difference = (cand["nb_stops"] - cand["reverse_nb_stops"]).abs()
        cand = cand.loc[
            (difference <= max_stop_difference) & (cand["ratio"] >= min_trips_ratio)
        ]

        def distance(a, b):
            d = cdist(xy[rows[a]], xy[rows[b]])
            return (d.min(axis=1).mean() + d.min(axis=0).mean()) / 2

        cand = cand.assign(
            distance=[
                distance(a, b)
                for a, b in zip(cand["line_gid"], cand["reverse_line_gid"], strict=True)
            ]
        )
        cand = cand.loc[cand["distance"] <= max_distance]
        difference = (cand["nb_stops"] - cand["reverse_nb_stops"]).abs()
        cand["cost"] = (
            cand["distance"] / max_distance
            + 1
            - cand["ratio"]
            + 2 * difference.astype("float64")
        )

        keep = pd.Series(False, index=cand.index)
        for _, group in cand.groupby("route_gid", sort=False):
            a, ai = np.unique(group["line_gid"].to_numpy(), return_inverse=True)
            b, bi = np.unique(group["reverse_line_gid"].to_numpy(), return_inverse=True)
            # pairs that are not candidates cost more than any candidate
            highest = 2.0 + 2 * max_stop_difference
            matrix = np.full((len(a), len(b)), (highest + 1) * len(group))
            matrix[ai, bi] = group["cost"].to_numpy()
            chosen = np.zeros((len(a), len(b)), dtype=bool)
            chosen[linear_sum_assignment(matrix)] = True
            keep[group.index] = chosen[ai, bi]

        pairs = cand.loc[keep]
        pairs = pairs[
            [
                "line_gid",
                "reverse_line_gid",
                "route_gid",
                "distance",
                "nb_stops",
                "reverse_nb_stops",
                "trips",
                "reverse_trips",
            ]
        ]
        pairs = pairs.sort_values(["route_gid", "line_gid"], ignore_index=True)
        pairs["distance"] = pairs["distance"].round(1).astype("float64[pyarrow]")
        for col in ("nb_stops", "reverse_nb_stops", "trips", "reverse_trips"):
            pairs[col] = pairs[col].astype("int32[pyarrow]")
        return pairs

    def clusters(self, max_distance: int, min_samples: int) -> pd.DataFrame:
        """Return polygon with clusters of stops, within max_distance and
        min_samples size"""

        # imported here: the rest of the package works without scikit-learn,
        # which some Python distributions (QGIS 4.4 on macOS) ship broken
        from sklearn.cluster import DBSCAN

        line_stops = self.lines.line_stops(geometry=True)[
            ["geometry", "route_gid", "stop_gid"]
        ]
        geoms = (
            line_stops[["stop_gid", "geometry"]]
            .drop_duplicates("stop_gid")
            .set_geometry("geometry")
        )
        geoms = geoms.to_crs(self.crs)
        coords = geoms.get_coordinates()

        cluster = DBSCAN(eps=max_distance, min_samples=min_samples).fit(
            coords.to_numpy()
        )
        # one row per stop: core_sample_indices_ are positions in coords
        positions = pd.RangeIndex(len(coords))
        df = pd.DataFrame(
            {
                "stop_gid": geoms["stop_gid"].to_numpy(),
                "cluster_id": pd.Series(cluster.labels_).astype("int32[pyarrow]"),
                "cluster_core": pd.Series(
                    positions.isin(cluster.core_sample_indices_),
                    dtype=pd.ArrowDtype(pa.bool_()),
                ),
            }
        )
        df.loc[df.cluster_id == -1, "cluster_id"] = pd.NA

        # merge with stops data, by stop: every line stop of a stop, so
        # every route serving it, gets the cluster of the stop
        df = line_stops.merge(df, on="stop_gid", how="left")

        # cluster size without duplicated columns
        cols = ["cluster_id", "route_gid"]
        _size = (
            df.drop_duplicates(cols)
            .groupby("cluster_id")
            .size()
            .astype("int32[pyarrow]")
        )
        _size = _size.loc[_size >= min_samples]

        df = pd.merge(
            df,
            _size.to_frame("cluster_size"),
            left_on="cluster_id",
            right_index=True,
            how="left",
        )
        df.loc[df["cluster_size"].isna(), ["cluster_id", "cluster_core"]] = pd.NA

        df["cluster_core"] = df["cluster_core"].astype(pd.ArrowDtype(pa.bool_()))

        # create cluster geometry
        df = df.dissolve("cluster_id").to_crs(self.crs)[["geometry", "cluster_size"]]
        df["geometry"] = df.convex_hull.buffer(max_distance / 10.0)

        return df.reset_index(drop=True).set_geometry("geometry")


DAY = 24 * 3600


def _json(value):
    """A parameter as a JSON value for the provenance: a DayTime as a dict, a
    dict with text keys, numbers as numbers"""
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items()}
    if isinstance(value, int | float):
        return value
    return str(value)


def _cutoff_seconds(cutoff_hour: int | None) -> int:
    """Start of the service day in seconds, from a cutoff hour (None is 0)."""
    if cutoff_hour is None:
        return 0
    if isinstance(cutoff_hour, bool) or not isinstance(cutoff_hour, int | np.integer):
        raise TypeError("cutoff_hour must be None or an integer")
    if not 0 <= cutoff_hour <= 23:
        raise ValueError("cutoff_hour must be between 0 and 23")
    return int(cutoff_hour) * 3600


def _service_day(times: np.ndarray, cutoff: int) -> tuple[pd.Series, np.ndarray]:
    """Service day name and seconds from the start of that day, for times in
    seconds from Monday 00:00. A day starts at ``cutoff`` seconds; times are
    wrapped on the week."""
    service = (times - cutoff) % (7 * DAY)
    days = pd.Series(np.asarray(WEEKDAYS)[service // DAY], dtype="string[pyarrow]")
    return days, service % DAY


def _reverse_gids(gids, pairs: pd.DataFrame) -> pd.api.extensions.ExtensionArray:
    """line_gid of the reverse pattern of each gid in ``pairs`` (line_gid,
    reverse_line_gid), in either direction; NA for a gid without a pair."""
    forward = pairs["line_gid"].to_numpy("uint64")
    backward = pairs["reverse_line_gid"].to_numpy("uint64")
    gids = np.asarray(gids, dtype="uint64")
    reverse = np.zeros(len(gids), dtype="uint64")
    found = np.zeros(len(gids), dtype=bool)
    for source, target in ((forward, backward), (backward, forward)):
        position = pd.Index(source).get_indexer(gids)
        hit = position >= 0
        reverse[hit] = target[position[hit]]
        found |= hit
    return pd.array(pa.array(reverse, mask=~found), dtype=pd.ArrowDtype(pa.uint64()))


def _merge_directions(stats: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Merge rows of route statistics (numeric min and max, indexed by
    line_gid, with a day column) of each pair of reverse patterns."""
    stats = stats.copy()
    forward = pairs["line_gid"].to_numpy("uint64")
    backward = pairs["reverse_line_gid"].to_numpy("uint64")

    # rows of a pair are grouped under the line_gid of direction 0
    gids = stats.index.to_numpy("uint64")
    key = gids.copy()
    position = pd.Index(backward).get_indexer(gids)
    key[position >= 0] = forward[position[position >= 0]]
    stats["_key"] = key
    stats["_weighted"] = stats["duration_mean"] * stats["nb"]

    grouped = stats.groupby(["_key", "day"], sort=True)
    merged = grouped.agg(
        min=("min", "min"),
        max=("max", "max"),
        nb=("nb", "sum"),
        headway_mean=("headway_mean", "mean"),
        headway_median=("headway_median", "mean"),
        headway_max=("headway_max", "mean"),
        _weighted=("_weighted", "sum"),
        duration_min=("duration_min", "min"),
        duration_max=("duration_max", "max"),
    )
    merged.insert(
        merged.columns.get_loc("_weighted"),
        "duration_mean",
        merged.pop("_weighted") / merged["nb"],
    )
    merged = merged.reset_index("day")

    # pattern columns: the pattern itself, or both patterns of a pair, with
    # the geometry of direction 0
    pattern = stats.loc[~stats.index.duplicated(), ["nb_stops", "length", "_key"]]
    both = pattern.groupby("_key").agg(
        nb_stops=("nb_stops", "max"), length=("length", "mean")
    )
    merged = merged.join(both, how="left")
    geometry = stats.loc[~stats.index.duplicated(), "geometry"]
    merged["geometry"] = geometry.reindex(merged.index).to_numpy()

    index = merged.index.to_numpy("uint64")
    position = pd.Index(forward).get_indexer(index)
    reverse = np.zeros(len(index), dtype="uint64")
    reverse[position >= 0] = backward[position[position >= 0]]
    merged["reverse_line_gid"] = pd.array(
        pa.array(reverse, mask=position < 0), dtype=pd.ArrowDtype(pa.uint64())
    )
    merged.index = pd.Index(pd.array(index, dtype=stats.index.dtype), name="line_gid")
    return merged
