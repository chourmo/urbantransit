from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
from pyproj import CRS

from ..constants import WALK_SPEED
from ..utils.logging import transitlog
from ..utils.time import WEEKDAYS, DayTime, day_from_seconds, seconds_to_text
from .agencies import Agencies
from .lines import Lines
from .stops import Stops
from .transfers import DISTANCE_TYPE, Transfers

if TYPE_CHECKING:
    from ..graph import TransitGraph


class Transit:
    """High-level transit dataset built from parquet-backed GTFS tables.

    A Transit object groups the core transit structures needed for spatial and
    temporal analysis: agencies, stops, lines, and optionally transfers.

    Parameters
    ----------
    crs : str
        Coordinate reference system used by the geometries.
    lines : Lines
        Parsed line data and metadata.
    stops : Stops
        Stop data and metadata.
    agencies : Agencies
        Agency and route metadata.
    transfers : Transfers | None, default=None
        Optional transfer metadata derived from networks or from parquet files.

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
    ):
        self.lines = lines
        self.stops = stops
        self.agencies = agencies
        self.transfers = transfers

        self.year = self.lines.year
        self.week = self.lines.week

        # compare crs and add to attributes
        line_crs = self.lines.data.crs
        stop_crs = self.stops.data.crs

        if transfers is not None:
            transfer_crs = self.transfers.crs
            if CRS.from_user_input(line_crs) != CRS.from_user_input(transfer_crs):
                raise ValueError(
                    f"CRS mismatch: lines CRS is '{line_crs}' but transfers CRS "
                    f"is '{transfer_crs}'"
                )

        if line_crs != stop_crs:
            raise ValueError(
                f"CRS mismatch: lines CRS is '{line_crs}' but stops CRS is '{stop_crs}'"
            )
        self.crs = line_crs

        self._sync_agencies_to_lines()
        self._sync_stops_to_lines()

    @classmethod
    def from_dataset(
        cls,
        path: str | Path,
        year: int | None = None,
        week: int | None = None,
    ) -> "Transit":
        lines = Lines.from_dataset(path, year=year, week=week)
        stops = Stops.from_dataset(path, year=year, week=week)
        agencies = Agencies.from_dataset(path, year=year, week=week)
        return cls(lines, stops, agencies)

    @classmethod
    def from_directory(
        cls,
        path: str | Path,
        year: int | None = None,
        week: int | None = None,
    ) -> "Transit":
        lines = Lines.from_parquet(path, year=year, week=week)
        stops = Stops.from_parquet(path, year=year, week=week)
        agencies = Agencies.from_parquet(path, year=year, week=week)

        if "transfers.parquet" in [f.name for f in Path(path).glob("*.parquet")]:
            transfers = Transfers.from_parquet(path)
        else:
            transfers = None
        return cls(lines, stops, agencies, transfers)

    def to_parquet(self, save_path: str | Path):
        """Save to Parquet"""
        self.lines.to_parquet(save_path)
        self.stops.to_parquet(save_path)
        self.agencies.to_parquet(save_path)
        if self.transfers is not None:
            self.transfers.to_parquet(save_path)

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

        # invalidate transfers
        self.transfers = None
        self._sync_agencies_to_lines()
        self._sync_stops_to_lines()

    def filter_box(self, bounding_box: tuple[float, float, float, float]):
        """Keep only routes whose bounding boxes intersect a geographic window.

        Parameters
        ----------
        bounding_box : tuple[float, float, float, float]
            Bounding box in the form ``(xmin, xmax, ymin, ymax)``.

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
            transitlog.info(f"{drop.sum()} dominated transfers dropped")
        transfers.pruned = prune
        self.transfers = transfers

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
    @staticmethod
    def _stop_stats_agg(df, aggregators, groupby, col="time"):
        grped = df.groupby(groupby, sort=True)
        stats = grped[col].agg(aggregators)
        stats.loc[:, "nb"] = grped.size().astype("int32[pyarrow]")
        return stats

    def stop_statistics(self, cutoff_hour=None):
        """Return stop statistics per day: first and last time, number of trips.
        First time after cutoff hour (i.e. start at 3 AM)"""

        if not (
            cutoff_hour is None
            or (isinstance(cutoff_hour, int) and cutoff_hour > 0 and cutoff_hour < 24)
        ):
            raise TypeError("cutoff_hour must be None or an integer between 0 and 23")

        df = self.lines.line_stops()[
            [
                "stop_gid",
                "time",
                "route_gid",
                "direction_id",
                "agency_gid",
                "line_gid",
                "name",
                "route_type",
            ]
        ]

        # expand times and find day
        expanded = df[["time", "stop_gid", "route_gid", "direction_id"]].explode("time")
        expanded["day"] = day_from_seconds(expanded["time"])

        grp = ["stop_gid", "route_gid", "direction_id", "day"]

        if cutoff_hour is None:
            stats = self._stop_stats_agg(expanded, ["min", "max"], grp)

        else:
            start = cutoff_hour * 3600
            end = 3600 * (24 * 7 + cutoff_hour)
            day_min = dict(zip(WEEKDAYS, range(start, end, 3600 * 24), strict=True))
            expanded["_cutoff"] = expanded["day"].map(day_min)

            # separate stats for times above and below cutoff
            mask = expanded["time"] >= expanded._cutoff
            stats = self._stop_stats_agg(
                expanded.loc[mask], ["min", "max"], groupby=grp
            )

            mask = expanded["time"] < expanded._cutoff
            new_stats = self._stop_stats_agg(
                expanded.loc[mask], ["max"], groupby=grp
            ).dropna()
            stats.loc[stats.index.isin(new_stats.index), ["max", "nbmax"]] = new_stats
            stats["nb"] = stats["nb"].fillna(0) + stats["nbmax"].fillna(0)
            stats["nb"] = stats["nb"].astype("int32[pyarrow]")
            del stats["nbmax"]

        stats["amplitude"] = stats["max"] - stats["min"]
        stats["amplitude"] = stats["amplitude"].div(60).round().astype("int32[pyarrow]")
        stats.loc[stats.amplitude < 0, "amplitude"] = stats["amplitude"] + 24 * 60

        stats["min"] = seconds_to_text(stats["min"], year=self.year, week=self.week)
        stats["max"] = seconds_to_text(stats["max"], year=self.year, week=self.week)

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
