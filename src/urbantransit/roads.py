"""Road networks to spread the results of transit searches on: the stops
reached by TransitGraph.shortest_distance (or shortest_distances) are
continued on foot, by bike or by car (park and ride) on a road network.

RoadGraph and EgressTable are thin wrappers around pandasgraph's
GeoPandasGraph and PointReachTable: the graph, the snap of points to nodes and
the searches are pandasgraph's, the transit logic (exit times, start point,
park and ride, origins) is here."""

import geopandas as gpd
import numpy as np
import pandas as pd
from geometryhelpers import pairs
from pandasgraph import GeoPandasGraph

from .constants import WALK_SPEED


def _geometry(points) -> gpd.GeoSeries:
    """The GeoSeries of a GeoSeries or a GeoDataFrame"""
    if isinstance(points, gpd.GeoDataFrame):
        return points.geometry
    return points


class RoadGraph:
    """Road network to spread the end of transit searches on

    The network is used as given: the selection of edges and their time
    (walk, bike or car) is made beforehand.

    Parameters
    ----------
    roads : GeoDataFrame
        One row per edge, with the `from` and `to` node ids and a
        LineString geometry in a metric CRS (a geographic CRS raises a
        ValueError).
    time : array-like
        Time in seconds of each edge (for instance length / speed), one
        per row of roads. Edges with a missing or infinite time are dropped.
    directed : bool, default False
        If False, every edge is used both ways. If True, edges are used
        from `from` to `to` only: give two rows for two-way edges.

    Attributes
    ----------
    graph : pandasgraph.GeoPandasGraph
        The road network.
    crs : CRS of the road network.
    node_ids : sorted array of node ids. EgressTable.spread gives nodes as
        positions in it.
    """

    def __init__(self, roads, time, directed: bool = False):
        self.graph = GeoPandasGraph.from_lines(
            roads,
            "from",
            "to",
            weights=np.asarray(time, dtype=float),
            directed=directed,
        )
        self.crs = self.graph.crs
        self.node_ids = np.sort(self.graph.nodes.to_numpy())

    def spread(
        self,
        reached,
        start_point,
        max_travel: int,
        max_snap: float = 400,
        snap_speed: float = WALK_SPEED,
        from_start: bool = True,
        exit_time=None,
        exchanges=None,
        exchange_distance: float = 300,
        exchange_time: float = 0,
        max_egress: float | None = None,
        table=None,
    ):
        """Spread the reached stops on the road network in one Dijkstra

        Each reached stop starts from its nearest node at the stop time plus
        its exit time and the walk to the node, and, if from_start, the
        start point from its nearest node at the walk to the node. Nodes are
        kept if reached within max_travel.

        With exchanges (park and ride), the network is entered from them
        only, not from the stops: an exchange is reached from the stops
        within exchange_distance, at the stop time plus its exit time,
        the walk to the exchange and exchange_time.

        Parameters
        ----------
        reached : GeoDataFrame
            Result of shortest_distance: stop points and their `time` in
            seconds from the start.
        start_point : shapely Point
            Start point, in the CRS of `reached`.
        max_travel : int
            Maximum total time in seconds.
        max_snap : float, default 400
            Maximum distance between a stop, an exchange or the start
            and its node.
        snap_speed : float, default 1.1
            Walking speed in metres per second: from a stop to its node
            or to an exchange, from an exchange or the start to its node.
        from_start : bool, default True
            Also spread from the start point, without transit.
        exit_time : float | array-like, optional
            Time in seconds to leave a stop and reach the street: one
            value, or one per row of `reached` (for instance by transit
            mode). Default 0.
        exchanges : GeoSeries | GeoDataFrame, optional
            Points where the road network is entered, as park and ride.
        exchange_distance : float, default 300
            Maximum walking distance from a stop to an exchange.
        exchange_time : float, default 0
            Time in seconds spent at an exchange (to get the car...).
        max_egress : float, optional
            Maximum time in seconds on the road network from a stop (or
            an exchange) or from the start point, the walk to the node
            included. A node is reached from the stops within this time
            only, with the best total time over them. Needs `table`.
        table : EgressTable, optional
            Road times from the stops (labels: `stop_gid`), or from the
            exchanges (labels: their index) when exchanges are given, up
            to at least max_egress. Its own snap settings apply to these
            points; max_snap and snap_speed to the start point.

        Returns
        -------
        GeoDataFrame
            Reached nodes: `node` id, `time` in seconds, Point geometry
            in the CRS of the road network, ordered by node id.
        """
        starts = None
        if from_start:
            starts = gpd.GeoSeries([start_point], crs=reached.crs)
        times = self._spread(
            reached,
            np.zeros(len(reached), dtype=np.int64),
            starts,
            max_travel,
            max_snap,
            snap_speed,
            exit_time,
            exchanges,
            exchange_distance,
            exchange_time,
            max_egress,
            table,
        )
        return self._nodes_frame(times.droplevel(0))

    def spread_many(
        self,
        reached,
        origins,
        max_travel: int,
        max_snap: float = 400,
        snap_speed: float = WALK_SPEED,
        from_start: bool = True,
        exit_time=None,
        exchanges=None,
        exchange_distance: float = 300,
        exchange_time: float = 0,
        max_egress: float | None = None,
        table=None,
    ):
        """spread for many origins: the result of shortest_distances

        The origins are searched together, by chunks of origins: one
        Dijkstra per chunk. An origin without any reached stop is still
        spread from its start point if from_start.

        Parameters
        ----------
        reached : GeoDataFrame
            Result of shortest_distances: an `origin` level first in the
            index, stop points and their `time` in seconds.
        origins : GeoSeries | GeoDataFrame | list of (x, y)
            The origins given to shortest_distances: labels are the index
            of a GeoSeries or GeoDataFrame, positions in a list. (x, y)
            pairs are in the CRS of `reached`.
        max_travel, max_snap, snap_speed, from_start, exit_time,
        exchanges, exchange_distance, exchange_time, max_egress, table
            As in spread, for all origins. exit_time has one value per
            row of `reached`, or one for all.

        Returns
        -------
        GeoDataFrame
            Reached nodes of every origin: `origin` label, `node` id,
            `time` in seconds, Point geometry in the CRS of the road
            network, ordered by origin then node id.
        """
        origins = _geometry(origins)
        if not isinstance(origins, gpd.GeoSeries):
            xy = np.asarray(origins, dtype=float).reshape(-1, 2)
            origins = gpd.GeoSeries.from_xy(xy[:, 0], xy[:, 1], crs=reached.crs)
        labels = np.asarray(list(origins.index), dtype=object)

        position = pd.Index(origins.index).get_indexer(
            reached.index.get_level_values("origin")
        )
        if (position < 0).any():
            raise ValueError("reached holds origins that are not in origins")

        times = self._spread(
            reached,
            position,
            origins.reset_index(drop=True) if from_start else None,
            max_travel,
            max_snap,
            snap_speed,
            exit_time,
            exchanges,
            exchange_distance,
            exchange_time,
            max_egress,
            table,
        )
        result = self._nodes_frame(times)
        result.insert(0, "origin", labels[result.pop("_origin").to_numpy()])
        return result

    def _spread(
        self,
        reached,
        origin,
        starts,
        max_travel,
        max_snap,
        snap_speed,
        exit_time,
        exchanges,
        exchange_distance,
        exchange_time,
        max_egress,
        table,
    ) -> pd.Series:
        """Best time of the nodes reached by each origin

        reached rows belong to the origins at positions origin; starts are
        the start points by origin position, or None. Returns a Series of
        times indexed by (origin position, node id), sorted."""
        if max_egress is not None and table is None:
            raise ValueError("max_egress needs an EgressTable")

        stops = reached.to_crs(self.crs)
        times = stops["time"].to_numpy(dtype=float)
        if exit_time is not None:
            times = times + np.broadcast_to(
                np.asarray(exit_time, dtype=float), times.shape
            )
        points, labels = stops.geometry.reset_index(drop=True), stops["stop_gid"]
        labels = labels.to_numpy()
        if exchanges is not None:
            exchanges = _geometry(exchanges)
            best = self._exchange_times(
                points, origin, times, exchanges, exchange_distance, snap_speed
            )
            exchange = best.index.get_level_values(1).to_numpy()
            origin = best.index.get_level_values(0).to_numpy()
            times = best.to_numpy() + exchange_time
            points = exchanges.to_crs(self.crs).iloc[exchange].reset_index(drop=True)
            labels = np.asarray(exchanges.index)[exchange]

        if starts is not None:
            starts = starts.to_crs(self.crs).reset_index(drop=True)

        if max_egress is None:
            # one search per origin, from its stops (or exchanges) and start
            if starts is not None:
                points = pd.concat([points, starts], ignore_index=True)
                origin = np.r_[origin, np.arange(len(starts))]
                times = np.r_[times, np.zeros(len(starts))]
            return self._reach(points, times, origin, max_travel, max_snap, snap_speed)

        res = table._combine(labels, times, max_travel, max_egress, origin)
        if starts is not None:
            # from the start: a time of road only, up to the cap
            from_start = self._reach(
                starts,
                np.zeros(len(starts)),
                np.arange(len(starts)),
                min(max_travel, max_egress),
                max_snap,
                snap_speed,
            )
            res = pd.concat([res, from_start]).groupby(level=[0, 1]).min()
        return res.sort_index()

    def _reach(self, points, times, origin, limit, max_snap, snap_speed):
        """Times of the nodes reached from points left at times, one search
        per origin: Series indexed by (origin, node)"""
        res = self.graph.reach_points(
            points,
            costs=times,
            limit=limit,
            max_snap=max_snap,
            snap_speed=snap_speed,
            group=np.asarray(origin, dtype=np.int64),
        )
        index = pd.MultiIndex.from_arrays(
            [res["group"].to_numpy(dtype=np.int64), res["node"].to_numpy()],
            names=["_origin", "node"],
        )
        return pd.Series(res["cost"].to_numpy(), index=index).sort_index()

    @staticmethod
    def _exchange_times(
        stop_points, origin, stop_times, exchanges, exchange_distance, walk_speed
    ) -> pd.Series:
        """Best time at each exchange for each origin, from its stops within
        exchange_distance: Series indexed by (origin, exchange position)"""
        crs = stop_points.crs
        stops = gpd.GeoDataFrame(
            {"_origin": origin, "_time": stop_times},
            geometry=stop_points.to_numpy(),
            crs=crs,
        )
        exchange_points = gpd.GeoDataFrame(
            geometry=exchanges.to_crs(crs).to_numpy(), crs=crs
        )
        near = pairs(stops, exchange_distance, exchange_points)
        time = near["_time"].to_numpy() + near["distance"].to_numpy() / walk_speed
        keys = [
            near["_origin"].to_numpy(),
            near.index.get_level_values("to_index").to_numpy(),
        ]
        return pd.Series(time).groupby(keys).min()

    def _nodes_frame(self, times: pd.Series) -> gpd.GeoDataFrame:
        """GeoDataFrame of reached nodes: their id, time and point"""
        return self.graph.to_geodataframe(times.rename("time")).reset_index()


class EgressTable:
    """Road times from points (stops, park and ride...) to the road
    nodes within max_egress, to spread with an egress cap.

    The time of a node is the walk from the point to its nearest road
    node (within max_snap, at snap_speed), then the road network. Built
    once with pandasgraph's PointReachTable, limited to max_egress;
    searches only read it.

    Parameters
    ----------
    road_graph : RoadGraph
    points : GeoSeries | GeoDataFrame
        Points, labelled by their index (unique): `stop_gid` for the stops
        of a Transit, so that the rows of shortest_distance find theirs.
    max_egress : float
        Largest egress time in seconds that searches can use.
    max_snap : float, default 400
        Maximum distance from a point to its node.
    snap_speed : float, default 1.1
        Walking speed in metres per second from a point to its node.
    chunk : int, optional
        Number of nodes searched at once, by default as many as fit in
        256 MiB.

    Attributes
    ----------
    table : pandasgraph.PointReachTable
    labels : pd.Index of the point labels
    """

    def __init__(
        self,
        road_graph,
        points,
        max_egress: float,
        max_snap: float = 400,
        snap_speed: float = WALK_SPEED,
        chunk: int | None = None,
    ):
        self.road_graph = road_graph
        self.max_egress = float(max_egress)
        self.table = road_graph.graph.points_reach_table(
            _geometry(points),
            self.max_egress,
            max_snap=max_snap,
            snap_speed=snap_speed,
            chunk_size=chunk,
        )
        self.labels = self.table.labels

    @property
    def nbytes(self) -> int:
        return self.table.nbytes

    def _combine(self, labels, times, max_travel, max_egress, origin) -> pd.Series:
        """Best times by (origin position, node id), sorted"""
        cap = self.max_egress if max_egress is None else float(max_egress)
        if cap > self.max_egress:
            raise ValueError(
                f"max_egress is above the one of the table ({self.max_egress:.0f} s)"
            )
        res = self.table.combine(
            labels,
            costs=np.asarray(times, dtype=float),
            limit=max_travel,
            cap=cap,
            group=np.asarray(origin, dtype=np.int64),
        )
        return res.rename_axis(["_origin", "node"]).sort_index()

    def spread(self, labels, times, max_travel, max_egress=None):
        """Best time of the road nodes reached from points (labels) left
        at times (seconds), within max_egress of road and max_travel in
        all: positions of the nodes in road_graph.node_ids and their times.
        Labels not in the table are ignored."""
        res = self._combine(
            labels, times, max_travel, max_egress, np.zeros(len(labels), np.int64)
        ).droplevel(0)
        found = np.searchsorted(self.road_graph.node_ids, res.index.to_numpy())
        return found, res.to_numpy()
