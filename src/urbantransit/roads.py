"""Road networks to spread the results of transit searches on: the stops
reached by TransitGraph.shortest_distance (or shortest_distances) are
continued on foot, by bike or by car (park and ride) on a road network."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .constants import WALK_SPEED


class RoadGraph:
    """Road network to spread the end of transit searches on

    The network is used as given: the selection of edges and their time
    (walk, bike or car) is made beforehand.

    Parameters
    ----------
    roads : GeoDataFrame
        One row per edge, with the `from` and `to` node ids and a
        LineString geometry in a metric CRS.
    time : array-like
        Time in seconds of each edge (for instance length / speed).
        Edges with a missing or infinite time are dropped.
    directed : bool, default False
        If False, every edge is used both ways. If True, edges are used
        from `from` to `to` only: give two rows for two-way edges.
    """

    def __init__(self, roads, time, directed: bool = False):
        self.crs = roads.crs
        # edges without a time are dropped before indexing the nodes:
        # stops are only linked to nodes that lead somewhere
        time = np.asarray(time, dtype=float)
        usable = np.isfinite(time)
        roads, time = roads[usable], time[usable]
        start = shapely.get_point(roads.geometry.values, 0)
        end = shapely.get_point(roads.geometry.values, -1)
        ids = np.concatenate([roads["from"].to_numpy(), roads["to"].to_numpy()])
        xy = np.concatenate(
            [shapely.get_coordinates(start), shapely.get_coordinates(end)]
        )
        self.node_ids, first, index = np.unique(
            ids, return_index=True, return_inverse=True
        )
        self.xy = xy[first]
        self.tree = cKDTree(self.xy)

        n_edges = len(roads)
        rows, cols = index[:n_edges], index[n_edges:]
        # a zero weight would not be an edge: keep a small positive time
        weight = np.maximum(time, 1e-3)
        if not directed:
            rows, cols = np.r_[rows, cols], np.r_[cols, rows]
            weight = np.r_[weight, weight]
        keep = rows != cols
        rows, cols, weight = rows[keep], cols[keep], weight[keep]
        # parallel edges: keep the fastest one
        order = np.lexsort((weight, cols, rows))
        rows, cols, weight = rows[order], cols[order], weight[order]
        first_pair = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
        n = len(self.node_ids)
        # one more empty row and column for the virtual source of a query
        self.matrix = sparse.csr_matrix(
            (weight[first_pair], (rows[first_pair], cols[first_pair])),
            shape=(n + 1, n + 1),
        )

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

        A virtual source is linked to the nearest node of each reached
        stop, at the stop time plus its exit time and the walk to the
        node, and, if from_start, to the nearest node of the start point
        at the walk to the node. Nodes are kept if reached within
        max_travel.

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
            in the CRS of the road network.
        """
        if max_egress is not None:
            found, time = self._spread_capped(
                table,
                reached["stop_gid"].to_numpy(),
                *self._stop_points(reached, exit_time),
                (
                    shapely.get_coordinates(
                        gpd.GeoSeries([start_point], crs=reached.crs)
                        .to_crs(self.crs)
                        .values
                    )
                    if from_start
                    else None
                ),
                exchanges,
                exchange_distance,
                exchange_time,
                max_travel,
                max_egress,
                max_snap,
                snap_speed,
            )
            return self._nodes_frame(found, time)
        stop_xy, stop_times = self._stop_points(reached, exit_time)
        exchange_xy = self._exchange_points(exchanges)
        start_xy = shapely.get_coordinates(
            gpd.GeoSeries([start_point], crs=reached.crs).to_crs(self.crs).values
        )
        xy, times = self._sources(
            stop_xy,
            stop_times,
            start_xy if from_start else None,
            exchange_xy,
            exchange_distance,
            exchange_time,
            snap_speed,
        )
        found, time = self._search(xy, times, max_travel, max_snap, snap_speed)
        return self._nodes_frame(found, time)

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

        One Dijkstra per origin. An origin without any reached stop is
        still spread from its start point if from_start.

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
            network.
        """
        if isinstance(origins, gpd.GeoDataFrame):
            origins = origins.geometry
        if not isinstance(origins, gpd.GeoSeries):
            xy = np.asarray(origins, dtype=float).reshape(-1, 2)
            origins = gpd.GeoSeries.from_xy(xy[:, 0], xy[:, 1], crs=reached.crs)
        labels = list(origins.index)
        start_xy = shapely.get_coordinates(origins.to_crs(self.crs).values)

        # projected once, then cut by origin
        stop_xy, stop_times = self._stop_points(reached, exit_time)
        stop_labels = reached["stop_gid"].to_numpy()
        exchange_xy = self._exchange_points(exchanges)
        position = pd.Index(labels).get_indexer(
            reached.index.get_level_values("origin")
        )
        if (position < 0).any():
            raise ValueError("reached holds origins that are not in origins")
        order = np.argsort(position, kind="stable")
        bounds = np.searchsorted(position[order], np.arange(len(labels) + 1))

        parts, origin_parts, time_parts = [], [], []
        for i in range(len(labels)):
            rows = order[bounds[i] : bounds[i + 1]]
            if max_egress is not None:
                found, time = self._spread_capped(
                    table,
                    stop_labels[rows],
                    stop_xy[rows],
                    stop_times[rows],
                    start_xy[i : i + 1] if from_start else None,
                    exchanges,
                    exchange_distance,
                    exchange_time,
                    max_travel,
                    max_egress,
                    max_snap,
                    snap_speed,
                )
                parts.append(found)
                time_parts.append(time)
                origin_parts.append(np.full(len(found), i))
                continue
            xy, times = self._sources(
                stop_xy[rows],
                stop_times[rows],
                start_xy[i : i + 1] if from_start else None,
                exchange_xy,
                exchange_distance,
                exchange_time,
                snap_speed,
            )
            found, time = self._search(xy, times, max_travel, max_snap, snap_speed)
            parts.append(found)
            time_parts.append(time)
            origin_parts.append(np.full(len(found), i))

        found = np.concatenate(parts)
        result = self._nodes_frame(found, np.concatenate(time_parts))
        result.insert(
            0,
            "origin",
            np.asarray(labels, dtype=object)[np.concatenate(origin_parts)],
        )
        return result

    def _stop_points(self, reached, exit_time):
        """Coordinates of reached stops and their time with exit time"""
        stops = reached.to_crs(self.crs)
        xy = shapely.get_coordinates(stops.geometry.values)
        times = stops["time"].to_numpy(dtype=float)
        if exit_time is not None:
            times = times + np.broadcast_to(
                np.asarray(exit_time, dtype=float), times.shape
            )
        return xy, times

    def _exchange_points(self, exchanges):
        """Coordinates of exchange points, or None"""
        if exchanges is None:
            return None
        if isinstance(exchanges, gpd.GeoDataFrame):
            exchanges = exchanges.geometry
        return shapely.get_coordinates(exchanges.to_crs(self.crs).values)

    def _sources(
        self,
        stop_xy,
        stop_times,
        start_xy,
        exchange_xy,
        exchange_distance,
        exchange_time,
        walk_speed,
    ):
        """Points linked to the virtual source and their times

        The reached stops, or the exchanges reached from them, and the
        start point if given.
        """
        xy, times = stop_xy, stop_times
        if exchange_xy is not None:
            best = self._exchange_times(
                stop_xy, stop_times, exchange_xy, exchange_distance, walk_speed
            )
            ok = np.isfinite(best)
            xy, times = exchange_xy[ok], best[ok] + exchange_time
        if start_xy is not None:
            xy = np.vstack([xy, start_xy])
            times = np.r_[times, 0.0]
        return xy, times

    @staticmethod
    def _exchange_times(
        stop_xy, stop_times, exchange_xy, exchange_distance, walk_speed
    ):
        """Best time to each exchange from the stops within distance,
        infinite if none"""
        best = np.full(len(exchange_xy), np.inf)
        if len(stop_xy):
            near = cKDTree(stop_xy).query_ball_point(exchange_xy, exchange_distance)
            for e, rows in enumerate(near):
                if rows:
                    d = np.hypot(*(stop_xy[rows] - exchange_xy[e]).T)
                    best[e] = np.min(stop_times[rows] + d / walk_speed)
        return best

    def _spread_capped(
        self,
        table,
        stop_labels,
        stop_xy,
        stop_times,
        start_xy,
        exchanges,
        exchange_distance,
        exchange_time,
        max_travel,
        max_egress,
        max_snap,
        snap_speed,
    ):
        """Nodes reached within max_egress of road from the stops (or
        the exchanges) read in table, and from the start point"""
        if table is None:
            raise ValueError("max_egress needs an EgressTable")
        if exchanges is None:
            labels, times = stop_labels, stop_times
        else:
            if isinstance(exchanges, gpd.GeoDataFrame):
                exchanges = exchanges.geometry
            best = self._exchange_times(
                stop_xy,
                stop_times,
                self._exchange_points(exchanges),
                exchange_distance,
                snap_speed,
            )
            ok = np.isfinite(best)
            labels = np.asarray(exchanges.index)[ok]
            times = best[ok] + exchange_time
        found, time = table.spread(labels, times, max_travel, max_egress)
        if start_xy is not None:
            # from the start: a time of road only, up to the cap
            limit = min(max_travel, max_egress)
            start_found, start_time = self._search(
                start_xy, np.zeros(1), limit, max_snap, snap_speed
            )
            found = np.r_[found, start_found]
            time = np.r_[time, start_time]
            order = np.lexsort((time, found))
            found, time = found[order], time[order]
            first = np.r_[True, found[1:] != found[:-1]]
            found, time = found[first], time[first]
        return found, time

    def _search(self, xy, times, max_travel, max_snap, snap_speed):
        """Nodes reached from points (xy) at times, in one Dijkstra"""
        if len(xy) == 0:
            return np.empty(0, dtype=np.intp), np.empty(0)
        distance, node = self.tree.query(xy, distance_upper_bound=max_snap)
        ok = np.isfinite(distance)
        cost = np.maximum(times[ok] + distance[ok] / snap_speed, 1e-3)
        node = node[ok]
        # fastest link to each node
        order = np.lexsort((cost, node))
        node, cost = node[order], cost[order]
        first = np.r_[True, node[1:] != node[:-1]]
        node, cost = node[first], cost[first]

        # the source is the last, empty row of the matrix: fill it
        m = self.matrix
        source = m.shape[0] - 1
        indptr = m.indptr.copy()
        indptr[-1] = m.nnz + len(node)
        graph = sparse.csr_matrix(
            (np.r_[m.data, cost], np.r_[m.indices, node], indptr), shape=m.shape
        )
        time = dijkstra(graph, directed=True, indices=source, limit=max_travel)
        found = np.flatnonzero(np.isfinite(time[:-1]))
        return found, time[found]

    def _nodes_frame(self, found, time):
        """GeoDataFrame of reached nodes, from their positions"""
        return gpd.GeoDataFrame(
            {"node": self.node_ids[found], "time": time},
            geometry=gpd.points_from_xy(self.xy[found, 0], self.xy[found, 1]),
            crs=self.crs,
        )


class EgressTable:
    """Road times from points (stops, park and ride...) to the road
    nodes within max_egress, to spread with an egress cap.

    The time of a node is the walk from the point to its nearest road
    node (within max_snap, at snap_speed), then the road network. Built
    with one Dijkstra per distinct nearest node, limited to max_egress;
    searches only read it.

    Parameters
    ----------
    road_graph : RoadGraph
    points : GeoSeries | GeoDataFrame
        Points, labelled by their index: `stop_gid` for the stops of a
        Transit, so that the rows of shortest_distance find theirs.
    max_egress : float
        Largest egress time in seconds that searches can use.
    max_snap : float, default 400
        Maximum distance from a point to its node.
    snap_speed : float, default 1.1
        Walking speed in metres per second from a point to its node.
    """

    def __init__(
        self,
        road_graph,
        points,
        max_egress: float,
        max_snap: float = 400,
        snap_speed: float = WALK_SPEED,
        chunk: int = 16,
    ):
        self.road_graph = road_graph
        if isinstance(points, gpd.GeoDataFrame):
            points = points.geometry
        self.max_egress = float(max_egress)
        self.labels = pd.Index(points.index)
        xy = shapely.get_coordinates(points.to_crs(road_graph.crs).values)
        distance, node = road_graph.tree.query(xy, distance_upper_bound=max_snap)
        snap = distance / snap_speed
        ok = np.isfinite(distance) & (snap <= self.max_egress)
        # each point: its node among the distinct nodes (-1 if none) and
        # its walk to it
        nodes, inverse = np.unique(node[ok], return_inverse=True)
        self.point_node = np.full(len(xy), -1)
        self.point_node[ok] = inverse
        self.point_snap = np.where(ok, snap, np.inf)

        # the nodes within max_egress of each distinct node, as sparse rows
        n = road_graph.matrix.shape[0] - 1
        found_parts, time_parts, counts = [], [], []
        for c in range(0, len(nodes), chunk):
            time = dijkstra(
                road_graph.matrix,
                directed=True,
                indices=nodes[c : c + chunk],
                limit=self.max_egress,
            )[:, :n]
            for row in time:
                found = np.flatnonzero(np.isfinite(row))
                found_parts.append(found.astype(np.int32))
                time_parts.append(row[found].astype(np.float32))
                counts.append(len(found))
        self.nodes = np.concatenate(found_parts or [np.zeros(0, np.int32)])
        self.times = np.concatenate(time_parts or [np.zeros(0, np.float32)])
        self.offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)

    @property
    def nbytes(self) -> int:
        return self.nodes.nbytes + self.times.nbytes + self.offsets.nbytes

    def spread(self, labels, times, max_travel, max_egress=None):
        """Best time of the road nodes reached from points (labels) left
        at times (seconds), within max_egress of road and max_travel in
        all: positions of the nodes in the road graph and their times.
        Labels not in the table are ignored."""
        cap = self.max_egress if max_egress is None else float(max_egress)
        if cap > self.max_egress:
            raise ValueError(
                f"max_egress is above the one of the table ({self.max_egress:.0f} s)"
            )
        position = self.labels.get_indexer(labels)
        ok = position >= 0
        position = position[ok]
        start_time = np.asarray(times, dtype=float)[ok]
        node, snap = self.point_node[position], self.point_snap[position]
        ok = (node >= 0) & (snap <= cap) & (start_time + snap <= max_travel)
        node, snap, start_time = node[ok], snap[ok], start_time[ok]

        # rows of the table of each point, one after the other
        first, count = self.offsets[node], np.diff(self.offsets)[node]
        point = np.repeat(np.arange(len(node)), count)
        entry = (
            np.arange(count.sum())
            - np.repeat(np.cumsum(count) - count, count)
            + np.repeat(first, count)
        )
        egress = snap[point] + self.times[entry]
        total = start_time[point] + egress
        keep = (egress <= cap) & (total <= max_travel)

        best = np.full(self.road_graph.matrix.shape[0] - 1, np.inf)
        np.minimum.at(best, self.nodes[entry][keep], total[keep])
        found = np.flatnonzero(np.isfinite(best))
        return found, best[found]
