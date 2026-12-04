import copy
import os
import pickle
import tempfile
from array import array
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbantransit.constants import LAST_STOP, WALK_SPEED
from urbantransit.utils.logging import transitlog
from urbantransit.utils.time import DayTime

if TYPE_CHECKING:
    from urbantransit.transit import Lines, Transfers

# Nodes are numbered with integers: a line with n arcs has the n + 1
# consecutive nodes p = 0..n, node p being the from stop of arc p, and node n
# its last stop (stop_sequence LAST_STOP). Each node has a block of K times,
# K being the number of trips of its line; a trip has the same position
# (timepoint) in all blocks of its line.

# departure search keys are node * STEP + time: STEP must be larger than any
# time, in seconds from Monday 00:00
MIN_STEP = 2**21


def _flat_lists(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Values (int64) and lengths of a list Series"""
    arr = pa.array(series, from_pandas=True)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    lengths = pc.fill_null(pc.list_value_length(arr), 0)
    lengths = lengths.to_numpy(zero_copy_only=False).astype("int64")
    values = arr.flatten().to_numpy(zero_copy_only=False).astype("int64")
    return values, lengths


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenation of the ranges [start, start + length)"""
    total = int(lengths.sum())
    first = np.cumsum(lengths) - lengths
    return np.repeat(starts - first, lengths) + np.arange(total, dtype="int64")


class TransitGraph:
    def __init__(
        self,
        lines: "Lines",
        transfers: "Transfers",
        crs: str,
        stop_names: pd.Series | None = None,
    ):
        """stop_names: optional Series of stop names indexed by stop_gid, used
        for the last stop of each line in results"""
        self.crs = crs
        self.lines = lines
        self.transfers = transfers
        self.stop_names = stop_names

        # data used for queries, built once by prepare() on the first query
        self.nodes = None  # node attributes, in node order
        self.step = MIN_STEP
        self.last_node = None  # node -> last node of its line (list)
        self.time_start = None  # node -> start of its times block (list)
        self.time_end = None  # node -> end of its times block (numpy)
        self.arrivals = None  # arrival times (int32 array), unused for node 0
        self.departure_keys = None  # node * step + departure time (numpy int64)
        self.edge_start = None  # node -> first transfer (numpy)
        self.edge_count = None  # node -> number of transfers (list)
        self.edge_targets = None  # transfer -> target node (numpy)
        self.edge_times = None  # transfer -> transfer time in seconds (numpy)

        # search state
        self.search_results = {}  # node: (timepoint, transfer round)
        self.transferred = {}  # node: lowest timepoint whose transfers are known
        self._pending_nodes = []  # nodes reached in this round with transfers
        self._pending_arrivals = []

    # ----------------------------------------------------------------
    # data built once

    def prepare(self):
        """Build the data used by queries, once for the full week timetable:
        node numbering and attributes, departure and arrival times, and
        transfer edges. Queries then only read the nodes they visit, and the
        transfers of the nodes they reach."""
        if self.departure_keys is not None:
            return

        cols = ["line_gid", "stop_sequence", "departure", "travel"]
        arcs = self.lines.data[cols].sort_values(["line_gid", "stop_sequence"])
        line_gid = arcs["line_gid"].to_numpy(dtype="uint64")
        is_first = np.r_[True, line_gid[1:] != line_gid[:-1]]
        line_first_arc = np.flatnonzero(is_first)
        n_arcs = np.diff(np.r_[line_first_arc, len(arcs)])
        n_lines = len(n_arcs)

        # nodes: n + 1 per line
        line_offset = np.r_[0, np.cumsum(n_arcs + 1)[:-1]].astype("int64")
        line_of_arc = np.cumsum(is_first) - 1
        arc_node = line_offset[line_of_arc] + arcs["stop_sequence"].to_numpy("int64")
        n_nodes = int(line_offset[-1] + n_arcs[-1] + 1) if n_lines else 0
        line_of_node = np.repeat(np.arange(n_lines), n_arcs + 1)
        last_node = (line_offset + n_arcs)[line_of_node]

        # times: one block of K values per node
        departure, n_trips = _flat_lists(arcs["departure"])
        travel, _ = _flat_lists(arcs["travel"])
        trips = n_trips[line_first_arc]
        if not np.array_equal(n_trips, trips[line_of_arc]):
            raise ValueError("all arcs of a line must have the same trips")
        node_trips = trips[line_of_node]
        time_start = np.r_[0, np.cumsum(node_trips)[:-1]].astype("int64")
        time_end = time_start + node_trips
        size = int(node_trips.sum())

        max_time = int((departure + travel).max(initial=0))
        self.step = max(MIN_STEP, 2 ** int(max_time + 1).bit_length())

        # departures of arcs, the last node of a line has none: step - 1 keeps
        # the keys sorted without being found before the search end time
        dep = np.full(size, self.step - 1, dtype="int64")
        dep[_ranges(time_start[arc_node], n_trips)] = departure
        keys = np.repeat(np.arange(n_nodes, dtype="int64"), node_trips) * self.step
        # a last key larger than any search key, so that a search never
        # returns a position past the end
        self.departure_keys = np.r_[keys + dep, np.iinfo("int64").max]

        # arrivals of arcs at their to stop, the next node; node 0 has none
        arr = np.zeros(size, dtype="int32")
        arr[_ranges(time_start[arc_node + 1], n_trips)] = departure + travel
        self.arrivals = array("i", arr.tobytes())

        # lists for the scans in Python, arrays for the vectorized steps
        self.last_node = last_node.tolist()
        self.time_start = time_start.tolist()
        self._last_node = last_node
        self._time_start = time_start
        self.time_end = time_end
        self._line_offset = pd.Series(line_offset, index=line_gid[line_first_arc])
        self._n_arcs = pd.Series(n_arcs, index=line_gid[line_first_arc])

        self.nodes = self.make_nodes(
            self.lines.line_stops(geometry=True, stop_names=self.stop_names)
        )
        self.make_edges(self.transfers.data)

    def node_ids(self, line_gid, stop_sequence) -> np.ndarray:
        """Node ids of (line_gid, stop_sequence) pairs, LAST_STOP for the last
        stop of a line; -1 for lines not in the graph."""
        line_gid = np.asarray(line_gid, dtype="uint64")
        seq = np.asarray(stop_sequence, dtype="int64")
        offset = self._line_offset.reindex(line_gid).to_numpy()
        n_arcs = self._n_arcs.reindex(line_gid).to_numpy()
        missing = np.isnan(offset)
        offset = np.nan_to_num(offset).astype("int64")
        n_arcs = np.nan_to_num(n_arcs).astype("int64")
        ids = offset + np.where(seq == LAST_STOP, n_arcs, seq)
        return np.where(missing, -1, ids)

    def make_nodes(self, stops: pd.DataFrame) -> gpd.GeoDataFrame:
        """Node attributes, in node order"""
        cols = [
            "stop_gid",
            "stop_name",
            "route_gid",
            "agency_gid",
            "geometry",
            "line_gid",
            "stop_sequence",
        ]
        df = stops[cols].copy()
        ids = self.node_ids(df["line_gid"], df["stop_sequence"])
        df = df.iloc[np.argsort(ids, kind="stable")]
        if not np.array_equal(np.sort(ids), np.arange(len(self.last_node))):
            raise ValueError("line stops do not match the line arcs")
        df = df.reset_index(drop=True)
        return df.set_geometry("geometry", crs=stops.crs).to_crs(self.crs)

    def make_edges(self, transfers: pd.DataFrame):
        """Transfer edges from the compact transfers dataframe (Transfers.data),
        sorted by source node: from arrival nodes to departure nodes, with
        their transfer time: the walking time (to_walk), at least
        min_transfer."""
        to_line, n_targets = _flat_lists(transfers["to_line_gid"])
        to_seq, _ = _flat_lists(transfers["to_stop_sequence"])
        walk, _ = _flat_lists(transfers["to_walk"])
        source = np.repeat(
            self.node_ids(transfers["line_gid"], transfers["stop_sequence"]),
            n_targets,
        )
        target = self.node_ids(to_line.astype("uint64"), to_seq)
        transfer = np.maximum(walk, self.transfers.min_transfer)
        keep = (source >= 0) & (target >= 0)
        source, target, transfer = source[keep], target[keep], transfer[keep]

        order = np.argsort(source, kind="stable")
        source, target = source[order], target[order]
        self.edge_times = transfer[order]
        nodes = np.arange(len(self.last_node))
        self.edge_start = np.searchsorted(source, nodes, side="left")
        self._edge_count = (
            np.searchsorted(source, nodes, side="right") - self.edge_start
        )
        self.edge_count = self._edge_count.tolist()
        self.edge_targets = target

    # ----------------------------------------------------------------
    # graph traversal

    def departure_time(self, node: int, timepoint: int) -> int:
        """Departure time of trip timepoint at node"""
        key = self.departure_keys[self.time_start[node] + timepoint]
        return int(key) - node * self.step

    def sources(
        self, x: float, y: float, start: DayTime, distance: int, speed: float
    ) -> list:
        """Find source nodes and timepoints for a starting point: the first
        departure after walking from the point, from each node within
        distance. Returns a list of tuples (node, timepoint).

        speed is in CRS units (metres) per second."""

        P = shapely.Point(x, y)
        ids = self.nodes.sindex.query(P, predicate="dwithin", distance=distance)
        ids = np.sort(ids)
        # no departure from the last stop of a line
        ids = ids[ids != self._last_node[ids]]
        walk = self.nodes.geometry.iloc[ids].distance(P).to_numpy() / speed
        # first departure at or after start + walk (departures are integers)
        threshold = np.ceil(start.to_seconds() + walk).astype("int64")
        found = np.searchsorted(self.departure_keys, ids * self.step + threshold)
        ok = found < self.time_end[ids]
        timepoint = found - self._time_start[ids]
        return list(zip(ids[ok].tolist(), timepoint[ok].tolist(), strict=True))

    def empty_results(self) -> gpd.GeoDataFrame:
        """Results without any reached node, with the usual columns"""
        index = pd.MultiIndex.from_arrays([[], []], names=["line_gid", "stop_sequence"])
        cols = ["transfers", "stop_gid", "stop_name", "route_gid", "agency_gid", "time"]
        df = pd.DataFrame({c: [] for c in cols}, index=index)
        return gpd.GeoDataFrame(
            df, geometry=gpd.GeoSeries([], crs=self.crs, index=index)
        )

    def reached_nodes(
        self, max_arrival: int | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nodes of the search results, with their number of transfers and
        time (absolute), reached at or before max_arrival. The time of a node
        is its departure, or its arrival for the last stop of a line."""

        node = np.fromiter(self.search_results.keys(), dtype="int64")
        values = np.array(list(self.search_results.values()), dtype="int64")
        values = values.reshape(-1, 2)
        timepoint, transfers = values[:, 0], values[:, 1]

        pos = self._time_start[node] + timepoint
        is_last = node == self._last_node[node]
        departure = self.departure_keys[pos] - node * self.step
        arrival = np.frombuffer(self.arrivals, dtype="int32")[pos]
        time = np.where(is_last, arrival, departure)

        # drop if arrival after max_arrival
        keep = time <= max_arrival if max_arrival is not None else slice(None)
        self.search_results = {}
        return node[keep], transfers[keep], time[keep]

    def results_frame(
        self, node: np.ndarray, transfers: np.ndarray, time: np.ndarray
    ) -> gpd.GeoDataFrame:
        """Results dataframe of reached nodes, with line_gid and stop_sequence
        index, transfer, time (relative, in seconds) and geometry columns."""
        df = self.nodes.iloc[node]
        df = df.set_index(["line_gid", "stop_sequence"])
        df.insert(0, "transfers", transfers)
        df.insert(5, "time", pd.array(time, dtype="int64[pyarrow]"))
        return df

    def format_results(self, start: DayTime, max_arrival: int) -> gpd.GeoDataFrame:
        """Convert results to a dataframe with line_gid and stop_sequence index,
        transfer, time and geometry columns. The time of a node is its
        departure, or its arrival for the last stop of a line."""
        node, transfers, time = self.reached_nodes(max_arrival)
        return self.results_frame(node, transfers, time - start.to_seconds())

    def is_node_in_path(self, node: int, timepoint: int) -> bool:
        """return True if node is already reached with an earlier or equal trip
        (timepoint), in this round or an earlier one.

        As in trip-based routing (Witt), a later round only needs to visit a
        node again on an earlier trip: it then arrives earlier, with more
        transfers."""

        value = self.search_results.get(node)
        return value is not None and value[0] <= timepoint

    def parse_line(self, line, transfer_round, end_time):
        """Visit a line from its boarding node on trip timepoint, and keep the
        reached nodes whose transfers must be looked for (see
        round_transfers)."""

        start, timepoint = line
        # times only increase along a trip: once it reaches a stop after
        # end_time, the rest of the line is out of the search
        if self.departure_time(start, timepoint) > end_time:
            return

        results = self.search_results
        transferred = self.transferred
        arrivals = self.arrivals
        time_start = self.time_start
        edge_count = self.edge_count

        for node in range(start, self.last_node[start] + 1):
            if node != start:
                arrival = arrivals[time_start[node] + timepoint]
                if arrival > end_time:
                    break

            # node already reached with an earlier or equal trip
            value = results.get(node)
            reached = value is not None and value[0] <= timepoint
            if not reached:
                results[node] = (timepoint, transfer_round)

            # no transfer from the boarding node, to use at least one arc on a
            # line. A node can be reached first as a boarding node: its
            # transfers are then looked for when a later scan rides through it.
            if node != start and edge_count[node]:
                done = transferred.get(node)
                if done is None or timepoint < done:
                    transferred[node] = timepoint
                    self._pending_nodes.append(node)
                    self._pending_arrivals.append(arrival)

            # the rest of the line was scanned with an earlier or equal trip
            if reached:
                break

    def round_transfers(self, end_time: int) -> list:
        """Boardings of the next round: for all transfers of the nodes reached
        in this round, the first departure of the target node at or after the
        arrival + transfer time, if it is before end_time. Keeps the earliest
        trip of each target node."""

        node = np.array(self._pending_nodes, dtype="int64")
        arrival = np.array(self._pending_arrivals, dtype="int64")
        self._pending_nodes, self._pending_arrivals = [], []

        # transfer times are at least min_transfer
        keep = arrival + self.transfers.min_transfer <= end_time
        node, arrival = node[keep], arrival[keep]
        if len(node) == 0:
            return []

        count = self._edge_count[node]
        edges = _ranges(self.edge_start[node], count)
        target = self.edge_targets[edges]
        threshold = np.repeat(arrival, count) + self.edge_times[edges]

        found = np.searchsorted(self.departure_keys, target * self.step + threshold)
        departure = self.departure_keys[found] - target * self.step
        ok = (found < self.time_end[target]) & (departure <= end_time)
        timepoint = found - self._time_start[target]
        return self.earliest_boardings(target[ok], timepoint[ok])

    @staticmethod
    def earliest_boardings(node: np.ndarray, timepoint: np.ndarray) -> list:
        """Keep the earliest trip (timepoint) of each boarding node: a later
        trip from the same node reaches nothing earlier. Returns a list of
        (node, timepoint) sorted by node."""
        # one sort of node and timepoint packed in one integer (both < 2**31)
        key = np.sort((node.astype("int64") << 32) | timepoint.astype("int64"))
        node, timepoint = key >> 32, key & 0xFFFFFFFF
        first = np.r_[True, node[1:] != node[:-1]] if len(node) else node.astype(bool)
        return list(zip(node[first].tolist(), timepoint[first].tolist(), strict=True))

    def _shortest_distance(self, sources, max_transfers, end_time):
        # iterate for each transfer round
        for t in range(max_transfers + 1):
            for line in sources:
                self.parse_line(line, t, end_time)
            if t == max_transfers:
                # transfers of the last round are not used
                self._pending_nodes, self._pending_arrivals = [], []
                break
            sources = self.round_transfers(end_time)
            transitlog.info(f"transfer round {t} : {len(sources)} transfers")

    def shortest_distance(
        self,
        x: float,
        y: float,
        start: DayTime,
        max_travel: int,
        start_distance: int,
        speed: float = WALK_SPEED,
        max_transfers: int = 4,
    ) -> gpd.GeoDataFrame:
        """Compute the shortest reachable path from a start point.

        Parameters
        ----------
        x : float
            X coordinate of the departure point.
        y : float
            Y coordinate of the departure point.
        start : DayTime
            Departure time.
        max_travel : int
            Maximum trip duration in seconds from the start time.
        start_distance : int
            Maximum walking distance from the origin point to reach the network.
        speed : float, default=1.1
            Walking speed in metres per second (CRS units per second), used to
            turn the walking distance to the first stops into time. The default
            is about 4 km/h.
        max_transfers : int, default=4
            Maximum number of transfers allowed during the journey.

        Returns
        -------
        geopandas.GeoDataFrame
            Reachable destinations with geometry, arrival time, and transfer
            information.

        Notes
        -----
        The first query builds the data used by all queries on this graph
        (see prepare), for the full week timetable. Each query then scans
        valid source nodes near the starting location, and evaluates the
        best itinerary under the transfer limit, visiting only the nodes and
        transfers it reaches before start + max_travel.
        """

        self.prepare()
        node, transfers, time = self.search(
            x, y, start, max_travel, start_distance, speed, max_transfers
        )
        if len(node) == 0:
            return self.empty_results()
        return self.results_frame(node, transfers, time)

    def search(
        self,
        x: float,
        y: float,
        start: DayTime,
        max_travel: int,
        start_distance: int,
        speed: float = WALK_SPEED,
        max_transfers: int = 4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Search of shortest_distance, on a prepared graph: reached nodes,
        their number of transfers and their time in seconds from start."""

        # max_travel is a duration in seconds; the search compares it with
        # absolute times in seconds from Monday 00:00
        end_time = start.to_seconds() + max_travel

        sources = self.sources(x, y, start, start_distance, speed)
        if not sources:
            transitlog.warning("no departure near the start point")
            empty = np.zeros(0, dtype="int64")
            return empty, empty, empty

        # node: (timepoint, transfer round) with lowest timepoint
        self.search_results = {}
        # arrival node: lowest timepoint whose transfers were looked for
        self.transferred = {}

        self._shortest_distance(sources, max_transfers, end_time)
        node, transfers, time = self.reached_nodes(end_time)
        return node, transfers, time - start.to_seconds()

    # ----------------------------------------------------------------
    # many origins

    def shortest_distances(
        self,
        origins,
        start: DayTime,
        max_travel: int,
        start_distance: int,
        speed: float = WALK_SPEED,
        max_transfers: int = 4,
        workers: int | None = None,
    ) -> gpd.GeoDataFrame:
        """shortest_distance from many origins, in parallel processes.

        Parameters
        ----------
        origins : list of (x, y) | GeoSeries | GeoDataFrame
            Departure points. Coordinates of (x, y) pairs are in the graph
            CRS; points of a GeoSeries or GeoDataFrame are projected to it.
        start, max_travel, start_distance, speed, max_transfers
            As in shortest_distance, for all origins.
        workers : int | None, optional
            Number of processes. None (default) uses all the CPUs; 1 runs
            the queries in this process.

        Returns
        -------
        geopandas.GeoDataFrame
            The results of shortest_distance for each origin, concatenated,
            with an origin level first in the index: the index label of the
            origin in a GeoSeries or GeoDataFrame, its position in a list.

        Notes
        -----
        Each process receives a copy of the graph data once: about 50 MB for
        a network of the size of Aix-Marseille-Provence. Starting processes
        takes about a second or more, so a few origins are faster with
        workers=1.
        """

        self.prepare()
        labels, xs, ys = self._origin_points(origins)
        params = {
            "start": start,
            "max_travel": max_travel,
            "start_distance": start_distance,
            "speed": speed,
            "max_transfers": max_transfers,
        }

        n = len(xs)
        if workers is None:
            workers = os.cpu_count() or 1
        workers = max(1, min(workers, n))
        if workers == 1:
            parts = [self._search_many(np.arange(n), xs, ys, params)]
        else:
            # a few chunks per process, so that slow origins are spread
            chunks = np.array_split(np.arange(n), min(n, workers * 4))
            tasks = [(c, xs[c], ys[c], params) for c in chunks]
            # processes load the graph from a file: passed as an argument, it
            # would be sent through a pipe to each process in turn, and
            # processes would start one after another
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "graph.pickle")
                with open(path, "wb") as f:
                    pickle.dump(self._worker_copy(), f, protocol=5)
                with ProcessPoolExecutor(
                    max_workers=workers, initializer=_init_worker, initargs=(path,)
                ) as executor:
                    parts = list(executor.map(_search_chunk, tasks))

        origin, node, transfers, time = (
            np.concatenate([p[i] for p in parts]) for i in range(4)
        )
        df = self.results_frame(node, transfers, time)
        index = df.index.to_frame(index=False)
        index.insert(0, "origin", np.asarray(labels, dtype=object)[origin])
        df.index = pd.MultiIndex.from_frame(index)
        return df

    def _origin_points(self, origins) -> tuple[list, np.ndarray, np.ndarray]:
        """Labels and coordinates, in the graph CRS, of origins"""
        if isinstance(origins, gpd.GeoDataFrame):
            origins = origins.geometry
        if isinstance(origins, gpd.GeoSeries):
            if origins.crs is not None:
                origins = origins.to_crs(self.crs)
            return list(origins.index), origins.x.to_numpy(), origins.y.to_numpy()
        xy = np.asarray(origins, dtype=float).reshape(-1, 2)
        return list(range(len(xy))), xy[:, 0], xy[:, 1]

    def _search_many(self, positions, xs, ys, params) -> tuple:
        """Searches from origins: origin position, node, transfers and time of
        all reached nodes"""
        parts = []
        for pos, x, y in zip(positions, xs, ys, strict=True):
            node, transfers, time = self.search(x, y, **params)
            parts.append(
                (np.full(len(node), pos, dtype="int64"), node, transfers, time)
            )
        if not parts:
            empty = np.zeros(0, dtype="int64")
            return empty, empty, empty, empty
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))

    def _worker_copy(self) -> "TransitGraph":
        """Prepared graph with only the data used by searches, to send to the
        processes of shortest_distances"""
        graph = copy.copy(self)
        graph.lines = None
        graph.stop_names = None
        graph.transfers = SimpleNamespace(min_transfer=self.transfers.min_transfer)
        graph.nodes = self.nodes[["geometry"]]
        graph._line_offset = graph._n_arcs = None
        graph.search_results, graph.transferred = {}, {}
        graph._pending_nodes, graph._pending_arrivals = [], []
        return graph


# graph of the current worker process of shortest_distances
_WORKER_GRAPH = None


def _init_worker(path: str):
    """Load the graph of shortest_distances, written by its process"""
    global _WORKER_GRAPH
    with open(path, "rb") as f:
        _WORKER_GRAPH = pickle.load(f)  # noqa: S301 (file written by this package)


def _search_chunk(task) -> tuple:
    positions, xs, ys, params = task
    return _WORKER_GRAPH._search_many(positions, xs, ys, params)
