import copy
import logging
import os
import pickle
import tempfile
from array import array
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from types import SimpleNamespace
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbantransit.constants import LAST_STOP, WALK_SPEED
from urbantransit.utils.time import DayTime

logger = logging.getLogger(__name__)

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
# no transfer threshold of a node, in round_transfers
NO_THRESHOLD = np.iinfo("int64").max
# dtype of result times
TIME_DTYPE = pd.ArrowDtype(pa.int64())


def _flat_lists(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Values (int64) and lengths of a list Series"""
    arr = pa.array(series, from_pandas=True)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    lengths = pc.fill_null(pc.list_value_length(arr), 0)
    lengths = lengths.to_numpy(zero_copy_only=False).astype("int64")
    values = arr.flatten().to_numpy(zero_copy_only=False).astype("int64")
    return values, lengths


def _unsorted_lists(values: np.ndarray, lengths: np.ndarray) -> int:
    """Number of lists (flat values and lengths) not sorted in ascending
    order"""
    decrease = np.flatnonzero(np.diff(values) < 0) + 1
    # a decrease at the first value of a list is between two lists
    list_start = np.cumsum(lengths) - lengths
    inside = decrease[~np.isin(decrease, list_start)]
    return len(np.unique(np.searchsorted(list_start, inside, side="right")))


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
        prune_transfers: bool = True,
    ):
        """prune_transfers: drop the transfer edges that no search needs (see
        dominated_edges) when the graph is prepared, unless transfers are
        already pruned (add_transfers with prune=True).

        stop_names: optional Series of stop names indexed by stop_gid, used
        for the last stop of each line in results"""
        self.crs = crs
        self.lines = lines
        self.transfers = transfers
        self.stop_names = stop_names
        self.prune_transfers = prune_transfers

        # data used for queries, built once by prepare() on the first query
        self.nodes = None  # node attributes, in node order
        self.step = MIN_STEP
        self.last_node = None  # node -> last node of its line (list)
        self.time_start = None  # node -> start of its times block (list)
        self.time_end = None  # node -> end of its times block (numpy)
        self.arrivals = None  # arrival times (int32 array), unused for node 0
        self.departure_keys = None  # node * step + departure time (numpy int64)
        self._departures = None  # departure times (int64 array), built lazily
        self._results_template = None  # nodes as results, built lazily
        self._best_threshold = None  # node -> lowest transfer threshold
        self._node_points = None  # node geometries (numpy), built lazily
        self.edge_start = None  # node -> first transfer (numpy)
        self.edge_count = None  # node -> number of transfers (list)
        self.edge_targets = None  # transfer -> target node (numpy)
        self.edge_times = None  # transfer -> transfer time in seconds (numpy)
        self._edge_flat = None  # transfer -> position in Transfers.data lists

        # search state
        self.search_results = {}  # node: (timepoint, transfer round)
        self.transferred = {}  # node: lowest timepoint whose transfers are known
        # nodes reached in this round with transfers, and their arrival
        self._pending_nodes = array("q")
        self._pending_arrivals = array("q")
        # path tracking (shortest_path): scan (timepoint, boarding node) of the
        # pending nodes, and the source of each boarding:
        # (round, node, timepoint) -> (arrival node, its timepoint, its boarding)
        self._track = False
        self._pending_scans = []
        self.boarding_sources = {}
        # lazily built for path legs
        self._arc_geometries = None
        self._arc_info = None
        self._empty_path = None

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
        # searches find the first departure at or after a time by bisection:
        # the departures of each arc must be sorted
        unsorted = _unsorted_lists(departure, n_trips)
        if unsorted:
            raise ValueError(
                f"departures of {unsorted} arcs are not in time order: the "
                "searches would miss departures. Convert the feed again with "
                "this version of urbantransit (versions before 0.6.0 did not "
                "sort them)."
            )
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
        if self.prune_transfers and not getattr(self.transfers, "pruned", False):
            dominated = self.dominated_edges()
            self.keep_edges(~dominated)
            logger.info(f"{dominated.sum()} dominated transfers dropped")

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
        # position of each edge in the flat target lists of transfers
        self._edge_flat = np.flatnonzero(keep)[order]
        self._set_edges(source[order], target[order], transfer[order])

    def _set_edges(self, source, target, transfer):
        """Edge arrays from edges sorted by source node"""
        self.edge_times = transfer
        nodes = np.arange(len(self.last_node))
        self.edge_start = np.searchsorted(source, nodes, side="left")
        self._edge_count = (
            np.searchsorted(source, nodes, side="right") - self.edge_start
        )
        self.edge_count = self._edge_count.tolist()
        self.edge_targets = target

    def keep_edges(self, keep: np.ndarray):
        """Keep the transfer edges where keep (boolean, in edge order) is True"""
        source = np.repeat(np.arange(len(self.last_node)), self._edge_count)
        if self._edge_flat is not None:
            self._edge_flat = self._edge_flat[keep]
        self._set_edges(source[keep], self.edge_targets[keep], self.edge_times[keep])

    def dominated_edges(self) -> np.ndarray:
        """Transfer edges that no search needs, as a boolean array in edge
        order.

        An edge from the node of line L at stop i to the node of line M at
        stop j is dominated if, for every trip of L, an edge from a later
        stop of L (i' > i) to an earlier or equal stop of M (j' <= j)
        boards an earlier or equal trip of M. A search that rides the trip
        of L past i also rides it to i' (or reaches i' with an earlier
        trip), and the dominating edge reaches every node of M that the
        dominated one reaches, as early and with as many transfers. Searches
        give the same results without dominated edges; paths may transfer
        at a later stop, for the same arrival.

        A dominated edge is dominated by an edge that is not (the edge from
        the latest stop of a chain of dominated edges): all dominated edges
        can be dropped together."""
        n_edges = len(self.edge_targets)
        dominated = np.zeros(n_edges, dtype=bool)
        if n_edges < 2:
            return dominated
        n_nodes = len(self.last_node)
        source = np.repeat(np.arange(n_nodes, dtype="int64"), self._edge_count)
        target = self.edge_targets.astype("int64")
        arrivals = np.frombuffer(self.arrivals, dtype="int32").astype("int64")
        start, end = self._time_start, self.time_end

        # edges of a pair of lines (a line is numbered by its last node),
        # sorted by source node
        group = self._last_node[source] * n_nodes + self._last_node[target]
        order = np.argsort(group, kind="stable")
        new_group = np.r_[True, group[order][1:] != group[order][:-1]]
        # a group has an edge to compare if its targets do not increase with
        # its sources (an edge to an earlier or equal stop from a later stop)
        dst = target[order]
        not_after = np.r_[False, (dst[1:] <= dst[:-1]) & ~new_group[1:]]
        first = np.flatnonzero(new_group)
        compared = np.logical_or.reduceat(not_after, first)
        bounds = np.r_[first, len(order)]
        for i in np.flatnonzero(compared):
            edges = order[bounds[i] : bounds[i + 1]]
            src, dst = source[edges], target[edges]
            # later[a, b]: edge b leaves from a later stop to an earlier or
            # equal stop than edge a
            later = (src[None, :] > src[:, None]) & (dst[None, :] <= dst[:, None])
            if not later.any():
                continue
            # trip of M boarded with each edge, for every trip of L (the
            # nodes of L have the same trips): the number of trips of M if
            # none
            n_trips = end[src[0]] - start[src[0]]
            pos = start[src][:, None] + np.arange(n_trips)
            threshold = arrivals[pos] + self.edge_times[edges][:, None]
            found = np.searchsorted(
                self.departure_keys, dst[:, None] * self.step + threshold
            )
            trips = np.minimum(found, end[dst][:, None]) - start[dst][:, None]
            # earliest trip boarded by a later edge, for each edge and trip
            no_trip = np.iinfo("int64").max
            best = np.where(later[:, :, None], trips[None, :, :], no_trip).min(axis=1)
            dominated[edges] = (best <= trips).all(axis=1)
        return dominated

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
        if self._node_points is None:
            self._node_points = np.asarray(self.nodes.geometry.array)
        walk = shapely.distance(self._node_points[ids], P) / speed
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
        values = np.fromiter(
            chain.from_iterable(self.search_results.values()),
            dtype="int64",
            count=3 * len(self.search_results),
        ).reshape(-1, 3)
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
        if self._results_template is None:
            # nodes with the index and columns of results, built once
            df = self.nodes.set_index(["line_gid", "stop_sequence"])
            df.insert(0, "transfers", np.zeros(len(df), dtype="int64"))
            df.insert(5, "time", pd.array(np.zeros(len(df)), dtype=TIME_DTYPE))
            self._results_template = df
        df = self._results_template.iloc[node]
        df["transfers"] = np.asarray(transfers, dtype="int64")
        df["time"] = pd.array(np.asarray(time, dtype="int64"), dtype=TIME_DTYPE)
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
        self.scan_lines((line,), transfer_round, end_time)

    def _departure_times(self):
        """Departure times of all positions, without the node keys, as an
        array read by the scans: a scan reads one value at a time, faster
        from an array than from a numpy array."""
        if self._departures is None:
            trips = self.time_end - self._time_start
            node = np.repeat(np.arange(len(trips), dtype="int64"), trips)
            departures = self.departure_keys[:-1] - node * self.step
            self._departures = array("q", departures.astype("int64").tobytes())
        return self._departures

    def scan_lines(self, lines, transfer_round, end_time):
        """Visit lines, each from its boarding node on trip timepoint (see
        parse_line), in the order of lines.

        All arcs of a line have the same trips: the times of a node are the
        block after those of the previous node, of the same size, and the
        times of a trip are one block size apart along the line."""

        results = self.search_results
        get = results.get
        transferred = self.transferred
        track = self._track
        arrivals = self.arrivals
        departures = self._departure_times()
        time_start = self.time_start
        last_node = self.last_node
        edge_count = self.edge_count
        pending_nodes = self._pending_nodes
        pending_arrivals = self._pending_arrivals
        pending_scans = self._pending_scans

        for start, timepoint in lines:
            pos = time_start[start] + timepoint
            # times only increase along a trip: once it reaches a stop after
            # end_time, the rest of the line is out of the search
            if departures[pos] > end_time:
                continue

            # the boarding node: already reached with an earlier or equal
            # trip, the rest of the line was scanned with it
            value = get(start)
            if value is not None and value[0] <= timepoint:
                continue
            results[start] = (timepoint, transfer_round, start)

            # no transfer from the boarding node, to use at least one arc on a
            # line. A node can be reached first as a boarding node: its
            # transfers are then looked for when a later scan rides through it.
            last = last_node[start]
            if last == start:
                continue
            size = time_start[start + 1] - time_start[start]
            for node in range(start + 1, last + 1):
                pos += size
                arrival = arrivals[pos]
                if arrival > end_time:
                    break

                # node already reached with an earlier or equal trip
                value = get(node)
                reached = value is not None and value[0] <= timepoint
                if not reached:
                    results[node] = (timepoint, transfer_round, start)

                if edge_count[node]:
                    done = transferred.get(node)
                    if done is None or timepoint < done:
                        transferred[node] = timepoint
                        pending_nodes.append(node)
                        pending_arrivals.append(arrival)
                        if track:
                            pending_scans.append((timepoint, start))

                # the rest of the line was scanned with an earlier or equal trip
                if reached:
                    break

    def round_transfers(self, end_time: int, next_round: int = 1) -> list:
        """Boardings of the next round: for all transfers of the nodes reached
        in this round, the first departure of the target node at or after the
        arrival + transfer time, if it is before end_time. Keeps the earliest
        trip of each target node. When tracking paths, records the source of
        each boarding in boarding_sources, for round next_round."""

        node = np.frombuffer(self._pending_nodes, dtype="int64")
        arrival = np.frombuffer(self._pending_arrivals, dtype="int64")
        scans = np.array(self._pending_scans, dtype="int64").reshape(-1, 2)
        self._pending_nodes, self._pending_arrivals = array("q"), array("q")
        self._pending_scans = []

        # transfer times are at least min_transfer
        keep = arrival + self.transfers.min_transfer <= end_time
        node, arrival = node[keep], arrival[keep]
        if self._track:
            scans = scans[keep]
        if len(node) == 0:
            return []

        count = self._edge_count[node]
        edges = _ranges(self.edge_start[node], count)
        target = self.edge_targets[edges]
        threshold = np.repeat(arrival, count) + self.edge_times[edges]
        if not self._track:
            # the earliest boarding of a target node is the first departure
            # after its lowest threshold: search once per target node, sorted
            # by node as earliest_boardings returns them. Paths keep all
            # transfers, to record the source of each boarding.
            target, threshold = self._lowest_thresholds(target, threshold)

        found = np.searchsorted(self.departure_keys, target * self.step + threshold)
        departure = self.departure_keys[found] - target * self.step
        ok = (found < self.time_end[target]) & (departure <= end_time)
        timepoint = found - self._time_start[target]
        if self._track:
            source = np.repeat(np.arange(len(node)), count)[ok]
            self._record_sources(
                next_round, target[ok], timepoint[ok], node[source], scans[source]
            )
            return self.earliest_boardings(target[ok], timepoint[ok])
        return list(zip(target[ok].tolist(), timepoint[ok].tolist(), strict=True))

    def _lowest_thresholds(self, target: np.ndarray, threshold: np.ndarray) -> tuple:
        """Lowest threshold of each target node, sorted by node, without a
        sort: in an array of all nodes, kept without thresholds between
        calls."""
        best = self._best_threshold
        if best is None or len(best) != len(self.last_node):
            best = np.full(len(self.last_node), NO_THRESHOLD, dtype="int64")
            self._best_threshold = best
        np.minimum.at(best, target, threshold)
        target = np.flatnonzero(best != NO_THRESHOLD)
        threshold = best[target]
        best[target] = NO_THRESHOLD
        return target, threshold

    def _record_sources(self, next_round, target, timepoint, source, scans):
        """Source of the earliest trip of each boarding node: the arrival node,
        and the timepoint and boarding node of its scan"""
        if not len(target):
            return
        key = (target.astype("int64") << 32) | timepoint.astype("int64")
        order = np.argsort(key, kind="stable")
        sorted_target = target[order]
        first = order[np.r_[True, sorted_target[1:] != sorted_target[:-1]]]
        for i in first.tolist():
            self.boarding_sources[(next_round, int(target[i]), int(timepoint[i]))] = (
                int(source[i]),
                int(scans[i, 0]),
                int(scans[i, 1]),
            )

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
            self.scan_lines(sources, t, end_time)
            if t == max_transfers:
                # transfers of the last round are not used
                self._pending_nodes, self._pending_arrivals = array("q"), array("q")
                self._pending_scans = []
                break
            sources = self.round_transfers(end_time, t + 1)
            logger.info(f"transfer round {t} : {len(sources)} transfers")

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
            logger.warning("no departure near the start point")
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
    # paths

    # columns of a path, with their dtypes
    PATH_COLUMNS = {
        "mode": "string[pyarrow]",
        "from_stop_gid": "uint64[pyarrow]",
        "from_stop_name": "string[pyarrow]",
        "to_stop_gid": "uint64[pyarrow]",
        "to_stop_name": "string[pyarrow]",
        "line_gid": "uint64[pyarrow]",
        "route_gid": "uint64[pyarrow]",
        "route_name": "string[pyarrow]",
        "route_type": "uint16[pyarrow]",
        "headsign": "string[pyarrow]",
        "departure": "int64[pyarrow]",
        "arrival": "int64[pyarrow]",
        "wait": "int64[pyarrow]",
        "distance": "double[pyarrow]",
    }

    def shortest_path(
        self,
        x: float,
        y: float,
        start: DayTime,
        max_travel: int,
        start_distance: int,
        to_x: float,
        to_y: float,
        end_distance: int | None = None,
        speed: float = WALK_SPEED,
        max_transfers: int = 4,
    ) -> gpd.GeoDataFrame:
        """Fastest path from a start point to a destination point: walk to a
        first stop, rides on lines, transfers, and walk to the destination.

        Parameters
        ----------
        x, y : float
            Departure point, in the graph CRS.
        start : DayTime
            Departure time.
        max_travel : int
            Maximum trip duration in seconds, walks included.
        start_distance : int
            Maximum walking distance from the departure point to a first stop.
        to_x, to_y : float
            Destination point, in the graph CRS.
        end_distance : int | None, optional
            Maximum walking distance from the last stop to the destination,
            start_distance if None.
        speed : float, default=1.1
            Walking speed in metres (CRS units) per second, for the first and
            last walks. Transfers use the speed given to add_transfers.
        max_transfers : int, default=4
            Maximum number of transfers.

        Returns
        -------
        geopandas.GeoDataFrame
            One row per leg, in order, with its mode (walk, ride or transfer),
            stops, line and route of rides, departure and arrival in seconds
            from start, wait before a ride, walking distance and geometry.
            Empty if the destination can not be reached within max_travel.

        Notes
        -----
        The path is the earliest arrival at the destination, with the fewest
        transfers among equal arrivals. It ends at a stop reached on a line:
        a stop only reached by a transfer walk is not a last stop. A
        destination closer to walk to than any path is not detected.
        """

        self.prepare()
        end_distance = start_distance if end_distance is None else end_distance
        end_time = start.to_seconds() + max_travel

        sources = self.sources(x, y, start, start_distance, speed)
        if not sources:
            return self.empty_path()

        self.search_results, self.transferred = {}, {}
        self.boarding_sources = {}
        self._track = True
        try:
            self._shortest_distance(sources, max_transfers, end_time)
        finally:
            self._track = False
            self._pending_scans = []
        results, self.search_results = self.search_results, {}

        best = self._path_end(results, to_x, to_y, end_distance, speed, end_time)
        if best is None:
            return self.empty_path()
        rides = self._path_rides(results, best)
        legs = self._path_legs(rides, (x, y), (to_x, to_y), start, speed)
        self.boarding_sources = {}
        return legs

    def empty_path(self) -> gpd.GeoDataFrame:
        """Path without any leg, with the usual columns"""
        if self._empty_path is None:
            self._empty_path = self._legs_frame([])
        return self._empty_path.copy()

    def _path_end(self, results, to_x, to_y, distance, speed, end_time):
        """Last node of the fastest path: the node reached on a line with the
        earliest arrival plus walk to the destination, then the fewest
        transfers. None if none is within distance and end_time."""
        point = shapely.Point(to_x, to_y)
        ids = self.nodes.sindex.query(point, predicate="dwithin", distance=distance)
        best = None
        for node in ids.tolist():
            value = results.get(node)
            # a boarding node is not reached on a line
            if value is None or value[2] == node:
                continue
            timepoint, transfer_round, _ = value
            arrival = self.arrivals[self.time_start[node] + timepoint]
            walk = self.nodes.geometry.iloc[node].distance(point) / speed
            total = arrival + int(np.ceil(walk))
            if total <= end_time and (
                best is None or (total, transfer_round) < best[0]
            ):
                best = ((total, transfer_round), node)
        return None if best is None else best[1]

    def _path_rides(self, results, node) -> list:
        """Rides (boarding node, alighting node, timepoint) of the path to an
        alighting node, from the first one"""
        timepoint, transfer_round, boarding = results[node]
        rides = [(boarding, node, timepoint)]
        while transfer_round > 0:
            key = (transfer_round, boarding, timepoint)
            source, timepoint, boarding = self.boarding_sources[key]
            rides.append((boarding, source, timepoint))
            transfer_round -= 1
        return rides[::-1]

    def _transfer_time(self, source: int, target: int) -> int:
        """Transfer time of the edge from source to target"""
        start = int(self.edge_start[source])
        targets = self.edge_targets[start : start + self.edge_count[source]]
        return int(self.edge_times[start + int(np.flatnonzero(targets == target)[0])])

    def _ride_geometry(self, line_gid, first_arc: int, last_arc: int):
        """Geometry of the arcs first_arc..last_arc of a line, in the graph CRS"""
        if self._arc_geometries is None:
            arcs = self.lines.data[["line_gid", "stop_sequence", "geometry"]]
            arcs = arcs.set_geometry("geometry")
            if arcs.crs is not None:
                arcs = arcs.to_crs(self.crs)
            self._arc_geometries = arcs.set_index(["line_gid", "stop_sequence"])
        arcs = self._arc_geometries.loc[line_gid].geometry
        parts = arcs.loc[first_arc:last_arc].to_numpy()
        return shapely.line_merge(shapely.MultiLineString(list(parts)))

    def _path_legs(self, rides, origin, destination, start, speed):
        """Legs dataframe of a path"""
        t0 = start.to_seconds()
        nodes = self.nodes
        info = self._line_info()
        legs = []

        def stop(node):
            row = nodes.iloc[node]
            return row["stop_gid"], row["stop_name"], row.geometry

        def walk_leg(mode, a, b, departure, duration, from_stop=None, to_stop=None):
            pa_, pb = shapely.Point(a), shapely.Point(b)
            leg = dict.fromkeys(self.PATH_COLUMNS)
            leg.update(mode=mode, departure=departure, arrival=departure + duration)
            leg["distance"] = pa_.distance(pb)
            if from_stop is not None:
                leg["from_stop_gid"], leg["from_stop_name"] = from_stop[:2]
            if to_stop is not None:
                leg["to_stop_gid"], leg["to_stop_name"] = to_stop[:2]
            leg["geometry"] = shapely.LineString([pa_, pb])
            return leg

        previous_arrival = 0
        previous_node = None
        for boarding, alighting, timepoint in rides:
            board, alight = stop(boarding), stop(alighting)
            if previous_node is None:
                walk = board[2].distance(shapely.Point(origin)) / speed
                legs.append(
                    walk_leg(
                        "walk", origin, board[2].coords[0], 0, int(np.ceil(walk)),
                        to_stop=board,
                    )
                )  # fmt: skip
            else:
                transfer = self._transfer_time(previous_node, boarding)
                legs.append(
                    walk_leg(
                        "transfer", stop(previous_node)[2].coords[0],
                        board[2].coords[0], previous_arrival, transfer,
                        from_stop=stop(previous_node), to_stop=board,
                    )
                )  # fmt: skip
            previous_arrival = legs[-1]["arrival"]

            line_gid = nodes.iloc[boarding]["line_gid"]
            first_arc = int(nodes.iloc[boarding]["stop_sequence"])
            last_arc = first_arc + (alighting - boarding) - 1
            departure = self.departure_time(boarding, timepoint) - t0
            arrival = self.arrivals[self.time_start[alighting] + timepoint] - t0
            leg = dict.fromkeys(self.PATH_COLUMNS)
            leg.update(
                mode="ride",
                from_stop_gid=board[0],
                from_stop_name=board[1],
                to_stop_gid=alight[0],
                to_stop_name=alight[1],
                line_gid=line_gid,
                departure=departure,
                arrival=arrival,
                wait=departure - previous_arrival,
                geometry=self._ride_geometry(line_gid, first_arc, last_arc),
            )
            leg.update(info.get((line_gid, first_arc), {}))
            legs.append(leg)
            previous_arrival, previous_node = arrival, alighting

        alight = stop(previous_node)
        walk = alight[2].distance(shapely.Point(destination)) / speed
        legs.append(
            walk_leg(
                "walk", alight[2].coords[0], destination, previous_arrival,
                int(np.ceil(walk)), from_stop=alight,
            )
        )  # fmt: skip

        return self._legs_frame(legs)

    def _legs_frame(self, legs: list) -> gpd.GeoDataFrame:
        """GeoDataFrame of legs (dicts), with the path dtypes"""
        df = pd.DataFrame(
            {
                c: pd.array([leg.get(c) for leg in legs], dtype=dtype)
                for c, dtype in self.PATH_COLUMNS.items()
            }
        )
        geometry = gpd.GeoSeries([leg["geometry"] for leg in legs], crs=self.crs)
        df = gpd.GeoDataFrame(df, geometry=geometry)
        df.index.name = "leg"
        return df

    def _line_info(self) -> dict:
        """Route attributes of each arc: (line_gid, stop_sequence) -> dict"""
        if self._arc_info is None:
            cols = ["route_gid", "name", "route_type", "headsign"]
            arcs = self.lines.data
            cols = [c for c in cols if c in arcs.columns]
            df = arcs[["line_gid", "stop_sequence"] + cols]
            df = df.rename(columns={"name": "route_name"})
            # Python values, None for missing values: as DataFrame.to_dict,
            # several times faster
            values = {c: pa.array(df[c]).to_pylist() for c in df.columns}
            keys = zip(values.pop("line_gid"), values.pop("stop_sequence"), strict=True)
            names = list(values)
            rows = zip(*values.values(), strict=True) if names else [()] * len(df)
            self._arc_info = {
                key: dict(zip(names, row, strict=True))
                for key, row in zip(keys, rows, strict=True)
            }
        return self._arc_info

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
            # the messages of the processes are not seen here
            unreached = n - len(np.unique(np.concatenate([p[0] for p in parts])))
            if unreached:
                logger.warning(
                    f"no departure near the start point: {unreached} origins"
                )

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
        graph._results_template = None
        graph._edge_flat = None
        graph._best_threshold = None
        graph._node_points = None
        graph._line_offset = graph._n_arcs = None
        graph.search_results, graph.transferred = {}, {}
        graph._pending_nodes, graph._pending_arrivals = array("q"), array("q")
        graph._pending_scans, graph.boarding_sources = [], {}
        graph._track = False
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
