import itertools
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely

from urbantransit.constants import LAST_STOP
from urbantransit.transit.lines import to_stop_sequence
from urbantransit.utils.logging import transitlog
from urbantransit.utils.time import DayTime

if TYPE_CHECKING:
    from urbantransit.transit import Lines, Transfers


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
        self.line_cache = None
        self.nodes = None
        self.departures = None
        self.arrivals = None
        self.edges = None
        self.search_results = {}
        self.transferred = {}

    def prepare(self):
        """Build the data used by queries, once for the full week timetable:
        last arc of each line, nodes, departure and arrival times of nodes,
        and transfer edges. Queries then only read the nodes and transfers
        they visit."""
        if self.edges is not None:
            return
        self.line_cache = self.make_line_cache(self.lines)
        self.nodes = self.make_nodes(
            self.lines.line_stops(geometry=True, stop_names=self.stop_names)
        )
        self.departures, self.arrivals = self.make_timetables(self.lines.data)
        self.edges = self.make_edges(self.transfers.data)

    def make_line_cache(self, lines: "Lines") -> dict:
        """return the maximum arc stop_sequence of each line"""
        df = lines.data.copy()
        df = df.loc[df.stop_sequence < LAST_STOP]
        df = df.groupby("line_gid")["stop_sequence"].max()
        return df.to_dict()

    def make_nodes(self, stops: pd.DataFrame) -> pd.DataFrame:
        """make nodes"""
        cols = [
            "stop_gid",
            "stop_name",
            "route_gid",
            "agency_gid",
            "time",
            "geometry",
            "line_gid",
            "stop_sequence",
        ]
        df = (
            stops[cols]
            .sort_values(["line_gid", "stop_sequence"])
            .set_index(["line_gid", "stop_sequence"])
            .copy()
        )
        df = df.set_geometry("geometry", crs=stops.crs).to_crs(self.crs)
        return df

    @staticmethod
    def make_timetables(lines: pd.DataFrame) -> tuple[dict, dict]:
        """Departure times of each departure node (line_gid, stop_sequence of
        the arc), and arrival times of each arrival node (line_gid,
        stop_sequence of the arrival stop, see to_stop_sequence), as numpy
        arrays indexed by timepoint (trip position in the line)."""

        def _arrays(keys_line, keys_seq, lists):
            arr = pa.array(lists, from_pandas=True)
            if isinstance(arr, pa.ChunkedArray):
                arr = arr.combine_chunks()
            lengths = pc.fill_null(pc.list_value_length(arr), 0)
            ends = np.cumsum(lengths.to_numpy(zero_copy_only=False))
            values = arr.flatten().to_numpy(zero_copy_only=False).astype("int64")
            views = np.split(values, ends[:-1])
            return dict(zip(zip(keys_line, keys_seq, strict=True), views, strict=True))

        line = lines["line_gid"].tolist()
        departures = _arrays(line, lines["stop_sequence"].tolist(), lines["departure"])
        arrival = lines["departure"].listarray.add(lines["travel"])
        arrivals = _arrays(line, to_stop_sequence(lines).tolist(), arrival)
        return departures, arrivals

    @staticmethod
    def make_edges(transfers: pd.DataFrame) -> dict:
        """Transfer edges from the compact transfers dataframe (Transfers.data):
        arrival node (line_gid, stop_sequence) -> list of departure nodes
        (to_line_gid, to_stop_sequence)."""

        sources = zip(
            transfers["line_gid"].tolist(),
            transfers["stop_sequence"].tolist(),
            strict=True,
        )
        to_lines = pa.array(transfers["to_line_gid"]).to_pylist()
        to_seqs = pa.array(transfers["to_stop_sequence"]).to_pylist()
        return {
            source: list(zip(lines, seqs, strict=True))
            for source, lines, seqs in zip(sources, to_lines, to_seqs, strict=True)
        }

    # ----------------------------------------------------------------
    # graph traversal

    def sources(
        self, x: float, y: float, start: DayTime, distance: int, speed: float
    ) -> list:
        """Find source nodes and timepoints for a starting point
        returns a list of tuples (node id, timepoint).

        speed is in CRS units (metres) per second."""

        P = shapely.Point(x, y)
        ids = self.nodes.sindex.query(P, predicate="dwithin", distance=distance)
        sources = self.nodes.iloc[ids].copy()
        # no departure from the last stop of a line
        sources = sources.loc[
            sources.index.get_level_values("stop_sequence") != LAST_STOP
        ]
        sources["walk"] = sources.geometry.distance(P) / speed
        sources = sources.explode("time").reset_index()

        # find timepoint index of each departure
        sources["timepoint"] = sources.groupby(["line_gid", "stop_sequence"]).cumcount()

        # filter first time
        sources = sources.loc[sources.time >= sources.walk + start.to_seconds()]
        sources = sources.drop_duplicates(["line_gid", "stop_sequence"], keep="first")

        sources = sources.set_index(["line_gid", "stop_sequence"])["timepoint"]
        return list(sources.to_dict().items())

    def empty_results(self) -> gpd.GeoDataFrame:
        """Results without any reached node, with the usual columns"""
        index = pd.MultiIndex.from_arrays([[], []], names=["line_gid", "stop_sequence"])
        cols = ["transfers", "stop_gid", "stop_name", "route_gid", "agency_gid", "time"]
        df = pd.DataFrame({c: [] for c in cols}, index=index)
        return gpd.GeoDataFrame(
            df, geometry=gpd.GeoSeries([], crs=self.crs, index=index)
        )

    def format_results(self, start: DayTime, max_arrival: int) -> gpd.GeoDataFrame:
        """Convert results to a dataframe with line_gid and stop_sequence index,
        transfer, time and geometry columns."""

        df = pd.Series(self.search_results)
        df = pd.DataFrame(
            df.to_list(), columns=["timepoint", "transfers"], index=df.index
        )
        df.index.names = ["line_gid", "stop_sequence"]

        df = pd.merge(
            df,
            self.nodes,
            left_index=True,
            right_index=True,
            how="left",
        )

        df["time"] = df["time"].listarray.get(df["timepoint"])

        # drop if arrival after max_arrival
        if max_arrival is not None:
            df = df.loc[df["time"] <= max_arrival]

        df["time"] = df["time"] - start.to_seconds()
        self.search_results = {}

        return df.set_geometry("geometry", crs=self.crs).drop(columns=["timepoint"])

    def parse_transfer(self, target, threshold, end_time):
        """Visit a transfer: the first departure of the target node at or
        after threshold (arrival + min_transfer). Return the target node and
        the timepoint of this departure, or None if there is none before
        end_time."""

        departure = self.departures[target]
        target_pos = int(departure.searchsorted(threshold))

        # impossible transfer as out of timetable
        if target_pos == len(departure):
            return None

        # impossible transfer as out of max arrival time for search
        if departure[target_pos] > end_time:
            return None

        return target, target_pos

    def is_node_in_path(self, line_gid, index, timepoint):
        """return True if node is already reached with an earlier or equal trip
        (timepoint), in this round or an earlier one.

        As in trip-based routing (Witt), a later round only needs to visit a
        node again on an earlier trip: it then arrives earlier, with more
        transfers."""

        value = self.search_results.get((line_gid, index), None)
        return value is not None and value[0] <= timepoint

    def parse_line(self, line, transfer_round, end_time):
        """Visit lines and create a list of transfers to visit next"""

        # unpack line data
        line_id, start = line[0]
        timepoint = line[1]

        results = []

        # iterate over line stop_sequence from stop to end
        stop_sequences = list(range(start, self.line_cache[line_id] + 1))
        stop_sequences.append(LAST_STOP)

        for index in stop_sequences:
            node = (line_id, index)

            # times only increase along a trip: once it reaches a stop after
            # end_time, the rest of the line is out of the search
            if index == start:
                if self.departures[node][timepoint] > end_time:
                    break
            else:
                arrival = int(self.arrivals[node][timepoint])
                if arrival > end_time:
                    break

            # node already reached with an earlier or equal trip
            reached = self.is_node_in_path(line_id, index, timepoint)
            if not reached:
                self.search_results[node] = (timepoint, transfer_round)

            # no transfer from the boarding node, to use at least one arc on a
            # line. A node can be reached first as a boarding node: its
            # transfers are then looked for when a later scan rides through it.
            if index != start:
                done = self.transferred.get(node)
                if done is None or timepoint < done:
                    self.transferred[node] = timepoint
                    results.extend(self.node_transfers(node, arrival, end_time))

            # the rest of the line was scanned with an earlier or equal trip
            if reached:
                break

        return results

    def node_transfers(self, node, arrival, end_time) -> list:
        """Lines to visit next from an arrival node, reached at arrival time"""
        targets = self.edges.get(node)
        if not targets:
            return []
        threshold = arrival + self.transfers.min_transfer
        results = []
        for target in targets:
            new_line = self.parse_transfer(target, threshold, end_time)
            if new_line is not None:
                results.append(new_line)
        return results

    @staticmethod
    def earliest_boardings(boardings) -> list:
        """Keep the earliest trip (timepoint) of each boarding node: a later
        trip from the same node reaches nothing earlier."""
        best = {}
        for node, timepoint in boardings:
            if timepoint < best.get(node, timepoint + 1):
                best[node] = timepoint
        return list(best.items())

    def _shortest_distance(self, sources, max_transfers, end_time):
        # iterate for each transfer round
        for t in range(max_transfers + 1):
            # parse lines independtly and chain their transfers
            transfers = [self.parse_line(line, t, end_time) for line in sources]
            sources = self.earliest_boardings(itertools.chain(*transfers))
            transitlog.info(f"transfer round {t} : {len(sources)} transfers")

    def shortest_distance(
        self,
        x: float,
        y: float,
        start: DayTime,
        max_travel: int,
        start_distance: int,
        speed: float = 1.1,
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

        # max_travel is a duration in seconds; the search compares it with
        # absolute times in seconds from Monday 00:00
        end_time = start.to_seconds() + max_travel

        sources = self.sources(x, y, start, start_distance, speed)
        if not sources:
            transitlog.warning("no departure near the start point")
            return self.empty_results()

        # node: (timepoint, transfer round) with lowest timepoint
        self.search_results = {}
        # arrival node: lowest timepoint whose transfers were looked for
        self.transferred = {}

        self._shortest_distance(sources, max_transfers, end_time)
        if not self.search_results:
            return self.empty_results()

        return self.format_results(start, end_time)
