import itertools
from typing import TYPE_CHECKING

import geopandas as gpd
import pandas as pd
import shapely

from urbantransit.constants import LAST_STOP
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

        # data used for queries
        self.line_cache = None
        self.nodes = None
        self.edges = None
        self.search_results = {}
        # arrival node: lowest timepoint whose transfers were looked for
        self.transferred = {}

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

    def make_edges(self, transfers: pd.DataFrame) -> dict:
        """Init transfer edges from transfers dataframe
        origin -> destination -> origin arrival time, next transfer index"""

        edges = {}

        cols = [
            "line_gid",
            "stop_sequence",
            "to_line_gid",
            "to_stop_sequence",
            "arrival",
            "to_departure",
            "to_timepoint",
        ]
        for row in transfers[cols].itertuples(name=None):
            source = (row[1], row[2])
            target = (row[3], row[4])
            if source not in edges:  # Check if the node is already added
                edges[source] = {}  # If not, create the node
            edges[source][target] = [row[6], row[7]]  # add a connection to its neighbor

        return edges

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

    def parse_transfer(self, target, target_values, timepoint, end_time):
        """Visit transfers and create a list of lines to visit next"""

        line_gid, stop_sequence = target
        departure, indices = target_values

        # impossible transfer as out of timetable
        if timepoint >= len(indices):
            return None

        # impossible transfer as out of max arrival time for search
        target_pos = int(indices[timepoint])
        if departure[target_pos] > end_time:
            return None

        return (line_gid, stop_sequence), target_pos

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
                    if node in self.edges:
                        for target, target_value in self.edges[node].items():
                            new_line = self.parse_transfer(
                                target, target_value, timepoint, end_time
                            )
                            if new_line is not None:
                                results.append(new_line)

            # the rest of the line was scanned with an earlier or equal trip
            if reached:
                break

        return results

    def _shortest_distance(self, sources, max_transfers, end_time):
        # iterate for each transfer round
        for t in range(max_transfers + 1):
            # parse lines independtly and chain their transfers
            transfers = [self.parse_line(line, t, end_time) for line in sources]
            sources = list(itertools.chain(*transfers))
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
        This method builds the relevant subgraph for the requested time window,
        scans valid source nodes near the starting location, and evaluates the
        best itinerary under the transfer limit.
        """

        # Initialize the values of all nodes

        # max_travel is a duration in seconds; the search compares it with
        # absolute times in seconds from Monday 00:00
        end_time = start.to_seconds() + max_travel
        filtered = self.lines.filter_time_range(
            start, start.shift(seconds=max_travel), inclusive="both"
        )
        if filtered.data.empty:
            transitlog.warning("no line runs in the time window")
            return self.empty_results()
        self.line_cache = self.make_line_cache(filtered)
        self.nodes = self.make_nodes(
            filtered.line_stops(geometry=True, stop_names=self.stop_names)
        )
        self.edges = self.make_edges(self.transfers.expand_transfers(filtered.data))

        sources = self.sources(x, y, start, start_distance, speed)
        if not sources:
            transitlog.warning("no departure near the start point in the time window")
            self.line_cache = self.nodes = self.edges = None
            return self.empty_results()

        # node: (timepoint, transfer round) with lowest timepoint
        self.search_results = {}
        # arrival node: lowest timepoint whose transfers were looked for
        self.transferred = {}

        self._shortest_distance(sources, max_transfers, end_time)

        results = self.format_results(start, end_time)

        # format results into dataframe
        self.line_cache = None
        self.nodes = None
        self.edges = None

        return results
