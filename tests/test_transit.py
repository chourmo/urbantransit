"""Tests of Transit, Transfers and TransitGraph on the hand-made feed."""

import logging
from array import array

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from conftest import WEEK, YEAR

from urbantransit import DayTime, Transit
from urbantransit.constants import LAST_STOP
from urbantransit.parsers import GTFStoParquet
from urbantransit.transit import Transfers


@pytest.fixture
def transit_dir(feed_dir, tmp_path):
    path = tmp_path / "parquet"
    GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(path)
    return path


def projected(path) -> Transit:
    """Transit with lines and stops in a metric CRS, for distances."""
    transit = Transit.from_directory(path, crs=2154)
    transit.lines.data = transit.lines.data.to_crs(2154)
    transit.stops.data = transit.stops.data.to_crs(2154)
    transit.crs = transit.lines.data.crs
    return transit


def test_filter_box_keeps_routes_crossing_the_window(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    # small window around S3 / B2, inside both route bounding boxes
    transit.filter_box((5.3795, 5.3805, 43.2995, 43.3005))
    assert sorted(transit.agencies.routes()["name"]) == ["A", "B"]
    # window far away: nothing left
    transit = Transit.from_directory(transit_dir, crs=2154)
    transit.filter_box((6.0, 6.1, 44.0, 44.1))
    assert len(transit.lines.data) == 0


def test_filter_time(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    transit.filter_time(DayTime("monday", 8, 20), DayTime("monday", 8, 50))
    departures = np.concatenate(
        [np.asarray(d) for d in transit.lines.data["departure"]]
    )
    assert len(departures) > 0
    assert departures.min() >= 8 * 3600 and departures.max() <= 8 * 3600 + 50 * 60


def test_transfers_roundtrip(transit_dir, tmp_path):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, {3: 50.0, 700: 50.0})
    assert len(transit.transfers.data) > 0

    transit.transfers.to_parquet(transit_dir)
    loaded = Transfers.from_parquet(transit_dir)
    assert (loaded.min_transfer, loaded.max_transfer) == (60, 900)
    assert loaded.dists == {3: 50.0, 700: 50.0}
    assert loaded.speed == 1.1
    assert len(loaded.data) == len(transit.transfers.data)
    assert "to_walk" in loaded.data.columns
    assert transit.transfers.pruned and loaded.pruned

    transit.add_transfers(60, 900, 50.0, prune=False)
    transit.transfers.to_parquet(transit_dir)
    assert not Transfers.from_parquet(transit_dir).pruned


def test_transfer_takes_the_walking_time_or_min_transfer(transit_dir):
    # B2 is about 10 m from S3: about 10 s of walk at 1 m/s, under min_transfer
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0, speed=1.0)
    walks = np.concatenate([np.asarray(w) for w in transit.transfers.data["to_walk"]])
    # 0 s between lines at the same stop, 14 s between S3 and B2
    assert sorted(set(walks.tolist())) == [0, 14]
    # a very slow walk: the S3 / B2 transfer takes hours and never connects,
    # transfers at the same stop remain
    slow = projected(transit_dir)
    slow.add_transfers(60, 900, 50.0, speed=0.001)
    walks = np.concatenate([np.asarray(w) for w in slow.transfers.data["to_walk"]])
    assert set(walks.tolist()) == {0}


def test_shortest_distance_with_a_transfer(transit_dir):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]

    results = transit.graph().shortest_distance(
        s1.x, s1.y, DayTime("tuesday", 7, 55), max_travel=1800, start_distance=100
    )

    stop_ids = transit.stops.data["stop_id"]
    reached = (
        results.assign(stop_id=results["stop_gid"].map(stop_ids))
        .groupby("stop_id")["transfers"]
        .min()
    )
    # line A directly, then line B after a transfer at S3 / B2
    assert reached["S4"] == 0
    assert reached["B4"] == 1
    assert results["time"].max() <= 1800


def test_shortest_path_with_a_transfer(transit_dir):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    stops = transit.stops.data.set_index("stop_id").geometry
    s1, b4 = stops["S1"], stops["B4"]
    graph = transit.graph()
    start = DayTime("tuesday", 7, 55)

    path = graph.shortest_path(s1.x, s1.y, start, 1800, 100, to_x=b4.x + 30, to_y=b4.y)

    # walk to S1, line A, transfer at S3 / B2, line B, walk from B4
    assert path["mode"].tolist() == ["walk", "ride", "transfer", "ride", "walk"]
    assert path["route_name"].tolist()[1::2] == ["A", "B"]
    assert path["from_stop_name"].tolist()[1:] == ["One", "Three", "B Middle", "B End"]
    assert path["to_stop_name"].tolist()[:-1] == ["One", "Three", "B Middle", "B End"]
    assert path["from_stop_gid"].dtype == "uint64[pyarrow]"
    # TB1 leaves B2 at 08:12 and reaches B4 at 08:16, then 30 m at 1.1 m/s
    assert path["departure"].iloc[3] == 17 * 60
    assert path["arrival"].iloc[3] == 21 * 60
    assert path["arrival"].iloc[-1] == 21 * 60 + 28
    # legs follow each other
    assert (path["departure"].iloc[1:].to_numpy() >= path["arrival"].iloc[:-1]).all()
    assert path.crs == graph.crs and path.geometry.notna().all()

    # same arrival at B4 as shortest_distance
    results = graph.shortest_distance(s1.x, s1.y, start, 1800, 100)
    at_b4 = results[results["stop_gid"] == path["to_stop_gid"].iloc[3]]
    assert at_b4["time"].min() == 21 * 60


def test_shortest_path_to_an_unreachable_place(transit_dir):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]
    graph = transit.graph()

    path = graph.shortest_path(
        s1.x, s1.y, DayTime("tuesday", 7, 55), 1800, 100, to_x=0, to_y=0
    )
    assert path.empty and list(path.columns[:-1]) == list(graph.PATH_COLUMNS)


# ------------------------------------------------------------ stop numbering
def test_arcs_are_numbered_by_from_stop(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    for _, seq in transit.lines.data.groupby("line_gid")["stop_sequence"]:
        assert sorted(seq.tolist()) == list(range(len(seq)))


def test_line_stops_include_every_stop(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    stops = transit.lines.line_stops().merge(
        transit.stops.data[["stop_name"]],
        left_on="stop_gid",
        right_index=True,
        suffixes=("_line", ""),
    )
    for _, line in stops.loc[stops["name"] == "A"].groupby("line_gid"):
        line = line.sort_values("stop_sequence")
        assert line["stop_name"].tolist() == ["One", "Two", "Three", "Four"]
        assert line["stop_sequence"].tolist() == [0, 1, 2, LAST_STOP]


def test_line_stops_last_stop(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    names = transit.stops.data["stop_name"]
    stops = transit.lines.line_stops(stop_names=names)
    assert (stops["stop_gid"].map(names) == stops["stop_name"]).all()

    # without names, the last stop has no from stop attribute
    last = transit.lines.line_stops()
    last = last.loc[last["stop_sequence"] == LAST_STOP]
    assert last["stop_name"].isna().all()
    # its time is the arrival of the last arc: 08:15 for TA1, 08:08 for TA2
    times = sorted(t for row in last["time"] for t in row)
    assert 8 * 3600 + 15 * 60 in times and 8 * 3600 + 8 * 60 in times


def test_transfer_at_second_stop_of_a_line(tmp_path):
    from conftest import FILES, write_feed

    # line B crosses line A at S2, the second stop of line A
    stops = (
        FILES["stops.txt"]
        .replace("B1,B South,43.2950,5.3800", "B1,B South,43.2950,5.3750")
        .replace("B2,B Middle,43.3001,5.3801", "B2,B Middle,43.3001,5.3751")
        .replace("B3,B North,43.3050,5.3800", "B3,B North,43.3050,5.3750")
        .replace("B4,B End,43.3100,5.3800", "B4,B End,43.3100,5.3750")
    )
    feed = write_feed(tmp_path / "feed", **{"stops.txt": stops})
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(
        tmp_path / "pq"
    )
    transit = projected(tmp_path / "pq")
    transit.add_transfers(60, 900, 50.0)
    lines = transit.lines.data.drop_duplicates("line_gid").set_index("line_gid")
    names = lines["name"]
    data = transit.transfers.data.explode(["to_line_gid", "to_stop_sequence"])
    data = data.loc[
        (data["line_gid"].map(names) == "A") & (data["to_line_gid"].map(names) == "B")
    ]
    # source: arrival at S2, node 1 of line A; target: B2, node 1 of line B
    assert len(data) > 0
    assert set(data["stop_sequence"]) == {1}
    assert set(data["to_stop_sequence"]) == {1}


def test_transfer_to_second_to_last_stop(tmp_path):
    from conftest import FILES, write_feed

    # B3, the second-to-last stop of B, is moved next to S3 (B2 away from it)
    stops = (
        FILES["stops.txt"]
        .replace("B2,B Middle,43.3001,5.3801", "B2,B Middle,43.2990,5.3800")
        .replace("B3,B North,43.3050,5.3800", "B3,B North,43.3001,5.3801")
    )
    feed = write_feed(tmp_path / "feed", **{"stops.txt": stops})
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(
        tmp_path / "pq"
    )
    transit = projected(tmp_path / "pq")
    transit.add_transfers(60, 900, 50.0)
    lines = transit.lines.data.drop_duplicates("line_gid").set_index("line_gid")
    names = lines["name"]
    data = transit.transfers.data.explode(["to_line_gid", "to_stop_sequence"])
    data = data.loc[
        (data["line_gid"].map(names) == "A") & (data["to_line_gid"].map(names) == "B")
    ]
    # A arrives at S3 (node 2) and boards B at B3, its second-to-last stop
    assert set(zip(data["stop_sequence"], data["to_stop_sequence"], strict=True)) == {
        (2, 2)
    }


def test_old_lines_numbering_is_upgraded(transit_dir):
    from urbantransit.transit.lines import upgrade_sequence

    transit = Transit.from_directory(transit_dir, crs=2154)
    data = transit.lines.data
    old = data.copy()
    last = (
        data.groupby("line_gid")["stop_sequence"].transform("max")
        == data["stop_sequence"]
    )
    old.loc[last, "stop_sequence"] = LAST_STOP
    upgraded = upgrade_sequence(old)
    assert upgraded["stop_sequence"].tolist() == data["stop_sequence"].tolist()
    assert upgraded["stop_sequence"].dtype == data["stop_sequence"].dtype


def test_old_transfers_file_is_rejected(transit_dir):
    import json

    import pyarrow.parquet as pq

    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    transit.transfers.to_parquet(transit_dir)

    path = transit_dir / Transfers.FILE
    table = pq.read_table(path)
    meta = dict(table.schema.metadata)
    params = json.loads(meta[b"urbantransit_transfers"])
    del params["format"]
    meta[b"urbantransit_transfers"] = json.dumps(params).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)

    with pytest.raises(RuntimeError, match="older urbantransit"):
        Transfers.from_parquet(transit_dir)


def test_shortest_distance_without_service(transit_dir):
    """No line runs in the time window: empty results, no error."""
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]
    results = transit.graph().shortest_distance(
        s1.x, s1.y, DayTime("tuesday", 3, 0), max_travel=1800, start_distance=100
    )
    assert len(results) == 0


def test_shortest_distance_far_from_network(transit_dir):
    """Lines run, but no stop is within walking distance: empty results."""
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]
    results = transit.graph().shortest_distance(
        s1.x + 50_000,
        s1.y,
        DayTime("tuesday", 7, 55),
        max_travel=1800,
        start_distance=100,
    )
    assert len(results) == 0
    assert {"transfers", "stop_gid", "time"} <= set(results.columns)


def test_drop_by_time_matches_a_brute_force_check():
    rng = np.random.default_rng(0)
    n_arcs, n_pairs, max_wait = 40, 400, 300

    def random_lists():
        # unsorted lists of various lengths, some empty
        return pd.Series(
            [list(rng.integers(0, 20_000, rng.integers(0, 12))) for _ in range(n_arcs)],
            dtype=pd.ArrowDtype(pa.list_(pa.uint32())),
        )

    arrivals, departures = random_lists(), random_lists()
    pairs = pd.DataFrame(
        {
            "_row": rng.integers(0, n_arcs, n_pairs),
            "to__row": rng.integers(0, n_arcs, n_pairs),
            # transfer time of each pair
            "_transfer": rng.integers(0, 1_000, n_pairs),
        }
    )
    expected = [
        any(0 <= d - (a + tr) <= max_wait for a in arrivals[s] for d in departures[t])
        for s, t, tr in zip(
            pairs["_row"], pairs["to__row"], pairs["_transfer"], strict=True
        )
    ]
    for chunk_size in (7, 4_000_000):
        kept = Transfers._drop_by_time(
            pairs, arrivals, departures, max_wait, chunk_size=chunk_size
        )
        assert list(pairs.index.isin(kept.index)) == expected


def test_later_round_can_reach_a_node_on_an_earlier_trip():
    from urbantransit.graph import TransitGraph

    graph = TransitGraph(lines=None, transfers=None, crs="EPSG:2154")
    # node 2 reached in round 0 on trip 5
    graph.search_results = {2: (5, 0)}
    # a later round on trip 3 arrives earlier: the node must be visited again
    assert not graph.is_node_in_path(2, 3)
    # same or later trip: nothing to gain
    assert graph.is_node_in_path(2, 5)
    assert graph.is_node_in_path(2, 7)
    assert not graph.is_node_in_path(3, 7)


def hand_made_graph():
    """Line L: nodes 0, 1 and its last stop 2, one trip. Line M: node 3 and
    its last stop 4, two trips. A transfer from node 1 (stop 1 of L) to
    node 3."""
    from types import SimpleNamespace

    from urbantransit.graph import MIN_STEP, TransitGraph

    graph = TransitGraph(
        lines=None, transfers=SimpleNamespace(min_transfer=60), crs="EPSG:2154"
    )
    graph.step = MIN_STEP
    last = MIN_STEP - 1  # no departure from a last stop
    departures = [[0], [110], [last], [150, 400], [last, last]]
    arrivals = [[0], [100], [200], [0, 0], [180, 430]]
    trips = np.array([len(d) for d in departures])
    time_start = np.r_[0, np.cumsum(trips)[:-1]]
    keys = [n * MIN_STEP + t for n, d in enumerate(departures) for t in d]
    graph.departure_keys = np.array(keys + [np.iinfo("int64").max], dtype="int64")
    graph.arrivals = array("i", [t for a in arrivals for t in a])
    graph.last_node, graph._last_node = [2, 2, 2, 4, 4], np.array([2, 2, 2, 4, 4])
    graph.time_start, graph._time_start = time_start.tolist(), time_start
    graph.time_end = time_start + trips
    graph.edge_start = np.array([0, 0, 1, 1, 1])
    graph._edge_count = np.array([0, 1, 0, 0, 0])
    graph.edge_count = graph._edge_count.tolist()
    graph.edge_targets = np.array([3])
    graph.edge_times = np.array([60])
    return graph


def test_transfers_of_a_boarding_node_are_used_by_a_later_scan():
    graph = hand_made_graph()

    # boarded at node 1 first: no transfer from the boarding node
    graph.parse_line((1, 0), 0, end_time=1000)
    assert graph.round_transfers(end_time=1000) == []
    # boarded at node 0 on the same trip: node 1 is already reached, but its
    # transfers must be looked for. Arrival 100 + 60: M's trip 1 (400)
    graph.parse_line((0, 0), 0, end_time=1000)
    assert graph.round_transfers(end_time=1000) == [(3, 1)]


def test_transfer_waits_for_the_walk():
    graph = hand_made_graph()
    # a 300 s walk from node 1 (arrival 100): M's trip 0 (150) is missed, and
    # trip 1 (400) is caught
    graph.edge_times = np.array([300])
    graph.parse_line((0, 0), 0, end_time=1000)
    assert graph.round_transfers(end_time=1000) == [(3, 1)]
    graph = hand_made_graph()
    # a short transfer catches trip 0
    graph.edge_times = np.array([50])
    graph.parse_line((0, 0), 0, end_time=1000)
    assert graph.round_transfers(end_time=1000) == [(3, 0)]


def test_transfers_to_one_node_keep_the_lowest_threshold():
    from urbantransit.graph import NO_THRESHOLD

    # two transfers from node 1 (arrival 100) to node 3: a 300 s walk misses
    # M's trip 0 (150), a 50 s walk catches it. Searches keep the lowest
    # threshold of a target node, paths keep all transfers: same boardings
    for track in (False, True):
        graph = hand_made_graph()
        graph.edge_start = np.array([0, 0, 2, 2, 2])
        graph._edge_count = np.array([0, 2, 0, 0, 0])
        graph.edge_count = graph._edge_count.tolist()
        graph.edge_targets = np.array([3, 3])
        graph.edge_times = np.array([300, 50])
        graph._track = track
        graph.parse_line((0, 0), 0, end_time=1000)
        assert graph.round_transfers(end_time=1000) == [(3, 0)]
        if not track:
            # no threshold is kept for the next round
            assert (graph._best_threshold == NO_THRESHOLD).all()


def test_scan_lines_of_a_round():
    graph = hand_made_graph()
    # both lines in one call, as parse_line one after the other
    graph.scan_lines([(0, 0), (3, 1)], 0, end_time=1000)
    assert graph.search_results == {
        0: (0, 0, 0),
        1: (0, 0, 0),
        2: (0, 0, 0),
        3: (1, 0, 3),
        4: (1, 0, 3),
    }


def test_drop_duplicated_lines_keeps_the_order_of_a_stable_sort():
    rng = np.random.default_rng(0)
    n = 2000
    pairs = pd.DataFrame(
        {
            "line_gid": pd.array(
                rng.integers(0, 3, n).astype("uint64") * 2**62, dtype="uint64[pyarrow]"
            ),
            "stop_sequence": pd.array(rng.integers(0, 4, n), dtype="uint32[pyarrow]"),
            "to_line_gid": pd.array(rng.integers(0, 5, n), dtype="uint64[pyarrow]"),
            # many equal distances
            "distance": rng.integers(0, 3, n) * 1.5,
            "to_stop_sequence": pd.array(
                rng.integers(0, 3, n), dtype="uint32[pyarrow]"
            ),
            "row": np.arange(n),
        },
        index=rng.permutation(n),
    )
    cols = ["line_gid", "stop_sequence", "to_line_gid"]

    def expected(df):
        df = df.sort_values(cols + ["distance", "to_stop_sequence"], kind="stable")
        return df.drop_duplicates(subset=cols, keep="first")

    result = Transfers._drop_duplicated_lines(pairs)
    pd.testing.assert_frame_equal(result, expected(pairs))
    # missing values: sorted last, as pandas
    pairs.loc[pairs.index[::7], "distance"] = np.nan
    result = Transfers._drop_duplicated_lines(pairs)
    pd.testing.assert_frame_equal(result, expected(pairs))
    empty = pairs.iloc[0:0]
    pd.testing.assert_frame_equal(Transfers._drop_duplicated_lines(empty), empty)


def two_transfers_to_one_stop(walk_from_1):
    """hand_made_graph with transfers from L's node 1 (arrival 100) and last
    node 2 (arrival 200) to M's node 3 (departures 150 and 400)"""
    graph = hand_made_graph()
    graph.edge_start = np.array([0, 0, 1, 2, 2])
    graph._edge_count = np.array([0, 1, 1, 0, 0])
    graph.edge_count = graph._edge_count.tolist()
    graph.edge_targets = np.array([3, 3])
    graph.edge_times = np.array([walk_from_1, 60])
    return graph


def test_transfer_boarding_the_same_trip_later_is_dominated():
    # from node 1: 100 + 60 misses M's trip 0 (150), as from node 2: riding
    # on to node 2 boards the same trip 1
    graph = two_transfers_to_one_stop(60)
    assert graph.dominated_edges().tolist() == [True, False]
    graph.keep_edges(~graph.dominated_edges())
    assert graph.edge_count == [0, 0, 1, 0, 0]
    assert graph.edge_targets.tolist() == [3]


def test_transfer_boarding_an_earlier_trip_is_kept():
    # from node 1: 100 + 50 catches M's trip 0 (150), missed from node 2
    graph = two_transfers_to_one_stop(50)
    assert graph.dominated_edges().tolist() == [False, False]


def test_pruned_transfers_give_the_same_results(transit_dir):
    from urbantransit.graph import TransitGraph

    transit = projected(transit_dir)
    # within 1 km, every stop has transfers to the other line
    transit.add_transfers(60, 3600, 1000.0, prune=False)
    full = transit.transfers
    transit.add_transfers(60, 3600, 1000.0)
    pruned = transit.transfers
    n_targets = full.data["to_line_gid"].list.len().sum()
    assert pruned.data["to_line_gid"].list.len().sum() < n_targets

    graphs = [
        TransitGraph(transit.lines, full, transit.crs, prune_transfers=False),
        TransitGraph(transit.lines, full, transit.crs),
        TransitGraph(transit.lines, pruned, transit.crs),
    ]
    for graph in graphs:
        graph.prepare()
    # prepare drops the same transfers as add_transfers
    assert len(graphs[1].edge_targets) == len(graphs[2].edge_targets)
    assert len(graphs[1].edge_targets) < len(graphs[0].edge_targets)

    stops = transit.stops.data.set_index("stop_id").geometry
    for stop in ["S1", "B1"]:
        for hour in [7, 8, 12]:
            args = dict(
                x=stops[stop].x,
                y=stops[stop].y,
                start=DayTime("tuesday", hour, 0),
                max_travel=7200,
                start_distance=100,
            )
            expected = graphs[0].shortest_distance(**args)
            for graph in graphs[1:]:
                pd.testing.assert_frame_equal(graph.shortest_distance(**args), expected)


def test_transfers_without_some_targets(transit_dir):
    transit = projected(transit_dir)
    transit.add_transfers(60, 3600, 1000.0, prune=False)
    transfers = transit.transfers
    lengths = transfers.data["to_line_gid"].list.len().to_numpy()
    offsets = np.r_[0, np.cumsum(lengths)]
    # drop all targets of the first row, and the first target of a later row
    # with two targets or more
    row = 1 + int(np.flatnonzero(lengths[1:] >= 2)[0])
    drop = np.zeros(lengths.sum(), dtype=bool)
    drop[: lengths[0]] = True
    drop[offsets[row]] = True
    result = transfers.without(drop)

    assert len(result.data) == len(transfers.data) - 1
    kept = result.data.iloc[row - 1]
    before = transfers.data.iloc[row]
    assert (kept["line_gid"], kept["stop_sequence"]) == (
        before["line_gid"],
        before["stop_sequence"],
    )
    for col in ["to_line_gid", "to_stop_sequence", "to_walk"]:
        assert list(kept[col]) == list(before[col])[1:]
        assert result.data[col].dtype == transfers.data[col].dtype


def test_line_scan_stops_after_the_end_time():
    graph = hand_made_graph()
    # L arrives at node 1 at 100 and at its last stop at 200
    graph.parse_line((0, 0), 0, end_time=150)
    assert sorted(graph.search_results) == [0, 1]
    # no departure of M before the end time
    assert graph.round_transfers(end_time=150) == []


def test_shortest_distance_across_the_end_of_the_week(transit_dir):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]
    graph = transit.graph()
    # the search window goes past sunday midnight: no error, no service
    results = graph.shortest_distance(
        s1.x, s1.y, DayTime("sunday", 23, 30), max_travel=3600, start_distance=100
    )
    assert len(results) == 0
    # the same graph answers another query
    results = graph.shortest_distance(
        s1.x, s1.y, DayTime("tuesday", 7, 55), max_travel=1800, start_distance=100
    )
    assert len(results) > 0


def test_earliest_boardings_keeps_the_earliest_trip_of_each_node():
    from urbantransit.graph import TransitGraph

    nodes = np.array([7, 3, 7, 7])
    timepoints = np.array([5, 1, 3, 4])
    assert TransitGraph.earliest_boardings(nodes, timepoints) == [(3, 1), (7, 3)]


@pytest.mark.parametrize("workers", [1, 2])
def test_shortest_distances_match_single_queries(transit_dir, workers):
    import geopandas as gpd

    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    graph = transit.graph()
    stops = transit.stops.data.set_index("stop_id").geometry
    origins = gpd.GeoSeries(
        [stops["S1"], stops["B1"], stops["S4"]], index=["a", "b", "c"], crs=stops.crs
    )
    args = dict(start=DayTime("tuesday", 7, 55), max_travel=1800, start_distance=100)

    many = graph.shortest_distances(origins, workers=workers, **args)
    assert len(many) > 0
    assert many.index.names == ["origin", "line_gid", "stop_sequence"]
    assert list(many.columns) == [
        "transfers", "stop_gid", "stop_name", "route_gid", "agency_gid", "time",
        "geometry",
    ]  # fmt: skip
    for label, point in origins.items():
        single = graph.shortest_distance(point.x, point.y, **args)
        got = many.xs(label, level="origin") if label in many.index else many.iloc[0:0]
        assert len(got) == len(single)
        if len(single):
            pd.testing.assert_frame_equal(
                got.sort_index().drop(columns="geometry"),
                single.sort_index().drop(columns="geometry"),
                check_dtype=False,
            )

    # (x, y) pairs: origins are numbered
    pairs = [(p.x, p.y) for p in origins]
    numbered = graph.shortest_distances(pairs, workers=1, **args)
    assert set(numbered.index.get_level_values("origin")) <= {0, 1, 2}
    assert len(numbered) == len(many)


@pytest.mark.parametrize("workers", [1, 2])
def test_origins_without_departure_are_warned(transit_dir, workers, caplog):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]
    far = [(s1.x, s1.y), (s1.x + 50_000, s1.y)]
    with caplog.at_level(logging.WARNING, logger="urbantransit"):
        transit.graph().shortest_distances(
            far,
            start=DayTime("tuesday", 7, 55),
            max_travel=1800,
            start_distance=100,
            workers=workers,
        )
    assert "no departure near the start point" in caplog.text


def test_graph_refuses_departures_out_of_time_order(transit_dir):
    """Files of urbantransit before 0.6.0 stored departures out of time
    order: searches by bisection would miss departures."""
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    lines = transit.lines.data
    # reverse the runs of every arc: the k-th values stay the same run
    for col in ["departure", "travel"]:
        lines[col] = pd.Series(
            [list(reversed(v)) for v in lines[col]], index=lines.index
        ).astype(lines[col].dtype)

    with pytest.raises(ValueError, match="not in time order"):
        transit.graph().prepare()


def stop_point(transit, stop_id):
    """Geometry of a stop, from its GTFS stop_id."""
    stops = transit.stops.data
    return stops.loc[stops["stop_id"] == stop_id].geometry.iloc[0]


def test_clusters_group_close_stops(transit_dir):
    transit = projected(transit_dir)

    # S3 (line A) and B2 (line B) are about 10 m apart, other stops are
    # 400 m or more from any stop: one cluster of two routes
    clusters = transit.clusters(50, 2)
    assert len(clusters) == 1
    assert clusters.crs == transit.crs
    assert list(clusters.columns) == ["geometry", "cluster_size"]
    assert clusters["cluster_size"].tolist() == [2]
    polygon = clusters.geometry.iloc[0]
    assert polygon.contains(stop_point(transit, "S3"))
    assert polygon.contains(stop_point(transit, "B2"))
    assert not polygon.contains(stop_point(transit, "S1"))

    # within 1 km, all stops are in one cluster, still of two routes
    wide = transit.clusters(1000, 2)
    assert wide["cluster_size"].tolist() == [2]
    assert all(wide.geometry.iloc[0].contains(p) for p in transit.stops.data.geometry)


def test_clusters_need_min_samples(transit_dir):
    transit = projected(transit_dir)
    # no group of three stops within 50 m
    clusters = transit.clusters(50, 3)
    assert clusters.empty


def test_clusters_count_every_route_of_a_stop(tmp_path):
    from conftest import FILES, write_feed

    # line B stops at S3 instead of B2: S3 is served by routes A and B
    stop_times = (
        FILES["stop_times.txt"]
        .replace("TB1,08:12:00,08:12:00,B2,2", "TB1,08:12:00,08:12:00,S3,2")
        .replace("TB2,08:42:00,08:42:00,B2,2", "TB2,08:42:00,08:42:00,S3,2")
    )
    feed = write_feed(tmp_path / "feed", **{"stop_times.txt": stop_times})
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(
        tmp_path / "pq"
    )
    transit = projected(tmp_path / "pq")

    clusters = transit.clusters(50, 1)
    at_s3 = clusters.loc[clusters.contains(stop_point(transit, "S3"))]
    assert at_s3["cluster_size"].tolist() == [2]


# ----------------------------------------------------------------------
# stop_statistics

H = 3600
D = 24 * H


def statistics_of(transit_dir, times, cutoff_hour=None):
    """stop_statistics of one stop served by one route at the given times."""
    transit = Transit.from_directory(transit_dir, crs=2154)
    ls = transit.lines.line_stops()
    row = ls.iloc[[0]][["stop_gid", "route_gid", "direction_id"]].copy()
    row["time"] = [times]
    transit.lines.line_stops = lambda *args, **kwargs: row
    stats = transit.stop_statistics(cutoff_hour=cutoff_hour)
    return stats.set_index("day")[["min", "max", "nb", "amplitude"]]


def test_stop_statistics_by_calendar_day(transit_dir):
    times = [D + 6 * H, D + 22 * H, 2 * D + 1 * H]
    stats = statistics_of(transit_dir, times)
    assert stats.loc["tuesday"].tolist() == ["06:00", "22:00", 2, 16 * 60]
    assert stats.loc["wednesday"].tolist() == ["01:00", "01:00", 1, 0]


def test_stop_statistics_cutoff_moves_the_night_to_the_day_before(transit_dir):
    times = [D + 6 * H, D + 22 * H, 2 * D + 1 * H]
    stats = statistics_of(transit_dir, times, cutoff_hour=4)
    assert list(stats.index) == ["tuesday"]
    assert stats.loc["tuesday"].tolist() == ["06:00", "01:00", 3, 19 * 60]


def test_stop_statistics_keeps_a_day_with_only_night_passages(transit_dir):
    stats = statistics_of(transit_dir, [2 * D + 1 * H, 2 * D + 2 * H], cutoff_hour=4)
    assert stats.loc["tuesday"].tolist() == ["01:00", "02:00", 2, 60]


def test_stop_statistics_wraps_the_end_of_the_week(transit_dir):
    # 25:00 on Sunday is Monday at 01:00 in calendar days
    stats = statistics_of(transit_dir, [6 * D + 23 * H, 7 * D + 1 * H])
    assert stats.loc["sunday"].tolist() == ["23:00", "23:00", 1, 0]
    assert stats.loc["monday"].tolist() == ["01:00", "01:00", 1, 0]
    # with a cutoff, it is the end of Sunday, and Monday 01:00 is Sunday too
    stats = statistics_of(transit_dir, [6 * D + 23 * H, 7 * D + 1 * H, H], 4)
    assert list(stats.index) == ["sunday"]
    assert stats.loc["sunday"].tolist() == ["23:00", "01:00", 3, 2 * 60]


def test_stop_statistics_counts_every_passage(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    passages = transit.lines.line_stops()["time"].map(len).sum()
    for cutoff in (None, 0, 4, 23):
        stats = transit.stop_statistics(cutoff_hour=cutoff)
        assert stats["nb"].sum() == passages
        assert stats["amplitude"].between(0, 24 * 60 - 1).all()
        assert {"geometry", "stop_name", "name", "agency_name"} <= set(stats.columns)


@pytest.mark.parametrize(
    ("cutoff", "error"),
    [(24, ValueError), (-1, ValueError), (True, TypeError), (3.0, TypeError)],
)
def test_stop_statistics_rejects_a_wrong_cutoff(transit_dir, cutoff, error):
    with pytest.raises(error):
        Transit.from_directory(transit_dir, crs=2154).stop_statistics(
            cutoff_hour=cutoff
        )


# ----------------------------------------------------------------------
# route_statistics

ROUTE_COLUMNS = ["min", "max", "nb", "amplitude", "headway_mean", "duration_mean"]


def route_rows(stats, name, day="monday"):
    """Rows of the patterns of a route on a day, by first departure."""
    rows = stats.loc[(stats["name"] == name) & (stats["day"] == day)]
    return rows.sort_values("min")


def test_route_statistics_per_pattern_and_day(transit_dir):
    stats = Transit.from_directory(transit_dir, crs=2154).route_statistics()
    # 3 patterns (TA1 + TA3, TA2, B) every day
    assert len(stats) == 3 * 7
    assert stats.index.nunique() == 3
    a = route_rows(stats, "A")
    assert a[ROUTE_COLUMNS].astype(object).values.tolist() == [
        ["08:00", "08:30", 2, 30, 30.0, 15.0],
        ["08:02", "08:02", 1, 0, pd.NA, 6.0],
    ]
    b = route_rows(stats, "B").iloc[0]
    assert b[ROUTE_COLUMNS].tolist() == ["08:10", "08:40", 2, 30, 30.0, 6.0]
    assert b["headway_median"] == b["headway_max"] == 30.0
    assert b["duration_min"] == b["duration_max"] == 6.0
    assert (stats["nb_stops"] == 4).all()


def test_route_statistics_geometry_and_length(transit_dir):
    stats = Transit.from_directory(transit_dir, crs=2154).route_statistics()
    assert stats.crs == Transit.from_directory(transit_dir, crs=2154).lines.data.crs
    assert (stats.geom_type == "LineString").all()
    # S1 to S4: 0.015 degree of longitude at 43.3 degrees north, about 1.2 km
    a = route_rows(stats, "A").iloc[0]
    assert a["length"] == pytest.approx(1216, rel=0.02)


def test_route_statistics_after_midnight(tmp_path):
    from conftest import FILES, write_feed

    # TA3 runs at 25:30, after midnight
    stop_times = (
        FILES["stop_times.txt"]
        .replace("TA3,08:30:00,08:30:00", "TA3,25:30:00,25:30:00")
        .replace("TA3,08:35:00,08:35:00", "TA3,25:35:00,25:35:00")
        .replace("TA3,08:40:00,08:40:00", "TA3,25:40:00,25:40:00")
        .replace("TA3,08:45:00,08:45:00", "TA3,25:45:00,25:45:00")
    )
    feed = write_feed(tmp_path / "feed", **{"stop_times.txt": stop_times})
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(
        tmp_path / "pq"
    )
    transit = Transit.from_directory(tmp_path / "pq", crs=2154)

    # calendar days: Monday has the night trip of Sunday, then TA1
    a = route_rows(transit.route_statistics(), "A").iloc[0]
    assert a[["min", "max", "nb", "amplitude"]].tolist() == ["01:30", "08:00", 2, 390]

    # service days from 04:00: TA1, then the night trip of Monday
    a = route_rows(transit.route_statistics(cutoff_hour=4), "A").iloc[0]
    assert a[["min", "max", "nb", "amplitude"]].tolist() == ["08:00", "01:30", 2, 1050]
    assert a["headway_mean"] == 1050.0


def test_route_statistics_counts_every_trip(transit_dir):
    transit = Transit.from_directory(transit_dir, crs=2154)
    trips = 5 * 7
    for cutoff in (None, 4, 23):
        assert transit.route_statistics(cutoff_hour=cutoff)["nb"].sum() == trips
    with pytest.raises(ValueError):
        transit.route_statistics(cutoff_hour=24)


# ----------------------------------------------------------------------
# reverse_lines and merged route_statistics

REVERSE_TRIPS = """TR1,08:20:00,08:20:00,S4,1
TR1,08:25:00,08:25:00,S3,2
TR1,08:30:00,08:30:00,S2,3
TR1,08:35:00,08:35:00,S1,4
TR2,09:20:00,09:20:00,S4,1
TR2,09:25:00,09:25:00,S3,2
TR2,09:30:00,09:30:00,S2,3
TR2,09:35:00,09:35:00,S1,4
"""


def reverse_transit(tmp_path, reverse_trips=REVERSE_TRIPS) -> Transit:
    """Test feed with two trips of line A in direction 1, from S4 to S1."""
    from conftest import FILES, write_feed

    trips = FILES["trips.txt"] + "RA,WK,TR1,1,1\nRA,WK,TR2,1,1\n"
    stop_times = FILES["stop_times.txt"] + reverse_trips
    feed = write_feed(
        tmp_path / "feed", **{"trips.txt": trips, "stop_times.txt": stop_times}
    )
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(
        tmp_path / "pq"
    )
    return Transit.from_directory(tmp_path / "pq", crs=2154)


def pattern_of(transit, trip_departure, direction=0):
    """line_gid of the pattern with a departure at the given minute on Monday."""
    first = transit.lines.data.sort_values("stop_sequence").drop_duplicates("line_gid")
    first = first.loc[first["direction_id"] == direction]
    for gid, times in zip(first["line_gid"], first["departure"], strict=True):
        if trip_departure in list(times):
            return gid
    raise KeyError(trip_departure)


def test_reverse_lines_pair_the_pattern_with_similar_trips(tmp_path):
    transit = reverse_transit(tmp_path)
    pairs = transit.reverse_lines()
    # TA1 + TA3 (14 trips a week) and TR1 + TR2 (14), not TA2 (7)
    assert len(pairs) == 1
    pair = pairs.to_dict("records")[0]
    assert pair["line_gid"] == pattern_of(transit, 8 * H)
    assert pair["reverse_line_gid"] == pattern_of(transit, 8 * H + 20 * 60, 1)
    assert pair["distance"] == 0
    assert [pair["trips"], pair["reverse_trips"]] == [14, 14]
    assert [pair["nb_stops"], pair["reverse_nb_stops"]] == [4, 4]


def test_reverse_lines_limits(tmp_path):
    # the reverse trips skip S2: one stop less
    skip = "\n".join(line for line in REVERSE_TRIPS.splitlines() if ",S2," not in line)
    transit = reverse_transit(tmp_path, skip + "\n")
    assert len(transit.reverse_lines()) == 1
    assert len(transit.reverse_lines(max_stop_difference=0)) == 0
    assert len(transit.reverse_lines(max_distance=1)) == 0
    with pytest.raises(ValueError):
        transit.reverse_lines(min_trips_ratio=2)


def test_route_statistics_merge_directions(tmp_path):
    transit = reverse_transit(tmp_path)
    stats = transit.route_statistics()
    merged = transit.route_statistics(merge_directions=True)
    assert merged["nb"].sum() == stats["nb"].sum() == 7 * 7
    # 4 patterns, 3 rows a day once the pair is merged
    assert len(stats) == 4 * 7 and len(merged) == 3 * 7

    forward = pattern_of(transit, 8 * H)
    reverse = pattern_of(transit, 8 * H + 20 * 60, 1)
    row = merged.loc[merged["day"] == "monday"].loc[forward]
    assert row["reverse_line_gid"] == reverse
    assert pd.isna(row["direction_id"])
    assert row[["min", "max", "nb", "amplitude"]].tolist() == [
        "08:00",
        "09:20",
        4,
        80,
    ]
    # headways: 30 minutes in direction 0, 60 in direction 1
    assert row["headway_mean"] == 45.0
    # durations: 15 minutes twice, then 15 minutes twice
    assert row["duration_mean"] == 15.0
    assert row["nb_stops"] == 4

    alone = merged.loc[merged["reverse_line_gid"].isna()]
    assert set(alone["direction_id"]) == {0}
    assert alone.index.nunique() == 2


def test_route_statistics_reverse_line_gid_per_direction(tmp_path):
    transit = reverse_transit(tmp_path)
    forward = pattern_of(transit, 8 * H)
    reverse = pattern_of(transit, 8 * H + 20 * 60, 1)

    # without pairs, no column and reverse_lines is not called
    called = []
    reverse_lines = transit.reverse_lines
    transit.reverse_lines = lambda *args, **kwargs: called.append(1)
    assert "reverse_line_gid" not in transit.route_statistics().columns
    assert called == []
    transit.reverse_lines = reverse_lines

    for stats in (
        transit.route_statistics(pairs=transit.reverse_lines()),
        # pairs stored in lines by add_reverse_lines
        (transit.add_reverse_lines(), transit.route_statistics())[1],
    ):
        # one row per pattern and day, each keeping its direction
        assert len(stats) == 4 * 7
        assert list(stats.columns[:3]) == [
            "route_gid",
            "direction_id",
            "reverse_line_gid",
        ]
        gids = stats.index.to_numpy("uint64")
        values = stats["reverse_line_gid"]
        assert set(values[gids == forward]) == {reverse}
        assert set(values[gids == reverse]) == {forward}
        assert values[(gids != forward) & (gids != reverse)].isna().all()
        assert set(stats.loc[gids == forward, "direction_id"]) == {0}
        assert set(stats.loc[gids == reverse, "direction_id"]) == {1}
        assert stats["direction_id"].notna().all()


def test_reverse_lines_prefers_the_same_number_of_stops(tmp_path):
    from conftest import FILES, write_feed

    # without TA2, line A in direction 0 is TA1 + TA3: 14 trips, 4 stops.
    # Direction 1: TR1 alone (7 trips, 4 stops) and TR3 + TR4, which skip S2
    # (14 trips, 3 stops, about 50 m away by nearest stops)
    def keep(text):
        return "".join(line + "\n" for line in text.splitlines() if "TA2" not in line)

    full = "".join(line + "\n" for line in REVERSE_TRIPS.splitlines()[:4])
    skip = "".join(
        line.replace("TR1", trip).replace("08:", hour) + "\n"
        for trip, hour in (("TR3", "06:"), ("TR4", "07:"))
        for line in REVERSE_TRIPS.splitlines()[:4]
        if ",S2," not in line
    )
    trips = keep(FILES["trips.txt"]) + "RA,WK,TR1,1,1\nRA,WK,TR3,1,1\nRA,WK,TR4,1,1\n"
    stop_times = keep(FILES["stop_times.txt"]) + full + skip
    feed = write_feed(
        tmp_path / "feed", **{"trips.txt": trips, "stop_times.txt": stop_times}
    )
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(
        tmp_path / "pq"
    )
    transit = Transit.from_directory(tmp_path / "pq", crs=2154)
    forward = pattern_of(transit, 8 * H)
    same_stops = pattern_of(transit, 8 * H + 20 * 60, 1)
    assert pattern_of(transit, 7 * H + 20 * 60, 1) != same_stops

    # TR3 + TR4 is closer in trips (ratio 1 against 0.5) and within 200 m,
    # but TR1 has the same number of stops
    pairs = transit.reverse_lines(max_distance=200).to_dict("records")
    assert [(p["line_gid"], p["reverse_line_gid"]) for p in pairs] == [
        (forward, same_stops)
    ]


def test_add_reverse_lines_is_stored_and_saved(tmp_path):
    transit = reverse_transit(tmp_path)
    pairs = transit.add_reverse_lines()
    forward = pattern_of(transit, 8 * H)
    reverse = pattern_of(transit, 8 * H + 20 * 60, 1)
    assert pairs[["line_gid", "reverse_line_gid"]].values.tolist() == [
        [forward, reverse]
    ]

    # gids are compared as numpy uint64: pandas can not compare a Python
    # integer above 2**63 with a uint64 Arrow column
    data = transit.lines.data
    gids = data["line_gid"].to_numpy("uint64")
    values = data["reverse_line_gid"]
    # every arc of a pattern has the value
    assert set(values[gids == forward]) == {reverse}
    assert set(values[gids == reverse]) == {forward}
    assert values[(gids != forward) & (gids != reverse)].isna().all()
    # line stops carry it, to match stops of reverse patterns
    stops = transit.lines.line_stops()
    on_reverse = stops["line_gid"].to_numpy("uint64") == reverse
    assert set(stops.loc[on_reverse, "reverse_line_gid"]) == {forward}

    # saved and read back, then used by route_statistics
    (tmp_path / "saved").mkdir()
    transit.to_parquet(tmp_path / "saved")
    loaded = Transit.from_directory(tmp_path / "saved", crs=2154)
    loaded_gids = loaded.lines.data["line_gid"].to_numpy("uint64")
    assert set(loaded.lines.data["reverse_line_gid"][loaded_gids == forward]) == {
        reverse
    }
    called = []
    loaded.reverse_lines = lambda *args, **kwargs: called.append(1)
    merged = loaded.route_statistics(merge_directions=True)
    assert not called
    assert merged["reverse_line_gid"].notna().sum() == 7

    # called again: replaced, not duplicated
    transit.add_reverse_lines(max_distance=1e-3, max_stop_difference=0)
    assert list(transit.lines.data.columns).count("reverse_line_gid") == 1
    assert transit.lines.data["reverse_line_gid"].notna().sum() > 0


def test_stored_reverse_lines_without_the_reverse_pattern(tmp_path):
    transit = reverse_transit(tmp_path)
    transit.add_reverse_lines()
    reverse = pattern_of(transit, 8 * H + 20 * 60, 1)
    data = transit.lines.data
    transit.lines.data = data.loc[data["line_gid"].to_numpy("uint64") != reverse]
    merged = transit.route_statistics(merge_directions=True)
    assert merged["reverse_line_gid"].isna().all()
