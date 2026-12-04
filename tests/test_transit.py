"""Tests of Transit, Transfers and TransitGraph on the hand-made feed."""

import numpy as np
import pytest
from conftest import WEEK, YEAR

from urbantransit import DayTime, Transit
from urbantransit.parsers import GTFStoParquet
from urbantransit.transit import Transfers


@pytest.fixture
def transit_dir(feed_dir, tmp_path):
    path = tmp_path / "parquet"
    GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(path)
    return path


def projected(path) -> Transit:
    """Transit with lines and stops in a metric CRS, for distances."""
    transit = Transit.from_directory(path)
    transit.lines.data = transit.lines.data.to_crs(2154)
    transit.stops.data = transit.stops.data.to_crs(2154)
    transit.crs = transit.lines.data.crs
    return transit


def test_filter_box_keeps_routes_crossing_the_window(transit_dir):
    transit = Transit.from_directory(transit_dir)
    # small window around S3 / B2, inside both route bounding boxes
    transit.filter_box((5.3795, 5.3805, 43.2995, 43.3005))
    assert sorted(transit.agencies.routes()["name"]) == ["A", "B"]
    # window far away: nothing left
    transit = Transit.from_directory(transit_dir)
    transit.filter_box((6.0, 6.1, 44.0, 44.1))
    assert len(transit.lines.data) == 0


def test_filter_time(transit_dir):
    transit = Transit.from_directory(transit_dir)
    transit.filter_time(DayTime("monday", 8, 20), DayTime("monday", 8, 50))
    departures = np.concatenate([np.asarray(d) for d in transit.lines.data["departure"]])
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
    assert len(loaded.data) == len(transit.transfers.data)


def test_shortest_distance_with_a_transfer(transit_dir):
    transit = projected(transit_dir)
    transit.add_transfers(60, 900, 50.0)
    s1 = transit.stops.data.set_index("stop_id").geometry["S1"]

    results = transit.graph().shortest_distance(
        s1.x, s1.y, DayTime("tuesday", 7, 55), max_travel=1800, start_distance=100
    )

    # stop_name of the last node is wrong (see known issues): use stop_id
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


# ------------------------------------------------------------ known issues
@pytest.mark.xfail(
    strict=True,
    reason="to_arcs gives the last arc the LAST_STOP index, line_stops then "
    "loses its from_stop: the second-to-last stop of every line is missing",
)
def test_line_stops_include_second_to_last_stop(transit_dir):
    transit = Transit.from_directory(transit_dir)
    stops = transit.lines.line_stops().merge(
        transit.stops.data[["stop_name"]], left_on="stop_gid", right_index=True
    )
    line_a = stops.loc[stops["name"] == "A"]
    assert {"One", "Two", "Three", "Four"} <= set(line_a["stop_name"])


@pytest.mark.xfail(
    strict=True,
    reason="transfer sources are keyed by arc (arrival at the next stop) but "
    "the graph reads them as nodes: no transfer at the second stop of a line",
)
def test_transfer_at_second_stop_of_a_line(tmp_path):
    from conftest import FILES, write_feed

    stops = (
        FILES["stops.txt"]
        .replace("B1,B South,43.2950,5.3800", "B1,B South,43.2950,5.3750")
        .replace("B2,B Middle,43.3001,5.3801", "B2,B Middle,43.3001,5.3751")
        .replace("B3,B North,43.3050,5.3800", "B3,B North,43.3050,5.3750")
        .replace("B4,B End,43.3100,5.3800", "B4,B End,43.3100,5.3750")
    )
    feed = write_feed(tmp_path / "feed", **{"stops.txt": stops})
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(tmp_path / "pq")
    transit = projected(tmp_path / "pq")
    transit.add_transfers(60, 900, 50.0)
    assert len(transit.transfers.data) > 0


@pytest.mark.xfail(
    strict=True,
    reason="line_stops gives the last stop of a line the stop_name of the "
    "last arc's from_stop",
)
def test_line_stops_last_stop_name(transit_dir):
    transit = Transit.from_directory(transit_dir)
    stops = transit.lines.line_stops()
    names = transit.stops.data["stop_name"]
    assert (stops["stop_gid"].map(names) == stops["stop_name"]).all()
