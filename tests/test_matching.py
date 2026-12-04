"""Tests of the agency, stop and route matching between two converted feeds."""

import numpy as np
import pandas as pd
from conftest import FILES, WEEK, YEAR, write_feed

from urbantransit.matching import (
    _box_overlap,
    _one_to_one,
    match_agency_gids,
    match_route_gids,
    match_stop_gids,
)
from urbantransit.parsers import GTFStoParquet
from urbantransit.transit import Lines, Stops


def convert(tmp_path, name, seed, **overrides):
    """Convert the test feed (with file overrides) to parquet in tmp_path/name."""
    feed = write_feed(tmp_path / f"{name}_gtfs", **overrides)
    out = tmp_path / name
    GTFStoParquet(feed, crs="EPSG:2154", year=YEAR, week=WEEK, seed=seed).to_parquet(
        out
    )
    return out


def match_all(left, right):
    agencies = match_agency_gids(left, right)
    stops = match_stop_gids(left, right, agencies)
    routes = match_route_gids(left, right, agencies, stops)
    return agencies, stops, routes


def stop_ids(path) -> dict:
    data = Stops.from_parquet(path).data
    return dict(
        zip(data.index.astype(object), data["stop_id"].astype(str), strict=True)
    )


def route_names(path) -> dict:
    data = Lines.from_parquet(path).data
    return dict(
        zip(data["route_gid"].astype(object), data["name"].astype(str), strict=True)
    )


def test_same_feed_with_other_ids_matches_everything(tmp_path):
    left, right = convert(tmp_path, "a", 1), convert(tmp_path, "b", 2)
    agencies, stops, routes = match_all(left, right)

    assert len(agencies) == 1
    assert agencies["overlap"].iloc[0] == 1

    assert len(stops) == 8
    lid, rid = stop_ids(left), stop_ids(right)
    assert all(
        lid[a] == rid[b]
        for a, b in zip(stops.stop_gid_left, stops.stop_gid_right, strict=True)
    )
    assert (stops["distance"] == 0).all()

    assert len(routes) == 2
    assert (routes["jaccard"] == 1).all() and routes["same_name"].all()
    lname, rname = route_names(left), route_names(right)
    assert all(
        lname[a] == rname[b]
        for a, b in zip(routes.route_gid_left, routes.route_gid_right, strict=True)
    )


def test_stops_with_same_name_and_place_are_told_apart_by_stop_id(tmp_path):
    # S1b has the name and position of S1, and is served by TA3
    stops = FILES["stops.txt"] + "S1b,One,43.3000,5.3700,,\n"
    stop_times = FILES["stop_times.txt"].replace(
        "TA3,08:30:00,08:30:00,S1,1", "TA3,08:30:00,08:30:00,S1b,1"
    )
    overrides = {"stops.txt": stops, "stop_times.txt": stop_times}
    left = convert(tmp_path, "a", 1, **overrides)
    right = convert(tmp_path, "b", 2, **overrides)
    _, matches, _ = match_all(left, right)

    lid, rid = stop_ids(left), stop_ids(right)
    pairs = {
        lid[a]: rid[b]
        for a, b in zip(matches.stop_gid_left, matches.stop_gid_right, strict=True)
    }
    assert pairs["S1"] == "S1" and pairs["S1b"] == "S1b"
    assert len(matches) == 9


def test_renamed_route_is_matched_by_its_stops(tmp_path):
    routes = FILES["routes.txt"].replace("RA,,A,Line A", "RX,,A2,Line A2")
    trips = FILES["trips.txt"].replace("RA,", "RX,")
    left = convert(tmp_path, "a", 1)
    right = convert(tmp_path, "b", 2, **{"routes.txt": routes, "trips.txt": trips})
    _, _, matches = match_all(left, right)

    lname, rname = route_names(left), route_names(right)
    pairs = {
        lname[a]: (rname[b], same, jaccard)
        for a, b, same, jaccard in zip(
            matches.route_gid_left,
            matches.route_gid_right,
            matches.same_name,
            matches.jaccard,
            strict=True,
        )
    }
    assert pairs == {"A": ("A2", False, 1.0), "B": ("B", True, 1.0)}


def test_agency_with_smaller_area_still_matches(tmp_path):
    # without route B, the agency only serves S1-S4, on one latitude: its box
    # has zero area and lies inside the previous box
    trips = (
        "\n".join(
            line
            for line in FILES["trips.txt"].splitlines()
            if not line.startswith("RB,")
        )
        + "\n"
    )
    left = convert(tmp_path, "a", 1)
    right = convert(tmp_path, "b", 2, **{"trips.txt": trips})
    agencies, stops, routes = match_all(left, right)

    assert len(agencies) == 1
    assert agencies["overlap"].iloc[0] == 1
    assert (agencies["n_routes_left"].iloc[0], agencies["n_routes_right"].iloc[0]) == (
        2,
        1,
    )
    assert len(stops) == 4
    assert len(routes) == 1


def test_box_overlap_is_relative_to_the_smaller_box():
    pairs = pd.DataFrame(
        {
            "xmin_left": [0.0, 0.0, 0.0, 0.0],
            "ymin_left": [0.0, 0.0, 0.0, 0.0],
            "xmax_left": [10.0, 10.0, 10.0, 10.0],
            "ymax_left": [10.0, 10.0, 10.0, 10.0],
            # inside, half outside, a point inside, a point outside
            "xmin_right": [2.0, 5.0, 3.0, 20.0],
            "ymin_right": [2.0, 0.0, 3.0, 20.0],
            "xmax_right": [4.0, 15.0, 3.0, 20.0],
            "ymax_right": [4.0, 10.0, 3.0, 20.0],
        }
    )
    np.testing.assert_allclose(_box_overlap(pairs), [1.0, 0.5, 1.0, 0.0])


def test_one_to_one_takes_the_next_free_candidate():
    # b's best candidate x is taken by a: b gets its next candidate y
    pairs = pd.DataFrame({"l": ["a", "b", "b"], "r": ["x", "x", "y"]})
    kept = _one_to_one(pairs, "l", "r")
    assert list(zip(kept["l"], kept["r"], strict=True)) == [("a", "x"), ("b", "y")]


def test_matching_functions_are_also_importable_from_older_places():
    import urbantransit
    import urbantransit.gtfs_utils as gtfs_utils
    import urbantransit.matching as matching

    for name in ("match_agency_gids", "match_stop_gids", "match_route_gids"):
        function = getattr(matching, name)
        assert getattr(gtfs_utils, name) is function
        assert getattr(urbantransit, name) is function
