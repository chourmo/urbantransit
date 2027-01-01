"""Tests of the GTFS to Parquet conversion on the hand-made feed."""

import numpy as np
import pandas as pd
import pytest
import shapely
from conftest import WEEK, YEAR

from urbantransit.parsers import GTFStoParquet
from urbantransit.transit.lines import Lines
from urbantransit.transit.stops import Stops
from urbantransit.utils.ids import id_array as ids

MONDAY_8H = 8 * 3600


@pytest.fixture
def feed(feed_dir):
    return GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)


def first_departures(lines: pd.DataFrame, route_name: str) -> dict:
    """line_gid -> Monday departures at the first stop of each line of a route."""
    df = lines.loc[lines["name"] == route_name]
    first = df.loc[df.groupby("line_gid")["stop_sequence"].idxmin()]
    return {
        gid: sorted(t - MONDAY_8H for t in deps if t < 24 * 3600)
        for gid, deps in zip(first["line_gid"], first["departure"], strict=True)
    }


def test_conversion_tables(feed):
    assert len(feed.agencies) == 1
    assert sorted(feed.routes["name"]) == ["A", "B"]
    # S1 is the only stop with a level: no stop is lost by the levels merge
    assert len(feed.stops) == 8
    assert feed.stops.set_index("stop_id").loc["S1", "level_name"] == "Street"


def test_routes_without_agency_id_get_the_agency(feed):
    assert (ids(feed.routes["agency_gid"]) == ids(feed.agencies.index)[0]).all()


def test_overtaking_trip_gets_its_own_line(feed):
    departures = first_departures(feed.lines, "A")
    # TA1 (8:00) and TA3 (8:30) share a line, TA2 (8:02) overtakes TA1
    assert sorted(departures.values()) == [[0, 1800], [120]]


def test_timetables_are_chronological(feed):
    for deps in feed.lines["departure"]:
        assert np.all(np.diff(np.asarray(deps, dtype="int64")) >= 0)


def test_missing_time_is_interpolated(feed):
    lines = feed.lines.loc[feed.lines["name"] == "A"]
    line = next(
        gid for gid, deps in first_departures(feed.lines, "A").items() if 0 in deps
    )
    arcs = lines.loc[ids(lines["line_gid"]) == line].sort_values("stop_sequence")
    # TA1: S1 8:00, S2 interpolated half way to S3 8:10 -> 8:05
    s1_to_s2 = arcs.iloc[0]
    assert s1_to_s2["departure"][0] == MONDAY_8H
    assert s1_to_s2["travel"][0] == 300


def test_line_columns(feed):
    columns = set(feed.lines.columns)
    assert {
        "continuous_pickup",
        "continuous_drop_off",
        "wheelchair_accessible",
    } <= columns
    assert not any("continous" in c for c in columns)


def test_parquet_roundtrip(feed, tmp_path):
    from urbantransit import Transit

    feed.to_parquet(tmp_path)
    transit = Transit.from_directory(tmp_path, crs=2154)
    assert (transit.year, transit.week) == (YEAR, WEEK)
    assert len(transit.lines.data) == len(feed.lines)


def test_merge_keeps_each_feed_agency(feed_dir):
    first = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)
    second = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)
    first_agency = ids(first.agencies.index)[0]
    first_stops = ids(first.stops.index)

    first.merge(second)

    # same agency name and timezone: the second agency is renumbered
    assert len(first.agencies) == 2
    stop_agency = ids(first.stops["agency_gid"])
    from_first = np.isin(ids(first.stops.index), first_stops)
    assert (stop_agency[from_first] == first_agency).all()
    assert (~from_first).sum() == 8
    assert (stop_agency[~from_first] != first_agency).all()


def test_last_trip_of_the_feed_keeps_its_last_stop(feed):
    # TB2 is the last row of stop_times.txt: B1 -> B4 gives 3 arcs
    lines_b = feed.lines.loc[feed.lines["name"] == "B"]
    assert lines_b.groupby("line_gid").size().tolist() == [3]
    assert [len(deps) for deps in lines_b["departure"]] == [
        14,
        14,
        14,
    ]  # 2 runs x 7 days


@pytest.mark.network
def test_real_feed_conversion(tmp_path):
    """Download and convert a real, medium-sized feed (Kicéo, Vannes)."""
    from urbantransit import TransportDataGouv
    from urbantransit.parsers import GTFSParser

    api = TransportDataGouv()
    resources = api.search(
        dataset="reseau-urbain-kiceo", format="GTFS", resource_type="main"
    )
    if resources.empty:
        pytest.skip("Kicéo GTFS not found on transport.data.gouv.fr")
    path = api.download(tmp_path, resources=resources.head(1))[0]

    stats = GTFSParser(path).calendar_statistics()
    full_weeks = stats.loc[stats["days_of_week"] == 7]
    if full_weeks.empty:
        pytest.skip("no complete week in the current Kicéo feed")
    year, week = full_weeks.index[0]

    feed = GTFStoParquet(path, crs="EPSG:2154", year=int(year), week=int(week))
    assert len(feed.lines) > 0 and len(feed.stops) > 0
    for deps in feed.lines["departure"]:
        assert np.all(np.diff(np.asarray(deps, dtype="int64")) >= 0)


# ------------------------------------------------------- weeks with fewer days
CALENDAR = (
    "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
    "start_date,end_date\n"
)


def departure_days(feed) -> set[int]:
    days = set()
    for deps in feed.lines["departure"]:
        days |= {int(t) // 86400 for t in deps}
    return days


def test_week_without_sunday_service(tmp_path):
    from conftest import write_feed

    calendar = CALENDAR + "WK,1,1,1,1,1,1,0,20260302,20260308\n"
    path = write_feed(tmp_path / "feed", **{"calendar.txt": calendar})
    feed = GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
    assert departure_days(feed) == {0, 1, 2, 3, 4, 5}


def test_week_cut_by_validity_period(tmp_path):
    from conftest import write_feed

    # the feed starts on Wednesday: a partial week is refused by default
    calendar = CALENDAR + "WK,1,1,1,1,1,1,1,20260304,20260308\n"
    path = write_feed(tmp_path / "feed", **{"calendar.txt": calendar})
    with pytest.raises(ValueError, match="allow_partial_week"):
        GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)

    feed = GTFStoParquet(
        path, crs="EPSG:2154", year=YEAR, week=WEEK, allow_partial_week=True
    )
    assert departure_days(feed) == {2, 3, 4, 5, 6}


def test_feed_info_extends_validity_period(tmp_path):
    from conftest import write_feed

    # service starts on Wednesday, but feed_info says the feed covers the
    # whole week: Monday and Tuesday have no service
    calendar = CALENDAR + "WK,1,1,1,1,1,1,1,20260304,20260308\n"
    feed_info = (
        "feed_publisher_name,feed_publisher_url,feed_lang,feed_start_date,feed_end_date\n"
        "Test,https://example.org,fr,20260302,20260308\n"
    )
    path = write_feed(
        tmp_path / "feed", **{"calendar.txt": calendar, "feed_info.txt": feed_info}
    )
    feed = GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
    assert departure_days(feed) == {2, 3, 4, 5, 6}


def test_service_period_from_calendar_dates(tmp_path):
    from conftest import write_feed

    from urbantransit.parsers import GTFSParser

    calendar_dates = "service_id,date,exception_type\nWK,20260310,1\nWK,20260301,2\n"
    path = write_feed(tmp_path / "feed", **{"calendar_dates.txt": calendar_dates})
    start, end = GTFSParser(path).service_period()
    assert (start, end) == (pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-10"))


def test_times_going_backwards_are_converted_with_a_warning(tmp_path, caplog):
    import logging

    from conftest import FILES, write_feed

    # TB1 arrives at B2 at 08:09, before leaving B1 at 08:10 (negative travel)
    stop_times = FILES["stop_times.txt"].replace(
        "TB1,08:12:00,08:12:00,B2,2", "TB1,08:09:00,08:12:00,B2,2"
    )
    path = write_feed(tmp_path / "feed", **{"stop_times.txt": stop_times})
    with caplog.at_level(logging.WARNING, logger="urbantransit"):
        feed = GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
    assert "times go backwards in 1 trips" in caplog.text
    assert len(feed.lines) > 0


def test_unsorted_stop_times(tmp_path, feed):
    """stop_times rows in any order give the same lines as sorted rows."""
    from conftest import FILES, write_feed

    def summary(lines):
        df = lines.assign(n=lines["departure"].map(len))
        return sorted(zip(df["name"], df["stop_sequence"], df["n"], strict=True))

    header, *rows = FILES["stop_times.txt"].strip().split("\n")
    variants = {
        # every row reversed: trips and stops in reverse order
        "reversed": [header, *reversed(rows)],
        # a single trip out of order (TA1 stops 3 and 2 swapped) in a file
        # otherwise sorted
        "one_trip": [header, rows[0], rows[2], rows[1], *rows[3:]],
    }
    for name, lines in variants.items():
        path = write_feed(
            tmp_path / name, **{"stop_times.txt": "\n".join(lines) + "\n"}
        )
        unsorted = GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
        assert summary(unsorted.lines) == summary(feed.lines), name


def test_line_splitting_does_not_depend_on_trip_order(tmp_path):
    """Two trips leave S1 at the same time, TC2 is slower: processed fast
    first, both fit in one line; the order of trips in the file must not
    change that."""
    from conftest import FILES, write_feed

    routes = FILES["routes.txt"] + "RC,,C,Line C,3,3\n"
    trips = FILES["trips.txt"] + "RC,WK,TC1,1,0\nRC,WK,TC2,1,0\n"
    fast = [
        "TC1,09:00:00,09:00:00,S1,1",
        "TC1,09:05:00,09:05:00,S2,2",
        "TC1,09:10:00,09:10:00,S3,3",
    ]
    slow = [
        "TC2,09:00:00,09:00:00,S1,1",
        "TC2,09:06:00,09:06:00,S2,2",
        "TC2,09:12:00,09:12:00,S3,3",
    ]

    def route_c_lines(order):
        stop_times = FILES["stop_times.txt"] + "\n".join(order) + "\n"
        path = write_feed(
            tmp_path / str(len(list(tmp_path.iterdir()))),
            **{"routes.txt": routes, "trips.txt": trips, "stop_times.txt": stop_times},
        )
        feed = GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
        lines = feed.lines.loc[feed.lines["name"] == "C"]
        return lines["line_gid"].nunique()

    assert route_c_lines(fast + slow) == 1
    assert route_c_lines(slow + fast) == 1


def test_runs_leaving_together_keep_one_order(tmp_path):
    """TC1 and TC2 leave S1 together, TC1 is faster: at every stop, the k-th
    departure of line C is the same run, and departures are sorted, whatever
    the order of trips in the file."""
    from conftest import FILES, write_feed

    routes = FILES["routes.txt"] + "RC,,C,Line C,3,3\n"
    trips = FILES["trips.txt"] + "RC,WK,TC1,1,0\nRC,WK,TC2,1,0\n"
    fast = [
        "TC1,09:00:00,09:00:00,S1,1",
        "TC1,09:05:00,09:05:00,S2,2",
        "TC1,09:10:00,09:10:00,S3,3",
    ]
    slow = [
        "TC2,09:00:00,09:00:00,S1,1",
        "TC2,09:06:00,09:06:00,S2,2",
        "TC2,09:12:00,09:12:00,S3,3",
    ]
    for name, order in [("slow_first", slow + fast), ("fast_first", fast + slow)]:
        stop_times = FILES["stop_times.txt"] + "\n".join(order) + "\n"
        path = write_feed(
            tmp_path / name,
            **{"routes.txt": routes, "trips.txt": trips, "stop_times.txt": stop_times},
        )
        feed = GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
        arcs = feed.lines.loc[feed.lines["name"] == "C"].sort_values("stop_sequence")
        assert arcs["line_gid"].nunique() == 1
        departure = [np.asarray(d, dtype="int64") for d in arcs["departure"]]
        travel = [np.asarray(t, dtype="int64") for t in arcs["travel"]]
        for dep in departure:
            assert np.all(np.diff(dep) >= 0)
        # each day, the fast run first: S1 S2 departures 9:00 9:05 then 9:00 9:06
        assert (departure[0][:2] - 9 * 3600).tolist() == [0, 0]
        assert (departure[1][:2] - 9 * 3600).tolist() == [300, 360]
        # the k-th run of S1 arrives at S2 before the k-th departure from S2
        assert np.all(departure[0] + travel[0] <= departure[1])
        assert (travel[0][:2]).tolist() == [300, 360]


def test_geographic_crs_is_refused(feed_dir):
    # distances in degrees would cut the shapes between stops wrongly
    with pytest.raises(ValueError, match="geographic"):
        GTFStoParquet(feed_dir, crs="EPSG:4326", year=YEAR, week=WEEK)


def _gids(feed) -> dict:
    return {
        "stops": ids(feed.stops.index),
        "line_gid": ids(feed.lines["line_gid"]),
        "from_stop": ids(feed.lines["from_stop"]),
    }


def _same(a: dict, b: dict) -> bool:
    return all(np.array_equal(a[key], b[key]) for key in a)


def test_seed_gives_repeatable_ids(feed_dir):
    def convert(seed):
        return _gids(
            GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK, seed=seed)
        )

    assert _same(convert(7), convert(7))
    assert not _same(convert(7), convert(8))
    # without a seed, ids are drawn again at each conversion
    assert not _same(convert(None), convert(None))


def test_seed_in_folder_parsing(feed_zip, tmp_path):
    import shutil

    from urbantransit.gtfs_utils import parse_gtfs_folder

    folder = tmp_path / "folder"
    folder.mkdir()
    for name in ("a.zip", "b.zip"):
        shutil.copy(feed_zip, folder / name)

    def convert(seed):
        return parse_gtfs_folder(
            folder, crs="EPSG:2154", year=YEAR, week=WEEK, seed=seed
        )

    first, second = convert(5), convert(5)
    # both archives are converted and merged, with distinct stop ids
    assert len(first.stops) == 16
    assert len(np.unique(ids(first.stops.index))) == 16
    assert _same(_gids(first), _gids(second))
    assert not _same(_gids(first), _gids(convert(6)))


def test_trips_with_unknown_service_id_are_reported(tmp_path, caplog):
    import logging

    from conftest import FILES, write_feed

    # TB2 has a leading space, TA3 an unknown service: both are dropped
    trips = (
        FILES["trips.txt"]
        .replace("RB,WK,TB2", "RB, WK,TB2")
        .replace("RA,WK,TA3", "RA,OTHER,TA3")
    )
    path = write_feed(tmp_path / "feed", **{"trips.txt": trips})
    with caplog.at_level(logging.WARNING, logger="urbantransit"):
        GTFStoParquet(path, crs="EPSG:2154", year=YEAR, week=WEEK)
    assert "2 trips dropped, their service_id is not in calendar.txt" in caplog.text
    assert "' WK'" in caplog.text and "'OTHER'" in caplog.text
    assert "1 of these service_id differ only by spaces" in caplog.text


def test_no_warning_when_all_services_are_known(feed_dir, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="urbantransit"):
        GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)
    assert "trips dropped" not in caplog.text


def test_merge_renumbers_colliding_stop_ids(feed_dir):
    # same feed, same seed: every stop id of second collides with first
    first = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK, seed=1)
    second = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK, seed=1)
    assert set(ids(first.stops.index)) == set(ids(second.stops.index))

    first.merge(second)

    stop_gids = ids(first.stops.index)
    assert len(stop_gids) == 16 and len(np.unique(stop_gids)) == 16
    # every arc of both feeds points to an existing stop, ids stay exact
    for column in ("from_stop", "to_stop"):
        assert first.lines[column].dtype == "uint64[pyarrow]"
        assert np.isin(ids(first.lines[column]), stop_gids).all()
    # the second feed's arcs use the renumbered stops: all 16 stops are used
    used = np.union1d(ids(first.lines["from_stop"]), ids(first.lines["to_stop"]))
    assert len(used) == 16


def test_former_static_methods_are_still_available(feed):
    from urbantransit.parsers.gtfs_to_parquet import geometry, line_ids, timetable

    assert GTFStoParquet.line_id is line_ids.line_id
    assert GTFStoParquet.to_seconds is timetable.to_seconds
    assert GTFStoParquet.geoms_from_shapes is geometry.geoms_from_shapes
    # instance methods that became functions keep their call signature
    times = pd.Series(["08:00:00", "25:10:05"], dtype="string[pyarrow]")
    assert feed.to_seconds(times).tolist() == [28800, 90605]
    lines = pd.DataFrame(
        {"shape_id": [pd.NA], "shape_dist": [1.0], "stop_gid": [1], "geometry": [None]}
    )
    assert feed.stops_on_shapes(lines, None).tolist() == [1.0]


def test_ids_fit_a_signed_int64(feed):
    # every gid of a conversion is below 2**63: it can be compared with a
    # Python int or stored as int64
    tables = {
        "agencies": feed.agencies.reset_index(),
        "stops": feed.stops.reset_index(),
        "routes": feed.routes.reset_index(),
        "lines": feed.lines,
    }
    checked = 0
    for table in tables.values():
        for column in table.columns:
            if column.endswith("_gid") or column in ("from_stop", "to_stop"):
                values = ids(table[column].dropna())
                assert (values <= np.iinfo(np.int64).max).all(), column
                checked += 1
    assert checked >= 6
    lines = feed.lines
    gid = int(ids(lines["line_gid"])[0])
    assert (lines["line_gid"] == gid).any()


def test_geometries_are_saved_in_the_projected_crs(feed_dir, tmp_path):
    feed = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)
    feed.to_dataset(tmp_path)
    for cls in (Stops, Lines):
        data = cls.from_dataset(tmp_path, YEAR, WEEK).data
        assert data.crs.to_epsg() == 2154
        assert data.total_bounds[0] > 100_000  # metres, not degrees
    # the bounding boxes stay in degrees
    assert 5 < feed.agencies["bbox"].struct.field("xmin").iloc[0] < 6


def test_precision_rounds_the_coordinates(feed_dir, tmp_path):
    feed = GTFStoParquet(
        feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK, precision=0.01
    )
    for data in (feed.stops, feed.lines):
        coordinates = shapely.get_coordinates(data.geometry.array)
        np.testing.assert_allclose(coordinates, coordinates.round(2), rtol=0, atol=1e-6)
        assert not data.geometry.is_empty.any()
    assert feed.provenance["parameters"]["precision"] == 0.01


@pytest.mark.parametrize("precision", [0, -1.0])
def test_precision_must_be_positive(feed_dir, precision):
    with pytest.raises(ValueError, match="precision"):
        GTFStoParquet(
            feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK, precision=precision
        )


def test_week_is_not_mixed_between_crs(feed_dir, tmp_path):
    GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK).to_dataset(tmp_path)
    # another agency of the same week, in another CRS
    agency = feed_dir / "agency.txt"
    agency.write_text(agency.read_text().replace("Test Agency", "Other Agency"))
    other = GTFStoParquet(feed_dir, crs="EPSG:3944", year=YEAR, week=WEEK)
    with pytest.raises(ValueError, match="holds geometries in"):
        other.to_dataset(tmp_path)
    assert Stops.from_dataset(tmp_path, YEAR, WEEK).data.crs.to_epsg() == 2154
    other.to_dataset(tmp_path, overwrite=True)
    assert Stops.from_dataset(tmp_path, YEAR, WEEK).data.crs.to_epsg() == 3944


def test_feeds_of_different_crs_are_not_merged(feed_dir):
    first = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)
    second = GTFStoParquet(feed_dir, crs="EPSG:3944", year=YEAR, week=WEEK)
    with pytest.raises(ValueError, match="different CRS"):
        first.merge(second)
