"""Tests of the GTFS file parsers, GTFSParser and the folder utilities."""

import shutil
import zipfile

import pandas as pd
import pytest
from conftest import FILES, write_feed

from urbantransit.gtfs_utils import clean_gtfs_folder
from urbantransit.parsers import (
    GTFSAgencyParser,
    GTFSParser,
    GTFSTripsParser,
)


# ------------------------------------------------------------ file parsers
def booleans(series):
    return [None if pd.isna(v) else bool(v) for v in series]


def test_boolean_columns(feed_dir):
    stops = GTFSParser(feed_dir).get_stops().data
    # 1 = yes, 2 = no, 0 or empty = unknown
    assert booleans(stops["wheelchair_boarding"])[:4] == [True, False, None, None]
    trips = GTFSParser(feed_dir).get_trips().data
    assert booleans(trips["wheelchair_accessible"]) == [True, False, None, True, True]


def test_invalid_boolean_value_fails_validation(tmp_path):
    stops = FILES["stops.txt"].replace(
        "S1,One,43.3000,5.3700,1", "S1,One,43.3000,5.3700,5"
    )
    parser = GTFSParser(write_feed(tmp_path / "f", **{"stops.txt": stops}))
    with pytest.raises(ValueError, match="wheelchair_boarding"):
        parser.get_stops().validate()


def test_duplicate_ids_are_rejected(tmp_path):
    stops = FILES["stops.txt"] + "S1,Again,43.3,5.37,,\n"
    parser = GTFSParser(write_feed(tmp_path / "f", **{"stops.txt": stops}))
    with pytest.raises(ValueError, match="stop_id is not unique"):
        parser.get_stops()


def test_defaults_for_missing_columns():
    trips = GTFSTripsParser(
        pd.DataFrame(
            {"route_id": ["r", "r"], "service_id": ["s", "s"], "trip_id": ["t1", "t2"]}
        )
    ).data
    assert len(trips) == 2
    # default 0 is the "unknown" value of a boolean column
    assert trips["wheelchair_accessible"].isna().all()
    agency = GTFSAgencyParser(
        pd.DataFrame(
            {"agency_name": ["a"], "agency_url": ["u"], "agency_timezone": ["t"]}
        )
    ).data
    assert agency["agency_id"].tolist() == ["1"]


def test_large_and_extended_route_values(feed_dir):
    routes = GTFSParser(feed_dir).get_routes()
    routes.validate()
    data = routes.data.set_index("route_id")
    assert data.loc["RA", "route_sort_order"] == 1001
    assert data.loc["RB", "route_type"] == 700


def test_stop_times_times_only_required_at_trip_ends(tmp_path):
    parser = GTFSParser(write_feed(tmp_path / "ok"))
    parser.get_stoptimes().validate()  # TA1 has no time at S2

    no_first = FILES["stop_times.txt"].replace(
        "TA1,08:00:00,08:00:00,S1,1", "TA1,,,S1,1"
    )
    parser = GTFSParser(write_feed(tmp_path / "bad", **{"stop_times.txt": no_first}))
    with pytest.raises(ValueError, match="first and last stop"):
        parser.get_stoptimes().validate()


def test_validate_and_ids(feed_dir):
    parser = GTFSParser(feed_dir)
    assert parser.validate()
    assert parser.validate_ids()


def test_calendar_statistics(feed_dir):
    stats = GTFSParser(feed_dir).calendar_statistics()
    assert stats.loc[(2026, 10), "days_of_week"] == 7
    assert stats.loc[(2026, 10), "trips"] == 5


# ------------------------------------------------------------------ update
def test_update_directory(feed_dir):
    parser = GTFSParser(feed_dir)
    calendar = parser.get_calendar()
    parser.update({"calendar.txt": calendar})
    text = (feed_dir / "calendar.txt").read_text()
    assert "20260302" in text and "00:00:00" not in text  # GTFS date format
    assert GTFSParser(feed_dir).validate()


def test_update_zip_uses_deflate(feed_zip):
    parser = GTFSParser(feed_zip)
    parser.update({"stops.txt": parser.get_stops()})
    with zipfile.ZipFile(feed_zip) as archive:
        assert {i.compress_type for i in archive.infolist()} == {zipfile.ZIP_DEFLATED}
        assert sorted(archive.namelist()) == sorted(FILES)
    # booleans are written back as 1 / 2 / 0
    stops = GTFSParser(feed_zip).get_stops().data
    assert booleans(stops["wheelchair_boarding"])[:4] == [True, False, None, None]


def test_clean_gtfs_folder(feed_zip):
    stats = clean_gtfs_folder(feed_zip.parent)
    row = stats.loc[stats["file"] == "feed"].iloc[0]
    assert (row["year"], row["week"], row["days_of_week"], row["trips"]) == (
        2026,
        10,
        7,
        5,
    )


def test_clean_fixes_inverted_dates(tmp_path):
    calendar = FILES["calendar.txt"].replace("20260302,20260308", "20260308,20260302")
    folder = tmp_path / "in"
    write_feed(folder / "src", **{"calendar.txt": calendar})
    shutil.make_archive(str(folder / "feed"), "zip", folder / "src")
    shutil.rmtree(folder / "src")
    clean_gtfs_folder(folder)
    calendar = GTFSParser(folder / "feed.zip").get_calendar()
    assert not calendar.has_inverted_start_end_dates()


def test_times_going_backwards_are_rejected(tmp_path):
    from conftest import FILES, write_feed

    # TA2 arrives at S3 at 08:03, before leaving S2 at 08:04
    stop_times = FILES["stop_times.txt"].replace(
        "TA2,08:06:00,08:06:00,S3,3", "TA2,08:03:00,08:06:00,S3,3"
    )
    path = write_feed(tmp_path / "feed", **{"stop_times.txt": stop_times})
    with pytest.raises(ValueError, match="times go backwards in 1 trips.*TA2"):
        GTFSParser(path).validate()


def test_departure_before_arrival_is_rejected(tmp_path):
    from conftest import FILES, write_feed

    stop_times = FILES["stop_times.txt"].replace(
        "TB1,08:12:00,08:12:00,B2,2", "TB1,08:12:00,08:11:00,B2,2"
    )
    path = write_feed(tmp_path / "feed", **{"stop_times.txt": stop_times})
    with pytest.raises(ValueError, match="TB1"):
        GTFSParser(path).validate()


def test_times_going_backwards_can_warn(tmp_path, caplog):
    import logging

    stop_times = FILES["stop_times.txt"].replace(
        "TA2,08:06:00,08:06:00,S3,3", "TA2,08:03:00,08:06:00,S3,3"
    )
    path = write_feed(tmp_path / "feed", **{"stop_times.txt": stop_times})
    with caplog.at_level(logging.WARNING, logger="urbantransit"):
        assert GTFSParser(path).validate(time_order="warn")
    assert "times go backwards in 1 trips" in caplog.text

    with pytest.raises(ValueError, match="time_order"):
        GTFSParser(path).validate(time_order="ignore")


def test_time_order_with_unsorted_rows(tmp_path):
    # rows in reverse order: the check must sort them by trip and sequence
    header, *rows = FILES["stop_times.txt"].strip().split("\n")
    reversed_times = "\n".join([header, *rows[::-1]]) + "\n"
    path = write_feed(tmp_path / "ok", **{"stop_times.txt": reversed_times})
    assert GTFSParser(path).validate()

    backwards = reversed_times.replace(
        "TA2,08:06:00,08:06:00,S3,3", "TA2,08:03:00,08:06:00,S3,3"
    )
    path = write_feed(tmp_path / "ko", **{"stop_times.txt": backwards})
    with pytest.raises(ValueError, match="times go backwards in 1 trips.*TA2"):
        GTFSParser(path).validate()
