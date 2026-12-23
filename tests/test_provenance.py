"""Provenance block, column documentation and GeoParquet metadata of the
written files (see provenancehelpers)."""

import json

import provenancehelpers as ph
import pyarrow.parquet as pq
import pytest
from conftest import WEEK, YEAR

from urbantransit import DayTime, Transit
from urbantransit.parsers import GTFStoParquet
from urbantransit.transit import Agencies, Lines, Stops

FILES = ("agencies.parquet", "stops.parquet", "lines.parquet")


@pytest.fixture
def feed(feed_zip):
    return GTFStoParquet(feed_zip, crs="EPSG:2154", year=YEAR, week=WEEK, seed=1)


def test_converter_files(feed, tmp_path):
    feed.to_parquet(tmp_path)
    for name in FILES:
        prov = ph.read_provenance(tmp_path / name)
        assert ph.validate(prov) == []
        assert prov["producer"]["name"] == "urbantransit"
        # the name of the feed, never its folder
        assert prov["sources"] == [{"file": "feed.zip"}]
        assert prov["parameters"]["year"] == YEAR
        assert prov["parameters"]["week"] == WEEK
        assert prov["parameters"]["seed"] == 1
    columns = ph.read_columns(tmp_path / "lines.parquet")
    assert columns["departure"]["unit"] == "s"
    assert "description" in columns["line_gid"]
    assert ph.read_columns(tmp_path / "stops.parquet")["stop_name"] == {
        "description": "Nom de l'arrêt (GTFS)"
    }
    assert "routes" in ph.read_columns(tmp_path / "agencies.parquet")
    # still readable, with the year and week of the urbantransit key
    transit = Transit.from_directory(tmp_path, crs=2154)
    assert (transit.year, transit.week) == (YEAR, WEEK)
    assert transit.provenance == ph.read_provenance(tmp_path / "lines.parquet")


def test_dataset_files(feed, tmp_path):
    feed.to_dataset(tmp_path)
    for name in ("Agencies", "Stops", "Lines"):
        (file,) = (tmp_path / name).rglob("*.parquet")
        assert file.parent.relative_to(tmp_path / name).as_posix() == (
            f"year={YEAR}/week={WEEK}"
        )
        schema = pq.read_schema(file)
        assert ph.validate(ph.from_metadata(schema.metadata)) == []
        assert ph.columns_from_schema(schema)
        if name != "Agencies":
            # GeoParquet metadata, written by geopandas
            geo = json.loads(schema.metadata[b"geo"])
            assert geo["primary_column"] == "geometry"
            assert "bbox" in geo["columns"]["geometry"]
    for cls in (Agencies, Stops, Lines):
        loaded = cls.from_dataset(tmp_path, YEAR, WEEK)
        assert loaded.provenance["sources"] == [{"file": "feed.zip"}]


def test_transit_steps(feed, tmp_path):
    feed.to_parquet(tmp_path / "a")
    transit = Transit.from_directory(tmp_path / "a", crs=2154)
    transit.filter_time(DayTime("monday", 6, 0), DayTime("monday", 22, 0))
    transit.lines.data = transit.lines.data.to_crs(2154)
    transit.stops.data = transit.stops.data.to_crs(2154)
    transit.crs = transit.lines.data.crs
    transit.add_transfers(60, 900, {3: 50.0, 700: 50.0})
    (tmp_path / "b").mkdir()
    transit.to_parquet(tmp_path / "b")

    for name in (*FILES, "transfers.parquet"):
        prov = ph.read_provenance(tmp_path / "b" / name)
        assert [s["name"] for s in prov["steps"]] == ["filter_time", "add_transfers"]
    filter_time, add_transfers = prov["steps"]
    assert filter_time["parameters"]["start"] == {
        "day": "monday",
        "hours": 6,
        "minutes": 0,
        "seconds": 0,
    }
    assert add_transfers["parameters"]["dist"] == {"3": 50.0, "700": 50.0}
    assert ph.read_columns(tmp_path / "b" / "transfers.parquet")["to_walk"]["unit"] == (
        "s"
    )
    # read back, with its steps
    again = Transit.from_directory(tmp_path / "b", crs=2154)
    assert again.provenance == prov


def test_files_without_provenance(feed, tmp_path):
    feed.provenance = None
    feed.to_parquet(tmp_path / "a")
    assert ph.read_provenance(tmp_path / "a" / "lines.parquet") is None
    transit = Transit.from_directory(tmp_path / "a", crs=2154)
    assert transit.provenance is None
    transit.filter_box((5.0, 6.0, 43.0, 44.0))
    assert transit.provenance is None
    (tmp_path / "b").mkdir()
    transit.to_parquet(tmp_path / "b")
    assert ph.read_provenance(tmp_path / "b" / "lines.parquet") is None
    # the columns are documented anyway
    assert ph.read_columns(tmp_path / "b" / "lines.parquet")


def test_merge_keeps_both_sources(feed_zip, feed_dir):
    feed = GTFStoParquet(feed_zip, crs="EPSG:2154", year=YEAR, week=WEEK)
    other = GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK)
    feed.merge(other)
    assert feed.provenance["sources"] == [{"file": "feed.zip"}, {"file": "feed"}]
    assert [s["name"] for s in feed.provenance["steps"]] == ["merge"]
    assert ph.validate(feed.provenance) == []
