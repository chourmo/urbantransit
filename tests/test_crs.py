"""CRS of calculations: data stay in EPSG:4326, distances use a projected CRS."""

import warnings

import geopandas as gpd
import pandas as pd
import pytest
from conftest import WEEK, YEAR
from pyproj import CRS

from urbantransit import Transit
from urbantransit.parsers import GTFStoParquet
from urbantransit.utils import check_crs_bounds, working_crs


@pytest.fixture
def transit_dir(feed_dir, tmp_path):
    path = tmp_path / "parquet"
    GTFStoParquet(feed_dir, crs="EPSG:2154", year=YEAR, week=WEEK).to_parquet(path)
    return path


def test_check_crs_bounds():
    # Marseille and Fort-de-France, in longitude and latitude
    points = gpd.GeoSeries.from_xy([5.38, -61.07], [43.30, 14.60], crs=4326)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_crs_bounds(points.iloc[:1], 2154) == 0
    with pytest.warns(UserWarning, match="1 stops out of 2 are outside"):
        assert check_crs_bounds(points, 2154) == 1
    # any CRS of the geometries
    with pytest.warns(UserWarning):
        assert check_crs_bounds(points.to_crs(3857), 2154) == 1


def test_working_crs():
    points = gpd.GeoSeries.from_xy([5.38], [43.30], crs=4326)
    assert working_crs(2154, 4326, points) == CRS(2154)
    assert working_crs(None, 2154, points) == CRS(2154)
    with pytest.raises(ValueError, match="geographic"):
        working_crs(4326, 4326, points)
    with pytest.warns(UserWarning, match="No projected CRS given"):
        estimated = working_crs(None, 4326, points)
    assert estimated.to_epsg() == 32631  # UTM zone 31N


def test_conversion_warns_on_stops_outside_the_crs(feed_dir):
    # UTM zone 20N (Caribbean) does not cover the Marseille feed
    with pytest.warns(UserWarning, match="outside the area of use"):
        GTFStoParquet(feed_dir, crs="EPSG:32620", year=YEAR, week=WEEK)


@pytest.fixture
def degrees_dir(transit_dir, tmp_path):
    """The same tables in longitudes and latitudes, as saved before 0.23."""
    path = tmp_path / "degrees"
    path.mkdir()
    transit = Transit.from_directory(transit_dir)
    transit.lines.data = transit.lines.data.to_crs(4326)
    transit.stops.data = transit.stops.data.to_crs(4326)
    transit.to_parquet(path)
    return path


def test_transit_keeps_the_crs_of_the_data(transit_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = Transit.from_directory(transit_dir)
        other = Transit.from_directory(transit_dir, crs="EPSG:3944")
    assert default.crs == CRS(2154)
    assert other.crs == CRS(3944)
    for transit in (default, other):
        assert transit.lines.data.crs == CRS(2154)
        assert transit.stops.data.crs == CRS(2154)


def test_transit_of_data_in_degrees(degrees_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        transit = Transit.from_directory(degrees_dir, crs="EPSG:2154")
    assert transit.crs == CRS(2154)
    assert transit.lines.data.crs == CRS(4326)
    assert transit.stops.data.crs == CRS(4326)

    with pytest.warns(UserWarning, match="No projected CRS given"):
        estimated = Transit.from_directory(degrees_dir)
    assert estimated.crs.to_epsg() == 32631
    with pytest.raises(ValueError, match="geographic"):
        Transit.from_directory(degrees_dir, crs=4326)
    with pytest.warns(UserWarning, match="outside the area of use"):
        Transit.from_directory(degrees_dir, crs="EPSG:32620")


def test_distances_do_not_depend_on_the_data_crs(transit_dir, degrees_dir):
    # same results with data in EPSG:2154, and in EPSG:4326 with a crs
    projected = Transit.from_directory(transit_dir, crs=2154)
    degrees = Transit.from_directory(degrees_dir, crs=2154)

    for transit in (projected, degrees):
        transit.add_transfers(60, 900, 50.0, prune=False)
    columns = ["line_gid", "stop_sequence", "to_line_gid", "to_walk"]
    a = projected.transfers.data[columns].astype(str)
    b = degrees.transfers.data[columns].astype(str)
    assert len(a) > 0 and a.equals(b)

    lengths = [t.route_statistics()["length"] for t in (projected, degrees)]
    pd.testing.assert_series_equal(*lengths, rtol=1e-6)
    assert projected.reverse_lines().equals(degrees.reverse_lines())


def test_transfers_crs_must_match(transit_dir, tmp_path):
    transit = Transit.from_directory(transit_dir, crs=2154)
    transit.add_transfers(60, 900, 50.0)
    (tmp_path / "saved").mkdir()
    transit.to_parquet(tmp_path / "saved")
    # the CRS of the saved transfers is used when none is given
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = Transit.from_directory(tmp_path / "saved")
    assert loaded.crs == CRS(2154)
    with pytest.raises(ValueError, match="CRS mismatch"):
        Transit.from_directory(tmp_path / "saved", crs=3857)
