"""Geometry: shapes, stop positions on shapes and arc geometries."""

import geopandas as gpd
import listandstruct as ls
import pandas as pd
from geometryhelpers import (
    Linestrings,
    connect_points,
    first_point,
    last_point,
)

from ..parser import GTFSParser


def parse_shapes(parser: GTFSParser, shape_ids: pd.Series = None) -> pd.DataFrame:
    """Parse shapes.txt, fill optional shape_dist, select subset of shape_ids
    if specified, pack in ListArrays and create geometry"""

    shapes = parser.get_shapes()
    if shapes.empty:
        return None

    if shape_ids is not None:
        shapes.filter_shape_ids(shape_ids)

    # drop shapes with only one point
    shapes.drop_single_point()
    shapes.fill_shape_dist()

    cols = {
        "shape_dist_traveled": "shape_dist",
        "shape_pt_lon": "lon",
        "shape_pt_lat": "lat",
    }
    shapes = shapes.data.rename(columns=cols)

    # pack in ListArrays and create geometry
    df = shapes[["shape_id"]].drop_duplicates(subset="shape_id").reset_index(drop=True)
    df["shape_dist"] = ls.list_array(
        shapes["shape_dist"], ids=shapes["shape_id"], ignore_index=True
    )
    offsets = df["shape_dist"].listarray.offsets
    df["lon"] = ls.list_array(shapes["lon"], offsets=offsets, ignore_index=True)
    df["lat"] = ls.list_array(shapes["lat"], offsets=offsets, ignore_index=True)
    geoms = Linestrings(shapes["lon"], shapes["lat"], shapes["shape_id"], crs=4326)[
        "geometry"
    ]
    df["geometry"] = geoms.reset_index(drop=True)

    return df.set_geometry("geometry").set_index("shape_id")


def correct_short_shapedist(
    shapes: pd.DataFrame, lines: pd.DataFrame, float_correction=1.0001
) -> pd.DataFrame:
    """correct shapedist lower than max shapedist in trips"""

    # find max shape_dist in shapes and trips
    shape_max = shapes["shape_dist"].listarray.aggregate("max")
    shape_max = shape_max / float_correction

    df = lines.copy()
    df["_max"] = df.groupby("shape_id")["shape_dist"].transform("max")
    df = pd.merge(
        df,
        shape_max.to_frame("_shpmax"),
        left_on="shape_id",
        right_index=True,
        how="left",
    )
    df["_max"] = df["_max"].fillna(1)
    df["_shpmax"] = df["_shpmax"].fillna(1)

    # correct ratio
    df.loc[df._max > df._shpmax, "shape_dist"] = df["shape_dist"] * df._shpmax / df._max
    return df.drop(columns=["_max", "_shpmax"])


def geoms_from_shapes(lines: pd.DataFrame, shapes: pd.DataFrame) -> pd.DataFrame:
    """Return the arc geometries from shapes, for arcs with shape_id and
    shape_distances"""

    df = pd.merge(
        lines,
        shapes.drop(columns="geometry"),
        left_on="shape_id",
        right_index=True,
        how="left",
    )

    _from_pos = df["shape_dist"].listarray.search_sorted(
        df["from_dist"], inclusive=True
    )
    _to_pos = df["shape_dist"].listarray.search_sorted(df["to_dist"], inclusive=True)

    sliced_lon = df["lon"].listarray.slice(start=_from_pos, end=_to_pos)
    sliced_lat = df["lat"].listarray.slice(start=_from_pos, end=_to_pos)

    # interpolate first point
    ratio = df["shape_dist"].listarray.interpolation_ratio(_from_pos, df["from_dist"])
    ratio.loc[_from_pos == 0] = 0

    lon = df["lon"].listarray.interpolate(_from_pos, ratio)
    sliced_lon = sliced_lon.listarray.insert(lon, 0)

    lat = df["lat"].listarray.interpolate(_from_pos, ratio)
    sliced_lat = sliced_lat.listarray.insert(lat, 0)

    # interpolate last point
    ratio = df["shape_dist"].listarray.interpolation_ratio(_to_pos, df["to_dist"])
    ratio = ratio.fillna(0)
    positions = sliced_lon.list.len()

    lon = df["lon"].listarray.interpolate(_to_pos, ratio)
    sliced_lon = sliced_lon.listarray.insert(lon, positions)

    lat = df["lat"].listarray.interpolate(_to_pos, ratio)
    sliced_lat = sliced_lat.listarray.insert(lat, positions)

    geoms = Linestrings(sliced_lon, sliced_lat, crs=4326)
    geoms.index = lines.index

    return geoms.remove_repeated_points()


def add_geometries(arcs, shapes):
    """Add geometries to arcs"""

    # 2 methods : use shapes or connect geometry and to_geometry
    mask = (arcs.shape_id.isna()) | (arcs.from_dist.isna()) | (arcs.to_dist.isna())
    arcs = arcs.rename(columns={"geometry": "geom"})

    # add geometries with shape_id
    df = arcs.loc[~mask, ["from_dist", "to_dist", "shape_id", "line_gid"]]
    if len(df) > 0:
        geoms = geoms_from_shapes(df, shapes)
        arcs.loc[~mask, "geometry"] = geoms
        arcs = arcs.set_geometry("geometry", crs=4326)

    # add geometries without shape_ids or shapes dataframe
    if len(arcs.loc[mask]) > 0:
        # if previous arc has geometry, use it as from point, else use
        # from_stop geometry
        if "geometry" in arcs.columns:
            prev_mask = (
                (mask)
                & (~arcs["geometry"].shift(1).isna())
                & (arcs["line_gid"].shift(1) == arcs["line_gid"])
            )
            prev_point = last_point(arcs["geometry"].shift(1).loc[prev_mask])
            arcs.loc[prev_mask, "geom"] = prev_point
        pt1 = gpd.GeoSeries(arcs.loc[mask, "geom"], crs=4326)

        # if next arc has geometry, use it as to point, else use from_stop geometry
        if "geometry" in arcs.columns:
            next_mask = (
                (mask)
                & (arcs["geometry"].shift(-1).notna())
                & (arcs["line_gid"].shift(-1) == arcs["line_gid"])
            )
            next_point = first_point(arcs["geometry"].shift(-1).loc[next_mask])
            arcs.loc[next_mask, "to_geom"] = next_point
        pt2 = gpd.GeoSeries(arcs.loc[mask, "to_geom"], crs=4326)

        arcs.loc[mask, "geometry"] = connect_points(pt1, pt2)

    arcs = arcs.drop(columns=["shape_id", "from_dist", "to_dist", "geom", "to_geom"])
    arcs = arcs.set_geometry("geometry", crs=4326)
    return arcs


def stops_on_shapes(lines: pd.DataFrame, shapes: pd.DataFrame, crs) -> pd.DataFrame:
    """return the missing shape_dist on the shape geometry"""

    line_mask = (lines.shape_id.notna()) & (lines.shape_dist.isna())
    df = lines.loc[line_mask, ["stop_gid", "shape_id", "geometry"]]

    if len(df) == 0:
        return lines["shape_dist"]

    df = df.drop_duplicates()
    df = df.set_geometry("geometry").to_crs(crs)

    df = pd.merge(
        df,
        shapes.to_crs(crs)["geometry"].to_frame("shape_geometry"),
        left_on="shape_id",
        right_index=True,
        how="left",
    )

    # find projection distance
    df["shape_dist"] = df.shape_geometry.project(df.geometry)

    results = lines.loc[line_mask, ["stop_gid", "shape_id"]]
    results.index.name = "_ix"

    results = pd.merge(
        results.reset_index(),
        df[["stop_gid", "shape_id", "shape_dist"]],
        on=["stop_gid", "shape_id"],
        how="left",
    )
    return results.set_index("_ix")["shape_dist"]
