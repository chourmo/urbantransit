from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .parsers import GTFSParser, GTFStoParquet
from .transit import Agencies, Lines, Stops
from .utils.logging import transitlog

# Utilities to process GTFS files, including cleaning and parsing them
# concurrently.
# ---------------------------------------------------
# top level functions


def clean_gtfs_folder(path: Path) -> pd.DataFrame:
    """Validate and repair GTFS archives in a folder.

    Parameters
    ----------
    path : Path
        Directory containing GTFS zip files to inspect.

    Returns
    -------
    pandas.DataFrame
        A dataframe with summary statistics for each successfully processed file.
        The dataframe is empty when no GTFS file could be processed.

    Notes
    -----
    This function is intended for preprocessing: it validates feeds and applies
    small structural repairs such as inverted stop codes or inverted calendar
    date ranges when the parser can correct them safely.
    """

    stats: list[pd.DataFrame] = []

    for filepath in path.iterdir():
        transitlog.info(f"Processing {filepath.name}")

        try:
            parser = GTFSParser(filepath, fix_inner_folder=True)
            st = parser.calendar_statistics().reset_index()
            st["file"] = filepath.stem
            stats.append(st)

            to_clean = {}
            if parser.has_inverted_stopcodes():
                stops = parser.get_stops()
                stops.fix_codes()
                transitlog.info(f"File {filepath.name} has inverted stop codes")
                to_clean["stops.txt"] = stops

            cal = parser.get_calendar()
            if cal is not None and cal.has_inverted_start_end_dates():
                cal.fix_start_end_dates()
                transitlog.info(
                    f"File {filepath.name} has inverted start and end dates"
                )
                to_clean["calendar.txt"] = cal

            if len(to_clean) > 0:
                parser.update(to_clean)

        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            transitlog.warning(f"Failed to process {filepath}: {exc}")

    if not stats:
        return pd.DataFrame(columns=["year", "week", "days_of_week", "trips", "file"])

    return pd.concat(stats, ignore_index=True)


def parse_gtfs_folder(
    path: Path,
    crs: int,
    year: int,
    week: int,
    max_workers: int | None = None,
    merge_feeds: bool = True,
    allow_partial_week: bool = False,
    seed: int | None = None,
):
    """Parse every GTFS archive in a folder and return transit feeds.

    Parameters
    ----------
    path : Path
        Directory containing GTFS zip files.
    crs : int
        Coordinate reference system used by the parsed feed.
    year : int
        Year associated with the transit dataset.
    week : int
        Week identifier associated with the transit dataset.
    max_workers : int | None, optional
        Maximum number of worker threads to use. If None, the default
        ThreadPoolExecutor behavior is used.
    merge_feeds : bool, default=True
        If True, merge all successfully parsed feeds into a single object.
        If False, return one object per archive.
    allow_partial_week : bool, default=False
        Convert feeds whose validity period starts or ends during the week,
        which gives a partial timetable. Days without service inside the
        validity period are always accepted.
    seed : int | None, optional
        Seed for the random ids. Each archive gets its own seed derived from
        it, in file name order, and feeds are merged in file name order, so
        the same seed and the same files give the same ids. None (default)
        draws different ids at each conversion.

    Returns
    -------
    list[GTFStoParquet] | GTFStoParquet | None
        A list of parsed feeds, a single merged feed, or None if no file could
        be parsed.

    Notes
    -----
    Each archive is validated before conversion. Failures are logged but do not
    interrupt the processing of other feeds in the same directory.
    """

    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".zip")
    if len(files) == 0:
        transitlog.warning(f"No GTFS zip files found in {path}")
        return [] if not merge_feeds else None

    # one independent seed per archive, so that feeds draw different ids
    if seed is None:
        seeds = {fp: None for fp in files}
    else:
        seeds = dict(
            zip(files, np.random.SeedSequence(seed).spawn(len(files)), strict=True)
        )

    def _parse_one(filepath: Path):
        transitlog.info(f"Parsing {filepath.name}")
        # quick validation + optional zip normalization
        try:
            GTFSParser(filepath, fix_inner_folder=True)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
            transitlog.error(f"Failed to validate {filepath.name}: {e}")

        return GTFStoParquet(
            filepath,
            crs=crs,
            week=week,
            year=year,
            allow_partial_week=allow_partial_week,
            seed=seeds[filepath],
        )

    feeds = {}
    errors = {}

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_parse_one, fp): fp for fp in files}
        for future in as_completed(futures):
            fp = futures[future]
            try:
                feeds[fp] = future.result()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
                errors[fp.name] = str(e)
                transitlog.error(f"Failed to parse {fp.name}: {e}")

    # file name order, whatever the order in which conversions finished
    feeds = [feeds[fp] for fp in files if fp in feeds]
    transitlog.info(f"Parsed {len(feeds)} / {len(files)} files")
    if errors:
        transitlog.warning(f"Errors on {len(errors)} files: {errors}")

    if not merge_feeds:
        return feeds

    if len(feeds) == 0:
        return None

    if len(feeds) == 1:
        return feeds[0]

    merged = feeds[0]
    for feed in feeds[1:]:
        merged.merge(feed)
    return merged


def _one_to_one(pairs: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    """Keep each left and right value at most once, best pairs first.

    ``pairs`` must be sorted from best to worst. A pair is kept when neither
    its left nor its right value is used by a better pair: a value whose best
    candidate is taken can still get its next one.
    """
    used_left, used_right, keep = set(), set(), []
    for position, (a, b) in enumerate(zip(pairs[left], pairs[right], strict=True)):
        if a not in used_left and b not in used_right:
            used_left.add(a)
            used_right.add(b)
            keep.append(position)
    return pairs.iloc[keep]


def _agency_table(agencies: Agencies) -> pd.DataFrame:
    """agency_gid, agency_name, bbox coordinates and route count of Agencies."""
    data = agencies.data
    n_routes = agencies.routes().groupby("agency_gid").size()
    df = pd.DataFrame(
        {
            "agency_gid": data.index.astype(object),
            "agency_name": data["agency_name"].astype(object).values,
        }
    )
    df["n_routes"] = df["agency_gid"].map(n_routes).fillna(0).astype(int).values
    for c in ("xmin", "ymin", "xmax", "ymax"):
        df[c] = data["bbox"].struct.field(c).astype("float64").values
    return df


def _box_overlap(pairs: pd.DataFrame) -> np.ndarray:
    """Intersection of the left and right boxes over the smaller box area.

    1 when the smaller box is inside the other one, so that an agency whose
    service area shrinks or grows still matches. A box of zero area (a
    point or a line) overlaps 1 when it is inside the other box, else 0.
    """
    w = (
        np.minimum(pairs["xmax_left"], pairs["xmax_right"])
        - np.maximum(pairs["xmin_left"], pairs["xmin_right"])
    ).clip(lower=0)
    h = (
        np.minimum(pairs["ymax_left"], pairs["ymax_right"])
        - np.maximum(pairs["ymin_left"], pairs["ymin_right"])
    ).clip(lower=0)
    inter = (w * h).to_numpy()
    area_l = (
        (pairs["xmax_left"] - pairs["xmin_left"])
        * (pairs["ymax_left"] - pairs["ymin_left"])
    ).to_numpy()
    area_r = (
        (pairs["xmax_right"] - pairs["xmin_right"])
        * (pairs["ymax_right"] - pairs["ymin_right"])
    ).to_numpy()
    smaller = np.minimum(area_l, area_r)

    # zero-area box: inside the other box or not
    left_smaller = area_l <= area_r
    inside_l = (
        (pairs["xmin_left"] >= pairs["xmin_right"])
        & (pairs["xmax_left"] <= pairs["xmax_right"])
        & (pairs["ymin_left"] >= pairs["ymin_right"])
        & (pairs["ymax_left"] <= pairs["ymax_right"])
    ).to_numpy()
    inside_r = (
        (pairs["xmin_right"] >= pairs["xmin_left"])
        & (pairs["xmax_right"] <= pairs["xmax_left"])
        & (pairs["ymin_right"] >= pairs["ymin_left"])
        & (pairs["ymax_right"] <= pairs["ymax_left"])
    ).to_numpy()
    inside = np.where(left_smaller, inside_l, inside_r)

    with np.errstate(divide="ignore", invalid="ignore"):
        overlap = inter / smaller
    return np.where(smaller > 0, overlap, inside * 1.0)


def match_agency_gids(
    left_dir: Path,
    right_dir: Path,
    output_path: Path | None = None,
    year: int | None = None,
    week: int | None = None,
    min_overlap: float = 0.8,
) -> pd.DataFrame:
    """Create a correspondence table between agency_gid of two Agencies parquet files.

    Candidates are first selected with a geopandas spatial join on bounding boxes.
    Two agencies match when their agency_name are identical and the overlap of
    their bounding boxes (intersection over the smaller box) is at least
    `min_overlap`: an agency whose service area shrinks or grows inside its
    previous area still matches. When several candidates match, the one with the
    closest number of routes is preferred, then the highest overlap. Each agency
    is matched at most once.

    Parameters
    ----------
    left_dir, right_dir : Path
        Directories containing an agencies.parquet file, read with `Agencies`.
    output_path : Path, optional
        If given, the correspondence table is saved to this parquet file.
    year, week : int, optional
        Passed to `Agencies.from_parquet`.
    min_overlap : float
        Minimum bounding box overlap (intersection over the smaller box area)
        to consider a match.

    Returns
    -------
    pandas.DataFrame
        Columns agency_gid_left, agency_gid_right, overlap, n_routes_left,
        n_routes_right.
    """
    left = _agency_table(Agencies.from_parquet(left_dir, year, week)).add_suffix(
        "_left"
    )
    right = _agency_table(Agencies.from_parquet(right_dir, year, week)).add_suffix(
        "_right"
    )

    # spatial join on bounding box rectangles: only intersecting boxes are candidates
    left_gdf = gpd.GeoDataFrame(
        left,
        geometry=shapely.box(
            left["xmin_left"], left["ymin_left"], left["xmax_left"], left["ymax_left"]
        ),
    )
    right_gdf = gpd.GeoDataFrame(
        right,
        geometry=shapely.box(
            right["xmin_right"],
            right["ymin_right"],
            right["xmax_right"],
            right["ymax_right"],
        ),
    )
    pairs = gpd.sjoin(left_gdf, right_gdf, how="inner", predicate="intersects")
    pairs = pd.DataFrame(pairs.drop(columns=["geometry", "index_right"]))
    pairs = pairs[pairs["agency_name_left"] == pairs["agency_name_right"]].copy()

    pairs["overlap"] = _box_overlap(pairs)
    pairs = pairs[pairs["overlap"] >= min_overlap].copy()
    pairs["route_diff"] = (pairs["n_routes_left"] - pairs["n_routes_right"]).abs()
    pairs = pairs.sort_values(
        ["route_diff", "overlap"], ascending=[True, False], kind="stable"
    )
    pairs = _one_to_one(pairs, "agency_gid_left", "agency_gid_right")

    result = (
        pairs[
            [
                "agency_gid_left",
                "agency_gid_right",
                "overlap",
                "n_routes_left",
                "n_routes_right",
            ]
        ]
        .sort_values("agency_gid_left")
        .reset_index(drop=True)
    )

    if output_path is not None:
        result.to_parquet(output_path, index=False)
    return result


def _stop_table(stops: Stops) -> gpd.GeoDataFrame:
    """stop_gid, agency_gid, stop_name, stop_id and geometry of Stops."""
    data = stops.data
    geom = data.geometry
    df = pd.DataFrame(
        {
            "stop_gid": data.index.astype(object),
            "agency_gid": data["agency_gid"].astype(object).values,
            "stop_name": data["stop_name"].astype(object).values,
            "stop_id": data["stop_id"].astype(object).values,
        }
    )
    return gpd.GeoDataFrame(df, geometry=geom.values, crs=geom.crs)


def match_stop_gids(
    left_dir: Path,
    right_dir: Path,
    agency_matches: pd.DataFrame,
    output_path: Path | None = None,
    year: int | None = None,
    week: int | None = None,
    threshold: float = 50.0,
) -> pd.DataFrame:
    """Create a correspondence table between stop_gid of two Stops parquet files.

    Stops are unique within an agency_gid, so only stops of corresponding agencies
    (given by `agency_matches`) are compared. Two stops match when they have the same
    stop_name and are less than `threshold` meters apart. When several candidates
    match, the one with the same GTFS stop_id is preferred, then the nearest one:
    distinct stops with the same name at the same place are told apart by their
    stop_id. Each stop is matched at most once.

    Parameters
    ----------
    left_dir, right_dir : Path
        Directories containing a stops.parquet file, read with `Stops`.
    agency_matches : pandas.DataFrame
        Correspondence of agencies with agency_gid_left and agency_gid_right columns,
        as returned by `match_agency_gids`.
    output_path : Path, optional
        If given, the correspondence table is saved to this parquet file.
    year, week : int, optional
        Passed to `Stops.from_parquet`.
    threshold : float
        Maximum distance in meters between two stops.

    Returns
    -------
    pandas.DataFrame
        Columns stop_gid_left, stop_gid_right, agency_gid_left, agency_gid_right
        and distance (meters).
    """
    columns = [
        "stop_gid_left",
        "stop_gid_right",
        "agency_gid_left",
        "agency_gid_right",
        "distance",
    ]
    cols = ["stop_gid", "agency_gid", "stop_name", "stop_id"]
    left = _stop_table(Stops.from_parquet(left_dir, year, week))
    right = _stop_table(Stops.from_parquet(right_dir, year, week))
    left = left.rename(columns={c: f"{c}_left" for c in cols})
    right = right.rename(columns={c: f"{c}_right" for c in cols})

    # stops are unique per agency: only compare stops of matched agencies
    amap = agency_matches[["agency_gid_left", "agency_gid_right"]].rename(
        columns={"agency_gid_right": "matched_agency"}
    )
    left = left.merge(amap, on="agency_gid_left")
    if len(left) == 0 or len(right) == 0:
        result = pd.DataFrame(columns=columns)
        if output_path is not None:
            result.to_parquet(output_path, index=False)
        return result

    # metric projection to measure distances
    center = gpd.GeoSeries([left.geometry.union_all().centroid], crs=left.crs)
    metric_crs = center.estimate_utm_crs()
    left = left.to_crs(metric_crs)
    right = right.to_crs(metric_crs)
    right["geometry_right"] = right.geometry

    pairs = gpd.sjoin(left, right, how="inner", predicate="dwithin", distance=threshold)
    pairs = pairs[
        (pairs["stop_name_left"] == pairs["stop_name_right"])
        & (pairs["matched_agency"] == pairs["agency_gid_right"])
    ]
    pairs = pd.DataFrame(pairs.drop(columns="index_right"))
    pairs["distance"] = left.geometry.loc[pairs.index].distance(
        gpd.GeoSeries(pairs["geometry_right"], crs=metric_crs)
    )
    pairs["same_id"] = pairs["stop_id_left"] == pairs["stop_id_right"]

    pairs = pairs.sort_values(
        ["same_id", "distance"], ascending=[False, True], kind="stable"
    )
    pairs = _one_to_one(pairs, "stop_gid_left", "stop_gid_right")

    result = pairs[columns].sort_values("stop_gid_left").reset_index(drop=True)

    if output_path is not None:
        result.to_parquet(output_path, index=False)
    return result


def _route_stops(lines: Lines) -> pd.DataFrame:
    """One row per route and stop served: route_gid, agency_gid, name,
    route_type and stop_gid (from and to stops of the route arcs)."""
    data = lines.data
    keys = ["route_gid", "agency_gid", "name", "route_type"]
    frames = [
        pd.DataFrame(
            {
                **{k: data[k].astype(object).values for k in keys},
                "stop_gid": data[column].astype(object).values,
            }
        )
        for column in ("from_stop", "to_stop")
    ]
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def match_route_gids(
    left_dir: Path,
    right_dir: Path,
    agency_matches: pd.DataFrame,
    stop_matches: pd.DataFrame,
    output_path: Path | None = None,
    year: int | None = None,
    week: int | None = None,
    min_jaccard: float = 0.5,
) -> pd.DataFrame:
    """Create a correspondence table between route_gid of two Lines parquet files.

    Only routes of corresponding agencies (given by `agency_matches`) are
    compared. The stops served by each route are read from the lines; left stops
    are translated to right stops with `stop_matches`. Two routes match when the
    share of stops they have in common (Jaccard index: common stops over all
    stops served by either route) is at least `min_jaccard`; a left stop without
    a match never counts as common. When several candidates match, the one with
    the same route name is preferred, then the same route_type, then the highest
    share of common stops. Each route is matched at most once.

    Parameters
    ----------
    left_dir, right_dir : Path
        Directories containing a lines.parquet file, read with `Lines`.
    agency_matches : pandas.DataFrame
        Correspondence of agencies with agency_gid_left and agency_gid_right
        columns, as returned by `match_agency_gids`.
    stop_matches : pandas.DataFrame
        Correspondence of stops with stop_gid_left and stop_gid_right columns,
        as returned by `match_stop_gids`.
    output_path : Path, optional
        If given, the correspondence table is saved to this parquet file.
    year, week : int, optional
        Passed to `Lines.from_parquet`.
    min_jaccard : float
        Minimum share of common stops to consider a match.

    Returns
    -------
    pandas.DataFrame
        Columns route_gid_left, route_gid_right, agency_gid_left,
        agency_gid_right, jaccard, same_name, n_stops_left, n_stops_right.
    """
    columns = [
        "route_gid_left",
        "route_gid_right",
        "agency_gid_left",
        "agency_gid_right",
        "jaccard",
        "same_name",
        "n_stops_left",
        "n_stops_right",
    ]
    left = _route_stops(Lines.from_parquet(left_dir, year, week))
    right = _route_stops(Lines.from_parquet(right_dir, year, week))

    n_left = left.groupby("route_gid").size().rename("n_stops_left")
    n_right = right.groupby("route_gid").size().rename("n_stops_right")
    routes_left = left.drop(columns="stop_gid").drop_duplicates("route_gid")
    routes_right = right.drop(columns="stop_gid").drop_duplicates("route_gid")

    # left stops in right ids; unmatched stops can not be common to two routes.
    # Inner merges, not map: a map with missing values gives float64, which
    # can not hold 64-bit ids exactly
    stop_map = pd.DataFrame(
        {
            "stop_gid": stop_matches["stop_gid_left"].astype(object).values,
            "matched_stop": stop_matches["stop_gid_right"].astype(object).values,
        }
    )
    agency_map = pd.DataFrame(
        {
            "agency_gid": agency_matches["agency_gid_left"].astype(object).values,
            "matched_agency": agency_matches["agency_gid_right"].astype(object).values,
        }
    )
    left = left.merge(stop_map, on="stop_gid").merge(agency_map, on="agency_gid")
    left["stop_gid"] = left.pop("matched_stop")

    # common stops of each pair of routes of corresponding agencies
    common = left.merge(
        right,
        left_on=["stop_gid", "matched_agency"],
        right_on=["stop_gid", "agency_gid"],
        suffixes=("_left", "_right"),
    )
    if len(common) == 0:
        result = pd.DataFrame(columns=columns)
        if output_path is not None:
            result.to_parquet(output_path, index=False)
        return result

    pairs = (
        common.groupby(["route_gid_left", "route_gid_right"])
        .size()
        .rename("n_common")
        .reset_index()
    )
    pairs = pairs.merge(n_left, left_on="route_gid_left", right_index=True)
    pairs = pairs.merge(n_right, left_on="route_gid_right", right_index=True)
    pairs["jaccard"] = pairs["n_common"] / (
        pairs["n_stops_left"] + pairs["n_stops_right"] - pairs["n_common"]
    )
    pairs = pairs[pairs["jaccard"] >= min_jaccard]

    pairs = pairs.merge(routes_left.add_suffix("_left"), on="route_gid_left").merge(
        routes_right.add_suffix("_right"), on="route_gid_right"
    )
    pairs["same_name"] = pairs["name_left"] == pairs["name_right"]
    pairs["same_type"] = pairs["route_type_left"] == pairs["route_type_right"]

    pairs = pairs.sort_values(
        ["same_name", "same_type", "jaccard"],
        ascending=[False, False, False],
        kind="stable",
    )
    pairs = _one_to_one(pairs, "route_gid_left", "route_gid_right")

    result = pairs[columns].sort_values("route_gid_left").reset_index(drop=True)

    if output_path is not None:
        result.to_parquet(output_path, index=False)
    return result
