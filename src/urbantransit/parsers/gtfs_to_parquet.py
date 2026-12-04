# GTFS to Parser maping class
from pathlib import Path
from uuid import uuid4

import geopandas as gpd
import listandstruct as ls
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pafs
from geometryhelpers import (
    Linestrings,
    Points,
    connect_points,
    first_point,
    group_boundingbox,
    last_point,
)

from urbantransit.utils.ids import hash_ids, intersect_ids, random_ids, renumber_ids
from urbantransit.utils.logging import transitlog
from urbantransit.utils.parquet import add_metadata

from ..constants import LAST_STOP
from .parser import GTFSParser


class GTFStoParquet:
    """Represent a GTFS feed as parquet-ready transit tables.

    The parsed feed is converted into a compact set of dataframes for the main
    transit entities: agencies, routes, stops/stations, and lines. The object
    also keeps metadata used during parsing such as the source path, week and
    year.

    Parameters
    ----------
    path : Path or string
        Path to the GTFS archive or extracted directory.
    crs : str
        Coordinate reference system used for geometry information.
    week : int
        Week identifier associated with the feed.
    year : int
        Year associated with the feed.
    raw : bool, default=False
        Stop after parsing agencies, routes, stops and lines.
    allow_partial_week : bool, default=False
        The week must be fully inside the feed validity period (calendar,
        calendar_dates and feed_info dates); days without service inside the
        period are accepted. If True, convert a week cut by the start or end of
        the period anyway, which gives a partial timetable.
    seed : int, optional
        Seed for the random stop_gid (line_gid are built from them), also
        used when merging other feeds into this one. None (default) draws
        different ids at each conversion; the same seed gives the same ids
        for the same feed.

    Attributes
    ----------
    agencies : pandas.DataFrame
        Agency metadata, including any grouped route information.
    feedinfo : pandas.DataFrame
        Feed metadata if present in the source GTFS.
    routes : pandas.DataFrame
        Route-level attributes and bounding-box metadata.
    stops : pandas.DataFrame
        Stop metadata used by the transit network.
    stations : pandas.DataFrame
        Station-level summarization derived from stop records.
    lines : pandas.DataFrame
        Network lines connecting stop sequences and route information.
    """

    def __init__(
        self,
        path: str | Path,
        crs: str,
        week: int,
        year: int,
        raw: bool = False,
        allow_partial_week: bool = False,
        seed=None,
    ):
        self.week = week
        self.year = year
        self.crs = crs
        # random ids (stop_gid, and line_gid built from them) are drawn from
        # this generator: a seed makes them repeatable
        self._rng = np.random.default_rng(seed)

        self.path = Path(path)
        self.name = self.path.stem

        parser = GTFSParser(self.path)
        # validate that the week and year are present in the feed
        calendar_stats = parser.calendar_statistics()
        if not (
            (calendar_stats.index.get_level_values("year") == year)
            & (calendar_stats.index.get_level_values("week") == week)
        ).any():
            raise ValueError(f"Week {week} and year {year} are not present in the feed")
        days = calendar_stats.loc[(year, week), "days_of_week"]
        if days != 7:
            self.check_week_in_period(parser, year, week, allow_partial_week)
            transitlog.info(f"{self.name} : service on {days} days in week {week}")
        # times going backwards are errors in the feed, but the timetable is
        # still usable: convert with a warning (negative travel times)
        parser.validate(time_order="warn")
        self.agencies = self.parse_agency(parser)
        self.feedinfo = self.parse_feedinfo(parser)

        self.routes = self.parse_routes(parser)
        self.stops, self.stations = self.parse_stops(parser)
        self.lines = self.parse_lines(parser)

        if raw:
            return

        # force existence between dataframes
        # filter routes from lines and add boundingbox
        self.routes, self.lines = intersect_ids(
            self.routes.reset_index(),
            self.lines,
            left_id="route_gid",
            right_id="route_gid",
        )

        self.routes = self.routes.set_index("route_gid")
        self.routes["bbox"] = self.route_bboxes()

        # clean agency and stops from values not in lines
        agencies, _ = intersect_ids(
            self.agencies.reset_index(),
            self.routes,
            left_id="agency_gid",
            right_id="agency_gid",
        )
        self.agencies = agencies.set_index("agency_gid")
        self.agencies["bbox"] = self.agency_bbox()

        # drop unused stops
        stop_gids = pd.concat(
            [self.lines["from_stop"], self.lines["to_stop"]], ignore_index=True
        ).drop_duplicates()

        self.stops = self.stops.loc[self.stops.index.isin(stop_gids)]

    # -----------------------------
    # save to parquet

    @staticmethod
    def check_week_in_period(
        parser: GTFSParser, year: int, week: int, allow_partial_week: bool = False
    ) -> None:
        """Raise if the week is not fully inside the feed validity period.

        Days without service inside the period are accepted (for instance a
        network without Sunday service), but a week cut by the start or end of
        the period would give a partial timetable without warning.
        """
        monday = pd.Timestamp.fromisocalendar(year, week, 1)
        sunday = monday + pd.Timedelta(days=6)
        period = parser.service_period()
        if period is not None and period[0] <= monday and period[1] >= sunday:
            return

        if period is None:
            detail = "the feed validity period is unknown"
        else:
            detail = (
                f"the feed is valid from {period[0]:%Y-%m-%d} to {period[1]:%Y-%m-%d}"
            )
        message = (
            f"Week {week} of {year} ({monday:%Y-%m-%d} to {sunday:%Y-%m-%d}) is "
            f"not fully covered by the feed: {detail}"
        )
        if not allow_partial_week:
            raise ValueError(
                message + ", use allow_partial_week=True to convert it anyway"
            )
        transitlog.warning(message + ", the timetable may be partial")

    @staticmethod
    def _init_path(path, year, week):
        if not path.is_dir():
            path.mkdir()

        name = "year=" + str(year)
        new_path = path / name
        if not new_path.is_dir():
            new_path.mkdir()

        name = "week=" + str(week)
        new_path = new_path / name
        if not new_path.is_dir():
            new_path.mkdir()

        return new_path

    def init_parquet_paths(self, path: str | Path) -> tuple[Path, Path, Path]:
        """init subpath in path, return paths for Agency, Stops and Lines"""

        path = Path(path)
        line_path = path / "Lines"
        line_path = self._init_path(line_path, self.year, self.week)

        agency_path = path / "Agencies"
        agency_path = self._init_path(agency_path, self.year, self.week)

        stop_path = path / "Stops"
        stop_path = self._init_path(stop_path, self.year, self.week)

        return agency_path, stop_path, line_path

    @staticmethod
    def new_file_path(path: Path, separator="_", name="data") -> Path:
        """create a new filepath in a directory"""

        # find all file integers
        names = [f.stem.split(separator) for f in path.glob("*.parquet")]
        names = [
            int(x[1])
            for x in names
            if (len(x) == 2 and x[1].isdigit() and x[0] == name)
        ]

        if len(names) > 0:
            index = max(names) + 1
        else:
            index = 0
        filename = name + separator + str(index) + ".parquet"
        new_path = path / filename
        return new_path

    @staticmethod
    def pack_routes(routes: pd.DataFrame) -> pd.DataFrame:
        """Pack routes in ListArray of ls.."""

        packed = routes.sort_values("agency_gid").copy()

        if packed.index.name == "route_gid":
            packed = packed.reset_index()

        packed["routes"] = ls.struct_array(packed.drop(columns=["agency_gid"]))
        packed = packed.sort_values("agency_gid")[["routes", "agency_gid"]]
        packed = ls.list_array(
            packed["routes"], packed["agency_gid"], ignore_index=False
        )

        return packed.to_frame("routes")

    @staticmethod
    def _clear_parquet_files(path: Path) -> None:
        """Delete existing parquet files at path."""

        for f in path.glob("*.parquet"):
            f.unlink()

    def _add_partition_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add year and week columns and Parquet metadata to a table."""

        data = data.assign(year=self.year, week=self.week)
        return add_metadata(data, self.year, self.week)

    @staticmethod
    def _table_file_path(path: str | Path, filename: str, overwrite: bool) -> Path:
        """Resolve a table output file and reject accidental replacement."""

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        file_path = path / filename
        if file_path.exists() and not overwrite:
            raise FileExistsError(f"Parquet file already exists: {file_path}")
        return file_path

    def _agencies_with_routes(self) -> pd.DataFrame:
        routes = self.pack_routes(self.routes)

        if "routes" in self.agencies.columns:
            agencies = self.agencies.drop(columns=["routes"])
        else:
            agencies = self.agencies

        agencies = agencies.join(routes, how="left")

        if len(self.feedinfo) > 0:
            feedinfo = self.feedinfo.loc[self.feedinfo.index.repeat(len(agencies))]
            feedinfo.index = agencies.index
            agencies.loc[:, feedinfo.columns] = feedinfo

        return agencies

    @staticmethod
    def _agency_ids(data: pd.DataFrame) -> pd.Series:
        """Return agency IDs from a column or named index."""

        if "agency_gid" in data.columns:
            return data["agency_gid"]
        if data.index.name == "agency_gid":
            return pd.Series(data.index, index=data.index)
        raise ValueError("Dataset table must contain an agency_gid column or index")

    def agencies_to_parquet(self, path: Path, overwrite: bool = False) -> None:
        """Save agencies, routes and feed_info to Parquet at Path."""

        file_path = self._table_file_path(path, "agencies.parquet", overwrite)
        agencies = self._add_partition_columns(self._agencies_with_routes())
        agencies.to_parquet(file_path, index=True)

    def stops_to_parquet(self, path: Path, overwrite: bool = False) -> None:
        """Save stops to a Parquet file in Path."""
        file_path = self._table_file_path(path, "stops.parquet", overwrite)
        stops = self._add_partition_columns(self.stops)
        stops.to_parquet(file_path, index=True)

    def lines_to_parquet(self, path: Path, overwrite: bool = False) -> None:
        """Save lines to a Parquet file in Path."""
        file_path = self._table_file_path(path, "lines.parquet", overwrite)
        lines = self._add_partition_columns(self.lines)
        lines.to_parquet(file_path, index=False)

    def to_dataset(self, path: str | Path, overwrite: bool = False) -> None:
        """Write agencies, stops, and lines as Hive-partitioned Parquet datasets.

        Data is partitioned by year and week under each table directory.
        By default, rows for agency IDs already in each table's partition are
        skipped. If ``overwrite`` is True, the matching partition is replaced.
        """

        path = Path(path)
        tables = (
            ("Agencies", self._agencies_with_routes(), True),
            ("Stops", self.stops, True),
            ("Lines", self.lines, False),
        )
        datasets = []

        for name, data, preserve_index in tables:
            table_path = path / name
            partition_path = table_path / f"year={self.year}" / f"week={self.week}"

            existing_files = list(partition_path.rglob("*.parquet"))
            if existing_files and not overwrite:
                existing = ds.dataset(partition_path, format="parquet").to_table(
                    columns=["agency_gid"]
                )
                existing_agency_ids = set(existing.column("agency_gid").to_pylist())
                agency_ids = self._agency_ids(data)
                data = data.loc[~agency_ids.isin(existing_agency_ids)]

            data = self._add_partition_columns(data)
            if isinstance(data, gpd.GeoDataFrame):
                table = pa.table(data.to_arrow(index=preserve_index))
            else:
                table = pa.Table.from_pandas(data, preserve_index=preserve_index)

            datasets.append((table_path, table, existing_files))

        for table_path, table, existing_files in datasets:
            if overwrite and table.num_rows == 0:
                filesystem = pafs.LocalFileSystem()
                for file_path in existing_files:
                    filesystem.delete_file(str(file_path))

            if table.num_rows == 0:
                continue

            ds.write_dataset(
                table,
                table_path,
                format="parquet",
                partitioning=["year", "week"],
                partitioning_flavor="hive",
                basename_template=f"data-{uuid4().hex}-{{i}}.parquet",
                existing_data_behavior=(
                    "delete_matching" if overwrite else "overwrite_or_ignore"
                ),
            )

    def to_parquet(self, path: str | Path, overwrite: bool = False):
        """Save each table as a single Parquet file in the output directory.

        Existing files are replaced only when ``overwrite`` is True.
        """

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if not overwrite:
            filenames = ("agencies.parquet", "stops.parquet", "lines.parquet")
            existing_files = [
                path / filename for filename in filenames if (path / filename).exists()
            ]
            if existing_files:
                raise FileExistsError(
                    f"Parquet file already exists: {existing_files[0]}"
                )

        self.agencies_to_parquet(path, overwrite=overwrite)
        self.stops_to_parquet(path, overwrite=overwrite)
        self.lines_to_parquet(path, overwrite=overwrite)

    # -----------------------------
    # merge other GTFStoParquet object

    @staticmethod
    def _merge_file(
        df: pd.DataFrame | pd.Series,
        other: pd.DataFrame | pd.Series,
        column: str | None = None,
        seed=None,
    ) -> tuple[pd.DataFrame | pd.Series, pd.Series]:
        """Append other to df, renumbering indices of other to avoid collisions.

        Return the new dataframe or series and the mapping from old to new
        indices for other."""

        new_other = other.copy()

        if column is not None and column in other.columns and column in df.columns:
            remap = other[column]
            mapper = renumber_ids(remap, df[column], seed=seed)
        elif column is None:
            remap = pd.Series(other.index)
            mapper = renumber_ids(remap, pd.Series(df.index), seed=seed)
        else:
            raise ValueError("Column must be in both dataframes or None to remap index")

        if len(mapper) == 0:
            result = pd.concat([df, other], ignore_index=False)
            return result, mapper

        remap = remap.map(mapper).fillna(remap)

        if column is None:
            new_other.index = remap.values
        else:
            new_other[column] = remap

        result = pd.concat([df, new_other], ignore_index=False)
        result.index.name = df.index.name

        return result, mapper

    def merge(self, other: "GTFStoParquet") -> None:
        """Merge another GTFStoParquet object into this one, renumbering ids to
        avoid collisions"""

        seed = getattr(self, "_rng", None)

        # merge agencies
        self.agencies, agency_mapper = self._merge_file(
            self.agencies, other.agencies, seed=seed
        )

        other_stops = other.stops.copy()
        other_routes = other.routes.copy()
        other_lines = other.lines.copy()

        # remap agency_gid in the other stops, routes and lines only: the
        # colliding values also exist in self and must keep their meaning there
        if len(agency_mapper) > 0:
            transitlog.info(
                f"Renumbering {len(agency_mapper)} agency values to avoid collisions"
            )
            for frame in (other_stops, other_routes, other_lines):
                frame["agency_gid"] = (
                    frame["agency_gid"].map(agency_mapper).fillna(frame["agency_gid"])
                )

        self.stops, stop_mapper = self._merge_file(self.stops, other_stops, seed=seed)
        self.routes, route_mapper = self._merge_file(
            self.routes, other_routes, seed=seed
        )

        # remap from_stop, to_stop and route_gid in lines to match new ids
        if len(stop_mapper) > 0:
            transitlog.info(
                f"Renumbering {len(stop_mapper)} stop values to avoid collisions"
            )
            other_lines["from_stop"] = (
                other_lines["from_stop"]
                .map(stop_mapper)
                .fillna(other_lines["from_stop"])
            )
            other_lines["to_stop"] = (
                other_lines["to_stop"].map(stop_mapper).fillna(other_lines["to_stop"])
            )

        if len(route_mapper) > 0:
            transitlog.info(
                f"Renumbering {len(route_mapper)} route values to avoid collisions"
            )
            other_lines["route_gid"] = (
                other_lines["route_gid"]
                .map(route_mapper)
                .fillna(other_lines["route_gid"])
            )

        self.lines, _ = self._merge_file(
            self.lines, other_lines, column="line_gid", seed=seed
        )

    # -----------------------------
    # FeedInfo.txt parser

    def parse_feedinfo(self, parser: GTFSParser) -> pd.DataFrame:
        """Return a dataframe with optionnal feed_info"""
        feedinfo = parser.get_feedinfo()
        return feedinfo.data

    # -----------------------------
    # Agency.txt parser

    def agency_bbox(self) -> pd.Series:
        """return the bounding box of all lines per agency_gid"""
        if self.lines is None:
            raise ValueError("Lines must be parsed before adding agency bounding boxes")

        return group_boundingbox(self.lines, groupby="agency_gid")

    def parse_agency(self, parser: GTFSParser) -> pd.DataFrame:
        """Reads the agency.txt file from the GTFS zip file and returns a DataFrame"""

        agency = parser.get_agency().data

        # create unique gid based on name and timezone
        agency["agency_gid"] = hash_ids(
            agency, columns=["agency_name", "agency_timezone"]
        )

        # Agency_id is optional, fill with agency_name
        agency.loc[agency.agency_id.isna(), "agency_id"] = agency["agency_name"]

        return agency.set_index("agency_gid")

    # -----------------------------
    # Routes.txt parser

    def parse_routes(self, parser: GTFSParser) -> pd.DataFrame:
        """Returns a DataFrame grouped by agency"""

        routes = parser.get_routes().data

        if self.agencies is None:
            raise ValueError("Agencies must be parsed before routes")

        # agency_id is optional in routes.txt only if there is one agency
        missing_agency = routes["agency_id"].isna()
        if missing_agency.any():
            if len(self.agencies) != 1:
                raise ValueError(
                    "agency_id is required in routes.txt when there are "
                    "several agencies"
                )
            routes.loc[missing_agency, "agency_id"] = self.agencies["agency_id"].iloc[0]

        # create route name
        routes["name"] = routes["route_short_name"]
        routes.loc[routes.name.isna(), "name"] = routes["route_long_name"]
        routes.loc[routes.route_short_name.notna(), "route_long_name"] = pd.NA
        del routes["route_short_name"]

        # change continuous_ to routes_ to avoid name duplication with stop_times values
        if "continuous_drop_off" in routes.columns:
            routes = routes.rename(columns={"continuous_drop_off": "routes_drop_off"})
        if "continuous_pickup" in routes.columns:
            routes = routes.rename(columns={"continuous_pickup": "routes_pickup"})

        # unique gid for routes
        routes["route_gid"] = hash_ids(routes, ["agency_id", "route_id"])

        # add agency_gid
        routes = pd.merge(
            routes,
            self.agencies.reset_index()[["agency_gid", "agency_id", "agency_name"]],
            on="agency_id",
            how="left",
        )

        routes = routes.drop(columns=["route_sort_order", "agency_id"])
        return routes.set_index("route_gid")

    def route_bboxes(self) -> pd.Series:
        """return a dataframe with route_gid as index and bbox struc values"""
        if self.lines is None:
            raise ValueError("Lines must be parsed before adding route bounding boxes")

        return group_boundingbox(self.lines, groupby="route_gid")

    # -----------------------------
    # Stops.txt parser

    def stations(self, stations: pd.DataFrame) -> pd.DataFrame:
        """convert stops to stations"""
        return stations

    def simple_stops(self, stops: pd.DataFrame) -> pd.DataFrame:
        """create simple stops"""
        df = stops.copy()
        df.loc[:, "stop_gid"] = random_ids(len(df), seed=getattr(self, "_rng", None))

        df.loc[:, "geometry"] = Points(stops.stop_lon, stops.stop_lat, crs=4326)
        df = df.set_index("stop_gid")
        df = df.drop(columns=["location_type", "stop_lat", "stop_lon"])
        df = df.set_geometry("geometry", crs=4326)

        return df

    def parse_stops(self, parser: GTFSParser) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = parser.get_stops().data
        levels = parser.get_levels()

        if levels.empty:
            df.loc[:, "level_index"] = levels.data["level_index"]
            df.loc[:, "level_name"] = levels.data["level_name"]
        else:
            # stops without level_id keep empty level values
            df = pd.merge(df, levels.data, on="level_id", how="left")
        df = df.drop(columns="level_id")

        # an empty location_type means 0 (stop or platform)
        location_type = df["location_type"].fillna(0)
        stations = self.stations(df.loc[location_type > 0])
        stops = self.simple_stops(df.loc[location_type == 0])

        # TODO : update stop_locations in stops

        return stops, stations

    # ----------------------------------------------------------------------
    # Trips.txt functions

    @staticmethod
    def time_for_day(day: pd.Series) -> pd.Series:
        return 24 * 3600 * day.dt.weekday

    def _warn_unknown_services(self, parser: GTFSParser, trips: pd.DataFrame) -> None:
        """Warn about trips whose service_id is in neither calendar.txt nor
        calendar_dates.txt: they have no service day and are dropped."""

        known = set()
        for calendar in (parser.get_calendar(), parser.get_calendardates()):
            data = calendar.data
            if data is not None and "service_id" in data.columns:
                known.update(data["service_id"].dropna().unique())

        service_ids = trips["service_id"]
        unknown = service_ids.loc[~service_ids.isin(known)].dropna()
        if len(unknown) == 0:
            return None

        ids = unknown.drop_duplicates()
        examples = ", ".join(repr(str(i)) for i in ids.head(5))
        message = (
            f"{self.name} : {len(unknown)} trips dropped, their service_id is "
            f"not in calendar.txt or calendar_dates.txt (e.g. {examples})"
        )
        # a frequent feed error: the same id with extra spaces
        stripped = ids.astype(str).str.strip()
        spaces = int((stripped.isin(known) & (stripped != ids.astype(str))).sum())
        if spaces:
            message += f"; {spaces} of these service_id differ only by spaces"
        transitlog.warning(message)
        return None

    def parse_trips(self, parser: GTFSParser) -> pd.DataFrame:
        """Parse trips and add calendar/calendar_dates days for week"""

        trips = parser.get_trips().data
        services = parser.merged_calendars()
        if len(services) == 0:
            raise ValueError(
                f"{self.name} has no service for {self.week}/{self.year} week"
            )

        self._warn_unknown_services(parser, trips)

        # filter for week and year
        services = services.loc[
            (services.week == self.week) & (services.year == self.year)
        ]

        # map day to time
        services["time"] = self.time_for_day(services["date"])

        # expand trips
        trips = trips.merge(services, how="right", on="service_id")

        if "trip_short_name" in trips.columns:
            del trips["trip_short_name"]

        # create a ListArray of times per service_id
        trips = trips.sort_values(["trip_id", "time"], ascending=True)
        df = trips.drop_duplicates(subset="trip_id", keep="first", ignore_index=True)
        df = df.drop(columns=["time", "week", "year", "service_id", "date"])
        df.loc[:, "time"] = ls.list_array(
            trips["time"], ids=trips["trip_id"], ignore_index=True
        )

        # add routes columns
        cols = [
            "name",
            "route_id",
            "route_type",
            "agency_gid",
            "routes_pickup",
            "routes_drop_off",
            "agency_name",
        ]
        df = df.merge(self.routes[cols].reset_index(), on="route_id")
        df = df.drop(columns=["route_id", "block_id"])

        return df

    # ----------------------------------------------------------------------
    # Shapes.txt functions

    @staticmethod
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
        df.loc[df._max > df._shpmax, "shape_dist"] = (
            df["shape_dist"] * df._shpmax / df._max
        )
        return df.drop(columns=["_max", "_shpmax"])

    def parse_shapes(
        self, parser: GTFSParser, shape_ids: pd.Series = None
    ) -> pd.DataFrame:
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
        df = (
            shapes[["shape_id"]]
            .drop_duplicates(subset="shape_id")
            .reset_index(drop=True)
        )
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

    # ----------------------------------------------------------------------
    # Stoptimes.txt functions

    @staticmethod
    def normalize_sequence(sequence: pd.DataFrame) -> pd.DataFrame:
        """Update stop_sequences to normalized form: starts at 0, increment by 1,
        last stop is 65535."""
        df = sequence.to_frame("seqid").copy()
        df["seq"] = 1
        df["seq"] = df.groupby("seqid")["seq"].cumsum() - 1
        df["max"] = df.groupby("seqid")["seq"].transform("max")
        df.loc[df["max"] == df.seq, "seq"] = LAST_STOP

        return df["seq"].astype(pd.ArrowDtype(pa.uint16()))

    @staticmethod
    def to_seconds(df):
        """Return seconds from midnight for a time string in the format HH:MM:SS
        or H:MM:SS. Handle times higher than 24:00:00."""
        array = pa.array(df, from_pandas=True, type=pa.string())

        # first 0 is optional per spec, force to 8 caracters
        array = pc.ascii_lpad(array, 8, "0")
        array = pc.binary_replace_slice(array, start=2, stop=3, replacement=b"")
        array = pc.binary_replace_slice(array, start=4, stop=5, replacement=b"")

        array = pc.cast(array, pa.int64(), safe=False)

        hours = pc.floor(pc.divide(array, 10000))
        minutes = pc.floor(
            pc.divide(pc.subtract(array, pc.multiply(hours, 10000)), 100)
        )
        sec = pc.subtract(
            array, pc.add(pc.multiply(hours, 10000), pc.multiply(minutes, 100))
        )

        result = pc.add(sec, pc.add(pc.multiply(hours, 3600), pc.multiply(minutes, 60)))

        # signed dtype: downstream arrival/departure subtractions rely on
        # negative differences to detect schedule conflicts, which an
        # unsigned type would silently wrap around instead of representing
        return pd.Series(result, df.index, dtype="int32[pyarrow]")

    @staticmethod
    def _split_conflicting_lines(lines: pd.DataFrame) -> pd.DataFrame:
        """Split line_gid groups with overlapping schedules into separate ids.

        ``lines`` must have one row per seq_id with ``line_gid``, ``arrival``,
        ``departure`` and ``_first_dep`` columns. Trips sharing a ``line_gid``
        are sorted by their first departure; whenever a trip's departure
        occurs before the previous trip's arrival at any shared stop, the
        conflicting trips are re-hashed to a new ``line_gid``. This repeats
        until no line_gid group has an internal conflict left.

        Shared by get_line_id and get_line_id_old (and any other line_gid
        signature scheme), since the conflict-resolution logic is identical
        regardless of how the initial line_gid was derived.
        """

        lines = lines.copy()
        # a hash-based line_gid can exceed int64 range, so ids are kept as
        # uint64[pyarrow] throughout (also lets get_line_id_old share the
        # same re-hashing scheme instead of an unsafe max()+1 increment)
        lines["line_gid"] = lines["line_gid"].astype("uint64[pyarrow]")

        while True:
            lines = GTFStoParquet._sort_by_content(
                lines.drop(columns="_order", errors="ignore")
            )

            prev_arrival = lines.groupby("line_gid", sort=False)["arrival"].shift(1)
            prev_arrival = prev_arrival.where(prev_arrival.notna(), lines["arrival"])

            min_diff = (
                lines["departure"]
                .listarray.subtract(prev_arrival)
                .listarray.aggregate("min")
            )
            conflict = min_diff < 0

            if not conflict.any():
                break

            bad_line_gids = lines.loc[conflict, "line_gid"].drop_duplicates().to_list()
            # re-hash conflicting line_gid with a salt to derive new unique ids,
            # avoiding uint64 overflow from incrementing near-max hash values
            remap_df = pd.DataFrame(
                {"line_gid": bad_line_gids, "_salt": range(len(bad_line_gids))}
            )
            new_gids = pd.util.hash_pandas_object(remap_df, index=False).astype(
                "uint64[pyarrow]"
            )
            remap = dict(zip(bad_line_gids, new_gids, strict=True))
            lines.loc[conflict, "line_gid"] = lines.loc[conflict, "line_gid"].map(remap)

        return lines

    @staticmethod
    def _list_rows(series: pd.Series):
        """Read rows of an int ListArray series as 2D numpy arrays.

        The lists are converted to numpy once; the returned function takes
        row positions whose lists have the same length (a line_gid group)
        and returns an int64 array of shape (len(positions), list_length).
        Much faster than selecting the rows in pandas for each group.
        """

        pa_arr = series.array._pa_array
        if isinstance(pa_arr, pa.ChunkedArray):
            pa_arr = pa_arr.combine_chunks()
        values = pc.list_flatten(pa_arr).to_numpy(zero_copy_only=False)
        values = values.astype("int64")
        lengths = pc.fill_null(pc.list_value_length(pa_arr), 0)
        offsets = np.concatenate(
            ([0], np.cumsum(lengths.to_numpy(zero_copy_only=False)))
        )

        def rows(positions: np.ndarray) -> np.ndarray:
            positions = np.asarray(positions)
            if len(positions) == 0:
                return np.empty((0, 0), dtype="int64")
            width = offsets[positions[0] + 1] - offsets[positions[0]]
            return values[offsets[positions][:, None] + np.arange(width)]

        return rows

    @staticmethod
    def _content_order(lines: pd.DataFrame) -> np.ndarray:
        """Rank of each trip within its line_gid group, from its content only.

        Trips are ordered by their departure times (first stop first), then
        arrival times, then service days (``_days`` hash column, if present),
        so that splitting does not depend on the order of trips in the file.
        Trips of a line_gid group share a stop pattern: their lists have the
        same length.
        """

        order = np.zeros(len(lines), dtype=np.int64)
        days = (
            lines["_days"].to_numpy(dtype="uint64")
            if "_days" in lines.columns
            else np.zeros(len(lines), dtype="uint64")
        )
        departure_rows = GTFStoParquet._list_rows(lines["departure"])
        arrival_rows = GTFStoParquet._list_rows(lines["arrival"])
        groups = lines.groupby("line_gid", sort=False).indices
        for positions in groups.values():
            departures = departure_rows(positions)
            arrivals = arrival_rows(positions)
            # np.lexsort sorts by the last key first
            keys = [days[positions]]
            keys += [arrivals[:, j] for j in reversed(range(arrivals.shape[1]))]
            keys += [departures[:, j] for j in reversed(range(departures.shape[1]))]
            order[positions] = np.argsort(np.lexsort(keys), kind="stable")
        return order

    @staticmethod
    def _sort_by_content(lines: pd.DataFrame) -> pd.DataFrame:
        """Sort trips by line_gid, then by content (see _content_order)."""
        if "_order" not in lines.columns:
            lines = lines.assign(_order=GTFStoParquet._content_order(lines))
        return lines.sort_values(["line_gid", "_order"], kind="stable")

    @staticmethod
    def _split_conflicting_lines_min_groups(lines: pd.DataFrame) -> pd.DataFrame:
        """Single-pass alternative that minimizes the number of line_gid groups.

        This is the "minimum number of resources/vehicles" interval
        partitioning problem, but using the *exact* per-stop compatibility
        test (a candidate trip can extend a sub-line only if its departure
        is at or after that sub-line's last-assigned-trip arrival at every
        shared stop - the same elementwise check as _split_conflicting_lines),
        not a coarser whole-trip first-departure/last-arrival reduction
        (which is stricter than necessary and can over-split schedules with
        varying dwell/travel times between stops).

        Within each original line_gid group, trips are processed in order of
        first departure. For each trip, every currently open sub-line is
        checked in one vectorized numpy comparison against the trip's
        departure array; among the compatible ones, the trip joins the
        sub-line whose last arrival is the "tightest fit" (largest maximum
        value), keeping sub-lines with more slack open for later trips -
        otherwise a new sub-line is opened. Because compatibility here is
        transitive along a chain (each trip's own arrival dominates its own
        departure at every stop, since dwell/travel times are >= 0), it is
        only ever necessary to compare a candidate trip against the *last*
        trip assigned to a sub-line, not the whole history.

        This produces the same or fewer sub-lines than
        _split_conflicting_lines, without the repeated re-hashing rounds
        that method needs to converge.

        Important for shortest-path search: fewer line_gid groups means
        fewer distinct lines/edges to traverse, without sacrificing
        correctness (no two trips sharing a line_gid overlap at any stop).
        """

        lines = lines.copy()
        lines["line_gid"] = lines["line_gid"].astype("uint64[pyarrow]")
        lines = GTFStoParquet._sort_by_content(lines)
        lines = lines.reset_index(drop=True)

        sub_line = np.empty(len(lines), dtype=np.int64)

        departure_rows = GTFStoParquet._list_rows(lines["departure"])
        arrival_rows = GTFStoParquet._list_rows(lines["arrival"])
        # positions of each group in table order (lines has a RangeIndex)
        for positions in lines.groupby("line_gid", sort=False).indices.values():
            departures = departure_rows(positions)
            arrivals = arrival_rows(positions)

            n_rows = len(positions)
            assignment = np.empty(n_rows, dtype=np.int64)

            # last-assigned-trip arrival array for each currently open
            # sub-line, pre-allocated once (at most n_rows chains can ever
            # be open) and updated in place - avoids rebuilding a fresh
            # matrix (np.vstack) on every row
            chain_arrival = np.empty((n_rows, arrivals.shape[1]), dtype=np.int64)
            # cached max of each open chain's last arrival, so picking the
            # "tightest fit" doesn't recompute .max(axis=1) over the full
            # chain matrix on every row
            chain_tightness = np.empty(n_rows, dtype=np.int64)
            n_chains = 0

            for row in range(n_rows):
                chosen = -1
                if n_chains:
                    open_chains = chain_arrival[:n_chains]
                    compatible = np.flatnonzero(
                        np.all(departures[row] >= open_chains, axis=1)
                    )
                    if compatible.size == 1:
                        chosen = int(compatible[0])
                    elif compatible.size > 1:
                        # tightest fit: prefer the sub-line closest to being
                        # "full", keeping looser sub-lines open for later
                        # trips
                        tightness = chain_tightness[compatible]
                        chosen = int(compatible[np.argmax(tightness)])

                if chosen == -1:
                    chosen = n_chains
                    n_chains += 1

                chain_arrival[chosen] = arrivals[row]
                chain_tightness[chosen] = arrivals[row].max()
                assignment[row] = chosen

            sub_line[positions] = assignment

        combo = pd.DataFrame(
            {"line_gid": lines["line_gid"].to_numpy(), "_sub": sub_line}
        )
        # assign via .to_numpy(): hash_pandas_object returns a default
        # RangeIndex, while `lines` keeps its sort_values-reordered index, so
        # a direct Series assignment would silently misalign by label
        lines["line_gid"] = pd.util.hash_pandas_object(combo, index=False).to_numpy()
        lines["line_gid"] = lines["line_gid"].astype("uint64[pyarrow]")

        return lines

    @staticmethod
    def _finalize_line_gid(
        lines: pd.DataFrame,
        splitter=None,
    ) -> pd.Series:
        """Resolve overlapping schedules and
        return the final seq_id -> line_gid mapping.

        ``lines`` must have one row per seq_id with seq_id, line_gid,
        arrival, departure and _first_dep columns. ``splitter`` defaults to
        the iterative _split_conflicting_lines implementation.
        """

        splitter = splitter or GTFStoParquet._split_conflicting_lines
        lines = splitter(lines)
        return lines.set_index("seq_id")["line_gid"]

    @staticmethod
    def line_id(
        sequence: pd.DataFrame,
        split_by: bool | str = False,
        conflict_strategy: str = "min_groups",
    ) -> pd.Series:
        """Map each seq_id to a line_gid.
        A line_gid groups trips with the same stop pattern and non-overlapping times.

        Parameters
        ----------
        sequence : pd.DataFrame
            must contain seq_id, stop_gid, stop_sequence, departure, arrival columns,
            plus split_by column and direction_id .
        split_by : bool | str, default False
            if True, trips sharing an identical stop pattern but with a different
            route_gid are assigned different line_gid values.
            if a string, it specifies the column name to split by.
        conflict_strategy : {"min_groups", "iterative"}, default "min_groups"
            how to resolve overlapping schedules within a shared stop pattern:

            - "min_groups": single-pass greedy interval partitioning, uses the
              minimum possible number of line_gid groups (recommended, e.g. for
              shortest-path search where fewer lines/edges is preferable).
            - "iterative": repeatedly re-sorts/re-hashes conflicting groups
              until none overlap; also produces a minimal grouping but with a
              while loop and more overhead.
        """

        cols = ["seq_id", "stop_gid", "stop_sequence", "departure", "arrival"]
        if isinstance(split_by, str):
            if split_by not in sequence.columns:
                raise ValueError(f"Column {split_by!r} not found in the DataFrame")

            cols = [*cols, split_by]

        if "time" in sequence.columns:  # service days of each trip
            cols = [*cols, "time"]
        df = sequence[cols].copy()

        # Build the ordered stop-pattern ListArray and hash it: a unique value per
        # distinct sequence of stops, taking stop order into account.
        stop_pattern = ls.list_array(df["stop_gid"], df["seq_id"], ignore_index=True)
        departure = ls.list_array(
            df["departure"], offsets=stop_pattern, ignore_index=True
        )
        arrival = ls.list_array(df["arrival"], offsets=stop_pattern, ignore_index=True)

        lines = df[["seq_id"]].drop_duplicates(ignore_index=True)
        lines["line_gid"] = ls.hash_list_array(stop_pattern)

        if isinstance(split_by, str):
            split_by_col = df.drop_duplicates("seq_id", ignore_index=True)[split_by]
            combo = pd.DataFrame(
                {
                    "line_gid": lines["line_gid"].to_numpy(),
                    split_by: split_by_col.to_numpy(),
                }
            )
            lines["line_gid"] = pd.util.hash_pandas_object(combo, index=False).astype(
                "uint64[pyarrow]"
            )

        lines["arrival"] = arrival
        lines["departure"] = departure
        lines["_first_dep"] = lines["departure"].listarray.get(0)
        if "time" in df.columns:
            days = df.drop_duplicates("seq_id", ignore_index=True)["time"]
            lines["_days"] = ls.hash_list_array(days).to_numpy()

        try:
            splitter = {
                "min_groups": GTFStoParquet._split_conflicting_lines_min_groups,
                "iterative": GTFStoParquet._split_conflicting_lines,
            }[conflict_strategy]
        except KeyError:
            raise ValueError(
                f"Unknown conflict_strategy {conflict_strategy!r}, expected one of "
                "'min_groups', 'iterative'"
            ) from None

        return GTFStoParquet._finalize_line_gid(lines, splitter)

    @staticmethod
    def get_line_id_old(sequence: pd.DataFrame) -> pd.Series:
        """Map each seq_id to a line_gid.
        A line_gid groups trips with the same stop pattern and non-overlapping times.

        Kept for comparison/testing against get_line_id; uses a custom aggregated
        stop-position signature instead of hash_list_array.
        """

        cols = ["seq_id", "stop_gid", "stop_sequence", "departure", "arrival"]
        df = sequence[cols].copy()

        # Build a stable stop-pattern signature (same logic, lighter intermediate state)
        codes, _ = pd.factorize(df["stop_gid"], sort=False)
        pos_stop = (
            (pd.Series(codes, index=df.index) * 100000)
            .div(1 + df["stop_sequence"])
            .round(0)
            .astype("int64[pyarrow]")
        )

        # Aggregate once by seq_id
        departure = ls.list_array(df["departure"], df["seq_id"], ignore_index=True)
        arrival = ls.list_array(df["arrival"], offsets=departure, ignore_index=True)
        pos = ls.list_array(pos_stop, offsets=departure, ignore_index=True)

        lines = df[["seq_id"]].drop_duplicates(ignore_index=True)
        lines["line_gid"] = pos.listarray.aggregate("sum")
        lines["arrival"] = arrival
        lines["departure"] = departure
        lines["_first_dep"] = lines["departure"].listarray.get(0)

        return GTFStoParquet._finalize_line_gid(lines)

    @staticmethod
    def is_invalid_dist(distance: pd.Series, sequence: pd.DataFrame) -> pd.Series:
        """test if shape_dist_travelled is always increasing or na"""

        mask_next = distance > distance.shift(-1).fillna(0)
        mask_prev = distance < distance.shift(1).fillna(0)

        # case 1 : distance is na, set to invalid
        m1 = distance.isna()

        # case 2 : sequence is neither 0 or last point, compare to previous and
        # next distance
        m2 = (sequence.between(0, LAST_STOP, "neither")) & ((mask_next) | (mask_prev))

        # case 3 : first point and next distance lower
        m3 = (sequence == 0) & (mask_next)

        # case 3 : last point and previous distance higher
        m4 = (sequence == LAST_STOP) & (mask_prev)

        return m1 | ((distance.notna()) & ((m2) | (m3) | (m4)))

    @staticmethod
    def interpolate_times(stops: pd.DataFrame) -> pd.DataFrame:
        """Fill missing arrival and departure seconds.

        A stop with only one of the two times gets the same value for both.
        A stop with no time is linearly interpolated by stop position between
        the surrounding timed stops. ``stops`` must be sorted by trip and stop
        sequence, with times at the first and last stop of each trip (as
        checked by GTFSStopTimesParser.validate), so the interpolation never
        crosses two trips.
        """

        arrival = stops["arrival"].fillna(stops["departure"])
        departure = stops["departure"].fillna(stops["arrival"])
        missing = departure.isna()
        if missing.any():
            positions = np.arange(len(stops), dtype="float64")
            known = ~missing.to_numpy()
            filled = np.interp(
                positions,
                positions[known],
                departure.to_numpy(dtype="float64", na_value=np.nan)[known],
            )
            filled = pd.Series(np.round(filled), index=stops.index)
            departure = departure.fillna(filled)
            arrival = arrival.fillna(filled)

        stops["arrival"] = arrival.astype("int32[pyarrow]")
        stops["departure"] = departure.astype("int32[pyarrow]")
        return stops

    def parse_stoptimes(self, parser: GTFSParser, trip_ids: pd.Series) -> pd.DataFrame:
        """Parse Stop Times whose trips_ids are in trip_ids, add seq_id, normalize
        headsign, stop_sequence and shape_dist"""

        stops = parser.get_stoptimes()

        # fix invalid stop_times
        stops.filter_trips(trip_ids)

        stops.set_sequence_id("trip_id", "seq_id")
        stops.drop_duplicate_stops()
        stops.drop_single_sequence()
        stops.drop_invalid_shapedist()

        stops = stops.data
        stops = stops.rename(columns={"shape_dist_traveled": "shape_dist"})

        # convert arrival_time and departure_time to seconds
        stops["arrival"] = self.to_seconds(stops["arrival_time"])
        stops["departure"] = self.to_seconds(stops["departure_time"])
        stops = stops.drop(columns=["departure_time", "arrival_time"])
        stops = self.interpolate_times(stops)

        # stops.loc[:, "seq_id"] = self.sequence_id(stops)
        stops.loc[:, "stop_sequence"] = self.normalize_sequence(stops["seq_id"])

        return stops

    # ----------------------------------------------------------------------
    # Geometry functions

    @staticmethod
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
        _to_pos = df["shape_dist"].listarray.search_sorted(
            df["to_dist"], inclusive=True
        )

        sliced_lon = df["lon"].listarray.slice(start=_from_pos, end=_to_pos)
        sliced_lat = df["lat"].listarray.slice(start=_from_pos, end=_to_pos)

        # interpolate first point
        ratio = df["shape_dist"].listarray.interpolation_ratio(
            _from_pos, df["from_dist"]
        )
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

    def add_geometries(self, arcs, shapes):
        """Add geometries to arcs"""

        # 2 methods : use shapes or connect geometry and to_geometry
        mask = (arcs.shape_id.isna()) | (arcs.from_dist.isna()) | (arcs.to_dist.isna())
        arcs = arcs.rename(columns={"geometry": "geom"})

        # add geometries with shape_id
        df = arcs.loc[~mask, ["from_dist", "to_dist", "shape_id", "line_gid"]]
        if len(df) > 0:
            geoms = self.geoms_from_shapes(df, shapes)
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

        arcs = arcs.drop(
            columns=["shape_id", "from_dist", "to_dist", "geom", "to_geom"]
        )
        arcs = arcs.set_geometry("geometry", crs=4326)
        return arcs

    def stops_on_shapes(
        self, lines: pd.DataFrame, shapes: pd.DataFrame
    ) -> pd.DataFrame:
        """return the missing shape_dist on the shape geometry"""

        line_mask = (lines.shape_id.notna()) & (lines.shape_dist.isna())
        df = lines.loc[line_mask, ["stop_gid", "shape_id", "geometry"]]

        if len(df) == 0:
            return lines["shape_dist"]

        df = df.drop_duplicates()
        df = df.set_geometry("geometry").to_crs(self.crs)

        df = pd.merge(
            df,
            shapes.to_crs(self.crs)["geometry"].to_frame("shape_geometry"),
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

    # ----------------------------------------------------------------------
    # Arc / Lines building functions

    @staticmethod
    def is_on_demand(lines):
        pickup = (lines.continuous_pickup.isna()) | (lines.continuous_pickup == 1)
        drop_off = (lines.continuous_drop_off.isna()) | (lines.continuous_drop_off == 1)
        return ~pickup | ~drop_off

    @staticmethod
    def unique_headsigns(stops: pd.DataFrame) -> pd.DataFrame:
        """Unify trip_headsign and stop_headsign to headsign"""

        if "trip_headsign" in stops.columns and "stop_headsign" in stops.columns:
            stops["headsign"] = stops["trip_headsign"].fillna(stops["stop_headsign"])
            stops = stops.drop(columns=["trip_headsign", "stop_headsign"])
        elif "trip_headsign" in stops.columns:
            stops = stops.rename(columns={"trip_headsign": "headsign"})
        elif "stop_headsign" in stops.columns:
            stops = stops.rename(columns={"stop_headsign": "headsign"})

        return stops

    @staticmethod
    def unique_on_demand(stops=pd.DataFrame) -> pd.DataFrame:
        """unify drop_off and pickup columns from routes and stoptimes"""
        cols = stops.columns
        if "routes_drop_off" not in cols and "routes_pickup" not in cols:
            return stops

        if "routes_drop_off" in cols:
            if "continuous_drop_off" in cols:
                stops.loc[stops.continuous_drop_off.isna(), "continuous_drop_off"] = (
                    stops["routes_drop_off"]
                )
            else:
                stops["continuous_drop_off"] = stops["routes_drop_off"]
            del stops["routes_drop_off"]

        if "routes_pickup" in cols:
            if "continuous_pickup" in cols:
                stops.loc[stops.continuous_pickup.isna(), "continuous_pickup"] = stops[
                    "routes_pickup"
                ]
            else:
                stops["continuous_pickup"] = stops["routes_pickup"]
            del stops["routes_pickup"]

        return stops

    @staticmethod
    def unique_stops(lines, stops, seed=None):
        """Make stop_gid unique for each agency_gid and add agency_gid to stops.

        ``seed`` is passed to random_ids."""

        dup = lines[["stop_id", "agency_gid"]].drop_duplicates()
        df = pd.merge(stops, dup, on="stop_id", how="left").reset_index(drop=True)

        # create unique stop_gid per agency_gid + stop_id
        df.loc[:, "stop_gid"] = random_ids(len(df), seed=seed)
        df["stop_gid"] = df["stop_gid"].astype("uint64[pyarrow]")
        return df.set_index("stop_gid", drop=True)

    @staticmethod
    def expand_days_and_compress(lines):
        """Compress lines by line_gid, results are sorted by line_gid and stop_sequence.

        ``lines`` has one row per trip and stop, with a ``_run_start`` column
        (first departure of the trip). Departure and arrival lists are sorted
        by run start time, day included: lists are chronological and the k-th
        value of every stop of a line_gid belongs to the same run.
        """

        df = lines.sort_values(["line_gid", "stop_sequence"], ignore_index=True)

        merged = df.drop(columns=["departure", "arrival", "time", "_run_start"])
        merged = merged.drop_duplicates(["line_gid", "stop_sequence"], keep="first")
        merged = merged.reset_index(drop=True)

        cols = [
            "line_gid",
            "stop_sequence",
            "departure",
            "arrival",
            "_run_start",
            "time",
        ]
        exploded = df[cols].explode("time")
        exploded["departure"] += exploded["time"]
        exploded["arrival"] += exploded["time"]
        exploded["_run_start"] += exploded["time"]
        del exploded["time"]
        exploded = exploded.sort_values(
            ["line_gid", "stop_sequence", "_run_start"], kind="stable"
        )

        cols = ["line_gid", "stop_sequence"]
        merged.loc[:, "departure"] = ls.list_array(
            exploded["departure"], exploded[cols], ignore_index=True
        )
        merged.loc[:, "arrival"] = ls.list_array(
            exploded["arrival"], exploded[cols], ignore_index=True
        )

        return merged

    @staticmethod
    def to_arcs(lines):
        """Convert to arcs format"""

        # drop unnecessary columns, rename to arcs format
        df = lines.rename(columns={"stop_gid": "from_stop", "shape_dist": "from_dist"})

        cols = [
            "to_stop",
            "to_dist",
            "n_arrival",
            "to_geom",
            "n_stop_seq",
            "n_ligne_gid",
        ]
        df[cols] = df[
            [
                "from_stop",
                "from_dist",
                "arrival",
                "geometry",
                "stop_sequence",
                "line_gid",
            ]
        ].shift(-1, axis=0)

        # drop last arc in line : when line_gid changes
        df = df.loc[df.line_gid == df.n_ligne_gid].copy()

        # arcs keep the stop_sequence of their from stop (0 to n-2): the last
        # stop of a line (LAST_STOP) has no arc starting from it

        # travel time on arc
        df["travel"] = df["n_arrival"].listarray.subtract(df["departure"])

        df = df.drop(columns=["n_ligne_gid", "n_arrival", "n_stop_seq", "arrival"])

        return df

    def parse_lines(self, parser: GTFSParser) -> pd.DataFrame:
        """Make a Trips dataframe, for a week/year"""

        # ------------------------------------------------
        # Prepare trips, add services and routes

        trips = self.parse_trips(parser)

        # ------------------------------------------------
        # parse stoptimes
        df = self.parse_stoptimes(parser, trips["trip_id"])

        # combine with trips
        df = df.merge(trips, how="inner", on="trip_id").drop(columns="trip_id")

        # add data from stops
        self.stops = self.unique_stops(df, self.stops, seed=getattr(self, "_rng", None))
        cols = ["stop_id", "agency_gid", "geometry", "stop_name"]
        df = df.merge(self.stops[cols].reset_index(), on=["stop_id", "agency_gid"])
        del df["stop_id"]

        # unify data from trips, routes and stops
        df = self.unique_headsigns(df)

        # add on_demand boolean
        df = self.unique_on_demand(df)
        df["on_demand"] = self.is_on_demand(df)

        # ------------------------------------------------
        # create shapes

        shapes = self.parse_shapes(
            parser, df["shape_id"] if "shape_id" in df.columns else None
        )

        # update stop_times with missing shape_dist from shapes
        if shapes is not None:
            df, shapes = intersect_ids(df, shapes, left_id="shape_id", drop_left=False)
            projected = self.stops_on_shapes(df, shapes)
            df.loc[projected.index, "shape_dist"] = projected
            df = self.correct_short_shapedist(shapes, df)

            mask = self.is_invalid_dist(df["shape_dist"], df["stop_sequence"])
            df.loc[mask, "shape_dist"] = pd.NA
        else:
            df["shape_dist"] = pd.NA
            df["shape_id"] = pd.NA

        # ------------------------------------------------
        # create lines / arcs
        # add line index
        line_ids = self.line_id(df, split_by="route_gid").to_frame("line_gid")
        df = pd.merge(df, line_ids, left_on="seq_id", right_index=True)
        df["_run_start"] = df.groupby("seq_id")["departure"].transform("min")
        del df["seq_id"]

        df = self.expand_days_and_compress(df)
        df = self.to_arcs(df)
        df = self.add_geometries(df, shapes)

        return df
