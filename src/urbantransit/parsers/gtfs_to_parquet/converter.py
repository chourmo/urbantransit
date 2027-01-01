"""GTFStoParquet: convert a GTFS feed to Parquet tables for one week."""

import logging
from pathlib import Path

import geopandas as gpd
import listandstruct as ls
import numpy as np
import pandas as pd
import provenancehelpers as ph
import pyproj
import shapely
from geometryhelpers import (
    Points,
    group_boundingbox,
)

from urbantransit.utils.crs import check_crs_bounds
from urbantransit.utils.ids import (
    hash_ids,
    intersect_ids,
    random_ids,
)
from urbantransit.utils.parquet import PRODUCER, SOFTWARE

from ..parser import GTFSParser
from . import arcs, geometry, line_ids, timetable
from .merging import MergeMixin
from .output import ParquetOutputMixin

logger = logging.getLogger(__name__)


class GTFStoParquet(ParquetOutputMixin, MergeMixin):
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
        Projected coordinate reference system, in metres (for instance
        EPSG:2154 in France): the shapes are cut between stops in it, and the
        geometries of the stops and lines are in it. A geographic CRS (as
        EPSG:4326) is refused: distances in degrees cut the shapes wrongly.
        A warning is raised if some stops are outside its area of use. The
        bounding boxes of the agencies and routes stay in degrees (EPSG:4326).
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
    precision : float, optional
        Grid, in the unit of ``crs``, on which the coordinates of the stops and
        lines are rounded (0.01 for a centimetre). None (default) keeps them.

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
        precision: float | None = None,
    ):
        if precision is not None and not precision > 0:
            raise ValueError(f"precision must be a positive number, not {precision}")
        if pyproj.CRS(crs).is_geographic:
            raise ValueError(
                f"crs {crs} is geographic: give a projected CRS in metres "
                "(as EPSG:2154), used to cut the shapes between stops"
            )
        self.week = week
        self.year = year
        self.crs = crs
        self.precision = precision
        # random ids (stop_gid, and line_gid built from them) are drawn from
        # this generator: a seed makes them repeatable
        self._rng = np.random.default_rng(seed)

        self.path = Path(path)
        self.name = self.path.stem
        # provenance of the files written, see provenancehelpers: the name of
        # the feed (never its folder) and the parameters
        self.provenance = ph.make_provenance(
            PRODUCER,
            software=SOFTWARE,
            sources=[ph.source(self.path)],
            parameters={
                "year": year,
                "week": week,
                "crs": str(crs),
                "raw": raw,
                "allow_partial_week": allow_partial_week,
                "seed": seed if isinstance(seed, int) else None,
                "precision": precision,
            },
        )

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
            logger.info(f"{self.name} : service on {days} days in week {week}")
        # times going backwards are errors in the feed, but the timetable is
        # still usable: convert with a warning (negative travel times)
        parser.validate(time_order="warn")
        self.agencies = self.parse_agency(parser)
        self.feedinfo = self.parse_feedinfo(parser)

        self.routes = self.parse_routes(parser)
        self.stops, self.stations = self.parse_stops(parser)
        check_crs_bounds(self.stops.geometry, crs, name=f"{self.name} stops")
        self.lines = self.parse_lines(parser)

        if raw:
            self._project_geometries()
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
        self._project_geometries()

    def _project_geometries(self) -> None:
        """Geometries of the stops and lines in ``crs``, rounded to ``precision``."""
        for name in ("stops", "lines"):
            data = getattr(self, name)
            geometry = data.geometry.to_crs(self.crs)
            if self.precision is not None:
                geometry = gpd.GeoSeries(
                    shapely.set_precision(
                        geometry.array, self.precision, mode="pointwise"
                    ),
                    index=geometry.index,
                    crs=geometry.crs,
                )
            setattr(self, name, data.set_geometry(geometry))

    # -----------------------------
    # Week to convert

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
        logger.warning(message + ", the timetable may be partial")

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
        logger.warning(message)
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
        services["time"] = timetable.time_for_day(services["date"])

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
    # Lines: stop_times, shapes and arcs (see the timetable, geometry,
    # line_ids and arcs modules)

    def stops_on_shapes(self, lines: pd.DataFrame, shapes: pd.DataFrame) -> pd.Series:
        """Return the missing shape_dist on the shape geometry, in the
        converter crs (see geometry.stops_on_shapes)."""
        return geometry.stops_on_shapes(lines, shapes, self.crs)

    def parse_lines(self, parser: GTFSParser) -> pd.DataFrame:
        """Make a Trips dataframe, for a week/year"""

        # ------------------------------------------------
        # Prepare trips, add services and routes

        trips = self.parse_trips(parser)

        # ------------------------------------------------
        # parse stoptimes
        df = timetable.parse_stoptimes(parser, trips["trip_id"])

        # combine with trips
        df = df.merge(trips, how="inner", on="trip_id").drop(columns="trip_id")

        # add data from stops
        self.stops = arcs.unique_stops(df, self.stops, seed=getattr(self, "_rng", None))
        cols = ["stop_id", "agency_gid", "geometry", "stop_name"]
        df = df.merge(self.stops[cols].reset_index(), on=["stop_id", "agency_gid"])
        del df["stop_id"]

        # unify data from trips, routes and stops
        df = arcs.unique_headsigns(df)

        # add on_demand boolean
        df = arcs.unique_on_demand(df)
        df["on_demand"] = arcs.is_on_demand(df)

        # ------------------------------------------------
        # create shapes

        shapes = geometry.parse_shapes(
            parser, df["shape_id"] if "shape_id" in df.columns else None
        )

        # update stop_times with missing shape_dist from shapes
        if shapes is not None:
            df, shapes = intersect_ids(df, shapes, left_id="shape_id", drop_left=False)
            projected = self.stops_on_shapes(df, shapes)
            df.loc[projected.index, "shape_dist"] = projected
            df = geometry.correct_short_shapedist(shapes, df)

            mask = timetable.is_invalid_dist(df["shape_dist"], df["stop_sequence"])
            df.loc[mask, "shape_dist"] = pd.NA
        else:
            df["shape_dist"] = pd.NA
            df["shape_id"] = pd.NA

        # ------------------------------------------------
        # create lines / arcs
        # add line index
        line_gids = line_ids.line_id(df, split_by="route_gid").to_frame("line_gid")
        df = pd.merge(df, line_gids, left_on="seq_id", right_index=True)
        df["_run_start"] = df.groupby("seq_id")["departure"].transform("min")
        # orders the runs of a line leaving at the same time, the same way
        # at every stop
        df["_run_rank"] = timetable.run_rank(df)
        del df["seq_id"]

        df = timetable.expand_days_and_compress(df)
        df = arcs.to_arcs(df)
        df = geometry.add_geometries(df, shapes)

        return df

    # ------------------------------------------------------------------
    # Former static methods, now module functions: kept as aliases so that
    # GTFStoParquet.<name> keeps working.

    line_id = staticmethod(line_ids.line_id)
    time_for_day = staticmethod(timetable.time_for_day)
    normalize_sequence = staticmethod(timetable.normalize_sequence)
    to_seconds = staticmethod(timetable.to_seconds)
    is_invalid_dist = staticmethod(timetable.is_invalid_dist)
    interpolate_times = staticmethod(timetable.interpolate_times)
    parse_stoptimes = staticmethod(timetable.parse_stoptimes)
    expand_days_and_compress = staticmethod(timetable.expand_days_and_compress)
    parse_shapes = staticmethod(geometry.parse_shapes)
    correct_short_shapedist = staticmethod(geometry.correct_short_shapedist)
    geoms_from_shapes = staticmethod(geometry.geoms_from_shapes)
    add_geometries = staticmethod(geometry.add_geometries)
    is_on_demand = staticmethod(arcs.is_on_demand)
    unique_headsigns = staticmethod(arcs.unique_headsigns)
    unique_on_demand = staticmethod(arcs.unique_on_demand)
    unique_stops = staticmethod(arcs.unique_stops)
    to_arcs = staticmethod(arcs.to_arcs)
