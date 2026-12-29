import logging

from .logs import LOGGER, report

# a library only adds a NullHandler: the application chooses where the log goes
logging.getLogger(LOGGER).addHandler(logging.NullHandler())

__all__ = [
    "DayTime",
    "EgressTable",
    "GTFSParser",
    "GTFStoParquet",
    "RoadGraph",
    "Transit",
    "TransitGraph",
    "TransportDataGouv",
    "clean_gtfs_folder",
    "match_agency_gids",
    "match_route_gids",
    "match_stop_gids",
    "parse_gtfs_folder",
    "report",
]


def __getattr__(name: str):
    if name == "DayTime":
        from .utils.time import DayTime

        return DayTime
    if name == "GTFSParser":
        from .parsers import GTFSParser

        return GTFSParser
    if name in ("EgressTable", "RoadGraph"):
        from . import roads

        return getattr(roads, name)
    if name == "TransitGraph":
        from .graph import TransitGraph

        return TransitGraph
    if name == "GTFStoParquet":
        from .parsers import GTFStoParquet

        return GTFStoParquet
    if name == "clean_gtfs_folder":
        from .gtfs_utils import clean_gtfs_folder

        return clean_gtfs_folder
    if name == "parse_gtfs_folder":
        from .gtfs_utils import parse_gtfs_folder

        return parse_gtfs_folder
    if name == "Transit":
        from .transit import Transit

        return Transit
    if name == "TransportDataGouv":
        from .downloader import TransportDataGouv

        return TransportDataGouv
    if name in ("match_agency_gids", "match_route_gids", "match_stop_gids"):
        from . import matching

        return getattr(matching, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
