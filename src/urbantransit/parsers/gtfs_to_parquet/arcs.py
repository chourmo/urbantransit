"""Arcs: stop, headsign and on-demand attributes, and arcs between
consecutive stops."""

import pandas as pd

from urbantransit.utils.ids import (
    random_ids,
)


def is_on_demand(lines):
    pickup = (lines.continuous_pickup.isna()) | (lines.continuous_pickup == 1)
    drop_off = (lines.continuous_drop_off.isna()) | (lines.continuous_drop_off == 1)
    return ~pickup | ~drop_off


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


def unique_on_demand(stops: pd.DataFrame) -> pd.DataFrame:
    """unify drop_off and pickup columns from routes and stoptimes"""
    cols = stops.columns
    if "routes_drop_off" not in cols and "routes_pickup" not in cols:
        return stops

    if "routes_drop_off" in cols:
        if "continuous_drop_off" in cols:
            stops.loc[stops.continuous_drop_off.isna(), "continuous_drop_off"] = stops[
                "routes_drop_off"
            ]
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


def unique_stops(lines, stops, seed=None):
    """Make stop_gid unique for each agency_gid and add agency_gid to stops.

    ``seed`` is passed to random_ids."""

    dup = lines[["stop_id", "agency_gid"]].drop_duplicates()
    df = pd.merge(stops, dup, on="stop_id", how="left").reset_index(drop=True)

    # create unique stop_gid per agency_gid + stop_id
    df.loc[:, "stop_gid"] = random_ids(len(df), seed=seed)
    df["stop_gid"] = df["stop_gid"].astype("uint64[pyarrow]")
    return df.set_index("stop_gid", drop=True)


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
