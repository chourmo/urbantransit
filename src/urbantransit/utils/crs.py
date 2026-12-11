"""Working CRS of calculations: data are stored in EPSG:4326, distances are
computed in a projected CRS given by the user."""

import warnings

import geopandas as gpd
import numpy as np
import pyproj


def check_crs_bounds(
    geometry: gpd.GeoSeries, crs, name: str = "stops", stacklevel: int = 2
) -> int:
    """Warn if some geometries are outside the area of use of ``crs``.

    ``geometry`` can be in any CRS: it is compared, in longitude and
    latitude, with the area of use of ``crs`` (pyproj ``CRS.area_of_use``).
    Outside of it, projected coordinates, and distances computed from them,
    can be wrong. Returns the number of geometries outside (0 without an
    area of use, or without geometries); missing and empty geometries are
    ignored.
    """
    crs = pyproj.CRS.from_user_input(crs)
    area = crs.area_of_use
    geometry = geometry[geometry.notna() & ~geometry.is_empty]
    if area is None or len(geometry) == 0:
        return 0
    if geometry.crs is None:
        raise ValueError(f"{name} have no CRS")
    bounds = geometry.to_crs(4326).bounds
    outside = (
        (bounds["minx"] < area.west)
        | (bounds["maxx"] > area.east)
        | (bounds["miny"] < area.south)
        | (bounds["maxy"] > area.north)
    ).to_numpy()
    count = int(np.count_nonzero(outside))
    if count:
        warnings.warn(
            f"{count} {name} out of {len(geometry)} are outside the area of use "
            f"of {crs.name} ({area.name}: longitude {area.west} to {area.east}, "
            f"latitude {area.south} to {area.north}): their distances can be "
            "wrong. Use a CRS covering all of them.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return count


def working_crs(crs, data_crs, geometry: gpd.GeoSeries) -> pyproj.CRS:
    """Projected CRS of calculations.

    ``crs`` if given (it must be projected), else ``data_crs`` if projected,
    else a UTM CRS estimated from ``geometry``, with a warning asking for a
    CRS.
    """
    if crs is not None:
        crs = pyproj.CRS.from_user_input(crs)
        if crs.is_geographic:
            raise ValueError(
                f"crs {crs.name} is geographic: give a projected CRS in metres "
                "(as EPSG:2154), used for distances"
            )
        return crs
    if data_crs is not None and not pyproj.CRS.from_user_input(data_crs).is_geographic:
        return pyproj.CRS.from_user_input(data_crs)
    estimated = geometry.estimate_utm_crs()
    warnings.warn(
        f"No projected CRS given: distances use {estimated.name}, estimated "
        "from the stops. Give crs (as EPSG:2154) to choose it.",
        UserWarning,
        stacklevel=3,
    )
    return estimated
