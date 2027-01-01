"""Merge of converted feeds."""

import logging
from typing import TYPE_CHECKING

import pandas as pd
import provenancehelpers as ph
import pyproj

from urbantransit.utils.ids import (
    map_ids,
    renumber_ids,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .converter import GTFStoParquet


class MergeMixin:
    """Merge converted feeds, renumbering colliding ids."""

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

        remap = map_ids(remap, mapper)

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

        if pyproj.CRS(self.crs) != pyproj.CRS(other.crs):
            raise ValueError(
                f"Feeds converted in different CRS cannot be merged: "
                f"{self.crs} and {other.crs}"
            )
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
            logger.info(
                f"Renumbering {len(agency_mapper)} agency values to avoid collisions"
            )
            for frame in (other_stops, other_routes, other_lines):
                frame["agency_gid"] = map_ids(frame["agency_gid"], agency_mapper)

        self.stops, stop_mapper = self._merge_file(self.stops, other_stops, seed=seed)
        self.routes, route_mapper = self._merge_file(
            self.routes, other_routes, seed=seed
        )

        # remap from_stop, to_stop and route_gid in lines to match new ids
        if len(stop_mapper) > 0:
            logger.info(
                f"Renumbering {len(stop_mapper)} stop values to avoid collisions"
            )
            other_lines["from_stop"] = map_ids(other_lines["from_stop"], stop_mapper)
            other_lines["to_stop"] = map_ids(other_lines["to_stop"], stop_mapper)

        if len(route_mapper) > 0:
            logger.info(
                f"Renumbering {len(route_mapper)} route values to avoid collisions"
            )
            other_lines["route_gid"] = map_ids(other_lines["route_gid"], route_mapper)

        self.lines, _ = self._merge_file(
            self.lines, other_lines, column="line_gid", seed=seed
        )

        # provenance: the sources of both feeds, and a merge step
        sources = self.provenance["sources"] + other.provenance["sources"]
        self.provenance = ph.add_step(
            {**self.provenance, "sources": sources},
            "merge",
            {"other": other.provenance["parameters"]},
        )
