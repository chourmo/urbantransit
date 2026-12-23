from pathlib import Path

import listandstruct as ls
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ..columns import AGENCIES
from ..utils.ids import filter_ids
from ..utils.parquet import (
    add_metadata,
    dataset_provenance,
    read_metadata,
    read_provenance,
    write_parquet,
)


class Agencies:
    """Class representing transit agencies based on Arrow GTFS specification"""

    DATASET = "Agencies"
    FILE = "agencies.parquet"
    # provenance block of the files read (see provenancehelpers)
    provenance: dict | None = None
    GID = "agency_gid"

    def __init__(self, data, year, week):

        if data.index.name != Agencies.GID:
            data = data.set_index(Agencies.GID, drop=True)

        self.data = data
        self.year = year
        self.week = week

    @classmethod
    def from_dataset(cls, path: str | Path, year: int, week: int) -> "Agencies":
        """Create Agencies from a dataset for year and week"""

        file_path = Path(path) / cls.DATASET

        try:
            dataset = ds.dataset(file_path, format="parquet", partitioning="hive")
            table = dataset.to_table(
                filter=((ds.field("year") == year) & (ds.field("week") == week))
            )
            table = table.to_pandas(types_mapper=pd.ArrowDtype)

            result = cls(table, year, week)
            result.provenance = dataset_provenance(dataset, year, week)
            return result

        except Exception as e:
            raise RuntimeError(
                f"Failed to read Agencies dataset '{file_path}': {e}"
            ) from e

    @classmethod
    def from_parquet(
        cls, path: str | Path, year: int | None = None, week: int | None = None
    ) -> "Agencies":
        """Create Agencies from a path directory"""

        file_path = Path(path) / cls.FILE

        try:
            schema = pq.read_schema(file_path)
            year, week = read_metadata(schema, year, week)
            table = pd.read_parquet(file_path, dtype_backend="pyarrow")
            result = cls(table, year, week)
            result.provenance = read_provenance(schema)
            return result

        except Exception as e:
            raise RuntimeError(
                f"Failed to read Agencies parquet file '{file_path}': {e}"
            ) from e

    def to_parquet(self, path: str | Path, provenance: dict | None = None):
        """Save to a Parquet file, with the provenance (that of the file read
        if None) and the documentation of the columns."""

        path = Path(path)

        # save index if it has a name
        if self.data.index.name is not None:
            data = self.data.reset_index()
        else:
            data = self.data

        data = add_metadata(data, self.year, self.week)
        write_parquet(
            data,
            path / self.FILE,
            False,
            provenance if provenance is not None else self.provenance,
            AGENCIES,
        )

    @staticmethod
    def pack_routes(routes: pd.DataFrame) -> pd.DataFrame:
        """Pack routes in ListArray of StructArray."""

        packed = routes.sort_values("agency_gid").copy()

        if packed.index.name == "route_gid":
            packed = packed.reset_index()

        packed["routes"] = ls.struct_array(packed.drop(columns=["agency_gid"]))
        # packed = packed.sort_values("agency_gid")[["routes", "agency_gid"]]
        packed = ls.list_array(
            packed["routes"], packed["agency_gid"], ignore_index=False
        )

        return packed.to_frame("routes")

    def add_routes(self, agencies: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
        """merge agencies and routes dataframe"""

        packed = self.pack_routes(routes)

        if "routes" in agencies.columns:
            agencies = agencies.drop(columns=["routes"])

        df = pd.merge(
            agencies, packed, left_on=Agencies.GID, right_index=True, how="left"
        )

        return df

    # ----------------------------------------------------------------------

    def routes(self, agency_data: bool = False) -> pd.DataFrame:
        """Extract routes from agencies, optionnaly add agency data to each route"""
        routes = self.data["routes"].explode().struct.explode()
        if not agency_data:
            return routes.reset_index().set_index("route_gid")
        routes = routes.drop(columns=["agency_name"], errors="ignore")
        agency = self.data.drop(columns=["routes", "bbox"])
        df = pd.merge(routes, agency, on="agency_gid", how="left").reset_index()
        return df.set_index("route_gid")

    def filter_gids(self, gids) -> "Agencies":
        """Return a new Agencies object only with gids"""
        results = filter_ids(self.data, gids)
        return Agencies(results, self.year, self.week)

    def filter_routes(self, gids: pd.DataFrame) -> "Agencies":
        """Return new Agencies without routes gids"""
        routes = self.routes(agency_data=False)
        routes = routes.loc[routes.index.isin(gids.drop_duplicates().values)]

        # filter agencies to only those with routes
        agencies = self.data.loc[self.data.index.isin(routes[Agencies.GID])]
        results = self.add_routes(agencies.reset_index(), routes)
        return Agencies(results.set_index(Agencies.GID), year=self.year, week=self.week)
