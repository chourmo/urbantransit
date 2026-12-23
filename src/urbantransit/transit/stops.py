from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ..columns import STOPS
from ..utils.ids import filter_ids
from ..utils.parquet import (
    add_metadata,
    dataset_provenance,
    read_metadata,
    read_provenance,
    write_parquet,
)


class Stops:
    """Class representing transit stops based on Arrow GTFS specification"""

    DATASET = "Stops"
    FILE = "stops.parquet"
    # provenance block of the files read (see provenancehelpers)
    provenance: dict | None = None
    GID = "stop_gid"

    def __init__(self, data, year, week):
        if data.index.name != Stops.GID:
            data = data.set_index(Stops.GID, drop=True)

        self.data = data
        self.year = year
        self.week = week

    @classmethod
    def from_dataset(cls, path: str | Path, year: int, week: int) -> "Stops":
        """Create Stops from a dataset for year and week"""

        file_path = Path(path) / cls.DATASET

        try:
            dataset = ds.dataset(file_path, format="parquet", partitioning="hive")
            table = dataset.to_table(
                filter=((ds.field("year") == year) & (ds.field("week") == week))
            )

            table = gpd.GeoDataFrame.from_arrow(
                table,
                geometry="geometry",
                to_pandas_kwargs={"types_mapper": pd.ArrowDtype},
            )

            result = cls(table, year, week)
            result.provenance = dataset_provenance(dataset, year, week)
            return result

        except Exception as e:
            raise RuntimeError(
                f"Failed to read Stops dataset '{file_path}': {e}"
            ) from e

    @classmethod
    def from_parquet(
        cls, path: str | Path, year: int | None = None, week: int | None = None
    ) -> "Stops":
        """Create Stops from a directory"""

        file_path = Path(path) / cls.FILE

        try:
            schema = pq.read_schema(file_path)
            year, week = read_metadata(schema, year, week)
            table = gpd.read_parquet(
                file_path,
                to_pandas_kwargs={"types_mapper": pd.ArrowDtype},
            )
            result = cls(table, year, week)
            result.provenance = read_provenance(schema)
            return result

        except Exception as e:
            raise RuntimeError(
                f"Failed to read Stops parquet file '{file_path}': {e}"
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
        file_path = path / self.FILE
        data = add_metadata(data, self.year, self.week)
        write_parquet(
            data,
            file_path,
            False,
            provenance if provenance is not None else self.provenance,
            STOPS,
        )

    def filter_gids(self, gids) -> "Stops":
        """Return a new Stops object only with gids"""
        results = filter_ids(self.data, gids)
        return Stops(results, self.year, self.week)
