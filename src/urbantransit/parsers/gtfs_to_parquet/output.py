"""Parquet output of a converted feed."""

import json
from pathlib import Path
from uuid import uuid4

import geopandas as gpd
import listandstruct as ls
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pyproj

from urbantransit.columns import AGENCIES, LINES, STOPS
from urbantransit.utils.parquet import add_metadata, to_table, write_parquet


class ParquetOutputMixin:
    """Write a converted feed to Parquet files or datasets."""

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

    def _check_same_crs(self, files: list[Path], crs, name: str) -> None:
        """Raise if a file of a partition holds geometries in another CRS."""
        for file in files:
            geo = (pq.read_schema(file).metadata or {}).get(b"geo")
            stored = None
            if geo is not None:
                column = json.loads(geo)["columns"]["geometry"]
                # a missing crs means longitudes and latitudes (GeoParquet)
                stored = pyproj.CRS(column.get("crs") or "OGC:CRS84")
            if stored is None or stored != crs:
                raise ValueError(
                    f"{name} of week {self.week} of {self.year} holds geometries "
                    f"in {stored.name if stored else 'an unknown CRS'}, not "
                    f"{crs.name}: convert in the same CRS, or replace the week "
                    "with overwrite=True"
                )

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
        write_parquet(agencies, file_path, True, self.provenance, AGENCIES)

    def stops_to_parquet(self, path: Path, overwrite: bool = False) -> None:
        """Save stops to a Parquet file in Path."""
        file_path = self._table_file_path(path, "stops.parquet", overwrite)
        stops = self._add_partition_columns(self.stops)
        write_parquet(stops, file_path, True, self.provenance, STOPS)

    def lines_to_parquet(self, path: Path, overwrite: bool = False) -> None:
        """Save lines to a Parquet file in Path."""
        file_path = self._table_file_path(path, "lines.parquet", overwrite)
        lines = self._add_partition_columns(self.lines)
        write_parquet(lines, file_path, False, self.provenance, LINES)

    def to_dataset(self, path: str | Path, overwrite: bool = False) -> None:
        """Write agencies, stops, and lines as Hive-partitioned Parquet datasets.

        Data is partitioned by year and week under each table directory.
        By default, rows for agency IDs already in each table's partition are
        skipped. If ``overwrite`` is True, the matching partition is replaced.

        Raises:
            ValueError: If rows would be added to a partition whose geometries
                are in another CRS.
        """

        path = Path(path)
        tables = (
            ("Agencies", self._agencies_with_routes(), True, AGENCIES),
            ("Stops", self.stops, True, STOPS),
            ("Lines", self.lines, False, LINES),
        )
        datasets = []

        for name, data, preserve_index, columns in tables:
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
                if len(data) and isinstance(data, gpd.GeoDataFrame):
                    self._check_same_crs(existing_files, data.crs, name)

            # GeoParquet metadata (CRS, bbox), provenance and columns
            data = self._add_partition_columns(data)
            table = to_table(data, preserve_index, self.provenance, columns)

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
