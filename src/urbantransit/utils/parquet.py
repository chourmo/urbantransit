"""Utilities for storing UrbanTransit metadata in dataframe and Parquet attributes."""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import provenancehelpers as ph
import pyarrow as pa
import pyarrow.parquet as pq

METADATA_KEY = b"urbantransit"
DATAFRAME_METADATA_KEY = "urbantransit"
PANDAS_ATTRS_KEY = b"PANDAS_ATTRS"
METADATA_VERSION = 1


def add_metadata(data, year: int, week: int) -> pd.DataFrame:
    """Add UrbanTransit metadata to dataframe attributes."""
    res = data.copy()
    res.attrs[DATAFRAME_METADATA_KEY] = {
        "metadata_version": METADATA_VERSION,
        "year": year,
        "week": week,
    }
    return res


def read_metadata(
    schema: pa.Schema, year: int | None = None, week: int | None = None
) -> tuple[int, int]:
    """Read and validate UrbanTransit year and week from a Parquet schema."""
    metadata = schema.metadata or {}
    value = metadata.get(METADATA_KEY)
    if value is None:
        pandas_attrs = metadata.get(PANDAS_ATTRS_KEY) or metadata.get(b"pandas")
        if pandas_attrs is not None:
            try:
                parsed_pandas_attrs = json.loads(pandas_attrs)
                value = parsed_pandas_attrs.get(
                    DATAFRAME_METADATA_KEY,
                    parsed_pandas_attrs.get("attributes", {}).get(
                        DATAFRAME_METADATA_KEY
                    ),
                )
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                TypeError,
            ) as error:
                raise ValueError(
                    "Parquet file has invalid UrbanTransit metadata"
                ) from error
    if value is None:
        raise ValueError("Parquet file does not contain UrbanTransit metadata")

    try:
        parsed = json.loads(value) if isinstance(value, bytes) else value
        version = parsed["metadata_version"]
        metadata_year = parsed["year"]
        metadata_week = parsed["week"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("Parquet file has invalid UrbanTransit metadata") from error

    if version != METADATA_VERSION:
        raise ValueError(
            f"Unsupported UrbanTransit metadata version {version}; "
            f"expected {METADATA_VERSION}"
        )
    if not isinstance(metadata_year, int) or isinstance(metadata_year, bool):
        raise TypeError("Parquet UrbanTransit metadata has an invalid year")
    if not isinstance(metadata_week, int) or isinstance(metadata_week, bool):
        raise TypeError("Parquet UrbanTransit metadata has an invalid week")
    if year is not None and year != metadata_year:
        raise ValueError(
            f"Requested year {year} does not match Parquet metadata year "
            f"{metadata_year}"
        )
    if week is not None and week != metadata_week:
        raise ValueError(
            f"Requested week {week} does not match Parquet metadata week "
            f"{metadata_week}"
        )

    return metadata_year, metadata_week


# --- provenance and column documentation (provenancehelpers) ---------------

PRODUCER = "urbantransit"
# other packages whose version changes the converted feeds
SOFTWARE = ("listandstruct", "geometryhelpers", "pandasgraph")


def to_table(
    data: pd.DataFrame,
    preserve_index: bool = False,
    provenance: dict | None = None,
    columns: dict | None = None,
) -> pa.Table:
    """A pyarrow Table of a DataFrame, with the provenance in the schema
    metadata and the documentation of the columns in the field metadata.

    A GeoDataFrame is converted by geopandas (GeoParquet metadata: CRS, bbox)
    through an in-memory Parquet file. The attrs are kept (``pandas`` metadata
    or ``PANDAS_ATTRS``), as with ``to_parquet``.
    """
    if isinstance(data, gpd.GeoDataFrame):
        buffer = pa.BufferOutputStream()
        data.to_parquet(buffer, index=preserve_index, compression="snappy")
        table = pq.read_table(pa.BufferReader(buffer.getvalue()))
    else:
        table = pa.Table.from_pandas(data, preserve_index=preserve_index)
    if provenance is not None:
        table = ph.attach(table, provenance)
    if columns:
        table = ph.attach_columns(table, columns)
    return table


def write_parquet(
    data: pd.DataFrame,
    path: str | Path,
    preserve_index: bool = False,
    provenance: dict | None = None,
    columns: dict | None = None,
) -> None:
    """Write a DataFrame to a Parquet file, see ``to_table``."""
    pq.write_table(to_table(data, preserve_index, provenance, columns), path)


def read_provenance(schema: pa.Schema) -> dict | None:
    """The provenance block of a Parquet schema, None without a valid one."""
    provenance = ph.from_metadata(schema.metadata)
    if provenance is None or ph.validate(provenance):
        return None
    return provenance


def add_step(provenance: dict | None, name: str, parameters: dict) -> dict | None:
    """The provenance with a step added, None without provenance."""
    if provenance is None:
        return None
    return ph.add_step(provenance, name, parameters)


def dataset_provenance(dataset, year: int, week: int) -> dict | None:
    """The provenance block of the first file of the year and week partition of
    a pyarrow dataset, None without a valid one."""
    import pyarrow.dataset as ds

    expression = (ds.field("year") == year) & (ds.field("week") == week)
    for fragment in dataset.get_fragments(filter=expression):
        return read_provenance(fragment.physical_schema)
    return None
