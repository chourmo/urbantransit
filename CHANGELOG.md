# Changelog

Changes of urbantransit, by version. Versions are published on the
`https://prefix.dev/urbandev` conda channel.

## 0.23.1 (2027-01-01)

- urbandata-fr 0.9 and 0.10 are accepted (`<0.11`), so that the package installs
  beside them.

## 0.23.0 (2027-01-01)

- **Breaking**: the geometries of the stops and lines are saved in the CRS of the
  conversion, no longer in EPSG:4326. The bounding boxes of the agencies and
  routes stay in degrees, so `filter_box` and the matching of agencies are
  unchanged.
- **Breaking**: the `--crs` option of the command line is required (it was
  EPSG:3857 by default, which would now be the CRS of the saved geometries).
- New `precision` option of `GTFStoParquet` and `parse_gtfs_folder`
  (`--precision`): coordinates rounded on this grid.
- `to_dataset` refuses to add agencies to a week saved in another CRS: convert
  in that CRS, or replace the week with `overwrite=True`. Feeds converted in
  different CRS can no longer be merged.

## 0.22.1 (2026-12-31)

- urbandata-fr up to 0.8 and provenancehelpers 0.3 are accepted (`<0.9` and
  `<0.4`), so that the package installs beside cataloghelpers 1.2.

## 0.22.0 (2026-12-29)

- Logging like urbanstreets: nothing is shown by default, and importing the
  package no longer removes handlers, sets the level or prints the messages.
  `urbantransit.report(path)` writes the messages of a block to a text file;
  `logging.basicConfig(level=logging.INFO)` shows them on screen.
- The logger is named `urbantransit`, with one logger per module, instead of
  `GTFS`; the module `urbantransit.utils.logging` is removed.
- The command line still shows the progress, on the standard error.
- `shortest_distances` with several processes warns in the calling process of
  the origins without departure.
- Bounds on all dependencies, tested by the CI on Linux, macOS and Windows:
  Python 3.12 (3.11 before), numpy 2.5.1, scipy 1.18.1, shapely 2.1.2, pyproj
  3.8.0.

## 0.21.1 (2026-12-23)

- Accepts urbandata-fr up to 0.6 (`>=0.2.0,<0.7`, was `<0.3`), so that
  urbantransit can be installed beside the providers and converters of
  urbandata-fr. `urbantransit.downloader` still re-exports `API_URL`,
  `GEO_API_URL` and `TransportDataGouv`, unchanged in these versions.

## 0.21.0 (2026-12-23)

- Provenance block of provenancehelpers in the Parquet metadata of the files
  written by `GTFStoParquet` (`to_parquet`, `to_dataset`) and by
  `Transit.to_parquet`, `Lines`, `Stops`, `Agencies` and `Transfers`: the name
  of the GTFS feed, the conversion parameters (year, week, CRS, options), the
  sources of both feeds after `merge`, and a step for each change of a
  `Transit` (`filter_time`, `filter_box`, `add_transfers`,
  `add_reverse_lines`). The readers keep the provenance of the files
  (`provenance` attribute); `Transit` writes its own.
- Documentation of the columns in their field metadata, in French
  (`urbantransit.columns`: `AGENCIES`, `STOPS`, `LINES`, `TRANSFERS`).
- Fix: the `Stops` and `Lines` tables of `to_dataset` had no GeoParquet
  metadata (CRS, bbox); they are now written through geopandas.
- The `urbantransit` metadata key (year and week) is unchanged.
- Requires provenancehelpers 0.2.0 or later.
