"""Conversion of a GTFS feed to Parquet tables.

GTFStoParquet (converter.py) runs the conversion steps, implemented in:

- timetable.py: stop_times, times in seconds, service days
- geometry.py: shapes and arc geometries
- line_ids.py: line ids and splitting of overlapping schedules
- arcs.py: stop, headsign and on-demand attributes, arcs
- output.py: Parquet files and datasets
- merging.py: merge of converted feeds
"""

from .converter import GTFStoParquet

__all__ = ["GTFStoParquet"]
