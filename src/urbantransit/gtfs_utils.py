import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# moved to urbantransit.matching, kept here for compatibility
from .matching import (  # noqa: F401
    match_agency_gids,
    match_route_gids,
    match_stop_gids,
)
from .parsers import GTFSParser, GTFStoParquet

logger = logging.getLogger(__name__)

# Utilities to process GTFS files, including cleaning and parsing them
# concurrently.
# ---------------------------------------------------
# top level functions


def clean_gtfs_folder(path: Path) -> pd.DataFrame:
    """Validate and repair GTFS archives in a folder.

    Parameters
    ----------
    path : Path
        Directory containing GTFS zip files to inspect.

    Returns
    -------
    pandas.DataFrame
        A dataframe with summary statistics for each successfully processed file.
        The dataframe is empty when no GTFS file could be processed.

    Notes
    -----
    This function is intended for preprocessing: it validates feeds and applies
    small structural repairs such as inverted stop codes or inverted calendar
    date ranges when the parser can correct them safely.
    """

    stats: list[pd.DataFrame] = []

    for filepath in path.iterdir():
        logger.info(f"Processing {filepath.name}")

        try:
            parser = GTFSParser(filepath, fix_inner_folder=True)
            st = parser.calendar_statistics().reset_index()
            st["file"] = filepath.stem
            stats.append(st)

            to_clean = {}
            if parser.has_inverted_stopcodes():
                stops = parser.get_stops()
                stops.fix_codes()
                logger.info(f"File {filepath.name} has inverted stop codes")
                to_clean["stops.txt"] = stops

            cal = parser.get_calendar()
            if cal is not None and cal.has_inverted_start_end_dates():
                cal.fix_start_end_dates()
                logger.info(f"File {filepath.name} has inverted start and end dates")
                to_clean["calendar.txt"] = cal

            if len(to_clean) > 0:
                parser.update(to_clean)

        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            logger.warning(f"Failed to process {filepath}: {exc}")

    if not stats:
        return pd.DataFrame(columns=["year", "week", "days_of_week", "trips", "file"])

    return pd.concat(stats, ignore_index=True)


def parse_gtfs_folder(
    path: Path,
    crs: int,
    year: int,
    week: int,
    max_workers: int | None = None,
    merge_feeds: bool = True,
    allow_partial_week: bool = False,
    seed: int | None = None,
    precision: float | None = None,
):
    """Parse every GTFS archive in a folder and return transit feeds.

    Parameters
    ----------
    path : Path
        Directory containing GTFS zip files.
    crs : int
        Projected CRS of the parsed feed and of its geometries.
    year : int
        Year associated with the transit dataset.
    week : int
        Week identifier associated with the transit dataset.
    max_workers : int | None, optional
        Maximum number of worker threads to use. If None, the default
        ThreadPoolExecutor behavior is used.
    merge_feeds : bool, default=True
        If True, merge all successfully parsed feeds into a single object.
        If False, return one object per archive.
    allow_partial_week : bool, default=False
        Convert feeds whose validity period starts or ends during the week,
        which gives a partial timetable. Days without service inside the
        validity period are always accepted.
    seed : int | None, optional
        Seed for the random ids. Each archive gets its own seed derived from
        it, in file name order, and feeds are merged in file name order, so
        the same seed and the same files give the same ids. None (default)
        draws different ids at each conversion.
    precision : float, optional
        Grid, in the unit of ``crs``, on which the coordinates are rounded.

    Returns
    -------
    list[GTFStoParquet] | GTFStoParquet | None
        A list of parsed feeds, a single merged feed, or None if no file could
        be parsed.

    Notes
    -----
    Each archive is validated before conversion. Failures are logged but do not
    interrupt the processing of other feeds in the same directory.
    """

    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".zip")
    if len(files) == 0:
        logger.warning(f"No GTFS zip files found in {path}")
        return [] if not merge_feeds else None

    # one independent seed per archive, so that feeds draw different ids
    if seed is None:
        seeds = {fp: None for fp in files}
    else:
        seeds = dict(
            zip(files, np.random.SeedSequence(seed).spawn(len(files)), strict=True)
        )

    def _parse_one(filepath: Path):
        logger.info(f"Parsing {filepath.name}")
        # quick validation + optional zip normalization
        try:
            GTFSParser(filepath, fix_inner_folder=True)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
            logger.error(f"Failed to validate {filepath.name}: {e}")

        return GTFStoParquet(
            filepath,
            crs=crs,
            week=week,
            year=year,
            allow_partial_week=allow_partial_week,
            seed=seeds[filepath],
            precision=precision,
        )

    feeds = {}
    errors = {}

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_parse_one, fp): fp for fp in files}
        for future in as_completed(futures):
            fp = futures[future]
            try:
                feeds[fp] = future.result()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
                errors[fp.name] = str(e)
                logger.error(f"Failed to parse {fp.name}: {e}")

    # file name order, whatever the order in which conversions finished
    feeds = [feeds[fp] for fp in files if fp in feeds]
    logger.info(f"Parsed {len(feeds)} / {len(files)} files")
    if errors:
        logger.warning(f"Errors on {len(errors)} files: {errors}")

    if not merge_feeds:
        return feeds

    if len(feeds) == 0:
        return None

    if len(feeds) == 1:
        return feeds[0]

    merged = feeds[0]
    for feed in feeds[1:]:
        merged.merge(feed)
    return merged
