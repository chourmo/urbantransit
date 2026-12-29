import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

# the logger of the package: each module logs to a child of it, such as
# urbantransit.parsers.stop_times
LOGGER = "urbantransit"


@contextmanager
def report(
    path: str | Path, level: int = logging.INFO, mode: str = "w"
) -> Generator[Path]:
    """Write the log of urbantransit to a text file, within a with block.

    The conversion, the transit dataset and the searches log what they read,
    drop or complete, at the INFO level, and the losses or fallbacks at the
    WARNING level, to the ``urbantransit`` logger. Nothing is shown by default.

    Parameters
    ----------
    path : str or pathlib.Path
        The text file, its folder is created if needed.
    level : int, default logging.INFO
        Lowest level written.
    mode : str, default "w"
        ``"w"`` to replace the file, ``"a"`` to append to it.

    Yields
    ------
    pathlib.Path
        The file.

    Notes
    -----
    The logger level is lowered to ``level`` within the block, and set back
    after: other handlers of the logger, or of the root logger, may get these
    messages too.

    Examples
    --------
    >>> with report("report.log"):  # doctest: +SKIP
    ...     feed = parse_gtfs_folder(folder, crs=2154, year=2026, week=10)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER)
    handler = logging.FileHandler(path, mode=mode, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(name)s %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    old_level = logger.level
    if logger.getEffectiveLevel() > level:
        logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield path
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old_level)
