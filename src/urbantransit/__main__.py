"""Command-line interface for urbantransit."""

import argparse
import logging
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .gtfs_utils import clean_gtfs_folder, parse_gtfs_folder
from .logs import LOGGER
from .parsers.parser import GTFSParser

try:
    __version__ = version("urbantransit")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "unknown"


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"path does not exist: {path}")
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="urbantransit",
        description="Validate, clean and convert GTFS feeds to Parquet.",
    )
    parser.add_argument(
        "--version", action="version", version=f"urbantransit {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate a GTFS feed or folder")
    validate.add_argument("input", type=_path, help="GTFS zip file or directory")
    validate.set_defaults(handler=_validate)

    clean = commands.add_parser("clean", help="clean all GTFS zip files in a directory")
    clean.add_argument("input", type=_path, help="directory containing GTFS zip files")
    clean.set_defaults(handler=_clean)

    parse = commands.add_parser("parse", help="convert GTFS zip files to Parquet")
    parse.add_argument("input", type=_path, help="directory containing GTFS zip files")
    parse.add_argument("output", type=Path, help="destination directory")
    parse.add_argument(
        "--crs",
        required=True,
        help="projected CRS of the geometries, in metres (as EPSG:2154)",
    )
    parse.add_argument(
        "--precision",
        type=float,
        default=None,
        help="round the coordinates on this grid, in the unit of the CRS (m)",
    )
    parse.add_argument("--year", type=int, required=True, help="data year")
    parse.add_argument("--week", type=int, required=True, help="ISO week number")
    parse.add_argument(
        "--workers", type=int, default=None, help="maximum parsing workers"
    )
    parse.add_argument(
        "--allow-partial-week",
        action="store_true",
        help="convert feeds whose validity period starts or ends during the week",
    )
    parse.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed for random ids: the same seed and files give the same ids",
    )
    parse.set_defaults(handler=_parse)

    return parser


def _validate(args: argparse.Namespace) -> int:
    paths = sorted(args.input.glob("*.zip")) if args.input.is_dir() else [args.input]
    if not paths:
        raise ValueError(f"no GTFS zip files found in {args.input}")

    for path in paths:
        GTFSParser(path)
        print(f"valid: {path}")
    return 0


def _clean(args: argparse.Namespace) -> int:
    if not args.input.is_dir():
        raise ValueError(f"clean input must be a directory: {args.input}")
    stats = clean_gtfs_folder(args.input)
    print(stats.to_string())
    return 0


def _parse(args: argparse.Namespace) -> int:
    if not args.input.is_dir():
        raise ValueError(f"parse input must be a directory: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    feed = parse_gtfs_folder(
        args.input,
        crs=args.crs,
        precision=args.precision,
        year=args.year,
        week=args.week,
        max_workers=args.workers,
        allow_partial_week=args.allow_partial_week,
        seed=args.seed,
    )
    if feed is None:
        raise ValueError(f"no GTFS feed could be parsed from {args.input}")
    feed.to_parquet(args.output)
    print(f"Parquet data written to {args.output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    # the command line shows the progress, on the standard error
    logger = logging.getLogger(LOGGER)
    console, level = logging.StreamHandler(), logger.level
    logger.addHandler(console)
    logger.setLevel(logging.INFO)
    try:
        return args.handler(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    finally:
        logger.removeHandler(console)
        logger.setLevel(level)
    return 2


if __name__ == "__main__":
    main()
